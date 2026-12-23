//! The `Share` strategy: find subexpressions of the outputs that have
//! similar values, and share them in the trunk.
//!
//! Two outputs can contain the same quantity in different forms, such as
//! `a * b + c` and `3 * b * a + 3 * (c - 1)`. The structures differ, but
//! one is an offset and a scale of the other. This module compares the
//! values of the subexpressions and not their structures.

use std::ops::Range;

use minicas::core::Path;
use minicas::core::ast::{Binary, Node, NodeId, NodeIndex};
use minicas::stats::{Batch, Program};

use super::{Context, pick_weighted};
use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::values;
use crate::mutate::{constant, is_real};
use crate::rng::SearchRng;
use crate::table::is_trunk_name;

/// The smallest number of nodes of a subexpression that the strategy replaces.
const MIN_NODES: usize = 3;

/// The smallest square of the correlation of two similar subexpressions.
/// The replacement keeps this fraction of the variance of the
/// subexpression, so it almost does not change the values.
const MIN_SIMILARITY: f64 = 0.9999;

/// The largest number of rows that the comparison uses.
const MAX_ROWS: usize = 128;

/// The number of nodes of `scale * t + offset`.
const WRAPPED_NODES: usize = 5;

/// The difference between two standardised columns that is rounding error.
const ROUNDING: f64 = 1e-9;

/// The values of an expression over the sampled rows, with the mean 0 and
/// the norm 1.
pub(super) struct Profile {
    mean: f64,
    norm: f64,
    unit: Vec<f64>,
}

impl Profile {
    /// Returns the profile of the values, or `None` if a value is not
    /// finite or if the values do not vary by more than rounding error.
    pub(super) fn new(values: &[f64]) -> Option<Self> {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let norm = values
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f64>()
            .sqrt();
        let size = values.iter().map(|v| v * v).sum::<f64>().sqrt();
        (norm.is_finite() && norm > ROUNDING * size).then(|| Self {
            mean,
            norm,
            unit: values.iter().map(|v| (v - mean) / norm).collect(),
        })
    }

    /// Returns the correlation of the two columns.
    pub(super) fn correlation(&self, other: &Self) -> f64 {
        self.unit.iter().zip(&other.unit).map(|(a, b)| a * b).sum()
    }

    /// Returns the replacement for the expression `other`: the least
    /// squares fit `scale * variable + offset` to its values, or the
    /// variable alone if the two columns are equal up to rounding error.
    /// `self` is the profile of the variable.
    pub(super) fn replacement(&self, other: &Self, variable: Node) -> Option<Node> {
        let scale = self.correlation(other) * other.norm / self.norm;
        let offset = other.mean - scale * self.mean;
        if (scale - 1.0).abs() < ROUNDING && offset.abs() < ROUNDING * other.norm {
            return Some(variable);
        }
        (scale.is_finite() && offset.is_finite())
            .then(|| Binary::add(Binary::mul(constant(scale), variable), constant(offset)).into())
    }
}

/// A subexpression of an output.
struct Occurrence<'a> {
    output: usize,
    path: Path,
    node: &'a Node,
    /// The pre-order positions of the subexpression and its descendants.
    span: Range<usize>,
    /// The names of the trunk expressions that the subexpression uses.
    uses: Vec<String>,
    profile: Profile,
}

impl Occurrence<'_> {
    /// Returns true if one of the subexpressions contains the other.
    fn overlaps(&self, other: &Self) -> bool {
        self.output == other.output
            && self.span.start < other.span.end
            && other.span.start < self.span.end
    }
}

/// Returns at most 128 rows at equal distances.
pub(super) fn sampled_rows(count: usize) -> impl Iterator<Item = usize> + Clone {
    (0..count).step_by(count.div_ceil(MAX_ROWS).max(1))
}

/// Returns the number of nodes of the subexpression.
fn node_count(index: &NodeIndex, id: NodeId) -> usize {
    1 + index
        .children(id)
        .iter()
        .map(|child| node_count(index, *child))
        .sum::<usize>()
}

/// Returns the subexpressions of one output that have at least 3 nodes and
/// a real value that varies over the rows.
fn occurrences<'a>(output: usize, node: &'a Node, batch: &Batch) -> Vec<Occurrence<'a>> {
    let index = NodeIndex::new(node);
    let program = Program::new(node);
    let constants: Vec<f64> = program
        .constants(node)
        .expect("the program is the program of the expression");
    let mut evaluator = program.evaluator::<f64>(batch);
    // One list of values for each sampled row, in pre-order. A node with no
    // finite value has NaN, so it has no profile.
    let rows: Vec<Vec<f64>> = sampled_rows(batch.sample_count())
        .map(|row| {
            let forward = evaluator.forward(row, &constants)?;
            Some(
                index
                    .ids()
                    .map(|id| forward.value(id).and_then(|v| v.real()).unwrap_or(f64::NAN))
                    .collect(),
            )
        })
        .collect::<Option<_>>()
        .unwrap_or_default();
    index
        .ids()
        .filter_map(|id| {
            let part = index.node(node, id)?;
            let start = id.index();
            let end = start + node_count(&index, id);
            if end - start < MIN_NODES || !is_real(part) {
                return None;
            }
            let column: Vec<f64> = rows.iter().map(|row| row[start]).collect();
            Some(Occurrence {
                output,
                path: index.path(id)?.clone(),
                node: part,
                span: start..end,
                uses: part
                    .variables()
                    .map(|var| var.ident().to_string())
                    .filter(|name| is_trunk_name(name))
                    .collect(),
                profile: Profile::new(&column)?,
            })
        })
        .collect()
}

/// A trunk expression to share, and the subexpressions that it replaces.
struct Sharing<'a> {
    /// The subexpression that becomes a new trunk expression, or `None` if
    /// the trunk has the expression.
    added: Option<&'a Occurrence<'a>>,
    /// The name of the trunk expression.
    name: String,
    /// The profile of the trunk expression.
    profile: &'a Profile,
    /// The subexpressions to replace. They do not overlap.
    replaced: Vec<&'a Occurrence<'a>>,
}

impl Sharing<'_> {
    /// Returns the decrease of the number of nodes, before the
    /// simplification. It is at least 1, so each sharing has a positive
    /// weight.
    fn saved_nodes(&self) -> usize {
        let before: usize = self.replaced.iter().map(|o| o.span.len()).sum();
        let after = self.added.map_or(0, |o| o.span.len()) + WRAPPED_NODES * self.replaced.len();
        before.saturating_sub(after).max(1)
    }

    /// Returns the candidate with the sharing applied.
    fn apply(&self, candidate: &Candidate) -> Option<Candidate> {
        let outputs = self.replaced.iter().try_fold(
            candidate.outputs().to_vec(),
            |mut outputs, occurrence| {
                let variable = Node::var(self.name.as_str());
                *outputs[occurrence.output].get_mut(occurrence.path.iter())? =
                    self.profile.replacement(&occurrence.profile, variable)?;
                Some(outputs)
            },
        )?;
        let trunk = candidate
            .trunk()
            .iter()
            .chain(self.added.map(|o| o.node))
            .cloned()
            .collect();
        Some(Candidate::from_parts(
            trunk,
            outputs,
            candidate.shared_names().clone(),
        ))
    }
}

/// Returns the largest subexpressions that are similar to the profile and
/// that do not overlap `first` or each other. `first` is the start of the
/// list. A subexpression that uses the trunk expression `name` is not in
/// the list.
fn similar<'a>(
    profile: &Profile,
    name: &str,
    first: Option<&'a Occurrence<'a>>,
    by_size: &[&'a Occurrence<'a>],
) -> Vec<&'a Occurrence<'a>> {
    by_size
        .iter()
        .filter(|o| o.uses.iter().all(|used| used != name))
        .filter(|o| profile.correlation(&o.profile).powi(2) >= MIN_SIMILARITY)
        .fold(first.into_iter().collect(), |mut chosen, o| {
            if chosen.iter().all(|c| !c.overlaps(o)) {
                chosen.push(o);
            }
            chosen
        })
}

/// Replaces subexpressions of the outputs that have similar values with one
/// trunk expression. Two subexpressions are similar if one is close to an
/// offset and a scale of the other. The trunk expression is an expression
/// that the trunk has, or one of the similar subexpressions. The choice is
/// random, with a probability in proportion to the number of nodes that
/// the strategy saves. Returns `None` if there are no similar subexpressions.
pub(super) fn share(
    candidate: &Candidate,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let batches = ctx.evaluation.batches(candidate).ok()?;
    let found: Vec<Occurrence<'_>> = candidate
        .outputs()
        .iter()
        .zip(batches.iter())
        .enumerate()
        .flat_map(|(output, (node, batch))| occurrences(output, node, batch))
        .collect();
    let mut by_size: Vec<&Occurrence<'_>> = found.iter().collect();
    by_size.sort_by_key(|o| std::cmp::Reverse(o.span.len()));
    let trunk: Vec<(String, Profile)> = candidate
        .trunk()
        .iter()
        .enumerate()
        .filter_map(|(i, node)| {
            let column = values(node, ctx.evaluation.inputs());
            let sampled = sampled_rows(column.len())
                .map(|row| column[row])
                .collect::<Option<Vec<f64>>>()?;
            Some((trunk_name(i), Profile::new(&sampled)?))
        })
        .collect();
    let existing = trunk
        .iter()
        .map(|(name, profile)| Sharing {
            added: None,
            name: name.clone(),
            profile,
            replaced: similar(profile, name, None, &by_size),
        })
        .filter(|sharing| !sharing.replaced.is_empty());
    // A trunk expression uses only input columns, so a subexpression that
    // uses the trunk cannot become one.
    let has_room = candidate.trunk().len() < ctx.options.max_trunk;
    let name = trunk_name(candidate.trunk().len());
    let added = found
        .iter()
        .filter(|o| has_room && o.uses.is_empty())
        .map(|o| Sharing {
            added: Some(o),
            name: name.clone(),
            profile: &o.profile,
            replaced: similar(&o.profile, &name, Some(o), &by_size),
        })
        .filter(|sharing| sharing.replaced.len() > 1);
    let sharings = existing.chain(added).collect();
    pick_weighted(rng, sharings, |s| s.saved_nodes() as f64, 1)
        .first()?
        .apply(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::Evaluation;
    use crate::mutate::Variables;
    use crate::objective::NodeCountPenalty;
    use crate::strategy::StrategyOptions;
    use crate::table::Table;
    use rand::SeedableRng;

    /// Returns a table where `s = x * y + z`, `a = s^2` and `b = 3s - 1`.
    fn table() -> Table {
        let rows: Vec<String> = (0..60)
            .map(|i| {
                let (x, y, z) = (
                    f64::from(i % 4) - 1.5,
                    f64::from(i % 5) - 2.0,
                    f64::from(i % 3) - 1.0,
                );
                let s = x * y + z;
                format!("{x},{y},{z},{},{}", s * s, 3.0 * s - 1.0)
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["a".to_string(), "b".to_string()],
            ..CsvOptions::default()
        };
        read_csv(
            format!("x,y,z,a,b\n{}", rows.join("\n")).as_bytes(),
            &options,
        )
        .unwrap()
    }

    /// Returns the result of the strategy for each of 30 seeds.
    fn share(text: &str, options: &StrategyOptions) -> Vec<Candidate> {
        let table = table();
        let evaluation = Evaluation::new(&table);
        let candidate = Candidate::parse(text, &table).unwrap();
        let ctx = Context {
            evaluation: &evaluation,
            objective: &NodeCountPenalty::default(),
            population: &[],
            options,
            variables: &Variables::of(&table),
        };
        (0..30)
            .filter_map(|seed| super::share(&candidate, &ctx, &mut SearchRng::seed_from_u64(seed)))
            .collect()
    }

    fn loss(candidate: &Candidate) -> f64 {
        Evaluation::new(&table()).loss(candidate).unwrap().total()
    }

    #[test]
    fn shares_the_same_quantity_in_different_forms() {
        let results = share(
            "a = pow(x * y + z, 2)\nb = 3 * y * x + 3 * (z - 1/3)",
            &StrategyOptions::default(),
        );
        assert!(!results.is_empty());
        results.iter().for_each(|r| {
            assert_eq!(r.trunk().len(), 1, "{r}");
            assert!(loss(r) < 1e-12, "{r}");
        });
        let whole = results
            .iter()
            .any(|r| r.trunk()[0].to_string() == "x * y + z");
        assert!(whole, "{results:?}");
    }

    #[test]
    fn uses_a_trunk_expression_that_the_trunk_has() {
        // The trunk is full, so the strategy can only use `t0`.
        let options = StrategyOptions {
            max_trunk: 1,
            ..StrategyOptions::default()
        };
        let results = share(
            "t0 = x * y + z\na = pow(t0, 2)\nb = 3 * y * x + 3 * z - 1",
            &options,
        );
        assert!(!results.is_empty());
        results.iter().for_each(|r| {
            assert_eq!(r.trunk().len(), 1, "{r}");
            assert_eq!(r.outputs()[1].variables().count(), 1, "{r}");
            assert!(loss(r) < 1e-12, "{r}");
        });
    }

    #[test]
    fn does_not_share_different_quantities() {
        let results = share("a = x * y\nb = pow(z, 2)", &StrategyOptions::default());
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn does_not_share_a_subexpression_with_a_part_of_itself() {
        // `x * y` and `2 * (x * y) + 1` have similar values, but the second
        // contains the first.
        let results = share("a = 2 * (x * y) + 1\nb = z", &StrategyOptions::default());
        assert!(results.is_empty(), "{results:?}");
    }
}
