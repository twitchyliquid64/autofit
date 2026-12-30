//! The scan of the shapes: fit an expression of each shape directly to the
//! targets, and return the best expression of each shape.
//!
//! The targets of the outputs do not change during a search, so the scan
//! runs one time, for the initial population. The loss of a shape on rows
//! that the fit does not use shows if the shape is similar to the data.
//!
//! The scan also removes a possible outer operation from the targets, such
//! as a power or a product with a column, and fits the shapes to the
//! result.

use std::sync::Arc;

use minicas::core::ast::{Binary, Node};
use minicas::stats::Batch;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use super::power::Exponent;
use super::ratio;
use super::shape::{Shape, node_cost, outer_exponents};
use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::{Evaluation, all_values, values};
use crate::expr::uses_variable;
use crate::rng::SearchRng;
use crate::table::Table;

/// The largest number of rows that the scan uses. For a table with more
/// rows, the scan uses rows at equal distances in the table.
///
/// The time of the scan increases in proportion to the number of rows, and
/// the scan runs before the first round. An expression that
/// the scan accepts has almost no error (see [`MAX_LOSS`]), so its constants
/// do not need more rows than this.
const MAX_ROWS: usize = 16384;

/// The part of the rows that gives the loss of each expression. The other
/// rows give the expression.
const TEST_FRACTION: f64 = 0.25;

/// The number of times that the scan makes expressions of one shape for
/// one output. The columns and the terms are random.
const DRAWS: usize = 6;

/// The number of times for a target with an outer operation removed.
const OUTER_DRAWS: usize = 2;

/// The largest number of columns that an outer operation can use.
const MAX_COLUMNS: usize = 4;

/// The largest loss on the test rows for a shape that the scan accepts.
///
/// A shape that is only similar to the data often has a loss from 1e-3 to
/// 1e-2. Such an expression has many nodes and few edits lead from it to the
/// correct structure, so the search is better without it.
const MAX_LOSS: f64 = 1e-6;

/// The number of times that the scan makes expressions of the other outputs
/// from a trunk expression.
const SHARED_DRAWS: usize = 30;

/// An operation that an output applies to a simpler expression `f`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Outer {
    /// The output is `f`.
    Nothing,
    /// The output is `f` to the power of the exponent.
    Power(Exponent),
    /// The output is `f` times the column.
    Times(String),
    /// The output is `f` divided by the column.
    DividedBy(String),
}

impl Outer {
    /// Returns the operations for the real columns of the batch.
    fn all(batch: &Batch) -> Vec<Self> {
        let columns = batch
            .names()
            .filter(|name| batch.column(name).is_some())
            .take(MAX_COLUMNS)
            .flat_map(|name| [Self::Times(name.into()), Self::DividedBy(name.into())]);
        [Self::Nothing]
            .into_iter()
            .chain(columns)
            .chain(outer_exponents().map(Self::Power))
            .collect()
    }

    /// Returns the batch with the values of `f` as its targets, or `None`
    /// if a row has no such value.
    fn inner(&self, batch: &Batch) -> Option<Batch> {
        let targets = batch.targets()?;
        let zip = |name: &str, f: fn(f64, f64) -> f64| {
            let column = batch.column(name)?;
            Some(targets.iter().zip(column).map(|(y, x)| f(*y, *x)).collect())
        };
        let inner: Vec<f64> = match self {
            Self::Nothing => targets.to_vec(),
            Self::Power(_) if targets.iter().any(|y| *y < 0.0) => return None,
            Self::Power(exponent) => {
                let inverse = 1.0 / exponent.value();
                targets.iter().map(|y| y.powf(inverse)).collect()
            }
            Self::Times(name) => zip(name, |y, x| y / x)?,
            Self::DividedBy(name) => zip(name, |y, x| y * x)?,
        };
        // A value that is not finite gives an error.
        batch.clone().with_targets(inner).ok()
    }

    /// Returns the output for the expression `f`.
    fn apply(&self, f: Node) -> Node {
        match self {
            Self::Nothing => f,
            Self::Power(exponent) => exponent.apply(f),
            Self::Times(name) => f * Node::var(name.as_str()),
            Self::DividedBy(name) => Binary::div(f, Node::var(name.as_str())).into(),
        }
    }
}

/// An expression for one output.
#[derive(Clone)]
struct Found {
    outer: Outer,
    inner: Node,
    /// The loss on the test rows plus the cost of the nodes.
    score: f64,
}

/// Returns the mean squared error of the expression over the batch, divided
/// by `variance`, plus the cost of its nodes. Returns `None` if a row has no
/// finite value or if the error is more than [`MAX_LOSS`].
fn score(node: &Node, batch: &Batch, variance: f64) -> Option<f64> {
    let targets = batch.targets()?;
    let sum = values(node, batch)
        .into_iter()
        .zip(targets)
        .try_fold(0.0, |sum, (value, y)| Some(sum + (value? - y).powi(2)))?;
    let loss = sum / (targets.len() as f64 * variance);
    (loss <= MAX_LOSS).then_some(loss + node_cost(node))
}

/// The rows that give the expressions and the rows that give their losses.
struct Rows<'a> {
    evaluation: &'a Evaluation,
    fit: &'a Table,
    test: &'a Table,
}

impl Rows<'_> {
    /// Returns the best expression of each shape for the output at `index`,
    /// the best shape first.
    ///
    /// The threads of the current rayon pool make the expressions of the
    /// shapes at the same time.
    fn best_shapes(&self, index: usize, rng: &mut SearchRng) -> Vec<Found> {
        let (Ok(fit), Ok(test)) = (
            self.fit.batch_for(Some(index), &[]),
            self.test.batch_for(Some(index), &[]),
        ) else {
            return Vec::new();
        };
        let variance = self.evaluation.variances()[index];
        let inner: Vec<(Outer, Batch)> = Outer::all(&fit)
            .into_iter()
            .filter_map(|outer| Some((outer.clone(), outer.inner(&fit)?)))
            .collect();
        if inner.is_empty() {
            return Vec::new();
        }
        // One unit of work for each shape and each outer operation, with
        // the seed of its own generator. The seeds come from `rng` in the
        // order of the units, and `collect` keeps that order, so the
        // result does not depend on the number of threads.
        let units: Vec<(Shape, &Outer, &Batch, u64)> = Shape::ALL
            .iter()
            .flat_map(|shape| {
                inner
                    .iter()
                    .map(move |(outer, batch)| (*shape, outer, batch))
            })
            .map(|(shape, outer, batch)| (shape, outer, batch, rng.random()))
            .collect();
        let best: Vec<Option<Found>> = units
            .par_iter()
            .map(|(shape, outer, batch, seed)| {
                let mut rng = SearchRng::seed_from_u64(*seed);
                let draws = match outer {
                    Outer::Nothing => DRAWS,
                    _ => OUTER_DRAWS,
                };
                (0..draws)
                    .flat_map(|_| shape.expressions(batch, &mut rng))
                    .filter_map(|inner| {
                        let node = outer.apply(inner.clone());
                        Some(Found {
                            outer: (*outer).clone(),
                            inner,
                            score: score(&node, &test, variance)?,
                        })
                    })
                    .min_by(|a, b| a.score.total_cmp(&b.score))
            })
            .collect();
        // The units of one shape are next to each other.
        let mut found: Vec<Found> = best
            .chunks(inner.len())
            .filter_map(|shape| {
                shape
                    .iter()
                    .flatten()
                    .min_by(|a, b| a.score.total_cmp(&b.score))
                    .cloned()
            })
            .collect();
        found.sort_by(|a, b| a.score.total_cmp(&b.score));
        found
    }

    /// Returns the best ratio of two sums for the output at `index` that
    /// uses the values of `shared`, with its score.
    fn with_shared(&self, index: usize, shared: &Node, rng: &mut SearchRng) -> Option<(Node, f64)> {
        let batch = |table: &Table| {
            let inputs = table.batch_for(None, &[]).ok()?;
            let column = all_values(shared, &inputs)?;
            table
                .batch_for(Some(index), &[(trunk_name(0), column)])
                .ok()
        };
        let (fit, test) = (batch(self.fit)?, batch(self.test)?);
        let variance = self.evaluation.variances()[index];
        (0..SHARED_DRAWS)
            .flat_map(|_| ratio::expressions(ratio::Kind::Ratio, &fit, rng))
            .filter(|node| uses_variable(node, &trunk_name(0)))
            .filter_map(|node| {
                let score = score(&node, &test, variance)?;
                Some((node, score))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// Returns at most `count` candidates, the best one first. For a table with
/// one output, each candidate has a different shape. The list is empty if no
/// shape has a loss of at most [`MAX_LOSS`].
///
/// For a table with several outputs, the inner expression of one output is
/// a trunk expression. Each other output is a ratio of two sums that uses
/// the trunk expression, or its own best shape if that is better. An output
/// with neither is a constant.
pub(crate) fn scan(evaluation: &Evaluation, count: usize, rng: &mut SearchRng) -> Vec<Candidate> {
    if count == 0 {
        return Vec::new();
    }
    let sampled =
        (evaluation.table().rows() > MAX_ROWS).then(|| evaluation.table().subsample(MAX_ROWS));
    let table = sampled.as_ref().unwrap_or_else(|| evaluation.table());
    // A table with very few rows has no test rows. The same rows then give
    // the expressions and their losses.
    let split = table.split(TEST_FRACTION, rng.random()).ok();
    let (fit, test) = split
        .as_ref()
        .map_or((table, table), |(fit, test)| (fit, test));
    let rows = Rows {
        evaluation,
        fit,
        test,
    };
    let names = table.output_names();
    let outputs: Vec<Vec<Found>> = (0..names.len())
        .map(|index| rows.best_shapes(index, rng))
        .collect();
    let mut candidates: Vec<(usize, f64, Candidate)> = outputs
        .iter()
        .enumerate()
        .flat_map(|(source, found)| found.iter().map(move |f| (source, f)))
        .map(|(source, found)| {
            if names.len() == 1 {
                let node = found.outer.apply(found.inner.clone());
                let candidate = Candidate::from_parts(Vec::new(), vec![node], Arc::clone(&names));
                return (0, found.score, candidate);
            }
            let nodes: Vec<Option<(Node, f64)>> = outputs
                .iter()
                .enumerate()
                .map(|(index, own)| {
                    if index == source {
                        let node = found.outer.apply(Node::var(trunk_name(0)));
                        return Some((node, found.score));
                    }
                    let own = own
                        .first()
                        .map(|own| (own.outer.apply(own.inner.clone()), own.score));
                    rows.with_shared(index, &found.inner, rng)
                        .into_iter()
                        .chain(own)
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                })
                .collect();
            let missing = nodes.iter().filter(|node| node.is_none()).count();
            let score = nodes.iter().flatten().map(|(_, score)| score).sum();
            let nodes = nodes
                .into_iter()
                .map(|found| found.map_or_else(|| Node::constant(1), |(node, _)| node))
                .collect();
            let trunk = vec![found.inner.clone()];
            (
                missing,
                score,
                Candidate::from_parts(trunk, nodes, Arc::clone(&names)),
            )
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    candidates
        .into_iter()
        .take(count)
        .map(|(.., candidate)| candidate)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use rand::SeedableRng;

    /// Returns the evaluation of a table with 100 random rows. See
    /// [`evaluation_of`].
    fn evaluation(outputs: &[&str], f: impl Fn(f64, f64, &mut SearchRng) -> String) -> Evaluation {
        evaluation_of(100, outputs, f)
    }

    /// Returns the evaluation of a table with `count` random rows, the
    /// columns `a` and `b` with values from 0.2 to 2, and the outputs of `f`.
    fn evaluation_of(
        count: usize,
        outputs: &[&str],
        f: impl Fn(f64, f64, &mut SearchRng) -> String,
    ) -> Evaluation {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: String = (0..count)
            .map(|_| {
                let (a, b) = (rng.random_range(0.2..2.0), rng.random_range(0.2..2.0));
                format!("{a},{b},{}\n", f(a, b, &mut rng))
            })
            .collect();
        let options = CsvOptions {
            outputs: outputs.iter().map(|name| name.to_string()).collect(),
            ..CsvOptions::default()
        };
        let text = format!("a,b,{}\n{rows}", outputs.join(","));
        Evaluation::new(&read_csv(text.as_bytes(), &options).unwrap())
    }

    /// Returns the lowest loss of the candidates of the scan.
    fn best_loss(evaluation: &Evaluation) -> f64 {
        scan(evaluation, 6, &mut SearchRng::seed_from_u64(2))
            .iter()
            .filter_map(|candidate| evaluation.loss(candidate).ok())
            .map(|loss| loss.total())
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn finds_a_shape_below_an_outer_operation() {
        let evaluation = evaluation(&["y"], |a, b, _| ((a / b).min(1.5) + b).to_string());
        let loss = best_loss(&evaluation);
        assert!(loss < 1e-9, "{loss}");
    }

    #[test]
    fn finds_a_shape_in_a_table_with_more_rows_than_the_scan_uses() {
        let evaluation = evaluation_of(3 * MAX_ROWS, &["y"], |a, b, _| (a / b + b).to_string());
        let loss = best_loss(&evaluation);
        assert!(loss < 1e-9, "{loss}");
    }

    #[test]
    fn finds_a_shared_expression_that_is_not_an_output() {
        let evaluation = evaluation(&["u", "v"], |a, b, _| {
            let shared = a.max(b) + b;
            format!("{},{}", shared * a, shared * shared - b)
        });
        let loss = best_loss(&evaluation);
        assert!(loss < 1e-9, "{loss}");
    }

    #[test]
    fn finds_a_ratio_of_roots() {
        let evaluation = evaluation(&["y"], |a, b, _| (a.sqrt() / (1.0 + b.cbrt())).to_string());
        let loss = best_loss(&evaluation);
        assert!(loss < 1e-9, "{loss}");
    }

    #[test]
    fn returns_no_candidate_for_random_targets() {
        let evaluation = evaluation(&["y"], |_, _, rng| rng.random_range(0.0..1.0).to_string());
        let found = scan(&evaluation, 6, &mut SearchRng::seed_from_u64(2));
        assert!(found.is_empty());
    }
}
