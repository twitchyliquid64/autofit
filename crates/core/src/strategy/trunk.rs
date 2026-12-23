//! The `Trunk` strategy: moves that add, remove or change the trunk
//! expressions that the outputs share.

use std::collections::BTreeMap;

use minicas::core::Path;
use minicas::core::ast::{Binary, Node, NodeIndex, Order};
use minicas::stats::StructureKey;
use rand::seq::{IndexedRandom, SliceRandom};

use super::{Context, Offspring};
use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::values;
use crate::finish::drop_unused_trunk;
use crate::mutate::{constant, is_real, mutate, random_expression};
use crate::rng::SearchRng;
use crate::table::is_trunk_name;

/// The smallest number of nodes of a subexpression that a hoist moves into
/// the trunk.
const MIN_HOIST_NODES: usize = 3;

/// The coefficient of a new trunk expression in an output. It is small, so
/// the output starts close to its value before the move, but not zero,
/// because the simplification removes a term of zero.
const NEW_COEFFICIENT: f64 = 1.0 / 1024.0;

/// The number of random edits to try for a trunk expression.
const ATTEMPTS: usize = 10;

/// One move of the strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Move {
    /// Move a subexpression that occurs more than once into a new trunk
    /// expression.
    Hoist,
    /// Replace each use of a trunk expression with the expression.
    Inline,
    /// Add a random trunk expression and a small multiple of it to an
    /// output.
    New,
    /// Make a random edit to a trunk expression.
    Mutate,
}

/// Every move. The strategy tries them in a random order and returns the
/// first result.
const MOVES: [Move; 4] = [Move::Hoist, Move::Inline, Move::New, Move::Mutate];

/// Returns the result of a random move that applies to the candidate, or
/// nothing if no move applies.
pub(super) fn propose(
    candidate: &Candidate,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let mut moves = MOVES;
    moves.shuffle(rng);
    moves
        .iter()
        .find_map(|m| match m {
            Move::Hoist => hoist(candidate, ctx, rng),
            Move::Inline => inline(candidate, rng),
            Move::New => new(candidate, ctx, rng),
            Move::Mutate => mutate_trunk(candidate, ctx, rng),
        })
        .map(|changed| vec![Offspring::normal(changed)])
        .unwrap_or_default()
}

/// Returns true if the expression uses a trunk expression.
fn uses_trunk(node: &Node) -> bool {
    node.variables().any(|var| is_trunk_name(var.ident()))
}

/// Returns the least squares fit `(offset, scale)` of
/// `b ≈ offset + scale * a` over the rows where both have a value, or
/// `None` if `a` has no variance or the fit is not finite.
fn affine_fit(a: &[Option<f64>], b: &[Option<f64>]) -> Option<(f64, f64)> {
    let pairs: Vec<(f64, f64)> = a.iter().zip(b).filter_map(|(x, y)| x.zip(*y)).collect();
    let count = pairs.len() as f64;
    let (mean_a, mean_b) = pairs.iter().fold((0.0, 0.0), |(sa, sb), (x, y)| {
        (sa + x / count, sb + y / count)
    });
    let (covariance, variance) = pairs.iter().fold((0.0, 0.0), |(c, v), (x, y)| {
        (
            c + (x - mean_a) * (y - mean_b),
            v + (x - mean_a) * (x - mean_a),
        )
    });
    (variance > 0.0)
        .then(|| {
            let scale = covariance / variance;
            (mean_b - scale * mean_a, scale)
        })
        .filter(|(offset, scale)| offset.is_finite() && scale.is_finite())
}

/// Moves a subexpression with at least 3 nodes whose structure occurs two
/// or more times in the outputs into a new trunk expression. The first
/// occurrence becomes the trunk expression. Each occurrence becomes
/// `scale * t + offset`, with the least squares fit of its values to the
/// values of the trunk expression, so the outputs keep their values where
/// the copies differ only by an offset and a scale. The joint fit then
/// finds the constants that the outputs share.
fn hoist(candidate: &Candidate, ctx: &Context<'_>, rng: &mut SearchRng) -> Option<Candidate> {
    if candidate.trunk().len() >= ctx.options.max_trunk {
        return None;
    }
    // Each occurrence: the output, the path and the subexpression, by
    // structure key. A `BTreeMap` keeps the order of the keys fixed.
    let groups = candidate.outputs().iter().enumerate().fold(
        BTreeMap::<StructureKey, Vec<(usize, Path, &Node)>>::new(),
        |mut groups, (output, node)| {
            let index = NodeIndex::new(node);
            index.ids().for_each(|id| {
                let Some(part) = index.node(node, id) else {
                    return;
                };
                let eligible = is_real(part)
                    && part.as_const().is_none()
                    && !uses_trunk(part)
                    && NodeIndex::new(part).node_count() >= MIN_HOIST_NODES;
                if let (true, Some(path)) = (eligible, index.path(id)) {
                    groups.entry(StructureKey::of(part)).or_default().push((
                        output,
                        path.clone(),
                        part,
                    ));
                }
            });
            groups
        },
    );
    let shared: Vec<&Vec<(usize, Path, &Node)>> =
        groups.values().filter(|group| group.len() > 1).collect();
    let group = *shared.choose(rng)?;
    let (_, _, first) = group.first()?;
    let trunk_expression = (*first).clone();
    let name = trunk_name(candidate.trunk().len());
    let inputs = ctx.evaluation.inputs();
    let first_values = values(first, inputs);
    let outputs = group.iter().fold(
        candidate.outputs().to_vec(),
        |mut outputs, (output, path, part)| {
            let variable = Node::var(name.as_str());
            let replacement = match affine_fit(&first_values, &values(part, inputs)) {
                Some((offset, scale)) if (offset, scale) != (0.0, 1.0) => {
                    Binary::add(Binary::mul(constant(scale), variable), constant(offset)).into()
                }
                _ => variable,
            };
            if let Some(target) = outputs[*output].get_mut(path.iter()) {
                *target = replacement;
            }
            outputs
        },
    );
    let trunk = candidate
        .trunk()
        .iter()
        .cloned()
        .chain(std::iter::once(trunk_expression))
        .collect();
    Some(Candidate::from_parts(
        trunk,
        outputs,
        candidate.shared_names().clone(),
    ))
}

/// Replaces each use of a random trunk expression with the expression and
/// removes the trunk expression.
fn inline(candidate: &Candidate, rng: &mut SearchRng) -> Option<Candidate> {
    let indices: Vec<usize> = (0..candidate.trunk().len()).collect();
    let chosen = *indices.choose(rng)?;
    let name = trunk_name(chosen);
    let expression = &candidate.trunk()[chosen];
    let outputs = candidate
        .outputs()
        .iter()
        .map(|output| {
            let mut output = output.clone();
            output.walk_mut(Order::Pre, &mut |n| {
                if n.as_var().is_some_and(|var| var.ident() == name) {
                    *n = expression.clone();
                }
            });
            output
        })
        .collect();
    let inlined = Candidate::from_parts(
        candidate.trunk().to_vec(),
        outputs,
        candidate.shared_names().clone(),
    );
    Some(drop_unused_trunk(&inlined))
}

/// Adds a random trunk expression with a variable, and adds a small
/// multiple of it to a random output.
fn new(candidate: &Candidate, ctx: &Context<'_>, rng: &mut SearchRng) -> Option<Candidate> {
    if candidate.trunk().len() >= ctx.options.max_trunk {
        return None;
    }
    let expression = (0..ATTEMPTS)
        .map(|_| random_expression(rng, ctx.variables, 2))
        .find(|node| node.variables().next().is_some())?;
    let name = trunk_name(candidate.trunk().len());
    let outputs: Vec<usize> = (0..candidate.outputs().len()).collect();
    let output = *outputs.choose(rng)?;
    let term = Binary::mul(constant(NEW_COEFFICIENT), Node::var(name.as_str()));
    let changed = Binary::add(candidate.outputs()[output].clone(), term).into();
    let trunk = candidate
        .trunk()
        .iter()
        .cloned()
        .chain(std::iter::once(expression))
        .collect();
    let mut outputs = candidate.outputs().to_vec();
    outputs[output] = changed;
    Some(Candidate::from_parts(
        trunk,
        outputs,
        candidate.shared_names().clone(),
    ))
}

/// Makes a random edit to a random trunk expression. The edit uses only
/// the input columns.
fn mutate_trunk(
    candidate: &Candidate,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let indices: Vec<usize> = (0..candidate.trunk().len()).collect();
    let chosen = *indices.choose(rng)?;
    let edited = (0..ATTEMPTS).find_map(|_| {
        mutate(
            rng,
            &candidate.trunk()[chosen],
            ctx.variables,
            ctx.options.max_nodes,
        )
    })?;
    let mut trunk = candidate.trunk().to_vec();
    trunk[chosen] = edited;
    Some(Candidate::from_parts(
        trunk,
        candidate.outputs().to_vec(),
        candidate.shared_names().clone(),
    ))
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

    fn table() -> Table {
        let rows: Vec<String> = (0..20)
            .map(|i| {
                let (x, y, z) = (f64::from(i % 4), f64::from(i % 5) - 2.0, f64::from(i) / 4.0);
                format!("{x},{y},{z},{},{}", x * y + z, 2.0 * x * y - 1.0)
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

    /// Runs `f` with a context for the table.
    fn with_context<T>(table: &Table, f: impl FnOnce(&Context<'_>) -> T) -> T {
        let evaluation = Evaluation::new(table);
        let objective = NodeCountPenalty::default();
        let options = StrategyOptions::default();
        let variables = Variables::of(table);
        f(&Context {
            evaluation: &evaluation,
            objective: &objective,
            population: &[],
            options: &options,
            weights: &options.weights,
            variables: &variables,
        })
    }

    #[test]
    fn hoist_moves_a_shared_subexpression_into_the_trunk() {
        let table = table();
        let candidate = Candidate::parse("a = x * y + z\nb = 2 * (x * y) - 1", &table).unwrap();
        let hoisted = with_context(&table, |ctx| {
            hoist(&candidate, ctx, &mut SearchRng::seed_from_u64(0))
        })
        .unwrap();
        assert_eq!(hoisted.trunk().len(), 1);
        assert_eq!(hoisted.trunk()[0].to_string(), "x * y");
        let loss = Evaluation::new(&table).loss(&hoisted).unwrap().total();
        assert!(loss < 1e-12, "{hoisted} has the loss {loss}");
    }

    #[test]
    fn inline_removes_the_trunk_and_keeps_the_values() {
        let table = table();
        let candidate = Candidate::parse("t0 = x * y\na = t0 + z\nb = 2t0 - 1", &table).unwrap();
        let inlined = inline(&candidate, &mut SearchRng::seed_from_u64(0)).unwrap();
        assert!(inlined.trunk().is_empty());
        let loss = Evaluation::new(&table).loss(&inlined).unwrap().total();
        assert!(loss < 1e-12, "{inlined} has the loss {loss}");
    }

    #[test]
    fn new_adds_a_used_trunk_expression() {
        let table = table();
        let candidate = Candidate::parse("a = x\nb = y", &table).unwrap();
        let changed = with_context(&table, |ctx| {
            new(&candidate, ctx, &mut SearchRng::seed_from_u64(0))
        })
        .unwrap();
        assert_eq!(changed.trunk().len(), 1);
        assert_eq!(drop_unused_trunk(&changed), changed);
    }
}
