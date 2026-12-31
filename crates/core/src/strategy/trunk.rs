//! The `Hoist` strategy: move a subexpression that occurs two times into a
//! trunk expression that the outputs share.

use std::collections::BTreeMap;

use minicas::core::Path;
use minicas::core::ast::{Node, NodeIndex};
use minicas::stats::StructureKey;
use rand::seq::IndexedRandom;

use super::Context;
use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::values;
use crate::expr::{affine, is_real, node_count};
use crate::linalg::LinearFit;
use crate::rng::SearchRng;
use crate::table::is_trunk_name;

/// The smallest number of nodes of a subexpression that a hoist moves into
/// the trunk.
const MIN_HOIST_NODES: usize = 3;

/// Returns true if the expression uses a trunk expression.
fn uses_trunk(node: &Node) -> bool {
    node.variables().any(|var| is_trunk_name(var.ident()))
}

/// Returns the least squares fit `(offset, scale)` of
/// `b ≈ offset + scale * a` over the rows where both have a value, or
/// `None` if `a` has no variance or the fit is not finite.
fn affine_fit(a: &[Option<f64>], b: &[Option<f64>]) -> Option<(f64, f64)> {
    let (xs, ys): (Vec<f64>, Vec<f64>) = a.iter().zip(b).filter_map(|(x, y)| x.zip(*y)).unzip();
    LinearFit::of([&xs], &ys).map(|fit| {
        let [scale] = fit.scales;
        (fit.offset, scale)
    })
}

/// Moves a subexpression with at least 3 nodes whose structure occurs two
/// or more times in the outputs into a new trunk expression. The first
/// occurrence becomes the trunk expression. Each occurrence becomes
/// `scale * t + offset`, with the least squares fit of its values to the
/// values of the trunk expression, so the outputs keep their values where
/// the copies differ only by an offset and a scale. The joint fit then
/// finds the constants that the outputs share.
pub(super) fn hoist(
    candidate: &Candidate,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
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
                    && node_count(part) >= MIN_HOIST_NODES;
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
                    affine(scale, variable, offset)
                }
                _ => variable,
            };
            if let Some(target) = outputs[*output].get_mut(path.iter()) {
                *target = replacement;
            }
            outputs
        },
    );
    Some(candidate.with_parts(candidate.trunk_with(trunk_expression), outputs))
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
            whole: &evaluation,
            objective: &objective,
            population: &[],
            options: &options,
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
    fn hoist_does_not_apply_when_no_structure_occurs_twice() {
        let table = table();
        let candidate = Candidate::parse("a = x * y + z\nb = 2 * x - 1", &table).unwrap();
        let hoisted = with_context(&table, |ctx| {
            (0..10)
                .filter_map(|seed| hoist(&candidate, ctx, &mut SearchRng::seed_from_u64(seed)))
                .collect::<Vec<_>>()
        });
        assert!(hoisted.is_empty(), "{hoisted:?}");
    }
}
