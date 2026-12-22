//! The `Split` strategy: make an output a piecewise function where the
//! mean residual changes sign.

use minicas::core::ast::{Binary, Node, Piecewise};
use minicas::stats::{ExprStats, Loss, residual_splits};

use super::{Context, Offspring, pick_weighted};
use crate::candidate::Candidate;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// Returns candidates where one output `e` becomes
/// `{e + c1 if v < a; otherwise e + c2}`, for a node `v` and a value `a`
/// where the mean residual changes sign. `c1` and `c2` start at the mean
/// residuals below and above `a`. The splits are chosen at random, with a
/// probability in proportion to their gain.
pub(super) fn propose(
    candidate: &Candidate,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let Ok(batches) = ctx.evaluation.batches(candidate) else {
        return Vec::new();
    };
    let node = &candidate.outputs()[output];
    let stats = ExprStats::collect(node, &batches[output], Loss::SquaredError);
    let splits = residual_splits(&stats)
        .into_iter()
        .filter(|s| s.gain > 0.0 && s.at.is_finite() && s.below.is_finite() && s.above.is_finite())
        .collect();
    pick_weighted(rng, splits, |s| s.gain, ctx.options.proposals_per_strategy)
        .iter()
        .filter_map(|split| {
            let value = stats.index().node(node, split.id)?.clone();
            let condition = Binary::lt(value, constant(split.at));
            let below = Binary::add(node.clone(), constant(split.below));
            let above = Binary::add(node.clone(), constant(split.above));
            let piecewise = Piecewise::new(vec![(below.into(), condition.into())], above.into());
            Some(Offspring::normal(
                candidate.with_output(output, Node::from(piecewise)),
            ))
        })
        .collect()
}
