//! The `Affine` strategy: add an offset and a scale to a subexpression.

use minicas::stats::{ExprStats, Loss, affine_corrections};

use super::{Context, Offspring, pick_weighted};
use crate::candidate::Candidate;
use crate::rng::SearchRng;

/// The smallest predicted decrease of the mean loss for a proposal.
const MIN_GAIN: f64 = 1e-6;

/// Returns candidates with an affine correction of a subexpression of one
/// output. The proposals are chosen at random, with a probability in
/// proportion to the predicted gain.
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
    let proposals = affine_corrections(node, &stats, MIN_GAIN)
        .expect("the statistics are of the expression, so they are not stale");
    pick_weighted(
        rng,
        proposals,
        |p| p.gain().unwrap_or(0.0),
        ctx.options.proposals_per_strategy,
    )
    .iter()
    .filter_map(|p| p.apply(node))
    .map(|changed| Offspring::normal(candidate.with_output(output, changed)))
    .collect()
}
