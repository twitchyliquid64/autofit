//! The `Thresholds` strategy: move the constants of comparisons.

use minicas::stats::{BatchTrace, Loss, tune_thresholds};

use super::{Context, Offspring};
use crate::candidate::Candidate;

/// Returns the candidate with the best threshold proposal of one output
/// applied, or nothing if the output has no comparison or no proposal
/// decreases the loss.
pub(super) fn propose(candidate: &Candidate, output: usize, ctx: &Context<'_>) -> Vec<Offspring> {
    let Ok(batches) = ctx.evaluation.batches(candidate) else {
        return Vec::new();
    };
    let node = &candidate.outputs()[output];
    let trace = BatchTrace::collect(node, &batches[output]);
    let Ok(proposals) = tune_thresholds(&trace, Loss::SquaredError) else {
        return Vec::new();
    };
    // The proposals are in the order of their gain, largest first.
    proposals
        .first()
        .filter(|best| best.gain().is_some_and(|gain| gain > 0.0))
        .and_then(|best| best.apply(node))
        .map(|tuned| vec![Offspring::normal(candidate.with_output(output, tuned))])
        .unwrap_or_default()
}
