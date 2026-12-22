//! The `Prune` strategy: remove the parts of an expression that the data
//! does not use.

use minicas::stats::{ExprStats, Loss, PruneOptions, prune};

use super::{Context, Offspring};
use crate::candidate::Candidate;

/// Returns the candidate with every prune proposal of one output applied,
/// or nothing if there is no proposal. The proposals of one call to
/// `prune` do not overlap, so all of them apply.
pub(super) fn propose(candidate: &Candidate, output: usize, ctx: &Context<'_>) -> Vec<Offspring> {
    let Ok(batches) = ctx.evaluation.batches(candidate) else {
        return Vec::new();
    };
    let node = &candidate.outputs()[output];
    let stats = ExprStats::collect(node, &batches[output], Loss::SquaredError);
    let proposals = prune(node, &stats, &PruneOptions::default())
        .expect("the statistics are of the expression, so they are not stale");
    if proposals.is_empty() {
        return Vec::new();
    }
    proposals
        .iter()
        .try_fold(node.clone(), |node, proposal| proposal.apply(&node))
        .map(|pruned| vec![Offspring::normal(candidate.with_output(output, pruned))])
        .unwrap_or_default()
}
