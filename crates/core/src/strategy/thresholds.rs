//! The `Thresholds` strategy: move the constants of comparisons.

use minicas::stats::{BatchTrace, Loss, tune_thresholds};

use super::{Context, Offspring, Site};
use crate::candidate::Candidate;

/// Returns the candidate with the best threshold proposal of one
/// expression applied, or nothing if the expression has no comparison or
/// no proposal decreases the loss.
pub(super) fn propose(candidate: &Candidate, site: Site, ctx: &Context<'_>) -> Vec<Offspring> {
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    let node = site.node(candidate);
    let trace = BatchTrace::collect(node, &batch);
    let Ok(proposals) = tune_thresholds(&trace, Loss::SquaredError) else {
        return Vec::new();
    };
    // The proposals are in the order of their gain, largest first.
    proposals
        .first()
        .filter(|best| best.gain().is_some_and(|gain| gain > 0.0))
        .and_then(|best| best.apply(node))
        .map(|tuned| vec![Offspring::normal(site.replace(candidate, tuned))])
        .unwrap_or_default()
}
