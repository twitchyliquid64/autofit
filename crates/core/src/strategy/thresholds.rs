//! The `Thresholds` strategy: move the constants of comparisons.

use minicas::core::ast::{BinaryOp, Node};
use minicas::stats::{BatchTrace, Loss, tune_thresholds};

use super::{Context, Offspring, Site};
use crate::candidate::Candidate;
use crate::evaluate::Evaluation;

/// Returns true if the expression contains a comparison.
fn has_comparison(node: &Node) -> bool {
    node.as_binary()
        .is_some_and(|binary| matches!(binary.op(), BinaryOp::Cmp(_)))
        || node.children().any(has_comparison)
}

/// Returns the candidate with the best threshold proposal for the
/// expression at the site applied, or `None` if the expression has no
/// comparison or no proposal decreases the loss.
fn tune(candidate: &Candidate, site: Site, evaluation: &Evaluation) -> Option<Candidate> {
    let node = site.node(candidate);
    if !has_comparison(node) {
        return None;
    }
    let batch = site.batch(candidate, evaluation)?;
    let trace = BatchTrace::collect(node, &batch);
    // The proposals are in the order of their gain, largest first.
    tune_thresholds(&trace, Loss::SquaredError)
        .ok()?
        .first()
        .filter(|best| best.gain().is_some_and(|gain| gain > 0.0))
        .and_then(|best| best.apply(node))
        .map(|tuned| site.replace(candidate, tuned))
}

/// Returns the candidate with the best threshold proposal of each
/// expression applied, or `None` if no expression changes.
pub(crate) fn tune_all(candidate: &Candidate, evaluation: &Evaluation) -> Option<Candidate> {
    Site::all(candidate).fold(None, |tuned, site| {
        tune(tuned.as_ref().unwrap_or(candidate), site, evaluation).or(tuned)
    })
}

/// Returns the candidate with the thresholds of one expression tuned, or
/// nothing if no threshold changes.
pub(super) fn propose(candidate: &Candidate, site: Site, ctx: &Context<'_>) -> Vec<Offspring> {
    tune(candidate, site, ctx.evaluation)
        .map(Offspring::normal)
        .into_iter()
        .collect()
}
