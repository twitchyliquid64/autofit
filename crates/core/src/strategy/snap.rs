//! The `Snap` strategy: replace constants with simple fractions.

use minicas::stats::{SnapOptions, snap_constants};

use super::{Context, Offspring};
use crate::candidate::Candidate;

/// The increase of the mean loss that the strategy accepts. A model that
/// fits the data with no error has a loss of almost zero, so a snap must
/// be able to increase it by the rounding error.
const MAX_INCREASE: f64 = 1e-9;

/// Returns the candidate with the constants of one output replaced by
/// simple fractions where the loss stays almost the same, or nothing if no
/// constant changes.
pub(super) fn propose(candidate: &Candidate, output: usize, ctx: &Context<'_>) -> Vec<Offspring> {
    let Ok(batches) = ctx.evaluation.batches(candidate) else {
        return Vec::new();
    };
    let node = &candidate.outputs()[output];
    let options = SnapOptions {
        max_increase: MAX_INCREASE,
        ..SnapOptions::default()
    };
    match snap_constants(node, &batches[output], &options) {
        Ok(report) if !report.snaps.is_empty() => {
            vec![Offspring::normal(
                candidate.with_output(output, report.expr),
            )]
        }
        _ => Vec::new(),
    }
}
