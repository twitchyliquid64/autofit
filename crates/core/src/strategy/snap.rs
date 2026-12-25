//! The `Snap` strategy: replace constants with simple fractions.

use minicas::stats::{SnapOptions, snap_constants};

use super::{Context, Site};
use crate::candidate::Candidate;

/// The increase of the mean loss that the strategy accepts. A model that
/// fits the data with no error has a loss of almost zero, so a snap must
/// be able to increase it by the rounding error.
const MAX_INCREASE: f64 = 1e-9;

/// Returns the candidate with the constants of one expression replaced by
/// simple fractions where the loss stays almost the same, or `None` if no
/// constant changes.
pub(super) fn propose(candidate: &Candidate, site: Site, ctx: &Context<'_>) -> Option<Candidate> {
    let batch = site.batch(candidate, ctx.evaluation)?;
    let options = SnapOptions {
        max_increase: MAX_INCREASE,
        ..SnapOptions::default()
    };
    let report = snap_constants(site.node(candidate), &batch, &options).ok()?;
    (!report.snaps.is_empty()).then(|| site.replace(candidate, report.expr))
}
