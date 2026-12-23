//! The `Affine` strategy: add an offset and a scale to a subexpression.

use minicas::stats::affine_corrections;

use super::{Context, Offspring, Site, pick_weighted};
use crate::candidate::Scored;
use crate::rng::SearchRng;

/// The smallest predicted decrease of the mean loss for a proposal.
const MIN_GAIN: f64 = 1e-6;

/// Returns candidates with an affine correction of a subexpression of one
/// expression. The proposals are chosen at random, with a probability in
/// proportion to the predicted gain.
pub(super) fn propose(
    member: &Scored,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let Some(stats) = site.stats(member, ctx.evaluation) else {
        return Vec::new();
    };
    let candidate = member.candidate();
    let node = site.node(candidate);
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
    .map(|changed| Offspring::normal(site.replace(candidate, changed)))
    .collect()
}
