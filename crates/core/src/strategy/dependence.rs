//! The `Dependence` strategy: make a subexpression depend on a column of
//! the table.

use minicas::stats::{DependenceOptions, dependences};

use super::{Context, Offspring, Site, pick_weighted};
use crate::candidate::Candidate;
use crate::rng::SearchRng;

/// Returns candidates with a new dependence of one expression on a column.
/// The dependences with a positive advantage are chosen at random, with a
/// probability in proportion to the advantage.
pub(super) fn propose(
    candidate: &Candidate,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    let node = site.node(candidate);
    let Ok(found) = dependences(node, &batch, &DependenceOptions::default()) else {
        return Vec::new();
    };
    let useful: Vec<_> = found.into_iter().filter(|d| d.advantage() > 0.0).collect();
    pick_weighted(
        rng,
        useful,
        |d| d.advantage(),
        ctx.options.proposals_per_strategy,
    )
    .iter()
    .filter_map(|d| d.proposal.apply(node))
    .map(|changed| Offspring::normal(site.replace(candidate, changed)))
    .collect()
}
