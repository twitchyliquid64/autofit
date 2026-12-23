//! The `Prune` strategy: remove the parts of an expression that the data
//! does not use.

use minicas::stats::{PruneOptions, prune};

use super::{Context, Offspring, Site};
use crate::candidate::Scored;

/// Returns the candidate with every prune proposal of one expression applied,
/// or nothing if there is no proposal. The proposals of one call to
/// `prune` do not overlap, so all of them apply.
pub(super) fn propose(member: &Scored, site: Site, ctx: &Context<'_>) -> Vec<Offspring> {
    let Some(stats) = site.stats(member, ctx.evaluation) else {
        return Vec::new();
    };
    let candidate = member.candidate();
    let node = site.node(candidate);
    let proposals = prune(node, &stats, &PruneOptions::default())
        .expect("the statistics are of the expression, so they are not stale");
    if proposals.is_empty() {
        return Vec::new();
    }
    proposals
        .iter()
        .try_fold(node.clone(), |node, proposal| proposal.apply(&node))
        .map(|pruned| vec![Offspring::normal(site.replace(candidate, pruned))])
        .unwrap_or_default()
}
