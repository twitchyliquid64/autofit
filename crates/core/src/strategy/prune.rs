//! The `Prune` strategy: remove the parts of an expression that the data
//! does not use.

use minicas::stats::{PruneOptions, prune};

use super::{Context, Site};
use crate::candidate::{Candidate, Scored};

/// Returns the candidate with every prune proposal of one expression applied,
/// or `None` if there is no proposal. The proposals of one call to
/// `prune` do not overlap, so all of them apply.
pub(super) fn propose(member: &Scored, site: Site, ctx: &Context<'_>) -> Option<Candidate> {
    let stats = site.stats(member, ctx.evaluation)?;
    let candidate = member.candidate();
    let node = site.node(candidate);
    let proposals = prune(node, &stats, &PruneOptions::default())
        .expect("the statistics are of the expression, so they are not stale");
    if proposals.is_empty() {
        return None;
    }
    let pruned = proposals
        .iter()
        .try_fold(node.clone(), |node, proposal| proposal.apply(&node))?;
    Some(site.replace(candidate, pruned))
}
