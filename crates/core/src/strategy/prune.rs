//! The `Prune` strategy: remove the parts of an expression that the data
//! does not use.

use minicas::core::ast::Node;
use minicas::stats::{ExprStats, PruneOptions, prune};

use super::{Context, Site};
use crate::candidate::{Candidate, Scored};
use crate::expr::{constant, replace_at};

/// The largest spread of the values of an embedding, relative to their
/// largest magnitude, for which [`flatten`] replaces the embedding with a
/// constant.
///
/// The limit only selects the embeddings to try. The score of the new
/// candidate decides: a constant has 3 nodes fewer than an embedding, and
/// the fit calculates the constants again.
const FLAT_SPREAD: f64 = 0.1;

/// Returns the expression with every prune proposal applied, or `None` if
/// there is no proposal. The proposals of one call to `prune` do not
/// overlap, so all of them apply.
fn pruned(node: &Node, stats: &ExprStats) -> Option<Node> {
    let proposals = prune(node, stats, &PruneOptions::default())
        .expect("the statistics are of the expression, so they are not stale");
    if proposals.is_empty() {
        return None;
    }
    proposals
        .iter()
        .try_fold(node.clone(), |node, proposal| proposal.apply(&node))
}

/// Returns the expression with each embedding of almost equal constants
/// replaced by one constant, or `None` if there is no such embedding.
///
/// An embedding is replaced if each entry is a constant and the spread of
/// its values over the samples is at most [`FLAT_SPREAD`] of their largest
/// magnitude. The constant is the mean of the values. The values of the
/// samples, and not the entries, give the spread, because an entry of a
/// variant that no sample has can have any value.
///
/// minicas `prune` gives no proposal for an embedding, and the
/// simplification replaces an embedding only if its entries are equal.
fn flatten(node: &Node, stats: &ExprStats) -> Option<Node> {
    let flat: Vec<_> = stats
        .iter()
        .filter(|(_, node_stats)| node_stats.reached() > 0 && node_stats.error_count() == 0)
        .filter_map(|(id, node_stats)| {
            let embedding = stats.index().node(node, id)?.as_embed()?;
            if !embedding
                .entries()
                .all(|(_, entry)| entry.as_const().is_some())
            {
                return None;
            }
            let values = node_stats.values();
            let (min, max, mean) = (values.min()?, values.max()?, values.mean()?);
            let is_flat = max - min <= FLAT_SPREAD * min.abs().max(max.abs());
            (is_flat && mean.is_finite()).then(|| Some((stats.index().path(id)?, mean)))?
        })
        .collect();
    if flat.is_empty() {
        return None;
    }
    // An embedding of constants has no embedding inside it, so the paths
    // do not overlap and each path stays valid.
    flat.into_iter()
        .try_fold(node.clone(), |node, (path, mean)| {
            replace_at(&node, path, constant(mean))
        })
}

/// Returns the new candidates for one expression: one with every prune
/// proposal applied, and one with each embedding of almost equal constants
/// replaced by a constant (see [`flatten`]). Returns `None` if there is
/// neither.
pub(super) fn propose(member: &Scored, site: Site, ctx: &Context<'_>) -> Option<Vec<Candidate>> {
    let stats = site.stats(member, ctx.evaluation)?;
    let candidate = member.candidate();
    let node = site.node(candidate);
    let changed: Vec<Candidate> = [pruned(node, &stats), flatten(node, &stats)]
        .into_iter()
        .flatten()
        .map(|node| site.replace(candidate, node))
        .collect();
    (!changed.is_empty()).then_some(changed)
}
