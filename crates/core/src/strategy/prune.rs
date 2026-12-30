//! The `Prune` strategy: remove the parts of an expression that the data
//! does not use.

use minicas::core::Path;
use minicas::core::ast::{BinaryOp, Node};
use minicas::stats::{ExprStats, NodeStats, PruneOptions, prune};
use rand::seq::IndexedRandom;

use super::rescale::tidy;
use super::{Context, Site};
use crate::candidate::{Candidate, Scored};
use crate::expr::{constant, replace_at};
use crate::rng::SearchRng;

/// The largest spread of the values of an embedding, relative to their
/// largest magnitude, for which [`flat_embeddings`] selects the embedding.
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

/// The largest magnitude of the values of a term of a sum, relative to the
/// largest magnitude of the values of the sum, for which
/// [`negligible_terms`] selects the term.
///
/// The limit only selects the terms to try. The score of the new
/// candidate decides.
const NEGLIGIBLE_TERM: f64 = 1e-3;

/// Returns true if the path `inner` goes to a subexpression of the node
/// at the path `outer`.
fn is_inside(inner: &Path, outer: &Path) -> bool {
    inner.iter().count() > outer.iter().count()
        && inner.iter().zip(outer.iter()).all(|(a, b)| a == b)
}

/// Returns the items whose path is not inside the path of another item.
fn outermost<T: Copy>(items: &[(&Path, T)]) -> Vec<(Path, T)> {
    items
        .iter()
        .filter(|(path, _)| !items.iter().any(|(other, _)| is_inside(path, other)))
        .map(|(path, item)| ((*path).clone(), *item))
        .collect()
}

/// Returns the expression with the constant of each item in the place of
/// the subexpression at its path, or `None` if a path is not valid. The
/// paths must not be inside each other.
fn with_constants(node: &Node, items: &[(Path, f64)]) -> Option<Node> {
    items.iter().try_fold(node.clone(), |node, (path, value)| {
        replace_at(&node, path, constant(*value))
    })
}

/// Returns true if the expression is a constant, or an embedding whose
/// entries are constants or such embeddings.
fn is_constant_table(node: &Node) -> bool {
    match node.as_embed() {
        Some(embedding) => embedding
            .entries()
            .all(|(_, entry)| is_constant_table(entry)),
        None => node.as_const().is_some(),
    }
}

/// Returns the path and the mean value of each embedding of almost equal
/// constants. The embeddings are not inside each other.
///
/// An embedding is in the list if each entry is a constant, or an
/// embedding of constants, and the spread of its values over the samples
/// is at most [`FLAT_SPREAD`] of their largest magnitude. The values of
/// the samples, and not the entries, give the spread, because an entry of
/// a variant that no sample has can have any value.
///
/// minicas `prune` gives no proposal for an embedding, and the
/// simplification replaces an embedding only if its entries are equal.
fn flat_embeddings(node: &Node, stats: &ExprStats) -> Vec<(Path, f64)> {
    let flat: Vec<(&Path, f64)> = stats
        .iter()
        .filter(|(_, node_stats)| node_stats.reached() > 0 && node_stats.error_count() == 0)
        .filter_map(|(id, node_stats)| {
            let embedding = stats.index().node(node, id)?;
            if embedding.as_embed().is_none() || !is_constant_table(embedding) {
                return None;
            }
            let values = node_stats.values();
            let (min, max, mean) = (values.min()?, values.max()?, values.mean()?);
            let is_flat = max - min <= FLAT_SPREAD * min.abs().max(max.abs());
            (is_flat && mean.is_finite()).then(|| Some((stats.index().path(id)?, mean)))?
        })
        .collect();
    outermost(&flat)
}

/// Returns the path of each term of a sum or of a difference whose values
/// over the samples have a magnitude of at most [`NEGLIGIBLE_TERM`] of
/// the largest magnitude of the values of the sum, with the value 0. The
/// terms are not inside each other.
///
/// The fit makes the coefficient of a term with no use small, but it does
/// not remove the term: `24.1 - 0.00000001 * t0 * t1` keeps 6 nodes for
/// no effect.
fn negligible_terms(node: &Node, stats: &ExprStats) -> Vec<(Path, f64)> {
    let index = stats.index();
    let magnitude = |node_stats: &NodeStats| {
        let values = node_stats.values();
        Some(values.min()?.abs().max(values.max()?.abs()))
    };
    let terms: Vec<(&Path, f64)> = stats
        .iter()
        .filter(|(_, node_stats)| node_stats.reached() > 0 && node_stats.error_count() == 0)
        .filter_map(|(id, node_stats)| {
            let parent = index.parent(id)?;
            let sum = index.node(node, parent)?.as_binary()?;
            if !matches!(sum.op(), BinaryOp::Add | BinaryOp::Sub) {
                return None;
            }
            let size = magnitude(node_stats)?;
            let limit = NEGLIGIBLE_TERM * magnitude(stats.node(parent)?)?;
            // A term that is 0 for each sample is a proposal of `prune`.
            (size > 0.0 && size <= limit).then(|| Some((index.path(id)?, 0.0)))?
        })
        .collect();
    outermost(&terms)
}

/// Returns the new candidates for one expression. Returns `None` if there
/// is none.
///
/// - One candidate has every prune proposal applied.
/// - One candidate has each embedding of [`flat_embeddings`] replaced by
///   a constant. If there are two or more such embeddings, one more
///   candidate has one random embedding of them replaced, because the
///   data can need one of them.
/// - One candidate has each term of [`negligible_terms`] removed.
pub(super) fn propose(
    member: &Scored,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Vec<Candidate>> {
    let stats = site.stats(member, ctx.evaluation)?;
    let candidate = member.candidate();
    let node = site.node(candidate);
    let flat = flat_embeddings(node, &stats);
    let one_flat = (flat.len() > 1)
        .then(|| flat.choose(rng))
        .flatten()
        .and_then(|one| with_constants(node, std::slice::from_ref(one)));
    let all_flat = (!flat.is_empty())
        .then(|| with_constants(node, &flat))
        .flatten();
    let negligible = negligible_terms(node, &stats);
    let without_terms = (!negligible.is_empty())
        .then(|| with_constants(node, &negligible).and_then(tidy))
        .flatten();
    let changed: Vec<Candidate> = [pruned(node, &stats), all_flat, one_flat, without_terms]
        .into_iter()
        .flatten()
        .map(|node| site.replace(candidate, node))
        .collect();
    (!changed.is_empty()).then_some(changed)
}
