//! The `Dependence` strategy: make a subexpression depend on a column of
//! the table, or on a table that two category columns with the same
//! variants share.

use minicas::stats::{Batch, DependenceOptions, Regressor, Regressors, dependences};

use super::{Context, Offspring, Site, pick_weighted};
use crate::candidate::Candidate;
use crate::mutate::Variables;
use crate::rng::SearchRng;

/// Returns each column of the batch as a regressor, and each pair of
/// category columns with the same enumeration type. A pair gives a shared
/// table `e[a] + e[b]`, as in a mixing rule such as the mean of the radii
/// of two atoms.
fn regressors(batch: &Batch, variables: &Variables) -> Regressors {
    let columns = batch.names().map(|name| match batch.column(name) {
        Some(_) => Regressor::Variable(name.to_string()),
        None => Regressor::Categories(name.to_string()),
    });
    let in_batch = |name: &str| batch.names().any(|n| n == name);
    let categories: Vec<_> = variables
        .categories
        .iter()
        .filter(|(name, _)| in_batch(name))
        .collect();
    let pairs = categories.iter().enumerate().flat_map(|(i, (a, ty))| {
        categories
            .iter()
            .skip(i + 1)
            .filter(move |(_, other)| other == ty)
            .map(move |(b, _)| Regressor::CategoryPair(a.clone(), b.clone()))
    });
    Regressors::Only(columns.chain(pairs).collect())
}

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
    let options = DependenceOptions {
        regressors: regressors(&batch, ctx.variables),
        ..DependenceOptions::default()
    };
    let Ok(found) = dependences(node, &batch, &options) else {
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
