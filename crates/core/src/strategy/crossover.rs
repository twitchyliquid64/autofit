//! The `Crossover` strategy: take a subexpression from another member.

use minicas::core::ast::{Node, NodeIndex, typecheck};
use rand::RngExt;
use rand::seq::IndexedRandom;

use super::Context;
use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::trunk_levels;
use crate::expr::{is_real, node_count, replace_at};
use crate::rng::SearchRng;
use crate::table::is_trunk_name;

/// The probability that the strategy changes a trunk expression, if the
/// candidate has one.
const TRUNK_PROBABILITY: f64 = 0.5;

/// Returns `node` with a random real subexpression replaced by a random
/// real subexpression of `donor`. Returns `None` if the subexpression of
/// the donor uses a trunk expression with an index of `trunk` or more, if
/// the result is `node`, if it has more than `max_nodes` nodes, or if it
/// does not type-check.
fn graft(
    node: &Node,
    donor: &Node,
    trunk: usize,
    max_nodes: usize,
    rng: &mut SearchRng,
) -> Option<Node> {
    let parts: Vec<&Node> = donor.iter().filter(|n| is_real(n)).collect();
    let part = parts.choose(rng).copied()?;
    // The part must not use a trunk expression that the expression cannot
    // use.
    let uses_missing_trunk = part
        .variables()
        .any(|var| is_trunk_name(var.ident()) && !(0..trunk).any(|i| trunk_name(i) == var.ident()));
    if uses_missing_trunk {
        return None;
    }
    let index = NodeIndex::new(node);
    let targets: Vec<_> = index
        .ids()
        .filter(|id| index.node(node, *id).is_some_and(is_real))
        .collect();
    let path = index.path(*targets.choose(rng)?)?;
    let changed = replace_at(node, path, part.clone())?;
    let valid =
        changed != *node && node_count(&changed) <= max_nodes && typecheck(&changed).is_ok();
    valid.then_some(changed)
}

/// Returns the candidate with a random subexpression of a random trunk
/// expression replaced by a random subexpression of a trunk expression of
/// the donor with the same level, or `None` if the donor has no such
/// expression or the result is not valid.
///
/// An expression of the row level uses no trunk expression and no stem,
/// so a part of it is valid in each expression of the row level. A part
/// of an expression of the slot level can use the trunk expressions
/// before the changed expression.
fn propose_trunk(
    candidate: &Candidate,
    donor: &Candidate,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let table = ctx.evaluation.table();
    let levels = trunk_levels(candidate.trunk(), table)?;
    let index = rng.random_range(0..levels.len());
    let donors: Vec<&Node> = trunk_levels(donor.trunk(), table)?
        .into_iter()
        .zip(donor.trunk())
        .filter(|(level, _)| *level == levels[index])
        .map(|(_, node)| node)
        .collect();
    let from = donors.choose(rng).copied()?;
    let node = &candidate.trunk()[index];
    graft(node, from, index, ctx.options.node_limit(), rng)
        .map(|changed| candidate.with_trunk(index, changed))
}

/// Returns the candidate with a random subexpression of one output
/// replaced by a random subexpression of the same output of another
/// member, or `None` if the result is not valid. The other member is
/// chosen at random from the population at the start of the round. If the
/// candidate has a trunk, the strategy changes a random trunk expression
/// in half of its uses, and not the output (see [`propose_trunk`]).
pub(super) fn propose(
    candidate: &Candidate,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let donor = ctx.population.choose(rng)?.candidate();
    if !candidate.trunk().is_empty() && rng.random_bool(TRUNK_PROBABILITY) {
        return propose_trunk(candidate, donor, ctx, rng);
    }
    let node = &candidate.outputs()[output];
    let limit = ctx.options.node_limit();
    graft(
        node,
        &donor.outputs()[output],
        candidate.trunk().len(),
        limit,
        rng,
    )
    .map(|changed| candidate.with_output(output, changed))
}
