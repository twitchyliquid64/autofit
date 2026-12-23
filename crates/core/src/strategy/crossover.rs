//! The `Crossover` strategy: take a subexpression from another member.

use minicas::core::ast::{Node, NodeIndex, typecheck};
use rand::seq::IndexedRandom;

use super::{Context, Offspring};
use crate::candidate::{Candidate, trunk_name};
use crate::mutate::is_real;
use crate::rng::SearchRng;
use crate::table::is_trunk_name;

/// Returns the candidate with a random subexpression of one output
/// replaced by a random subexpression of the same output of another
/// member, or nothing if the result is not valid. The other member is
/// chosen at random from the population at the start of the round.
pub(super) fn propose(
    candidate: &Candidate,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let node = &candidate.outputs()[output];
    let Some(donor) = ctx.population.choose(rng) else {
        return Vec::new();
    };
    let donor_output = &donor.candidate().outputs()[output];
    let parts: Vec<&Node> = donor_output.iter().filter(|n| is_real(n)).collect();
    let Some(part) = parts.choose(rng).copied() else {
        return Vec::new();
    };
    // The part must not use a trunk expression that this candidate does
    // not have.
    let trunk = candidate.trunk().len();
    let uses_missing_trunk = part
        .variables()
        .any(|var| is_trunk_name(var.ident()) && !(0..trunk).any(|i| trunk_name(i) == var.ident()));
    if uses_missing_trunk {
        return Vec::new();
    }
    let index = NodeIndex::new(node);
    let targets: Vec<_> = index
        .ids()
        .filter(|id| index.node(node, *id).is_some_and(is_real))
        .collect();
    let Some(path) = targets.choose(rng).and_then(|id| index.path(*id)) else {
        return Vec::new();
    };
    let mut changed = node.clone();
    let Some(target) = changed.get_mut(path.iter()) else {
        return Vec::new();
    };
    *target = part.clone();
    let valid = changed != *node
        && NodeIndex::new(&changed).node_count() <= ctx.options.node_limit()
        && typecheck(&changed).is_ok();
    if valid {
        vec![Offspring::normal(candidate.with_output(output, changed))]
    } else {
        Vec::new()
    }
}
