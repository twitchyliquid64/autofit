//! The `Crossover` strategy: take a subexpression from another member.

use minicas::core::ast::{Node, NodeIndex, typecheck};
use rand::seq::IndexedRandom;

use super::Context;
use crate::candidate::{Candidate, trunk_name};
use crate::expr::{is_real, node_count, replace_at};
use crate::rng::SearchRng;
use crate::table::is_trunk_name;

/// Returns the candidate with a random subexpression of one output
/// replaced by a random subexpression of the same output of another
/// member, or `None` if the result is not valid. The other member is
/// chosen at random from the population at the start of the round.
pub(super) fn propose(
    candidate: &Candidate,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let node = &candidate.outputs()[output];
    let donor = ctx.population.choose(rng)?;
    let donor_output = &donor.candidate().outputs()[output];
    let parts: Vec<&Node> = donor_output.iter().filter(|n| is_real(n)).collect();
    let part = parts.choose(rng).copied()?;
    // The part must not use a trunk expression that this candidate does
    // not have.
    let trunk = candidate.trunk().len();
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
    let valid = changed != *node
        && node_count(&changed) <= ctx.options.node_limit()
        && typecheck(&changed).is_ok();
    valid.then(|| candidate.with_output(output, changed))
}
