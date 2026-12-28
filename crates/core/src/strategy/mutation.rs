//! The `Mutation` strategy: one random edit of one output or of one slot
//! sum.

use super::Context;
use crate::candidate::{Candidate, Scored};
use crate::evaluate::{Level, trunk_levels};
use crate::focus::Focus;
use crate::mutate::{Variables, mutate};
use crate::rng::SearchRng;
use rand::RngExt;
use rand::seq::IndexedRandom;

/// The number of edits to try before the strategy gives up.
const ATTEMPTS: usize = 10;

/// The probability that the strategy edits a slot sum, if the candidate
/// has one.
const SLOT_SUM_PROBABILITY: f64 = 0.5;

/// Returns the candidate after one random edit of a random trunk
/// expression of the slot level, or `None` if no edit applies after
/// several attempts. The edit uses the stems of the table, the input
/// columns that are not slot columns, and the earlier trunk expressions.
fn edit_slot_sum(
    candidate: &Candidate,
    slot_sums: &[usize],
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let index = *slot_sums.choose(rng)?;
    let variables = Variables::of_slots(ctx.evaluation.table())?;
    let variables = variables.with_trunk(index);
    let node = &candidate.trunk()[index];
    (0..ATTEMPTS)
        .find_map(|_| mutate(rng, node, &variables, ctx.options.node_limit(), None))
        .map(|changed| candidate.with_trunk(index, changed))
}

/// Returns the candidate after one random edit of one output, or `None`
/// if no edit applies after several attempts. If the candidate has a slot
/// sum, the strategy edits a random slot sum in half of its uses, and not
/// the output.
pub(super) fn propose(
    member: &Scored,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
    let table = ctx.evaluation.table();
    let slot_sums: Vec<usize> = trunk_levels(candidate.trunk(), table)
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .filter(|(_, level)| *level == Level::Slot)
        .map(|(index, _)| index)
        .collect();
    if !slot_sums.is_empty() && rng.random_bool(SLOT_SUM_PROBABILITY) {
        return edit_slot_sum(candidate, &slot_sums, ctx, rng);
    }
    let node = &candidate.outputs()[output];
    let stats = member.analysis.stats(output, candidate, ctx.evaluation);
    let focus = Focus::of(stats, ctx.options.focus);
    // An output can use the trunk expressions of the candidate.
    let variables = ctx.variables.with_trunk(candidate.trunk().len());
    (0..ATTEMPTS)
        .find_map(|_| {
            mutate(
                rng,
                node,
                &variables,
                ctx.options.node_limit(),
                focus.as_ref(),
            )
        })
        .map(|changed| candidate.with_output(output, changed))
}
