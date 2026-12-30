//! The `Mutation` strategy: one random edit of one output or of one trunk
//! expression.

use super::Context;
use crate::candidate::{Candidate, Scored};
use crate::evaluate::{Level, trunk_levels};
use crate::focus::Focus;
use crate::mutate::{Variables, mutate};
use crate::rng::SearchRng;
use rand::RngExt;

/// The number of edits to try before the strategy gives up.
const ATTEMPTS: usize = 10;

/// The probability that the strategy edits a trunk expression, if the
/// candidate has one.
const TRUNK_PROBABILITY: f64 = 0.5;

/// Returns the candidate after one random edit of the trunk expression at
/// `index`, or `None` if no edit applies after several attempts.
///
/// The edit of an expression of the slot level uses the stems of the
/// table, the input columns that are not slot columns, and the earlier
/// trunk expressions. The edit of an expression of the row level uses the
/// input columns: such an expression cannot use a trunk expression.
fn edit_trunk(
    candidate: &Candidate,
    index: usize,
    level: Level,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let of_slots;
    let variables = match level {
        Level::Slot => {
            of_slots = Variables::of_slots(ctx.evaluation.table())?;
            of_slots.with_trunk(index)
        }
        Level::Row => ctx.variables.with_trunk(0),
    };
    let node = &candidate.trunk()[index];
    (0..ATTEMPTS)
        .find_map(|_| mutate(rng, node, &variables, ctx.options.node_limit(), None))
        .map(|changed| candidate.with_trunk(index, changed))
}

/// Returns the candidate after one random edit of one output, or `None`
/// if no edit applies after several attempts. If the candidate has a
/// trunk, the strategy edits a random trunk expression in half of its
/// uses, and not the output.
pub(super) fn propose(
    member: &Scored,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
    let table = ctx.evaluation.table();
    // A trunk that is not valid has no levels, and the strategy then
    // edits the output.
    let levels = trunk_levels(candidate.trunk(), table).unwrap_or_default();
    if !levels.is_empty() && rng.random_bool(TRUNK_PROBABILITY) {
        let index = rng.random_range(0..levels.len());
        return edit_trunk(candidate, index, levels[index], ctx, rng);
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
