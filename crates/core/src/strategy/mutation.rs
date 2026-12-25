//! The `Mutation` strategy: one random edit of one output.

use super::Context;
use crate::candidate::{Candidate, Scored};
use crate::focus::Focus;
use crate::mutate::mutate;
use crate::rng::SearchRng;

/// The number of edits to try before the strategy gives up.
const ATTEMPTS: usize = 10;

/// Returns the candidate after one random edit of one output, or `None`
/// if no edit applies after several attempts.
pub(super) fn propose(
    member: &Scored,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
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
