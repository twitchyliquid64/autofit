//! The `Mutation` strategy: one random edit of one output.

use super::{Context, Offspring};
use crate::candidate::Scored;
use crate::focus::Focus;
use crate::mutate::mutate;
use crate::rng::SearchRng;

/// The number of edits to try before the strategy gives up.
const ATTEMPTS: usize = 10;

/// Returns the candidate after one random edit of one output, or nothing
/// if no edit applies after several attempts.
pub(super) fn propose(
    member: &Scored,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let candidate = member.candidate();
    let node = &candidate.outputs()[output];
    let focus = ctx
        .evaluation
        .batches(candidate)
        .ok()
        .and_then(|batches| Focus::of(node, &batches[output], ctx.options.focus));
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
        .map(|changed| vec![Offspring::normal(candidate.with_output(output, changed))])
        .unwrap_or_default()
}
