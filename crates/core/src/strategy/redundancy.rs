//! The `Redundancy` strategy: remove a constant that can change with
//! other constants without an effect on the values.

use minicas::core::ast::{BinaryOp, Node, NodeId, NodeIndex};
use minicas::stats::{BatchTrace, RedundancyOptions, redundant_directions};
use rand::seq::IndexedRandom;

use super::{Context, Offspring};
use crate::candidate::Candidate;
use crate::rng::SearchRng;

/// Returns the value of the constant that makes its parent operation have
/// no effect: 0 for an operand of `+` or `-`, and 1 for an operand of `*`
/// or the divisor of `/`. Returns `None` for any other constant.
fn neutral_value(node: &Node, index: &NodeIndex, id: NodeId) -> Option<i64> {
    let parent = index.parent(id)?;
    let binary = index.node(node, parent)?.as_binary()?;
    let is_rhs = index.children(parent).get(1) == Some(&id);
    match binary.op() {
        BinaryOp::Add | BinaryOp::Sub => Some(0),
        BinaryOp::Mul => Some(1),
        BinaryOp::Div if is_rhs => Some(1),
        _ => None,
    }
}

/// Returns the candidate with one redundant constant of one output
/// replaced by its neutral value. The strategy selects a redundant
/// direction at random, then the constant with the largest weight in the
/// direction that has a neutral value. The post-processing simplifies the
/// result, which removes the operation.
pub(super) fn propose(
    candidate: &Candidate,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let Ok(batches) = ctx.evaluation.batches(candidate) else {
        return Vec::new();
    };
    let node = &candidate.outputs()[output];
    let trace = BatchTrace::collect(node, &batches[output]);
    let Ok(directions) = redundant_directions(&trace, &RedundancyOptions::default()) else {
        return Vec::new();
    };
    let Some(direction) = directions.choose(rng) else {
        return Vec::new();
    };
    let index = NodeIndex::new(node);
    direction
        .weights
        .iter()
        .filter_map(|(id, weight)| neutral_value(node, &index, *id).map(|v| (*id, *weight, v)))
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .and_then(|(id, _, value)| {
            let path = index.path(id)?;
            let mut changed = node.clone();
            *changed.get_mut(path.iter())? = Node::constant(value);
            Some(changed)
        })
        .map(|changed| vec![Offspring::normal(candidate.with_output(output, changed))])
        .unwrap_or_default()
}
