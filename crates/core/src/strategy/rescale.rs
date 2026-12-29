//! The `Rescale` strategy: move a factor of a power of 10, or a constant
//! term, between a trunk expression and the expressions that use it.

use minicas::core::ast::{Binary, BinaryOp, Node, Order, UnaryOp, fold};
use minicas::rules::Cancellation;
use rand::RngExt;

use super::Context;
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{Level, trunk_levels};
use crate::expr::{LARGE_CONSTANT, addends};
use crate::finish::{round_large_constants, simplify};
use crate::rng::SearchRng;
use crate::table::Table;

/// The largest power of 10 that the strategy moves in one use.
const MAX_EXPONENT: u32 = 8;

/// Returns true if [`scale`] can multiply the expression by a factor
/// without a new node: a constant takes the factor.
fn absorbs(node: &Node) -> bool {
    match node {
        Node::Const(_) => true,
        Node::Unary(unary) => {
            matches!(unary.op(), UnaryOp::Negate | UnaryOp::Abs) && absorbs(unary.operand())
        }
        Node::Binary(binary) => match binary.op() {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Min | BinaryOp::Max => {
                absorbs(binary.lhs()) && absorbs(binary.rhs())
            }
            BinaryOp::Mul => absorbs(binary.lhs()) || absorbs(binary.rhs()),
            BinaryOp::Div => absorbs(binary.lhs()),
            _ => false,
        },
        Node::Piecewise(piecewise) => {
            piecewise.iter_branches().all(|(body, _)| absorbs(body))
                && absorbs(piecewise.else_branch())
        }
        Node::Embed(embed) => embed.entries().all(|(_, entry)| absorbs(entry)),
        Node::Var(_) => false,
    }
}

/// Multiplies the expression by the factor, which must be positive. The
/// factor goes to the constants of the expression where the structure
/// allows it: to each term of a sum, to one factor of a product, to the
/// dividend of a quotient, to each operand of a minimum or a maximum, to
/// the operand of an absolute value, to each entry of an embedding and to
/// each branch of a piecewise function. Each other subexpression becomes a product with
/// the factor. The fold then gives each changed constant its value.
///
/// The simplification does not do this change: it keeps
/// `1/100000 * (103000 - 258000 / r)` as it is.
fn scale(node: &mut Node, factor: &Node) {
    match node {
        Node::Unary(unary) if matches!(unary.op(), UnaryOp::Negate | UnaryOp::Abs) => {
            scale(unary.operand_mut(), factor);
        }
        Node::Binary(binary)
            if matches!(
                binary.op(),
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Min | BinaryOp::Max
            ) =>
        {
            scale(binary.lhs_mut(), factor);
            scale(binary.rhs_mut(), factor);
        }
        Node::Binary(binary) if binary.op() == BinaryOp::Mul && absorbs(binary.lhs()) => {
            scale(binary.lhs_mut(), factor);
        }
        Node::Binary(binary) if binary.op() == BinaryOp::Mul && absorbs(binary.rhs()) => {
            scale(binary.rhs_mut(), factor);
        }
        Node::Binary(binary) if binary.op() == BinaryOp::Div && absorbs(binary.lhs()) => {
            scale(binary.lhs_mut(), factor);
        }
        Node::Piecewise(piecewise) => {
            piecewise
                .iter_branches_mut()
                .for_each(|(body, _)| scale(body, factor));
            scale(piecewise.else_branch_mut(), factor);
        }
        Node::Embed(embed) => {
            let variants: Vec<_> = embed.entries().map(|(variant, _)| variant).collect();
            variants.iter().for_each(|variant| {
                let entry = embed
                    .entry_mut(variant)
                    .expect("the variant is a variant of the embedding");
                scale(entry, factor);
            });
        }
        _ => *node = Binary::mul(factor.clone(), node.clone()).into(),
    }
}

/// Returns the expression with its constant subexpressions replaced by
/// their values, simplified. Returns `None` if a step fails.
fn tidy(mut node: Node) -> Option<Node> {
    fold(&mut node).ok()?;
    simplify(&mut node, Cancellation::Skip).ok()?;
    round_large_constants(&mut node)?;
    Some(node)
}

/// Returns the expression with `new(t)` in the place of each use of the
/// trunk expression `t` with the name, simplified. Returns `None` if the
/// simplification fails.
fn with_uses(node: &Node, name: &str, new: &dyn Fn(Node) -> Node) -> Option<Node> {
    if !node.variables().any(|var| var.ident() == name) {
        return Some(node.clone());
    }
    let mut node = node.clone();
    // The walk visits a node after its subexpressions, so it does not
    // visit the variable of the new subexpression again.
    node.walk_mut(Order::Post, &mut |n| {
        if n.as_var().is_some_and(|var| var.ident() == name) {
            *n = new(n.clone());
        }
    });
    tidy(node)
}

/// Returns the candidate with `changed` in the place of the trunk
/// expression at `index`, and `new(t, level)` in the place of each use of
/// that trunk expression `t`. `level` is `Level::Row` for a use in an
/// output and `Level::Slot` for a use in a trunk expression.
fn with_trunk_and_uses(
    candidate: &Candidate,
    index: usize,
    changed: Node,
    new: &dyn Fn(Node, Level) -> Node,
) -> Option<Candidate> {
    let name = trunk_name(index);
    let trunk = candidate
        .trunk()
        .iter()
        .enumerate()
        .map(|(position, node)| {
            if position == index {
                tidy(changed.clone())
            } else {
                with_uses(node, &name, &|t| new(t, Level::Slot))
            }
        })
        .collect::<Option<Vec<Node>>>()?;
    let outputs = candidate
        .outputs()
        .iter()
        .map(|node| with_uses(node, &name, &|t| new(t, Level::Row)))
        .collect::<Option<Vec<Node>>>()?;
    Some(candidate.with_parts(trunk, outputs))
}

/// Returns the candidate with the trunk expression at `index` multiplied
/// by `10^exponent`, and each use of it multiplied by `10^-exponent`. The
/// values of the outputs do not change. Returns `None` if the
/// simplification of a changed expression fails.
fn rescaled(candidate: &Candidate, index: usize, exponent: i32) -> Option<Candidate> {
    let power = Node::constant(10_i64.pow(exponent.unsigned_abs()));
    let reciprocal: Node = Binary::div(1, power.clone()).into();
    let (factor, inverse) = if exponent > 0 {
        (power, reciprocal)
    } else {
        (reciprocal, power)
    };
    let mut changed = candidate.trunk()[index].clone();
    scale(&mut changed, &factor);
    with_trunk_and_uses(candidate, index, changed, &|t, _| {
        Binary::mul(inverse.clone(), t).into()
    })
}

/// Returns the candidate with the constant terms of the trunk expression
/// at `index` moved to each use of it. The values of the outputs do not
/// change. Returns `None` if the trunk expression is not a sum with a
/// constant term and a term that is not constant, or if the
/// simplification of a changed expression fails.
///
/// A trunk expression of the slot level is a slot sum: an output gets the
/// sum of its values over the slots of a row. Each row has the same
/// number of slots, so a constant term `c` adds `slots * c` to each use in
/// an output. A use in a later trunk expression gets the value of one
/// slot, so the term adds `c` there.
fn without_offset(candidate: &Candidate, index: usize, table: &Table) -> Option<Candidate> {
    let (constants, others): (Vec<&Node>, Vec<&Node>) = addends(&candidate.trunk()[index])
        .into_iter()
        .partition(|term| term.as_const().is_some());
    let sum = |terms: Vec<&Node>| terms.into_iter().cloned().reduce(|sum, term| sum + term);
    let (offset, changed) = (sum(constants)?, sum(others)?);
    let level = *trunk_levels(candidate.trunk(), table)?.get(index)?;
    let slots = i64::try_from(table.slot_count().unwrap_or(1)).ok()?;
    with_trunk_and_uses(
        candidate,
        index,
        changed,
        &|t, used_at| match (level, used_at) {
            (Level::Slot, Level::Row) => t + Node::constant(slots) * offset.clone(),
            _ => t + offset.clone(),
        },
    )
}

/// Returns the candidates that have the values of the member and a better
/// score, for one random trunk expression. Returns `None` if there is
/// none.
///
/// A trunk expression and its uses can hold one scale two times:
/// `t0 = 100000 * x` and `y = 1/100000 * t0 * z` have the values of
/// `t0 = x` and `y = t0 * z`. The fit of the constants does not change
/// such a scale, and the random starts of `Fit` can make it larger. If
/// the member has a constant with a magnitude above [`LARGE_CONSTANT`],
/// the strategy multiplies the trunk expression by each power from
/// `10^-8` to `10^8`, and each use by the inverse power. The first
/// candidate is the one with the lowest score.
///
/// A trunk expression and its uses can also hold one offset two times:
/// `t0 = x * z + 50` and `y = t0 - 48` have the values of `t0 = x * z` and
/// `y = t0 + 2`. The second candidate has the constant terms of the trunk
/// expression moved to its uses (see [`without_offset`]).
///
/// Each change keeps each value, so the loss stays the same. The score of
/// the objective then depends only on the size of the constants and the
/// number of nodes, and the strategy calculates it with no evaluation.
pub(super) fn propose(
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Vec<Candidate>> {
    let candidate = member.candidate();
    if candidate.trunk().is_empty() {
        return None;
    }
    let index = rng.random_range(0..candidate.trunk().len());
    let loss = member.loss().total();
    let better = |changed: Candidate| {
        let score = ctx.objective.score(loss, &changed);
        (score < member.score()).then_some((score, changed))
    };
    let has_large_constant = candidate.large_constant_decades(LARGE_CONSTANT) > 0.0;
    let exponents = (1..=MAX_EXPONENT as i32)
        .flat_map(|exponent| [exponent, -exponent])
        .filter(|_| has_large_constant);
    let scaled = exponents
        .filter_map(|exponent| rescaled(candidate, index, exponent))
        .filter_map(better)
        .min_by(|a, b| a.0.total_cmp(&b.0));
    let moved = without_offset(candidate, index, ctx.evaluation.table()).and_then(better);
    let changed: Vec<Candidate> = [scaled, moved]
        .into_iter()
        .flatten()
        .map(|(_, changed)| changed)
        .collect();
    (!changed.is_empty()).then_some(changed)
}
