//! The `Rescale` strategy: move a constant factor or a constant term
//! between a trunk expression and the expressions that use it.

use minicas::core::ast::{Binary, BinaryOp, Node, Order, UnaryOp, fold};
use minicas::rules::Cancellation;

use super::Context;
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{Level, trunk_levels};
use crate::expr::{LARGE_CONSTANT, addends, constant};
use crate::finish::{round_large_constants, simplify};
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
pub(super) fn tidy(mut node: Node) -> Option<Node> {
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
/// by `factor`, and each use of it multiplied by `inverse`, which is
/// `1 / factor`. The factor must be positive. The values of the outputs
/// do not change. Returns `None` if the simplification of a changed
/// expression fails.
fn rescaled(
    candidate: &Candidate,
    index: usize,
    factor: &Node,
    inverse: &Node,
) -> Option<Candidate> {
    let mut changed = candidate.trunk()[index].clone();
    scale(&mut changed, factor);
    with_trunk_and_uses(candidate, index, changed, &|t, _| {
        Binary::mul(inverse.clone(), t).into()
    })
}

/// Returns each power of 10 from `10^-8` to `10^8` without 1, with its
/// inverse.
fn powers_of_ten() -> impl Iterator<Item = (Node, Node)> {
    (1..=MAX_EXPONENT).flat_map(|exponent| {
        let power = Node::constant(10_i64.pow(exponent));
        let reciprocal: Node = Binary::div(1, power.clone()).into();
        [(power.clone(), reciprocal.clone()), (reciprocal, power)]
    })
}

/// Returns the factors of the product. An expression that is not a
/// multiplication is one factor.
fn factors(node: &Node) -> Vec<&Node> {
    match node.as_binary() {
        Some(product) if product.op() == BinaryOp::Mul => {
            [factors(product.lhs()), factors(product.rhs())].concat()
        }
        _ => vec![node],
    }
}

/// Returns the magnitude of each constant factor of the product that is
/// not 0 or 1.
fn constant_factors(product: &Node) -> impl Iterator<Item = f64> + '_ {
    factors(product)
        .into_iter()
        .filter_map(|factor| factor.as_const()?.value().to_f64())
        .map(f64::abs)
        .filter(|value| value.is_finite() && *value > 0.0 && *value != 1.0)
}

/// The largest number of factors that [`exact_factors`] returns.
const MAX_EXACT_FACTORS: usize = 6;

/// Returns the factors, each with its inverse, that remove a constant
/// when they multiply the trunk expression at `index`:
///
/// - the inverse of a constant factor of a term of the trunk expression,
///   so that `t0 = 3 * g + 6` becomes `t0 = g + 2`,
/// - a constant factor of a product that uses the trunk expression, so
///   that `y = 5 * t0 * z` becomes `y = t0 * z`.
///
/// The fit cannot find these changes, because the product of the two
/// constants gives the values. If two uses have different factors, one of
/// them loses its factor and the other keeps the quotient.
fn exact_factors(candidate: &Candidate, index: usize) -> Vec<(Node, Node)> {
    let name = trunk_name(index);
    let inverse_of = |value: f64| -> Node { Binary::div(1, constant(value)).into() };
    let own = addends(&candidate.trunk()[index])
        .into_iter()
        .flat_map(constant_factors)
        .map(|value| (inverse_of(value), constant(value)));
    let used = candidate
        .trunk()
        .iter()
        .chain(candidate.outputs())
        .flat_map(Node::iter)
        .filter(|node| {
            factors(node)
                .iter()
                .any(|factor| factor.as_var().is_some_and(|var| var.ident() == name))
        })
        .flat_map(constant_factors)
        .map(|value| (constant(value), inverse_of(value)));
    own.chain(used).take(MAX_EXACT_FACTORS).collect()
}

/// Returns the constant terms of the expression and the expression
/// without them, or `None` if the expression has no such terms.
///
/// A sum has its constant terms. A piecewise function has the constant
/// terms of its otherwise value: each branch then gets the difference.
/// `{a + 5 if c; otherwise b + 3}` is `3` and `{a + 5 - 3 if c; otherwise
/// b}`.
fn split_offset(node: &Node) -> Option<(Node, Node)> {
    if let Node::Piecewise(piecewise) = node {
        let (offset, rest) = split_offset(piecewise.else_branch())?;
        let mut piecewise = piecewise.clone();
        piecewise
            .iter_branches_mut()
            .for_each(|(body, _)| *body = body.clone() - offset.clone());
        *piecewise.else_branch_mut() = rest;
        return Some((offset, piecewise.into()));
    }
    let (constants, others): (Vec<&Node>, Vec<&Node>) = addends(node)
        .into_iter()
        .partition(|term| term.as_const().is_some());
    let sum = |terms: Vec<&Node>| terms.into_iter().cloned().reduce(|sum, term| sum + term);
    Some((sum(constants)?, sum(others)?))
}

/// Returns the candidate with the constant terms of the trunk expression
/// at `index` moved to each use of it (see [`split_offset`]). The values
/// of the outputs do not change. Returns `None` if the trunk expression
/// has no constant term and a term that is not constant, or if the
/// simplification of a changed expression fails.
///
/// A trunk expression of the slot level is a slot sum: an output gets the
/// sum of its values over the slots of a row. Each row has the same
/// number of slots, so a constant term `c` adds `slots * c` to each use in
/// an output. A use in a later trunk expression gets the value of one
/// slot, so the term adds `c` there.
fn without_offset(candidate: &Candidate, index: usize, table: &Table) -> Option<Candidate> {
    let (offset, changed) = split_offset(&candidate.trunk()[index])?;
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

/// Returns the candidate with the values of the member and the best
/// score that the changes of this strategy give, or `None` if no change
/// improves the score. The strategy goes through the trunk expressions in
/// their order, and keeps each change that improves the score.
///
/// A trunk expression and its uses can hold one scale two times:
/// `t0 = 100000 * x` and `y = 1/100000 * t0 * z` have the values of
/// `t0 = x` and `y = t0 * z`. The fit of the constants does not change
/// such a scale, and the random starts of `Fit` can make it larger. The
/// strategy multiplies the trunk expression by a factor, and each use by
/// the inverse. The factors are those of [`exact_factors`], which remove
/// a constant, and each power from `10^-8` to `10^8` if the member has a
/// constant with a magnitude above [`LARGE_CONSTANT`].
///
/// A trunk expression and its uses can also hold one offset two times:
/// `t0 = x * z + 50` and `y = t0 - 48` have the values of `t0 = x * z` and
/// `y = t0 + 2`. The strategy moves the constant terms of the trunk
/// expression to its uses (see [`without_offset`]).
///
/// Each change keeps each value, so the loss stays the same. The score of
/// the objective then depends only on the size of the constants and the
/// number of nodes, and the strategy calculates it with no evaluation.
pub(super) fn propose(member: &Scored, ctx: &Context<'_>) -> Option<Candidate> {
    let loss = member.loss().total();
    let table = ctx.evaluation.table();
    // Returns the candidate with the lowest score, if that score is lower
    // than the score of `current`.
    let best = |current: (f64, Candidate), changes: Vec<Candidate>| {
        changes
            .into_iter()
            .map(|changed| (ctx.objective.score(loss, &changed), changed))
            .filter(|(score, _)| *score < current.0)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or(current)
    };
    let start = (member.score(), member.candidate().clone());
    let (score, changed) = (0..member.candidate().trunk().len()).fold(start, |current, index| {
        let candidate = &current.1;
        let powers =
            powers_of_ten().filter(|_| candidate.large_constant_decades(LARGE_CONSTANT) > 0.0);
        let scaled: Vec<Candidate> = exact_factors(candidate, index)
            .into_iter()
            .chain(powers)
            .filter_map(|(factor, inverse)| rescaled(candidate, index, &factor, &inverse))
            .collect();
        let current = best(current, scaled);
        let moved = without_offset(&current.1, index, table);
        best(current, moved.into_iter().collect())
    });
    (score < member.score()).then_some(changed)
}
