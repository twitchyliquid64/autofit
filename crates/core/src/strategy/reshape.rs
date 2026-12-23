//! The `Linearize` and `Step` strategies: replace an operation with a
//! different form that has almost the same values.
//!
//! The search can find a smooth approximation of the correct structure. A
//! square with a large offset has almost the values of a linear function,
//! and a steep function between two limits has almost the values of a
//! condition. The approximation has a low loss, so small edits do not lead
//! from it to the correct structure. These strategies change the operation
//! and calculate the new constants from the values, so the rest of the
//! expression stays correct.

use minicas::core::Path;
use minicas::core::ast::{Binary, BinaryOp, Node, NodeIndex, Piecewise, UnaryOp};
use minicas::stats::Batch;

use super::similar::Profile;
use super::{Context, Offspring, Site, pick_weighted};
use crate::candidate::Candidate;
use crate::evaluate::values;
use crate::mutate::{constant, is_real};
use crate::rng::SearchRng;

/// The smallest square of the correlation between an operation and its
/// operand for a linear replacement.
const MIN_LINEAR: f64 = 0.9;

/// The smallest part of the variance of an operation that a condition must
/// explain. The best condition explains 0.75 of the variance of a linear
/// function of a uniform variable, so the limit rejects such functions.
const MIN_STEP: f64 = 0.9;

/// The smallest number of rows on each side of a condition.
const MIN_SIDE: usize = 3;

/// A new form for the subexpression at `path`.
struct Replacement {
    path: Path,
    node: Node,
    /// The part of the variance of the subexpression that the new form
    /// explains, in the range from 0 to 1.
    explained: f64,
}

/// Returns true if the expression has a variable and a real value.
fn varies(node: &Node) -> bool {
    is_real(node) && node.variables().next().is_some()
}

/// Returns the value of the expression for each row, or `None` if a row has
/// no finite value.
fn all_values(node: &Node, batch: &Batch) -> Option<Vec<f64>> {
    values(node, batch)
        .into_iter()
        .map(|value| value.filter(|v| v.is_finite()))
        .collect()
}

/// Returns true if the operation can have a linear replacement. A sum, a
/// difference, a negation and a product with a constant do not need one.
fn is_nonlinear(node: &Node) -> bool {
    match (node.as_binary(), node.as_unary()) {
        (Some(binary), _) => match binary.op() {
            BinaryOp::Add | BinaryOp::Sub => false,
            BinaryOp::Mul => varies(binary.lhs()) && varies(binary.rhs()),
            BinaryOp::Div => varies(binary.rhs()),
            _ => true,
        },
        (_, Some(unary)) => unary.op() != UnaryOp::Negate,
        _ => false,
    }
}

/// Returns the linear replacements `scale * operand + offset` of the
/// operation.
fn linear_forms(node: &Node, batch: &Batch) -> Vec<(Node, f64)> {
    if !is_nonlinear(node) {
        return Vec::new();
    }
    let Some(profile) = all_values(node, batch).and_then(|v| Profile::new(&v)) else {
        return Vec::new();
    };
    node.children()
        .filter(|operand| varies(operand))
        .filter_map(|operand| {
            let other = Profile::new(&all_values(operand, batch)?)?;
            let explained = other.correlation(&profile).powi(2);
            let form = other.replacement(&profile, operand.clone())?;
            (explained >= MIN_LINEAR).then_some((form, explained))
        })
        .collect()
}

/// Returns true if the node is a minimum or a maximum.
fn is_limit(node: &Node) -> bool {
    node.as_binary()
        .is_some_and(|binary| matches!(binary.op(), BinaryOp::Min | BinaryOp::Max))
}

/// Returns the operands of nested minimums and maximums.
fn limited(node: &Node) -> Vec<&Node> {
    if is_limit(node) {
        node.children().flat_map(limited).collect()
    } else {
        vec![node]
    }
}

/// Returns the condition `{below if operand < at; otherwise above}` that is
/// nearest to the values `targets`, with the part of the variance that it
/// explains.
fn best_step(operand: &Node, targets: &[f64], batch: &Batch) -> Option<(Node, f64)> {
    let mut rows: Vec<(f64, f64)> = all_values(operand, batch)?
        .into_iter()
        .zip(targets.iter().copied())
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let count = rows.len() as f64;
    let mean = targets.iter().sum::<f64>() / count;
    let total: f64 = targets.iter().map(|t| (t - mean).powi(2)).sum();
    let (explained, at, sum, below) = rows
        .iter()
        .zip(rows.iter().skip(1))
        .scan(0.0, |sum, (row, next)| {
            *sum += row.1 - mean;
            Some((row.0, next.0, *sum))
        })
        .enumerate()
        .skip(MIN_SIDE - 1)
        .take(rows.len().saturating_sub(2 * MIN_SIDE - 1))
        // Rows with the same value of the operand are on the same side.
        .filter(|(_, (value, next, _))| value < next)
        .map(|(i, (value, next, sum))| {
            let below = (i + 1) as f64;
            let explained = sum * sum * (1.0 / below + 1.0 / (count - below)) / total;
            (explained, f64::midpoint(value, next), sum, below)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))?;
    if !explained.is_finite() || explained < MIN_STEP {
        return None;
    }
    let low = constant(mean + sum / below);
    let high = constant(mean - sum / (count - below));
    let condition = Binary::lt(operand.clone(), constant(at));
    let step = Piecewise::new(vec![(low, condition.into())], high);
    Some((step.into(), explained))
}

/// Returns the conditions that can replace a minimum or a maximum.
fn step_forms(node: &Node, batch: &Batch) -> Vec<(Node, f64)> {
    if !is_limit(node) {
        return Vec::new();
    }
    let Some(targets) = all_values(node, batch) else {
        return Vec::new();
    };
    limited(node)
        .into_iter()
        .filter(|operand| varies(operand))
        .filter_map(|operand| best_step(operand, &targets, batch))
        .collect()
}

/// Returns candidates with one subexpression of one expression replaced by
/// a new form from `forms`. The replacements are chosen at random, with a
/// probability in proportion to the part of the variance that they explain.
fn propose(
    candidate: &Candidate,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
    forms: impl Fn(&Node, &Batch) -> Vec<(Node, f64)>,
) -> Vec<Offspring> {
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    let node = site.node(candidate);
    let index = NodeIndex::new(node);
    let replacements: Vec<Replacement> = index
        .ids()
        .filter_map(|id| Some((index.path(id)?, index.node(node, id)?)))
        .filter(|(_, part)| varies(part))
        .flat_map(|(path, part)| {
            forms(part, &batch)
                .into_iter()
                .map(|(node, explained)| Replacement {
                    path: path.clone(),
                    node,
                    explained,
                })
        })
        .collect();
    pick_weighted(
        rng,
        replacements,
        |r| r.explained,
        ctx.options.proposals_per_strategy,
    )
    .into_iter()
    .filter_map(|replacement| {
        let mut changed = node.clone();
        *changed.get_mut(replacement.path.iter())? = replacement.node;
        Some(Offspring::normal(site.replace(candidate, changed)))
    })
    .collect()
}

/// Returns candidates with a nonlinear operation replaced by a linear
/// function of one of its operands that has almost the same values.
pub(super) fn linearize(
    candidate: &Candidate,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    propose(candidate, site, ctx, rng, linear_forms)
}

/// Returns candidates with a minimum or a maximum replaced by a condition
/// that has almost the same values.
pub(super) fn step(
    candidate: &Candidate,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    propose(candidate, site, ctx, rng, step_forms)
}
