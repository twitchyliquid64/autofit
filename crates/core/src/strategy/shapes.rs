//! The `Shapes` strategy: replace a part of an output or of a trunk
//! expression with an expression of the shape that fits best.
//!
//! The rest of the expression gives the values that the part must have. If
//! the output is `a / s`, then `s` must be `a / y` in each row. The strategy
//! calculates these values, fits an expression of each shape to them, and
//! compares the results on rows that the fits do not use.
//!
//! The table has no targets for a trunk expression. The strategy uses the
//! targets and the weights of [`trunk_targets`] for it.

use std::borrow::Cow;

use minicas::core::ast::Node;
use minicas::stats::{Batch, BlockEvaluator, Pass, Program};
use rand::RngExt;

use super::shape::{Shape, node_cost};
use super::site::trunk_targets;
use super::{Context, Offspring, Site};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{all_values, values};
use crate::expr::{is_real, substitute, without_a_term};
use crate::focus::{Focus, choose_path};
use crate::rng::SearchRng;

/// The probability that the new expression is a term that the strategy adds
/// to the output. The output can lose one of its terms first.
const ADD_TERM: f64 = 0.4;

/// The part of the rows that gives the loss of each expression.
const TEST_FRACTION: f64 = 0.25;

/// The number of evaluations to find the values that the part must have.
const NEWTON_STEPS: usize = 10;

/// The smallest number of rows that give an expression.
const MIN_ROWS: usize = 12;

/// The number of the trunk name that stands for the part. No table can have
/// a column with a trunk name, and no candidate has so many expressions.
const PART: usize = 1_000_000;

/// Returns the output with the variable of the part in the place of a random
/// subexpression, or with the variable added to it, and the expression that
/// the part has at present.
fn with_part(node: &Node, focus: Option<&Focus>, rng: &mut SearchRng) -> Option<(Node, Node)> {
    let part = Node::var(trunk_name(PART));
    if rng.random_bool(ADD_TERM) {
        return Some((without_a_term(node, rng) + part, Node::constant(0)));
    }
    let path = choose_path(rng, node, is_real, focus)?;
    let mut output = node.clone();
    let place = output.get_mut(path.iter())?;
    let present = std::mem::replace(place, part);
    Some((output, present))
}

/// Returns `output` with the expression `part` in the place of the variable
/// of the part.
fn filled(output: &Node, part: &Node) -> Node {
    let name = trunk_name(PART);
    substitute(output, |variable| (variable == name).then(|| part.clone()))
}

/// The state of the solution for one row.
#[derive(Debug, Clone, Copy)]
struct Solution {
    /// The value of the part.
    part: f64,
    /// The target minus the value of the output.
    residual: f64,
    /// The derivative of the output with respect to the part.
    slope: f64,
    /// The change of the part to try next.
    step: f64,
}

impl Solution {
    /// Returns the state after the output has the value and the derivative
    /// `result` for the part `self.part + self.step`. A step that does not
    /// decrease the error becomes smaller.
    fn next(self, result: Option<(f64, f64)>, target: f64) -> Self {
        let shorter = Self {
            step: self.step / 4.0,
            ..self
        };
        let Some((value, slope)) = result else {
            return shorter;
        };
        let residual = target - value;
        if residual.abs() < self.residual.abs() {
            let step = residual / slope;
            Self {
                part: self.part + self.step,
                residual,
                slope,
                step: if step.is_finite() { step } else { 0.0 },
            }
        } else {
            shorter
        }
    }
}

/// Returns the values that the part must have, and the weight of each row.
/// `present` is the expression that the part has at present. `batch` has
/// one row for each row of the table.
///
/// The function solves `output = target` for the part in each row with
/// Newton's method, from the present value of the part. If a row has no
/// solution, the result is the value with the smallest error that the
/// method finds.
///
/// The weight is the square of the derivative of the output with respect to
/// the part, so that the squared errors of the part are similar to the
/// squared errors of the output. A row where the part has no effect has the
/// weight 0.
fn needed(
    output: &Node,
    present: &Node,
    batch: &Batch,
    candidate: &Candidate,
    ctx: &Context<'_>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let targets = batch.targets()?;
    let start = all_values(present, batch)?;
    let name = trunk_name(PART);
    // The batch of an output has the value of each trunk expression. The
    // batch of a trunk expression has only the inputs.
    let columns: Vec<(String, Vec<f64>)> = (0..candidate.trunk().len())
        .map(trunk_name)
        .filter_map(|name| Some((name.clone(), batch.column(&name)?.to_vec())))
        .chain([(name.clone(), start.clone())])
        .collect();
    let batch = ctx.evaluation.table().batch_for(None, &columns).ok()?;
    let program = Program::new(output);
    let constants: Vec<f64> = program
        .constants(output)
        .expect("the program is the program of the expression");
    let ids: Vec<_> = program.variable_ids(&name).collect();
    let mut evaluator = BlockEvaluator::with_sensitivities(&program, &batch, &ids);
    // Returns the value and the derivative of the output for each row.
    let mut evaluate = |parts: &[f64]| -> Vec<Option<(f64, f64)>> {
        let mut rows = Vec::with_capacity(parts.len());
        evaluator
            .set_column(&name, parts)
            .expect("the output uses the part and the batch has its column");
        evaluator
            .run(&constants, Pass::Backward, |block| {
                let column = ids.first().and_then(|id| block.sensitivities(*id));
                rows.extend((0..block.len()).map(|row| {
                    let slope = column.map_or(0.0, |column| column[row]);
                    block.root(row).map(|value| (value, slope))
                }));
            })
            .expect("the constants are the constants of the program");
        rows
    };
    let first: Vec<Solution> = start
        .iter()
        .map(|part| Solution {
            part: *part,
            residual: f64::INFINITY,
            slope: 0.0,
            step: 0.0,
        })
        .collect();
    let solutions = (0..NEWTON_STEPS).fold(first, |solutions, _| {
        let parts: Vec<f64> = solutions.iter().map(|s| s.part + s.step).collect();
        solutions
            .iter()
            .zip(evaluate(&parts))
            .zip(targets)
            .map(|((solution, result), target)| solution.next(result, *target))
            .collect()
    });
    Some(
        solutions
            .into_iter()
            .map(|solution| {
                let weight = solution.slope * solution.slope;
                if solution.part.is_finite() && weight.is_finite() {
                    (solution.part, weight)
                } else {
                    (0.0, 0.0)
                }
            })
            .unzip(),
    )
}

/// The targets of the expression at a site, with one row for each row of
/// the table.
struct Targets<'a> {
    /// The batch with the columns that the expression can use and the
    /// targets.
    batch: Cow<'a, Batch>,
    /// The weight of the squared error of each row.
    weights: Vec<f64>,
    /// The variance of the targets, for the weights.
    variance: f64,
}

impl<'a> Targets<'a> {
    /// Returns the targets of the expression at the site, or `None` if the
    /// site is a trunk expression that no output depends on.
    fn new(
        site: Site,
        candidate: &Candidate,
        batches: &'a [Batch],
        ctx: &Context<'_>,
    ) -> Option<Self> {
        match site {
            Site::Output(index) => Some(Self {
                batch: Cow::Borrowed(&batches[index]),
                weights: vec![1.0; batches[index].sample_count()],
                variance: ctx.evaluation.variances()[index],
            }),
            Site::Trunk(index) => {
                let (targets, weights) = trunk_targets(index, candidate, batches, ctx.evaluation)?;
                let total: f64 = weights.iter().sum();
                let pairs = || targets.iter().zip(&weights);
                let mean = pairs().map(|(t, w)| t * w).sum::<f64>() / total;
                let variance = pairs().map(|(t, w)| w * (t - mean).powi(2)).sum::<f64>() / total;
                let batch = ctx.evaluation.inputs().clone().with_targets(targets).ok()?;
                Some(Self {
                    batch: Cow::Owned(batch),
                    weights,
                    // A variance of zero is 1, as for an output.
                    variance: if variance > 0.0 { variance } else { 1.0 },
                })
                .filter(|targets| targets.variance.is_finite())
            }
        }
    }
}

/// Returns candidates where the best expression of a shape replaces a random
/// part of the expression at the site, or is added to the expression. The
/// candidates are in the order of their score on the test rows. The strategy
/// does not compare them with the expression: the other constants of the
/// candidate often must change with the new part, and only the fit of the
/// constants after the strategy changes them.
pub(super) fn propose(
    member: &Scored,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Vec<Offspring>> {
    let candidate = member.candidate();
    let node = site.node(candidate);
    let batches = ctx.evaluation.batches(candidate).ok()?;
    let Targets {
        batch,
        weights: row_weights,
        variance,
    } = Targets::new(site, candidate, &batches, ctx)?;
    let batch = batch.as_ref();
    let stats = site.stats(member, ctx.evaluation)?;
    let focus = Focus::of(&stats, ctx.options.focus);
    let (output, present) = with_part(node, focus.as_ref(), rng)?;
    let (needed, slopes) = needed(&output, &present, batch, candidate, ctx)?;
    let weights: Vec<f64> = slopes
        .iter()
        .zip(&row_weights)
        .map(|(s, w)| s * w)
        .collect();
    let targets = batch.targets()?;
    let test: Vec<bool> = weights
        .iter()
        .map(|_| rng.random_bool(TEST_FRACTION))
        .collect();
    let fit_weights: Vec<f64> = weights
        .iter()
        .zip(&test)
        .map(|(weight, test)| if *test { 0.0 } else { *weight })
        .collect();
    let rows = fit_weights.iter().filter(|weight| **weight > 0.0).count();
    if rows < MIN_ROWS {
        return None;
    }
    let fit = batch
        .clone()
        .with_targets(needed)
        .and_then(|batch| batch.resample(&fit_weights, rows))
        .ok()?;
    let test_weight: f64 = row_weights
        .iter()
        .zip(&test)
        .filter(|(_, test)| **test)
        .map(|(weight, _)| weight)
        .sum();
    let scale = 1.0 / (test_weight * variance);
    let score = |node: &Node| -> Option<f64> {
        let loss = values(node, batch)
            .into_iter()
            .zip(targets)
            .zip(test.iter().zip(&row_weights))
            .filter(|(_, (test, _))| **test)
            .try_fold(0.0, |sum, ((value, y), (_, weight))| {
                Some(sum + scale * weight * (value? - y).powi(2))
            })?;
        loss.is_finite().then_some(loss + node_cost(node))
    };
    let mut found: Vec<(f64, Node)> = Shape::ALL
        .iter()
        .filter_map(|shape| {
            shape
                .expressions(&fit, rng)
                .into_iter()
                .map(|part| filled(&output, &part))
                .filter_map(|node| Some((score(&node)?, node)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best = found
        .into_iter()
        .map(|(_, node)| node)
        .take(ctx.options.proposals_per_strategy);
    Some(site.offspring(candidate, best))
}
