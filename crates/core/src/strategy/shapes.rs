//! The `Shapes` strategy: replace a part of an output or of a trunk
//! expression with an expression of the shape that fits best.
//!
//! The rest of the expression gives the values that the part must have. If
//! the output is `a / s`, then `s` must be `a / y` in each row. The strategy
//! calculates these values, fits an expression of each shape to them, and
//! compares the results on rows that the fits do not use.
//!
//! The table has no targets for a trunk expression. The strategy uses the
//! targets and the weights of [`trunk_site`] for it.

use std::borrow::Cow;

use minicas::core::ast::{BinaryOp, Node, NodeIndex, UnaryOp};
use minicas::stats::{Batch, BatchTrace, BlockEvaluator, FitOptions, Pass, Program, fit_constants};
use rand::RngExt;

use super::pieces::polynomial_terms;
use super::regression::{Feature, Regression, Use};
use super::sample::{MAX_FIT_ROWS, random_subset, real_columns, select};
use super::shape::{Shape, node_cost};
use super::site::trunk_site;
use super::{Context, Offspring, Site};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{all_values, values};
use crate::expr::{is_real, node_count, substitute, without_a_term};
use crate::focus::{Focus, choose_path};
use crate::rng::SearchRng;
use crate::table::Table;

/// The probability that the new expression is a term that the strategy adds
/// to the output. The output can lose one of its terms first.
const ADD_TERM: f64 = 0.4;

/// The part of the rows that gives the loss of each expression.
const TEST_FRACTION: f64 = 0.25;

/// The number of evaluations to find the values that the part must have.
const NEWTON_STEPS: usize = 10;

/// The distance from the solution of a row at which the strategy
/// calculates the derivative on each side, as a part of 1 plus the size of
/// the solution.
const KINK_STEP: f64 = 1e-6;

/// The largest difference of the derivatives on the two sides of a
/// solution, as a part of the larger one, for a row that the fits use.
const MAX_SLOPE_STEP: f64 = 0.5;

/// The largest loss on the test rows, as a part of the variance of the
/// targets, of an expression that the strategy takes as exact.
const EXACT_LOSS: f64 = 1e-10;

/// The largest number of iterations of the fit of the constants of an
/// output with an approximate part.
const FIT_ITERATIONS: usize = 30;

/// The largest number of columns of the polynomial of
/// [`with_flexible_part`]. 5 columns give 26 terms.
const FLEXIBLE_COLUMNS: usize = 5;

/// The probability that the part is a large arithmetic subexpression, if
/// the strategy replaces a subexpression.
const LARGE_PART: f64 = 0.9;

/// The smallest number of nodes of a large subexpression.
const LARGE_NODES: usize = 4;

/// The probability that the strategy fits the shape of the waves. A wave
/// with a long period approximates a smooth part, and such an expression
/// takes the place of a better expression of a different shape. With the
/// probability 1, the search recovered fewer problems that have no sine,
/// and a round took 36% more time. `EXPERIMENTS.md` has the comparison of
/// 0.15 and 0.25.
const WAVES_PROBABILITY: f64 = 0.15;

/// The smallest number of rows that give an expression.
const MIN_ROWS: usize = 12;

/// The number of the trunk name that stands for the part. No table can have
/// a column with a trunk name, and no candidate has so many expressions.
const PART: usize = 1_000_000;

/// Returns the output with the variable of the part in the place of a random
/// subexpression, or with the variable added to it, and the expression that
/// the part has at present. The subexpression is most often a large
/// arithmetic subexpression, see [`large_part_weights`].
fn with_part(node: &Node, focus: Option<&Focus>, rng: &mut SearchRng) -> Option<(Node, Node)> {
    let part = Node::var(trunk_name(PART));
    if rng.random_bool(ADD_TERM) {
        return Some((without_a_term(node, rng) + part, Node::constant(0)));
    }
    let large = rng
        .random_bool(LARGE_PART)
        .then(|| Focus::with_weights(large_part_weights(node)));
    let path = choose_path(rng, node, is_real, large.as_ref().or(focus))?;
    let mut output = node.clone();
    let place = output.get_mut(path.iter())?;
    let present = std::mem::replace(place, part);
    Some((output, present))
}

/// Returns true if the expression has only constants, variables, negations
/// and binary operations that are not a minimum, a maximum or a remainder.
fn is_arithmetic(node: &Node) -> bool {
    let here = node.as_const().is_some()
        || node.as_var().is_some()
        || node
            .as_unary()
            .is_some_and(|unary| matches!(unary.op(), UnaryOp::Negate))
        || node.as_binary().is_some_and(|binary| {
            !matches!(binary.op(), BinaryOp::Min | BinaryOp::Max | BinaryOp::Rem)
        });
    here && node.children().all(is_arithmetic)
}

/// Returns a weight for each node of the expression, in the order of the
/// ids of a `NodeIndex`. The weight of an arithmetic subexpression with at
/// least [`LARGE_NODES`] nodes is its number of nodes. Each other weight is
/// 0.
///
/// The search often approximates an inner part of the formula with a
/// polynomial that becomes larger in each round. Such a subexpression is
/// arithmetic and has many nodes. A shape that fits the values of this
/// part can replace it with the correct expression.
fn large_part_weights(node: &Node) -> Vec<f64> {
    let index = NodeIndex::new(node);
    index
        .ids()
        .map(|id| {
            index
                .node(node, id)
                .filter(|part| is_arithmetic(part))
                .map(node_count)
                .filter(|nodes| *nodes >= LARGE_NODES)
                .map_or(0.0, |nodes| nodes as f64)
        })
        .collect()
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
    table: &Table,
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
    let batch = table.batch_for(None, &columns).ok()?;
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
    // The derivative on each side of the solution. See `is_smooth`.
    let beside = |sign: f64| -> Vec<f64> {
        solutions
            .iter()
            .map(|s| s.part + sign * KINK_STEP * (1.0 + s.part.abs()))
            .collect()
    };
    let below = evaluate(&beside(-1.0));
    let above = evaluate(&beside(1.0));
    Some(
        solutions
            .into_iter()
            .zip(below.into_iter().zip(above))
            .map(|(solution, (below, above))| {
                let weight = solution.slope * solution.slope;
                if solution.part.is_finite() && weight.is_finite() && is_smooth(below, above) {
                    (solution.part, weight)
                } else {
                    (0.0, 0.0)
                }
            })
            .unzip(),
    )
}

/// Returns true if the derivative of the output with respect to the part
/// is almost the same on the two sides of a value of the part. `below` and
/// `above` are the value and the derivative of the output on each side.
///
/// If the output is `min(d, s)` and the target of a row is `d`, each part
/// `s` that is at least `d` is a solution. Newton's method stops at
/// `s = d`, where the derivative has a step. Such a row gives only a limit
/// of the part and not its value, so it must have the weight 0. The same
/// applies to `max`, to an absolute value and to a condition.
fn is_smooth(below: Option<(f64, f64)>, above: Option<(f64, f64)>) -> bool {
    match (below, above) {
        (Some((_, below)), Some((_, above))) => {
            (above - below).abs() <= MAX_SLOPE_STEP * above.abs().max(below.abs())
        }
        _ => false,
    }
}

/// Returns the expression with its constants fitted to the targets of the
/// batch, or `None` if the fit fails.
fn fitted(node: &Node, batch: &Batch) -> Option<Node> {
    let options = FitOptions {
        max_iterations: FIT_ITERATIONS,
        ..FitOptions::default()
    };
    fit_constants(&BatchTrace::collect(node, batch), &options)
        .ok()
        .map(|report| report.expr)
}

/// Returns the output with its other constants fitted again, and the part
/// that the fit used. `fit` has the values that the part must have.
///
/// The other constants of the output were fitted with the present part.
/// If the present part is only an approximation, these constants have
/// errors, and so have the values that the part must have. The function
/// puts a polynomial of the columns in the place of the part, which
/// approximates the correct part better, and fits all constants. The
/// values that the part must have for the new constants have smaller
/// errors.
fn with_flexible_part(
    output: &Node,
    fit: &Batch,
    batch: &Batch,
    rng: &mut SearchRng,
) -> Option<(Node, Node)> {
    let rows = fit.sample_count();
    let columns = random_subset(real_columns(fit, <[f64]>::to_vec), FLEXIBLE_COLUMNS, rng);
    let terms = polynomial_terms(&columns, rows);
    if 2 * terms.len() > rows {
        return None;
    }
    let features: Vec<Feature> = terms
        .iter()
        .filter_map(|term| Feature::new(term, Use::Alone, &[]))
        .collect();
    let all: Vec<usize> = (0..features.len()).collect();
    let polynomial = Regression::new(features, fit.targets()?).sum(&all, Use::Alone, 1.0)?;
    let mut whole = fitted(&filled(output, &polynomial), batch)?;
    // The fit keeps the structure, so the part is at the same path.
    let name = trunk_name(PART);
    let index = NodeIndex::new(output);
    let path = index
        .ids()
        .find(|id| {
            let variable = index.node(output, *id).and_then(Node::as_var);
            variable.is_some_and(|variable| variable.ident() == name)
        })
        .and_then(|id| index.path(id))?;
    let place = whole.get_mut(path.iter())?;
    let part = std::mem::replace(place, Node::var(name));
    Some((whole, part))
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
                let (batch, weights) = trunk_site(index, candidate, batches, ctx.evaluation)?;
                let targets = batch.targets()?;
                let total: f64 = weights.iter().sum();
                let pairs = || targets.iter().zip(&weights);
                let mean = pairs().map(|(t, w)| t * w).sum::<f64>() / total;
                let variance = pairs().map(|(t, w)| w * (t - mean).powi(2)).sum::<f64>() / total;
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

/// Returns the batch with only the samples at `rows`, in that order. The
/// rows increase and no row is there two times.
fn picked(batch: &Batch, rows: &[usize]) -> Option<Batch> {
    let mut weights = vec![0.0; batch.sample_count()];
    rows.iter().for_each(|row| weights[*row] = 1.0);
    // Each picked sample has the weight 1 and each other sample has the
    // weight 0, so the draw takes each picked sample one time.
    batch.resample(&weights, rows.len()).ok()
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
        weights,
        variance,
    } = Targets::new(site, candidate, &batches, ctx)?;
    // For a large table, the strategy uses rows at equal distances. See
    // [`MAX_FIT_ROWS`]. The batch of a trunk expression of the slot level
    // has more samples than the table has rows, and is used whole.
    let whole = ctx.evaluation.table();
    let large = batch.sample_count() == whole.rows() && whole.rows() > MAX_FIT_ROWS;
    let (batch, row_weights, table) = if large {
        let rows = whole.subsample_rows(MAX_FIT_ROWS);
        (
            Cow::Owned(picked(&batch, &rows)?),
            select(&weights, &rows),
            Cow::Owned(whole.subsample(MAX_FIT_ROWS)),
        )
    } else {
        (batch, weights, Cow::Borrowed(whole))
    };
    let (batch, table) = (batch.as_ref(), table.as_ref());
    let stats = site.stats(member, ctx.evaluation)?;
    let focus = Focus::of(&stats, ctx.options.focus);
    let (output, present) = with_part(node, focus.as_ref(), rng)?;
    let targets = batch.targets()?;
    let test: Vec<bool> = targets
        .iter()
        .map(|_| rng.random_bool(TEST_FRACTION))
        .collect();
    // Returns the batch for the fits of the shapes: the values that the
    // part must have, for the rows that are not test rows.
    let fit_batch = |output: &Node, present: &Node| -> Option<Batch> {
        let (needed, slopes) = needed(output, present, batch, candidate, table)?;
        let fit_weights: Vec<f64> = slopes
            .iter()
            .zip(&row_weights)
            .zip(&test)
            .map(|((slope, weight), test)| if *test { 0.0 } else { slope * weight })
            .collect();
        let rows = fit_weights.iter().filter(|weight| **weight > 0.0).count();
        (rows >= MIN_ROWS)
            .then(|| {
                // A large table gives fewer samples than it has rows with a
                // weight. See [`MAX_FIT_ROWS`].
                batch
                    .clone()
                    .with_targets(needed)
                    .and_then(|batch| batch.resample(&fit_weights, rows.min(MAX_FIT_ROWS)))
                    .ok()
            })
            .flatten()
    };
    let first = fit_batch(&output, &present)?;
    // The batch of a trunk expression has no exact targets, so the other
    // constants of a trunk expression do not get a new fit.
    let refit = match site {
        Site::Output(_) => with_flexible_part(&output, &first, batch, rng)
            .and_then(|(output, part)| Some((fit_batch(&output, &part)?, output))),
        Site::Trunk(_) => None,
    };
    let (fit, output) = refit.unwrap_or((first, output));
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
        // An expression with almost no loss is before each other
        // expression. The cost of its nodes must not put an approximation
        // with fewer nodes before it.
        let cost = if loss <= EXACT_LOSS {
            0.0
        } else {
            1.0 + node_cost(node)
        };
        loss.is_finite().then_some(loss + cost)
    };
    let mut found: Vec<(f64, Node)> = Shape::ALL
        .iter()
        .filter_map(|shape| {
            // The scan of the initial population fits the waves each time.
            if matches!(shape, Shape::Waves) && !rng.random_bool(WAVES_PROBABILITY) {
                return None;
            }
            shape
                .expressions(&fit, rng)
                .into_iter()
                .map(|part| filled(&output, &part))
                .filter_map(|node| Some((score(&node)?, node)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
        })
        .collect();
    // The needed values have errors if the other constants of the output
    // are not exact, and no shape is then exact. A fit of all constants of
    // the output with an approximate part removes these errors if the
    // part has the correct structure.
    if matches!(site, Site::Output(_)) && found.iter().all(|(score, _)| *score > EXACT_LOSS) {
        let approximate: Vec<Node> = Shape::ALL
            .iter()
            .flat_map(|shape| shape.approximations(&fit, rng))
            .collect();
        let exact = approximate
            .iter()
            .filter_map(|part| fitted(&filled(&output, part), batch))
            .filter_map(|node| Some((score(&node)?, node)))
            .filter(|(score, _)| *score <= EXACT_LOSS);
        found.extend(exact);
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best = found
        .into_iter()
        .map(|(_, node)| node)
        .take(ctx.options.proposals_per_strategy);
    Some(site.offspring(candidate, best))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_picked_samples_are_the_rows_of_the_subsample_of_the_table() {
        let text: String = std::iter::once("x,y\n".to_string())
            .chain((0..100).map(|i| format!("{i},{}\n", 2 * i)))
            .collect();
        let options = crate::csv::CsvOptions {
            outputs: vec!["y".to_string()],
            ..Default::default()
        };
        let table = crate::csv::read_csv(text.as_bytes(), &options).unwrap();
        let batch = table.batch_for(Some(0), &[]).unwrap();
        let drawn = picked(&batch, &table.subsample_rows(7)).unwrap();
        let expected = table.subsample(7).batch_for(Some(0), &[]).unwrap();
        assert_eq!(drawn.column("x"), expected.column("x"));
        assert_eq!(drawn.targets(), expected.targets());
        assert_eq!(drawn.sample_count(), 7);
    }

    #[test]
    fn a_limit_or_an_absolute_value_is_not_arithmetic() {
        let arithmetic = |text: &str| is_arithmetic(&text.parse::<Node>().unwrap());
        assert!(arithmetic("(2 * x - 1) / pow(z, 2)"));
        assert!(!arithmetic("x + min(z, 1)"));
        assert!(!arithmetic("x * |z|"));
        assert!(!arithmetic("x + rem(z, 2)"));
    }

    #[test]
    fn only_a_large_arithmetic_subexpression_has_a_weight() {
        let node: Node = "min(d, x * z + x)".parse().unwrap();
        // The pre-order is the minimum, `d`, the sum, the product, `x`,
        // `z`, `x`. Only the sum has 4 nodes or more and no limit.
        assert_eq!(
            large_part_weights(&node),
            [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn a_row_with_the_same_derivative_on_each_side_is_smooth() {
        assert!(is_smooth(Some((1.0, 2.0)), Some((1.1, 2.0001))));
    }

    #[test]
    fn a_row_at_a_limit_is_not_smooth() {
        // Above the limit, the part has no effect on the output.
        assert!(!is_smooth(Some((1.0, 2.0)), Some((1.0, 0.0))));
        // An absolute value changes the sign of the derivative.
        assert!(!is_smooth(Some((1.0, -1.0)), Some((1.0, 1.0))));
    }

    #[test]
    fn a_row_with_no_value_on_one_side_is_not_smooth() {
        assert!(!is_smooth(None, Some((1.0, 1.0))));
        assert!(!is_smooth(Some((1.0, 1.0)), None));
    }
}
