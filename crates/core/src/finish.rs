//! The post-processing of each new candidate: simplification, the fit of
//! the constants, the validity checks and the score.

use std::collections::BTreeSet;
use std::ops::AddAssign;
use std::time::{Duration, Instant};

use minicas::core::TyValue;
use minicas::core::ast::{Coefficients, Node, Order, fold};
use minicas::rules::{Cancellation, RuleSet, SimplifyError, SimplifyOptions, simplify_with};
use minicas::stats::{
    Batch, BatchTrace, ExprStats, FitOptions, Loss, Parameters, fit_constants, fittable_constants,
    log_space_candidates,
};
use rand::RngExt;

use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{Evaluation, trunk_uses};
use crate::expr::{constant, node_count, substitute, uses_variable};
use crate::joint_fit::{FitLimits, FitMethod, JointFitError, gradient_fit, joint_fit};
use crate::objective::Objective;
use crate::rng::SearchRng;
use crate::strategy::{StrategyOptions, tune_all};

/// The effort of the fit of the constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitEffort {
    /// The usual fit: at most 50 iterations of Levenberg-Marquardt, and it
    /// stops early when the loss decreases slowly.
    Normal,
    /// A longer fit: at most 200 iterations, until the loss is almost
    /// constant. The `Fit` strategy uses it when the
    /// usual fit did not converge. For a large table, it is the usual
    /// fit on one subsample of the rows, because an
    /// exact fit of a subsample is not an exact fit of the table.
    Long,
    /// The longer fit on all rows, also for a large table. The `Fit`
    /// strategy uses it for a part of its uses on a large table, so that
    /// some constants of the population are exact for all rows.
    LongAllRows,
}

impl FitEffort {
    /// Returns the limits of the fit with the method.
    ///
    /// Most iterations of a strict fit decrease the loss by less than
    /// 1e-4 of its value, and most new candidates do not enter the
    /// population. The `Fit` strategy fits the members with the strict
    /// limit.
    ///
    /// A gradient descent has the same tolerances, and the numbers of
    /// steps of its options.
    fn limits(self, method: &FitMethod) -> FitLimits {
        let limits = match self {
            Self::Normal => FitLimits {
                iterations: 50,
                tolerance: 1e-4,
            },
            Self::Long | Self::LongAllRows => FitLimits {
                iterations: 200,
                tolerance: 1e-12,
            },
        };
        match (method, self) {
            (FitMethod::LevenbergMarquardt, _) => limits,
            (FitMethod::GradientDescent(options), Self::Normal) => FitLimits {
                iterations: options.steps,
                ..limits
            },
            (FitMethod::GradientDescent(options), Self::Long | Self::LongAllRows) => FitLimits {
                iterations: options.long_steps,
                ..limits
            },
        }
    }
}

/// The settings and the data of the post-processing of one candidate.
#[derive(Clone, Copy)]
pub(crate) struct FinishOptions<'a> {
    /// The effort of the fit of the constants.
    pub(crate) effort: FitEffort,
    /// The simplifications before and after the fit.
    pub(crate) simplifications: Simplifications,
    /// The table and its batches.
    pub(crate) evaluation: &'a Evaluation,
    /// The objective that gives the score.
    pub(crate) objective: &'a dyn Objective,
    /// The options of the strategies, for the limits of the size.
    pub(crate) strategy: &'a StrategyOptions,
    /// The index of the subsample for the last stage of the fit of a large
    /// table. See [`Evaluation::polish_sample`].
    pub(crate) polish_sample: usize,
    /// The largest score on the subsample for which a candidate gets a
    /// score on all rows, or `None` to score each candidate on all rows.
    /// See [`screen`].
    pub(crate) screen: Option<f64>,
}

/// Whether a step of the post-processing simplifies the expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Simplification {
    /// Simplify each expression, with or without the cancellation step.
    Run(Cancellation),
    /// Keep the expressions as they are.
    Skip,
}

impl Simplification {
    /// Applies the simplification to the expression.
    ///
    /// # Errors
    ///
    /// Returns the error of the simplification.
    fn apply(self, node: &mut Node) -> Result<(), SimplifyError> {
        match self {
            Self::Run(cancellation) => simplify(node, cancellation),
            Self::Skip => Ok(()),
        }
    }
}

/// The probability that a simplification of [`Simplifications::choose`]
/// has the cancellation step.
///
/// The step multiplies out the products of a sum to find terms that
/// cancel. It takes about 40% of the time of the simplification, and it
/// rarely changes the expression.
const CANCELLATION_PROBABILITY: f64 = 0.1;

/// The simplifications of the post-processing of one candidate. They take
/// more than half of the time of a search if each candidate gets both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Simplifications {
    /// The simplification before the fit.
    before_fit: Simplification,
    /// The simplification after the fit.
    after_fit: Simplification,
}

impl Simplifications {
    /// Both simplifications, with the cancellation step.
    pub(crate) const ALL: Self = Self {
        before_fit: Simplification::Run(Cancellation::Apply),
        after_fit: Simplification::Run(Cancellation::Apply),
    };

    /// Returns simplifications that each run with the probability. Each
    /// one that runs has the cancellation step with the probability
    /// [`CANCELLATION_PROBABILITY`].
    pub(crate) fn choose(probability: f64, rng: &mut SearchRng) -> Self {
        let mut step = || {
            if !rng.random_bool(probability) {
                Simplification::Skip
            } else if rng.random_bool(CANCELLATION_PROBABILITY) {
                Simplification::Run(Cancellation::Apply)
            } else {
                Simplification::Run(Cancellation::Skip)
            }
        };
        Self {
            before_fit: step(),
            after_fit: step(),
        }
    }
}

/// The counts of the events of the post-processing. A minicas function
/// that fails for one candidate is not a failure of the search. The
/// candidate is discarded or kept as it is, and the event is counted here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Events {
    /// Candidates discarded because the fold or the simplification failed.
    pub simplify_failed: usize,
    /// Candidates discarded because an expression has too many nodes.
    pub too_large: usize,
    /// Fits that returned an error. The output keeps the constants that it
    /// had before the fit.
    pub fit_failed: usize,
    /// Candidates discarded because they have no real value for a row or
    /// their loss is not finite.
    pub invalid: usize,
    /// Candidates of a large table discarded because their score on a
    /// subsample of the rows is too high for the population.
    pub screened: usize,
    /// The time of each step of the post-processing. The time does not
    /// change the result of the search.
    pub times: FinishTimes,
}

impl AddAssign for Events {
    fn add_assign(&mut self, other: Self) {
        self.simplify_failed += other.simplify_failed;
        self.too_large += other.too_large;
        self.fit_failed += other.fit_failed;
        self.invalid += other.invalid;
        self.screened += other.screened;
        self.times += other.times;
    }
}

/// The time of each step of the post-processing, summed over the
/// candidates. Each thread adds its own time, so the sum over a round can
/// be longer than the round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FinishTimes {
    /// The simplification before the fit and the check of the size.
    pub prepare: Duration,
    /// The fit of the constants.
    pub fit: Duration,
    /// The tuning of the constants of the comparisons.
    pub tune: Duration,
    /// The simplification after the fit, the evaluation and the score.
    pub evaluate: Duration,
}

impl FinishTimes {
    /// Returns the sum of the times of the steps.
    pub fn total(&self) -> Duration {
        self.prepare + self.fit + self.tune + self.evaluate
    }
}

impl AddAssign for FinishTimes {
    fn add_assign(&mut self, other: Self) {
        self.prepare += other.prepare;
        self.fit += other.fit;
        self.tune += other.tune;
        self.evaluate += other.evaluate;
    }
}

/// Simplifies the expression with the default rules. `cancellation`
/// selects whether each pass has the cancellation step. Each constant
/// coefficient of a product stays one constant in front of the product:
/// `1/2 * x` does not become `x / 2`. The fit then changes a factor and
/// not a divisor, because the fit of a divisor can diverge.
///
/// # Errors
///
/// Returns the error of the simplification.
pub(crate) fn simplify(node: &mut Node, cancellation: Cancellation) -> Result<(), SimplifyError> {
    simplify_with(
        node,
        SimplifyOptions::new(RuleSet::Default)
            .coefficients(Coefficients::Whole)
            .cancellation(cancellation),
    )
}

/// The largest number of bits that both the numerator and the denominator
/// of a constant can have before [`round_large_constants`] replaces the
/// constant with a float. The exact value of a float has a numerator or a
/// denominator with at most 53 bits, so the limit never changes a float.
const MAX_CONSTANT_BITS: u64 = 64;

/// Replaces each constant whose numerator and denominator both have more
/// than 64 bits with the nearest float. Returns `None` if such a constant
/// has no finite nearest float.
///
/// The fold and the simplification can multiply constants, and the
/// numerator and the denominator of the product can have thousands of
/// bits. The limit keeps the constants and the text of the model short.
/// The search evaluates with floats, so the extra bits have no use.
pub(crate) fn round_large_constants(node: &mut Node) -> Option<()> {
    let mut finite = true;
    node.walk_mut(Order::Pre, &mut |n| {
        let rounded = n.as_const().and_then(|c| match c.value() {
            TyValue::Rational(r) if r.numer().bits().min(r.denom().bits()) > MAX_CONSTANT_BITS => {
                Some(c.value().to_f64().filter(|v| v.is_finite()))
            }
            _ => None,
        });
        match rounded {
            Some(Some(value)) => *n = constant(value),
            Some(None) => finite = false,
            None => {}
        }
    });
    finite.then_some(())
}

/// The number of significant bits of a constant after
/// [`shorten_constants`]. It gives a relative error of about 1e-6.
const SHORT_CONSTANT_BITS: u32 = 20;

/// Returns the value rounded to [`SHORT_CONSTANT_BITS`] significant bits.
fn shorten(value: f64) -> f64 {
    let exponent = value.abs().log2().floor() as i32;
    let scale = 2f64.powi(SHORT_CONSTANT_BITS as i32 - 1 - exponent);
    let short = (value * scale).round() / scale;
    // The scale of a very small or a very large value is not finite or is
    // zero.
    if short.is_finite() { short } else { value }
}

/// Rounds each constant whose numerator or denominator has more than 20
/// bits to 20 significant bits. A short fraction such as `1/3` does not
/// change.
///
/// The simplification calculates with exact fractions, and most of its
/// time is the arithmetic of the 53-bit fractions of fitted constants.
/// Short constants make it about 40% faster. Use this function only if a
/// fit follows or if the values of the constants have no effect.
pub(crate) fn shorten_constants(node: &mut Node) {
    node.walk_mut(Order::Pre, &mut |n| {
        let short = n.as_const().and_then(|c| match c.value() {
            TyValue::Rational(r)
                if r.numer().bits().max(r.denom().bits()) > u64::from(SHORT_CONSTANT_BITS) =>
            {
                c.value().to_f64().filter(|v| v.is_finite() && *v != 0.0)
            }
            _ => None,
        });
        if let Some(value) = short {
            *n = constant(shorten(value));
        }
    });
}

/// Returns the expression with each constant subexpression replaced by
/// its value, then simplified unless `simplification` is `Skip`. Returns `None`
/// if either step fails.
///
/// `constant_columns` has the name and the value of each input column
/// with one value (see [`Evaluation::constant_columns`]). The value
/// replaces each use of such a column. An expression with such a use is
/// always simplified, because the fold does not remove a product with
/// zero.
///
/// The simplification gets short constants (see [`shorten_constants`]),
/// because the fit that follows calculates the constants again.
///
/// The fold comes first. The text `1/4` parses as the quotient of two
/// constants, and the fold makes it one constant. The simplification
/// keeps a constant as one node.
fn prepare(
    node: &Node,
    simplification: Simplification,
    constant_columns: &[(String, f64)],
) -> Option<Node> {
    let value = |name: &str| {
        constant_columns
            .iter()
            .find(|(column, _)| column == name)
            .map(|(_, value)| *value)
    };
    let uses_constant_column = node.variables().any(|var| value(var.ident()).is_some());
    let (mut node, simplification) = if uses_constant_column {
        let replaced = substitute(node, |name| value(name).map(constant));
        let simplification = match simplification {
            Simplification::Skip => Simplification::Run(Cancellation::Skip),
            run @ Simplification::Run(_) => run,
        };
        (replaced, simplification)
    } else {
        (node.clone(), simplification)
    };
    fold(&mut node).ok()?;
    round_large_constants(&mut node)?;
    if simplification != Simplification::Skip {
        shorten_constants(&mut node);
    }
    simplification.apply(&mut node).ok()?;
    round_large_constants(&mut node)?;
    Some(node)
}

/// Returns the expression with its constants fitted to the targets of
/// the batch. If the fit fails, returns the expression unchanged and
/// counts the failure.
///
/// The constants to fit on a log scale come from the statistics of the
/// expression over `sample`, a batch with fewer rows, because the
/// statistics of each node are costly.
fn fit_output(
    node: &Node,
    batch: &Batch,
    sample: &Batch,
    limits: FitLimits,
    events: &mut Events,
) -> Node {
    if fittable_constants(node).is_empty() {
        return node.clone();
    }
    let stats = ExprStats::collect(node, sample, Loss::SquaredError);
    let log = log_space_candidates(node, &stats)
        .expect("the statistics are of the expression, so they are not stale");
    let options = FitOptions {
        parameters: Parameters::with_log_scale(node, &log),
        max_iterations: limits.iterations,
        tolerance: limits.tolerance,
        ..FitOptions::default()
    };
    match fit_constants(&BatchTrace::collect(node, batch), &options) {
        Ok(report) => report.expr,
        Err(_) => {
            events.fit_failed += 1;
            node.clone()
        }
    }
}

/// Returns the candidate with the trunk expressions that no output uses
/// removed. An output uses a trunk expression directly, or through a
/// trunk expression that it uses. The other trunk expressions get new
/// numbers in their order, and the outputs and the trunk expressions use
/// the new names.
pub(crate) fn drop_unused_trunk(candidate: &Candidate) -> Candidate {
    let names: Vec<String> = (0..candidate.trunk().len()).map(trunk_name).collect();
    // A trunk expression uses only earlier ones, so one pass from the last
    // to the first finds each used expression.
    let used: Vec<bool> = (0..names.len()).rev().fold(
        names
            .iter()
            .map(|name| {
                candidate
                    .outputs()
                    .iter()
                    .any(|output| uses_variable(output, name))
            })
            .collect(),
        |mut used: Vec<bool>, index| {
            if used[index] {
                trunk_uses(&candidate.trunk()[index])
                    .filter(|earlier| *earlier < index)
                    .for_each(|earlier| used[earlier] = true);
            }
            used
        },
    );
    if used.iter().all(|u| *u) {
        return candidate.clone();
    }
    // The new name of each used trunk expression.
    let renamed: Vec<Option<String>> = used
        .iter()
        .scan(0, |next, used| {
            Some(used.then(|| {
                *next += 1;
                trunk_name(*next - 1)
            }))
        })
        .collect();
    let rename = |node: &Node| {
        substitute(node, |name| {
            let index = names.iter().position(|old| old == name)?;
            renamed[index].as_deref().map(Node::var)
        })
    };
    let trunk = candidate
        .trunk()
        .iter()
        .zip(&used)
        .filter(|(_, used)| **used)
        .map(|(node, _)| rename(node))
        .collect();
    let outputs = candidate.outputs().iter().map(rename).collect();
    candidate.with_parts(trunk, outputs)
}

/// Returns the candidate with its constants fitted, or `None` if the
/// candidate is not valid. A normal fit of a table with 1000 rows or more
/// has two stages: a fit on the subsample of
/// [`Evaluation::fit_sample`], then at most [`POLISH_ITERATIONS`]
/// iterations on all rows. For a large table, the stage on all rows uses
/// the subsample of [`Evaluation::polish_sample`], except for
/// [`FitEffort::LongAllRows`].
fn fit(
    candidate: &Candidate,
    effort: FitEffort,
    method: &FitMethod,
    evaluation: &Evaluation,
    polish_sample: usize,
    events: &mut Events,
) -> Option<Candidate> {
    let limits = effort.limits(method);
    // The stage on all rows uses a subsample of a large table. If the
    // candidate has no value for a row of that subsample, the stage has
    // no result and the caller keeps the constants of the candidate.
    let subsample = evaluation.polish_sample(polish_sample);
    let all = subsample.unwrap_or(evaluation);
    match (effort, evaluation.fit_sample()) {
        (FitEffort::Normal, Some(sample)) => {
            // The first stage fits on the subsample. If the candidate has
            // no value for a row of the subsample, the second stage starts
            // from the constants of the candidate.
            let rough = fit_rows(candidate, limits, method, sample, events)
                .unwrap_or_else(|| candidate.clone());
            let polish = FitLimits {
                iterations: POLISH_ITERATIONS.min(limits.iterations),
                ..limits
            };
            fit_rows(&rough, polish, method, all, events)
        }
        (FitEffort::LongAllRows, _) => fit_rows(candidate, limits, method, evaluation, events),
        // An exact fit of a subsample is not an exact fit of the table, so
        // the longer fit of a large table has the usual limits.
        (FitEffort::Long, _) if subsample.is_some() => fit_rows(
            candidate,
            FitEffort::Normal.limits(method),
            method,
            all,
            events,
        ),
        (FitEffort::Normal | FitEffort::Long, _) => {
            fit_rows(candidate, limits, method, all, events)
        }
    }
}

/// The number of values that the evaluator of an expression holds for
/// each sample in a joint fit, in addition to one value for each column
/// that the expression uses. The number is from measurements of the
/// memory of a fit on all rows (`EXPERIMENTS.md`).
const VALUES_PER_SAMPLE: u64 = 2;

/// Returns an estimate of the memory of a fit of the candidate on all
/// rows of the evaluation ([`FitEffort::LongAllRows`]), in bytes.
///
/// In a joint fit, the evaluator of each expression holds a copy of each
/// column that the expression uses and [`VALUES_PER_SAMPLE`] more values,
/// for each sample. A sample is a row, or a slot of a row for a trunk
/// expression. With Levenberg-Marquardt, the fit also holds `J^T J` for
/// the current constants, for the next constants, for the solution of
/// the equations, and for each chunk that the threads calculate at the
/// same time. The fit of a candidate with no trunk with
/// Levenberg-Marquardt holds, for one output at a time, at most one value
/// for each node and one derivative for each constant, for each row.
///
/// The estimate is for the limit of the memory of a search
/// ([`crate::MemoryLimit`]). It is not exact.
pub(crate) fn all_rows_fit_bytes(
    candidate: &Candidate,
    evaluation: &Evaluation,
    strategy: &StrategyOptions,
) -> u64 {
    const VALUE: u64 = size_of::<f64>() as u64;
    let table = evaluation.table();
    let rows = table.rows() as u64;
    let slots = table.slot_count().unwrap_or(1) as u64;
    let constants = |node: &Node| fittable_constants(node).len() as u64;
    let joint = !candidate.trunk().is_empty();
    if let (FitMethod::LevenbergMarquardt, false) = (&strategy.fit_method, joint) {
        return candidate
            .outputs()
            .iter()
            .map(|node| rows * VALUE * (node_count(node) as u64 + constants(node)))
            .max()
            .unwrap_or(0);
    }
    let values = |node: &Node, samples: u64| {
        let columns: BTreeSet<&str> = node.variables().map(|variable| variable.ident()).collect();
        samples * VALUE * (columns.len() as u64 + VALUES_PER_SAMPLE)
    };
    // The level of a trunk expression needs the whole trunk. The estimate
    // uses the larger number of samples for each trunk expression.
    let trunk: u64 = candidate
        .trunk()
        .iter()
        .map(|node| values(node, rows * slots))
        .sum();
    let outputs: u64 = candidate
        .outputs()
        .iter()
        .map(|node| values(node, rows))
        .sum();
    let equations = match strategy.fit_method {
        FitMethod::LevenbergMarquardt => {
            let count: u64 = candidate
                .trunk()
                .iter()
                .chain(candidate.outputs())
                .map(constants)
                .sum();
            // `J^T J` has the values up to the diagonal.
            let matrix = count * count / 2 * VALUE;
            let group = evaluation
                .chunks()
                .len()
                .clamp(1, rayon::current_num_threads()) as u64;
            (3 + group) * matrix
        }
        FitMethod::GradientDescent(_) => 0,
    };
    trunk.saturating_add(outputs).saturating_add(equations)
}

/// The largest number of iterations of the fit on all rows after the fit
/// on the subsample.
const POLISH_ITERATIONS: usize = 10;

/// Returns the candidate with its constants fitted on the rows of the
/// evaluation, within the limits, or `None` if the candidate has no real
/// value for a row. With [`FitMethod::LevenbergMarquardt`], a candidate
/// with no trunk gets a fit of each output, and a candidate with a trunk
/// gets the joint fit of all constants. With
/// [`FitMethod::GradientDescent`], each candidate gets the gradient
/// descent on all constants.
fn fit_rows(
    candidate: &Candidate,
    limits: FitLimits,
    method: &FitMethod,
    evaluation: &Evaluation,
    events: &mut Events,
) -> Option<Candidate> {
    let joint = match method {
        FitMethod::GradientDescent(options) => {
            Some(gradient_fit(candidate, evaluation, options, limits))
        }
        FitMethod::LevenbergMarquardt if !candidate.trunk().is_empty() => {
            Some(joint_fit(candidate, evaluation, limits))
        }
        FitMethod::LevenbergMarquardt => None,
    };
    if let Some(result) = joint {
        return match result {
            Ok(fitted) => Some(fitted),
            Err(JointFitError::NoParameters) => Some(candidate.clone()),
            Err(JointFitError::NoValue) => None,
        };
    }
    let batches = evaluation.batches(candidate).ok()?;
    let outputs = candidate
        .outputs()
        .iter()
        .zip(batches.iter().zip(evaluation.sample_batches()))
        .map(|(node, (batch, sample))| fit_output(node, batch, sample, limits, events))
        .collect();
    Some(candidate.with_parts(Vec::new(), outputs))
}

/// Returns the candidate with the constants of its comparisons tuned and
/// the other constants fitted again. Returns the candidate unchanged if
/// that does not decrease the loss.
///
/// The derivative of the loss with respect to the constant of a comparison
/// is zero, so the fit cannot change it.
///
/// The tuning and the comparison of the two losses use the rows of the
/// last stage of the fit: the subsample of a large table, except for
/// [`FitEffort::LongAllRows`].
fn tune(
    fitted: Candidate,
    effort: FitEffort,
    method: &FitMethod,
    evaluation: &Evaluation,
    polish_sample: usize,
    events: &mut Events,
) -> Candidate {
    let rows = match effort {
        FitEffort::LongAllRows => evaluation,
        FitEffort::Normal | FitEffort::Long => evaluation
            .polish_sample(polish_sample)
            .unwrap_or(evaluation),
    };
    let total = |candidate: &Candidate| {
        rows.loss(candidate)
            .map_or(f64::INFINITY, |loss| loss.total())
    };
    tune_all(&fitted, rows)
        .and_then(|tuned| fit(&tuned, effort, method, evaluation, polish_sample, events))
        .filter(|tuned| total(tuned) < total(&fitted))
        .unwrap_or(fitted)
}

/// Returns the candidate after the post-processing, or `None` if the
/// candidate is discarded. Each discard and each failed fit is counted in
/// `events`.
///
/// 1. Replace each input column that has one value with its value. Fold
///    each expression, and simplify it if `options.simplifications` has
///    the step before the fit or if a column was replaced. Discard on
///    failure.
/// 2. Remove the trunk expressions that no output uses.
/// 3. Discard if an expression has more nodes than the node limit of
///    `options.strategy`, or if there are more than `max_trunk` trunk
///    expressions.
/// 4. Fit the constants with the method of `options.strategy`: each
///    output alone, or all together if there is a trunk or the method is
///    the gradient descent.
/// 5. Tune the constants of the comparisons, and fit again if one changes.
/// 6. Simplify each expression again if `options.simplifications` has the step
///    after the fit, and remove the trunk expressions that no output uses.
///    Discard on failure.
/// 7. For a large table with `options.screen`: discard if the score on
///    the subsample is above the limit (see [`screen`]).
/// 8. Evaluate on all rows. Discard if the candidate is not valid.
/// 9. Score the candidate.
pub(crate) fn finish(
    candidate: &Candidate,
    options: &FinishOptions<'_>,
    events: &mut Events,
) -> Option<Scored> {
    let FinishOptions {
        effort,
        simplifications,
        evaluation,
        strategy,
        polish_sample,
        ..
    } = *options;
    let start = Instant::now();
    let prepared = candidate.try_map(|node| {
        prepare(
            node,
            simplifications.before_fit,
            evaluation.constant_columns(),
        )
    });
    events.times.prepare += start.elapsed();
    let Some(prepared) = prepared else {
        events.simplify_failed += 1;
        return None;
    };
    let start = Instant::now();
    let prepared = drop_unused_trunk(&prepared);
    let too_large = prepared.trunk().len() > strategy.max_trunk
        || prepared
            .trunk()
            .iter()
            .chain(prepared.outputs())
            .any(|node| node_count(node) > strategy.node_limit());
    events.times.prepare += start.elapsed();
    if too_large {
        events.too_large += 1;
        return None;
    }
    let start = Instant::now();
    let method = &strategy.fit_method;
    let fitted = fit(&prepared, effort, method, evaluation, polish_sample, events);
    events.times.fit += start.elapsed();
    let Some(fitted) = fitted else {
        events.invalid += 1;
        return None;
    };
    let start = Instant::now();
    let fitted = tune(fitted, effort, method, evaluation, polish_sample, events);
    events.times.tune += start.elapsed();
    let start = Instant::now();
    let scored = evaluate(&fitted, options, events);
    events.times.evaluate += start.elapsed();
    scored
}

/// Returns false if the score of the candidate on the subsample of a large
/// table is above `options.screen`. Such a candidate gets no score on all
/// rows, because the population would reject it.
///
/// The score on all rows of a large table is the largest cost of a
/// candidate after the fit, and the population rejects most candidates.
/// The subsample is the subsample of the last stage of the fit
/// ([`Evaluation::polish_sample`]), so its loss is not larger than the
/// loss on all rows in most cases.
///
/// Returns true if there is no limit, if the table is not large, or if
/// the candidate is not valid on the subsample. The evaluation on all
/// rows then decides.
fn screen(candidate: &Candidate, options: &FinishOptions<'_>) -> bool {
    let subsample = options.evaluation.polish_sample(options.polish_sample);
    options
        .screen
        .zip(subsample)
        .and_then(|(limit, subsample)| {
            let loss = subsample.loss(candidate).ok()?;
            Some(options.objective.score(loss.total(), candidate) <= limit)
        })
        .unwrap_or(true)
}

/// Simplifies the fitted candidate, evaluates it and scores it. Returns
/// `None` and counts the event if a step fails.
fn evaluate(
    fitted: &Candidate,
    options: &FinishOptions<'_>,
    events: &mut Events,
) -> Option<Scored> {
    let Some(simplified) = fitted.try_map(|node| {
        let mut node = node.clone();
        options.simplifications.after_fit.apply(&mut node).ok()?;
        round_large_constants(&mut node)?;
        Some(node)
    }) else {
        events.simplify_failed += 1;
        return None;
    };
    let simplified = drop_unused_trunk(&simplified);
    if !screen(&simplified, options) {
        events.screened += 1;
        return None;
    }
    match options.evaluation.evaluate(&simplified) {
        Ok(evaluated) => Some(Scored::new(
            simplified,
            options.evaluation.for_statistics(evaluated),
            options.objective,
        )),
        Err(_) => {
            events.invalid += 1;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    use crate::csv::{CsvOptions, read_csv};
    use crate::objective::NodeCountPenalty;
    use crate::table::Table;

    fn table() -> Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv("x,y\n0,2\n1,5\n2,8\n3,11\n".as_bytes(), &options).unwrap()
    }

    fn run(text: &str) -> (Option<Scored>, Events) {
        let table = table();
        let candidate = Candidate::parse(text, &table).unwrap();
        let mut events = Events::default();
        let result = finish_with(&candidate, &table, &mut events);
        (result, events)
    }

    #[test]
    fn a_short_constant_is_near_the_constant() {
        [
            std::f64::consts::PI,
            -1.234_567_89e-9,
            9.876_543_21e12,
            5e-324,
        ]
        .into_iter()
        .for_each(|value| {
            let error = (shorten(value) - value).abs() / value.abs();
            assert!(error < 1e-6, "{value}: {error}");
        });
    }

    #[test]
    fn shortening_does_not_change_a_short_fraction() {
        let node: Node = "1/3 * x + 5".parse().unwrap();
        let mut node = {
            let mut folded = node;
            fold(&mut folded).unwrap();
            folded
        };
        let before = node.clone();
        shorten_constants(&mut node);
        assert_eq!(node, before);
    }

    #[test]
    fn a_probability_of_zero_or_one_decides_the_simplifications() {
        let mut rng = SearchRng::seed_from_u64(7);
        let none = Simplifications {
            before_fit: Simplification::Skip,
            after_fit: Simplification::Skip,
        };
        (0..20).for_each(|_| {
            assert_eq!(Simplifications::choose(0.0, &mut rng), none);
            let all = Simplifications::choose(1.0, &mut rng);
            assert_ne!(all.before_fit, Simplification::Skip);
            assert_ne!(all.after_fit, Simplification::Skip);
        });
    }

    #[test]
    fn fits_the_constants() {
        let (scored, _) = run("y = 3/4 * x + 1/4");
        let scored = scored.unwrap();
        assert!(
            scored.loss().total() < 1e-20,
            "{} {}",
            scored.candidate(),
            scored.loss().total()
        );
    }

    #[test]
    fn the_gradient_descent_fits_the_constants() {
        let table = table();
        let candidate = Candidate::parse("y = 3/4 * x + 1/4", &table).unwrap();
        let strategy = StrategyOptions {
            fit_method: FitMethod::GradientDescent(crate::GradientOptions::default()),
            ..StrategyOptions::default()
        };
        let evaluation = Evaluation::new(&table);
        let options = FinishOptions {
            effort: FitEffort::Long,
            simplifications: Simplifications::ALL,
            evaluation: &evaluation,
            objective: &NodeCountPenalty::default(),
            strategy: &strategy,
            polish_sample: 0,
            screen: None,
        };
        let before = evaluation.loss(&candidate).unwrap().total();
        let scored = finish(&candidate, &options, &mut Events::default()).unwrap();
        let after = scored.loss().total();
        assert!(after < 1e-3 * before, "{} {after}", scored.candidate());
    }

    #[test]
    fn tunes_a_threshold_and_fits_again() {
        // The slope changes at 2. The fit alone cannot move the threshold.
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let rows: Vec<String> = (0..30)
            .map(|i| {
                let x = f64::from(i) / 5.0 - 1.0;
                format!("{x},{}", if x < 2.0 { 3.0 * x } else { 20.0 - x })
            })
            .collect();
        let table = read_csv(format!("x,y\n{}", rows.join("\n")).as_bytes(), &options).unwrap();
        [
            "y = {5/4 * x if x < 1; otherwise 5/4 * x + 3}",
            "t0 = {5/4 * x if x < 1; otherwise 5/4 * x + 3}\ny = 3/2 * t0",
        ]
        .into_iter()
        .for_each(|text| {
            let candidate = Candidate::parse(text, &table).unwrap();
            let scored = finish_with(&candidate, &table, &mut Events::default()).unwrap();
            assert!(
                scored.loss().total() < 1e-9,
                "{} {}",
                scored.candidate(),
                scored.loss().total()
            );
        });
    }

    /// Returns the result of `finish` with a normal fit of the candidate
    /// on the table.
    fn finish_on(text: &str, table: &Table) -> Option<Scored> {
        let candidate = Candidate::parse(text, table).unwrap();
        finish_with(&candidate, table, &mut Events::default())
    }

    /// Returns the result of `finish` with a normal fit, both
    /// simplifications and the default options.
    fn finish_with(candidate: &Candidate, table: &Table, events: &mut Events) -> Option<Scored> {
        let options = FinishOptions {
            effort: FitEffort::Normal,
            simplifications: Simplifications::ALL,
            evaluation: &Evaluation::new(table),
            objective: &NodeCountPenalty::default(),
            strategy: &StrategyOptions::default(),
            polish_sample: 0,
            screen: None,
        };
        finish(candidate, &options, events)
    }

    #[test]
    fn a_large_table_gives_no_score_on_all_rows_above_the_screen_limit() {
        // 12 000 rows with 3 slots: a large table.
        let table = crate::table::slot_table(12_000);
        let evaluation = Evaluation::new(&table);
        assert!(evaluation.polish_sample_count() > 0);
        let candidate = Candidate::parse("y = 1/2 * x", &table).unwrap();
        let finish_with = |screen: Option<f64>| {
            let options = FinishOptions {
                effort: FitEffort::Normal,
                simplifications: Simplifications::ALL,
                evaluation: &evaluation,
                objective: &NodeCountPenalty::default(),
                strategy: &StrategyOptions::default(),
                polish_sample: 0,
                screen,
            };
            let mut events = Events::default();
            (finish(&candidate, &options, &mut events), events)
        };
        let (scored, events) = finish_with(None);
        let score = scored.unwrap().score();
        assert_eq!(events.screened, 0);
        // The score on the subsample is near the score on all rows.
        let (kept, events) = finish_with(Some(2.0 * score));
        assert_eq!(kept.unwrap().score(), score);
        assert_eq!(events.screened, 0);
        let (discarded, events) = finish_with(Some(0.5 * score));
        assert!(discarded.is_none());
        assert_eq!(events.screened, 1);
    }

    #[test]
    fn a_table_that_is_not_large_has_no_screen() {
        let table = table();
        let candidate = Candidate::parse("y = x", &table).unwrap();
        let options = FinishOptions {
            effort: FitEffort::Normal,
            simplifications: Simplifications::ALL,
            evaluation: &Evaluation::new(&table),
            objective: &NodeCountPenalty::default(),
            strategy: &StrategyOptions::default(),
            polish_sample: 0,
            screen: Some(0.0),
        };
        let mut events = Events::default();
        assert!(finish(&candidate, &options, &mut events).is_some());
        assert_eq!(events.screened, 0);
    }

    #[test]
    fn replaces_a_column_with_one_value_also_with_no_simplification() {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        // `z` is 0 in each row and `w` is 2 in each row.
        let rows: Vec<String> = (0..20).map(|i| format!("{i},0,2,{}", 3 * i + 2)).collect();
        let table = read_csv(format!("x,z,w,y\n{}", rows.join("\n")).as_bytes(), &options).unwrap();
        let none = Simplifications {
            before_fit: Simplification::Skip,
            after_fit: Simplification::Skip,
        };
        let candidate = Candidate::parse("y = 3 * x + 1/4 * z * x + w", &table).unwrap();
        let options = FinishOptions {
            effort: FitEffort::Normal,
            simplifications: none,
            evaluation: &Evaluation::new(&table),
            objective: &NodeCountPenalty::default(),
            strategy: &StrategyOptions::default(),
            polish_sample: 0,
            screen: None,
        };
        let scored = finish(&candidate, &options, &mut Events::default()).unwrap();
        let output = &scored.candidate().outputs()[0];
        assert!(!uses_variable(output, "z"), "{output}");
        assert!(!uses_variable(output, "w"), "{output}");
        assert_eq!(node_count(output), 5, "{output}");
        assert!(scored.loss().total() < 1e-20);
    }

    /// Returns a table with 1280 rows, the real input `x`, the category
    /// input `c` with 4 variants, and the output `y = e[c] * x + 2` with
    /// `e = [3, -1, 5, 2]`. The variant of the row `i` is `i % 4`.
    fn large_category_table() -> Table {
        let body: String = (0..1280_u32)
            .map(|i| {
                let x = f64::from(i % 37) / 10.0 - 1.5;
                let (c, e) = [("A", 3.0), ("B", -1.0), ("C", 5.0), ("D", 2.0)][(i % 4) as usize];
                format!("{x},{c},{}\n", e * x + 2.0)
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv(format!("x,c,y\n{body}").as_bytes(), &options).unwrap()
    }

    #[test]
    fn fits_the_constants_of_a_large_table_with_the_subsample() {
        let body: String = (0..2000_u32)
            .map(|i| {
                let x = f64::from(i) / 100.0 - 10.0;
                format!("{x},{}\n", 3.0 * x + 2.0)
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(format!("x,y\n{body}").as_bytes(), &options).unwrap();
        assert!(Evaluation::new(&table).fit_sample().is_some());
        let scored = finish_on("y = 3/4 * x + 1/4", &table).unwrap();
        let loss = scored.loss().total();
        assert!(loss < 1e-20, "{} has the loss {loss}", scored.candidate());
    }

    #[test]
    fn fits_an_entry_of_a_variant_that_the_subsample_does_not_have() {
        // The subsample has 80 rows, one row in each 16, so it has only
        // the variant A. The fit on all rows must find the other entries.
        let table = large_category_table();
        let sample = Evaluation::new(&table);
        let sample = sample.fit_sample().unwrap().table();
        let variants = match sample.input("c").unwrap().values() {
            crate::table::Values::Category { variants, .. } => variants.clone(),
            crate::table::Values::Real(_) => unreachable!("c is a category column"),
        };
        assert!(variants.windows(2).all(|pair| pair[0] == pair[1]));
        let scored = finish_on("y = c[A: 1, B: 2, C: 3, D: 4] * x + 1", &table).unwrap();
        let loss = scored.loss().total();
        assert!(loss < 1e-12, "{} has the loss {loss}", scored.candidate());
    }

    #[test]
    fn fits_a_unit_fraction_coefficient() {
        // The simplification keeps `1/2` as a factor of `x`, so the fit
        // changes a factor and not a divisor.
        let (scored, _) = run("y = 1/2 * x + 1/4");
        let scored = scored.unwrap();
        assert!(
            scored.loss().total() < 1e-20,
            "{} {}",
            scored.candidate(),
            scored.loss().total()
        );
    }

    #[test]
    fn rounds_a_constant_with_a_long_numerator_and_denominator() {
        // The fold makes a constant with 3^200 in the numerator and 2^400
        // in the denominator.
        let mut node: Node = "pow(3/4, 200) * x".parse().unwrap();
        fold(&mut node).unwrap();
        round_large_constants(&mut node).unwrap();
        let expected = constant(0.75_f64.powi(200)) * Node::var("x");
        assert_eq!(node, expected);
    }

    #[test]
    fn keeps_a_float_constant() {
        let text = "1e-300 * x + 123456789.125";
        let mut node: Node = text.parse().unwrap();
        fold(&mut node).unwrap();
        let before = node.clone();
        round_large_constants(&mut node).unwrap();
        assert_eq!(node, before);
    }

    #[test]
    fn discards_an_invalid_candidate() {
        let (scored, events) = run("y = 1 / x");
        assert!(scored.is_none());
        assert_eq!(events.invalid, 1);
    }

    #[test]
    fn discards_a_candidate_with_too_many_nodes() {
        // Each level adds 3 nodes that the simplification cannot remove.
        let nested = (0..25).fold("x".to_string(), |inner, _| format!("|x + {inner}|"));
        let (scored, events) = run(&format!("y = {nested}"));
        assert!(scored.is_none());
        assert_eq!(events.too_large, 1);
    }

    #[test]
    fn removes_and_renumbers_unused_trunk_expressions() {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv("x,z,y\n1,2,3\n2,3,4\n".as_bytes(), &options).unwrap();
        let candidate = Candidate::parse("t0 = x * z\nt1 = |x|\ny = t1 + z", &table).unwrap();
        assert_eq!(
            drop_unused_trunk(&candidate).to_string(),
            "t0 = |x|\ny = t0 + z\n"
        );
    }

    #[test]
    fn keeps_a_candidate_with_no_constants() {
        let (scored, events) = run("y = x");
        assert!(scored.is_some());
        let counts = Events {
            times: FinishTimes::default(),
            ..events
        };
        assert_eq!(counts, Events::default());
    }

    #[test]
    fn keeps_a_trunk_expression_that_a_used_trunk_expression_uses() {
        let table = crate::table::slot_table(20);
        let candidate =
            Candidate::parse("t0 = x\nt1 = r\nt2 = u\nt3 = t1 * u\ny = t3 + x", &table).unwrap();
        assert_eq!(
            drop_unused_trunk(&candidate).to_string(),
            "t0 = r\nt1 = t0 * u\ny = t1 + x\n"
        );
    }
}
