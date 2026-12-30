//! The joint fit of the constants of the trunk expressions and the
//! outputs of a candidate.
//!
//! An output uses the values of the trunk expressions, so a change of a
//! trunk constant changes every output that uses that trunk expression.
//! minicas fits the constants of one expression. This module fits all
//! constants of a candidate together to minimise the loss of the
//! candidate. [`joint_fit`] uses the Levenberg-Marquardt method.
//! [`gradient_fit`] uses a gradient descent, which has a lower cost for
//! each iteration and needs more iterations.

use minicas::core::ast::{Node, NodeId};
use minicas::stats::{Block, BlockEvaluator, Pass, Program, fittable_constants};
use rayon::prelude::*;

use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::{Chunk, Evaluation, Level, trunk_levels, with_columns};
use crate::linalg::solve_sparse_cholesky;

/// The damping at the start of the fit.
const INITIAL_DAMPING: f64 = 1e-3;
/// The fit stops when the damping is larger than this value.
const MAX_DAMPING: f64 = 1e10;

/// An error from [`joint_fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum JointFitError {
    /// No expression of the candidate has a constant to fit.
    #[error("the candidate has no constant to fit")]
    NoParameters,
    /// The candidate has no real value for a row with its first constants,
    /// or its trunk is not valid.
    #[error("the candidate has no real value for a row")]
    NoValue,
}

/// One expression of the candidate, with the positions of its fittable
/// constants in the parameter vector.
struct Part {
    program: Program,
    /// The value of each constant of the program, in the order of
    /// `program.constant_ids()`.
    constants: Vec<f64>,
    /// The position in `constants` of each fittable constant.
    fittable: Vec<usize>,
    /// For each constant, its position in `fittable`, or `None` if the fit
    /// does not change it.
    parameter_of: Vec<Option<usize>>,
    /// The position of the first parameter of this part in the parameter
    /// vector.
    offset: usize,
    /// The number of samples of the batch of the part for each row of the
    /// table. It is the number of slots for a slot sum, and 1 for each
    /// other expression.
    samples_per_row: usize,
}

impl Part {
    /// Returns the part of the expression. Its parameters start at
    /// `offset`. The batch of the part has `samples_per_row` samples for
    /// each row of the table.
    fn new(node: &Node, offset: usize, samples_per_row: usize) -> Self {
        let program = Program::new(node);
        let constants: Vec<f64> = program
            .constants(node)
            .expect("the program is the program of the expression");
        let fittable: Vec<usize> = fittable_constants(node)
            .into_iter()
            .filter_map(|id| program.constant_ids().iter().position(|c| *c == id))
            .collect();
        let parameter_of = (0..constants.len())
            .map(|position| fittable.iter().position(|p| *p == position))
            .collect();
        Self {
            program,
            constants,
            fittable,
            parameter_of,
            offset,
            samples_per_row,
        }
    }

    /// Returns the constants of the program with the parameters of this
    /// part taken from `parameters`.
    fn constants_with(&self, parameters: &[f64]) -> Vec<f64> {
        let mut constants = self.constants.clone();
        self.fittable
            .iter()
            .zip(&parameters[self.offset..])
            .for_each(|(position, value)| constants[*position] = *value);
        constants
    }

    /// Returns the parameters of this part at their current values.
    fn parameters(&self) -> impl Iterator<Item = f64> + '_ {
        self.fittable
            .iter()
            .map(|position| self.constants[*position])
    }
}

/// A list of values for the parameters, most of which are 0. It gives the
/// parameters with a value that was added, so the cost of a use is in
/// proportion to their number and not to the number of parameters.
struct Sparse {
    /// The sum of the added values for each parameter.
    values: Vec<f64>,
    /// The parameters with an added value, in the order of the first
    /// addition.
    touched: Vec<usize>,
    /// True for each parameter in `touched`.
    present: Vec<bool>,
}

impl Sparse {
    /// Returns the list for `count` parameters, with each value 0.
    fn new(count: usize) -> Self {
        Self {
            values: vec![0.0; count],
            touched: Vec::new(),
            present: vec![false; count],
        }
    }

    /// Adds the value to the value of the parameter.
    #[inline]
    fn add(&mut self, parameter: usize, value: f64) {
        if !self.present[parameter] {
            self.present[parameter] = true;
            self.touched.push(parameter);
        }
        self.values[parameter] += value;
    }

    /// Returns each parameter with an added value, and its value.
    fn items(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.touched
            .iter()
            .map(|parameter| (*parameter, self.values[*parameter]))
    }

    /// Sets each value to 0.
    fn clear(&mut self) {
        self.touched.iter().for_each(|parameter| {
            self.values[*parameter] = 0.0;
            self.present[*parameter] = false;
        });
        self.touched.clear();
    }
}

/// The derivatives of a list of values with respect to the parameters. A
/// value depends on few of the parameters of a model with an embedding,
/// so the list keeps only the derivatives that are not 0. The memory is
/// in proportion to their number, not to the number of values times the
/// number of parameters.
#[derive(Default)]
struct Derivatives {
    /// The position in `items` of the first derivative of each value, and
    /// the length of `items` as the last item.
    starts: Vec<usize>,
    /// The parameter and the derivative, value by value.
    items: Vec<(usize, f64)>,
}

impl Derivatives {
    /// Adds the derivatives of the next value.
    fn push(&mut self, derivatives: &Sparse) {
        if self.starts.is_empty() {
            self.starts.push(0);
        }
        self.items.extend(derivatives.items());
        self.starts.push(self.items.len());
    }

    /// Returns the parameters and the derivatives of the value at
    /// `position`.
    fn of(&self, position: usize) -> &[(usize, f64)] {
        &self.items[self.starts[position]..self.starts[position + 1]]
    }
}

/// Adds the derivatives with respect to the parameters of the part for the
/// sample at `row` of the block to `out`. `buffer` is a list that the
/// function overwrites.
fn add_derivatives(
    part: &Part,
    block: &Block<'_, f64>,
    row: usize,
    buffer: &mut Vec<(usize, f64)>,
    out: &mut Sparse,
) {
    buffer.clear();
    block.derivatives(row, buffer);
    buffer.iter().for_each(|(position, derivative)| {
        if let Some(j) = part.parameter_of[*position] {
            out.add(part.offset + j, *derivative);
        }
    });
}

/// The evaluators of the expressions of a [`Problem`]. They keep their
/// buffers for the whole fit.
struct Evaluators<'p> {
    /// The batch of the evaluator of a trunk expression has one column for
    /// each trunk expression that the expression uses.
    trunk: Vec<BlockEvaluator<'p, f64>>,
    /// The batch of each evaluator has the targets of the output, and one
    /// column for each trunk expression.
    outputs: Vec<BlockEvaluator<'p, f64>>,
}

/// The loss of the candidate at one parameter vector, with the normal
/// equations of the linearised problem.
struct Linearisation {
    loss: f64,
    /// `J^T J`, row by row, where `J` is the derivative of the scaled
    /// values with respect to the parameters. The matrix is symmetric, so
    /// each row has only the values up to the diagonal.
    jtj: Vec<Vec<f64>>,
    /// `J^T r`, where `r` is the scaled residuals.
    jtr: Vec<f64>,
}

/// The method of the fit of the constants.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum FitMethod {
    /// Levenberg-Marquardt. A fit of one output with no trunk uses the
    /// minicas fit, and a candidate with a trunk uses the joint fit. An
    /// iteration calculates `J^T J` and solves the normal equations.
    #[default]
    LevenbergMarquardt,
    /// A gradient descent on all constants of the candidate. An iteration
    /// calculates the gradient of the loss and the diagonal of `J^T J`
    /// only. This fit has no log-scale parameters.
    GradientDescent(GradientOptions),
}

/// The options of the gradient descent of [`FitMethod::GradientDescent`].
///
/// A step divides the gradient of each constant by the value of the
/// constant on the diagonal of `J^T J`, so a learning rate has no unit
/// and does not depend on the scale of a column. With the learning rate
/// 1, a step is exact for a constant that is linear and that shares no
/// row with a different constant. Constants that share rows need a
/// smaller learning rate.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientOptions {
    /// The largest number of steps of the usual fit.
    pub steps: usize,
    /// The largest number of steps of the longer fit of the `Fit`
    /// strategy.
    pub long_steps: usize,
    /// The learning rates. Each step calculates the loss for each
    /// learning rate, and uses the learning rate with the lowest loss.
    pub rates: Vec<f64>,
}

impl Default for GradientOptions {
    fn default() -> Self {
        Self {
            steps: 8,
            long_steps: 32,
            rates: vec![1.0, 0.25, 0.0625, 0.015_625],
        }
    }
}

impl GradientOptions {
    /// Returns true if each number of steps is at least 1, there is a
    /// learning rate, and each learning rate is finite and larger than 0.
    pub(crate) fn is_valid(&self) -> bool {
        self.steps > 0
            && self.long_steps > 0
            && !self.rates.is_empty()
            && self
                .rates
                .iter()
                .all(|rate| rate.is_finite() && *rate > 0.0)
    }
}

/// The sums over the rows that one iteration of a fit uses: the loss, and
/// sums of the derivatives of the rows.
trait RowSums: Sized + Send {
    /// Returns the sums of no rows for `count` parameters.
    fn empty(count: usize) -> Self;

    /// Adds one row to the sums. `gradient` has the derivatives of the
    /// value of the row with respect to the parameters, `scale` is the
    /// factor of the squared residual in the loss, and `residual` is the
    /// residual of the row. The function can change the order of
    /// `gradient.touched`.
    fn add_row(&mut self, gradient: &mut Sparse, scale: f64, residual: f64);

    /// Returns the sum of the sums of two problems with the same
    /// parameters and different rows.
    fn plus(self, other: &Self) -> Self;

    /// Returns the loss: the sum of the scaled squared residuals.
    fn loss(&self) -> f64;
}

/// The loss of the candidate at one parameter vector, with the sums of
/// the first order: the cost of a row is in proportion to the number of
/// its derivatives.
struct Gradient {
    loss: f64,
    /// `J^T r`. See [`Linearisation`]. The gradient of the loss is
    /// `-2 J^T r`.
    jtr: Vec<f64>,
    /// The diagonal of `J^T J`.
    diagonal: Vec<f64>,
}

impl RowSums for Gradient {
    fn empty(count: usize) -> Self {
        Self {
            loss: 0.0,
            jtr: vec![0.0; count],
            diagonal: vec![0.0; count],
        }
    }

    fn add_row(&mut self, gradient: &mut Sparse, scale: f64, residual: f64) {
        self.loss += scale * residual * residual;
        gradient.items().for_each(|(parameter, g)| {
            self.jtr[parameter] += scale * g * residual;
            self.diagonal[parameter] += scale * g * g;
        });
    }

    fn plus(mut self, other: &Self) -> Self {
        self.loss += other.loss;
        let add = |sums: &mut [f64], values: &[f64]| {
            sums.iter_mut()
                .zip(values)
                .for_each(|(sum, value)| *sum += value);
        };
        add(&mut self.jtr, &other.jtr);
        add(&mut self.diagonal, &other.diagonal);
        self
    }

    fn loss(&self) -> f64 {
        self.loss
    }
}

impl Gradient {
    /// Returns the parameters after one step of the gradient descent with
    /// the learning rate. The change of a parameter is the learning rate
    /// times its value in `J^T r`, divided by its value on the diagonal
    /// of `J^T J`. A parameter with no effect does not change.
    fn step(&self, parameters: &[f64], rate: f64) -> Vec<f64> {
        let largest = self.diagonal.iter().copied().fold(0.0, f64::max);
        // The small term keeps the division finite for a parameter with
        // no effect. See `step`.
        let floor = 1e-12 * largest.max(1e-300);
        parameters
            .iter()
            .zip(self.jtr.iter().zip(&self.diagonal))
            .map(|(parameter, (jtr, diagonal))| parameter + rate * jtr / (diagonal + floor))
            .collect()
    }
}

/// The limits of one fit of the constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FitLimits {
    /// The largest number of iterations.
    pub(crate) iterations: usize,
    /// The fit stops when an iteration decreases the loss by less than
    /// this fraction of the loss.
    pub(crate) tolerance: f64,
}

/// The uses of one earlier trunk expression in a trunk expression.
struct TrunkUse {
    /// The index of the used trunk expression.
    index: usize,
    /// The identifiers of the variable nodes that use it.
    ids: Vec<NodeId>,
}

/// The values of one trunk expression at one parameter vector.
struct TrunkState {
    /// The value for each sample of the batch of the expression.
    samples: Vec<f64>,
    /// The value for each row of the table: the sum of the samples of the
    /// row.
    rows: Vec<f64>,
    /// The derivatives of the value of each row. Empty after a forward
    /// pass.
    row_derivatives: Derivatives,
    /// The derivatives of the value of each sample. Empty if no later
    /// trunk expression uses the value of the sample.
    sample_derivatives: Derivatives,
}

/// The data of the fit that does not change between iterations, for the
/// rows of one evaluation.
struct Problem<'a> {
    /// The evaluation of the rows of the problem.
    evaluation: &'a Evaluation,
    /// The factor of the squared residuals of each output in the loss. See
    /// [`Problem::scale`].
    scales: Vec<f64>,
    /// The weight of each row of the problem in the loss, or `None` if all
    /// rows have the same weight.
    weights: Option<&'a [f64]>,
    trunk: Vec<Part>,
    /// The level of each trunk expression.
    levels: Vec<Level>,
    /// For each trunk expression, the earlier trunk expressions that it
    /// uses.
    trunk_uses: Vec<Vec<TrunkUse>>,
    /// True for a trunk expression of the slot level that a later trunk
    /// expression uses.
    used_by_trunk: Vec<bool>,
    outputs: Vec<Part>,
    /// For each output and each trunk expression, the identifiers of the
    /// variable nodes of the output that use that trunk expression.
    uses: Vec<Vec<Vec<NodeId>>>,
    count: usize,
}

impl<'a> Problem<'a> {
    /// Returns the problem of the candidate for all rows of the
    /// evaluation, or `None` if the trunk of the candidate is not valid.
    fn new(candidate: &Candidate, evaluation: &'a Evaluation) -> Option<Self> {
        Self::for_rows(candidate, evaluation, evaluation, evaluation.weights())
    }

    /// Returns the problem of the candidate for the rows of one chunk of
    /// `whole`, or `None` if the trunk of the candidate is not valid. The
    /// loss of the problem is the part of the loss of `whole` that the rows
    /// of the chunk give.
    fn for_chunk(candidate: &Candidate, chunk: &'a Chunk, whole: &'a Evaluation) -> Option<Self> {
        let weights = whole.weights().map(|weights| &weights[chunk.rows.clone()]);
        Self::for_rows(candidate, &chunk.evaluation, whole, weights)
    }

    /// Returns the problem of the candidate for the rows of `evaluation`.
    /// The number of rows and the variances of `whole` give the scale of
    /// the loss. `weights` has the weight of each row of `evaluation`.
    fn for_rows(
        candidate: &Candidate,
        evaluation: &'a Evaluation,
        whole: &Evaluation,
        weights: Option<&'a [f64]>,
    ) -> Option<Self> {
        let rows = whole.inputs().sample_count();
        let scales = whole
            .variances()
            .iter()
            .map(|variance| 1.0 / (rows as f64 * variance))
            .collect();
        let levels = trunk_levels(candidate.trunk(), evaluation.table())?;
        let slots = evaluation.table().slot_count().unwrap_or(1);
        let (trunk, offset) = candidate.trunk().iter().zip(&levels).fold(
            (Vec::new(), 0),
            |(mut parts, offset), (node, level)| {
                let samples_per_row = match level {
                    Level::Row => 1,
                    Level::Slot => slots,
                };
                let part = Part::new(node, offset, samples_per_row);
                let next = offset + part.fittable.len();
                parts.push(part);
                (parts, next)
            },
        );
        let (outputs, count) =
            candidate
                .outputs()
                .iter()
                .fold((Vec::new(), offset), |(mut parts, offset), node| {
                    let part = Part::new(node, offset, 1);
                    let next = offset + part.fittable.len();
                    parts.push(part);
                    (parts, next)
                });
        let names: Vec<String> = (0..trunk.len()).map(trunk_name).collect();
        let uses = outputs
            .iter()
            .map(|part| {
                names
                    .iter()
                    .map(|name| part.program.variable_ids(name).collect())
                    .collect()
            })
            .collect();
        let trunk_uses: Vec<Vec<TrunkUse>> = trunk
            .iter()
            .enumerate()
            .map(|(i, part)| {
                names[..i]
                    .iter()
                    .enumerate()
                    .map(|(index, name)| TrunkUse {
                        index,
                        ids: part.program.variable_ids(name).collect(),
                    })
                    .filter(|used| !used.ids.is_empty())
                    .collect()
            })
            .collect();
        let used_by_trunk = (0..trunk.len())
            .map(|i| {
                levels[i] == Level::Slot
                    && trunk_uses
                        .iter()
                        .any(|used| used.iter().any(|u| u.index == i))
            })
            .collect();
        Some(Self {
            evaluation,
            scales,
            weights,
            trunk,
            levels,
            trunk_uses,
            used_by_trunk,
            outputs,
            uses,
            count,
        })
    }

    /// Returns the parameter vector at the current constants.
    fn parameters(&self) -> Vec<f64> {
        self.trunk
            .iter()
            .chain(&self.outputs)
            .flat_map(Part::parameters)
            .collect()
    }

    /// Returns the number of slots of each row, or 1 if the table has no
    /// slots.
    fn slots(&self) -> usize {
        self.evaluation.table().slot_count().unwrap_or(1)
    }

    /// Returns the evaluators of the expressions. The column of each trunk
    /// expression is 0 until [`Problem::set_trunk`] or
    /// [`Problem::set_used`] sets it. The backward pass of each evaluator
    /// calculates the derivatives of the fittable constants only.
    fn evaluators(&self) -> Evaluators<'_> {
        let rows = self.evaluation.inputs().sample_count();
        let columns: Vec<(String, Vec<f64>)> = (0..self.trunk.len())
            .map(|i| (trunk_name(i), vec![0.0; rows]))
            .collect();
        Evaluators {
            trunk: self
                .trunk
                .iter()
                .zip(&self.levels)
                .zip(&self.trunk_uses)
                .map(|((part, level), used)| {
                    let derivatives = part.fittable.iter().copied();
                    match (level, used.is_empty()) {
                        (Level::Row, _) => part
                            .program
                            .block_evaluator(self.evaluation.inputs())
                            .with_derivatives_for(derivatives),
                        (Level::Slot, true) => part
                            .program
                            .block_evaluator(
                                self.evaluation
                                    .slot_inputs()
                                    .expect("a table with a stem has a slot batch"),
                            )
                            .with_derivatives_for(derivatives),
                        (Level::Slot, false) => {
                            let ids: Vec<NodeId> =
                                used.iter().flat_map(|u| u.ids.iter().copied()).collect();
                            // The batch shares the columns of the slot
                            // batch. `Problem::set_used` sets the column
                            // of each used trunk expression.
                            let extra: Vec<(String, Vec<f64>)> = used
                                .iter()
                                .map(|u| (trunk_name(u.index), vec![0.0; rows * self.slots()]))
                                .collect();
                            let batch = &with_columns(
                                self.evaluation
                                    .slot_inputs()
                                    .expect("a table with a stem has a slot batch"),
                                extra,
                            );
                            BlockEvaluator::with_sensitivities(&part.program, batch, &ids)
                                .with_derivatives_for(derivatives)
                        }
                    }
                })
                .collect(),
            outputs: self
                .outputs
                .iter()
                .zip(&self.uses)
                .enumerate()
                .map(|(k, (part, uses))| {
                    let batch = self
                        .evaluation
                        .table()
                        .batch_for(Some(k), &columns)
                        .expect("the values are finite and the trunk names are reserved");
                    BlockEvaluator::with_sensitivities(&part.program, &batch, &uses.concat())
                        .with_derivatives_for(part.fittable.iter().copied())
                })
                .collect(),
        }
    }

    /// Sets the column of each trunk expression in the evaluator of the
    /// output `k`, if the output uses the trunk expression.
    fn set_trunk<'v>(
        &self,
        k: usize,
        evaluator: &mut BlockEvaluator<'_, f64>,
        trunk: impl Iterator<Item = &'v [f64]>,
    ) {
        trunk
            .zip(&self.uses[k])
            .enumerate()
            .filter(|(_, (_, ids))| !ids.is_empty())
            .for_each(|(i, (values, _))| {
                evaluator
                    .set_column(&trunk_name(i), values)
                    .expect("the output uses the trunk expression and the batch has its column");
            });
    }

    /// Sets the column of each trunk expression that the trunk expression
    /// `i` uses in the evaluator of `i`. The value of an expression of the
    /// row level is the same for each slot of the row.
    fn set_used(&self, i: usize, evaluator: &mut BlockEvaluator<'_, f64>, done: &[TrunkState]) {
        let slots = self.slots();
        self.trunk_uses[i].iter().for_each(|used| {
            let state = &done[used.index];
            let repeated: Vec<f64>;
            let values: &[f64] = match self.levels[used.index] {
                Level::Slot => &state.samples,
                Level::Row => {
                    repeated = state
                        .rows
                        .iter()
                        .flat_map(|value| std::iter::repeat_n(*value, slots))
                        .collect();
                    &repeated
                }
            };
            evaluator
                .set_column(&trunk_name(used.index), values)
                .expect("the expression uses the trunk expression and the batch has its column");
        });
    }

    /// Returns the factor of the squared residuals of the output `k` in the
    /// loss.
    fn scale(&self, k: usize) -> f64 {
        self.scales[k]
    }

    /// Returns the factor of the squared residual of the row in the loss:
    /// `scale` times the weight of the row. `scale` is the value of
    /// [`Problem::scale`] for the output.
    fn row_scale(&self, scale: f64, row: usize) -> f64 {
        self.weights.map_or(scale, |weights| scale * weights[row])
    }

    /// Returns the values of each trunk expression at the parameters, with
    /// the derivatives if `pass` is the backward pass. Returns `None` if a
    /// trunk expression has no real value for a sample.
    fn trunk_states(
        &self,
        evaluators: &mut [BlockEvaluator<'_, f64>],
        parameters: &[f64],
        pass: Pass,
    ) -> Option<Vec<TrunkState>> {
        let rows = self.evaluation.inputs().sample_count();
        let backward = matches!(pass, Pass::Backward);
        let mut buffer = Vec::new();
        let mut of_sample = Sparse::new(self.count);
        let mut of_row = Sparse::new(self.count);
        let mut done: Vec<TrunkState> = Vec::with_capacity(self.trunk.len());
        for (i, (part, evaluator)) in self.trunk.iter().zip(evaluators).enumerate() {
            self.set_used(i, evaluator, &done);
            let per_row = part.samples_per_row;
            let keeps_samples = self.used_by_trunk[i];
            let mut samples = Vec::with_capacity(rows * per_row);
            let mut row_derivatives = Derivatives::default();
            let mut sample_derivatives = Derivatives::default();
            evaluator
                .run(&part.constants_with(parameters), pass, |block| {
                    if backward {
                        // The derivatives with respect to each use of each
                        // earlier trunk expression.
                        let uses: Vec<Vec<&[f64]>> = self.trunk_uses[i]
                            .iter()
                            .map(|used| {
                                used.ids
                                    .iter()
                                    .filter_map(|id| block.sensitivities(*id))
                                    .collect()
                            })
                            .collect();
                        for sample in 0..block.len() {
                            let position = block.first_sample() + sample;
                            let row = position / per_row;
                            // The derivatives of a sample go to the list of
                            // the samples if a later expression uses them,
                            // and directly to the sum of the row if not.
                            let out = if keeps_samples {
                                &mut of_sample
                            } else {
                                &mut of_row
                            };
                            add_derivatives(part, block, sample, &mut buffer, out);
                            self.trunk_uses[i]
                                .iter()
                                .zip(&uses)
                                .for_each(|(used, columns)| {
                                    let through: f64 =
                                        columns.iter().map(|column| column[sample]).sum();
                                    if through == 0.0 {
                                        return;
                                    }
                                    let state = &done[used.index];
                                    // The derivatives of the used value for
                                    // this sample. A value of the row level
                                    // has the derivatives of its row.
                                    let derivatives = match self.levels[used.index] {
                                        Level::Slot => state.sample_derivatives.of(position),
                                        Level::Row => state.row_derivatives.of(row),
                                    };
                                    derivatives.iter().for_each(|(parameter, d)| {
                                        out.add(*parameter, through * d)
                                    });
                                });
                            // The derivative of a slot sum is the sum of
                            // the derivatives of the samples of the row.
                            if keeps_samples {
                                sample_derivatives.push(&of_sample);
                                of_sample
                                    .items()
                                    .for_each(|(parameter, g)| of_row.add(parameter, g));
                                of_sample.clear();
                            }
                            // This sample is the last sample of its row.
                            if (position + 1) % per_row == 0 {
                                row_derivatives.push(&of_row);
                                of_row.clear();
                            }
                        }
                    }
                    samples.extend((0..block.len()).map_while(|sample| block.root(sample)));
                })
                .expect("the part has a value for each constant");
            if samples.len() != rows * per_row {
                return None;
            }
            let row_values = if per_row == 1 {
                samples.clone()
            } else {
                samples
                    .chunks(per_row)
                    .map(|row| row.iter().sum())
                    .collect()
            };
            done.push(TrunkState {
                samples,
                rows: row_values,
                row_derivatives,
                sample_derivatives,
            });
        }
        Some(done)
    }

    /// Returns the loss and the sums of the derivatives at the parameters,
    /// or `None` if the candidate has no real value for a row. The sums
    /// are the normal equations for [`Linearisation`], and the sums of the
    /// first order for [`Gradient`].
    fn linearise<S: RowSums>(
        &self,
        evaluators: &mut Evaluators<'_>,
        parameters: &[f64],
    ) -> Option<S> {
        let mut buffer = Vec::new();
        let trunk = self.trunk_states(&mut evaluators.trunk, parameters, Pass::Backward)?;
        let mut result = S::empty(self.count);
        let mut gradient = Sparse::new(self.count);
        for (k, (part, evaluator)) in self.outputs.iter().zip(&mut evaluators.outputs).enumerate() {
            self.set_trunk(k, evaluator, trunk.iter().map(|state| &state.rows[..]));
            let scale = self.scale(k);
            evaluator
                .run(&part.constants_with(parameters), Pass::Backward, |block| {
                    // The derivatives with respect to each use of each trunk
                    // expression. A use that has an effect only through a
                    // condition has none.
                    let uses: Vec<Vec<&[f64]>> = self.uses[k]
                        .iter()
                        .map(|ids| {
                            ids.iter()
                                .filter_map(|id| block.sensitivities(*id))
                                .collect()
                        })
                        .collect();
                    for row in 0..block.len() {
                        // The loss is not a number if a row has no value.
                        let residual = block.residual(row).unwrap_or(f64::NAN);
                        let position = block.first_sample() + row;
                        let scale = self.row_scale(scale, position);
                        add_derivatives(part, block, row, &mut buffer, &mut gradient);
                        uses.iter().zip(&trunk).for_each(|(columns, state)| {
                            if columns.is_empty() {
                                return;
                            }
                            let through: f64 = columns.iter().map(|column| column[row]).sum();
                            if through == 0.0 {
                                return;
                            }
                            state
                                .row_derivatives
                                .of(position)
                                .iter()
                                .for_each(|(parameter, d)| gradient.add(*parameter, through * d));
                        });
                        result.add_row(&mut gradient, scale, residual);
                        gradient.clear();
                    }
                })
                .expect("the part has a value for each constant");
        }
        result.loss().is_finite().then_some(result)
    }

    /// Returns the loss at the parameters, or `None` if the candidate has
    /// no real value for a row. It is the same value as the loss of
    /// [`Problem::linearise`], without the cost of the derivatives.
    fn loss(&self, evaluators: &mut Evaluators<'_>, parameters: &[f64]) -> Option<f64> {
        let trunk = self.trunk_states(&mut evaluators.trunk, parameters, Pass::Forward)?;
        let loss = self
            .outputs
            .iter()
            .zip(&mut evaluators.outputs)
            .enumerate()
            .fold(0.0, |mut loss, (k, (part, evaluator))| {
                self.set_trunk(k, evaluator, trunk.iter().map(|state| &state.rows[..]));
                let scale = self.scale(k);
                evaluator
                    .run(&part.constants_with(parameters), Pass::Forward, |block| {
                        loss = (0..block.len()).fold(loss, |loss, row| {
                            // The loss is not a number if a row has no value.
                            let residual = block.residual(row).unwrap_or(f64::NAN);
                            let scale = self.row_scale(scale, block.first_sample() + row);
                            loss + scale * residual * residual
                        });
                    })
                    .expect("the part has a value for each constant");
                loss
            });
        loss.is_finite().then_some(loss)
    }

    /// Returns the candidate with the parameters as its constants.
    fn candidate(&self, candidate: &Candidate, parameters: &[f64]) -> Option<Candidate> {
        let write = |part: &Part, node: &Node| {
            part.program
                .with_constants(node, &part.constants_with(parameters))
                .ok()
        };
        let trunk = self
            .trunk
            .iter()
            .zip(candidate.trunk())
            .map(|(part, node)| write(part, node))
            .collect::<Option<Vec<_>>>()?;
        let outputs = self
            .outputs
            .iter()
            .zip(candidate.outputs())
            .map(|(part, node)| write(part, node))
            .collect::<Option<Vec<_>>>()?;
        Some(candidate.with_parts(trunk, outputs))
    }
}

/// A row whose gradient has a value that is not 0 for at most one
/// parameter of this number uses the loop over those parameters in
/// [`Linearisation::add_row`].
const SPARSE_RATIO: usize = 4;

impl RowSums for Linearisation {
    fn empty(count: usize) -> Self {
        Self {
            loss: 0.0,
            jtj: (1..=count).map(|length| vec![0.0; length]).collect(),
            jtr: vec![0.0; count],
        }
    }

    /// Adds one row of `J` to the normal equations. The function changes
    /// the order of `gradient.touched`.
    ///
    /// The two loops give the same sums. The loop over the parameters with
    /// a derivative has a cost in proportion to the square of their
    /// number. The loop over all parameters has a cost in proportion to
    /// their number times the number of all parameters, with vector
    /// instructions.
    fn add_row(&mut self, gradient: &mut Sparse, scale: f64, residual: f64) {
        self.loss += scale * residual * residual;
        let count = self.jtr.len();
        if gradient.touched.len() * SPARSE_RATIO <= count {
            // In increasing order, the parameters before `a` in the list
            // are the columns of row `a` up to the diagonal.
            gradient.touched.sort_unstable();
            let values = &gradient.values;
            gradient.touched.iter().enumerate().for_each(|(i, a)| {
                let ga = values[*a];
                if ga != 0.0 {
                    self.jtr[*a] += scale * ga * residual;
                    let cells = &mut self.jtj[*a];
                    gradient.touched[..=i]
                        .iter()
                        .for_each(|b| cells[*b] += scale * ga * values[*b]);
                }
            });
        } else {
            let values = &gradient.values;
            values.iter().enumerate().for_each(|(a, ga)| {
                if *ga != 0.0 {
                    self.jtr[a] += scale * ga * residual;
                    self.jtj[a]
                        .iter_mut()
                        .zip(&values[..=a])
                        .for_each(|(cell, gb)| *cell += scale * ga * gb);
                }
            });
        }
    }

    fn plus(mut self, other: &Self) -> Self {
        self.loss += other.loss;
        self.jtr
            .iter_mut()
            .zip(&other.jtr)
            .for_each(|(sum, value)| *sum += value);
        self.jtj.iter_mut().zip(&other.jtj).for_each(|(sum, row)| {
            sum.iter_mut()
                .zip(row)
                .for_each(|(sum, value)| *sum += value);
        });
        self
    }

    fn loss(&self) -> f64 {
        self.loss
    }
}

/// Returns the loss and the sums of the derivatives of the candidate at
/// the parameters: the sum over the problems, which have different rows.
/// Returns `None` if the candidate has no real value for a row.
///
/// Each problem of several runs on its own thread. The sum is in the
/// order of the problems, so the result does not depend on the number of
/// threads.
fn linearise_all<S: RowSums>(
    problems: &[Problem<'_>],
    evaluators: &mut [Evaluators<'_>],
    parameters: &[f64],
) -> Option<S> {
    if let ([problem], [evaluators]) = (problems, &mut *evaluators) {
        return problem.linearise(evaluators, parameters);
    }
    let group = rayon::current_num_threads().max(1);
    linearise_groups(problems, evaluators, parameters, group)
}

/// Returns the result of [`linearise_all`]. The threads calculate `group`
/// problems at a time, so the memory has the sums of one group and not of
/// each problem. The result does not depend on `group`.
fn linearise_groups<S: RowSums>(
    problems: &[Problem<'_>],
    evaluators: &mut [Evaluators<'_>],
    parameters: &[f64],
    group: usize,
) -> Option<S> {
    problems
        .chunks(group)
        .zip(evaluators.chunks_mut(group))
        .try_fold(None, |sum: Option<S>, (problems, evaluators)| {
            let parts: Vec<Option<S>> = problems
                .par_iter()
                .zip(evaluators.par_iter_mut())
                .map(|(problem, evaluators)| problem.linearise(evaluators, parameters))
                .collect();
            parts.into_iter().try_fold(sum, |sum, part| {
                let part = part?;
                Some(Some(match sum {
                    Some(sum) => sum.plus(&part),
                    None => part,
                }))
            })
        })
        .flatten()
        .filter(|sum| sum.loss().is_finite())
}

/// Returns the loss of the candidate at the parameters: the sum over the
/// problems. Returns `None` if the candidate has no real value for a row.
/// See [`linearise_all`].
fn loss_all(
    problems: &[Problem<'_>],
    evaluators: &mut [Evaluators<'_>],
    parameters: &[f64],
) -> Option<f64> {
    if let ([problem], [evaluators]) = (problems, &mut *evaluators) {
        return problem.loss(evaluators, parameters);
    }
    let parts: Vec<Option<f64>> = problems
        .par_iter()
        .zip(evaluators.par_iter_mut())
        .map(|(problem, evaluators)| problem.loss(evaluators, parameters))
        .collect();
    parts
        .into_iter()
        .sum::<Option<f64>>()
        .filter(|loss| loss.is_finite())
}

/// Returns the step of one Levenberg-Marquardt iteration with the
/// damping, or `None` if the damped matrix is not positive definite.
fn step(linearisation: &Linearisation, damping: f64) -> Option<Vec<f64>> {
    let largest = linearisation
        .jtj
        .iter()
        .enumerate()
        .map(|(i, row)| row[i])
        .fold(0.0, f64::max);
    // A parameter with no effect has a zero on the diagonal. The small
    // term keeps the damped matrix positive definite.
    let floor = 1e-12 * largest.max(1e-300);
    let damped: Vec<Vec<f64>> = linearisation
        .jtj
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row[i] += damping * (row[i] + floor);
            row
        })
        .collect();
    solve_sparse_cholesky(&damped, &linearisation.jtr)
}

/// Returns the candidate with all constants of the trunk expressions and
/// the outputs fitted together to minimise the loss of the candidate.
///
/// The method is Levenberg-Marquardt on the residuals of every output for
/// every row. The residuals of output `k` are divided by the square root
/// of its variance, so the sum of the squares is the loss of the
/// candidate. The derivative of the residual of output `k` with respect to
/// a constant `c` of trunk expression `t_i` is the sum over the uses `v` of
/// `t_i` in output `k` of `d(output)/dv * d(t_i)/dc`. A step is accepted
/// only if the loss decreases. The fit stops at the limits.
///
/// For a table with chunks (see [`Evaluation::chunks`]), each iteration
/// calculates the chunks on several threads.
///
/// # Errors
///
/// Returns [`JointFitError::NoParameters`] if there is no constant to fit,
/// and [`JointFitError::NoValue`] if the candidate has no real value for a
/// row.
pub(crate) fn joint_fit(
    candidate: &Candidate,
    evaluation: &Evaluation,
    limits: FitLimits,
) -> Result<Candidate, JointFitError> {
    let problems = problems(candidate, evaluation)?;
    let problem = &problems[0];
    let mut evaluators: Vec<Evaluators<'_>> = problems.iter().map(Problem::evaluators).collect();
    let start = problem.parameters();
    let first: Linearisation =
        linearise_all(&problems, &mut evaluators, &start).ok_or(JointFitError::NoValue)?;
    let mut state = (start, first);
    let mut damping = INITIAL_DAMPING;
    for _ in 0..limits.iterations {
        let (parameters, current) = &state;
        // Increase the damping until a step decreases the loss.
        let accepted = std::iter::successors(Some(damping), |d| Some(d * 10.0))
            .take_while(|d| *d <= MAX_DAMPING)
            .find_map(|d| {
                let delta = step(current, d)?;
                let next: Vec<f64> = parameters.iter().zip(&delta).map(|(p, s)| p + s).collect();
                let loss = loss_all(&problems, &mut evaluators, &next)?;
                (loss < current.loss).then_some((d, next))
            });
        let Some((used, next)) = accepted else {
            break;
        };
        let Some(linearisation) = linearise_all::<Linearisation>(&problems, &mut evaluators, &next)
        else {
            break;
        };
        let decrease = current.loss - linearisation.loss;
        let done = decrease <= limits.tolerance * current.loss;
        damping = (used / 10.0).max(1e-12);
        state = (next, linearisation);
        if done {
            break;
        }
    }
    problem
        .candidate(candidate, &state.0)
        .ok_or(JointFitError::NoValue)
}

/// Returns the problems of the fit of the candidate on the rows of the
/// evaluation. A table with chunks (see [`Evaluation::chunks`]) has one
/// problem for each chunk of its rows, and each other table has one
/// problem. Each problem has the same parameters. The list is not empty.
///
/// # Errors
///
/// Returns [`JointFitError::NoParameters`] if there is no constant to fit,
/// and [`JointFitError::NoValue`] if the trunk of the candidate is not
/// valid.
fn problems<'a>(
    candidate: &Candidate,
    evaluation: &'a Evaluation,
) -> Result<Vec<Problem<'a>>, JointFitError> {
    let problems: Vec<Problem<'_>> = match evaluation.chunks() {
        [] => Problem::new(candidate, evaluation).map(|problem| vec![problem]),
        chunks => chunks
            .iter()
            .map(|chunk| Problem::for_chunk(candidate, chunk, evaluation))
            .collect(),
    }
    .ok_or(JointFitError::NoValue)?;
    if problems[0].count == 0 {
        return Err(JointFitError::NoParameters);
    }
    Ok(problems)
}

/// Returns the candidate with all constants of the trunk expressions and
/// the outputs changed by a gradient descent on the loss of the
/// candidate. The loss of the result is not larger than the loss of the
/// candidate.
///
/// Each step calculates `J^T r` and the diagonal of `J^T J` with one
/// backward pass (see [`joint_fit`] for the residuals and the
/// derivatives). The direction of the step is `J^T r` with each value
/// divided by the value on the diagonal (see [`Gradient::step`]). The
/// step then calculates the loss for each learning rate of `options` with
/// one forward pass, and uses the learning rate with the lowest loss.
/// The fit stops if no learning rate decreases the loss, or at the
/// limits. The number of steps is at most `limits.iterations`.
///
/// The cost of a step for one row is in proportion to the number of the
/// derivatives of the row. An iteration of [`joint_fit`] has a cost in
/// proportion to the square of that number, and the solution of the
/// normal equations.
///
/// # Errors
///
/// Returns [`JointFitError::NoParameters`] if there is no constant to fit,
/// and [`JointFitError::NoValue`] if the candidate has no real value for a
/// row.
pub(crate) fn gradient_fit(
    candidate: &Candidate,
    evaluation: &Evaluation,
    options: &GradientOptions,
    limits: FitLimits,
) -> Result<Candidate, JointFitError> {
    let problems = problems(candidate, evaluation)?;
    let problem = &problems[0];
    let mut evaluators: Vec<Evaluators<'_>> = problems.iter().map(Problem::evaluators).collect();
    let mut parameters = problem.parameters();
    for step in 0..limits.iterations {
        let Some(gradient) = linearise_all::<Gradient>(&problems, &mut evaluators, &parameters)
        else {
            if step == 0 {
                return Err(JointFitError::NoValue);
            }
            break;
        };
        let best = options
            .rates
            .iter()
            .filter_map(|rate| {
                let next = gradient.step(&parameters, *rate);
                let loss = loss_all(&problems, &mut evaluators, &next)?;
                (loss < gradient.loss).then_some((loss, next))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((loss, next)) = best else {
            break;
        };
        parameters = next;
        if gradient.loss - loss <= limits.tolerance * gradient.loss {
            break;
        }
    }
    problem
        .candidate(candidate, &parameters)
        .ok_or(JointFitError::NoValue)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The limits of a fit that continues until the loss is almost constant.
    const STRICT: FitLimits = FitLimits {
        iterations: 100,
        tolerance: 1e-12,
    };
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::Invalid;

    #[test]
    fn the_two_calculations_of_the_loss_agree() {
        let options = CsvOptions {
            outputs: vec!["a".to_string(), "b".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv("x,a,b\n1,2,3\n2,5,1\n4,3,7\n".as_bytes(), &options).unwrap();
        let evaluation = Evaluation::new(&table);
        let candidate =
            Candidate::parse("t0 = 2x - 3/7\na = t0 * t0\nb = t0 / 3 + x", &table).unwrap();
        let problem = Problem::new(&candidate, &evaluation).unwrap();
        let mut evaluators = problem.evaluators();
        let parameters = problem.parameters();
        assert_eq!(
            problem.loss(&mut evaluators, &parameters),
            problem
                .linearise::<Linearisation>(&mut evaluators, &parameters)
                .map(|l| l.loss)
        );
    }

    #[test]
    fn a_row_with_few_or_many_derivatives_gives_the_same_normal_equations() {
        let count = 12;
        // 2 parameters use the loop over the parameters with a derivative,
        // and 8 parameters use the loop over all parameters.
        for touched in [vec![7, 2], vec![9, 0, 4, 11, 3, 6, 1, 8]] {
            let mut gradient = Sparse::new(count);
            touched
                .iter()
                .for_each(|parameter| gradient.add(*parameter, 0.5 + *parameter as f64));
            // A second value for one parameter adds to the first value.
            gradient.add(touched[0], 0.25);
            let expected = gradient.values.clone();
            let mut found = Linearisation::empty(count);
            found.add_row(&mut gradient, 2.0, 3.0);
            (0..count).for_each(|a| {
                assert_eq!(found.jtr[a], 2.0 * expected[a] * 3.0);
                (0..=a).for_each(|b| {
                    assert_eq!(found.jtj[a][b], 2.0 * expected[a] * expected[b]);
                });
            });
            gradient.clear();
            assert!(gradient.values.iter().all(|value| *value == 0.0));
            assert!(gradient.touched.is_empty());
        }
    }

    #[test]
    fn recovers_the_constants_of_a_slot_sum() {
        let table = crate::table::slot_table(60);
        let evaluation = Evaluation::new(&table);
        let start = Candidate::parse(
            "t0 = el[B: 1, A: 3/2] * (r - 1/2) * u\ny = t0 + x / 4",
            &table,
        )
        .unwrap()
        .try_map(|node| {
            let mut node = node.clone();
            minicas::core::ast::fold(&mut node).ok().map(|()| node)
        })
        .unwrap();
        let fitted = joint_fit(&start, &evaluation, STRICT).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    #[test]
    fn recovers_the_constants_of_an_expression_that_a_slot_sum_uses() {
        let table = crate::table::slot_table(60);
        let evaluation = Evaluation::new(&table);
        let start = Candidate::parse(
            "t0 = el[B: 1, A: 3/2] * (r - 1/2)\nt1 = 3/4 * t0 * u\ny = t1 + x / 4",
            &table,
        )
        .unwrap()
        .try_map(|node| {
            let mut node = node.clone();
            minicas::core::ast::fold(&mut node).ok().map(|()| node)
        })
        .unwrap();
        let problem = Problem::new(&start, &evaluation).unwrap();
        let mut evaluators = problem.evaluators();
        let parameters = problem.parameters();
        assert_eq!(
            problem.loss(&mut evaluators, &parameters),
            problem
                .linearise::<Linearisation>(&mut evaluators, &parameters)
                .map(|l| l.loss)
        );
        let fitted = joint_fit(&start, &evaluation, STRICT).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    #[test]
    fn a_trunk_that_is_not_valid_is_an_error() {
        let table = crate::table::slot_table(20);
        let evaluation = Evaluation::new(&table);
        let valid = Candidate::parse("t0 = r\nt1 = t0 * u\ny = t1 + x / 4", &table).unwrap();
        // `t1` is now of the row level, and it uses `t0`.
        let changed = valid.with_trunk(0, "x".parse().unwrap());
        let changed = changed.with_trunk(1, "t0 * 2".parse().unwrap());
        assert_eq!(
            joint_fit(&changed, &evaluation, STRICT),
            Err(JointFitError::NoValue)
        );
        assert_eq!(evaluation.loss(&changed), Err(Invalid::TrunkUse));
    }

    #[test]
    fn recovers_shared_trunk_constants() {
        // t0 = 2x - 1, y1 = t0 * t0, y2 = 3 t0.
        let rows: Vec<String> = (0..20)
            .map(|i| {
                let x = f64::from(i) / 5.0 - 2.0;
                let t = 2.0 * x - 1.0;
                format!("{x},{},{}", t * t, 3.0 * t)
            })
            .collect();
        let text = format!("x,y1,y2\n{}", rows.join("\n"));
        let options = CsvOptions {
            outputs: vec!["y1".to_string(), "y2".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(text.as_bytes(), &options).unwrap();
        let evaluation = Evaluation::new(&table);
        // The fold makes each fraction of the text one constant.
        let start = Candidate::parse("t0 = 3/2 * x + -1/2\ny1 = t0 * t0\ny2 = 5/4 * t0", &table)
            .unwrap()
            .try_map(|node| {
                let mut node = node.clone();
                minicas::core::ast::fold(&mut node).ok().map(|()| node)
            })
            .unwrap();
        let fitted = joint_fit(&start, &evaluation, STRICT).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    #[test]
    fn recovers_the_entries_of_an_embedding_and_the_trunk_constants() {
        // t0 = 2x - 1, y1 = e[c] * t0 + 1 with e[A] = 3, e[B] = -2,
        // e[C] = 5, and y2 = t0 * t0.
        let rows: Vec<String> = (0..30)
            .map(|i| {
                let x = f64::from(i) / 10.0 - 1.5;
                let t = 2.0 * x - 1.0;
                let (c, e) = [("A", 3.0), ("B", -2.0), ("C", 5.0)][(i % 3) as usize];
                format!("{x},{c},{},{}", e * t + 1.0, t * t)
            })
            .collect();
        let text = format!("x,c,y1,y2\n{}", rows.join("\n"));
        let options = CsvOptions {
            outputs: vec!["y1".to_string(), "y2".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(text.as_bytes(), &options).unwrap();
        let evaluation = Evaluation::new(&table);
        let start = Candidate::parse(
            "t0 = 3 * x + -1\ny1 = c[A: 1, B: 1, C: 1] * t0 + 2\ny2 = t0 * t0",
            &table,
        )
        .unwrap();
        let fitted = joint_fit(&start, &evaluation, STRICT).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    /// Reads the text with the output `y` and the weight column `w`.
    fn weighted_table(text: &str) -> crate::table::Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            weight: Some("w".to_string()),
            ..CsvOptions::default()
        };
        read_csv(text.as_bytes(), &options).unwrap()
    }

    #[test]
    fn the_two_calculations_of_the_loss_agree_with_weights() {
        let table = weighted_table("x,w,y\n1,0.5,2\n2,3,5\n4,1,3\n");
        let evaluation = Evaluation::new(&table);
        let candidate = Candidate::parse("t0 = 2x - 3/7\ny = t0 * t0", &table).unwrap();
        let problem = Problem::new(&candidate, &evaluation).unwrap();
        let mut evaluators = problem.evaluators();
        let parameters = problem.parameters();
        let loss = problem.loss(&mut evaluators, &parameters).unwrap();
        let linearised: Linearisation = problem.linearise(&mut evaluators, &parameters).unwrap();
        assert_eq!(loss, linearised.loss);
        let expected = evaluation.loss(&candidate).unwrap().total();
        assert!((loss - expected).abs() < 1e-12 * expected);
    }

    #[test]
    fn the_chunks_give_the_loss_and_the_normal_equations_of_all_rows() {
        let rows: String = (0..10)
            .map(|i| format!("{},{},{}\n", i, 1 + i % 3, (i * i) % 7))
            .collect();
        let table = weighted_table(&format!("x,w,y\n{rows}"));
        let candidate = Candidate::parse("t0 = 2x - 3/7\ny = t0 * t0 / 9 + 1/3", &table).unwrap();
        let whole = Evaluation::new(&table);
        let problem = Problem::new(&candidate, &whole).unwrap();
        let parameters = problem.parameters();
        let expected: Linearisation = problem
            .linearise(&mut problem.evaluators(), &parameters)
            .unwrap();
        // The last of the 4 chunks has 1 row.
        let chunked = Evaluation::with_chunk_rows(&table, 3);
        let problems: Vec<Problem<'_>> = chunked
            .chunks()
            .iter()
            .map(|chunk| Problem::for_chunk(&candidate, chunk, &chunked).unwrap())
            .collect();
        assert_eq!(problems.len(), 4);
        let mut evaluators: Vec<Evaluators<'_>> =
            problems.iter().map(Problem::evaluators).collect();
        let found: Linearisation = linearise_all(&problems, &mut evaluators, &parameters).unwrap();
        // Groups of 3 chunks give the same sums as one group.
        let grouped: Linearisation =
            linearise_groups(&problems, &mut evaluators, &parameters, 3).unwrap();
        assert_eq!(grouped.loss, found.loss);
        assert_eq!(grouped.jtr, found.jtr);
        assert_eq!(grouped.jtj, found.jtj);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
        assert!(close(found.loss, expected.loss));
        assert!(close(
            loss_all(&problems, &mut evaluators, &parameters).unwrap(),
            expected.loss
        ));
        found
            .jtr
            .iter()
            .zip(&expected.jtr)
            .for_each(|(a, b)| assert!(close(*a, *b), "{a} {b}"));
        found
            .jtj
            .iter()
            .flatten()
            .zip(expected.jtj.iter().flatten())
            .for_each(|(a, b)| assert!(close(*a, *b), "{a} {b}"));
    }

    #[test]
    fn recovers_the_constants_of_a_slot_sum_with_chunks() {
        let table = crate::table::slot_table(60);
        let evaluation = Evaluation::with_chunk_rows(&table, 16);
        let start = Candidate::parse(
            "t0 = el[B: 1, A: 3/2] * (r - 1/2) * u\ny = t0 + x / 4",
            &table,
        )
        .unwrap()
        .try_map(|node| {
            let mut node = node.clone();
            minicas::core::ast::fold(&mut node).ok().map(|()| node)
        })
        .unwrap();
        let fitted = joint_fit(&start, &evaluation, STRICT).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    #[test]
    fn the_gradient_sums_agree_with_the_normal_equations() {
        let table = crate::table::slot_table(20);
        let evaluation = Evaluation::new(&table);
        let candidate = Candidate::parse(
            "t0 = el[B: 1, A: 3/2] * (r - 1/2)\nt1 = 3/4 * t0 * u\ny = t1 + x / 4",
            &table,
        )
        .unwrap();
        let problem = Problem::new(&candidate, &evaluation).unwrap();
        let mut evaluators = problem.evaluators();
        let parameters = problem.parameters();
        let expected: Linearisation = problem.linearise(&mut evaluators, &parameters).unwrap();
        let found: Gradient = problem.linearise(&mut evaluators, &parameters).unwrap();
        let diagonal: Vec<f64> = expected
            .jtj
            .iter()
            .enumerate()
            .map(|(i, row)| row[i])
            .collect();
        let close = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .all(|(a, b)| (a - b).abs() <= 1e-12 * b.abs().max(1.0))
        };
        assert_eq!(found.loss, expected.loss);
        assert!(close(&found.jtr, &expected.jtr));
        assert!(close(&found.diagonal, &diagonal));
    }

    /// The limits of a gradient descent with many steps.
    const MANY_STEPS: FitLimits = FitLimits {
        iterations: 200,
        tolerance: 1e-12,
    };

    #[test]
    fn the_gradient_descent_decreases_the_loss_of_shared_trunk_constants() {
        // t0 = 2x - 1, y1 = t0 * t0, y2 = 3 t0.
        let rows: Vec<String> = (0..20)
            .map(|i| {
                let x = f64::from(i) / 5.0 - 2.0;
                let t = 2.0 * x - 1.0;
                format!("{x},{},{}", t * t, 3.0 * t)
            })
            .collect();
        let text = format!("x,y1,y2\n{}", rows.join("\n"));
        let options = CsvOptions {
            outputs: vec!["y1".to_string(), "y2".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(text.as_bytes(), &options).unwrap();
        let evaluation = Evaluation::new(&table);
        let start = Candidate::parse("t0 = 3/2 * x + -1/2\ny1 = t0 * t0\ny2 = 5/4 * t0", &table)
            .unwrap()
            .try_map(|node| {
                let mut node = node.clone();
                minicas::core::ast::fold(&mut node).ok().map(|()| node)
            })
            .unwrap();
        let before = evaluation.loss(&start).unwrap().total();
        let options = GradientOptions::default();
        let few = FitLimits {
            iterations: 3,
            ..MANY_STEPS
        };
        let after_few = evaluation
            .loss(&gradient_fit(&start, &evaluation, &options, few).unwrap())
            .unwrap()
            .total();
        let after_many = evaluation
            .loss(&gradient_fit(&start, &evaluation, &options, MANY_STEPS).unwrap())
            .unwrap()
            .total();
        assert!(after_few < before, "{after_few} {before}");
        assert!(after_many < 1e-3 * before, "{after_many} {before}");
        assert!(after_many <= after_few, "{after_many} {after_few}");
    }

    #[test]
    fn the_gradient_descent_fits_the_entries_of_an_embedding_with_chunks() {
        // y = e[c] with e[A] = 3, e[B] = -2 and e[C] = 5. No row has two
        // of the entries, so one step with the learning rate 1 is exact.
        let rows: String = (0..30)
            .map(|i| format!("{i},{}\n", ["A,3", "B,-2", "C,5"][i % 3]))
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(format!("x,c,y\n{rows}").as_bytes(), &options).unwrap();
        let evaluation = Evaluation::with_chunk_rows(&table, 7);
        let start = Candidate::parse("y = c[A: 1, B: 1, C: 1]", &table).unwrap();
        let one = FitLimits {
            iterations: 1,
            ..MANY_STEPS
        };
        let fitted = gradient_fit(&start, &evaluation, &GradientOptions::default(), one).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    #[test]
    fn the_gradient_descent_with_no_constant_is_an_error() {
        let table = crate::table::slot_table(20);
        let evaluation = Evaluation::new(&table);
        let candidate = Candidate::parse("y = x", &table).unwrap();
        assert_eq!(
            gradient_fit(
                &candidate,
                &evaluation,
                &GradientOptions::default(),
                MANY_STEPS
            ),
            Err(JointFitError::NoParameters)
        );
    }

    #[test]
    fn fit_with_weights_gives_the_weighted_regression_line() {
        let table = weighted_table("x,w,y\n0,3,1\n1,1,3\n2,1,7\n");
        let evaluation = Evaluation::new(&table);
        let start = Candidate::parse("y = 1/2 + 3/2 * x", &table).unwrap();
        let fitted = joint_fit(&start, &evaluation, STRICT).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        // The weighted least squares line. The line without weights is
        // `y = 2/3 + 3 * x`, which has a larger weighted loss.
        let line = Candidate::parse("y = 7/8 + 23/8 * x", &table).unwrap();
        let expected = evaluation.loss(&line).unwrap().total();
        assert!(
            (loss - expected).abs() < 1e-9,
            "{fitted} has the loss {loss}"
        );
    }
}
