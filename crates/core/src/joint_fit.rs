//! The joint fit of the constants of the trunk expressions and the
//! outputs of a candidate.
//!
//! An output uses the values of the trunk expressions, so a change of a
//! trunk constant changes every output that uses that trunk expression.
//! minicas fits the constants of one expression. This module fits all
//! constants of a candidate together, with the Levenberg-Marquardt method,
//! to minimise the loss of the candidate.

use minicas::core::ast::{Node, NodeId};
use minicas::stats::{Block, BlockEvaluator, Pass, Program, fittable_constants};
use rayon::prelude::*;

use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::{Chunk, Evaluation, Level, trunk_levels, with_columns};
use crate::linalg::solve_cholesky;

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

/// Adds the derivatives with respect to the parameters of the part for the
/// sample at `row` of the block to `out`, which has one item for each
/// parameter of the part. `buffer` is a list that the function overwrites.
fn add_derivatives(
    part: &Part,
    block: &Block<'_, f64>,
    row: usize,
    buffer: &mut Vec<(usize, f64)>,
    out: &mut [f64],
) {
    buffer.clear();
    block.derivatives(row, buffer);
    buffer.iter().for_each(|(position, derivative)| {
        if let Some(j) = part.parameter_of[*position] {
            out[j] += derivative;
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
    /// values with respect to the parameters. The matrix is symmetric. Only
    /// the diagonal and the values below it are calculated, and the other
    /// values are 0.
    jtj: Vec<Vec<f64>>,
    /// `J^T r`, where `r` is the scaled residuals.
    jtr: Vec<f64>,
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
    /// The derivatives of the value of each row with respect to the
    /// parameters in the range of the expression, row by row. Empty after
    /// a forward pass.
    row_derivatives: Vec<f64>,
    /// The derivatives of the value of each sample, sample by sample.
    /// Empty if no later trunk expression uses the value of the sample.
    sample_derivatives: Vec<f64>,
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
    /// For each trunk expression, the range of the parameters that change
    /// its value: its own parameters and the parameters of each trunk
    /// expression that it uses, directly or through other expressions.
    /// The trunk expressions are in order in the parameter vector, so the
    /// range starts at the first parameter of the first such expression.
    ranges: Vec<std::ops::Range<usize>>,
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
        let ranges = trunk.iter().zip(&trunk_uses).fold(
            Vec::with_capacity(trunk.len()),
            |mut ranges: Vec<std::ops::Range<usize>>, (part, used)| {
                let start = used
                    .iter()
                    .map(|u| ranges[u.index].start)
                    .fold(part.offset, usize::min);
                ranges.push(start..part.offset + part.fittable.len());
                ranges
            },
        );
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
            ranges,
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
        let mut done: Vec<TrunkState> = Vec::with_capacity(self.trunk.len());
        for (i, (part, evaluator)) in self.trunk.iter().zip(evaluators).enumerate() {
            self.set_used(i, evaluator, &done);
            let range = self.ranges[i].clone();
            let width = if backward { range.len() } else { 0 };
            let own = part.offset - range.start;
            let per_row = part.samples_per_row;
            let mut samples = Vec::with_capacity(rows * per_row);
            let mut row_derivatives = vec![0.0; rows * width];
            let mut sample_derivatives = if self.used_by_trunk[i] {
                vec![0.0; rows * per_row * width]
            } else {
                Vec::new()
            };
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
                            let of_row = &mut row_derivatives[row * width..(row + 1) * width];
                            // The derivatives of a sample go to the list of
                            // the samples if a later expression uses them,
                            // and directly to the sum of the row if not.
                            let out = if self.used_by_trunk[i] {
                                &mut sample_derivatives[position * width..(position + 1) * width]
                            } else {
                                &mut *of_row
                            };
                            add_derivatives(part, block, sample, &mut buffer, &mut out[own..]);
                            self.trunk_uses[i]
                                .iter()
                                .zip(&uses)
                                .for_each(|(used, columns)| {
                                    let through: f64 =
                                        columns.iter().map(|column| column[sample]).sum();
                                    let state = &done[used.index];
                                    let used_range = &self.ranges[used.index];
                                    let used_width = used_range.len();
                                    // The derivatives of the used value for
                                    // this sample. A value of the row level
                                    // has the derivatives of its row.
                                    let derivatives = match self.levels[used.index] {
                                        Level::Slot => {
                                            &state.sample_derivatives
                                                [position * used_width..(position + 1) * used_width]
                                        }
                                        Level::Row => {
                                            &state.row_derivatives
                                                [row * used_width..(row + 1) * used_width]
                                        }
                                    };
                                    out[used_range.start - range.start..]
                                        .iter_mut()
                                        .zip(derivatives)
                                        .for_each(|(g, d)| *g += through * d);
                                });
                            // The derivative of a slot sum is the sum of
                            // the derivatives of the samples of the row.
                            if self.used_by_trunk[i] {
                                row_derivatives[row * width..(row + 1) * width]
                                    .iter_mut()
                                    .zip(
                                        &sample_derivatives
                                            [position * width..(position + 1) * width],
                                    )
                                    .for_each(|(sum, g)| *sum += g);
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

    /// Returns the loss and the normal equations at the parameters, or
    /// `None` if the candidate has no real value for a row.
    fn linearise(
        &self,
        evaluators: &mut Evaluators<'_>,
        parameters: &[f64],
    ) -> Option<Linearisation> {
        let mut buffer = Vec::new();
        let trunk = self.trunk_states(&mut evaluators.trunk, parameters, Pass::Backward)?;
        let mut result = Linearisation {
            loss: 0.0,
            jtj: vec![vec![0.0; self.count]; self.count],
            jtr: vec![0.0; self.count],
        };
        let mut gradient = vec![0.0; self.count];
        for (k, (part, evaluator)) in self.outputs.iter().zip(&mut evaluators.outputs).enumerate() {
            self.set_trunk(k, evaluator, trunk.iter().map(|state| &state.rows[..]));
            let scale = self.scale(k);
            let own = part.offset..part.offset + part.fittable.len();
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
                        let scale = self.row_scale(scale, block.first_sample() + row);
                        gradient.fill(0.0);
                        add_derivatives(part, block, row, &mut buffer, &mut gradient[own.clone()]);
                        uses.iter().zip(&self.ranges).zip(&trunk).for_each(
                            |((columns, range), state)| {
                                if columns.is_empty() {
                                    return;
                                }
                                let through: f64 = columns.iter().map(|column| column[row]).sum();
                                let width = range.len();
                                let start = (block.first_sample() + row) * width;
                                gradient[range.clone()]
                                    .iter_mut()
                                    .zip(&state.row_derivatives[start..start + width])
                                    .for_each(|(g, d)| *g += through * d);
                            },
                        );
                        result.loss += scale * residual * residual;
                        gradient.iter().enumerate().for_each(|(a, ga)| {
                            if *ga != 0.0 {
                                result.jtr[a] += scale * ga * residual;
                                result.jtj[a]
                                    .iter_mut()
                                    .zip(&gradient[..=a])
                                    .for_each(|(cell, gb)| *cell += scale * ga * gb);
                            }
                        });
                    }
                })
                .expect("the part has a value for each constant");
        }
        result.loss.is_finite().then_some(result)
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

impl Linearisation {
    /// Returns the sum of two linearisations of problems with the same
    /// parameters and different rows.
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
}

/// Returns the loss and the normal equations of the candidate at the
/// parameters: the sum over the problems, which have different rows.
/// Returns `None` if the candidate has no real value for a row.
///
/// Each problem of several runs on its own thread. The sum is in the
/// order of the problems, so the result does not depend on the number of
/// threads.
fn linearise_all(
    problems: &[Problem<'_>],
    evaluators: &mut [Evaluators<'_>],
    parameters: &[f64],
) -> Option<Linearisation> {
    if let ([problem], [evaluators]) = (problems, &mut *evaluators) {
        return problem.linearise(evaluators, parameters);
    }
    let parts: Vec<Option<Linearisation>> = problems
        .par_iter()
        .zip(evaluators.par_iter_mut())
        .map(|(problem, evaluators)| problem.linearise(evaluators, parameters))
        .collect();
    parts
        .into_iter()
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .reduce(|sum, part| sum.plus(&part))
        .filter(|sum| sum.loss.is_finite())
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
    solve_cholesky(&damped, &linearisation.jtr)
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
    // A large table has one problem for each chunk of its rows. Each
    // problem has the same parameters.
    let problems: Vec<Problem<'_>> = match evaluation.chunks() {
        [] => Problem::new(candidate, evaluation).map(|problem| vec![problem]),
        chunks => chunks
            .iter()
            .map(|chunk| Problem::for_chunk(candidate, chunk, evaluation))
            .collect(),
    }
    .ok_or(JointFitError::NoValue)?;
    let problem = &problems[0];
    if problem.count == 0 {
        return Err(JointFitError::NoParameters);
    }
    let mut evaluators: Vec<Evaluators<'_>> = problems.iter().map(Problem::evaluators).collect();
    let start = problem.parameters();
    let first = linearise_all(&problems, &mut evaluators, &start).ok_or(JointFitError::NoValue)?;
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
        let Some(linearisation) = linearise_all(&problems, &mut evaluators, &next) else {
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
                .linearise(&mut evaluators, &parameters)
                .map(|l| l.loss)
        );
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
                .linearise(&mut evaluators, &parameters)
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
        let linearised = problem.linearise(&mut evaluators, &parameters).unwrap();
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
        let expected = problem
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
        let found = linearise_all(&problems, &mut evaluators, &parameters).unwrap();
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
