//! The joint fit of the constants of the trunk expressions and the
//! outputs of a candidate.
//!
//! An output uses the values of the trunk expressions, so a change of a
//! trunk constant changes every output that uses that trunk expression.
//! minicas fits the constants of one expression. This module fits all
//! constants of a candidate together, with the Levenberg-Marquardt method,
//! to minimise the loss of the candidate.

use minicas::core::ast::{Node, NodeId};
use minicas::stats::{Batch, Block, BlockEvaluator, Pass, Program, fittable_constants};

use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::Evaluation;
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
    /// The candidate has no real value for a row with its first constants.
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

    /// Returns the value of the part for each of the `rows` rows of the
    /// table from the values of the samples of its batch: the sum of the
    /// samples of each row. Returns `None` if a sample is missing.
    fn row_values(&self, samples: Vec<f64>, rows: usize) -> Option<Vec<f64>> {
        (samples.len() == rows * self.samples_per_row).then(|| {
            if self.samples_per_row == 1 {
                samples
            } else {
                samples
                    .chunks(self.samples_per_row)
                    .map(|row| row.iter().sum())
                    .collect()
            }
        })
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

/// The data of the fit that does not change between iterations.
struct Problem<'a> {
    evaluation: &'a Evaluation,
    trunk: Vec<Part>,
    /// The batch of each trunk expression. See
    /// [`Evaluation::trunk_batch`].
    trunk_batches: Vec<&'a Batch>,
    outputs: Vec<Part>,
    /// For each output and each trunk expression, the identifiers of the
    /// variable nodes of the output that use that trunk expression.
    uses: Vec<Vec<Vec<NodeId>>>,
    count: usize,
}

impl<'a> Problem<'a> {
    /// Returns the problem of the candidate.
    fn new(candidate: &Candidate, evaluation: &'a Evaluation) -> Self {
        let (trunk, offset) =
            candidate
                .trunk()
                .iter()
                .fold((Vec::new(), 0), |(mut parts, offset), node| {
                    let (_, samples_per_row) = evaluation.trunk_batch(node);
                    let part = Part::new(node, offset, samples_per_row);
                    let next = offset + part.fittable.len();
                    parts.push(part);
                    (parts, next)
                });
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
        Self {
            evaluation,
            trunk_batches: candidate
                .trunk()
                .iter()
                .map(|node| evaluation.trunk_batch(node).0)
                .collect(),
            trunk,
            outputs,
            uses,
            count,
        }
    }

    /// Returns the parameter vector at the current constants.
    fn parameters(&self) -> Vec<f64> {
        self.trunk
            .iter()
            .chain(&self.outputs)
            .flat_map(Part::parameters)
            .collect()
    }

    /// Returns the evaluators of the expressions. The column of each trunk
    /// expression is 0 until [`Problem::set_trunk`] sets it. The backward
    /// pass of each evaluator calculates the derivatives of the fittable
    /// constants only.
    fn evaluators(&self) -> Evaluators<'_> {
        let rows = self.evaluation.inputs().sample_count();
        let columns: Vec<(String, Vec<f64>)> = (0..self.trunk.len())
            .map(|i| (trunk_name(i), vec![0.0; rows]))
            .collect();
        Evaluators {
            trunk: self
                .trunk
                .iter()
                .zip(&self.trunk_batches)
                .map(|(part, batch)| {
                    part.program
                        .block_evaluator(batch)
                        .with_derivatives_for(part.fittable.iter().copied())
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

    /// Returns the factor of the squared residuals of the output `k` in the
    /// loss.
    fn scale(&self, k: usize) -> f64 {
        let rows = self.evaluation.inputs().sample_count();
        1.0 / (rows as f64 * self.evaluation.variances()[k])
    }

    /// Returns the loss and the normal equations at the parameters, or
    /// `None` if the candidate has no real value for a row.
    fn linearise(
        &self,
        evaluators: &mut Evaluators<'_>,
        parameters: &[f64],
    ) -> Option<Linearisation> {
        let rows = self.evaluation.inputs().sample_count();
        let mut buffer = Vec::new();
        // The value of each trunk expression for each row, and its
        // derivatives with respect to the parameters of the trunk
        // expression, row by row.
        let trunk: Vec<(Vec<f64>, Vec<f64>)> = self
            .trunk
            .iter()
            .zip(&mut evaluators.trunk)
            .map(|(part, evaluator)| {
                let width = part.fittable.len();
                let mut samples = Vec::with_capacity(rows * part.samples_per_row);
                let mut derivatives = vec![0.0; rows * width];
                evaluator
                    .run(&part.constants_with(parameters), Pass::Backward, |block| {
                        (0..block.len()).for_each(|sample| {
                            // The derivative of a slot sum is the sum of
                            // the derivatives of the samples of the row.
                            let row = (block.first_sample() + sample) / part.samples_per_row;
                            let out = &mut derivatives[row * width..(row + 1) * width];
                            add_derivatives(part, block, sample, &mut buffer, out);
                        });
                        samples.extend((0..block.len()).map_while(|sample| block.root(sample)));
                    })
                    .expect("the part has a value for each constant");
                Some((part.row_values(samples, rows)?, derivatives))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut result = Linearisation {
            loss: 0.0,
            jtj: vec![vec![0.0; self.count]; self.count],
            jtr: vec![0.0; self.count],
        };
        let mut gradient = vec![0.0; self.count];
        for (k, (part, evaluator)) in self.outputs.iter().zip(&mut evaluators.outputs).enumerate() {
            self.set_trunk(k, evaluator, trunk.iter().map(|(values, _)| &values[..]));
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
                        gradient.fill(0.0);
                        add_derivatives(part, block, row, &mut buffer, &mut gradient[own.clone()]);
                        uses.iter().zip(&self.trunk).zip(&trunk).for_each(
                            |((columns, trunk_part), (_, derivatives))| {
                                let through: f64 = columns.iter().map(|column| column[row]).sum();
                                let width = trunk_part.fittable.len();
                                let start = (block.first_sample() + row) * width;
                                gradient[trunk_part.offset..]
                                    .iter_mut()
                                    .zip(&derivatives[start..start + width])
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
        let rows = self.evaluation.inputs().sample_count();
        let trunk: Vec<Vec<f64>> = self
            .trunk
            .iter()
            .zip(&mut evaluators.trunk)
            .map(|(part, evaluator)| {
                let mut samples = Vec::with_capacity(rows * part.samples_per_row);
                evaluator
                    .run(&part.constants_with(parameters), Pass::Forward, |block| {
                        samples.extend((0..block.len()).map_while(|sample| block.root(sample)));
                    })
                    .expect("the part has a value for each constant");
                part.row_values(samples, rows)
            })
            .collect::<Option<Vec<_>>>()?;
        let loss = self
            .outputs
            .iter()
            .zip(&mut evaluators.outputs)
            .enumerate()
            .fold(0.0, |mut loss, (k, (part, evaluator))| {
                self.set_trunk(k, evaluator, trunk.iter().map(Vec::as_slice));
                let scale = self.scale(k);
                evaluator
                    .run(&part.constants_with(parameters), Pass::Forward, |block| {
                        loss = (0..block.len()).fold(loss, |loss, row| {
                            // The loss is not a number if a row has no value.
                            let residual = block.residual(row).unwrap_or(f64::NAN);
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
    let problem = Problem::new(candidate, evaluation);
    if problem.count == 0 {
        return Err(JointFitError::NoParameters);
    }
    let mut evaluators = problem.evaluators();
    let start = problem.parameters();
    let first = problem
        .linearise(&mut evaluators, &start)
        .ok_or(JointFitError::NoValue)?;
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
                let loss = problem.loss(&mut evaluators, &next)?;
                (loss < current.loss).then_some((d, next))
            });
        let Some((used, next)) = accepted else {
            break;
        };
        let Some(linearisation) = problem.linearise(&mut evaluators, &next) else {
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
        let problem = Problem::new(&candidate, &evaluation);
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
}
