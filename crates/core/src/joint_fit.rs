//! The joint fit of the constants of the trunk expressions and the
//! outputs of a candidate.
//!
//! An output uses the values of the trunk expressions, so a change of a
//! trunk constant changes every output that uses that trunk expression.
//! minicas fits the constants of one expression. This module fits all
//! constants of a candidate together, with the Levenberg-Marquardt method,
//! to minimise the loss of the candidate.

use minicas::core::ast::{Node, NodeId, NodeIndex};
use minicas::stats::{Batch, Program, fittable_constants};

use crate::candidate::{Candidate, trunk_name};
use crate::evaluate::Evaluation;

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

/// Returns the identifiers of the nodes of the expression that are the
/// variable with the name. `index` is the index of the expression.
pub(crate) fn variable_ids(index: &NodeIndex, node: &Node, name: &str) -> Vec<NodeId> {
    index
        .ids()
        .filter(|id| {
            index
                .node(node, *id)
                .and_then(Node::as_var)
                .is_some_and(|var| var.ident() == name)
        })
        .collect()
}

/// One expression of the candidate, with the positions of its fittable
/// constants in the parameter vector.
struct Part {
    program: Program,
    /// The value of each constant of the program, in the order of
    /// `program.constant_ids()`.
    constants: Vec<f64>,
    /// For each fittable constant: its position in `constants` and its
    /// identifier.
    fittable: Vec<(usize, NodeId)>,
    /// The position of the first parameter of this part in the parameter
    /// vector.
    offset: usize,
}

impl Part {
    /// Returns the part of the expression. Its parameters start at
    /// `offset`.
    fn new(node: &Node, offset: usize) -> Self {
        let program = Program::new(node);
        let constants: Vec<f64> = program
            .constants(node)
            .expect("the program is the program of the expression");
        let fittable = fittable_constants(node)
            .into_iter()
            .filter_map(|id| {
                let position = program.constant_ids().iter().position(|c| *c == id)?;
                Some((position, id))
            })
            .collect();
        Self {
            program,
            constants,
            fittable,
            offset,
        }
    }

    /// Returns the constants of the program with the parameters of this
    /// part taken from `parameters`.
    fn constants_with(&self, parameters: &[f64]) -> Vec<f64> {
        let mut constants = self.constants.clone();
        self.fittable
            .iter()
            .zip(&parameters[self.offset..])
            .for_each(|((position, _), value)| constants[*position] = *value);
        constants
    }

    /// Returns the parameters of this part at their current values.
    fn parameters(&self) -> impl Iterator<Item = f64> + '_ {
        self.fittable
            .iter()
            .map(|(position, _)| self.constants[*position])
    }
}

/// The loss of the candidate at one parameter vector, with the normal
/// equations of the linearised problem.
struct Linearisation {
    loss: f64,
    /// `J^T J`, row by row, where `J` is the derivative of the scaled
    /// values with respect to the parameters.
    jtj: Vec<Vec<f64>>,
    /// `J^T r`, where `r` is the scaled residuals.
    jtr: Vec<f64>,
}

/// The data of the fit that does not change between iterations.
struct Problem<'a> {
    evaluation: &'a Evaluation,
    trunk: Vec<Part>,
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
                    let part = Part::new(node, offset);
                    let next = offset + part.fittable.len();
                    parts.push(part);
                    (parts, next)
                });
        let (outputs, count) =
            candidate
                .outputs()
                .iter()
                .fold((Vec::new(), offset), |(mut parts, offset), node| {
                    let part = Part::new(node, offset);
                    let next = offset + part.fittable.len();
                    parts.push(part);
                    (parts, next)
                });
        let names: Vec<String> = (0..trunk.len()).map(trunk_name).collect();
        let uses = outputs
            .iter()
            .zip(candidate.outputs())
            .map(|(part, node)| {
                names
                    .iter()
                    .map(|name| variable_ids(part.program.index(), node, name))
                    .collect()
            })
            .collect();
        Self {
            evaluation,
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

    /// Returns the loss and the normal equations at the parameters, or
    /// `None` if the candidate has no real value for a row.
    fn linearise(&self, parameters: &[f64]) -> Option<Linearisation> {
        let inputs: &Batch = self.evaluation.inputs();
        let rows = inputs.sample_count();
        // The value of each trunk expression for each row, and its
        // derivative with respect to each parameter of the trunk
        // expression.
        let trunk: Vec<(Vec<f64>, Vec<Vec<f64>>)> = self
            .trunk
            .iter()
            .map(|part| {
                let constants = part.constants_with(parameters);
                let mut evaluator = part.program.evaluator::<f64>(inputs);
                (0..rows)
                    .map(|row| {
                        let backward = evaluator.forward(row, &constants)?.backward();
                        let value = backward.value(part.program.index().root())?.real()?;
                        let derivatives = part
                            .fittable
                            .iter()
                            .map(|(_, id)| backward.sensitivity(*id).unwrap_or(0.0))
                            .collect();
                        value.is_finite().then_some((value, derivatives))
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(|rows| rows.into_iter().unzip())
            })
            .collect::<Option<Vec<_>>>()?;
        let extra: Vec<(String, Vec<f64>)> = trunk
            .iter()
            .enumerate()
            .map(|(i, (values, _))| (trunk_name(i), values.clone()))
            .collect();
        let mut result = Linearisation {
            loss: 0.0,
            jtj: vec![vec![0.0; self.count]; self.count],
            jtr: vec![0.0; self.count],
        };
        let mut gradient = vec![0.0; self.count];
        for (k, part) in self.outputs.iter().enumerate() {
            let batch = self
                .evaluation
                .table()
                .batch_for(Some(k), &extra)
                .expect("the trunk values are finite and the trunk names are reserved");
            let scale = 1.0 / (rows as f64 * self.evaluation.variances()[k]);
            let constants = part.constants_with(parameters);
            let mut evaluator = part.program.evaluator::<f64>(&batch);
            for row in 0..rows {
                let backward = evaluator.forward(row, &constants)?.backward();
                let residual = backward.residual().filter(|r| r.is_finite())?;
                gradient.iter_mut().for_each(|g| *g = 0.0);
                part.fittable.iter().enumerate().for_each(|(j, (_, id))| {
                    gradient[part.offset + j] = backward.sensitivity(*id).unwrap_or(0.0);
                });
                self.uses[k].iter().zip(&self.trunk).zip(&trunk).for_each(
                    |((ids, trunk_part), (_, derivatives))| {
                        let through: f64 = ids
                            .iter()
                            .map(|id| backward.sensitivity(*id).unwrap_or(0.0))
                            .sum();
                        derivatives[row]
                            .iter()
                            .enumerate()
                            .for_each(|(j, d)| gradient[trunk_part.offset + j] += through * d);
                    },
                );
                result.loss += scale * residual * residual;
                gradient.iter().enumerate().for_each(|(a, ga)| {
                    if *ga != 0.0 {
                        result.jtr[a] += scale * ga * residual;
                        result.jtj[a]
                            .iter_mut()
                            .zip(&gradient)
                            .for_each(|(cell, gb)| *cell += scale * ga * gb);
                    }
                });
            }
        }
        result.loss.is_finite().then_some(result)
    }

    /// Returns the loss at the parameters, or `None` if the candidate has
    /// no real value for a row. It is the same value as the loss of
    /// [`Problem::linearise`], without the cost of the derivatives.
    fn loss(&self, parameters: &[f64]) -> Option<f64> {
        let inputs = self.evaluation.inputs();
        let rows = inputs.sample_count();
        let extra: Vec<(String, Vec<f64>)> = self
            .trunk
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let constants = part.constants_with(parameters);
                let mut evaluator = part.program.evaluator::<f64>(inputs);
                (0..rows)
                    .map(|row| {
                        evaluator
                            .forward(row, &constants)?
                            .root()
                            .real()
                            .filter(|v| v.is_finite())
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(|values| (trunk_name(i), values))
            })
            .collect::<Option<Vec<_>>>()?;
        self.outputs
            .iter()
            .enumerate()
            .try_fold(0.0, |loss, (k, part)| {
                let batch = self
                    .evaluation
                    .table()
                    .batch_for(Some(k), &extra)
                    .expect("the trunk values are finite and the trunk names are reserved");
                let scale = 1.0 / (rows as f64 * self.evaluation.variances()[k]);
                let constants = part.constants_with(parameters);
                let mut evaluator = part.program.evaluator::<f64>(&batch);
                (0..rows).try_fold(loss, |loss, row| {
                    let residual = evaluator
                        .forward(row, &constants)?
                        .residual()
                        .filter(|r| r.is_finite())?;
                    Some(loss + scale * residual * residual)
                })
            })
            .filter(|loss: &f64| loss.is_finite())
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
        Some(Candidate::from_parts(
            trunk,
            outputs,
            candidate.shared_names().clone(),
        ))
    }
}

/// Returns the solution `x` of `a x = b` for a symmetric positive definite
/// matrix `a`, by the Cholesky decomposition, or `None` if `a` is not
/// positive definite.
pub(crate) fn solve_cholesky(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    // The lower triangular factor `l` with `a = l l^T`.
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = l[i][..j].iter().zip(&l[j][..j]).map(|(x, y)| x * y).sum();
            if i == j {
                let d = a[i][i] - sum;
                if !(d > 0.0 && d.is_finite()) {
                    return None;
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - sum) / l[j][j];
            }
        }
    }
    // Solve `l y = b`, then `l^T x = y`.
    let mut y = vec![0.0; n];
    for i in 0..n {
        let sum: f64 = l[i][..i].iter().zip(&y[..i]).map(|(x, v)| x * v).sum();
        y[i] = (b[i] - sum) / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let sum: f64 = ((i + 1)..n).map(|k| l[k][i] * x[k]).sum();
        x[i] = (y[i] - sum) / l[i][i];
    }
    Some(x)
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
/// only if the loss decreases. The fit stops when an iteration decreases
/// the loss by less than the fraction `tolerance`.
///
/// # Errors
///
/// Returns [`JointFitError::NoParameters`] if there is no constant to fit,
/// and [`JointFitError::NoValue`] if the candidate has no real value for a
/// row.
pub(crate) fn joint_fit(
    candidate: &Candidate,
    evaluation: &Evaluation,
    max_iterations: usize,
    tolerance: f64,
) -> Result<Candidate, JointFitError> {
    let problem = Problem::new(candidate, evaluation);
    if problem.count == 0 {
        return Err(JointFitError::NoParameters);
    }
    let start = problem.parameters();
    let first = problem.linearise(&start).ok_or(JointFitError::NoValue)?;
    let mut state = (start, first);
    let mut damping = INITIAL_DAMPING;
    for _ in 0..max_iterations {
        let (parameters, current) = &state;
        // Increase the damping until a step decreases the loss.
        let accepted = std::iter::successors(Some(damping), |d| Some(d * 10.0))
            .take_while(|d| *d <= MAX_DAMPING)
            .find_map(|d| {
                let delta = step(current, d)?;
                let next: Vec<f64> = parameters.iter().zip(&delta).map(|(p, s)| p + s).collect();
                let loss = problem.loss(&next)?;
                (loss < current.loss).then_some((d, next))
            });
        let Some((used, next)) = accepted else {
            break;
        };
        let Some(linearisation) = problem.linearise(&next) else {
            break;
        };
        let decrease = current.loss - linearisation.loss;
        let done = decrease <= tolerance * current.loss;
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
        let parameters = problem.parameters();
        assert_eq!(
            problem.loss(&parameters),
            problem.linearise(&parameters).map(|l| l.loss)
        );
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
        let fitted = joint_fit(&start, &evaluation, 100, 1e-12).unwrap();
        let loss = evaluation.loss(&fitted).unwrap().total();
        assert!(loss < 1e-12, "{fitted} has the loss {loss}");
    }

    #[test]
    fn solves_a_positive_definite_system() {
        let a = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
        let x = solve_cholesky(&a, &[2.0, 1.0]).unwrap();
        assert!((x[0] - 0.5).abs() < 1e-12 && x[1].abs() < 1e-12);
    }
}
