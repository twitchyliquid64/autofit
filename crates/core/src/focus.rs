//! The choice of the subexpression that an edit changes.
//!
//! The weight of a subexpression `v` is the predicted decrease of the
//! squared error from a change of `v`. A change `d` of `v` in a row changes
//! the output by `s * d`, where `s` is the sensitivity of the output to
//! `v`. A linear regression of the residuals on `s * f(v)` predicts the
//! decrease for a change `d = f(v)`:
//!
//! - [`SiteFocus::Affine`]: `f(v) = a + b * v`. This is the gain of
//!   `rank_blame` of minicas.
//! - [`SiteFocus::Curvature`]: the extra decrease from `c * v^2` after
//!   `a + b * v`. The fit of the constants often makes the affine gain zero
//!   at the subexpression that has the wrong shape. The curvature gain is
//!   not zero there.
//!
//! The calculation needs a second backward pass over a sample of the rows.
//! minicas can give the same sums from the pass of `ExprStats::collect`
//! (see `EXPERIMENTS.md`).

use minicas::core::Path;
use minicas::core::ast::{Node, NodeIndex};
use minicas::stats::{Batch, BlockEvaluator, Pass, Program};
use rand::RngExt;

use crate::evaluate::values;
use crate::joint_fit::solve_cholesky;
use crate::mutate::is_real;
use crate::rng::SearchRng;

/// The largest number of rows that give the weights.
const MAX_ROWS: usize = 128;

/// How an edit chooses the subexpression that it changes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SiteFocus {
    /// Each subexpression has the same probability.
    Uniform,
    /// With the probability `share`, the probability of a subexpression is
    /// in proportion to the predicted gain of an offset and a scale. Else
    /// each subexpression has the same probability.
    Affine {
        /// The part of the choices that use the gains.
        share: f64,
    },
    /// With the probability `share`, the probability of a subexpression is
    /// in proportion to the predicted gain of a square of its value, after
    /// an offset and a scale. Else each subexpression has the same
    /// probability.
    Curvature {
        /// The part of the choices that use the gains.
        share: f64,
    },
}

impl Default for SiteFocus {
    fn default() -> Self {
        Self::Curvature { share: 0.5 }
    }
}

/// The weight of each subexpression of an expression, in the pre-order of
/// its `NodeIndex`.
#[derive(Debug, Clone)]
pub(crate) struct Focus {
    weights: Vec<f64>,
    share: f64,
}

impl Focus {
    /// Returns the weights of the subexpressions of `node` over the rows of
    /// `batch`, or `None` if `focus` is [`SiteFocus::Uniform`] or the batch
    /// has no targets.
    pub(crate) fn of(node: &Node, batch: &Batch, focus: SiteFocus) -> Option<Self> {
        let share = match focus {
            SiteFocus::Uniform => return None,
            SiteFocus::Affine { share } | SiteFocus::Curvature { share } => share,
        };
        let count = batch.sample_count().min(MAX_ROWS);
        let sample = batch
            .resample(&vec![1.0; batch.sample_count()], count)
            .ok()?;
        let weights = gains(node, &sample, focus)?;
        Some(Self { weights, share })
    }
}

/// Returns the path of a node for which `select` is true, or `None` if there
/// is no such node. With the probability of the share of `focus`, the
/// probability of a node is in proportion to its weight. Else each node has
/// the same probability.
pub(crate) fn choose_path(
    rng: &mut SearchRng,
    node: &Node,
    select: impl Fn(&Node) -> bool,
    focus: Option<&Focus>,
) -> Option<Path> {
    let index = NodeIndex::new(node);
    let ids: Vec<_> = index
        .ids()
        .filter(|id| index.node(node, *id).is_some_and(&select))
        .collect();
    if ids.is_empty() {
        return None;
    }
    let weighted = focus
        .filter(|focus| rng.random_bool(focus.share))
        .and_then(|focus| {
            let weights: Vec<f64> = ids
                .iter()
                .map(|id| focus.weights.get(id.index()).copied().unwrap_or(0.0))
                .collect();
            let total: f64 = weights.iter().sum();
            (total > 0.0 && total.is_finite()).then(|| {
                let point = rng.random_range(0.0..total);
                let position = weights
                    .iter()
                    .scan(0.0, |sum, weight| {
                        *sum += weight;
                        Some(*sum)
                    })
                    .position(|sum| sum > point)
                    .unwrap_or(ids.len() - 1);
                ids[position]
            })
        });
    let id = weighted.unwrap_or_else(|| ids[rng.random_range(0..ids.len())]);
    index.path(id).cloned()
}

/// Returns the predicted decrease of the squared error for each
/// subexpression of `node`, in pre-order. A subexpression with no real value
/// in some row, or with no sensitivity, has the weight 0.
fn gains(node: &Node, batch: &Batch, focus: SiteFocus) -> Option<Vec<f64>> {
    let rows = batch.sample_count();
    let program = Program::new(node);
    let constants: Vec<f64> = program
        .constants(node)
        .expect("the program is the program of the expression");
    let index = NodeIndex::new(node);
    let ids: Vec<_> = index.ids().collect();
    let mut sensitivities = vec![vec![0.0; rows]; ids.len()];
    let mut residuals = vec![0.0; rows];
    let mut evaluator = BlockEvaluator::<f64>::with_sensitivities(&program, batch, &ids);
    evaluator
        .run(&constants, Pass::Backward, |block| {
            let first = block.first_sample();
            ids.iter().zip(&mut sensitivities).for_each(|(id, column)| {
                if let Some(values) = block.sensitivities(*id) {
                    column[first..first + block.len()].copy_from_slice(values);
                }
            });
            (0..block.len()).for_each(|row| {
                residuals[first + row] = block.residual(row).unwrap_or(0.0);
            });
        })
        .ok()?;
    Some(
        ids.iter()
            .zip(&sensitivities)
            .map(|(id, s)| {
                let sub = index.node(node, *id).filter(|sub| is_real(sub))?;
                let v: Option<Vec<f64>> = values(sub, batch).into_iter().collect();
                gain(&v?, s, &residuals, focus)
            })
            .map(|gain| gain.unwrap_or(0.0))
            .collect(),
    )
}

/// Returns the predicted decrease of the squared error for one
/// subexpression with the values `v` and the sensitivities `s`.
fn gain(v: &[f64], s: &[f64], residuals: &[f64], focus: SiteFocus) -> Option<f64> {
    let count = v.len() as f64;
    let mean = v.iter().sum::<f64>() / count;
    let deviation = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count).sqrt();
    // A standard value keeps the normal equations well conditioned. The
    // span of 1, z and z^2 is the span of 1, v and v^2.
    let z: Vec<f64> = if deviation > 0.0 && deviation.is_finite() {
        v.iter().map(|x| (x - mean) / deviation).collect()
    } else {
        vec![0.0; v.len()]
    };
    let regressors: Vec<Vec<f64>> = vec![
        s.to_vec(),
        s.iter().zip(&z).map(|(s, z)| s * z).collect(),
        s.iter().zip(&z).map(|(s, z)| s * z * z).collect(),
    ];
    let explained = |size: usize| -> Option<f64> {
        let matrix: Vec<Vec<f64>> = (0..size)
            .map(|i| {
                (0..size)
                    .map(|j| {
                        let sum: f64 = regressors[i]
                            .iter()
                            .zip(&regressors[j])
                            .map(|(a, b)| a * b)
                            .sum();
                        if i == j {
                            sum * (1.0 + 1e-9) + 1e-300
                        } else {
                            sum
                        }
                    })
                    .collect()
            })
            .collect();
        let right: Vec<f64> = regressors[..size]
            .iter()
            .map(|f| f.iter().zip(residuals).map(|(f, r)| f * r).sum())
            .collect();
        let solution = solve_cholesky(&matrix, &right)?;
        Some(solution.iter().zip(&right).map(|(x, b)| x * b).sum())
    };
    let affine = explained(2)?;
    let gain = match focus {
        SiteFocus::Affine { .. } => affine,
        SiteFocus::Curvature { .. } => explained(3)? - affine,
        SiteFocus::Uniform => 0.0,
    };
    (gain.is_finite()).then_some(gain.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use rand::SeedableRng;

    /// Returns a batch of 100 random rows with the columns `x` in `[0.5, 4)`
    /// and `z` in `[-2, 2)`, and the target `sqrt(x) + z`.
    fn batch() -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: String = (0..100)
            .map(|_| {
                let (x, z): (f64, f64) = (rng.random_range(0.5..4.0), rng.random_range(-2.0..2.0));
                format!("{x},{z},{}\n", x.sqrt() + z)
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv(format!("x,z,y\n{rows}").as_bytes(), &options)
            .unwrap()
            .batch_for(Some(0), &[])
            .unwrap()
    }

    /// The best line in `x` plus `z` for the target of [`batch`]. The
    /// constants of the line are from a least squares fit, so an offset and
    /// a scale of `x` do not decrease the error.
    fn line() -> Node {
        let batch = batch();
        let (x, y) = (batch.column("x").unwrap(), batch.targets().unwrap());
        let z = batch.column("z").unwrap();
        let target: Vec<f64> = y.iter().zip(z).map(|(y, z)| y - z).collect();
        let n = x.len() as f64;
        let (mx, mt) = (x.iter().sum::<f64>() / n, target.iter().sum::<f64>() / n);
        let sxx: f64 = x.iter().map(|x| (x - mx).powi(2)).sum();
        let sxt: f64 = x
            .iter()
            .zip(&target)
            .map(|(x, t)| (x - mx) * (t - mt))
            .sum();
        let scale = sxt / sxx;
        crate::mutate::constant(scale) * Node::var("x")
            + crate::mutate::constant(mt - scale * mx)
            + Node::var("z")
    }

    /// Returns the weight of the subexpression `text` of `node`.
    fn weight(node: &Node, weights: &[f64], text: &str) -> f64 {
        let index = NodeIndex::new(node);
        index
            .ids()
            .find(|id| index.node(node, *id).unwrap().to_string() == text)
            .map(|id| weights[id.index()])
            .unwrap()
    }

    #[test]
    fn curvature_has_the_largest_weight_at_the_subexpression_with_the_wrong_shape() {
        let node = line();
        let focus = SiteFocus::Curvature { share: 1.0 };
        let weights = gains(&node, &batch(), focus).unwrap();
        assert!(weight(&node, &weights, "x") > 10.0 * weight(&node, &weights, "z"));
    }

    #[test]
    fn affine_has_no_weight_where_the_fit_gives_an_offset_and_a_scale() {
        let node = line();
        let weights = gains(&node, &batch(), SiteFocus::Affine { share: 1.0 }).unwrap();
        assert!(weight(&node, &weights, "x") < 1e-9);
    }

    #[test]
    fn uniform_gives_no_weights() {
        assert!(Focus::of(&line(), &batch(), SiteFocus::Uniform).is_none());
    }

    #[test]
    fn choose_path_with_a_share_of_one_takes_only_nodes_with_a_weight() {
        let node: Node = "x + z".parse().unwrap();
        // The pre-order is `x + z`, `x`, `z`.
        let focus = Focus {
            weights: vec![0.0, 0.0, 1.0],
            share: 1.0,
        };
        let mut rng = SearchRng::seed_from_u64(3);
        let z = NodeIndex::new(&node)
            .path(NodeIndex::new(&node).ids().nth(2).unwrap())
            .cloned();
        (0..20).for_each(|_| {
            assert_eq!(choose_path(&mut rng, &node, is_real, Some(&focus)), z);
        });
    }
}
