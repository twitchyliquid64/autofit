//! The choice of the subexpression that an edit changes.
//!
//! The weight of a subexpression `v` is the predicted decrease of the
//! squared error from a change of `v`, from the node statistics of minicas:
//!
//! - [`SiteFocus::Affine`]: the gain of an offset and a scale
//!   (`rank_blame`).
//! - [`SiteFocus::Curvature`]: the extra gain of a square of the value
//!   after an offset and a scale (`curvature_blame`). The fit of the
//!   constants often makes the affine gain zero at the subexpression that
//!   has the wrong shape. The curvature gain is not zero there.

use minicas::core::Path;
use minicas::core::ast::{Node, NodeIndex};
use minicas::stats::{ExprStats, curvature_blame, rank_blame};
use rand::RngExt;

use crate::rng::SearchRng;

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
    /// Returns a focus that always uses the weights. `weights` has one
    /// value for each node of the expression, in the order of the ids of a
    /// `NodeIndex`.
    pub(crate) fn with_weights(weights: Vec<f64>) -> Self {
        Self {
            weights,
            share: 1.0,
        }
    }

    /// Returns the weights of the subexpressions of the expression that
    /// `stats` describes, or `None` if `focus` is [`SiteFocus::Uniform`].
    pub(crate) fn of(stats: &ExprStats, focus: SiteFocus) -> Option<Self> {
        let (blame, share) = match focus {
            SiteFocus::Uniform => return None,
            SiteFocus::Affine { share } => (rank_blame(stats), share),
            SiteFocus::Curvature { share } => (curvature_blame(stats), share),
        };
        let mut weights = vec![0.0; stats.index().node_count()];
        blame
            .iter()
            .filter(|blame| blame.predicted_gain.is_finite())
            .for_each(|blame| weights[blame.id.index()] = blame.predicted_gain.max(0.0));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::expr::is_real;
    use minicas::stats::{Batch, Loss};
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
        crate::expr::constant(scale) * Node::var("x")
            + crate::expr::constant(mt - scale * mx)
            + Node::var("z")
    }

    /// Returns the weights of the subexpressions of `node` over [`batch`].
    fn weights(node: &Node, focus: SiteFocus) -> Vec<f64> {
        let stats = ExprStats::collect(node, &batch(), Loss::SquaredError);
        Focus::of(&stats, focus).unwrap().weights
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
        let weights = weights(&node, SiteFocus::Curvature { share: 1.0 });
        assert!(weight(&node, &weights, "x") > 10.0 * weight(&node, &weights, "z"));
    }

    #[test]
    fn affine_has_no_weight_where_the_fit_gives_an_offset_and_a_scale() {
        let node = line();
        let weights = weights(&node, SiteFocus::Affine { share: 1.0 });
        assert!(weight(&node, &weights, "x") < 1e-9);
    }

    #[test]
    fn uniform_gives_no_weights() {
        let stats = ExprStats::collect(&line(), &batch(), Loss::SquaredError);
        assert!(Focus::of(&stats, SiteFocus::Uniform).is_none());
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
