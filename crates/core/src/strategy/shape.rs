//! The shapes: the kinds of expression that a strategy can fit directly to
//! the targets of a batch. The scan of the initial population and the
//! `Shapes` strategy fit each shape and compare the results.

use minicas::core::ast::Node;
use minicas::stats::Batch;

use super::{pieces, power, ratio, scaled};
use crate::expr::node_count;
use crate::rng::SearchRng;

/// The part of the variance of the targets that one node is worth.
const NODE_COST: f64 = 1e-3;

/// Returns the cost of the nodes of the expression, as a part of the
/// variance of the targets. A comparison of two expressions adds the cost
/// to the loss of each one.
pub(super) fn node_cost(node: &Node) -> f64 {
    NODE_COST * node_count(node) as f64
}

/// A kind of expression that a strategy can fit directly to the targets.
#[derive(Debug, Clone, Copy)]
pub(super) enum Shape {
    /// A ratio of two sums, a sum plus a root, or a sum of fractions.
    Ratio(ratio::Kind),
    /// Two polynomials that a limit or a condition joins.
    Pieces(pieces::Form),
    /// A power law with an exponent that is a fraction.
    Power,
    /// A table over a category column times a term of the real columns.
    Scaled,
}

impl Shape {
    /// Every shape, in a fixed order.
    pub(super) const ALL: [Shape; 9] = [
        Shape::Ratio(ratio::Kind::Ratio),
        Shape::Ratio(ratio::Kind::SumAndRoot),
        Shape::Ratio(ratio::Kind::Fractions),
        Shape::Ratio(ratio::Kind::RatioWithRoots),
        Shape::Pieces(pieces::Form::Limit(pieces::Limit::Max)),
        Shape::Pieces(pieces::Form::Limit(pieces::Limit::Min)),
        Shape::Pieces(pieces::Form::Condition),
        Shape::Power,
        Shape::Scaled,
    ];

    /// Returns expressions of the shape that approximate the targets.
    pub(super) fn expressions(self, batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
        match self {
            Self::Ratio(kind) => ratio::expressions(kind, batch, rng),
            Self::Pieces(form) => pieces::expressions(form, None, batch, rng),
            Self::Power => power::expressions(batch, rng),
            Self::Scaled => scaled::expressions(batch),
        }
    }
}
