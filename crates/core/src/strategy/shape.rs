//! The shapes: the kinds of expression that a strategy can fit directly to
//! the targets of a batch. The scan of the initial population and the
//! `Shapes` strategy fit each shape and compare the results.

use minicas::core::ast::Node;
use minicas::stats::Batch;

use super::power::Exponent;
use super::{hinges, pieces, power, products, ratio, remainders, scaled, waves};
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

/// The exponents `p` of an outer power: the targets can be `f^p` for an
/// expression `f` of a shape. The numerator is first.
const OUTER_EXPONENTS: [(i64, i64); 8] = [
    (1, 2),
    (2, 1),
    (3, 2),
    (2, 3),
    (1, 3),
    (3, 1),
    (-1, 1),
    (-1, 2),
];

/// Returns the exponents of an outer power, in a fixed order.
pub(super) fn outer_exponents() -> impl Iterator<Item = Exponent> {
    OUTER_EXPONENTS
        .iter()
        .filter_map(|(numerator, denominator)| Exponent::new(*numerator, *denominator))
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
    /// A linear function plus a sum of hinges.
    Hinges,
    /// A sum of products of at most three different columns.
    Products,
    /// A ratio of two sums of products of at most two different columns.
    ProductRatio,
    /// A polynomial of degree 2 plus sines and cosines of a column.
    Waves,
    /// A polynomial of degree 2 plus terms of a remainder.
    Remainders,
}

impl Shape {
    /// Every shape, in a fixed order.
    pub(super) const ALL: [Shape; 15] = [
        Shape::Ratio(ratio::Kind::Ratio),
        Shape::Ratio(ratio::Kind::SumAndRoot),
        Shape::Ratio(ratio::Kind::Fractions),
        Shape::Ratio(ratio::Kind::RatioWithRoots),
        Shape::Ratio(ratio::Kind::RatioWithLead),
        Shape::Pieces(pieces::Form::Limit(pieces::Limit::Max)),
        Shape::Pieces(pieces::Form::Limit(pieces::Limit::Min)),
        Shape::Pieces(pieces::Form::Condition),
        Shape::Power,
        Shape::Scaled,
        Shape::Hinges,
        Shape::Products,
        Shape::ProductRatio,
        Shape::Waves,
        Shape::Remainders,
    ];

    /// Returns expressions of the shape that approximate the targets.
    pub(super) fn expressions(self, batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
        match self {
            Self::Ratio(kind) => ratio::expressions(kind, batch, rng),
            Self::Pieces(form) => pieces::expressions(form, None, batch, rng),
            Self::Power => power::expressions(batch, rng),
            Self::Scaled => scaled::expressions(batch),
            Self::Hinges => hinges::expressions(batch, rng),
            Self::Products => products::expressions(batch, rng),
            Self::ProductRatio => products::ratios(batch, rng),
            Self::Waves => waves::expressions(batch, rng),
            Self::Remainders => remainders::expressions(batch, rng),
        }
    }

    /// Returns expressions of the shape that approximate targets with
    /// small errors. The caller must fit the constants of the complete
    /// expression and keep only an exact result. Most shapes return no
    /// such expression.
    pub(super) fn approximations(self, batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
        match self {
            Self::ProductRatio => products::approximate_ratios(batch, rng),
            Self::Ratio(_)
            | Self::Pieces(_)
            | Self::Power
            | Self::Scaled
            | Self::Hinges
            | Self::Products
            | Self::Waves
            | Self::Remainders => Vec::new(),
        }
    }
}
