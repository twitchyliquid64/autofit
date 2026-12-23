//! The `Ratio` strategy: replace an expression with a ratio of two short
//! sums, or with the square root of such a ratio.
//!
//! Let `z` be the target or the square of the target. The equation
//! `z = p / (1 + q)` is the same as `z = p - z * q`. If `p` and `q` are sums
//! of terms with one constant each, the second form is linear in the
//! constants. A linear regression of `z` on the terms `t` and `-z * t` thus
//! finds the constants, and a selection of the terms finds the structure.

use minicas::core::ast::{Binary, Node};
use minicas::stats::Batch;
use rand::RngExt;
use rand::seq::SliceRandom;

use super::similar::sampled_rows;
use super::{Context, Offspring, Site};
use crate::candidate::Candidate;
use crate::joint_fit::solve_cholesky;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The largest number of columns that the terms of one proposal use.
const MAX_COLUMNS: usize = 5;

/// The probability that a proposal can use a term. The selection of the
/// terms is greedy, so a different set of terms can give a better result.
const KEEP_TERM: f64 = 0.8;

/// The number of terms after the forward selection.
const FORWARD_TERMS: usize = 6;

/// The smallest and the largest number of terms of a proposal.
const MIN_TERMS: usize = 2;
const MAX_TERMS: usize = 4;

/// A small term on the diagonal of the normal equations. The columns have
/// the norm 1. It keeps the matrix positive definite if two terms are
/// almost equal.
const RIDGE: f64 = 1e-13;

/// The quantity that the ratio is equal to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// The ratio is the target.
    Plain,
    /// The ratio is the square of the target. Each target has the sign.
    Root { negative: bool },
}

impl Form {
    /// Returns a random form that is possible for the targets.
    fn choose(targets: &[f64], rng: &mut SearchRng) -> Self {
        let negative = targets.iter().all(|y| *y <= 0.0);
        let one_sign = negative || targets.iter().all(|y| *y >= 0.0);
        if one_sign && rng.random_bool(0.5) {
            Self::Root { negative }
        } else {
            Self::Plain
        }
    }
}

/// A term of a sum, without its constant.
#[derive(Clone)]
struct Term {
    node: Node,
    values: Vec<f64>,
}

/// Returns the terms of the columns: 1, each `x`, `x^2` and `1 / x`, and
/// each `x * z` and `x / z`. A term with a value that is not finite is not
/// in the list.
fn terms(columns: &[(&str, Vec<f64>)], rows: usize) -> Vec<Term> {
    let one = Term {
        node: Node::constant(1),
        values: vec![1.0; rows],
    };
    let single = columns.iter().flat_map(|(name, x)| {
        let variable = || Node::var(*name);
        [
            Term {
                node: variable(),
                values: x.clone(),
            },
            Term {
                node: Binary::pow(variable(), Node::constant(2)).into(),
                values: x.iter().map(|v| v * v).collect(),
            },
            Term {
                node: Binary::div(Node::constant(1), variable()).into(),
                values: x.iter().map(|v| 1.0 / v).collect(),
            },
        ]
    });
    let pairs = columns.iter().enumerate().flat_map(|(i, (name, x))| {
        columns
            .iter()
            .enumerate()
            .filter(move |(j, _)| *j != i)
            .flat_map(move |(j, (other, z))| {
                let zip =
                    |f: fn(f64, f64) -> f64| x.iter().zip(z).map(|(a, b)| f(*a, *b)).collect();
                let product = (i < j).then(|| Term {
                    node: Binary::mul(Node::var(*name), Node::var(*other)).into(),
                    values: zip(|a, b| a * b),
                });
                let quotient = Term {
                    node: Binary::div(Node::var(*name), Node::var(*other)).into(),
                    values: zip(|a, b| a / b),
                };
                product.into_iter().chain([quotient])
            })
    });
    std::iter::once(one)
        .chain(single)
        .chain(pairs)
        .filter(|term| term.values.iter().all(|v| v.is_finite()))
        .collect()
}

/// The side of the ratio that a term is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Numerator,
    Denominator,
}

/// A column of the regression: a term, its side, and the norm of the
/// column before the division by the norm.
struct Feature {
    term: Node,
    side: Side,
    norm: f64,
    column: Vec<f64>,
}

impl Feature {
    /// Returns the feature, or `None` if the column is zero or not finite.
    fn new(term: &Term, side: Side, z: &[f64]) -> Option<Self> {
        let column: Vec<f64> = match side {
            Side::Numerator => term.values.clone(),
            Side::Denominator => term.values.iter().zip(z).map(|(t, z)| -t * z).collect(),
        };
        let norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        (norm > 0.0 && norm.is_finite()).then(|| Self {
            term: term.node.clone(),
            side,
            norm,
            column: column.iter().map(|v| v / norm).collect(),
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The regression of `z` on the features.
struct Regression {
    features: Vec<Feature>,
    /// The products of each pair of columns.
    gram: Vec<Vec<f64>>,
    /// The product of each column with `z`.
    moments: Vec<f64>,
}

impl Regression {
    fn new(features: Vec<Feature>, z: &[f64]) -> Self {
        let gram = features
            .iter()
            .map(|a| features.iter().map(|b| dot(&a.column, &b.column)).collect())
            .collect();
        let moments = features.iter().map(|f| dot(&f.column, z)).collect();
        Self {
            features,
            gram,
            moments,
        }
    }

    /// Returns the constants of the selected features and the part of the
    /// sum of squares of `z` that they explain.
    fn solve(&self, selected: &[usize]) -> Option<(Vec<f64>, f64)> {
        let matrix: Vec<Vec<f64>> = selected
            .iter()
            .map(|&i| {
                selected
                    .iter()
                    .map(|&j| self.gram[i][j] + if i == j { RIDGE } else { 0.0 })
                    .collect()
            })
            .collect();
        let right: Vec<f64> = selected.iter().map(|&i| self.moments[i]).collect();
        let solution = solve_cholesky(&matrix, &right)?;
        let explained = dot(&solution, &right);
        explained.is_finite().then_some((solution, explained))
    }

    /// Returns the selection from the list that explains the most.
    fn best(&self, selections: impl Iterator<Item = Vec<usize>>) -> Option<Vec<usize>> {
        selections
            .filter_map(|s| self.solve(&s).map(|(_, explained)| (s, explained)))
            .reduce(|best, s| if s.1 > best.1 { s } else { best })
            .map(|(selection, _)| selection)
    }

    /// Returns selections with 4, 3 and 2 features. The function adds the
    /// best feature until there are 6, then removes the worst feature
    /// until there are 2.
    fn selections(&self) -> Vec<Vec<usize>> {
        let forward = (0..FORWARD_TERMS).try_fold(Vec::new(), |selected: Vec<usize>, _| {
            self.best(
                (0..self.features.len())
                    .filter(|i| !selected.contains(i))
                    .map(|i| selected.iter().copied().chain([i]).collect()),
            )
        });
        std::iter::successors(forward, |selected| {
            (selected.len() > MIN_TERMS)
                .then(|| {
                    self.best(
                        selected
                            .iter()
                            .map(|out| selected.iter().copied().filter(|i| i != out).collect()),
                    )
                })
                .flatten()
        })
        .filter(|selected| selected.len() <= MAX_TERMS)
        .collect()
    }

    /// Returns the expression of the selection, or `None` if it has no
    /// numerator or a constant is not finite.
    fn expression(&self, selected: &[usize], form: Form) -> Option<Node> {
        let (solution, _) = self.solve(selected)?;
        let parts: Vec<(&Feature, f64)> = selected
            .iter()
            .zip(solution)
            .map(|(&i, c)| (&self.features[i], c / self.features[i].norm))
            .collect();
        if parts.iter().any(|(_, c)| !c.is_finite()) {
            return None;
        }
        let sum = |side: Side| {
            parts
                .iter()
                .filter(move |(feature, _)| feature.side == side)
                .map(|(feature, c)| {
                    if feature.term.as_const().is_some() {
                        constant(*c)
                    } else {
                        constant(*c) * feature.term.clone()
                    }
                })
                .reduce(|sum, term| sum + term)
        };
        let numerator = sum(Side::Numerator)?;
        let ratio = match sum(Side::Denominator) {
            Some(q) => Binary::div(numerator, q + Node::constant(1)).into(),
            None => numerator,
        };
        Some(match form {
            Form::Plain => ratio,
            Form::Root { negative } => {
                let root: Node = Binary::root(ratio, Node::constant(2)).into();
                if negative {
                    Node::constant(-1) * root
                } else {
                    root
                }
            }
        })
    }
}

/// Returns the expressions for the targets of the batch.
fn expressions(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = sampled_rows(batch.sample_count()).collect();
    let sample = |values: &[f64]| rows.iter().map(|row| values[*row]).collect::<Vec<f64>>();
    let targets = sample(targets);
    let form = Form::choose(&targets, rng);
    let z: Vec<f64> = match form {
        Form::Plain => targets,
        Form::Root { .. } => targets.iter().map(|y| y * y).collect(),
    };
    let mut columns: Vec<(&str, Vec<f64>)> = batch
        .names()
        .filter_map(|name| Some((name, sample(batch.column(name)?))))
        .collect();
    columns.shuffle(rng);
    columns.truncate(MAX_COLUMNS);
    let features: Vec<Feature> = terms(&columns, rows.len())
        .iter()
        .flat_map(|term| {
            // `1 + q` has the constant 1, so `q` has no constant.
            let denominator = term.node.as_const().is_none().then_some(Side::Denominator);
            [Some(Side::Numerator), denominator]
                .into_iter()
                .flatten()
                .filter_map(|side| Feature::new(term, side, &z))
                .collect::<Vec<_>>()
        })
        .filter(|_| rng.random_bool(KEEP_TERM))
        .collect();
    let regression = Regression::new(features, &z);
    regression
        .selections()
        .iter()
        .filter_map(|selected| regression.expression(selected, form))
        .collect()
}

/// Returns candidates where one expression is a ratio of two sums, or the
/// square root of such a ratio. The sums have 2, 3 and 4 terms in total.
/// The columns, the terms and the use of the root are random. The
/// post-processing discards a root with a negative operand.
pub(super) fn propose(
    candidate: &Candidate,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    expressions(&batch, rng)
        .into_iter()
        .take(ctx.options.proposals_per_strategy)
        .map(|node| Offspring::normal(site.replace(candidate, node)))
        .collect()
}
