//! Linear regression on a list of terms, with a selection of the terms. The
//! strategies that build an expression from the data use it.

use minicas::core::ast::{Binary, Node};
use minicas::stats::Batch;

use crate::evaluate::values;
use crate::joint_fit::solve_cholesky;
use crate::mutate::constant;

/// The number of terms after the forward selection.
const FORWARD_TERMS: usize = 6;

/// The smallest and the largest number of terms of a proposal.
const MIN_TERMS: usize = 2;
const MAX_TERMS: usize = 4;

/// A small term on the diagonal of the normal equations. The columns have
/// the norm 1. It keeps the matrix positive definite if two terms are
/// almost equal.
const RIDGE: f64 = 1e-13;

/// A term of a sum, without its constant.
#[derive(Clone)]
pub(super) struct Term {
    pub(super) node: Node,
    pub(super) values: Vec<f64>,
}

impl Term {
    /// Returns the term 1.
    pub(super) fn one(rows: usize) -> Self {
        Self {
            node: Node::constant(1),
            values: vec![1.0; rows],
        }
    }
}

/// Returns the terms of the columns: 1, each `x`, `x^2` and `1 / x`, and
/// each `x * z` and `x / z`. A term with a value that is not finite is not
/// in the list.
pub(super) fn terms(columns: &[(&str, Vec<f64>)], rows: usize) -> Vec<Term> {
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
    std::iter::once(Term::one(rows))
        .chain(single)
        .chain(pairs)
        .filter(|term| term.values.iter().all(|v| v.is_finite()))
        .collect()
}

/// Returns the roots of the columns with only positive values: each
/// `root(x, 2)` and `root(x, 3)`, and each `root(x * z, 2)`.
pub(super) fn roots(columns: &[(&str, Vec<f64>)]) -> Vec<Term> {
    let positive: Vec<&(&str, Vec<f64>)> = columns
        .iter()
        .filter(|(_, x)| x.iter().all(|v| *v > 0.0))
        .collect();
    let single = positive.iter().flat_map(|(name, x)| {
        [(2, f64::sqrt as fn(f64) -> f64), (3, f64::cbrt)].map(|(index, root)| Term {
            node: Binary::root(Node::var(*name), Node::constant(index)).into(),
            values: x.iter().map(|v| root(*v)).collect(),
        })
    });
    let pairs = positive.iter().enumerate().flat_map(|(i, (name, x))| {
        positive.iter().skip(i + 1).map(move |(other, z)| {
            let product: Node = Binary::mul(Node::var(*name), Node::var(*other)).into();
            Term {
                node: Binary::root(product, Node::constant(2)).into(),
                values: x.iter().zip(z).map(|(a, b)| (a * b).sqrt()).collect(),
            }
        })
    });
    single.chain(pairs).collect()
}

/// How a regression uses a term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Use {
    /// The column is the term. For a ratio, the term is in the numerator.
    Alone,
    /// The column is the term times the multiplier of the regression. For a
    /// ratio, the multiplier is `-z` and the term is in the denominator. For
    /// a sum plus a root, the multiplier is `y` and the term is in the sum.
    Multiplied,
}

/// A column of the regression: a term, its use, and the norm of the column
/// before the division by the norm.
pub(super) struct Feature {
    term: Node,
    kind: Use,
    norm: f64,
    column: Vec<f64>,
}

impl Feature {
    /// Returns the feature, or `None` if the column is zero or not finite.
    pub(super) fn new(term: &Term, kind: Use, multiplier: &[f64]) -> Option<Self> {
        let column: Vec<f64> = match kind {
            Use::Alone => term.values.clone(),
            Use::Multiplied => term
                .values
                .iter()
                .zip(multiplier)
                .map(|(t, m)| t * m)
                .collect(),
        };
        let norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        (norm > 0.0 && norm.is_finite()).then(|| Self {
            term: term.node.clone(),
            kind,
            norm,
            column: column.iter().map(|v| v / norm).collect(),
        })
    }
}

impl Feature {
    /// Returns the norm of the column before the division by the norm.
    pub(super) fn norm(&self) -> f64 {
        self.norm
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The regression of `z` on the features.
pub(super) struct Regression {
    features: Vec<Feature>,
    /// The products of each pair of columns.
    gram: Vec<Vec<f64>>,
    /// The product of each column with `z`.
    moments: Vec<f64>,
}

impl Regression {
    pub(super) fn new(features: Vec<Feature>, z: &[f64]) -> Self {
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
    pub(super) fn solve(&self, selected: &[usize]) -> Option<(Vec<f64>, f64)> {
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
    pub(super) fn best(&self, selections: impl Iterator<Item = Vec<usize>>) -> Option<Vec<usize>> {
        selections
            .filter_map(|s| self.solve(&s).map(|(_, explained)| (s, explained)))
            .reduce(|best, s| if s.1 > best.1 { s } else { best })
            .map(|(selection, _)| selection)
    }

    /// Returns selections with 4, 3 and 2 features. The function adds the
    /// best feature until there are 6, then removes the worst feature
    /// until there are 2.
    pub(super) fn selections(&self) -> Vec<Vec<usize>> {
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

    /// Returns all features, without those that explain little. The
    /// function removes the feature that explains the least, until each
    /// removal decreases the explained sum of squares by more than `limit`.
    pub(super) fn reduced(&self, limit: f64) -> Option<Vec<usize>> {
        let all: Vec<usize> = (0..self.features.len()).collect();
        let (_, explained) = self.solve(&all)?;
        std::iter::successors(Some((all, explained)), |(selected, explained)| {
            let next = self.best(
                selected
                    .iter()
                    .map(|out| selected.iter().copied().filter(|i| i != out).collect()),
            )?;
            let (_, left) = self.solve(&next)?;
            (explained - left <= limit).then_some((next, left))
        })
        .last()
        .map(|(selected, ..)| selected)
    }

    /// Returns the sum of the terms with their constants, for the terms with
    /// this use. Each constant is multiplied by `scale`. Returns `None` if
    /// there is no such term or if a constant is not finite.
    pub(super) fn sum(&self, selected: &[usize], kind: Use, scale: f64) -> Option<Node> {
        let (solution, _) = self.solve(selected)?;
        selected
            .iter()
            .zip(solution)
            .map(|(&i, c)| (&self.features[i], scale * c / self.features[i].norm))
            .filter(|(feature, _)| feature.kind == kind)
            .map(|(feature, c)| {
                c.is_finite().then(|| {
                    if feature.term.as_const().is_some() {
                        constant(c)
                    } else {
                        constant(c) * feature.term.clone()
                    }
                })
            })
            .reduce(|sum, term| Some(sum? + term?))?
    }
}

/// Returns the value of the expression for each row, or `None` if a row has
/// no real value.
pub(super) fn all_values(node: &Node, batch: &Batch) -> Option<Vec<f64>> {
    values(node, batch).into_iter().collect()
}
