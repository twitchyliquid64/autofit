//! Linear regression on a list of terms, with a selection of the terms. The
//! strategies that build an expression from the data use it.

use std::collections::BTreeSet;

use minicas::core::ast::{Binary, Node};

use super::sample::Column;
use crate::expr::constant;
use crate::linalg::{dot, inverse_cholesky, solve_cholesky};

/// The number of terms after the forward selection.
const FORWARD_TERMS: usize = 6;

/// The number of selections of each size that the forward selection keeps.
/// With one selection, the first features are often terms that only
/// approximate the targets, and the exact terms do not enter.
const BEAM: usize = 3;

/// The smallest and the largest number of terms of a proposal.
const MIN_TERMS: usize = 2;
const MAX_TERMS: usize = 4;

/// A small term on the diagonal of the normal equations. The columns have
/// the norm 1. It keeps the matrix positive definite if two terms are
/// almost equal.
pub(super) const RIDGE: f64 = 1e-13;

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

    /// Returns true if each value of the term is finite.
    pub(super) fn is_finite(&self) -> bool {
        self.values.iter().all(|v| v.is_finite())
    }
}

/// Returns the terms of the columns: 1, each `x`, `x^2` and `1 / x`, and
/// each `x * z` and `x / z`. A term with a value that is not finite is not
/// in the list.
pub(super) fn terms(columns: &[Column<'_>], rows: usize) -> Vec<Term> {
    let single = columns.iter().flat_map(|x| {
        [
            Term {
                node: x.variable(),
                values: x.values.clone(),
            },
            Term {
                node: Binary::pow(x.variable(), Node::constant(2)).into(),
                values: x.map(|v| v * v),
            },
            Term {
                node: Binary::div(Node::constant(1), x.variable()).into(),
                values: x.map(|v| 1.0 / v),
            },
        ]
    });
    let pairs = columns.iter().enumerate().flat_map(|(i, x)| {
        columns
            .iter()
            .enumerate()
            .filter(move |(j, _)| *j != i)
            .flat_map(move |(j, z)| {
                let product = (i < j).then(|| Term {
                    node: x.variable() * z.variable(),
                    values: x.zip(z, |a, b| a * b),
                });
                let quotient = Term {
                    node: Binary::div(x.variable(), z.variable()).into(),
                    values: x.zip(z, |a, b| a / b),
                };
                product.into_iter().chain([quotient])
            })
    });
    std::iter::once(Term::one(rows))
        .chain(single)
        .chain(pairs)
        .filter(Term::is_finite)
        .collect()
}

/// Returns the roots of the columns with only positive values: each
/// `root(x, 2)` and `root(x, 3)`, and each `root(x * z, 2)`.
pub(super) fn roots(columns: &[Column<'_>]) -> Vec<Term> {
    let positive: Vec<&Column<'_>> = columns.iter().filter(|x| x.is_positive()).collect();
    let single = positive.iter().flat_map(|x| {
        [(2, f64::sqrt as fn(f64) -> f64), (3, f64::cbrt)].map(|(index, root)| Term {
            node: Binary::root(x.variable(), Node::constant(index)).into(),
            values: x.map(root),
        })
    });
    let pairs = positive.iter().enumerate().flat_map(|(i, x)| {
        positive.iter().skip(i + 1).map(move |z| Term {
            node: Binary::root(x.variable() * z.variable(), Node::constant(2)).into(),
            values: x.zip(z, |a, b| (a * b).sqrt()),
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

/// How a regression compares two selections of its features.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Criterion<'a> {
    /// The selection that explains more of the sum of squares of `z` is
    /// better.
    Explained,
    /// The regression is `z * l = p - z * q` for the ratio `p / (l + q)`,
    /// where `l` is the leading term of the divisor. The selection whose
    /// ratio has the smaller squared error from `z` is better.
    ///
    /// A selection can explain almost all of `z * l` with terms of `q`
    /// whose sum is near `-l`, and almost no `p`. Its ratio is far from
    /// `z`, so this criterion rejects it.
    RatioError {
        /// The values of `z`.
        z: &'a [f64],
    },
}

/// The regression of `z` on the features.
pub(super) struct Regression {
    features: Vec<Feature>,
    z: Vec<f64>,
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
            z: z.to_vec(),
            gram,
            moments,
        }
    }

    /// Returns the constants of the selected features and the part of the
    /// sum of squares of `z` that they explain.
    pub(super) fn solve(&self, selected: &[usize]) -> Option<(Vec<f64>, f64)> {
        let right: Vec<f64> = selected.iter().map(|&i| self.moments[i]).collect();
        let solution = solve_cholesky(&self.matrix(selected), &right)?;
        let explained = dot(&solution, &right);
        explained.is_finite().then_some((solution, explained))
    }

    /// Returns the sum of the selected features with this use, each times
    /// its constant, for each row.
    fn part(&self, selected: &[usize], solution: &[f64], kind: Use) -> Vec<f64> {
        selected
            .iter()
            .zip(solution)
            .map(|(&i, c)| (&self.features[i], c))
            .filter(|(feature, _)| feature.kind == kind)
            .fold(vec![0.0; self.z.len()], |mut sum, (feature, c)| {
                sum.iter_mut()
                    .zip(&feature.column)
                    .for_each(|(sum, value)| *sum += c * value);
                sum
            })
    }

    /// Returns the squared error of the ratio `p / (l + q)` of the
    /// selection from `z`, or `None` if the regression has no solution or
    /// the error is not finite. The target of the regression is `z * l`.
    ///
    /// The features with the use `Multiplied` give `m = -z * q`, so the
    /// ratio is `p * z / (z * l - m)`. A row with `z = 0` gives no value of
    /// `q`, and the function uses `p` for it.
    fn ratio_error(&self, selected: &[usize], z: &[f64]) -> Option<f64> {
        let (solution, _) = self.solve(selected)?;
        let p = self.part(selected, &solution, Use::Alone);
        let m = self.part(selected, &solution, Use::Multiplied);
        let error: f64 = z
            .iter()
            .zip(&self.z)
            .zip(p.iter().zip(&m))
            .map(|((z, target), (p, m))| {
                let ratio = if *z == 0.0 { *p } else { p * z / (target - m) };
                (z - ratio).powi(2)
            })
            .sum();
        error.is_finite().then_some(error)
    }

    /// Returns the merit of the selection for the criterion, or `None` if
    /// the regression has no solution. A larger merit is better.
    fn merit(&self, selected: &[usize], criterion: Criterion<'_>) -> Option<f64> {
        match criterion {
            Criterion::Explained => self.solve(selected).map(|(_, explained)| explained),
            Criterion::RatioError { z } => self.ratio_error(selected, z).map(|error| -error),
        }
    }

    /// Returns the best selection of the list for the criterion.
    fn best(
        &self,
        selections: impl Iterator<Item = Vec<usize>>,
        criterion: Criterion<'_>,
    ) -> Option<Vec<usize>> {
        selections
            .filter_map(|s| self.merit(&s, criterion).map(|merit| (s, merit)))
            .reduce(|best, s| if s.1 > best.1 { s } else { best })
            .map(|(selection, _)| selection)
    }

    /// Returns the [`BEAM`] best selections for the criterion, of the
    /// selections of `beam` with one more feature. The best selection is
    /// first. The features of each selection are in ascending order.
    fn grown(&self, beam: &[Vec<usize>], criterion: Criterion<'_>) -> Vec<Vec<usize>> {
        let candidates: BTreeSet<Vec<usize>> = beam
            .iter()
            .flat_map(|selected| {
                (0..self.features.len())
                    .filter(|i| !selected.contains(i))
                    .map(|i| {
                        let mut larger: Vec<usize> = selected.iter().copied().chain([i]).collect();
                        larger.sort_unstable();
                        larger
                    })
            })
            .collect();
        let mut solved: Vec<(Vec<usize>, f64)> = candidates
            .into_iter()
            .filter_map(|s| self.merit(&s, criterion).map(|merit| (s, merit)))
            .collect();
        solved.sort_by(|a, b| b.1.total_cmp(&a.1));
        solved
            .into_iter()
            .take(BEAM)
            .map(|(selection, _)| selection)
            .collect()
    }

    /// Returns selections with 4, 3 and 2 features. The function adds
    /// features until there are 6, and keeps the [`BEAM`] best selections
    /// of each size. From each selection with 6 features, it removes the
    /// worst feature until there are 2. The selections from the best
    /// selection with 6 features are first. The criterion compares the
    /// selections.
    pub(super) fn selections(&self, criterion: Criterion<'_>) -> Vec<Vec<usize>> {
        let forward =
            (0..FORWARD_TERMS).fold(vec![Vec::new()], |beam, _| self.grown(&beam, criterion));
        let all = forward.into_iter().flat_map(|largest| {
            std::iter::successors(Some(largest), |selected| {
                (selected.len() > MIN_TERMS)
                    .then(|| {
                        self.best(
                            selected
                                .iter()
                                .map(|out| selected.iter().copied().filter(|i| i != out).collect()),
                            criterion,
                        )
                    })
                    .flatten()
            })
            .filter(|selected| selected.len() <= MAX_TERMS)
        });
        // Two selections with 6 features can give the same smaller
        // selection.
        let mut seen = BTreeSet::new();
        all.filter(|selected| seen.insert(selected.clone()))
            .collect()
    }

    /// Returns all features, without those that explain little. The
    /// function removes the feature that explains the least, until each
    /// removal decreases the explained sum of squares by more than `limit`.
    ///
    /// The removal of feature `j` decreases the explained sum of squares by
    /// `c[j]^2 / inverse[j][j]`, where `c` is the solution and `inverse` is
    /// the inverse of the matrix of the selected features. One inverse
    /// gives the decrease for each feature, so the function does not solve
    /// the regression without each feature.
    pub(super) fn reduced(&self, limit: f64) -> Option<Vec<usize>> {
        let all: Vec<usize> = (0..self.features.len()).collect();
        // Returns the decrease for the feature that explains the least, and
        // its position in `selected`.
        let least = |selected: &[usize]| -> Option<(usize, f64)> {
            let inverse = inverse_cholesky(&self.matrix(selected))?;
            let right: Vec<f64> = selected.iter().map(|&i| self.moments[i]).collect();
            inverse
                .iter()
                .enumerate()
                .map(|(j, row)| (j, dot(row, &right).powi(2) / row[j]))
                .reduce(|least, d| if d.1 < least.1 { d } else { least })
        };
        // The matrix of all features must be positive definite.
        inverse_cholesky(&self.matrix(&all))?;
        Some(
            std::iter::successors(Some(all), |selected| {
                let (position, decrease) = least(selected)?;
                (decrease <= limit).then(|| {
                    selected
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != position)
                        .map(|(_, i)| *i)
                        .collect()
                })
            })
            .last()
            .expect("the first selection is all features"),
        )
    }

    /// Returns all features, without those that explain little. A feature
    /// explains little if its removal decreases the explained sum of
    /// squares by at most `limit`. Each step removes the half of such
    /// features that explain the least, until no feature explains little.
    ///
    /// A step removes many features with one inverse, so the function is
    /// fast for many features. It does not remove each such feature in one
    /// step: if two features are almost equal, each one explains little
    /// while the other is present. [`Self::reduced`] removes one feature in
    /// each step, which is more exact and slower.
    pub(super) fn pruned(&self, limit: f64) -> Option<Vec<usize>> {
        let all: Vec<usize> = (0..self.features.len()).collect();
        // The matrix of all features must be positive definite.
        inverse_cholesky(&self.matrix(&all))?;
        std::iter::successors(Some(all), |selected| {
            let inverse = inverse_cholesky(&self.matrix(selected))?;
            let right: Vec<f64> = selected.iter().map(|&i| self.moments[i]).collect();
            // The decrease for each feature that explains little, and its
            // position in `selected`.
            let mut little: Vec<(usize, f64)> = inverse
                .iter()
                .enumerate()
                .map(|(j, row)| (j, dot(row, &right).powi(2) / row[j]))
                .filter(|(_, decrease)| *decrease <= limit)
                .collect();
            little.sort_by(|a, b| a.1.total_cmp(&b.1));
            let removed: BTreeSet<usize> = little
                .iter()
                .take(little.len().div_ceil(2))
                .map(|(j, _)| *j)
                .collect();
            (!removed.is_empty()).then(|| {
                selected
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| !removed.contains(j))
                    .map(|(_, i)| *i)
                    .collect()
            })
        })
        .last()
    }

    /// Returns the matrix of the regression with the selected features, with
    /// the ridge on the diagonal.
    fn matrix(&self, selected: &[usize]) -> Vec<Vec<f64>> {
        selected
            .iter()
            .map(|&i| {
                selected
                    .iter()
                    .map(|&j| self.gram[i][j] + if i == j { RIDGE } else { 0.0 })
                    .collect()
            })
            .collect()
    }

    /// Returns the constant of the term of each selected feature, or `None`
    /// if the regression has no solution.
    pub(super) fn constants(&self, selected: &[usize]) -> Option<Vec<f64>> {
        let (solution, _) = self.solve(selected)?;
        Some(
            selected
                .iter()
                .zip(solution)
                .map(|(&i, c)| c / self.features[i].norm)
                .collect(),
        )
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

/// The smallest part of the sum of squares of a term that is not in the
/// span of the terms before it. A term with a smaller part is not in a
/// regression.
const MIN_NEW_PART: f64 = 1e-9;

/// Returns the values minus their projection on each vector of the basis.
/// The vectors of the basis are orthogonal and have the norm 1.
fn without_basis(mut values: Vec<f64>, basis: &[Vec<f64>]) -> Vec<f64> {
    basis.iter().for_each(|q| {
        let product = dot(q, &values);
        values
            .iter_mut()
            .zip(q)
            .for_each(|(v, q)| *v -= product * q);
    });
    values
}

/// Returns the values divided by their norm, or `None` if the square of
/// the norm is less than [`MIN_NEW_PART`] of `before`, the sum of squares
/// of the term before the projection.
fn normalised(values: Vec<f64>, before: f64) -> Option<Vec<f64>> {
    let squares = dot(&values, &values);
    (squares.is_finite() && squares > MIN_NEW_PART * before).then(|| {
        let norm = squares.sqrt();
        values.into_iter().map(|v| v / norm).collect()
    })
}

/// The terms that a regression has at present, for a search that adds
/// terms. The search of the waves solves one regression for each
/// frequency. With the basis, such a regression has only the new terms.
pub(super) struct Present {
    /// Orthogonal vectors with the norm 1 that have the same span as the
    /// terms.
    basis: Vec<Vec<f64>>,
    /// The targets minus their projection on the basis.
    residuals: Vec<f64>,
}

impl Present {
    /// Returns the basis of the terms and the residuals of the targets.
    pub(super) fn new(terms: impl IntoIterator<Item = Vec<f64>>, targets: &[f64]) -> Self {
        let basis = terms
            .into_iter()
            .fold(Vec::new(), |mut basis: Vec<Vec<f64>>, values| {
                let before = dot(&values, &values);
                basis.extend(normalised(without_basis(values, &basis), before));
                basis
            });
        let residuals = without_basis(targets.to_vec(), &basis);
        Self { basis, residuals }
    }

    /// Returns the residuals: the targets minus their projection on the
    /// terms.
    pub(super) fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Returns the sum of squares of the residuals that the new terms
    /// explain, or `None` if their regression has no solution.
    pub(super) fn gain(&self, terms: impl IntoIterator<Item = Vec<f64>>) -> Option<f64> {
        let new: Vec<Vec<f64>> = terms
            .into_iter()
            .filter_map(|values| {
                let before = dot(&values, &values);
                normalised(without_basis(values, &self.basis), before)
            })
            .collect();
        let matrix: Vec<Vec<f64>> = new
            .iter()
            .enumerate()
            .map(|(i, a)| {
                new.iter()
                    .enumerate()
                    .map(|(j, b)| dot(a, b) + if i == j { RIDGE } else { 0.0 })
                    .collect()
            })
            .collect();
        let right: Vec<f64> = new.iter().map(|a| dot(a, &self.residuals)).collect();
        let solution = solve_cholesky(&matrix, &right)?;
        let gain = dot(&solution, &right);
        gain.is_finite().then_some(gain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the term with the name and the values.
    fn term(name: &str, values: Vec<f64>) -> Term {
        Term {
            node: Node::var(name),
            values,
        }
    }

    /// Returns a regression of `2 a - 3 b + c / 1000` on `a`, `b`, `c` and
    /// `d`, where `d` has no part in the targets.
    fn regression() -> Regression {
        let rows: Vec<f64> = (0..40).map(f64::from).collect();
        let a: Vec<f64> = rows.iter().map(|r| (r * 0.7).sin()).collect();
        let b: Vec<f64> = rows.iter().map(|r| (r * 1.3).cos()).collect();
        let c: Vec<f64> = rows.iter().map(|r| (r * 0.4).sin() * 2.0).collect();
        let d: Vec<f64> = rows.iter().map(|r| (r * 2.1).cos() + 0.5).collect();
        let targets: Vec<f64> = (0..rows.len())
            .map(|i| 2.0 * a[i] - 3.0 * b[i] + c[i] / 1000.0)
            .collect();
        let features = [("a", a), ("b", b), ("c", c), ("d", d)]
            .into_iter()
            .filter_map(|(name, values)| Feature::new(&term(name, values), Use::Alone, &[]))
            .collect();
        Regression::new(features, &targets)
    }

    #[test]
    fn reduced_removes_the_features_that_explain_less_than_the_limit() {
        assert_eq!(regression().reduced(1e-3), Some(vec![0, 1]));
    }

    #[test]
    fn reduced_keeps_a_small_feature_above_the_limit() {
        assert_eq!(regression().reduced(1e-12), Some(vec![0, 1, 2]));
    }

    #[test]
    fn pruned_removes_each_feature_that_explains_little() {
        assert_eq!(regression().pruned(1e-3), Some(vec![0, 1]));
        assert_eq!(regression().pruned(1e-12), Some(vec![0, 1, 2]));
    }

    #[test]
    fn reduced_gives_the_selection_of_the_removal_by_solves() {
        let regression = regression();
        // The removal by solves: remove the feature whose removal leaves
        // the largest explained sum of squares.
        let by_solves = |limit: f64| {
            let all: Vec<usize> = (0..4).collect();
            let (_, explained) = regression.solve(&all).unwrap();
            std::iter::successors(Some((all, explained)), |(selected, explained)| {
                let next = regression.best(
                    selected
                        .iter()
                        .map(|out| selected.iter().copied().filter(|i| i != out).collect()),
                    Criterion::Explained,
                )?;
                let (_, left) = regression.solve(&next)?;
                (explained - left <= limit).then_some((next, left))
            })
            .last()
            .map(|(selected, _)| selected)
        };
        [1e-12, 1e-3, 10.0, 1e6]
            .into_iter()
            .for_each(|limit| assert_eq!(regression.reduced(limit), by_solves(limit), "{limit}"));
    }
}
