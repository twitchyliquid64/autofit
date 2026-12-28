//! The shape of a sum of waves: a polynomial of degree 2 plus terms
//! `c * m * sin(w * v + p)`, where `v` is a column, `w` is a frequency and
//! `m` is 1, a different column, its square or a product of two different
//! columns. A seasonal value, a rotation and the law of cosines have this
//! shape.
//!
//! The expression is not linear in `w`, and the fit of the constants finds
//! `w` only from a start near the solution. For a known `w`, the term
//! `c * sin(w * v + p)` is `c1 * sin(w * v) + c2 * cos(w * v)`, which is
//! linear in its constants. The shape solves one linear regression for
//! each column `v` and each frequency of a list, and takes the pair that
//! explains the most. It then moves `w` to the largest explained sum of
//! squares between the two adjacent frequencies of the list. A second wave
//! comes from the same steps with the first wave in the regression.

use std::f64::consts::TAU;

use minicas::core::ast::{Binary, Node, Unary};
use minicas::stats::{Batch, BatchTrace, FitOptions, fit_constants};

use super::regression::{Feature, RIDGE, Regression, Term, Use};
use super::sample::{Column, random_subset, real_columns, select, spaced_rows};
use crate::expr::constant;
use crate::linalg::{dot, solve_cholesky};
use crate::rng::SearchRng;

/// The largest number of columns of the regression. 3 columns give at most
/// 10 terms of the polynomial and 12 terms of each wave.
const MAX_COLUMNS: usize = 3;

/// The largest number of rows of the regression.
const MAX_ROWS: usize = 128;

/// The largest number of periods of a wave in the range of its column.
const MAX_PERIODS: usize = 8;

/// The number of frequencies of the list for each period in the range of
/// the column. The explained sum of squares has one maximum in a distance
/// of about one period in the range, so 4 frequencies find each maximum.
const STEPS_PER_PERIOD: usize = 4;

/// The smallest number of rows for each period of a wave.
const ROWS_PER_PERIOD: usize = 6;

/// The largest number of waves of an expression.
const MAX_WAVES: usize = 2;

/// The number of steps of the search for the frequency between two
/// frequencies of the list. Each step multiplies the length of the
/// interval by 0.62. The fit of the constants removes the error that
/// stays.
const REFINE_STEPS: usize = 24;

/// The number of times that the shape moves the frequency of each wave
/// after it adds a wave.
const REFINE_PASSES: usize = 3;

/// The part of the sum of squares of the targets below which the first
/// wave is exact. The shape then does not look for a second wave.
const EXACT: f64 = 1e-12;

/// The largest number of terms of an expression of the shape.
const MAX_TERMS: usize = 10;

/// The parts of the variance of the targets below which the shape removes
/// a term. Each value gives one expression.
const REMOVE_LIMITS: [f64; 2] = [1e-3, 1e-6];

/// The largest squared error of an expression that the shape returns, as
/// a part of the variance of the targets. A wave with a long period and a
/// polynomial approximate each smooth function, and such an approximation
/// takes the place of a better expression of a different shape. The limit
/// is not lower, because the loss of the correct expression is the part of
/// the variance that is noise.
const MAX_LOSS: f64 = 1e-3;

/// The largest number of iterations of the fit of the constants of an
/// expression of the shape.
const FIT_ITERATIONS: usize = 20;

/// The terms that the regression has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Terms {
    /// The polynomial has 1 and each column. A multiplier is 1 or a
    /// column.
    Linear,
    /// The polynomial also has each square and each product of two
    /// columns. A multiplier can also be a square or a product of two
    /// columns.
    Quadratic,
}

impl Terms {
    /// Returns the largest set of terms for which the regression with
    /// [`MAX_WAVES`] waves has at least 2 rows for each term, or `None` if
    /// there is no such set.
    fn for_rows(columns: usize, rows: usize) -> Option<Self> {
        [Self::Quadratic, Self::Linear].into_iter().find(|terms| {
            let polynomial = terms.count(columns);
            let multipliers = terms.count(columns.saturating_sub(1));
            2 * (polynomial + 2 * MAX_WAVES * multipliers) <= rows
        })
    }

    /// Returns the number of terms for the number of columns.
    fn count(self, columns: usize) -> usize {
        match self {
            Self::Linear => 1 + columns,
            Self::Quadratic => 1 + 2 * columns + columns * columns.saturating_sub(1) / 2,
        }
    }

    /// Returns the terms of the columns: 1, each column and, for
    /// [`Terms::Quadratic`], each square and each product of two different
    /// columns.
    fn of(self, columns: &[&Column<'_>], rows: usize) -> Vec<Term> {
        let single = columns.iter().map(|x| Term {
            node: x.variable(),
            values: x.values.clone(),
        });
        let squares = columns.iter().map(|x| Term {
            node: Binary::pow(x.variable(), Node::constant(2)).into(),
            values: x.map(|v| v * v),
        });
        let products = columns.iter().enumerate().flat_map(|(i, x)| {
            columns.iter().skip(i + 1).map(move |z| Term {
                node: x.variable() * z.variable(),
                values: x.zip(z, |a, b| a * b),
            })
        });
        let quadratic = squares.chain(products).filter(|_| self == Self::Quadratic);
        std::iter::once(Term::one(rows))
            .chain(single)
            .chain(quadratic)
            .filter(Term::is_finite)
            .collect()
    }
}

/// A wave: the position of its column and its frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wave {
    column: usize,
    frequency: f64,
}

/// The function of a term of a wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Function {
    Sine,
    Cosine,
}

/// The place of a feature of the regression in the expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// A term of the polynomial.
    Polynomial,
    /// The function of the wave at the position `wave`, times the
    /// multiplier at the position `multiplier`.
    Periodic {
        wave: usize,
        multiplier: usize,
        function: Function,
    },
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

/// The terms that a regression has at present, for the search for one more
/// wave. The search solves one regression for each frequency. With the
/// basis, such a regression has only the terms of the new wave.
struct Present {
    /// Orthogonal vectors with the norm 1 that have the same span as the
    /// terms.
    basis: Vec<Vec<f64>>,
    /// The targets minus their projection on the basis.
    residuals: Vec<f64>,
}

impl Present {
    /// Returns the basis of the terms and the residuals of the targets.
    fn new(terms: Vec<(Role, Vec<f64>)>, targets: &[f64]) -> Self {
        let basis = terms
            .into_iter()
            .fold(Vec::new(), |mut basis: Vec<Vec<f64>>, (_, values)| {
                let before = dot(&values, &values);
                basis.extend(normalised(without_basis(values, &basis), before));
                basis
            });
        let residuals = without_basis(targets.to_vec(), &basis);
        Self { basis, residuals }
    }

    /// Returns the sum of squares of the residuals that the terms of a new
    /// wave explain, or `None` if their regression has no solution.
    fn gain(&self, terms: Vec<(Role, Vec<f64>)>) -> Option<f64> {
        let new: Vec<Vec<f64>> = terms
            .into_iter()
            .filter_map(|(_, values)| {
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

/// The data of the regressions: the columns, the terms of the polynomial
/// and the multipliers of a wave of each column.
struct Data<'a> {
    columns: Vec<Column<'a>>,
    polynomial: Vec<Term>,
    /// For each column, the multipliers of a wave of this column. They do
    /// not use the column.
    multipliers: Vec<Vec<Term>>,
    targets: Vec<f64>,
}

impl<'a> Data<'a> {
    /// Returns the data for the columns and the targets, or `None` if there
    /// are too few rows.
    fn new(columns: Vec<Column<'a>>, targets: Vec<f64>) -> Option<Self> {
        let rows = targets.len();
        let terms = Terms::for_rows(columns.len(), rows)?;
        let all: Vec<&Column<'_>> = columns.iter().collect();
        let polynomial = terms.of(&all, rows);
        let multipliers = (0..columns.len())
            .map(|wave| {
                let others: Vec<&Column<'_>> = columns
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != wave)
                    .map(|(_, column)| column)
                    .collect();
                terms.of(&others, rows)
            })
            .collect();
        Some(Self {
            columns,
            polynomial,
            multipliers,
            targets,
        })
    }

    /// Returns the frequencies of the list for the column: the wave has
    /// `k / 4` periods in the range of the column, for each whole number
    /// `k` from 1. The list is empty if the column has one value only.
    fn frequencies(&self, column: usize) -> impl Iterator<Item = f64> + use<> {
        let values = &self.columns[column].values;
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let periods = MAX_PERIODS.min(values.len() / ROWS_PER_PERIOD);
        let step = TAU / ((high - low) * STEPS_PER_PERIOD as f64);
        (1..=periods * STEPS_PER_PERIOD)
            .map(move |k| k as f64 * step)
            .filter(|frequency| frequency.is_finite())
    }

    /// Returns the role and the values of each term of the wave at the
    /// position `position`: the sine and the cosine, each times each
    /// multiplier.
    fn wave_terms(&self, position: usize, wave: Wave) -> Vec<(Role, Vec<f64>)> {
        let column = &self.columns[wave.column];
        let functions = [
            (Function::Sine, column.map(|v| (wave.frequency * v).sin())),
            (Function::Cosine, column.map(|v| (wave.frequency * v).cos())),
        ];
        self.multipliers[wave.column]
            .iter()
            .enumerate()
            .flat_map(|(multiplier, term)| {
                functions.iter().map(move |(function, values)| {
                    let role = Role::Periodic {
                        wave: position,
                        multiplier,
                        function: *function,
                    };
                    let values = term.values.iter().zip(values).map(|(m, f)| m * f);
                    (role, values.collect())
                })
            })
            .collect()
    }

    /// Returns the role and the values of each term of the regression with
    /// the waves: the terms of the polynomial, then the terms of each wave.
    fn terms(&self, waves: &[Wave]) -> Vec<(Role, Vec<f64>)> {
        let polynomial = self
            .polynomial
            .iter()
            .map(|term| (Role::Polynomial, term.values.clone()));
        let periodic = waves
            .iter()
            .enumerate()
            .flat_map(|(position, wave)| self.wave_terms(position, *wave));
        polynomial.chain(periodic).collect()
    }

    /// Returns the regression of the targets on the polynomial and the
    /// terms of the waves, and the role of each feature.
    fn regression(&self, waves: &[Wave]) -> (Regression, Vec<Role>) {
        let (features, roles): (Vec<Feature>, Vec<Role>) = self
            .terms(waves)
            .into_iter()
            .filter_map(|(role, values)| {
                // The node of the feature is not used. `expression` builds
                // each term from its role.
                let term = Term {
                    node: Node::constant(1),
                    values,
                };
                Some((Feature::new(&term, Use::Alone, &[])?, role))
            })
            .unzip();
        (Regression::new(features, &self.targets), roles)
    }

    /// Returns the sum of squares of the targets that the regression with
    /// the waves explains, or `None` if the regression has no solution.
    fn explained(&self, waves: &[Wave]) -> Option<f64> {
        let (regression, roles) = self.regression(waves);
        let all: Vec<usize> = (0..roles.len()).collect();
        regression.solve(&all).map(|(_, explained)| explained)
    }

    /// Returns the distance of two adjacent frequencies of the list for the
    /// column.
    fn step(&self, column: usize) -> f64 {
        self.frequencies(column).next().unwrap_or(0.0)
    }

    /// Returns the wave with the frequency that explains the most together
    /// with the terms at present, at a distance of at most one step of the
    /// list from the frequency of the wave. The function is a
    /// golden-section search.
    fn refined(&self, present: &Present, wave: Wave) -> Wave {
        let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
        let merit = |frequency: f64| {
            let terms = self.wave_terms(0, Wave { frequency, ..wave });
            present.gain(terms).unwrap_or(f64::NEG_INFINITY)
        };
        let step = self.step(wave.column);
        let (low, high) = (0..REFINE_STEPS).fold(
            (wave.frequency - step, wave.frequency + step),
            |(low, high), _| {
                let width = ratio * (high - low);
                let (left, right) = (high - width, low + width);
                if merit(left) > merit(right) {
                    (low, right)
                } else {
                    (left, high)
                }
            },
        );
        Wave {
            frequency: (low + high) / 2.0,
            ..wave
        }
    }

    /// Returns the waves with one more wave: the wave of the list of each
    /// column that explains the most together with `waves`. Returns `None`
    /// if no wave has a regression with a solution.
    ///
    /// The frequency of a wave has an error if the regression does not
    /// have each wave of the targets. The function then moves the
    /// frequency of each wave [`REFINE_PASSES`] times, with the other
    /// waves in the regression.
    fn with_next_wave(&self, waves: &[Wave]) -> Option<Vec<Wave>> {
        let present = Present::new(self.terms(waves), &self.targets);
        let next = (0..self.columns.len())
            .flat_map(|column| {
                self.frequencies(column)
                    .map(move |frequency| Wave { column, frequency })
            })
            .filter_map(|wave| Some((wave, present.gain(self.wave_terms(0, wave))?)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(wave, _)| self.refined(&present, wave))?;
        let all: Vec<Wave> = waves.iter().copied().chain([next]).collect();
        if waves.is_empty() {
            return Some(all);
        }
        let count = all.len();
        let positions = (0..REFINE_PASSES).flat_map(|_| 0..count);
        Some(positions.fold(all, |mut all, position| {
            let others: Vec<Wave> = all
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != position)
                .map(|(_, wave)| *wave)
                .collect();
            let present = Present::new(self.terms(&others), &self.targets);
            all[position] = self.refined(&present, all[position]);
            all
        }))
    }

    /// Returns the expression of the selected features of the regression
    /// with the waves, or `None` if a constant is not finite. A sine and a
    /// cosine with the same wave and the same multiplier become one sine
    /// with a phase.
    fn expression(
        &self,
        waves: &[Wave],
        regression: &Regression,
        roles: &[Role],
        selected: &[usize],
    ) -> Option<Node> {
        let constants = regression.constants(selected)?;
        let terms: Vec<(Role, f64)> = selected.iter().map(|&i| roles[i]).zip(constants).collect();
        // The features of the polynomial are the first features, in the
        // order of the terms. `Feature::new` removes no term of the
        // polynomial that has a value, so the position of the role is the
        // position of the term.
        let polynomial = selected
            .iter()
            .zip(&terms)
            .filter(|(_, (role, _))| *role == Role::Polynomial)
            .filter_map(|(&i, (_, c))| Some(scaled(*c, &self.polynomial.get(i)?.node)));
        let constant_of = |wave: usize, multiplier: usize, function: Function| {
            let role = Role::Periodic {
                wave,
                multiplier,
                function,
            };
            terms.iter().find(|(r, _)| *r == role).map(|(_, c)| *c)
        };
        let periodic = waves.iter().enumerate().flat_map(|(position, wave)| {
            let operand = constant(wave.frequency) * self.columns[wave.column].variable();
            self.multipliers[wave.column].iter().enumerate().filter_map(
                move |(multiplier, term)| {
                    let sine = constant_of(position, multiplier, Function::Sine);
                    let cosine = constant_of(position, multiplier, Function::Cosine);
                    let (amplitude, function): (f64, Node) = match (sine, cosine) {
                        // `s * sin(u) + c * cos(u)` is `a * sin(u + p)`
                        // with `s = a * cos(p)` and `c = a * sin(p)`.
                        (Some(s), Some(c)) => (
                            s.hypot(c),
                            Unary::sin(operand.clone() + constant(c.atan2(s))).into(),
                        ),
                        (Some(s), None) => (s, Unary::sin(operand.clone()).into()),
                        (None, Some(c)) => (c, Unary::cos(operand.clone()).into()),
                        (None, None) => return None,
                    };
                    Some(scaled(amplitude, &term.node) * function)
                },
            )
        });
        let is_finite = terms.iter().all(|(_, c)| c.is_finite())
            && waves.iter().all(|wave| wave.frequency.is_finite());
        polynomial
            .chain(periodic)
            .reduce(|sum, term| sum + term)
            .filter(|_| is_finite)
    }
}

/// Returns `c * node`, or the constant `c` if the node is the constant 1.
fn scaled(c: f64, node: &Node) -> Node {
    if node.as_const().is_some() {
        constant(c)
    } else {
        constant(c) * node.clone()
    }
}

/// Returns the expression with its constants fitted to the targets of the
/// batch. If the fit fails, the result is the expression.
///
/// The search for a frequency does not have the later waves in its
/// regression, so the frequency has a small error. The fit removes it.
fn fitted(node: Node, batch: &Batch) -> Node {
    let options = FitOptions {
        max_iterations: FIT_ITERATIONS,
        ..FitOptions::default()
    };
    match fit_constants(&BatchTrace::collect(&node, batch), &options) {
        Ok(report) if report.final_loss <= report.initial_loss => report.expr,
        _ => node,
    }
}

/// Returns sums of waves that approximate the targets: for each number of
/// waves up to [`MAX_WAVES`], one for each value of [`REMOVE_LIMITS`]. Each
/// expression has a sine or a cosine, at most [`MAX_TERMS`] terms, and a
/// squared error of at most [`MAX_LOSS`].
pub(super) fn expressions(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = spaced_rows(batch.sample_count(), MAX_ROWS).collect();
    let columns = random_subset(
        real_columns(batch, |values| select(values, &rows)),
        MAX_COLUMNS,
        rng,
    );
    let Some(data) = Data::new(columns, select(targets, &rows)) else {
        return Vec::new();
    };
    let total: f64 = data.targets.iter().map(|y| y * y).sum();
    let mean = data.targets.iter().sum::<f64>() / data.targets.len().max(1) as f64;
    let variance: f64 = data.targets.iter().map(|y| (y - mean).powi(2)).sum();
    // Each list of waves has one more wave than the list before it. The
    // lists end when the waves explain the targets.
    let lists = std::iter::successors(Some(Vec::<Wave>::new()), |waves| {
        let exact = !waves.is_empty()
            && data
                .explained(waves)
                .is_some_and(|explained| total - explained <= EXACT * total);
        (waves.len() < MAX_WAVES && !exact)
            .then(|| data.with_next_wave(waves))
            .flatten()
    })
    .skip(1);
    lists
        .flat_map(|waves| {
            let (regression, roles) = data.regression(&waves);
            let selections = REMOVE_LIMITS
                .iter()
                .filter_map(|limit| regression.reduced(limit * variance))
                .filter(|selected| selected.len() <= MAX_TERMS)
                .filter(|selected| selected.iter().any(|i| roles[*i] != Role::Polynomial))
                .filter(|selected| {
                    regression
                        .solve(selected)
                        .is_some_and(|(_, explained)| total - explained <= MAX_LOSS * variance)
                })
                .fold(Vec::new(), |mut different: Vec<Vec<usize>>, selected| {
                    if !different.contains(&selected) {
                        different.push(selected);
                    }
                    different
                });
            selections
                .iter()
                .filter_map(|selected| data.expression(&waves, &regression, &roles, selected))
                .map(|node| fitted(node, batch))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::values;
    use rand::{RngExt, SeedableRng};

    /// Returns a batch of `rows` random rows with the columns `a` and `b`
    /// in `[0, 6)` and the target `f(a, b)`.
    fn batch(rows: usize, f: impl Fn(f64, f64) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let lines: String = (0..rows)
            .map(|_| {
                let (a, b) = (rng.random_range(0.0..6.0), rng.random_range(0.0..6.0));
                format!("{a},{b},{}\n", f(a, b))
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("a,b,y\n{lines}");
        read_csv(text.as_bytes(), &options)
            .unwrap()
            .batch_for(Some(0), &[])
            .unwrap()
    }

    /// Returns the smallest mean squared error of the expressions of the
    /// shape over the batch.
    fn best_error(batch: &Batch) -> f64 {
        let targets = batch.targets().unwrap();
        expressions(batch, &mut SearchRng::seed_from_u64(2))
            .iter()
            .filter_map(|node| {
                values(node, batch)
                    .into_iter()
                    .zip(targets)
                    .try_fold(0.0, |sum, (v, y)| Some(sum + (v? - y).powi(2)))
            })
            .map(|sum| sum / targets.len() as f64)
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn finds_a_wave_with_a_phase() {
        let batch = batch(100, |a, _| 2.0 * (1.5 * a + 0.5).sin());
        assert!(best_error(&batch) < 1e-12);
    }

    #[test]
    fn finds_a_wave_with_a_short_period() {
        let batch = batch(200, |a, _| (5.0 * a).cos());
        assert!(best_error(&batch) < 1e-12);
    }

    #[test]
    fn finds_a_wave_on_a_line() {
        let batch = batch(100, |a, b| 0.3 * b + 2.0 * (1.5 * b).sin() + a);
        assert!(best_error(&batch) < 1e-12);
    }

    #[test]
    fn finds_a_sum_of_two_waves() {
        let batch = batch(200, |a, _| a.sin() + 0.5 * (3.0 * a).cos());
        assert!(best_error(&batch) < 1e-12);
    }

    #[test]
    fn finds_a_wave_with_a_column_as_its_amplitude() {
        let batch = batch(200, |a, b| a * a * (2.0 * b).sin() / 10.0);
        assert!(best_error(&batch) < 1e-12);
    }

    #[test]
    fn a_sine_and_a_cosine_of_the_same_wave_become_one_sine() {
        let batch = batch(100, |a, _| 2.0 * (1.5 * a + 0.5).sin());
        let found = expressions(&batch, &mut SearchRng::seed_from_u64(2));
        let text = found.first().expect("the shape finds the wave").to_string();
        assert_eq!(text.matches("sin").count(), 1, "{text}");
        assert_eq!(text.matches("cos").count(), 0, "{text}");
    }

    #[test]
    fn returns_no_expression_for_too_few_rows() {
        let batch = batch(12, |a, _| a.sin());
        assert!(expressions(&batch, &mut SearchRng::seed_from_u64(2)).is_empty());
    }

    #[test]
    fn each_expression_has_a_sine_or_a_cosine() {
        let batch = batch(100, |a, b| a * b + 1.0);
        expressions(&batch, &mut SearchRng::seed_from_u64(2))
            .iter()
            .map(Node::to_string)
            .for_each(|text| assert!(text.contains("sin") || text.contains("cos"), "{text}"));
    }
}
