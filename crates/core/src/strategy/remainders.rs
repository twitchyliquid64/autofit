//! The shape of a sum with remainders: a polynomial of degree 2 plus terms
//! of `u = rem(v + o, p)`, where `v` is a column, `p` is a constant
//! divisor and `o` is an offset. The terms are `u`, `u^2`, `|u - p / 2|`
//! and `u * w` for a different column `w`. A sawtooth, a triangle wave,
//! the hour of a day and a value without its part after the decimal point
//! have this shape. The shape also has the terms `rem(v, w)` and
//! `rem(v, w) / w`, where the divisor is a column.
//!
//! The loss is not continuous in `p`, so the fit of the constants does not
//! find it. The shape finds `p` from the order of the rows. With the
//! correct `p`, two rows with almost the same `rem(v, p)` have almost the
//! same target. The shape sorts the rows by `rem(v, p)` for each `p` of a
//! list and adds the squares of the differences of the targets of
//! adjacent rows. The sum is small only for the correct `p` and for its
//! multiples. The targets have one step where `u` returns to 0. The
//! largest difference of two adjacent rows is at this step, and its
//! position gives `o`.

use minicas::core::ast::{Binary, Node, Unary};
use minicas::stats::Batch;

use super::regression::{Feature, Present, Regression, Term, Use};
use super::sample::{Column, random_subset, real_columns, select, spaced_rows};
use super::waves::fitted;
use crate::expr::constant;
use crate::rng::SearchRng;

/// The largest number of columns of the regression.
const MAX_COLUMNS: usize = 3;

/// The largest number of rows of the regression.
const MAX_ROWS: usize = 256;

/// The largest number of periods of a remainder in the range of its
/// column.
const MAX_PERIODS: usize = 32;

/// The smallest number of periods in the range of the column. With fewer
/// periods, the rows do not show that the targets repeat.
const MIN_PERIODS: f64 = 1.5;

/// The number of divisors of the list for each period in the range of the
/// column.
const STEPS_PER_PERIOD: usize = 4;

/// The smallest number of rows for each period.
const ROWS_PER_PERIOD: usize = 6;

/// The number of divisors near a divisor that one step of the search for
/// the best divisor looks at.
const REFINE_POINTS: usize = 33;

/// The number of steps of the search for the best divisor near a divisor
/// of the list. Each step divides the distance of two adjacent divisors by
/// about 8.
const REFINE_LEVELS: usize = 4;

/// The largest roughness of the targets in the order of the remainders for
/// a divisor that the shape uses. See [`Data::roughness`]. Targets with
/// no period have a roughness of about 1.
const MAX_ROUGHNESS: f64 = 0.5;

/// The number of columns for which the shape uses the best divisor.
const MAX_DIVISORS: usize = 2;

/// The largest denominator of a simple divisor, and the largest difference
/// of a divisor from a simple divisor, as a part of the divisor. See
/// [`simple`].
const MAX_DENOMINATOR: i32 = 4;
const SIMPLE_TOLERANCE: f64 = 0.02;

/// The part of the sum of squares of the targets below which the
/// polynomial explains the targets. The shape then returns no expression.
const EXACT: f64 = 1e-12;

/// The largest number of terms of an expression of the shape.
const MAX_TERMS: usize = 8;

/// The parts of the variance of the targets below which the shape removes
/// a term. Each value gives one expression.
const REMOVE_LIMITS: [f64; 2] = [1e-3, 1e-6];

/// The largest squared error of an expression that the shape returns, as a
/// part of the variance of the targets. A remainder with many periods
/// approximates no smooth function, so most tables with no remainder give
/// no expression below this limit.
const MAX_LOSS: f64 = 1e-3;

/// Returns the remainder of the floored division, as `rem` of minicas.
fn rem(a: f64, b: f64) -> f64 {
    a - b * (a / b).floor()
}

/// Returns the nearest number `k / d` with a denominator `d` of at most
/// [`MAX_DENOMINATOR`], or `None` if no such number is nearer than
/// [`SIMPLE_TOLERANCE`] of the divisor. The smallest denominator is first.
///
/// The search for a divisor on whole numbers gives each divisor of an
/// interval the same roughness. Most divisors of real tables are simple
/// numbers, such as 2, 7, 24 or 1.5.
fn simple(divisor: f64) -> Option<f64> {
    (1..=MAX_DENOMINATOR)
        .map(|d| (divisor * f64::from(d)).round() / f64::from(d))
        .find(|simple| *simple > 0.0 && (simple - divisor).abs() <= SIMPLE_TOLERANCE * divisor)
}

/// A remainder with a constant divisor: the position of its column, the
/// divisor and the offset of the dividend.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Remainder {
    column: usize,
    divisor: f64,
    offset: f64,
}

/// The data of the regressions.
struct Data<'a> {
    columns: Vec<Column<'a>>,
    targets: Vec<f64>,
    /// The terms of the polynomial: 1, each column, each square and each
    /// product of two different columns.
    polynomial: Vec<Term>,
    /// The targets minus the polynomial that fits them best.
    residuals: Vec<f64>,
}

impl<'a> Data<'a> {
    fn new(columns: Vec<Column<'a>>, targets: Vec<f64>) -> Self {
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
        let polynomial: Vec<Term> = std::iter::once(Term::one(targets.len()))
            .chain(single)
            .chain(squares)
            .chain(products)
            .filter(Term::is_finite)
            .collect();
        let values = polynomial.iter().map(|term| term.values.clone());
        let residuals = Present::new(values, &targets).residuals().to_vec();
        Self {
            columns,
            targets,
            polynomial,
            residuals,
        }
    }

    /// Returns the rows in the order of `rem(v, divisor)` for the column
    /// `v`.
    fn order(&self, column: usize, divisor: f64) -> Vec<usize> {
        let phases = self.columns[column].map(|v| rem(v, divisor));
        let mut rows: Vec<usize> = (0..phases.len()).collect();
        rows.sort_by(|a, b| phases[*a].total_cmp(&phases[*b]));
        rows
    }

    /// Returns the difference of the targets of each pair of adjacent rows
    /// in the order, without the part that the differences of the columns
    /// explain. The last row and the first row are also a pair.
    ///
    /// Two adjacent rows have almost the same remainder, but they can be
    /// in different periods, and their other columns differ. A linear term
    /// of a column, such as `t / 2` in `t / 2 + 2 * rem(t, 3)`, then gives
    /// a difference of the targets. A regression of the differences of the
    /// targets on the differences of each column removes these terms.
    fn steps(&self, order: &[usize]) -> Vec<f64> {
        let difference = |values: &[f64]| -> Vec<f64> {
            order
                .iter()
                .zip(order.iter().cycle().skip(1))
                .map(|(a, b)| values[*b] - values[*a])
                .collect()
        };
        let columns = self.columns.iter().map(|column| difference(&column.values));
        Present::new(columns, &difference(&self.targets))
            .residuals()
            .to_vec()
    }

    /// Returns the roughness of the targets in the order of
    /// `rem(v, divisor)`: the sum of the squares of the steps of adjacent
    /// rows, without the largest one, divided by the value that a random
    /// order gives. The largest step is where the remainder returns to 0.
    /// See [`Self::steps`].
    fn roughness(&self, column: usize, divisor: f64) -> f64 {
        let steps = self.steps(&self.order(column, divisor));
        let (sum, largest) = steps
            .iter()
            .map(|step| step * step)
            .fold((0.0, 0.0_f64), |(sum, largest), square| {
                (sum + square, largest.max(square))
            });
        let squares: f64 = self.residuals.iter().map(|r| r * r).sum();
        // The residuals have the mean 0, because the polynomial has the
        // term 1. Two random rows have the mean squared difference
        // `2 * squares / rows`.
        (sum - largest) / (2.0 * squares)
    }

    /// Returns the difference of the largest and the smallest value of the
    /// column.
    fn range(&self, column: usize) -> f64 {
        let values = &self.columns[column].values;
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        high - low
    }

    /// Returns the divisor with the smallest roughness of [`REFINE_POINTS`]
    /// divisors near the divisor, and its roughness. The numbers of
    /// periods of these divisors have equal distances, and the largest
    /// distance from the number of periods of the divisor is `width`.
    /// Returns `None` if no divisor has a finite roughness.
    fn best_near(&self, column: usize, divisor: f64, width: f64) -> Option<(f64, f64)> {
        let range = self.range(column);
        let periods = range / divisor;
        let half = (REFINE_POINTS / 2) as f64;
        (0..REFINE_POINTS)
            .map(|k| periods + width * (k as f64 - half) / half)
            .filter(|periods| *periods > 0.0)
            .map(|periods| range / periods)
            .map(|divisor| (divisor, self.roughness(column, divisor)))
            .filter(|(divisor, roughness)| divisor.is_finite() && roughness.is_finite())
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Returns the divisor near `divisor` with the smallest roughness, and
    /// its roughness. Each of the [`REFINE_LEVELS`] steps looks at
    /// divisors in a smaller distance.
    ///
    /// The roughness has many local minimums, so a search that divides an
    /// interval does not find the smallest one.
    fn refined(&self, column: usize, divisor: f64) -> Option<(f64, f64)> {
        let first = 1.0 / STEPS_PER_PERIOD as f64;
        let widths = std::iter::successors(Some(first), |width| {
            Some(4.0 * width / REFINE_POINTS as f64)
        });
        widths
            .take(REFINE_LEVELS)
            .try_fold((divisor, f64::INFINITY), |(divisor, _), width| {
                self.best_near(column, divisor, width)
            })
    }

    /// Returns the divisors of the list for the column. The number of
    /// periods in the range of the column increases by `1 / 4` from one
    /// divisor to the next.
    fn divisors(&self, column: usize) -> impl Iterator<Item = f64> + use<> {
        let range = self.range(column);
        let periods = MAX_PERIODS.min(self.targets.len() / ROWS_PER_PERIOD);
        (1..=periods * STEPS_PER_PERIOD)
            .map(|k| k as f64 / STEPS_PER_PERIOD as f64)
            .filter(|periods| *periods >= MIN_PERIODS)
            .map(move |periods| range / periods)
            .filter(|divisor| divisor.is_finite() && *divisor > 0.0)
    }

    /// Returns the divisors to try for the column, each with its
    /// roughness: the divisor `p` of the list with the smallest roughness,
    /// `p / 2` and `p / 3`, each moved to the smallest roughness near it.
    /// The list is empty if the roughness of `p` is more than
    /// [`MAX_ROUGHNESS`].
    /// The targets also repeat after 2 or 3 periods, so `p` can be a
    /// multiple of the divisor of the formula. The list has only the
    /// divisors with a roughness of at most [`MAX_ROUGHNESS`].
    fn best_divisors(&self, column: usize) -> Vec<(f64, f64)> {
        // Most tables have no period. The search near a divisor is most of
        // the time of the shape, so it runs only for a divisor of the list
        // with a small roughness.
        let best = self
            .divisors(column)
            .map(|divisor| (divisor, self.roughness(column, divisor)))
            .filter(|(_, roughness)| *roughness <= MAX_ROUGHNESS)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let smallest = self.range(column) / MAX_PERIODS as f64;
        best.into_iter()
            .flat_map(|(divisor, _)| [1.0, 2.0, 3.0].map(|part| divisor / part))
            .filter(|divisor| *divisor >= smallest)
            .filter_map(|divisor| self.refined(column, divisor))
            .filter(|(_, roughness)| *roughness <= MAX_ROUGHNESS)
            .collect()
    }

    /// Returns the offset `o` for which `rem(v + o, divisor)` returns to 0
    /// at the largest step of the targets.
    fn offset(&self, column: usize, divisor: f64) -> f64 {
        let order = self.order(column, divisor);
        let phase = |position: usize| rem(self.columns[column].values[order[position]], divisor);
        self.steps(&order)
            .iter()
            .map(|step| step.abs())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            // The step between the last row and the first row is at the
            // remainder 0.
            .filter(|(position, _)| position + 1 < order.len())
            .map_or(0.0, |(position, _)| {
                divisor - (phase(position) + phase(position + 1)) / 2.0
            })
    }

    /// Returns the remainders to try for the column, with the smallest
    /// roughness of their divisors: each divisor of
    /// [`Self::best_divisors`] and the simple number near it, each with
    /// the offset 0 and with the offset of the largest step. Returns
    /// `None` if there is no such divisor.
    fn remainders(&self, column: usize) -> Option<(f64, Vec<Remainder>)> {
        let divisors = self.best_divisors(column);
        let roughness = divisors
            .iter()
            .map(|(_, roughness)| *roughness)
            .min_by(f64::total_cmp)?;
        let remainders = divisors
            .iter()
            .flat_map(|(divisor, _)| [Some(*divisor), simple(*divisor)])
            .flatten()
            .flat_map(|divisor| {
                [0.0, self.offset(column, divisor)].map(|offset| Remainder {
                    column,
                    divisor,
                    offset,
                })
            })
            .fold(Vec::new(), |mut different: Vec<Remainder>, remainder| {
                if !different.contains(&remainder) {
                    different.push(remainder);
                }
                different
            });
        Some((roughness, remainders))
    }

    /// Returns the terms of the remainder: `u`, `u^2`, `|u - p / 2|` and
    /// `u * w` for each other column `w`.
    fn remainder_terms(&self, remainder: Remainder) -> Vec<Term> {
        let column = &self.columns[remainder.column];
        let dividend = if remainder.offset == 0.0 {
            column.variable()
        } else {
            column.variable() + constant(remainder.offset)
        };
        let node: Node = Binary::rem(dividend, constant(remainder.divisor)).into();
        let values = column.map(|v| rem(v + remainder.offset, remainder.divisor));
        let half = remainder.divisor / 2.0;
        let products = self
            .columns
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != remainder.column)
            .map(|(_, w)| Term {
                node: node.clone() * w.variable(),
                values: values.iter().zip(&w.values).map(|(u, w)| u * w).collect(),
            });
        [
            Term {
                node: node.clone(),
                values: values.clone(),
            },
            Term {
                node: Binary::pow(node.clone(), Node::constant(2)).into(),
                values: values.iter().map(|u| u * u).collect(),
            },
            Term {
                node: Unary::abs(node.clone() - constant(half)).into(),
                values: values.iter().map(|u| (u - half).abs()).collect(),
            },
        ]
        .into_iter()
        .chain(products)
        .collect()
    }

    /// Returns the terms `rem(v, w)` and `rem(v, w) / w` for each pair of
    /// different columns `v` and `w`, where each value of `w` is more than
    /// 0.
    fn column_terms(&self) -> Vec<Term> {
        self.columns
            .iter()
            .enumerate()
            .flat_map(|(i, v)| {
                self.columns
                    .iter()
                    .enumerate()
                    .filter(move |(j, w)| *j != i && w.is_positive())
                    .flat_map(move |(_, w)| {
                        let node: Node = Binary::rem(v.variable(), w.variable()).into();
                        [
                            Term {
                                node: node.clone(),
                                values: v.zip(w, rem),
                            },
                            Term {
                                node: Binary::div(node, w.variable()).into(),
                                values: v.zip(w, |a, b| rem(a, b) / b),
                            },
                        ]
                    })
            })
            .filter(Term::is_finite)
            .collect()
    }

    /// Returns the expressions of the regression of the targets on the
    /// polynomial and the terms with a remainder: one for each value of
    /// [`REMOVE_LIMITS`]. Each expression has a term with a remainder, at
    /// most [`MAX_TERMS`] terms and a squared error of at most
    /// [`MAX_LOSS`].
    fn expressions(&self, with_remainder: Vec<Term>) -> Vec<Node> {
        let polynomial = self.polynomial.len();
        let features: Vec<Feature> = self
            .polynomial
            .iter()
            .chain(&with_remainder)
            .filter_map(|term| Feature::new(term, Use::Alone, &[]))
            .collect();
        // `Feature::new` removes a term that is zero in each row. The
        // positions of the features are then not the positions of the
        // terms.
        if features.len() != polynomial + with_remainder.len()
            || 2 * features.len() > self.targets.len()
        {
            return Vec::new();
        }
        let regression = Regression::new(features, &self.targets);
        let total: f64 = self.targets.iter().map(|y| y * y).sum();
        let mean = self.targets.iter().sum::<f64>() / self.targets.len().max(1) as f64;
        let variance: f64 = self.targets.iter().map(|y| (y - mean).powi(2)).sum();
        REMOVE_LIMITS
            .iter()
            .filter_map(|limit| regression.reduced(limit * variance))
            .filter(|selected| selected.len() <= MAX_TERMS)
            .filter(|selected| selected.iter().any(|i| *i >= polynomial))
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
            })
            .iter()
            .filter_map(|selected| regression.sum(selected, Use::Alone, 1.0))
            .collect()
    }
}

impl Data<'_> {
    /// Returns the remainders to try: those of the [`MAX_DIVISORS`]
    /// columns whose best divisor has the smallest roughness.
    fn candidates(&self) -> Vec<Remainder> {
        let mut found: Vec<(f64, Vec<Remainder>)> = (0..self.columns.len())
            .filter_map(|column| self.remainders(column))
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found
            .into_iter()
            .take(MAX_DIVISORS)
            .flat_map(|(_, remainders)| remainders)
            .collect()
    }

    /// Returns the terms of the polynomial and the terms of the remainder
    /// that explain the most together, or `None` if there is no remainder.
    fn best_terms(&self, remainders: &[Remainder]) -> Option<Vec<Term>> {
        let values = |terms: &[Term]| -> Vec<Vec<f64>> {
            terms.iter().map(|term| term.values.clone()).collect()
        };
        let present = Present::new(values(&self.polynomial), &self.targets);
        remainders
            .iter()
            .map(|remainder| self.remainder_terms(*remainder))
            .filter_map(|terms| Some((present.gain(values(&terms))?, terms)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, terms)| terms)
    }

    /// Returns the lists of terms with a remainder for the regressions:
    /// the terms with a column as the divisor, the terms of each remainder
    /// to try, and the terms of the best remainder together with the terms
    /// of each remainder that the targets without the best remainder give.
    ///
    /// A second remainder has a large roughness while the targets have the
    /// first one, and the regression with the first remainder alone has a
    /// large error.
    fn term_lists(&self) -> Vec<Vec<Term>> {
        let first = self.candidates();
        let second = self.best_terms(&first).map_or_else(Vec::new, |best| {
            let values = self
                .polynomial
                .iter()
                .chain(&best)
                .map(|term| term.values.clone());
            let residuals = Present::new(values, &self.targets).residuals().to_vec();
            let total: f64 = self.targets.iter().map(|y| y * y).sum();
            let unexplained: f64 = residuals.iter().map(|r| r * r).sum();
            if unexplained <= EXACT * total {
                return Vec::new();
            }
            let rest = Data::new(self.columns.clone(), residuals);
            rest.candidates()
                .into_iter()
                .map(|remainder| {
                    let terms = self.remainder_terms(remainder);
                    best.iter().cloned().chain(terms).collect()
                })
                .collect()
        });
        std::iter::once(self.column_terms())
            .chain(
                first
                    .iter()
                    .map(|remainder| self.remainder_terms(*remainder)),
            )
            .chain(second)
            .filter(|terms: &Vec<Term>| !terms.is_empty())
            .collect()
    }
}

/// Returns sums with a remainder that approximate the targets. The list
/// is empty if a polynomial of degree 2 explains the targets.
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
    let data = Data::new(columns, select(targets, &rows));
    let total: f64 = data.targets.iter().map(|y| y * y).sum();
    let unexplained: f64 = data.residuals.iter().map(|r| r * r).sum();
    if unexplained <= EXACT * total || !unexplained.is_finite() {
        return Vec::new();
    }
    data.term_lists()
        .into_iter()
        .flat_map(|terms| data.expressions(terms))
        .map(|node| fitted(node, batch))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::values;
    use rand::{RngExt, SeedableRng};

    /// Returns a batch of 200 random rows with the column `a` in
    /// `[0, 10)`, the column `b` of whole numbers from 2 to 9 and the
    /// target `f(a, b)`.
    fn batch(f: impl Fn(f64, f64) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let lines: String = (0..200)
            .map(|_| {
                let a: f64 = rng.random_range(0.0..10.0);
                let b = f64::from(rng.random_range(2..=9));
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
    fn rem_is_the_remainder_of_the_floored_division() {
        assert_eq!(rem(7.0, 2.0), 1.0);
        assert_eq!(rem(-1.0, 4.0), 3.0);
        assert_eq!(rem(6.0, 3.0), 0.0);
    }

    #[test]
    fn simple_gives_the_smallest_denominator() {
        assert_eq!(simple(2.01), Some(2.0));
        assert_eq!(simple(1.49), Some(1.5));
        assert_eq!(simple(23.9), Some(24.0));
        assert_eq!(simple(0.6), None);
    }

    #[test]
    fn finds_a_sawtooth() {
        assert!(best_error(&batch(|a, _| rem(a, 2.0))) < 1e-12);
    }

    #[test]
    fn finds_a_sawtooth_with_an_offset_and_a_divisor_that_is_not_simple() {
        assert!(best_error(&batch(|a, _| 3.0 * rem(a + 0.7, 1.37))) < 1e-12);
    }

    #[test]
    fn finds_a_sawtooth_on_a_line() {
        assert!(best_error(&batch(|a, b| 0.5 * a + 2.0 * rem(a, 3.0) + b)) < 1e-12);
    }

    #[test]
    fn finds_a_sum_of_two_sawtooths() {
        let batch = batch(|a, b| rem(a, 2.0) + 2.0 * rem(1.3 * b, 3.0));
        assert!(best_error(&batch) < 1e-12);
    }

    #[test]
    fn finds_a_triangle_wave() {
        assert!(best_error(&batch(|a, _| (rem(a, 2.0) - 1.0).abs())) < 1e-12);
    }

    #[test]
    fn finds_a_parabola_in_each_period() {
        assert!(best_error(&batch(|a, _| (rem(a, 2.5) - 1.0).powi(2))) < 1e-12);
    }

    #[test]
    fn finds_a_remainder_with_a_column_as_its_divisor() {
        assert!(best_error(&batch(rem)) < 1e-12);
    }

    #[test]
    fn returns_no_expression_for_a_polynomial() {
        let batch = batch(|a, b| a * b + a * a - 1.0);
        assert!(expressions(&batch, &mut SearchRng::seed_from_u64(2)).is_empty());
    }

    #[test]
    fn returns_no_expression_for_a_smooth_function() {
        let batch = batch(|a, b| (a + 1.0).sqrt() / b);
        assert!(expressions(&batch, &mut SearchRng::seed_from_u64(2)).is_empty());
    }
}
