//! The hinge shape: a linear function of the columns plus a sum of hinges,
//! `c + w . x + s_1 * max(l_1, 0) + ... + s_K * max(l_K, 0)`. Each `l_k` is
//! a linear function of the columns.
//!
//! The rows where `l_k` is more than 0 are the active rows of the hinge. If
//! the active rows of each hinge are known, the expression is linear in all
//! its constants, and one linear regression gives them. The fit starts from
//! random hinges, and then repeats two steps: find the active rows of each
//! hinge, and fit the constants to these rows. It stops when the active
//! rows do not change.
//!
//! A sum of hinges approximates each smooth function, so the shape accepts
//! only a fit with almost no error on rows that the fit does not use.

use minicas::core::ast::{Binary, Node};
use minicas::stats::Batch;
use rand::RngExt;

use super::regression::RIDGE;
use super::sample::{random_subset, real_columns, sampled_rows, select};
use crate::expr::constant;
use crate::linalg::{dot, solve_cholesky};
use crate::rng::SearchRng;

/// The largest number of hinges.
const MAX_HINGES: usize = 3;

/// The largest number of columns that the expression uses.
const MAX_COLUMNS: usize = 4;

/// The number of random first hinges for each number of hinges.
const STARTS: usize = 6;

/// The largest number of times that the fit finds the active rows.
const MAX_STEPS: usize = 15;

/// One row of each `TEST_EVERY` rows gives the loss and not the fit.
const TEST_EVERY: usize = 4;

/// The largest loss on the test rows, as a part of the variance of the
/// targets, for an expression that the shape returns.
const MAX_LOSS: f64 = 1e-8;

/// The part of the standard deviation of the targets below which a term has
/// no effect.
const NEGLIGIBLE: f64 = 1e-6;

/// The denominators of the fractions that a constant can become.
const DENOMINATORS: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 10.0];

/// The values of 1 and of each column for one row.
type Point = Vec<f64>;

/// The constants of a linear function: the offset, then the coefficient of
/// each column.
type Linear = Vec<f64>;

/// Returns the constants of the least squares fit of the targets to the
/// features, one for each feature. A feature that is zero on all rows has
/// the constant 0. Each feature is scaled to the norm 1 before the fit.
fn least_squares(features: &[Vec<f64>], targets: &[f64]) -> Option<Vec<f64>> {
    let width = features.first()?.len();
    // Only the values on and below the diagonal are used.
    let mut gram = vec![vec![0.0; width]; width];
    let mut moments = vec![0.0; width];
    for (phi, y) in features.iter().zip(targets) {
        // The features of a hinge that is not active are 0.
        for (i, a) in phi.iter().enumerate().filter(|(_, a)| **a != 0.0) {
            moments[i] += a * y;
            gram[i][..=i]
                .iter_mut()
                .zip(phi)
                .for_each(|(g, b)| *g += a * b);
        }
    }
    let norms: Vec<f64> = (0..width).map(|i| gram[i][i].sqrt()).collect();
    let used: Vec<usize> = (0..width)
        .filter(|&i| norms[i] > 0.0 && norms[i].is_finite())
        .collect();
    let matrix: Vec<Vec<f64>> = used
        .iter()
        .map(|&i| {
            used.iter()
                .map(|&j| {
                    let (row, column) = (i.max(j), i.min(j));
                    gram[row][column] / (norms[i] * norms[j]) + if i == j { RIDGE } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let right: Vec<f64> = used.iter().map(|&i| moments[i] / norms[i]).collect();
    let solution = solve_cholesky(&matrix, &right)?;
    let constants = used
        .iter()
        .zip(&solution)
        .fold(vec![0.0; width], |mut constants, (&i, c)| {
            constants[i] = c / norms[i];
            constants
        });
    constants.iter().all(|c| c.is_finite()).then_some(constants)
}

/// A fitted expression of the shape.
struct Fitted {
    /// The linear function.
    linear: Linear,
    /// The scale `s_k` and the linear function `l_k` of each hinge.
    hinges: Vec<(f64, Linear)>,
}

impl Fitted {
    /// Returns the value of the expression for the row.
    fn value(&self, point: &[f64]) -> f64 {
        let hinges: f64 = self
            .hinges
            .iter()
            .map(|(scale, hinge)| scale * dot(hinge, point).max(0.0))
            .sum();
        dot(&self.linear, point) + hinges
    }

    /// Returns the fit where each hinge of `flips` has the opposite sign.
    /// `s * max(l, 0)` is equal to `s * l + s * max(-l, 0)`, so the values
    /// do not change.
    fn flipped(&self, flips: usize) -> Self {
        let flip = |k: usize| flips >> k & 1 == 1;
        let linear = self
            .hinges
            .iter()
            .enumerate()
            .filter(|(k, _)| flip(*k))
            .fold(self.linear.clone(), |linear, (_, (scale, hinge))| {
                linear
                    .iter()
                    .zip(hinge)
                    .map(|(a, b)| a + scale * b)
                    .collect()
            });
        let hinges = self
            .hinges
            .iter()
            .enumerate()
            .map(|(k, (scale, hinge))| {
                let sign = if flip(k) { -1.0 } else { 1.0 };
                (*scale, hinge.iter().map(|v| sign * v).collect())
            })
            .collect();
        Self { linear, hinges }
    }
}

/// Returns the fraction with a denominator of [`DENOMINATORS`] that is
/// almost equal to the value, or the value if there is no such fraction.
fn snapped(value: f64) -> f64 {
    DENOMINATORS
        .iter()
        .map(|denominator| (value * denominator).round() / denominator)
        .find(|fraction| (value - fraction).abs() <= 1e-6 * value.abs().max(1.0))
        .unwrap_or(value)
}

/// A value that the expression is linear in: a column, or a hinge of two
/// columns.
#[derive(Clone)]
struct Input {
    node: Node,
    values: Vec<f64>,
}

impl Input {
    /// Returns `max(self - other, 0)`.
    fn hinge(&self, other: &Self) -> Self {
        let difference = Binary::sub(self.node.clone(), other.node.clone());
        let values = self.values.iter().zip(&other.values);
        Self {
            node: Binary::max(difference, Node::constant(0)).into(),
            values: values.map(|(a, b)| (a - b).max(0.0)).collect(),
        }
    }
}

/// The rows of one fit.
struct Data {
    columns: Vec<Input>,
    /// The rows that give the constants.
    fit: Vec<Point>,
    fit_targets: Vec<f64>,
    /// The rows that give the loss.
    test: Vec<Point>,
    test_targets: Vec<f64>,
    /// The root of the mean square of each value of a point, over all rows.
    sizes: Vec<f64>,
    /// The standard deviation of the targets of all rows.
    deviation: f64,
}

impl Data {
    /// Returns the data for the columns and the targets, or `None` if the
    /// targets are constant or there is no column.
    fn new(columns: Vec<Input>, targets: &[f64]) -> Option<Self> {
        let rows = targets.len();
        let points: Vec<Point> = (0..rows)
            .map(|row| {
                std::iter::once(1.0)
                    .chain(columns.iter().map(|column| column.values[row]))
                    .collect()
            })
            .collect();
        let mean = targets.iter().sum::<f64>() / rows as f64;
        let variance = targets.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / rows as f64;
        let sizes: Vec<f64> = (0..=columns.len())
            .map(|i| (points.iter().map(|p| p[i] * p[i]).sum::<f64>() / rows as f64).sqrt())
            .collect();
        let is_test = |row: usize| row % TEST_EVERY == TEST_EVERY - 1;
        let part = |test: bool| -> (Vec<Point>, Vec<f64>) {
            points
                .iter()
                .zip(targets)
                .enumerate()
                .filter(|(row, _)| is_test(*row) == test)
                .map(|(_, (point, y))| (point.clone(), *y))
                .unzip()
        };
        let (fit, fit_targets) = part(false);
        let (test, test_targets) = part(true);
        (variance > 0.0 && variance.is_finite() && !columns.is_empty() && !test.is_empty()).then(
            || Self {
                columns,
                fit,
                fit_targets,
                test,
                test_targets,
                sizes,
                deviation: variance.sqrt(),
            },
        )
    }

    /// Returns a random hinge: one column, or the sum or the difference of
    /// two columns, minus a constant. The constant is 0 or the value in a
    /// random row, so that some rows are active and some rows are not.
    fn random_hinge(&self, rng: &mut SearchRng) -> Linear {
        let count = self.columns.len();
        let first = rng.random_range(0..count);
        let second = rng.random_range(0..count);
        let mut hinge = vec![0.0; count + 1];
        hinge[first + 1] = 1.0;
        if second != first {
            hinge[second + 1] = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
        }
        let splits = |hinge: &[f64]| {
            let active = self.fit.iter().filter(|p| dot(hinge, p) > 0.0).count();
            active > 0 && active < self.fit.len()
        };
        if second == first || rng.random_bool(0.5) || !splits(&hinge) {
            let row = &self.fit[rng.random_range(0..self.fit.len())];
            hinge[0] = -dot(&hinge, row);
        }
        hinge
    }

    /// Returns true for each hinge that is active in each row of the fit.
    fn active(&self, hinges: &[Linear]) -> Vec<Vec<bool>> {
        self.fit
            .iter()
            .map(|point| hinges.iter().map(|h| dot(h, point) > 0.0).collect())
            .collect()
    }

    /// Returns the hinges after the fit from the hinges `start`.
    ///
    /// With the active rows of each hinge known, the expression is
    /// `t_0 . x + sum of t_k . x over the active hinges of the row`. The
    /// regression gives each `t_k`, which is `s_k * l_k`. The sign of `s_k`
    /// is the sign for which more rows stay active or stay not active.
    fn alternate(&self, start: Vec<Linear>) -> Option<Vec<Linear>> {
        let width = self.columns.len() + 1;
        let mut hinges = start;
        let mut active = self.active(&hinges);
        for _ in 0..MAX_STEPS {
            let features: Vec<Vec<f64>> = self
                .fit
                .iter()
                .zip(&active)
                .map(|(point, active)| {
                    let parts = active.iter().flat_map(|active| {
                        point.iter().map(move |v| if *active { *v } else { 0.0 })
                    });
                    point.iter().copied().chain(parts).collect()
                })
                .collect();
            let constants = least_squares(&features, &self.fit_targets)?;
            hinges = constants
                .chunks(width)
                .skip(1)
                .enumerate()
                .map(|(k, hinge)| {
                    let same = self
                        .fit
                        .iter()
                        .zip(&active)
                        .filter(|(point, active)| (dot(hinge, point) > 0.0) == active[k])
                        .count();
                    let sign = if 2 * same < self.fit.len() { -1.0 } else { 1.0 };
                    hinge.iter().map(|v| sign * v).collect()
                })
                .collect();
            let next = self.active(&hinges);
            if next == active {
                break;
            }
            active = next;
        }
        Some(hinges)
    }

    /// Returns the least squares fit of the linear function and of the scale
    /// of each hinge, for the given hinges.
    fn fitted(&self, hinges: Vec<Linear>) -> Option<Fitted> {
        let width = self.columns.len() + 1;
        let features: Vec<Vec<f64>> = self
            .fit
            .iter()
            .map(|point| {
                let values = hinges.iter().map(|h| dot(h, point).max(0.0));
                point.iter().copied().chain(values).collect()
            })
            .collect();
        let constants = least_squares(&features, &self.fit_targets)?;
        let (linear, scales) = constants.split_at(width);
        Some(Fitted {
            linear: linear.to_vec(),
            hinges: scales.iter().copied().zip(hinges).collect(),
        })
    }

    /// Returns the loss of the fit on the test rows, as a part of the
    /// variance of the targets.
    fn loss(&self, fitted: &Fitted) -> f64 {
        let sum: f64 = self
            .test
            .iter()
            .zip(&self.test_targets)
            .map(|(point, y)| (fitted.value(point) - y).powi(2))
            .sum();
        sum / (self.test.len() as f64 * self.deviation * self.deviation)
    }

    /// Returns the best fit with `count` hinges and its loss on the test
    /// rows.
    fn best(&self, count: usize, rng: &mut SearchRng) -> Option<(Fitted, f64)> {
        (0..STARTS)
            .filter_map(|_| {
                let start = (0..count).map(|_| self.random_hinge(rng)).collect();
                let fitted = self.fitted(self.alternate(start)?)?;
                let loss = self.loss(&fitted);
                loss.is_finite().then_some((fitted, loss))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Returns the linear function with a 0 in the place of each constant
    /// whose term has no effect. `scale` is the scale of the function.
    fn without_small(&self, linear: &[f64], scale: f64, limit: f64) -> Linear {
        linear
            .iter()
            .zip(&self.sizes)
            .map(|(c, size)| {
                if (scale * c * size).abs() < limit {
                    0.0
                } else {
                    *c
                }
            })
            .collect()
    }

    /// Returns the fit in the form of the expression: no term without an
    /// effect, each hinge with 1 as its largest coefficient, and constants
    /// that are fractions where the fit is almost equal to a fraction.
    /// Returns `None` if no hinge has an effect.
    fn clean(&self, fitted: &Fitted) -> Option<Fitted> {
        let limit = NEGLIGIBLE * self.deviation;
        let hinges: Vec<(f64, Linear)> = fitted
            .hinges
            .iter()
            .filter_map(|(scale, hinge)| {
                let hinge = self.without_small(hinge, *scale, limit);
                let largest = hinge[1..].iter().fold(0.0, |m: f64, v| m.max(v.abs()));
                (largest > 0.0).then(|| {
                    let hinge = hinge.iter().map(|v| snapped(v / largest)).collect();
                    (snapped(scale * largest), hinge)
                })
            })
            .collect();
        let linear = self
            .without_small(&fitted.linear, 1.0, limit)
            .into_iter()
            .map(snapped)
            .collect();
        (!hinges.is_empty()).then_some(Fitted { linear, hinges })
    }

    /// Returns the sum of each constant times its column, or `None` if each
    /// constant is 0.
    fn sum(&self, linear: &[f64]) -> Option<Node> {
        let columns = self.columns.iter().zip(&linear[1..]).map(|(column, c)| {
            if *c == 1.0 {
                (*c, column.node.clone())
            } else {
                (*c, constant(*c) * column.node.clone())
            }
        });
        columns
            .chain([(linear[0], constant(linear[0]))])
            .filter(|(c, _)| *c != 0.0)
            .map(|(_, node)| node)
            .reduce(|sum, term| sum + term)
    }

    /// Returns the expression of the fit. Of the equal forms of
    /// [`Fitted::flipped`], it uses the form with the fewest terms in the
    /// linear function.
    fn expression(&self, fitted: &Fitted) -> Option<Node> {
        let terms = |fitted: &Fitted| fitted.linear.iter().filter(|c| **c != 0.0).count();
        let form = (0..1usize << fitted.hinges.len())
            .filter_map(|flips| self.clean(&fitted.flipped(flips)))
            .min_by_key(terms)?;
        let hinges = form.hinges.iter().filter_map(|(scale, hinge)| {
            let limit: Node = Binary::max(self.sum(hinge)?, Node::constant(0)).into();
            Some(if *scale == 1.0 {
                limit
            } else {
                constant(*scale) * limit
            })
        });
        self.sum(&form.linear)
            .into_iter()
            .chain(hinges)
            .reduce(|sum, term| sum + term)
    }
}

/// Returns an expression of the shape with the smallest number of hinges
/// that has almost no error on the test rows. The list is empty if a linear
/// function has no error, or if no number of hinges has such a fit.
pub(super) fn expressions(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = sampled_rows(batch.sample_count()).collect();
    let columns: Vec<Input> = random_subset(
        real_columns(batch, |values| select(values, &rows)),
        MAX_COLUMNS,
        rng,
    )
    .into_iter()
    .map(|column| Input {
        node: column.variable(),
        values: column.values,
    })
    .collect();
    let targets = select(targets, &rows);
    let Some(data) = Data::new(columns.clone(), &targets) else {
        return Vec::new();
    };
    let exact = |data: &Data, fitted: &Fitted| data.loss(fitted) <= MAX_LOSS;
    if data
        .fitted(Vec::new())
        .is_none_or(|fitted| exact(&data, &fitted))
    {
        return Vec::new();
    }
    let smallest = |data: &Data, rng: &mut SearchRng| {
        (1..=MAX_HINGES)
            .find_map(|count| data.best(count, rng).filter(|(_, loss)| *loss <= MAX_LOSS))
            .and_then(|(fitted, _)| data.expression(&fitted))
    };
    smallest(&data, rng)
        .or_else(|| {
            // A hinge of two random columns is one more value. The hinges
            // of the second fit can then contain this hinge.
            let first = rng.random_range(0..columns.len());
            let second = rng.random_range(0..columns.len());
            let nested = columns[first].hinge(columns.get(second).filter(|_| second != first)?);
            let inputs = columns.iter().cloned().chain([nested]).collect();
            smallest(&Data::new(inputs, &targets)?, rng)
        })
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluate::all_values;
    use rand::SeedableRng;

    /// Returns a batch with 200 random rows, the columns `a`, `b` and `c`
    /// with values from -1 to 1, and the targets of `f`.
    fn batch(f: impl Fn(f64, f64, f64) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: Vec<[f64; 3]> = (0..200)
            .map(|_| [(); 3].map(|()| rng.random_range(-1.0..1.0)))
            .collect();
        let column = |i: usize| rows.iter().map(|row| row[i]).collect::<Vec<f64>>();
        Batch::new(["a", "b", "c"].into_iter().zip((0..3).map(column)))
            .unwrap()
            .with_targets(rows.iter().map(|[a, b, c]| f(*a, *b, *c)).collect())
            .unwrap()
    }

    /// Returns the largest error of the best expression over the rows, or
    /// `None` if the shape returns no expression.
    fn largest_error(batch: &Batch) -> Option<f64> {
        let mut rng = SearchRng::seed_from_u64(2);
        let node = expressions(batch, &mut rng).into_iter().next()?;
        let values = all_values(&node, batch).unwrap();
        let errors = values.iter().zip(batch.targets().unwrap());
        Some(errors.fold(0.0, |m: f64, (v, y)| m.max((v - y).abs())))
    }

    #[test]
    fn finds_one_hinge() {
        let batch = batch(|a, b, _| 2.0 * a + 3.0 * (a - b + 0.25).max(0.0));
        assert!(largest_error(&batch).unwrap() < 1e-6);
    }

    #[test]
    fn finds_the_range_of_three_columns() {
        let batch = batch(|a, b, c| a.max(b).max(c) - a.min(b).min(c));
        assert!(largest_error(&batch).unwrap() < 1e-6);
    }

    #[test]
    fn finds_three_hinges_with_different_scales() {
        let batch =
            batch(|a, b, c| (a + b).max(0.0) - 2.0 * (b - c + 0.5).max(0.0) + (c - a).max(0.0));
        assert!(largest_error(&batch).unwrap() < 1e-6);
    }

    #[test]
    fn finds_the_median_of_three_columns() {
        let batch = batch(|a, b, c| a.min(b).max(a.max(b).min(c)));
        assert!(largest_error(&batch).unwrap() < 1e-6);
    }

    #[test]
    fn returns_nothing_for_a_linear_function() {
        assert!(largest_error(&batch(|a, b, _| 2.0 * a - b + 1.0)).is_none());
    }

    #[test]
    fn returns_nothing_for_a_smooth_function() {
        assert!(largest_error(&batch(|a, b, _| a * a + a * b)).is_none());
    }
}
