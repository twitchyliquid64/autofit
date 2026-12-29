//! The groups of the input columns that act together.
//!
//! The output is often a sum of terms with different columns, such as
//! `f(a, b) + g(c, d)`. This module finds the groups of columns from the
//! data, and estimates the part of the output that each group gives. A
//! search can then find each term from a table with fewer columns.
//!
//! The estimates come from kernel ridge regression. The kernel is a product
//! with one factor for each column. Each factor is 1 plus a Gaussian
//! function of the distance, so the product includes the functions of all
//! subsets of the columns. Two columns are in different terms if a sum of
//! two functions, each without one of the columns, predicts the output as
//! well as a function of all the columns.

use rayon::prelude::*;

use crate::linalg::dot;
use crate::table::{Input, Output, Table, Values};

/// The largest number of rows for the estimates. The time of one estimate is
/// in proportion to the third power of this number.
const MAX_ROWS: usize = 300;

/// The smallest number of rows. With fewer rows the errors of the estimates
/// do not show which columns act together.
const MIN_ROWS: usize = 100;

/// The numbers of columns that the module supports. The normal search is
/// sufficient for two columns. The number of pairs limits the largest number.
const COLUMNS: std::ops::RangeInclusive<usize> = 3..=8;

/// The widths of the Gaussian functions, for columns with a variance of 1.
const WIDTHS: [f64; 4] = [0.7, 1.2, 2.0, 3.5];

/// The ridge penalties.
const PENALTIES: [f64; 5] = [1e-6, 1e-4, 1e-2, 1e-1, 1.0];

/// The factor between the widths that the test of a pair compares.
const WIDTH_STEP: f64 = 1.6;
/// The factor between the penalties that the test of a pair compares.
const PENALTY_STEP: f64 = 10.0;

/// The smallest ratio of the loss with a pair apart to the loss with all the
/// columns together, for a pair that acts together.
const MIN_RATIO: f64 = 1.03;
/// The smallest increase of the loss for a pair that acts together, in
/// standard errors.
const MIN_STANDARD_ERRORS: f64 = 2.0;

/// The largest loss of the estimate from all the columns. With a larger loss
/// the estimate does not describe the output.
const MAX_LOSS: f64 = 0.1;

/// The largest increase of the loss from the split into groups.
const MAX_INCREASE: f64 = 1.1;

/// The smallest variance of the part of a group, for an output with a
/// variance of 1. A group below it has no effect on the output.
const MIN_VARIANCE: f64 = 1e-3;

/// A symmetric matrix with one row and one column for each row of the table.
type Matrix = Vec<Vec<f64>>;

/// Returns the mean of the values.
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Returns the variance of the values.
fn variance(values: &[f64]) -> f64 {
    let mean = mean(values);
    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64
}

/// Returns the values with a mean of 0 and a variance of 1, or `None` if the
/// values are equal.
fn standardized(values: &[f64]) -> Option<Vec<f64>> {
    let (mean, scale) = (mean(values), variance(values).sqrt());
    (scale.is_normal()).then(|| values.iter().map(|v| (v - mean) / scale).collect())
}

/// The result of a kernel ridge regression.
struct Ridge {
    /// The coefficient of each row.
    coefficients: Vec<f64>,
    /// The squared error of each row, for the regression without that row.
    errors: Vec<f64>,
}

impl Ridge {
    /// Returns the regression of `y`, or `None` if the matrix with the
    /// penalty is not positive definite.
    fn new(kernel: &Matrix, penalty: f64, y: &[f64]) -> Option<Self> {
        let lower = cholesky(kernel, penalty)?;
        // Column `i` of the inverse of the lower matrix, from its diagonal.
        let inverse: Matrix = (0..y.len())
            .map(|i| {
                let first = vec![1.0 / lower[i][i]];
                lower.iter().skip(i + 1).fold(first, |mut column, row| {
                    let diagonal = row[row.len() - 1];
                    let value = -dot(&row[i..row.len() - 1], &column) / diagonal;
                    column.push(value);
                    column
                })
            })
            .collect();
        let half = inverse
            .iter()
            .enumerate()
            .fold(vec![0.0; y.len()], |mut half, (i, column)| {
                half[i..]
                    .iter_mut()
                    .zip(column)
                    .for_each(|(h, c)| *h += c * y[i]);
                half
            });
        let coefficients: Vec<f64> = inverse
            .iter()
            .enumerate()
            .map(|(i, column)| dot(column, &half[i..]))
            .collect();
        let errors = coefficients
            .iter()
            .zip(&inverse)
            .map(|(c, column)| (c / dot(column, column)).powi(2))
            .collect();
        Some(Self {
            coefficients,
            errors,
        })
    }

    /// Returns the mean of the squared errors.
    fn loss(&self) -> f64 {
        mean(&self.errors)
    }
}

/// Returns the rows of the lower Cholesky matrix of the kernel plus the
/// penalty on the diagonal. Row `i` has `i + 1` values.
fn cholesky(kernel: &Matrix, penalty: f64) -> Option<Matrix> {
    kernel
        .iter()
        .enumerate()
        .try_fold(Matrix::with_capacity(kernel.len()), |mut lower, (i, k)| {
            let mut row = Vec::with_capacity(i + 1);
            lower.iter().zip(k).for_each(|(other, k)| {
                let j = row.len();
                row.push((k - dot(&row, &other[..j])) / other[j]);
            });
            let square = k[i] + penalty - dot(&row, &row);
            (square > 0.0).then(|| {
                row.push(square.sqrt());
                lower.push(row);
                lower
            })
        })
}

/// The columns of a table with one output, with a variance of 1.
struct Data {
    /// The squared distances between the rows, for each column.
    distances: Vec<Matrix>,
    y: Vec<f64>,
}

/// A regression with the width and the penalty that gave it.
struct Estimate {
    ridge: Ridge,
    width: f64,
    penalty: f64,
}

impl Data {
    /// Returns the kernel factor of each column.
    fn factors(&self, width: f64) -> Vec<Matrix> {
        self.distances
            .iter()
            .map(|distances| map(distances, |d| 1.0 + (-d / (2.0 * width * width)).exp()))
            .collect()
    }

    /// Returns the kernel of a sum of functions, one for each group.
    fn kernel(&self, factors: &[Matrix], groups: &[Vec<usize>]) -> Matrix {
        let rows = self.y.len();
        groups
            .iter()
            .map(|group| product(factors, group, rows))
            .reduce(|a, b| combine(&a, &b, |a, b| a + b))
            .unwrap_or_else(|| vec![vec![0.0; rows]; rows])
    }

    /// Returns the best regression for a sum of functions, one for each
    /// group, over the widths and the penalties.
    fn best(&self, groups: &[Vec<usize>], widths: &[f64], penalties: &[f64]) -> Option<Estimate> {
        widths
            .iter()
            .flat_map(|width| {
                let kernel = self.kernel(&self.factors(*width), groups);
                penalties
                    .iter()
                    .filter_map(|penalty| {
                        Some(Estimate {
                            ridge: Ridge::new(&kernel, *penalty, &self.y)?,
                            width: *width,
                            penalty: *penalty,
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .min_by(|a, b| a.ridge.loss().total_cmp(&b.ridge.loss()))
    }

    /// Returns true if a function of all the columns, `full`, predicts the
    /// output better than a sum of two functions, each without one column of
    /// the pair.
    fn act_together(&self, (i, j): (usize, usize), full: &Estimate) -> bool {
        let without = |column: usize| {
            (0..self.distances.len())
                .filter(|other| *other != column)
                .collect()
        };
        let widths = [full.width / WIDTH_STEP, full.width, full.width * WIDTH_STEP];
        let penalties = [
            full.penalty / PENALTY_STEP,
            full.penalty,
            full.penalty * PENALTY_STEP,
        ];
        let Some(apart) = self.best(&[without(i), without(j)], &widths, &penalties) else {
            return true;
        };
        let increases: Vec<f64> = apart
            .ridge
            .errors
            .iter()
            .zip(&full.ridge.errors)
            .map(|(apart, full)| apart - full)
            .collect();
        let standard_error = (variance(&increases) / increases.len() as f64).sqrt();
        apart.ridge.loss() > MIN_RATIO * full.ridge.loss()
            && mean(&increases) > MIN_STANDARD_ERRORS * standard_error
    }

    /// Returns the groups of columns that act together, directly or through
    /// other columns, or `None` if the estimates do not describe the output.
    fn groups(&self) -> Option<Vec<Vec<usize>>> {
        let columns = self.distances.len();
        let full = self.best(&[(0..columns).collect()], &WIDTHS, &PENALTIES)?;
        if full.ridge.loss() > MAX_LOSS {
            return None;
        }
        let pairs: Vec<(usize, usize)> = (0..columns)
            .flat_map(|i| (i + 1..columns).map(move |j| (i, j)))
            .collect();
        let together: Vec<bool> = pairs
            .par_iter()
            .map(|pair| self.act_together(*pair, &full))
            .collect();
        let single = (0..columns).map(|column| vec![column]).collect();
        let groups = pairs
            .iter()
            .zip(together)
            .filter_map(|(pair, together)| together.then_some(*pair))
            .fold(single, join);
        (groups.len() > 1).then_some(groups)
    }

    /// Returns the part of the output that each group gives, with the errors
    /// of the estimate. Returns `None` if the sum of the parts does not
    /// predict the output as well as a function of all the columns.
    fn parts(&self, groups: &[Vec<usize>]) -> Option<Vec<Vec<f64>>> {
        let all = vec![(0..self.distances.len()).collect()];
        let full = self.best(&all, &WIDTHS, &PENALTIES)?;
        let sum = self.best(groups, &WIDTHS, &PENALTIES)?;
        if sum.ridge.loss() > MAX_INCREASE * full.ridge.loss() {
            return None;
        }
        let factors = self.factors(sum.width);
        let estimates: Vec<Vec<f64>> = groups
            .iter()
            .map(|group| {
                let values: Vec<f64> = product(&factors, group, self.y.len())
                    .iter()
                    .map(|row| dot(row, &sum.ridge.coefficients))
                    .collect();
                let mean = mean(&values);
                values.iter().map(|v| v - mean).collect()
            })
            .collect();
        let total: Vec<f64> = (0..self.y.len())
            .map(|row| estimates.iter().map(|e| e[row]).sum())
            .collect();
        // The part of a group is its estimate plus the error of the sum.
        let parts = estimates.iter().map(|estimate| {
            estimate
                .iter()
                .zip(self.y.iter().zip(&total))
                .map(|(e, (y, total))| e + y - total)
                .collect()
        });
        Some(parts.collect())
    }
}

/// Returns the matrix with the function applied to each value.
fn map(matrix: &Matrix, f: impl Fn(f64) -> f64) -> Matrix {
    matrix
        .iter()
        .map(|row| row.iter().map(|v| f(*v)).collect())
        .collect()
}

/// Returns the matrix with the function applied to each pair of values.
fn combine(a: &Matrix, b: &Matrix, f: impl Fn(f64, f64) -> f64) -> Matrix {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| f(*a, *b)).collect())
        .collect()
}

/// Returns the product of the factors of the columns of a group.
fn product(factors: &[Matrix], group: &[usize], rows: usize) -> Matrix {
    group
        .iter()
        .fold(vec![vec![1.0; rows]; rows], |product, column| {
            combine(&product, &factors[*column], |a, b| a * b)
        })
}

/// Returns the groups with the groups of the two columns joined.
fn join(groups: Vec<Vec<usize>>, (i, j): (usize, usize)) -> Vec<Vec<usize>> {
    let (joined, mut others): (Vec<_>, Vec<_>) = groups
        .into_iter()
        .partition(|group| group.contains(&i) || group.contains(&j));
    others.push(joined.concat());
    others
}

/// Returns one table for each term of the output. Each table has the columns
/// of one group and the part of the output that the group gives.
///
/// The list is empty if the module does not support the table, or if the
/// data does not show at least two terms with different columns. The module
/// supports a table with one output and with real inputs only.
pub(crate) fn term_tables(table: &Table) -> Vec<Table> {
    tables(table).unwrap_or_default()
}

/// Returns the tables of [`term_tables`], or `None` for an empty list.
fn tables(table: &Table) -> Option<Vec<Table>> {
    let [output] = table.outputs() else {
        return None;
    };
    if !COLUMNS.contains(&table.inputs().len()) || table.rows() < MIN_ROWS {
        return None;
    }
    let sample = table.subsample(MAX_ROWS);
    let y = sample.outputs().first()?.values();
    let distances = sample
        .inputs()
        .iter()
        .map(|input| match input.values() {
            Values::Real(values) => {
                let x = standardized(values)?;
                Some(
                    x.iter()
                        .map(|a| x.iter().map(|b| (a - b).powi(2)).collect())
                        .collect(),
                )
            }
            Values::Category { .. } => None,
        })
        .collect::<Option<Vec<Matrix>>>()?;
    let data = Data {
        distances,
        y: standardized(y)?,
    };
    let mut groups = data.groups()?;
    groups.iter_mut().for_each(|group| group.sort_unstable());
    groups.sort_unstable();
    let scale = variance(y).sqrt();
    let tables: Vec<Table> = groups
        .iter()
        .zip(data.parts(&groups)?)
        .filter(|(_, part)| variance(part) > MIN_VARIANCE)
        .map(|(group, part)| {
            let inputs: Vec<Input> = group
                .iter()
                .map(|column| sample.inputs()[*column].clone())
                .collect();
            let values = part.iter().map(|v| v * scale).collect();
            // The table of a term has the rows of the sample, so it has
            // the weights of the sample.
            Table::new(inputs, vec![Output::new(output.name(), values)])
                .ok()
                .map(|term| term.with_weights_of(&sample))
        })
        .collect::<Option<_>>()?;
    (tables.len() > 1).then_some(tables)
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::rng::SearchRng;

    /// Returns a table with the columns a, b, c and d, and the output `f`
    /// plus noise. `noise` is the largest error.
    fn table(noise: f64, f: impl Fn(&[f64]) -> f64) -> Table {
        let mut rng = SearchRng::seed_from_u64(7);
        let rows: Vec<Vec<f64>> = (0..200)
            .map(|_| (0..4).map(|_| rng.random_range(-2.0..2.0)).collect())
            .collect();
        let inputs = ["a", "b", "c", "d"].iter().enumerate().map(|(i, name)| {
            let values = rows.iter().map(|row| row[i]).collect();
            Input::new(*name, Values::Real(values))
        });
        let y = rows
            .iter()
            .map(|row| f(row) + noise * rng.random_range(-1.0..1.0))
            .collect();
        Table::new(inputs.collect(), vec![Output::new("y", y)]).unwrap()
    }

    /// Returns the names of the columns of each term.
    fn groups(table: &Table) -> Vec<String> {
        term_tables(table)
            .iter()
            .map(|term| term.inputs().iter().map(Input::name).collect())
            .collect()
    }

    #[test]
    fn finds_the_groups_of_a_sum() {
        let table = table(0.0, |x| x[0] * x[1] + x[2].max(x[3]));
        assert_eq!(groups(&table), ["ab", "cd"]);
    }

    #[test]
    fn finds_the_groups_of_a_sum_with_noise() {
        let table = table(0.2, |x| x[0] * x[2] + x[1].max(x[3]));
        assert_eq!(groups(&table), ["ac", "bd"]);
    }

    #[test]
    fn does_not_split_a_product() {
        let table = table(0.0, |x| (x[0] + x[1]) * (x[2] + x[3]));
        assert!(term_tables(&table).is_empty());
    }

    #[test]
    fn does_not_split_an_output_without_a_pattern() {
        let table = table(1.0, |_| 0.0);
        assert!(term_tables(&table).is_empty());
    }

    #[test]
    fn a_part_is_the_term_minus_a_constant() {
        let table = table(0.0, |x| x[0] * x[1] + x[2] * x[3]);
        let terms = term_tables(&table);
        let column = |i: usize| match table.inputs()[i].values() {
            Values::Real(values) => values,
            Values::Category { .. } => panic!("the column is real"),
        };
        let differences: Vec<f64> = terms[0].outputs()[0]
            .values()
            .iter()
            .zip(column(0).iter().zip(column(1)))
            .map(|(part, (a, b))| part - a * b)
            .collect();
        assert!(variance(&differences) < 0.01);
    }

    #[test]
    fn errors_agree_with_a_regression_without_the_row() {
        let kernel = |a: f64, b: f64| (-(a - b).powi(2)).exp();
        let x = [0.0, 0.7, 1.1, 2.0];
        let y = [1.0, -0.5, 0.3, 2.0];
        let matrix = |x: &[f64]| -> Matrix {
            x.iter()
                .map(|a| x.iter().map(|b| kernel(*a, *b)).collect())
                .collect()
        };
        let all = Ridge::new(&matrix(&x), 0.1, &y).unwrap();
        let without = Ridge::new(&matrix(&x[1..]), 0.1, &y[1..]).unwrap();
        let predicted: f64 = x[1..]
            .iter()
            .zip(&without.coefficients)
            .map(|(b, c)| c * kernel(x[0], *b))
            .sum();
        assert!((all.errors[0] - (y[0] - predicted).powi(2)).abs() < 1e-12);
    }
}
