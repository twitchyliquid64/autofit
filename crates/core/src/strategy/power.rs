//! Power laws: expressions with an exponent that is a fraction, such as
//! `c * root(pow(x, 3), 4)` or `c0 + c1 * root(a * b, 2)`.
//!
//! The fit of the constants does not change an exponent, and the edits
//! change an integer exponent only by 1. A ratio or a polynomial that
//! approximates a power law thus often has a lower loss than each of its
//! neighbours, and the search does not leave it. This shape estimates the
//! exponent from the targets and writes it as an exact fraction.
//!
//! The shape has three forms:
//!
//! - A product of powers of the columns, `c * x^p * z^q`. A linear
//!   regression of `ln |y|` on the `ln x` of each column gives the
//!   exponents.
//! - A power of one base with an offset, `c0 + c1 * w^p`. The base is a
//!   column, or a product or a quotient of two columns. The exponent comes
//!   from a list of fractions: the exponent with the smallest error of a
//!   linear regression of `y` on `w^p` is the result.
//! - A power of a linear function of the columns, `(c0 + c1 * x + ...)^p`.
//!   For each exponent of the list, a linear regression of `y^(1/p)` on the
//!   columns gives the linear function. The exponent with the smallest
//!   error of `y` is the result. With one column, this form is a power of a
//!   shifted column, such as `(x + m)^p`.

use minicas::core::ast::{Binary, Node};
use minicas::stats::Batch;
use rand::seq::SliceRandom;

use crate::joint_fit::solve_cholesky;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The largest denominator of an exponent.
const MAX_DENOMINATOR: i64 = 5;

/// The largest absolute value of an exponent.
const MAX_EXPONENT: i64 = 3;

/// An estimate of an exponent that is nearer than this value to a fraction
/// with a small denominator becomes that fraction.
const TOLERANCE: f64 = 0.03;

/// The largest number of columns that the shape uses.
const MAX_COLUMNS: usize = 5;

/// The largest number of bases of the form with an offset.
const MAX_BASES: usize = 16;

/// The largest number of rows that the regressions use.
const MAX_ROWS: usize = 64;

/// The number of expressions of the form with an offset, with the bases and
/// the exponents that have the smallest errors.
const OFFSET_RESULTS: usize = 2;

/// A small term on the diagonal of the normal equations of the product
/// form. It keeps the matrix positive definite if two columns are almost
/// equal.
const RIDGE: f64 = 1e-12;

/// A fraction `numerator / denominator` in lowest terms, with a positive
/// denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Exponent {
    numerator: i64,
    denominator: i64,
}

impl Exponent {
    /// Returns the fraction in lowest terms, or `None` if it is zero.
    fn new(numerator: i64, denominator: i64) -> Option<Self> {
        let divisor = gcd(numerator.abs(), denominator);
        (numerator != 0).then_some(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    /// Returns the value of the fraction.
    fn value(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }

    /// Returns the fraction with the smallest denominator that is nearer to
    /// `value` than [`TOLERANCE`], or else the nearest fraction with a
    /// denominator of at most [`MAX_DENOMINATOR`]. Returns `None` if this
    /// fraction is zero or `value` is not finite.
    fn near(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let nearest = |denominator: i64| {
            // The value is finite and the cast saturates, so a large value
            // gives a large numerator and not an error.
            let numerator = (value * denominator as f64).round() as i64;
            let error = (value - numerator as f64 / denominator as f64).abs();
            (numerator, denominator, error)
        };
        let (numerator, denominator, _) = (1..=MAX_DENOMINATOR)
            .map(nearest)
            .find(|(.., error)| *error < TOLERANCE)
            .or_else(|| {
                (1..=MAX_DENOMINATOR)
                    .map(nearest)
                    .min_by(|a, b| a.2.total_cmp(&b.2))
            })?;
        Self::new(numerator, denominator)
    }

    /// Returns `base` to the power of the fraction: `root(pow(base, p), q)`,
    /// without a power of 1 or a root of 1.
    fn apply(self, base: Node) -> Node {
        let power = if self.numerator == 1 {
            base
        } else {
            Binary::pow(base, Node::constant(self.numerator)).into()
        };
        if self.denominator == 1 {
            power
        } else {
            Binary::root(power, Node::constant(self.denominator)).into()
        }
    }
}

/// Returns the greatest common divisor of two numbers that are not
/// negative.
fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// Returns the exponents of the form with an offset: each fraction that is
/// not an integer, with a denominator of at most [`MAX_DENOMINATOR`] and an
/// absolute value of at most [`MAX_EXPONENT`]. An integer exponent is not in
/// the list, because the other shapes and the edits make integer powers.
fn fractions() -> impl Iterator<Item = Exponent> {
    (2..=MAX_DENOMINATOR).flat_map(|denominator| {
        let limit = MAX_EXPONENT * denominator;
        (-limit..=limit)
            .filter(move |numerator| gcd(numerator.abs(), denominator) == 1)
            .filter_map(move |numerator| Exponent::new(numerator, denominator))
    })
}

/// A positive expression of the columns and the logarithm of its value in
/// each row.
struct Base {
    node: Node,
    logs: Vec<f64>,
}

/// Returns the bases of the form with an offset: each column, and each
/// product and quotient of two columns. Each column has only positive
/// values.
fn bases(columns: &[(&str, Vec<f64>)]) -> Vec<Base> {
    let logs = |x: &[f64]| x.iter().map(|v| v.ln()).collect::<Vec<f64>>();
    let single = columns.iter().map(|(name, x)| Base {
        node: Node::var(*name),
        logs: logs(x),
    });
    let pairs = columns.iter().enumerate().flat_map(|(i, (name, x))| {
        columns
            .iter()
            .enumerate()
            .filter(move |(j, _)| *j != i)
            .flat_map(move |(j, (other, z))| {
                let zip = |sign: f64| -> Vec<f64> {
                    x.iter()
                        .zip(z)
                        .map(|(a, b)| a.ln() + sign * b.ln())
                        .collect()
                };
                let product = (i < j).then(|| Base {
                    node: Binary::mul(Node::var(*name), Node::var(*other)).into(),
                    logs: zip(1.0),
                });
                let quotient = Base {
                    node: Binary::div(Node::var(*name), Node::var(*other)).into(),
                    logs: zip(-1.0),
                };
                product.into_iter().chain([quotient])
            })
    });
    single.chain(pairs).collect()
}

/// Returns expressions of the shape that approximate the targets of the
/// batch. The list is empty if no column has only positive values.
pub(super) fn expressions(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let step = targets.len().div_ceil(MAX_ROWS).max(1);
    let sample = |values: &[f64]| values.iter().step_by(step).copied().collect::<Vec<f64>>();
    let targets = sample(targets);
    let mut real: Vec<(&str, Vec<f64>)> = batch
        .names()
        .filter_map(|name| Some((name, sample(batch.column(name)?))))
        .filter(|(_, x)| x.iter().all(|v| v.is_finite()))
        .collect();
    real.shuffle(rng);
    real.truncate(MAX_COLUMNS);
    let positive: Vec<(&str, Vec<f64>)> = real
        .iter()
        .filter(|(_, x)| x.iter().all(|v| *v > 0.0))
        .cloned()
        .collect();
    let mut bases = bases(&positive);
    bases.shuffle(rng);
    bases.truncate(MAX_BASES);
    product(&positive, &targets)
        .into_iter()
        .chain(offset(&bases, &targets))
        .chain(power_of_a_sum(&real, &targets))
        .collect()
}

/// Returns the sign of the targets: 1 if each target is positive, -1 if
/// each target is negative, or `None` if not.
fn sign(targets: &[f64]) -> Option<f64> {
    if targets.iter().all(|y| *y > 0.0) {
        Some(1.0)
    } else if targets.iter().all(|y| *y < 0.0) {
        Some(-1.0)
    } else {
        None
    }
}

/// Returns the coefficients of the least squares solution of `targets` as
/// a sum of the regressors, or `None` if the normal equations have no
/// solution.
fn least_squares(regressors: &[Vec<f64>], targets: &[f64]) -> Option<Vec<f64>> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let matrix: Vec<Vec<f64>> = regressors
        .iter()
        .enumerate()
        .map(|(i, a)| {
            regressors
                .iter()
                .enumerate()
                .map(|(j, b)| if i == j { dot(a, b) + RIDGE } else { dot(a, b) })
                .collect()
        })
        .collect();
    let right: Vec<f64> = regressors.iter().map(|a| dot(a, targets)).collect();
    solve_cholesky(&matrix, &right)
}

/// Returns the power of a linear function of the columns, times the sign
/// of the targets, that approximates the targets with the smallest squared
/// error. The exponents are the exponents of [`fractions`]. Returns `None`
/// if the targets do not all have the same sign, or if no linear function
/// is positive in each row.
fn power_of_a_sum(columns: &[(&str, Vec<f64>)], targets: &[f64]) -> Option<Node> {
    let sign = sign(targets)?;
    let regressors: Vec<Vec<f64>> = std::iter::once(vec![1.0; targets.len()])
        .chain(columns.iter().map(|(_, x)| x.clone()))
        .collect();
    let (_, exponent, coefficients) = fractions()
        .filter_map(|exponent| {
            let p = exponent.value();
            let inner: Vec<f64> = targets.iter().map(|y| (sign * y).powf(1.0 / p)).collect();
            let coefficients = least_squares(&regressors, &inner)?;
            let error = (0..targets.len()).try_fold(0.0, |sum, row| {
                let value: f64 = regressors
                    .iter()
                    .zip(&coefficients)
                    .map(|(x, c)| c * x[row])
                    .sum();
                (value > 0.0).then(|| sum + (sign * value.powf(p) - targets[row]).powi(2))
            })?;
            error.is_finite().then_some((error, exponent, coefficients))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    let sum = columns
        .iter()
        .zip(&coefficients[1..])
        .map(|((name, _), c)| constant(*c) * Node::var(*name))
        .fold(constant(coefficients[0]), |sum, term| sum + term);
    let power = exponent.apply(sum);
    Some(if sign > 0.0 {
        power
    } else {
        constant(-1.0) * power
    })
}

/// Returns the product of powers of the columns, times a constant, that
/// approximates the targets. Returns `None` if the targets do not all have
/// the same sign, or if each exponent is near zero.
fn product(columns: &[(&str, Vec<f64>)], targets: &[f64]) -> Option<Node> {
    let sign = sign(targets)?;
    if columns.is_empty() {
        return None;
    }
    // The regressors are 1 and the logarithm of each column.
    let regressors: Vec<Vec<f64>> = std::iter::once(vec![1.0; targets.len()])
        .chain(
            columns
                .iter()
                .map(|(_, x)| x.iter().map(|v| v.ln()).collect()),
        )
        .collect();
    let logs: Vec<f64> = targets.iter().map(|y| (sign * y).ln()).collect();
    let solution = least_squares(&regressors, &logs)?;
    let factors: Vec<(&[f64], Node, Exponent)> = columns
        .iter()
        .zip(&solution[1..])
        .filter_map(|((name, x), estimate)| {
            let exponent = Exponent::near(*estimate)?;
            (exponent.numerator.abs() <= MAX_EXPONENT * exponent.denominator)
                .then(|| (x.as_slice(), Node::var(*name), exponent))
        })
        .collect();
    let node = factors
        .iter()
        .map(|(_, base, exponent)| exponent.apply(base.clone()))
        .reduce(|a, b| a * b)?;
    let values: Vec<f64> = (0..targets.len())
        .map(|row| {
            factors
                .iter()
                .map(|(x, _, exponent)| x[row].powf(exponent.value()))
                .product()
        })
        .collect();
    let scale = targets.iter().zip(&values).map(|(y, v)| y * v).sum::<f64>()
        / values.iter().map(|v| v * v).sum::<f64>();
    scale.is_finite().then(|| constant(scale) * node)
}

/// A power of a base with an offset and its error.
struct Fitted {
    error: f64,
    base: usize,
    exponent: Exponent,
    offset: f64,
    scale: f64,
}

/// Returns the line `offset + scale * v` with the smallest squared error
/// from the targets, or `None` if `v` is constant or not finite.
fn line(v: &[f64], targets: &[f64]) -> Option<(f64, f64, f64)> {
    let count = targets.len() as f64;
    let (mean_v, mean_y) = (
        v.iter().sum::<f64>() / count,
        targets.iter().sum::<f64>() / count,
    );
    let (svv, svy, syy) = v
        .iter()
        .zip(targets)
        .fold((0.0, 0.0, 0.0), |(svv, svy, syy), (v, y)| {
            let (dv, dy) = (v - mean_v, y - mean_y);
            (svv + dv * dv, svy + dv * dy, syy + dy * dy)
        });
    let scale = svy / svv;
    let error = syy - scale * svy;
    (svv > 0.0 && scale.is_finite() && error.is_finite()).then_some((
        mean_y - scale * mean_v,
        scale,
        error,
    ))
}

/// Returns the expressions `offset + scale * w^p` with the smallest errors
/// from the targets, for each base `w` and each exponent of [`fractions`].
fn offset(bases: &[Base], targets: &[f64]) -> Vec<Node> {
    let exponents: Vec<Exponent> = fractions().collect();
    let mut fitted: Vec<Fitted> = bases
        .iter()
        .enumerate()
        .flat_map(|(base, Base { logs, .. })| {
            exponents.iter().filter_map(move |exponent| {
                let p = exponent.value();
                let v: Vec<f64> = logs.iter().map(|l| (p * l).exp()).collect();
                let (offset, scale, error) = line(&v, targets)?;
                Some(Fitted {
                    error,
                    base,
                    exponent: *exponent,
                    offset,
                    scale,
                })
            })
        })
        .collect();
    fitted.sort_by(|a, b| a.error.total_cmp(&b.error));
    fitted
        .into_iter()
        .take(OFFSET_RESULTS)
        .map(|f| {
            let power = f.exponent.apply(bases[f.base].node.clone());
            constant(f.offset) + constant(f.scale) * power
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::values;
    use rand::{RngExt, SeedableRng};

    /// Returns a batch of 100 random rows with the columns `a` and `b` in
    /// `[0.5, 4)` and the target `f(a, b)`.
    fn batch(f: impl Fn(f64, f64) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: String = (0..100)
            .map(|_| {
                let (a, b) = (rng.random_range(0.5..4.0), rng.random_range(0.5..4.0));
                format!("{a},{b},{}\n", f(a, b))
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("a,b,y\n{rows}");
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
    fn near_gives_the_fraction_with_the_smallest_denominator() {
        assert_eq!(Exponent::near(0.749), Exponent::new(3, 4));
        assert_eq!(Exponent::near(2.41), Exponent::new(12, 5));
        assert_eq!(Exponent::near(-0.5), Exponent::new(-1, 2));
        assert_eq!(Exponent::near(1.99), Exponent::new(2, 1));
        assert_eq!(Exponent::near(0.01), None);
    }

    #[test]
    fn apply_writes_the_fraction_as_a_root_of_a_power() {
        let x = || Node::var("x");
        let three_quarters = Exponent::new(3, 4).unwrap().apply(x());
        let cube: Node = Binary::pow(x(), Node::constant(3)).into();
        let expected: Node = Binary::root(cube, Node::constant(4)).into();
        assert_eq!(three_quarters, expected);
        let half = Exponent::new(1, 2).unwrap().apply(x());
        assert_eq!(half, Binary::root(x(), Node::constant(2)).into());
    }

    #[test]
    fn finds_a_product_of_powers() {
        let batch = batch(|a, b| 2.0 * a.cbrt() * b.powf(2.0 / 3.0));
        let error = best_error(&batch);
        assert!(error < 1e-20, "{error}");
    }

    #[test]
    fn finds_a_power_of_a_product_with_an_offset() {
        let batch = batch(|a, b| 1.0 + (a * b).sqrt());
        let error = best_error(&batch);
        assert!(error < 1e-20, "{error}");
    }

    #[test]
    fn finds_a_negative_exponent() {
        let batch = batch(|a, _| 3.0 - 2.0 * a.powf(-2.0 / 3.0));
        let error = best_error(&batch);
        assert!(error < 1e-20, "{error}");
    }

    #[test]
    fn finds_a_power_of_a_sum() {
        let batch = batch(|a, b| (a + 2.0 * b).powf(0.75));
        let error = best_error(&batch);
        assert!(error < 1e-20, "{error}");
    }

    #[test]
    fn finds_a_power_of_a_shifted_column() {
        let batch = batch(|a, _| -3.0 * (a - 0.3).powf(1.5));
        let error = best_error(&batch);
        assert!(error < 1e-20, "{error}");
    }

    #[test]
    fn each_fraction_is_not_an_integer() {
        assert!(fractions().all(|e| e.denominator > 1));
        assert!(fractions().any(|e| e == Exponent::new(12, 5).unwrap()));
    }
}
