//! The shape of a sum of products: a constant plus terms `c * x`,
//! `c * x * z` and `c * x * z * w`, where the columns of a term are
//! different. A determinant and a volume have this shape.
//!
//! One linear regression on all such terms gives the constants. The shape
//! then removes the terms that explain almost nothing. The forward
//! selection of `Ratio` does not find these sums, because it has no
//! products of three columns and proposes at most 4 terms.
//!
//! The second shape of the module is a ratio `p / (l + q)` of two such
//! sums with products of at most two columns, where `l` is one term with
//! the constant 1. The solution of two linear equations has this shape.
//! The equation `y = p / (l + q)` is the same as `y * l = p - y * q`,
//! which is linear in the constants. The shape solves one regression for
//! each term `l` and returns the ratio with the smallest error.

use minicas::core::ast::{Binary, Node};
use minicas::stats::Batch;

use super::regression::{Feature, Regression, Term, Use};
use super::sample::{Column, random_subset, real_columns, select, spaced_rows};
use super::shape::node_cost;
use crate::evaluate::all_values;
use crate::rng::SearchRng;

/// The largest number of columns of the regression. 9 columns give 130
/// terms.
const MAX_COLUMNS: usize = 9;

/// The largest number of rows of the regression.
const MAX_ROWS: usize = 512;

/// The largest number of terms of an expression of the shape.
const MAX_TERMS: usize = 10;

/// The parts of the variance of the targets below which the shape removes
/// a term. Each value gives one expression.
const REMOVE_LIMITS: [f64; 2] = [1e-3, 1e-6];

/// The largest number of columns of the regressions of a ratio. 6 columns
/// give 22 terms, and 43 features for each leading term.
const MAX_RATIO_COLUMNS: usize = 6;

/// The largest number of rows of the regressions of a ratio.
const MAX_RATIO_ROWS: usize = 192;

/// The largest squared error of a ratio that the shape returns, as a part
/// of the variance of the targets. A ratio of two sums with many terms
/// approximates each smooth function, and such an approximation takes the
/// place of a better expression of a different shape. The limit is not
/// lower, because the loss of the correct ratio is the part of the
/// variance that is noise.
const MAX_RATIO_LOSS: f64 = 1e-3;

/// The largest squared error of a ratio of [`approximate_ratios`], as a
/// part of the variance of the targets.
const APPROXIMATE_RATIO_LOSS: f64 = 1e-2;

/// The number of ratios of [`approximate_ratios`].
const APPROXIMATE_RATIOS: usize = 3;

/// The largest number of columns in a term of a ratio.
const RATIO_TERM_SIZE: usize = 2;

/// Returns the number of terms of a ratio for the number of columns: 1,
/// each column and each pair.
fn ratio_term_count(columns: usize) -> usize {
    1 + columns + columns * columns.saturating_sub(1) / 2
}

/// Returns the number of terms of the regression for the number of
/// columns: 1, each column, each pair and each group of three.
fn term_count(columns: usize) -> usize {
    let pairs = columns * columns.saturating_sub(1) / 2;
    1 + columns + pairs + pairs * columns.saturating_sub(2) / 3
}

/// Returns the largest number of columns, at most [`MAX_COLUMNS`], for
/// which the regression has at least 2 rows for each term.
fn column_count(rows: usize) -> usize {
    (0..=MAX_COLUMNS)
        .rev()
        .find(|columns| 2 * term_count(*columns) <= rows)
        .unwrap_or(0)
}

/// Returns the product of the columns as a term.
fn product(columns: &[&Column<'_>]) -> Option<Term> {
    let node = columns
        .iter()
        .map(|column| column.variable())
        .reduce(|product, variable| product * variable)?;
    let rows = columns.first()?.values.len();
    let values = (0..rows)
        .map(|row| columns.iter().map(|column| column.values[row]).product())
        .collect();
    Some(Term { node, values })
}

/// Returns each term of the regression with the number of its columns: 1,
/// each column, each product of two different columns and each product of
/// three different columns.
fn terms(columns: &[Column<'_>], rows: usize) -> Vec<(Term, usize)> {
    let groups = columns.iter().enumerate().flat_map(|(i, x)| {
        let pairs = columns
            .iter()
            .enumerate()
            .skip(i + 1)
            .flat_map(move |(j, z)| {
                let triples = columns.iter().skip(j + 1).map(move |w| vec![x, z, w]);
                std::iter::once(vec![x, z]).chain(triples)
            });
        std::iter::once(vec![x]).chain(pairs)
    });
    std::iter::once((Term::one(rows), 0))
        .chain(groups.filter_map(|group| Some((product(&group)?, group.len()))))
        .filter(|(term, _)| term.is_finite())
        .collect()
}

/// Returns sums of products that approximate the targets, one for each
/// value of [`REMOVE_LIMITS`]. The list has no sum without a product,
/// because the initial population has the linear functions, and no sum
/// with more than [`MAX_TERMS`] terms.
pub(super) fn expressions(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = spaced_rows(batch.sample_count(), MAX_ROWS).collect();
    let columns = random_subset(
        real_columns(batch, |values| select(values, &rows)),
        column_count(rows.len()),
        rng,
    );
    let targets = select(targets, &rows);
    let (features, sizes): (Vec<Feature>, Vec<usize>) = terms(&columns, rows.len())
        .into_iter()
        .filter_map(|(term, size)| Some((Feature::new(&term, Use::Alone, &[])?, size)))
        .unzip();
    let regression = Regression::new(features, &targets);
    let mean = targets.iter().sum::<f64>() / targets.len().max(1) as f64;
    let variance: f64 = targets.iter().map(|y| (y - mean).powi(2)).sum();
    let selections = REMOVE_LIMITS
        .iter()
        .filter_map(|limit| regression.pruned(limit * variance))
        .filter(|selected| selected.len() <= MAX_TERMS)
        .filter(|selected| selected.iter().any(|i| sizes[*i] >= 2));
    selections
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

/// Returns the sum of the squares of the differences from the mean.
fn sum_of_squares(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
    values.iter().map(|v| (v - mean).powi(2)).sum()
}

/// Returns the ratios `p / (l + q)` for the leading term at `lead`, one for
/// each value of [`REMOVE_LIMITS`]. `p` and `q` are sums of the terms, and
/// `q` does not have the leading term. The list has no ratio whose `p` or
/// `q` has no term, and no ratio with more than [`MAX_TERMS`] terms.
fn ratios_with_lead(terms: &[Term], lead: usize, targets: &[f64]) -> Vec<Node> {
    let negative: Vec<f64> = targets.iter().map(|y| -y).collect();
    let scaled: Vec<f64> = targets
        .iter()
        .zip(&terms[lead].values)
        .map(|(y, l)| y * l)
        .collect();
    let numerator = terms
        .iter()
        .filter_map(|term| Feature::new(term, Use::Alone, &[]));
    let divisor = terms
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != lead)
        .filter_map(|(_, term)| Feature::new(term, Use::Multiplied, &negative));
    let regression = Regression::new(numerator.chain(divisor).collect(), &scaled);
    let variance = sum_of_squares(&scaled);
    REMOVE_LIMITS
        .iter()
        .filter_map(|limit| regression.pruned(limit * variance))
        .filter(|selected| selected.len() <= MAX_TERMS)
        .filter_map(|selected| {
            let p = regression.sum(&selected, Use::Alone, 1.0)?;
            let q = regression.sum(&selected, Use::Multiplied, 1.0)?;
            Some(Binary::div(p, terms[lead].node.clone() + q).into())
        })
        .collect()
}

/// Returns the best ratio of two sums of products that is almost equal to
/// the targets, or no expression if no leading term gives a ratio with a
/// loss of at most [`MAX_RATIO_LOSS`]. The loss is the squared error over
/// the rows of the batch, as a part of the variance of the targets. The
/// best ratio has the smallest sum of the loss and the cost of its nodes.
pub(super) fn ratios(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    ratios_within(batch, MAX_RATIO_LOSS, 1, rng)
}

/// Returns at most 3 ratios of two sums of products with a loss of at most
/// 1e-2 of the variance of the targets, the best first.
///
/// The targets of `Shapes` have errors if the other constants of the
/// output are not exact. A ratio with the correct terms then has a loss
/// that is more than [`MAX_RATIO_LOSS`]. The caller must fit the constants
/// of the output with the ratio, and keep the ratio only if the output is
/// then exact.
pub(super) fn approximate_ratios(batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    ratios_within(batch, APPROXIMATE_RATIO_LOSS, APPROXIMATE_RATIOS, rng)
}

/// Returns at most `count` ratios of two sums of products with a loss of
/// at most `max_loss`, in the order of the sum of the loss and the cost of
/// the nodes.
fn ratios_within(batch: &Batch, max_loss: f64, count: usize, rng: &mut SearchRng) -> Vec<Node> {
    let Some(all_targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = spaced_rows(batch.sample_count(), MAX_RATIO_ROWS).collect();
    // Each leading term gives one regression with a feature for each term
    // of `p` and of `q`. The regression needs 2 rows for each feature.
    let column_limit = (0..=MAX_RATIO_COLUMNS)
        .rev()
        .find(|columns| 4 * ratio_term_count(*columns) <= rows.len())
        .unwrap_or(0);
    let columns = random_subset(
        real_columns(batch, |values| select(values, &rows)),
        column_limit,
        rng,
    );
    if columns.is_empty() {
        return Vec::new();
    }
    let terms: Vec<Term> = terms(&columns, rows.len())
        .into_iter()
        .filter(|(_, size)| *size <= RATIO_TERM_SIZE)
        .map(|(term, _)| term)
        .collect();
    let targets = select(all_targets, &rows);
    let variance = sum_of_squares(all_targets);
    let score = |node: &Node| -> Option<f64> {
        let error: f64 = all_values(node, batch)?
            .iter()
            .zip(all_targets)
            .map(|(value, y)| (value - y).powi(2))
            .sum();
        let loss = error / variance;
        (loss <= max_loss).then(|| loss + node_cost(node))
    };
    let plain = (0..terms.len()).flat_map(|lead| ratios_with_lead(&terms, lead, &targets));
    // If each target is positive, the targets can be the square root of a
    // ratio. The ratio is then equal to the squares of the targets.
    let squares: Vec<f64> = targets.iter().map(|y| y * y).collect();
    let roots = all_targets
        .iter()
        .all(|y| *y > 0.0)
        .then(|| (0..terms.len()).flat_map(|lead| ratios_with_lead(&terms, lead, &squares)))
        .into_iter()
        .flatten()
        .map(|ratio| Binary::root(ratio, Node::constant(2)).into());
    let mut found: Vec<(f64, Node)> = plain
        .chain(roots)
        .filter_map(|node| Some((score(&node)?, node)))
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.dedup_by(|a, b| a.1 == b.1);
    found
        .into_iter()
        .map(|(_, node)| node)
        .take(count)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate::Candidate;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::{Evaluation, all_values};
    use crate::expr::uses_variable;
    use rand::{RngExt, SeedableRng};

    /// The names of the columns of [`batch`].
    const NAMES: [&str; 9] = ["a", "b", "c", "d", "e", "f", "g", "h", "k"];

    /// Returns a batch with 400 random rows, 9 columns with values from -2
    /// to 2, and the targets of `f`.
    fn batch(f: impl Fn(&[f64; 9]) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: Vec<[f64; 9]> = (0..400)
            .map(|_| [(); 9].map(|()| rng.random_range(-2.0..2.0)))
            .collect();
        let column = |i: usize| rows.iter().map(|row| row[i]).collect::<Vec<f64>>();
        Batch::new(NAMES.into_iter().zip((0..9).map(column)))
            .unwrap()
            .with_targets(rows.iter().map(f).collect())
            .unwrap()
    }

    /// Returns the largest error of the first expression over the rows, or
    /// `None` if the shape returns no expression.
    fn largest_error(batch: &Batch) -> Option<f64> {
        let mut rng = SearchRng::seed_from_u64(2);
        let node = expressions(batch, &mut rng).into_iter().next()?;
        let values = all_values(&node, batch).unwrap();
        let errors = values.iter().zip(batch.targets().unwrap());
        Some(errors.fold(0.0, |m: f64, (v, y)| m.max((v - y).abs())))
    }

    #[test]
    fn the_term_count_is_the_number_of_terms() {
        let batch = batch(|_| 0.0);
        let columns = real_columns(&batch, <[f64]>::to_vec);
        (0..=9).for_each(|count| {
            assert_eq!(terms(&columns[..count], 400).len(), term_count(count));
        });
    }

    #[test]
    fn finds_the_determinant_of_3_columns() {
        let batch = batch(|[a, b, c, d, e, f, g, h, k]| {
            a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
        });
        assert!(largest_error(&batch).unwrap() < 1e-9);
    }

    #[test]
    fn finds_a_sum_of_products_of_different_sizes() {
        let batch = batch(|[a, b, c, d, ..]| 2.0 * a * b * c - 0.5 * c * d + 3.0 * a + 1.0);
        assert!(largest_error(&batch).unwrap() < 1e-9);
    }

    #[test]
    fn returns_nothing_for_a_linear_function() {
        assert!(largest_error(&batch(|[a, b, ..]| 2.0 * a - b + 1.0)).is_none());
    }

    #[test]
    fn uses_the_value_of_a_trunk_expression_as_a_column() {
        // The output is `t0 * x * z + 2 * z` with `t0 = root(x + 5, 2)`.
        // No sum of products of `x` and `z` alone is equal to it.
        let rows: Vec<String> = (0..40)
            .map(|i| {
                let (x, z) = (f64::from(i % 8) - 3.5, f64::from(i / 8) - 2.0);
                format!("{x},{z},{}", (x + 5.0).sqrt() * x * z + 2.0 * z)
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("x,z,y\n{}", rows.join("\n"));
        let table = read_csv(text.as_bytes(), &options).unwrap();
        let candidate = Candidate::parse("t0 = root(x + 5, 2)\ny = t0", &table).unwrap();
        let evaluation = Evaluation::new(&table);
        let batches = evaluation.batches(&candidate).unwrap();
        let mut rng = SearchRng::seed_from_u64(2);
        let node = expressions(&batches[0], &mut rng)
            .into_iter()
            .next()
            .unwrap();
        assert!(uses_variable(&node, "t0"), "{node}");
        let values = all_values(&node, &batches[0]).unwrap();
        let errors = values.iter().zip(batches[0].targets().unwrap());
        assert!(errors.fold(0.0, |m: f64, (v, y)| m.max((v - y).abs())) < 1e-9);
    }

    /// Returns the largest error of the ratio over the rows, or `None` if
    /// the shape returns no ratio.
    fn largest_ratio_error(batch: &Batch) -> Option<f64> {
        let mut rng = SearchRng::seed_from_u64(2);
        let node = ratios(batch, &mut rng).into_iter().next()?;
        let values = all_values(&node, batch).unwrap();
        let errors = values.iter().zip(batch.targets().unwrap());
        Some(errors.fold(0.0, |m: f64, (v, y)| m.max((v - y).abs())))
    }

    /// Returns a batch with 300 random rows, the columns `a` to `f` with
    /// values from 0.5 to 2.5, and the targets of `f`.
    fn positive_batch(f: impl Fn(&[f64; 6]) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: Vec<[f64; 6]> = (0..300)
            .map(|_| [(); 6].map(|()| rng.random_range(0.5..2.5)))
            .collect();
        let column = |i: usize| rows.iter().map(|row| row[i]).collect::<Vec<f64>>();
        Batch::new(NAMES.into_iter().take(6).zip((0..6).map(column)))
            .unwrap()
            .with_targets(rows.iter().map(f).collect())
            .unwrap()
    }

    #[test]
    fn finds_the_solution_of_two_equations() {
        // The divisor is at least 1.25 for these columns.
        let batch = positive_batch(|[a, b, c, d, e, f]| (e * d - b * f) / (a * d + b * c + 1.0));
        assert!(largest_ratio_error(&batch).unwrap() < 1e-8);
    }

    #[test]
    fn finds_a_ratio_with_a_divisor_that_has_no_constant() {
        let batch = positive_batch(|[a, b, c, d, e, f]| (e * d - b * f) / (a * d + 2.0 * b * c));
        assert!(largest_ratio_error(&batch).unwrap() < 1e-8);
    }

    #[test]
    fn finds_the_square_root_of_a_ratio() {
        let batch = positive_batch(|[a, b, c, ..]| (a / (1.0 + b) + c).sqrt());
        assert!(largest_ratio_error(&batch).unwrap() < 1e-8);
    }

    #[test]
    fn approximate_ratios_have_the_columns_of_the_ratio_for_targets_with_errors() {
        // Each target has an error of at most 1% of its value.
        let batch = positive_batch(|[a, b, c, d, ..]| {
            (a + c + b * c) / (1.0 + b) * (1.0 + 0.01 * (d - 1.5))
        });
        let mut rng = SearchRng::seed_from_u64(2);
        // The best ratio has only the columns of the ratio, and not `d`.
        let best = approximate_ratios(&batch, &mut rng)
            .into_iter()
            .next()
            .unwrap();
        assert!(!uses_variable(&best, "d"), "{best}");
        let values = all_values(&best, &batch).unwrap();
        let errors = values.iter().zip(batch.targets().unwrap());
        assert!(errors.fold(0.0, |m: f64, (v, y)| m.max((v / y - 1.0).abs())) < 0.02);
    }

    #[test]
    fn returns_no_ratio_without_targets() {
        let batch = Batch::new([("a", vec![1.0, 2.0, 3.0])]).unwrap();
        let mut rng = SearchRng::seed_from_u64(2);
        assert!(ratios(&batch, &mut rng).is_empty());
    }

    #[test]
    fn returns_nothing_with_too_few_rows_for_one_column() {
        let batch = Batch::new([("a", vec![1.0, 2.0, 3.0])])
            .unwrap()
            .with_targets(vec![1.0, 4.0, 9.0])
            .unwrap();
        let mut rng = SearchRng::seed_from_u64(2);
        assert!(expressions(&batch, &mut rng).is_empty());
    }
}
