//! The shape of a sum of products: a constant plus terms `c * x`,
//! `c * x * z` and `c * x * z * w`, where the columns of a term are
//! different. A determinant and a volume have this shape.
//!
//! One linear regression on all such terms gives the constants. The shape
//! then removes the terms that explain almost nothing. The forward
//! selection of `Ratio` does not find these sums, because it has no
//! products of three columns and proposes at most 4 terms.

use minicas::core::ast::Node;
use minicas::stats::Batch;

use super::regression::{Feature, Regression, Term, Use};
use super::sample::{Column, random_subset, real_columns, select, spaced_rows};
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
