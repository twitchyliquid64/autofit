//! The scaled shape: a table over a category column times a term of the
//! real columns, `e[c] * g(x)`. The table gives each category its own
//! scale of the term.

use minicas::core::ast::{Binary, Embed, Node};
use minicas::stats::Batch;

use super::regression::{Term, roots, terms};
use crate::mutate::constant;

/// The largest number of expressions that the shape returns.
const MAX_RESULTS: usize = 2;

/// The smallest sum of the squares of a term over the rows of one category.
/// A term with a smaller sum gives no scale for that category.
const MIN_SQUARES: f64 = 1e-12;

/// A category column of the batch: its name and the position of the
/// category of each row.
struct Categories<'a> {
    name: &'a str,
    ty: minicas::core::EnumTy,
    positions: Vec<usize>,
}

/// Returns the category columns of the batch.
fn categories(batch: &Batch) -> Vec<Categories<'_>> {
    batch
        .names()
        .filter_map(|name| {
            let variants: Vec<_> = batch.categories(name)?.collect();
            let ty = variants.first()?.ty().clone();
            let positions = variants.iter().map(|variant| variant.index()).collect();
            Some(Categories {
                name,
                ty,
                positions,
            })
        })
        .collect()
}

/// Returns the scale of the term for each category that fits the targets
/// with the least squares, and the sum of the squares of the residuals.
fn fit(term: &Term, categories: &Categories<'_>, targets: &[f64]) -> Option<(Vec<f64>, f64)> {
    let count = categories.ty.len();
    // The sums of `g * y` and of `g * g` for each category.
    let (products, squares) = categories
        .positions
        .iter()
        .zip(&term.values)
        .zip(targets)
        .fold(
            (vec![0.0; count], vec![0.0; count]),
            |(mut products, mut squares), ((&position, g), y)| {
                products[position] += g * y;
                squares[position] += g * g;
                (products, squares)
            },
        );
    let scales: Vec<f64> = products
        .iter()
        .zip(&squares)
        .map(|(product, square)| (*square > MIN_SQUARES).then(|| product / square))
        .collect::<Option<_>>()?;
    let error = categories
        .positions
        .iter()
        .zip(&term.values)
        .zip(targets)
        .map(|((&position, g), y)| (y - scales[position] * g).powi(2))
        .sum::<f64>();
    error.is_finite().then_some((scales, error))
}

/// Returns expressions `e[c] * g(x)` that approximate the targets of the
/// batch, the best one first. `c` is a category column and `g` is a term of
/// the real columns: 1, a column, its square, its inverse, a product or a
/// quotient of two columns, or a root of positive columns.
pub(super) fn expressions(batch: &Batch) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let columns: Vec<(&str, Vec<f64>)> = batch
        .names()
        .filter_map(|name| Some((name, batch.column(name)?.to_vec())))
        .collect();
    let rows = batch.sample_count();
    let all: Vec<Term> = terms(&columns, rows)
        .into_iter()
        .chain(roots(&columns))
        .filter(|term| term.values.iter().all(|v| v.is_finite()))
        .collect();
    let mut found: Vec<(f64, Node)> = categories(batch)
        .iter()
        .flat_map(|categories| {
            all.iter().filter_map(move |term| {
                let (scales, error) = fit(term, categories, targets)?;
                let table = Embed::new(
                    categories.name,
                    categories.ty.clone(),
                    scales.into_iter().map(constant),
                )
                .ok()?;
                let node: Node = Binary::mul(Node::from(table), term.node.clone()).into();
                Some((error, node))
            })
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found
        .into_iter()
        .take(MAX_RESULTS)
        .map(|(_, node)| node)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::values;
    use crate::rng::SearchRng;
    use rand::{RngExt, SeedableRng};

    /// The scale of each category of the column `kind`.
    const SCALES: [(&str, f64); 3] = [("P", 1.0), ("Q", 3.0), ("R", -2.0)];

    /// Returns a batch of 90 random rows with the columns `a` and `b` in
    /// `[0.5, 4)`, the category column `kind` and the target
    /// `scale(kind) * f(a, b)`.
    fn batch(f: impl Fn(f64, f64) -> f64) -> Batch {
        let mut rng = SearchRng::seed_from_u64(1);
        let rows: String = (0..90)
            .map(|row| {
                let (a, b) = (rng.random_range(0.5..4.0), rng.random_range(0.5..4.0));
                let (kind, scale) = SCALES[row % SCALES.len()];
                format!("{a},{b},{kind},{}\n", scale * f(a, b))
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("a,b,kind,y\n{rows}");
        read_csv(text.as_bytes(), &options)
            .unwrap()
            .batch_for(Some(0), &[])
            .unwrap()
    }

    /// Returns the mean squared error of the first expression over the
    /// batch.
    fn first_error(batch: &Batch) -> f64 {
        let targets = batch.targets().unwrap();
        let node = expressions(batch).into_iter().next().unwrap();
        values(&node, batch)
            .into_iter()
            .zip(targets)
            .map(|(value, y)| (value.unwrap() - y).powi(2))
            .sum::<f64>()
            / targets.len() as f64
    }

    #[test]
    fn finds_a_scale_for_each_category_of_a_root() {
        let error = first_error(&batch(|a, _| a.sqrt()));
        assert!(error < 1e-12, "{error}");
    }

    #[test]
    fn finds_a_scale_for_each_category_of_a_quotient() {
        let error = first_error(&batch(|a, b| a / b));
        assert!(error < 1e-12, "{error}");
    }

    #[test]
    fn returns_nothing_without_a_category_column() {
        let batch = Batch::new([("a", vec![1.0, 2.0])])
            .unwrap()
            .with_targets(vec![1.0, 2.0])
            .unwrap();
        assert!(expressions(&batch).is_empty());
    }
}
