//! The rows and the columns of a batch that the regressions of the
//! strategies use.

use minicas::core::ast::Node;
use minicas::stats::Batch;
use rand::seq::SliceRandom;

use crate::rng::SearchRng;

/// The largest number of rows of [`sampled_rows`].
const MAX_ROWS: usize = 128;

/// The largest number of rows that a strategy uses to fit a new part of a
/// candidate.
///
/// The time of such a fit increases in proportion to the number of rows,
/// and one job runs on one thread, so on a large table a few jobs set the
/// time of a round. The post-processing fits and scores each new candidate
/// on the table, so the rows of the strategy only select the candidates.
/// A table with fewer rows is used whole.
pub(super) const MAX_FIT_ROWS: usize = 16384;

/// Returns at most `max` of `count` rows, at equal distances.
pub(super) fn spaced_rows(count: usize, max: usize) -> impl Iterator<Item = usize> + Clone {
    (0..count).step_by(count.div_ceil(max).max(1))
}

/// Returns at most 128 rows at equal distances.
pub(super) fn sampled_rows(count: usize) -> impl Iterator<Item = usize> + Clone {
    spaced_rows(count, MAX_ROWS)
}

/// Returns the values at the rows.
pub(super) fn select(values: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|row| values[*row]).collect()
}

/// A real column: its name and its values.
#[derive(Debug, Clone)]
pub(super) struct Column<'a> {
    pub(super) name: &'a str,
    pub(super) values: Vec<f64>,
}

impl Column<'_> {
    /// Returns the variable of the column.
    pub(super) fn variable(&self) -> Node {
        Node::var(self.name)
    }

    /// Returns `f` of each value.
    pub(super) fn map(&self, f: impl Fn(f64) -> f64) -> Vec<f64> {
        self.values.iter().map(|v| f(*v)).collect()
    }

    /// Returns `f` of each value and the value of the other column in the
    /// same row.
    pub(super) fn zip(&self, other: &Self, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
        let pairs = self.values.iter().zip(&other.values);
        pairs.map(|(a, b)| f(*a, *b)).collect()
    }

    /// Returns true if each value is more than 0.
    pub(super) fn is_positive(&self) -> bool {
        self.values.iter().all(|v| *v > 0.0)
    }
}

/// Returns the real columns of the batch. `sample` gives the values of a
/// column that the caller uses, for example the values at some rows.
pub(super) fn real_columns<'a>(
    batch: &'a Batch,
    sample: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<Column<'a>> {
    batch
        .names()
        .filter_map(|name| {
            let values = sample(batch.column(name)?);
            Some(Column { name, values })
        })
        .collect()
}

/// Returns at most `count` of the items, chosen at random, in a random
/// order.
pub(super) fn random_subset<T>(mut items: Vec<T>, count: usize, rng: &mut SearchRng) -> Vec<T> {
    items.shuffle(rng);
    items.truncate(count);
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn spaced_rows_are_at_most_the_largest_number() {
        assert_eq!(spaced_rows(5, 8).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        assert_eq!(spaced_rows(10, 4).collect::<Vec<_>>(), [0, 3, 6, 9]);
        assert_eq!(sampled_rows(1000).count(), 125);
        assert_eq!(spaced_rows(0, 4).count(), 0);
    }

    #[test]
    fn a_random_subset_has_distinct_items_of_the_list() {
        let mut rng = SearchRng::seed_from_u64(0);
        let mut subset = random_subset(vec![1, 2, 3, 4, 5], 3, &mut rng);
        subset.sort_unstable();
        subset.dedup();
        assert_eq!(subset.len(), 3);
        assert!(subset.iter().all(|item| (1..=5).contains(item)));
    }
}
