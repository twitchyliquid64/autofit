//! The number of rows that the strategies use. See [`statistics_rows`].

use std::collections::BTreeSet;

use minicas::core::Variant;
use rayon::prelude::*;

use crate::table::{Table, Values};

/// The smallest number of rows that the strategies use, for each variable
/// of the table. See [`variables`]. With fewer rows the search finds fewer
/// of the problems with nested operations or with waves, also if the
/// statistics of the rows agree with the table (`EXPERIMENTS.md`).
const ROWS_PER_VARIABLE: usize = 2048;

/// The largest number of rows that the strategies use, if the table has
/// more rows. The time and the memory of a job of a strategy increase in
/// proportion to the number of rows.
const MAX_ROWS: usize = 65_536;

/// The part of the samples below the low tail value of a quantity. The
/// same part is above the high tail value.
const TAIL: f64 = 0.01;

/// The largest difference between the rows and the table for a mean, a
/// standard deviation and a correlation. The unit of the difference of a
/// mean is the standard deviation of the quantity in the table. The
/// difference of a standard deviation is relative.
const TOLERANCE: f64 = 0.05;

/// The largest difference between the rows and the table for a tail
/// value. The unit is the standard deviation of the quantity in the
/// table. A tail value has more sampling error than a mean.
const TAIL_TOLERANCE: f64 = 0.25;

/// The smallest number of samples of each category in the rows that the
/// strategies use. A category with fewer samples in the table has all its
/// samples.
const MIN_CATEGORY_SAMPLES: usize = 64;

/// The number of rows in one sum of the moments. The sums are added in
/// the order of the rows, so the result does not depend on the number of
/// threads.
const MOMENT_ROWS: usize = 8192;

/// A real quantity of the table with one value for each sample. A sample
/// is a row, or a slot of a row for a table with slots.
enum Real<'a> {
    /// A real input column that is not a slot column, or an output
    /// column. All slots of a row have the value of the row.
    Row(&'a [f64]),
    /// A real stem, with the column of each slot.
    Slots(Vec<&'a [f64]>),
}

impl Real<'_> {
    /// Returns the value of the quantity for the slot of the row.
    fn value(&self, row: usize, slot: usize) -> f64 {
        match self {
            Self::Row(values) => values[row],
            Self::Slots(columns) => columns[slot][row],
        }
    }

    /// Returns the values of the quantity at the rows. A quantity of the
    /// row has one value for each row.
    fn values(&self, rows: &[usize]) -> Vec<f64> {
        match self {
            Self::Row(values) => rows.iter().map(|row| values[*row]).collect(),
            Self::Slots(columns) => (columns.iter())
                .flat_map(|column| rows.iter().map(|row| column[*row]))
                .collect(),
        }
    }
}

/// One category of a category variable.
struct Category<'a> {
    /// The column of the variable, or the column of each slot for a stem.
    columns: Vec<&'a [Variant]>,
    name: &'a str,
}

impl Category<'_> {
    /// Returns the number of samples of the row that have the category.
    fn samples(&self, row: usize) -> usize {
        (self.columns.iter())
            .filter(|column| column[row].name() == self.name)
            .count()
    }

    /// Returns the rows to add to `rows` for this category: no rows if
    /// `rows` have at least [`MIN_CATEGORY_SAMPLES`] samples of the
    /// category, else that number of the rows of the table that have the
    /// category, at equal distances, or all of them if they are fewer.
    fn more_rows(&self, rows: &[usize], table_rows: usize) -> Vec<usize> {
        let samples: usize = rows.iter().map(|row| self.samples(*row)).sum();
        if samples >= MIN_CATEGORY_SAMPLES {
            return Vec::new();
        }
        let with: Vec<usize> = (0..table_rows)
            .filter(|row| self.samples(*row) > 0)
            .collect();
        let count = with.len().min(MIN_CATEGORY_SAMPLES);
        (0..count).map(|i| with[i * with.len() / count]).collect()
    }
}

/// Returns the number of variables of the table: the stems, and the input
/// columns that are not slot columns. The slot columns of a stem are one
/// variable, because a trunk expression uses the samples of all slots
/// together.
fn variables(table: &Table) -> usize {
    let slot_columns: usize = table.stems().iter().map(|stem| stem.columns().len()).sum();
    table.inputs().len() - slot_columns + table.stems().len()
}

/// Returns the columns of each variable of the table: one column for an
/// input column that is not a slot column, and the column of each slot
/// for a stem.
fn variable_columns(table: &Table) -> impl Iterator<Item = Vec<&Values>> {
    let is_slot_column =
        |index: usize| (table.stems().iter()).any(|stem| stem.columns().contains(&index));
    let of_rows = (table.inputs().iter().enumerate())
        .filter(move |(index, _)| !is_slot_column(*index))
        .map(|(_, input)| vec![input.values()]);
    let of_stems = (table.stems().iter()).map(|stem| {
        (stem.columns().iter())
            .map(|index| table.inputs()[*index].values())
            .collect()
    });
    of_rows.chain(of_stems)
}

/// Returns the real quantities of the table: each real variable and each
/// output.
fn reals(table: &Table) -> Vec<Real<'_>> {
    let variables = variable_columns(table).filter_map(|columns| {
        let columns: Vec<&[f64]> = (columns.iter())
            .filter_map(|values| match values {
                Values::Real(values) => Some(values.as_slice()),
                Values::Category { .. } => None,
            })
            .collect();
        match columns.as_slice() {
            [] => None,
            [column] => Some(Real::Row(column)),
            _ => Some(Real::Slots(columns)),
        }
    });
    let outputs = (table.outputs().iter()).map(|output| Real::Row(output.values()));
    variables.chain(outputs).collect()
}

/// Returns each category of each category variable of the table.
fn categories(table: &Table) -> Vec<Category<'_>> {
    variable_columns(table)
        .flat_map(|columns| {
            let variants: Vec<&[Variant]> = (columns.iter())
                .filter_map(|values| match values {
                    Values::Category { variants, .. } => Some(variants.as_slice()),
                    Values::Real(_) => None,
                })
                .collect();
            // The columns of a stem can have different types. Each type
            // has a part of the categories of the stem.
            let names: BTreeSet<&str> = (columns.iter())
                .filter_map(|values| match values {
                    Values::Category { ty, .. } => Some(ty.names()),
                    Values::Real(_) => None,
                })
                .flatten()
                .collect();
            names.into_iter().map(move |name| Category {
                columns: variants.clone(),
                name,
            })
        })
        .collect()
}

/// The sums of the values of the quantities and of the products of each
/// pair of quantities, over some samples.
struct Moments {
    samples: f64,
    sums: Vec<f64>,
    /// The sum of the product of quantity `i` and quantity `j`, for each
    /// `j` from 0 to `i`, in the order of `i`.
    products: Vec<f64>,
}

impl Moments {
    /// Returns the moments of no samples of `count` quantities.
    fn zero(count: usize) -> Self {
        Self {
            samples: 0.0,
            sums: vec![0.0; count],
            products: vec![0.0; count * (count + 1) / 2],
        }
    }

    /// Adds one sample with the value of each quantity.
    fn add(&mut self, values: &[f64]) {
        self.samples += 1.0;
        (self.sums.iter_mut().zip(values)).for_each(|(sum, value)| *sum += value);
        let pairs =
            (values.iter().enumerate()).flat_map(|(i, a)| values[..=i].iter().map(move |b| a * b));
        (self.products.iter_mut().zip(pairs)).for_each(|(sum, product)| *sum += product);
    }

    /// Returns the moments of the samples of both.
    fn merge(mut self, other: &Self) -> Self {
        self.samples += other.samples;
        (self.sums.iter_mut().zip(&other.sums)).for_each(|(sum, value)| *sum += value);
        (self.products.iter_mut().zip(&other.products)).for_each(|(sum, value)| *sum += value);
        self
    }

    /// Returns the moments of the quantities over each slot of the rows.
    fn of(quantities: &[Real], rows: &[usize], slots: usize) -> Self {
        let count = quantities.len();
        rows.par_chunks(MOMENT_ROWS)
            .map(|rows| {
                let samples =
                    (rows.iter()).flat_map(|row| (0..slots).map(move |slot| (*row, slot)));
                let start = (Self::zero(count), vec![0.0; count]);
                samples
                    .fold(start, |(mut moments, mut values), (row, slot)| {
                        (values.iter_mut().zip(quantities))
                            .for_each(|(value, quantity)| *value = quantity.value(row, slot));
                        moments.add(&values);
                        (moments, values)
                    })
                    .0
            })
            .collect::<Vec<_>>()
            .iter()
            .fold(Self::zero(count), Self::merge)
    }
}

/// The statistics of the real quantities over some rows of a table.
struct Summary {
    means: Vec<f64>,
    /// The standard deviation of each quantity.
    deviations: Vec<f64>,
    /// The correlation of quantity `i` and quantity `j`, for each `j`
    /// below `i`, in the order of `i`. The correlation with a quantity
    /// that has one value is 0.
    correlations: Vec<f64>,
    /// The low and the high tail value of each quantity: the values with
    /// the part [`TAIL`] of the samples below and above.
    tails: Vec<(f64, f64)>,
}

impl Summary {
    /// Returns the statistics of the quantities over the rows.
    fn of(quantities: &[Real], rows: &[usize], slots: usize) -> Self {
        let moments = Moments::of(quantities, rows, slots);
        let means: Vec<f64> = (moments.sums.iter())
            .map(|sum| sum / moments.samples)
            .collect();
        let pairs = (0..quantities.len()).flat_map(|i| (0..=i).map(move |j| (i, j)));
        let covariances: Vec<(usize, usize, f64)> = pairs
            .zip(&moments.products)
            .map(|((i, j), product)| (i, j, product / moments.samples - means[i] * means[j]))
            .collect();
        let deviations: Vec<f64> = (covariances.iter())
            .filter(|(i, j, _)| i == j)
            .map(|(_, _, variance)| variance.max(0.0).sqrt())
            .collect();
        let correlations = (covariances.iter())
            .filter(|(i, j, _)| i != j)
            .map(|(i, j, covariance)| {
                let scale = deviations[*i] * deviations[*j];
                if scale > 0.0 { covariance / scale } else { 0.0 }
            })
            .collect();
        let tails = quantities
            .par_iter()
            .map(|quantity| {
                let mut values = quantity.values(rows);
                let low = (TAIL * values.len() as f64) as usize;
                let high = values.len() - 1 - low;
                let low = *values.select_nth_unstable_by(low, f64::total_cmp).1;
                let high = *values.select_nth_unstable_by(high, f64::total_cmp).1;
                (low, high)
            })
            .collect();
        Self {
            means,
            deviations,
            correlations,
            tails,
        }
    }

    /// Returns `true` if each statistic of `rows` is within the tolerance
    /// of the statistic of this summary. See [`TOLERANCE`] and
    /// [`TAIL_TOLERANCE`].
    fn has_representation(&self, rows: &Self) -> bool {
        // A quantity with one value in the table has the same value in
        // the rows, so the difference is 0 and the deviation is not used.
        let scaled = |difference: f64, deviation: f64| {
            if difference == 0.0 {
                0.0
            } else {
                difference.abs() / deviation
            }
        };
        let means = (self.means.iter().zip(&rows.means))
            .zip(&self.deviations)
            .map(|((whole, rows), deviation)| scaled(whole - rows, *deviation));
        let deviations = (self.deviations.iter().zip(&rows.deviations))
            .map(|(whole, rows)| scaled(whole - rows, *whole));
        let correlations = (self.correlations.iter().zip(&rows.correlations))
            .map(|(whole, rows)| (whole - rows).abs());
        let mut tails = (self.tails.iter().zip(&rows.tails))
            .zip(&self.deviations)
            .flat_map(|(((low, high), (rows_low, rows_high)), deviation)| {
                [
                    scaled(low - rows_low, *deviation),
                    scaled(high - rows_high, *deviation),
                ]
            });
        (means.chain(deviations).chain(correlations)).all(|difference| difference <= TOLERANCE)
            && tails.all(|difference| difference <= TAIL_TOLERANCE)
    }
}

/// Returns the indices of the rows that the strategies use, in increasing
/// order, or `None` if they use all rows.
///
/// The rows are a number of rows at equal distances, plus rows for the
/// categories. The first number is [`ROWS_PER_VARIABLE`] for each
/// variable of the table. The number becomes two times larger until the
/// rows represent the table, and it is at most [`MAX_ROWS`].
///
/// Each category of each category variable has at least
/// [`MIN_CATEGORY_SAMPLES`] samples in the rows, or all its samples. Rows
/// at equal distances have few samples of a category that is not frequent,
/// so more rows with that category are added.
///
/// The rows represent the table if these statistics of the rows agree
/// with the statistics of all rows: the mean, the standard deviation and
/// the two tail values of each real variable and each output, and the
/// correlation of each pair of them. The statistics do not use the
/// weights of the rows.
pub(crate) fn statistics_rows(table: &Table) -> Option<Vec<usize>> {
    let first = ROWS_PER_VARIABLE * variables(table);
    if table.rows() <= first {
        return None;
    }
    let reals = reals(table);
    let categories = categories(table);
    let slots = table.slot_count().unwrap_or(1);
    let summary = |rows: &[usize]| Summary::of(&reals, rows, slots);
    let whole = summary(&(0..table.rows()).collect::<Vec<_>>());
    let rows_of = |count: usize| -> Vec<usize> {
        let rows = table.subsample_rows(count);
        let more: Vec<Vec<usize>> = (categories.par_iter())
            .map(|category| category.more_rows(&rows, table.rows()))
            .collect();
        let all: BTreeSet<usize> = rows.into_iter().chain(more.into_iter().flatten()).collect();
        all.into_iter().collect()
    };
    let limit = table.rows().min(MAX_ROWS + 1);
    let counts = || std::iter::successors(Some(first), |rows| Some(2 * rows));
    counts()
        .take_while(|count| *count < limit)
        .map(rows_of)
        .find(|rows| whole.has_representation(&summary(rows)))
        .or_else(|| (table.rows() > MAX_ROWS).then(|| rows_of(MAX_ROWS)))
}

#[cfg(test)]
mod tests {
    use minicas::core::EnumTy;

    use super::*;
    use crate::table::{Input, Output};

    /// Returns a value in the range from 0 to 1 for the index. The values
    /// of adjacent indices have no relation.
    fn noise(index: usize) -> f64 {
        (index as f64 * 0.618_033_988_749_895).fract()
    }

    fn table(x: Vec<f64>) -> Table {
        let y = x.iter().map(|x| 2.0 * x).collect();
        Table::new(
            vec![Input::new("x", Values::Real(x))],
            vec![Output::new("y", y)],
        )
        .unwrap()
    }

    #[test]
    fn a_table_with_few_rows_gives_all_rows() {
        let table = table((0..ROWS_PER_VARIABLE).map(noise).collect());
        assert_eq!(statistics_rows(&table), None);
    }

    #[test]
    fn rows_that_represent_the_table_are_the_first_number_of_rows() {
        let table = table((0..100_000).map(noise).collect());
        let rows = statistics_rows(&table).unwrap();
        assert_eq!(rows.len(), ROWS_PER_VARIABLE);
    }

    #[test]
    fn a_table_with_a_few_large_values_gives_more_rows() {
        // One row in 7000 has a large value. The first number of rows has
        // too few of these rows for the standard deviation of the table.
        let x = (0..100_000).map(|index| {
            let scale = if index % 7000 == 1 { 100.0 } else { 1.0 };
            scale * noise(index)
        });
        let rows = statistics_rows(&table(x.collect())).unwrap();
        assert!(rows.len() > ROWS_PER_VARIABLE);
    }

    #[test]
    fn the_rows_are_at_most_the_largest_number() {
        // The table has one large value, which no rows at equal distances
        // have.
        let x = (0..4 * MAX_ROWS).map(|index| {
            let scale = if index == 1 { 1e6 } else { 1.0 };
            scale * noise(index)
        });
        let rows = statistics_rows(&table(x.collect())).unwrap();
        assert_eq!(rows.len(), MAX_ROWS);
    }

    #[test]
    fn a_category_with_few_rows_has_more_rows() {
        let count = 400_000;
        let ty = EnumTy::new(["common", "rare"]).unwrap();
        // The rows at equal distances have only a few of the 400 rows of
        // `rare`.
        let is_rare = |index: usize| index % 1000 == 1;
        let variants = (0..count)
            .map(|index| if is_rare(index) { "rare" } else { "common" })
            .map(|name| ty.variant(name).unwrap())
            .collect();
        let kind = Input::new("kind", Values::Category { ty, variants });
        let x = Input::new("x", Values::Real((0..count).map(noise).collect()));
        let y = Output::new("y", (0..count).map(noise).collect());
        let table = Table::new(vec![kind, x], vec![y]).unwrap();
        let rows = statistics_rows(&table).unwrap();
        let rare = rows.iter().filter(|row| is_rare(**row)).count();
        assert!((MIN_CATEGORY_SAMPLES..400).contains(&rare));
        assert!(rows.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
