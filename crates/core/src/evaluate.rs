//! The evaluation of a candidate over a table: the batches of each
//! output, the loss, and the validity checks.

use std::borrow::Cow;

use minicas::core::ast::Node;
use minicas::stats::{Batch, BatchTrace, Pass, Program};
use rayon::prelude::*;

use crate::candidate::{Candidate, Model, trunk_name};
use crate::error::ModelError;
use crate::table::{Table, Values, is_trunk_name};

/// The reason that a candidate is not valid for a table.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Invalid {
    /// A trunk expression uses a trunk expression that it cannot use: a
    /// later one, or any one if the expression is not of the slot level.
    #[error("a trunk expression uses a trunk expression that it cannot use")]
    TrunkUse,
    /// A trunk expression has no real value for a row.
    #[error("the trunk expression `t{trunk}` has no real value for row {row}")]
    TrunkNoValue {
        /// The index of the trunk expression.
        trunk: usize,
        /// The row, counted from 1.
        row: usize,
    },
    /// An output expression has no real value for a row.
    #[error("the expression of output `{output}` has no real value for row {row}")]
    NoValue {
        /// The name of the output.
        output: String,
        /// The row, counted from 1.
        row: usize,
    },
    /// The loss of an output is not finite.
    #[error("the loss of output `{0}` is not finite")]
    NonFiniteLoss(String),
}

impl Invalid {
    /// Returns the error with its row counted from the start of the
    /// table, for an error of a chunk that starts after `start` rows of
    /// the table.
    fn in_table(self, start: usize) -> Self {
        match self {
            Self::TrunkNoValue { trunk, row } => Self::TrunkNoValue {
                trunk,
                row: row + start,
            },
            Self::NoValue { output, row } => Self::NoValue {
                output,
                row: row + start,
            },
            other @ (Self::TrunkUse | Self::NonFiniteLoss(_)) => other,
        }
    }
}

/// The loss of a candidate: the loss of each output and their sum.
///
/// The loss of one output is the mean squared error divided by the
/// variance of the targets of that output. An expression that always gives
/// the mean of the targets has a loss of 1.
///
/// If the table has weights (see [`Table::with_weights`]), the mean
/// squared error, the mean of the targets and the variance of the targets
/// are weighted.
#[derive(Debug, Clone, PartialEq)]
pub struct Loss {
    pub(crate) outputs: Vec<f64>,
    pub(crate) total: f64,
}

impl Loss {
    /// Returns the loss of each output, in the order of the table.
    pub fn outputs(&self) -> &[f64] {
        &self.outputs
    }

    /// Returns the sum of the losses of the outputs.
    pub fn total(&self) -> f64 {
        self.total
    }
}

/// The result of the evaluation of a candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluated {
    /// The loss of the candidate.
    pub loss: Loss,
    /// The residuals of each output, one for each row: the target minus the
    /// value.
    pub residuals: Vec<Vec<f64>>,
}

/// Returns the mean squared residual divided by the variance. `weights`
/// has the weight of each row, with a mean of 1, or is `None` if all rows
/// have the same weight.
///
/// # Errors
///
/// Returns the position of the first missing residual.
fn relative_loss(
    residuals: impl ExactSizeIterator<Item = Option<f64>>,
    weights: Option<&[f64]>,
    variance: f64,
) -> Result<f64, usize> {
    let count = residuals.len() as f64;
    residuals
        .enumerate()
        .try_fold(0.0, |sum, (row, residual)| {
            let weight = weights.map_or(1.0, |weights| weights[row]);
            residual.map(|r| sum + weight * r * r).ok_or(row)
        })
        .map(|sum| sum / count / variance)
}

/// Returns the value of the expression for each row of the batch, or
/// `None` for a row where the expression has no real value.
pub(crate) fn values(node: &Node, batch: &Batch) -> Vec<Option<f64>> {
    let program = Program::new(node);
    let constants: Vec<f64> = program
        .constants(node)
        .expect("the program is the program of the expression");
    let mut values = Vec::with_capacity(batch.sample_count());
    program
        .block_evaluator::<f64>(batch)
        .run(&constants, Pass::Forward, |block| {
            values.extend((0..block.len()).map(|row| block.root(row)));
        })
        .expect("the constants are the constants of the program");
    values
}

/// Returns the batch with the extra real columns. The batch shares the
/// columns of `batch`, so the function copies no column. An extra column
/// has one finite value for each sample, and a name that no column of the
/// batch has.
pub(crate) fn with_columns(batch: &Batch, extra: Vec<(String, Vec<f64>)>) -> Batch {
    extra
        .into_iter()
        .fold(batch.clone(), |batch, (name, column)| {
            batch
                .with_column(name, column)
                .expect("the column is finite, and it has a new name and the length of the batch")
        })
}

/// Returns the value of the expression for each row of the batch, or `None`
/// if a row has no real value.
pub(crate) fn all_values(node: &Node, batch: &Batch) -> Option<Vec<f64>> {
    values(node, batch).into_iter().collect()
}

/// The level of a trunk expression of a table with slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    /// The expression has one value for each row.
    Row,
    /// The expression has one value for each slot of each row. An output
    /// uses the sum of the values of the slots of the row. A later trunk
    /// expression of this level uses the value of the slot.
    Slot,
}

/// Returns the indices of the trunk expressions that the expression uses.
pub(crate) fn trunk_uses(node: &Node) -> impl Iterator<Item = usize> + '_ {
    node.variables()
        .filter(|var| is_trunk_name(var.ident()))
        .filter_map(|var| var.ident()[1..].parse().ok())
}

/// Returns the level of each trunk expression for the table, or `None` if
/// the trunk is not valid.
///
/// A trunk expression is of the slot level if it uses a stem of the table,
/// or an earlier trunk expression of the slot level. A trunk expression of
/// the slot level can use each earlier trunk expression. A trunk
/// expression of the row level cannot use a trunk expression.
pub(crate) fn trunk_levels(trunk: &[Node], table: &Table) -> Option<Vec<Level>> {
    trunk.iter().enumerate().try_fold(
        Vec::with_capacity(trunk.len()),
        |mut levels: Vec<Level>, (index, node)| {
            let mut uses = trunk_uses(node).peekable();
            let has_uses = uses.peek().is_some();
            // A use of a later trunk expression is not valid.
            let slot_use = uses.try_fold(false, |found, used| {
                (used < index).then(|| found || levels[used] == Level::Slot)
            })?;
            let level = if slot_use || table.uses_stem(node) {
                Level::Slot
            } else if has_uses {
                return None;
            } else {
                Level::Row
            };
            levels.push(level);
            Some(levels)
        },
    )
}

/// The values of the trunk expressions of a candidate over a table.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TrunkValues {
    /// The level of each trunk expression.
    pub(crate) levels: Vec<Level>,
    /// The value of each trunk expression for each sample of its batch:
    /// for each row, or for each slot of each row. `None` for a sample
    /// where the expression has no finite value, or where a trunk
    /// expression that it uses has none.
    pub(crate) samples: Vec<Vec<Option<f64>>>,
    /// The number of slots of the table, or 1 if the table has no slots.
    slots: usize,
}

impl TrunkValues {
    /// Returns the value of the trunk expression at `index` for each row,
    /// or `None` for a row with no value. The value of a row of an
    /// expression of the slot level is the sum of the values of its slots.
    pub(crate) fn rows(&self, index: usize) -> Vec<Option<f64>> {
        match self.levels[index] {
            Level::Row => self.samples[index].clone(),
            Level::Slot => self.samples[index]
                .chunks(self.slots)
                .map(|row| row.iter().copied().sum::<Option<f64>>())
                .collect(),
        }
    }
}

/// Returns the extra columns of the slot batch for a trunk expression of
/// the slot level that uses earlier trunk expressions: the value of each
/// used trunk expression for each sample.
fn used_columns(node: &Node, values: &TrunkValues) -> Vec<(String, Vec<f64>)> {
    let mut used: Vec<usize> = trunk_uses(node).collect();
    used.sort_unstable();
    used.dedup();
    trunk_sample_columns(used, values)
}

/// Returns one column of the slot batch for each of the trunk expressions
/// at `indices`: the value of the expression for each sample. A value of
/// the row level is the same for each slot of the row. A missing value is
/// 0 in the column.
fn trunk_sample_columns(
    indices: impl IntoIterator<Item = usize>,
    values: &TrunkValues,
) -> Vec<(String, Vec<f64>)> {
    indices
        .into_iter()
        .map(|index| {
            let present = |value: &Option<f64>| value.unwrap_or(0.0);
            let column: Vec<f64> = match values.levels[index] {
                Level::Slot => values.samples[index].iter().map(present).collect(),
                Level::Row => values.samples[index]
                    .iter()
                    .flat_map(|value| std::iter::repeat_n(present(value), values.slots))
                    .collect(),
            };
            (trunk_name(index), column)
        })
        .collect()
}

/// Returns the values of the trunk expressions over the table, or `None`
/// if the trunk is not valid (see [`trunk_levels`]). `inputs` is the batch
/// of the inputs and `slot_inputs` is the batch of the slots, if the table
/// has slots.
fn trunk_values(
    trunk: &[Node],
    table: &Table,
    inputs: &Batch,
    slot_inputs: Option<&Batch>,
) -> Option<TrunkValues> {
    let levels = trunk_levels(trunk, table)?;
    let slots = table.slot_count().unwrap_or(1);
    let start = TrunkValues {
        levels: Vec::with_capacity(trunk.len()),
        samples: Vec::with_capacity(trunk.len()),
        slots,
    };
    Some(
        trunk
            .iter()
            .zip(levels)
            .fold(start, |mut done, (node, level)| {
                let finite = |value: Option<f64>| value.filter(|v| v.is_finite());
                let samples: Vec<Option<f64>> = match level {
                    Level::Row => values(node, inputs).into_iter().map(finite).collect(),
                    Level::Slot => {
                        let extra = used_columns(node, &done);
                        let used: Vec<usize> = trunk_uses(node).collect();
                        let slot_inputs =
                            slot_inputs.expect("a table with a stem has a slot batch");
                        let found = if extra.is_empty() {
                            values(node, slot_inputs)
                        } else {
                            values(node, &with_columns(slot_inputs, extra))
                        };
                        let present = |sample: usize| {
                            used.iter().all(|used| match done.levels[*used] {
                                Level::Slot => done.samples[*used][sample].is_some(),
                                Level::Row => done.samples[*used][sample / slots].is_some(),
                            })
                        };
                        found
                            .into_iter()
                            .enumerate()
                            .map(|(sample, value)| finite(value).filter(|_| present(sample)))
                            .collect()
                    }
                };
                done.levels.push(level);
                done.samples.push(samples);
                done
            }),
    )
}

/// The data that the evaluation of every candidate uses: the table, a
/// batch of the inputs, and one batch for each output. A search builds it
/// one time and all threads read it.
#[derive(Debug, Clone)]
pub struct Evaluation {
    table: Table,
    inputs: Batch,
    /// The batch of the slots of the table. See [`Table::slot_batch`].
    slot_inputs: Option<Batch>,
    batches: Vec<Batch>,
    /// The batches of a subsample of the rows. See
    /// [`Evaluation::sample_batches`].
    sample_batches: Vec<Batch>,
    /// The evaluation of a subsample of the rows for the first stage of
    /// the fit, or `None` if the table has few rows. See
    /// [`Evaluation::fit_sample`].
    fit_sample: Option<Box<Evaluation>>,
    /// The evaluations of subsamples of the rows for the last stage of
    /// the fit. Empty if the table is not large. See
    /// [`Evaluation::polish_sample`].
    polish_samples: Vec<Evaluation>,
    /// See [`Evaluation::chunks`].
    chunks: Vec<Chunk>,
    /// The rows that the strategies use, or `None` if they use all rows.
    /// See [`Evaluation::statistics`].
    statistics: Option<Box<Statistics>>,
    variances: Vec<f64>,
    /// See [`Evaluation::weights`].
    weights: Option<Vec<f64>>,
    /// See [`Evaluation::orders`].
    orders: Vec<Vec<usize>>,
    /// See [`Evaluation::constant_columns`].
    constant_columns: Vec<(String, f64)>,
}

/// The evaluation of a range of the rows of a table. See
/// [`Evaluation::chunks`].
#[derive(Debug, Clone)]
pub(crate) struct Chunk {
    /// The rows of the table that the chunk has.
    pub(crate) rows: std::ops::Range<usize>,
    /// The evaluation of the table with only these rows.
    pub(crate) evaluation: Evaluation,
}

/// The rows of a table that the strategies use. See
/// [`Evaluation::statistics`].
#[derive(Debug, Clone)]
struct Statistics {
    /// The indices of the rows in the table, in increasing order.
    rows: Vec<usize>,
    /// The evaluation of the table with only these rows.
    evaluation: Evaluation,
}

/// The largest number of rows that the strategies use. A table with more
/// rows gives them this number of rows at equal distances. See
/// [`Evaluation::statistics`].
const STATISTICS_ROWS: usize = 16_384;

/// The number of rows of a chunk. The last chunk can have fewer rows.
const CHUNK_ROWS: usize = 8192;

/// An evaluation has chunks only if the table has at least this number of
/// rows. A smaller table gets the fit on one thread, with the same result
/// as before the chunks.
const MIN_CHUNKED_ROWS: usize = 4 * CHUNK_ROWS;

/// The largest number of rows of a sample batch.
const SAMPLE_ROWS: usize = 32;

/// The smallest number of rows of the subsample for the first stage of
/// the fit.
const MIN_FIT_SAMPLE_ROWS: usize = 64;

/// The number of rows of the subsample for each unit of the width of the
/// table. See [`fit_sample_rows`].
const FIT_SAMPLE_ROWS_PER_WIDTH: usize = 16;

/// The smallest number of rows of a table for which the fit uses the
/// subsample. On a table with a few hundred rows, the fit on the subsample
/// gives less exact constants and saves little time, because most fits
/// stop after a few iterations.
const MIN_FIT_SAMPLE_TABLE_ROWS: usize = 1000;

/// The fit uses the subsample only if the table has at least this factor
/// times the rows of the subsample.
const MIN_FIT_SAMPLE_REDUCTION: usize = 4;

/// The number of samples of the subsample for the last stage of the fit of
/// a large table. A sample is a row, or a slot of a row for a table with
/// slots.
/// The subsample has at least the rows of [`fit_sample_rows`], so a wide
/// table with many slots can have more samples.
const POLISH_SAMPLES: usize = 8192;

/// The last stage of the fit uses the subsample only if the table has at
/// least this factor times [`POLISH_SAMPLES`] samples.
const MIN_POLISH_REDUCTION: usize = 4;

/// The largest number of subsamples for the last stage of the fit.
const MAX_POLISH_SUBSAMPLES: usize = 8;

/// Returns the number of rows of the subsample for the fit of the table:
/// [`FIT_SAMPLE_ROWS_PER_WIDTH`] times the width of the table, and at least
/// [`MIN_FIT_SAMPLE_ROWS`]. The width is the number of real input columns
/// plus the number of variants of each category input column. An
/// expression can have about one constant for each real input and one
/// entry for each variant, so a wider table can need more constants and
/// more rows to fit them.
fn fit_sample_rows(table: &Table) -> usize {
    let width: usize = table
        .inputs()
        .iter()
        .map(|input| match input.values() {
            Values::Real(_) => 1,
            Values::Category { ty, .. } => ty.len(),
        })
        .sum();
    (FIT_SAMPLE_ROWS_PER_WIDTH * width).max(MIN_FIT_SAMPLE_ROWS)
}

impl Evaluation {
    /// Returns the evaluation for the table.
    pub fn new(table: &Table) -> Self {
        let sample_rows = fit_sample_rows(table);
        let fit_sample = (table.rows() >= MIN_FIT_SAMPLE_TABLE_ROWS
            && table.rows() >= MIN_FIT_SAMPLE_REDUCTION * sample_rows)
            .then(|| Box::new(Self::without_fit_sample(&table.subsample(sample_rows))));
        let slots = table.slot_count().unwrap_or(1);
        let polish_samples = if table.rows() * slots >= MIN_POLISH_REDUCTION * POLISH_SAMPLES {
            let rows = (POLISH_SAMPLES / slots).max(sample_rows);
            let count = (table.rows() / rows).clamp(1, MAX_POLISH_SUBSAMPLES);
            table
                .disjoint_subsamples(rows, count)
                .iter()
                .map(Self::without_fit_sample)
                .collect()
        } else {
            Vec::new()
        };
        let chunks = if table.rows() >= MIN_CHUNKED_ROWS {
            Self::chunks_of(table, CHUNK_ROWS)
        } else {
            Vec::new()
        };
        let whole = Self::without_fit_sample(table);
        let statistics = (table.rows() > STATISTICS_ROWS).then(|| {
            Box::new(Statistics {
                rows: table.subsample_rows(STATISTICS_ROWS),
                evaluation: Self {
                    // With the variances of the table, a loss on these
                    // rows is an estimate of the loss on all rows.
                    variances: whole.variances.clone(),
                    ..Self::without_fit_sample(&table.subsample(STATISTICS_ROWS))
                },
            })
        });
        Self {
            fit_sample,
            polish_samples,
            chunks,
            statistics,
            ..whole
        }
    }

    /// Returns the chunks of the table with `rows` rows each. The last
    /// chunk can have fewer rows.
    fn chunks_of(table: &Table, rows: usize) -> Vec<Chunk> {
        (0..table.rows())
            .step_by(rows)
            .map(|start| {
                let rows = start..(start + rows).min(table.rows());
                Chunk {
                    evaluation: Self::without_fit_sample(&table.rows_in(rows.clone())),
                    rows,
                }
            })
            .collect()
    }

    /// Returns the evaluation for the table with chunks of `rows` rows,
    /// for a test of the chunks on a small table.
    #[cfg(test)]
    pub(crate) fn with_chunk_rows(table: &Table, rows: usize) -> Self {
        Self {
            chunks: Self::chunks_of(table, rows),
            ..Self::new(table)
        }
    }

    /// Returns the evaluation for the table, with no subsample for the
    /// fit.
    fn without_fit_sample(table: &Table) -> Self {
        let batch = |output| {
            table
                .batch_for(output, &[])
                .expect("the table checked its columns")
        };
        let sample = table.subsample(SAMPLE_ROWS);
        let orders = table
            .inputs()
            .iter()
            .filter_map(|input| match input.values() {
                Values::Real(values) => Some(values),
                Values::Category { .. } => None,
            })
            .map(|values| {
                let mut rows: Vec<usize> = (0..values.len()).collect();
                rows.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
                rows
            })
            .collect();
        let constant_columns = table
            .inputs()
            .iter()
            .filter_map(|input| match input.values() {
                Values::Real(values) => values
                    .iter()
                    .all(|value| *value == values[0])
                    .then(|| (input.name().to_string(), values[0])),
                Values::Category { .. } => None,
            })
            .collect();
        Self {
            orders,
            constant_columns,
            table: table.clone(),
            inputs: batch(None),
            slot_inputs: table.slot_batch(),
            batches: (0..table.outputs().len()).map(|i| batch(Some(i))).collect(),
            sample_batches: (0..table.outputs().len())
                .map(|i| {
                    sample
                        .batch_for(Some(i), &[])
                        .expect("the table checked its columns")
                })
                .collect(),
            fit_sample: None,
            polish_samples: Vec::new(),
            chunks: Vec::new(),
            statistics: None,
            variances: (0..table.outputs().len())
                .map(|i| table.output_variance(i))
                .collect(),
            weights: table.relative_weights(),
        }
    }

    /// Returns the evaluations of the chunks of a large table: ranges of
    /// rows that together have each row one time, in the order of the
    /// table. Empty if the table is not large.
    ///
    /// The fit of the constants on all rows calculates each chunk on its
    /// own thread and adds the results in the order of the chunks. The
    /// chunks depend only on the table, so the result does not depend on
    /// the number of threads.
    pub(crate) fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Returns the evaluation of the rows that the strategies use to make
    /// new candidates: this evaluation, or for a table with more than
    /// [`STATISTICS_ROWS`] rows the evaluation of that number of rows at
    /// equal distances. Its variances are the variances of all rows.
    ///
    /// A job of a strategy holds a copy of each column and one value for
    /// each node and each row. The time and the memory of a job thus do
    /// not increase with a table above this number of rows. The
    /// post-processing of a new candidate does not use this evaluation,
    /// and the loss of a candidate always uses all rows.
    pub(crate) fn statistics(&self) -> &Evaluation {
        self.statistics
            .as_ref()
            .map_or(self, |statistics| &statistics.evaluation)
    }

    /// Returns the result of the evaluation of a candidate on all rows,
    /// with only the residuals of the rows of
    /// [`Evaluation::statistics`]. A member of the population keeps these
    /// residuals for the strategies. The loss does not change.
    pub(crate) fn for_statistics(&self, evaluated: Evaluated) -> Evaluated {
        match &self.statistics {
            None => evaluated,
            Some(statistics) => Evaluated {
                residuals: evaluated
                    .residuals
                    .iter()
                    .map(|residuals| statistics.rows.iter().map(|row| residuals[*row]).collect())
                    .collect(),
                loss: evaluated.loss,
            },
        }
    }

    /// Returns the weight of each row in the loss, or `None` if all rows
    /// have the same weight. The mean of the weights is 1, so the loss is
    /// the sum of `weight * residual^2` over the rows, divided by the
    /// number of rows and by the variance.
    pub(crate) fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Returns the name and the value of each real input column that has
    /// the same value in each row.
    ///
    /// Such a column has no information for the search. The
    /// post-processing replaces it with its value, so that no model uses
    /// it. A table with slots has such columns when a slot has the same
    /// value in each row, for example a direction that is an axis of the
    /// frame.
    pub(crate) fn constant_columns(&self) -> &[(String, f64)] {
        &self.constant_columns
    }

    /// Returns the table.
    pub fn table(&self) -> &Table {
        &self.table
    }

    /// Returns a batch of the input columns, with no targets.
    pub(crate) fn inputs(&self) -> &Batch {
        &self.inputs
    }

    /// Returns one batch for each output with at most 32 rows of the
    /// table, at equal distances, and no trunk values. The statistics that
    /// only select a method, such as the constants to fit on a log scale,
    /// use these batches, because the statistics of each node are costly.
    pub(crate) fn sample_batches(&self) -> &[Batch] {
        &self.sample_batches
    }

    /// Returns the evaluation of a subsample of the rows of the table, at
    /// equal distances, or `None` if the table has fewer than 1000 rows or
    /// fewer than 4 times the rows of the subsample. See
    /// [`fit_sample_rows`] for the number of rows. The
    /// fit of the constants first fits on this subsample, because an
    /// iteration on fewer rows costs less, and then fits on all rows.
    pub(crate) fn fit_sample(&self) -> Option<&Evaluation> {
        self.fit_sample.as_deref()
    }

    /// Returns the number of subsamples for the last stage of the fit: 0
    /// if the table has fewer than 32 768 samples. A sample is a row, or a
    /// slot of a row for a table with slots.
    ///
    /// Each subsample has 8192 samples, at equal distances in the table,
    /// and no two subsamples have a row in common. The last stage of the
    /// fit of the constants uses one subsample in place of all rows,
    /// because an iteration on all rows of a large table costs too much.
    /// Each fit uses a different subsample (see
    /// [`Evaluation::polish_sample`]). A new candidate starts from the
    /// constants of its parent, so the constants of the population get a
    /// few iterations on each subsample, as in a gradient descent with
    /// batches. The loss of a candidate always uses all rows.
    pub(crate) fn polish_sample_count(&self) -> usize {
        self.polish_samples.len()
    }

    /// Returns the subsample at `index` for the last stage of the fit, or
    /// `None` if the table is not large. An index above the number of
    /// subsamples starts again at the first one.
    pub(crate) fn polish_sample(&self, index: usize) -> Option<&Evaluation> {
        self.polish_samples
            .get(index % self.polish_samples.len().max(1))
    }

    /// Returns the rows in the order of the values of each real input
    /// column.
    pub(crate) fn orders(&self) -> &[Vec<usize>] {
        &self.orders
    }

    /// Returns the variance of the targets of each output. A variance of
    /// zero is 1.
    pub fn variances(&self) -> &[f64] {
        &self.variances
    }

    /// Returns the batch of the slots of the table, or `None` if the table
    /// has no slots. See [`Table::slot_batch`].
    pub(crate) fn slot_inputs(&self) -> Option<&Batch> {
        self.slot_inputs.as_ref()
    }

    /// Returns the values of the trunk expressions, or `None` if the trunk
    /// is not valid (see [`trunk_levels`]).
    pub(crate) fn trunk_values(&self, trunk: &[Node]) -> Option<TrunkValues> {
        trunk_values(trunk, &self.table, &self.inputs, self.slot_inputs.as_ref())
    }

    /// Returns the batch of the slots with one column for each trunk
    /// expression before `index`, or `None` if the table has no slots. A
    /// trunk expression of the slot level at `index` can use each column.
    pub(crate) fn slot_batch_before(&self, index: usize, values: &TrunkValues) -> Option<Batch> {
        self.slot_inputs
            .as_ref()
            .map(|batch| with_columns(batch, trunk_sample_columns(0..index, values)))
    }

    /// Returns the position of the error in the order of the checks of
    /// the values of a table with no chunks: the trunk, then each trunk
    /// expression, then each output. The error of the table is the error
    /// of a chunk with the lowest position.
    fn check_order(&self, invalid: &Invalid) -> (usize, usize) {
        let output = |name: &str| {
            self.table
                .outputs()
                .iter()
                .position(|output| output.name() == name)
                .unwrap_or(usize::MAX)
        };
        match invalid {
            Invalid::TrunkUse => (0, 0),
            Invalid::TrunkNoValue { trunk, .. } => (1, *trunk),
            Invalid::NoValue { output: name, .. } => (2, output(name)),
            Invalid::NonFiniteLoss(name) => (3, output(name)),
        }
    }

    /// Returns the result of `of` for each chunk, in the order of the
    /// chunks, or `None` if the table has no chunks. Each chunk runs on
    /// its own thread.
    ///
    /// # Errors
    ///
    /// Returns the error that the same calculation on the table gives, if
    /// each chunk makes the checks in the order of
    /// [`Evaluation::check_order`]: the error with the lowest position,
    /// and of these the error with the lowest row. The row of the error is
    /// the row of the table.
    ///
    /// A calculation on the table gives the same error, but it holds the
    /// values of all rows at the same time. For a table with a million
    /// rows, that is some gigabytes for each candidate that is not valid.
    fn for_each_chunk<T: Send>(
        &self,
        of: impl Fn(&Evaluation) -> Result<T, Invalid> + Sync,
    ) -> Option<Result<Vec<T>, Invalid>> {
        if self.chunks.is_empty() {
            return None;
        }
        // Each chunk runs to its end, also after an error of a different
        // chunk. The error then does not depend on the order in which the
        // threads run the chunks.
        let parts: Vec<Result<T, Invalid>> = self
            .chunks
            .par_iter()
            .map(|chunk| {
                of(&chunk.evaluation).map_err(|invalid| invalid.in_table(chunk.rows.start))
            })
            .collect();
        // `min_by_key` returns the first of several errors with the same
        // position, which is the error of the first chunk.
        let first = parts
            .iter()
            .filter_map(|part| part.as_ref().err())
            .min_by_key(|invalid| self.check_order(invalid))
            .cloned();
        Some(match first {
            Some(invalid) => Err(invalid),
            None => parts.into_iter().collect(),
        })
    }

    /// Returns the value of each trunk expression for each row, as the
    /// extra columns of a batch.
    ///
    /// For a table with chunks, each chunk gives the values of its rows on
    /// its own thread. The value of a row does not depend on the other
    /// rows, so the result is the same as for the table.
    ///
    /// # Errors
    ///
    /// Returns [`Invalid::TrunkUse`] if the trunk is not valid, and
    /// [`Invalid::TrunkNoValue`] if a trunk expression has no real value
    /// for a row.
    pub(crate) fn trunk_columns(&self, trunk: &[Node]) -> Result<Vec<(String, Vec<f64>)>, Invalid> {
        if let Some(parts) = self.for_each_chunk(|chunk| chunk.trunk_columns(trunk)) {
            let parts = parts?;
            return Ok((0..trunk.len())
                .map(|i| {
                    let column = parts.iter().flat_map(|part| &part[i].1).copied().collect();
                    (trunk_name(i), column)
                })
                .collect());
        }
        let values = self.trunk_values(trunk).ok_or(Invalid::TrunkUse)?;
        (0..trunk.len())
            .map(|i| {
                values
                    .rows(i)
                    .into_iter()
                    .enumerate()
                    .map(|(row, value)| {
                        value.ok_or(Invalid::TrunkNoValue {
                            trunk: i,
                            row: row + 1,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map(|column| (trunk_name(i), column))
            })
            .collect()
    }

    /// Returns one batch for each output of the candidate. Each batch has
    /// the inputs, the value of each trunk expression, and the targets of
    /// the output. A candidate with no trunk uses the batches of the
    /// evaluation with no copy.
    ///
    /// # Errors
    ///
    /// Returns [`Invalid::TrunkUse`] if the trunk is not valid, and
    /// [`Invalid::TrunkNoValue`] if a trunk expression has no real value
    /// for a row.
    pub fn batches(&self, candidate: &Candidate) -> Result<Cow<'_, [Batch]>, Invalid> {
        if candidate.trunk().is_empty() {
            return Ok(Cow::Borrowed(&self.batches));
        }
        let extra = self.trunk_columns(candidate.trunk())?;
        Ok(Cow::Owned(
            (0..self.batches.len())
                .map(|i| {
                    self.table
                        .batch_for(Some(i), &extra)
                        .expect("the trunk values are finite and the trunk names are reserved")
                })
                .collect(),
        ))
    }

    /// Returns the residuals of one output expression over its batch.
    fn output_residuals(
        &self,
        output_index: usize,
        node: &Node,
        batch: &Batch,
    ) -> Result<Vec<f64>, Invalid> {
        BatchTrace::collect(node, batch)
            .residuals()
            .enumerate()
            .map(|(row, residual)| {
                residual.ok_or_else(|| Invalid::NoValue {
                    output: self.table.outputs()[output_index].name().to_string(),
                    row: row + 1,
                })
            })
            .collect()
    }

    /// Returns the residuals of each output of the candidate from the
    /// chunks, or `None` if the table has no chunks.
    ///
    /// Each chunk gives the residuals of its rows on its own thread. The
    /// residual of a row does not depend on the other rows, so the result
    /// is the same as for the table.
    ///
    /// # Errors
    ///
    /// Returns an [`Invalid`] reason if a trunk expression or an output
    /// has no real value for a row. See [`Evaluation::for_each_chunk`].
    fn chunk_residuals(&self, candidate: &Candidate) -> Option<Result<Vec<Vec<f64>>, Invalid>> {
        let parts = self.for_each_chunk(|chunk| {
            // Each output of each row has a value before the residuals
            // are returned, so an error is the error of the first output
            // that has no value.
            let batches = chunk.batches(candidate)?;
            candidate
                .outputs()
                .iter()
                .zip(batches.iter())
                .enumerate()
                .map(|(i, (node, batch))| chunk.output_residuals(i, node, batch))
                .collect::<Result<Vec<Vec<f64>>, Invalid>>()
        })?;
        Some(parts.map(|parts| {
            (0..candidate.outputs().len())
                .map(|i| parts.iter().flat_map(|part| &part[i]).copied().collect())
                .collect()
        }))
    }

    /// Returns the loss of one output from its residuals, with the
    /// residuals.
    fn output_loss(
        &self,
        output_index: usize,
        residuals: Vec<f64>,
    ) -> Result<(f64, Vec<f64>), Invalid> {
        let name = || self.table.outputs()[output_index].name().to_string();
        let squares: f64 = match self.weights() {
            None => residuals.iter().map(|r| r * r).sum(),
            Some(weights) => residuals.iter().zip(weights).map(|(r, w)| w * r * r).sum(),
        };
        let loss = squares / residuals.len() as f64 / self.variances[output_index];
        if loss.is_finite() {
            Ok((loss, residuals))
        } else {
            Err(Invalid::NonFiniteLoss(name()))
        }
    }

    /// Returns the loss and the residuals of the candidate.
    ///
    /// # Errors
    ///
    /// Returns an [`Invalid`] reason if a trunk expression or an output
    /// has no real value for a row, or if a loss is not finite. For a
    /// table with chunks, an output with no value for a row is the error
    /// also if the loss of an earlier output is not finite.
    pub fn evaluate(&self, candidate: &Candidate) -> Result<Evaluated, Invalid> {
        let (outputs, residuals): (Vec<f64>, Vec<Vec<f64>>) = match self.chunk_residuals(candidate)
        {
            Some(residuals) => residuals?
                .into_iter()
                .enumerate()
                .map(|(i, residuals)| self.output_loss(i, residuals))
                .collect::<Result<Vec<_>, _>>()?,
            None => {
                let batches = self.batches(candidate)?;
                candidate
                    .outputs()
                    .iter()
                    .zip(batches.iter())
                    .enumerate()
                    .map(|(i, (node, batch))| {
                        self.output_residuals(i, node, batch)
                            .and_then(|residuals| self.output_loss(i, residuals))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
        }
        .into_iter()
        .unzip();
        Ok(Evaluated {
            loss: Loss {
                total: outputs.iter().sum(),
                outputs,
            },
            residuals,
        })
    }

    /// Returns the loss of the candidate.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Evaluation::evaluate`].
    pub fn loss(&self, candidate: &Candidate) -> Result<Loss, Invalid> {
        self.evaluate(candidate).map(|evaluated| evaluated.loss)
    }
}

/// The values of the outputs of a model for each row of a table.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    /// The name of the output.
    pub name: String,
    /// The value for each row, or `None` for a row where the model has no
    /// real value.
    pub values: Vec<Option<f64>>,
    /// The loss of the output (see [`Loss`]), if the table has the output
    /// column and the model has a real value for each row.
    pub loss: Option<f64>,
}

/// Returns the value of each output of the model for each row of the
/// table. The table does not need the output columns. If the table has an
/// output column with the name of an output of the model, the prediction
/// has the loss of that output.
///
/// If a trunk expression has no real value for a row, no output has a
/// value for that row.
///
/// The categories of a column can differ between the table and the
/// embeddings of the model. The prediction uses the embeddings of
/// [`Model::for_table`]: a category of the table that an embedding does
/// not have gets the mean of the entries of the embedding.
/// [`Model::missing_categories`] lists these categories.
///
/// # Errors
///
/// Returns the errors of [`Model::check_variables`].
pub fn predict(model: &Model, table: &Table) -> Result<Vec<Prediction>, ModelError> {
    predict_in_chunks(model, table, PREDICT_CHUNK_ROWS)
}

/// The number of rows that [`predict`] calculates as one unit of work.
const PREDICT_CHUNK_ROWS: usize = 8192;

/// Returns the result of [`predict`]. A table with more than `chunk_rows`
/// rows is divided into ranges of `chunk_rows` rows, and the threads of
/// the current rayon pool calculate the ranges. The value of a row does
/// not depend on the other rows, and the values are joined in the order
/// of the rows, so the result does not depend on the number of threads
/// or on `chunk_rows`.
fn predict_in_chunks(
    model: &Model,
    table: &Table,
    chunk_rows: usize,
) -> Result<Vec<Prediction>, ModelError> {
    // The type of a category column has the categories in the order of
    // their first row, so two tables with the same categories can have
    // different types. Change the embeddings to the types of the table.
    let model = &model.for_table(table);
    model.check_variables(table)?;
    let values: Vec<Vec<Option<f64>>> = if table.rows() > chunk_rows {
        let starts: Vec<usize> = (0..table.rows()).step_by(chunk_rows).collect();
        let chunks: Vec<Vec<Vec<Option<f64>>>> = starts
            .par_iter()
            .map(|start| {
                let end = (start + chunk_rows).min(table.rows());
                output_values(model, &table.rows_in(*start..end))
            })
            .collect();
        (0..model.outputs().len())
            .map(|output| {
                chunks
                    .iter()
                    .flat_map(|chunk| chunk[output].iter().copied())
                    .collect()
            })
            .collect()
    } else {
        output_values(model, table)
    };
    Ok(model
        .outputs()
        .iter()
        .zip(values)
        .map(|((name, _), values)| {
            let loss = table
                .outputs()
                .iter()
                .position(|output| output.name() == name)
                .and_then(|i| {
                    let residuals = values
                        .iter()
                        .zip(table.outputs()[i].values())
                        .map(|(value, target)| value.map(|v| target - v));
                    let weights = table.relative_weights();
                    // A row with no real value gives no loss, and the
                    // prediction has `None` for the loss.
                    relative_loss(residuals, weights.as_deref(), table.output_variance(i)).ok()
                });
            Prediction {
                name: name.clone(),
                values,
                loss,
            }
        })
        .collect())
}

/// Returns the value of each output of the model for each row of the
/// table, or `None` for a row with no real value. The model has the
/// embeddings of [`Model::for_table`] and is valid for the table.
fn output_values(model: &Model, table: &Table) -> Vec<Vec<Option<f64>>> {
    let inputs = table
        .batch_for(None, &[])
        .expect("the table checked its columns");
    let slot_inputs = table.slot_batch();
    let trunk_values = trunk_values(model.trunk(), table, &inputs, slot_inputs.as_ref())
        .expect("the check of the variables accepts only a valid trunk");
    let trunk: Vec<Vec<Option<f64>>> = (0..model.trunk().len())
        .map(|i| trunk_values.rows(i))
        .collect();
    // A row with no trunk value gets the value 0 in the batch, and no
    // output value.
    let extra: Vec<(String, Vec<f64>)> = trunk
        .iter()
        .enumerate()
        .map(|(i, column)| {
            let values = column
                .iter()
                .map(|value| value.filter(|v| v.is_finite()).unwrap_or(0.0))
                .collect();
            (trunk_name(i), values)
        })
        .collect();
    let complete: Vec<bool> = (0..table.rows())
        .map(|row| {
            trunk
                .iter()
                .all(|column| column[row].is_some_and(f64::is_finite))
        })
        .collect();
    let batch = table
        .batch_for(None, &extra)
        .expect("the trunk values are finite and the trunk names are reserved");
    model
        .outputs()
        .iter()
        .map(|(_, node)| {
            values(node, &batch)
                .into_iter()
                .zip(&complete)
                .map(|(value, complete)| value.filter(|_| *complete))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};

    fn table(text: &str, outputs: &[&str]) -> Table {
        let options = CsvOptions {
            outputs: outputs.iter().map(|name| name.to_string()).collect(),
            ..CsvOptions::default()
        };
        read_csv(text.as_bytes(), &options).unwrap()
    }

    /// Returns a table with `rows` rows, the real inputs `a` and `b`, the
    /// category input `kind` with `variants` variants, and the output `y`.
    fn wide_table(rows: usize, variants: usize) -> Table {
        let body: String = (0..rows)
            .map(|i| format!("{i},{},v{},{}\n", i % 7, i % variants, i % 5))
            .collect();
        table(&format!("a,b,kind,y\n{body}"), &["y"])
    }

    #[test]
    fn the_fit_sample_has_rows_in_proportion_to_the_width() {
        // 2 real inputs and 10 variants: a width of 12.
        assert_eq!(fit_sample_rows(&wide_table(20, 10)), 12 * 16);
    }

    #[test]
    fn a_narrow_table_has_the_smallest_fit_sample() {
        assert_eq!(fit_sample_rows(&wide_table(20, 2)), 64);
    }

    #[test]
    fn a_large_table_has_a_fit_sample() {
        let evaluation = Evaluation::new(&wide_table(2000, 3));
        assert_eq!(evaluation.fit_sample().map(|e| e.table().rows()), Some(80));
    }

    #[test]
    fn a_small_table_has_no_fit_sample() {
        assert!(Evaluation::new(&wide_table(500, 3)).fit_sample().is_none());
    }

    #[test]
    fn a_table_with_few_rows_for_its_width_has_no_fit_sample() {
        // A width of 102 gives a subsample of 1632 rows, more than a
        // quarter of the 2000 rows.
        assert!(
            Evaluation::new(&wide_table(2000, 100))
                .fit_sample()
                .is_none()
        );
    }

    #[test]
    fn loss_of_an_exact_model_is_zero() {
        let table = table("x,y\n0,1\n1,3\n2,5\n", &["y"]);
        let candidate = Candidate::parse("y = 2 * x + 1", &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap();
        assert!(loss.total().abs() < 1e-12);
    }

    #[test]
    fn loss_of_the_mean_is_one() {
        let table = table("x,y\n0,1\n1,3\n2,5\n", &["y"]);
        let candidate = Candidate::parse("y = 3", &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap();
        assert!((loss.total() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn loss_of_a_known_model() {
        // The targets have the mean 3 and the variance 8 / 3. The model
        // gives 2x, so each residual is 1 and the mean squared error is 1.
        let table = table("x,y\n0,1\n1,3\n2,5\n", &["y"]);
        let candidate = Candidate::parse("y = 2 * x", &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap();
        assert!((loss.total() - 3.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn loss_of_two_outputs_is_the_sum() {
        let table = table("x,a,b\n0,1,0\n1,3,1\n2,5,2\n", &["a", "b"]);
        let candidate = Candidate::parse("a = 3\nb = 1", &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap();
        assert!((loss.total() - 2.0).abs() < 1e-12);
        assert_eq!(loss.outputs().len(), 2);
    }

    #[test]
    fn loss_with_a_trunk() {
        let table = table("x,a,b\n0,0,1\n1,2,3\n2,8,5\n", &["a", "b"]);
        let candidate =
            Candidate::parse("t0 = 2 * x\na = t0 * t0 / 2\nb = t0 + 1", &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap();
        assert!(loss.total().abs() < 1e-12);
    }

    #[test]
    fn the_chunks_give_the_loss_and_the_residuals_of_the_table() {
        let table = crate::table::slot_table(30);
        // The candidate is not exact, so the residuals are not zero.
        let text = "t0 = el[B: 3, A: 2] * (r - 3/4)\nt1 = t0 * u\ny = t1 + x / 3";
        let candidate = Candidate::parse(text, &table).unwrap();
        let expected = Evaluation::new(&table).evaluate(&candidate).unwrap();
        // The last of the 5 chunks has 2 rows.
        let chunked = Evaluation::with_chunk_rows(&table, 7);
        assert_eq!(chunked.chunks().len(), 5);
        let found = chunked.evaluate(&candidate).unwrap();
        assert_eq!(found.loss, expected.loss);
        assert_eq!(found.residuals, expected.residuals);
        assert!(expected.loss.total() > 1e-6);
    }

    #[test]
    fn an_error_with_chunks_has_the_row_of_the_table() {
        let table = table("x,y\n3,1\n2,3\n1,5\n0,1\n4,2\n", &["y"]);
        let chunked = Evaluation::with_chunk_rows(&table, 2);
        let output = Candidate::parse("y = 1 / x", &table).unwrap();
        assert_eq!(
            chunked.loss(&output),
            Err(Invalid::NoValue {
                output: "y".to_string(),
                row: 4
            })
        );
        let trunk = Candidate::parse("t0 = 1 / x\ny = t0 + 1", &table).unwrap();
        assert_eq!(
            chunked.loss(&trunk),
            Err(Invalid::TrunkNoValue { trunk: 0, row: 4 })
        );
    }

    #[test]
    fn an_error_with_chunks_is_the_error_of_the_table() {
        // Output `a` has no value for row 5, in the last chunk. Output `b`
        // has no value for row 1, in the first chunk. The trunk expression
        // has no value for row 4.
        let table = table("x,a,b\n0,1,1\n2,3,2\n1,5,3\n3,1,4\n4,2,5\n", &["a", "b"]);
        let whole = Evaluation::new(&table);
        let chunked = Evaluation::with_chunk_rows(&table, 2);
        let outputs = Candidate::parse("a = 1 / (x - 4)\nb = 1 / x", &table).unwrap();
        let trunk = Candidate::parse("t0 = 1 / (x - 3)\na = t0\nb = 1 / x", &table).unwrap();
        assert_eq!(
            chunked.loss(&outputs),
            Err(Invalid::NoValue {
                output: "a".to_string(),
                row: 5
            })
        );
        assert_eq!(
            chunked.loss(&trunk),
            Err(Invalid::TrunkNoValue { trunk: 0, row: 4 })
        );
        assert_eq!(chunked.loss(&outputs), whole.loss(&outputs));
        assert_eq!(chunked.loss(&trunk), whole.loss(&trunk));
    }

    #[test]
    fn a_table_with_many_rows_gives_the_strategies_rows_at_equal_distances() {
        let table = crate::table::slot_table(2 * STATISTICS_ROWS);
        let evaluation = Evaluation::new(&table);
        let statistics = evaluation.statistics();
        assert_eq!(statistics.table().rows(), STATISTICS_ROWS);
        assert_eq!(statistics.variances(), evaluation.variances());
        // The strategies get each second row, so each second residual.
        let candidate = Candidate::parse("y = x", &table).unwrap();
        let all = evaluation.evaluate(&candidate).unwrap();
        let kept = evaluation.for_statistics(all.clone());
        assert_eq!(kept.loss, all.loss);
        let expected: Vec<f64> = all.residuals[0].iter().step_by(2).copied().collect();
        assert_eq!(kept.residuals, vec![expected]);
        assert_eq!(
            statistics.evaluate(&candidate).unwrap().residuals,
            kept.residuals
        );
    }

    #[test]
    fn a_table_with_few_rows_gives_the_strategies_all_rows() {
        let table = crate::table::slot_table(30);
        let evaluation = Evaluation::new(&table);
        assert_eq!(evaluation.statistics().table().rows(), 30);
        let candidate = Candidate::parse("y = x", &table).unwrap();
        let all = evaluation.evaluate(&candidate).unwrap();
        assert_eq!(evaluation.for_statistics(all.clone()), all);
    }

    #[test]
    fn division_by_zero_is_invalid() {
        let table = table("x,y\n0,1\n1,3\n", &["y"]);
        let candidate = Candidate::parse("y = 1 / x", &table).unwrap();
        assert_eq!(
            Evaluation::new(&table).loss(&candidate),
            Err(Invalid::NoValue {
                output: "y".to_string(),
                row: 1
            })
        );
    }

    #[test]
    fn invalid_trunk_is_invalid() {
        let table = table("x,y\n0,1\n1,3\n", &["y"]);
        let candidate = Candidate::parse("t0 = 1 / x\ny = t0", &table).unwrap();
        assert_eq!(
            Evaluation::new(&table).loss(&candidate),
            Err(Invalid::TrunkNoValue { trunk: 0, row: 1 })
        );
    }

    #[test]
    fn prediction_without_the_output_column() {
        let table = table("x\n1\n2\n", &[]);
        let model: Model = "y = 2 * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert_eq!(predictions[0].values, vec![Some(2.0), Some(4.0)]);
        assert_eq!(predictions[0].loss, None);
    }

    #[test]
    fn prediction_with_the_output_column_has_a_loss() {
        let table = table("x,y\n0,1\n1,3\n2,5\n", &["y"]);
        let model: Model = "y = 2 * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert!((predictions[0].loss.unwrap() - 3.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn prediction_has_no_value_where_the_trunk_has_none() {
        let table = table("x\n0\n2\n", &[]);
        let model: Model = "t0 = 1 / x\ny = t0 + 1".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert_eq!(predictions[0].values, vec![None, Some(1.5)]);
    }

    #[test]
    fn slot_sum_is_the_sum_over_the_slots() {
        let table = crate::table::slot_table(30);
        let text = "t0 = el[B: 3, A: 2] * (r - 1) * u\ny = t0 + x / 2";
        let candidate = Candidate::parse(text, &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap().total();
        assert!(loss < 1e-20, "the loss is {loss}");
        let predictions = predict(&text.parse().unwrap(), &table).unwrap();
        assert!(predictions[0].loss.unwrap() < 1e-20);
    }

    #[test]
    fn slot_sum_with_the_categories_in_a_different_order() {
        let table = crate::table::slot_table(30);
        let model: Model = "t0 = el[A: 2, B: 3] * (r - 1) * u\ny = t0 + x / 2"
            .parse()
            .unwrap();
        assert!(predict(&model, &table).unwrap()[0].loss.unwrap() < 1e-20);
    }

    #[test]
    fn slot_sum_can_use_an_earlier_trunk_expression() {
        // `t0` has a value for each slot. `t1` uses that value, and the
        // output uses the sum of `t1` over the slots.
        let table = crate::table::slot_table(30);
        let text = "t0 = el[B: 3, A: 2] * (r - 1)\nt1 = t0 * u\ny = t1 + x / 2";
        let candidate = Candidate::parse(text, &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap().total();
        assert!(loss < 1e-20, "the loss is {loss}");
        assert!(
            predict(&text.parse().unwrap(), &table).unwrap()[0]
                .loss
                .unwrap()
                < 1e-20
        );
    }

    #[test]
    fn slot_sum_can_use_a_trunk_expression_of_the_row_level() {
        // `t0` has one value for each row: 2 times the sum over the 3
        // slots of `x * u`.
        let table = crate::table::slot_table(30);
        let evaluation = Evaluation::new(&table);
        let direct = Candidate::parse("t0 = 2 * x * u\ny = t0", &table).unwrap();
        let through = Candidate::parse("t0 = 2 * x\nt1 = t0 * u\ny = t1", &table).unwrap();
        assert_eq!(
            evaluation.evaluate(&direct).unwrap().residuals,
            evaluation.evaluate(&through).unwrap().residuals
        );
    }

    #[test]
    fn trunk_expression_of_the_row_level_cannot_use_the_trunk() {
        let table = crate::table::slot_table(30);
        assert!(Candidate::parse("t0 = r * u\nt1 = t0 * x\ny = t1", &table).is_ok());
        assert!(matches!(
            Candidate::parse("t0 = x\nt1 = t0 * x\ny = t1", &table),
            Err(ModelError::UnknownVariable { variable, .. }) if variable == "t0"
        ));
        assert!(matches!(
            Candidate::parse("t0 = t1 * u\nt1 = r\ny = t0", &table),
            Err(ModelError::UnknownVariable { variable, .. }) if variable == "t1"
        ));
    }

    #[test]
    fn a_large_table_has_disjoint_subsamples_for_the_last_stage_of_the_fit() {
        // 12 000 rows with 3 slots are 36 000 samples. A subsample has
        // 8192 samples, 2730 rows.
        let large = Evaluation::new(&crate::table::slot_table(12_000));
        assert_eq!(large.polish_sample_count(), 4);
        let x = |index: usize| -> Vec<u64> {
            let sample = large.polish_sample(index).unwrap();
            let column = sample.inputs().column("x").unwrap();
            column.iter().map(|value| value.to_bits()).collect()
        };
        assert_eq!(x(0).len(), 2730);
        assert_ne!(x(0), x(1));
        assert_eq!(x(0), x(4));
        // A table that is not large has no subsample.
        let small = Evaluation::new(&crate::table::slot_table(300));
        assert_eq!(small.polish_sample_count(), 0);
        assert!(small.polish_sample(0).is_none());
    }

    #[test]
    fn output_cannot_use_a_stem() {
        let table = crate::table::slot_table(30);
        assert!(matches!(
            Candidate::parse("y = r + x", &table),
            Err(ModelError::UnknownVariable { variable, .. }) if variable == "r"
        ));
    }

    #[test]
    fn prediction_does_not_depend_on_the_order_of_the_categories() {
        let table = table("x,c\n1,Yes\n1,No\n", &[]);
        let model: Model = "y = c[No: 1, Yes: 2] * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert_eq!(predictions[0].values, vec![Some(2.0), Some(1.0)]);
    }

    #[test]
    fn prediction_in_chunks_is_the_prediction_of_all_rows() {
        let table = crate::table::slot_table(50);
        let model: Model = "t0 = el[A: 2, B: 3] * (r - 1) * u\ny = t0 + 1/2 * x / (x - 1/2)"
            .parse()
            .unwrap();
        let whole = predict_in_chunks(&model, &table, 50).unwrap();
        // The last of the 8 chunks has 1 row.
        let chunked = predict_in_chunks(&model, &table, 7).unwrap();
        assert_eq!(chunked, whole);
        assert_eq!(whole[0].values.len(), 50);
    }

    #[test]
    fn prediction_accepts_a_table_with_some_of_the_categories() {
        let table = table("x,c\n1,Yes\n3,Yes\n", &[]);
        let model: Model = "y = c[No: 1, Yes: 2] * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert_eq!(predictions[0].values, vec![Some(2.0), Some(6.0)]);
    }

    #[test]
    fn prediction_uses_the_mean_entry_for_a_category_that_the_model_does_not_have() {
        let table = table("x,c\n1,Yes\n1,Maybe\n", &[]);
        let model: Model = "y = c[No: 1, Yes: 2] * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert_eq!(predictions[0].values, vec![Some(2.0), Some(1.5)]);
    }

    /// Reads the text with the output `y` and the weight column `w`.
    fn weighted_table(text: &str) -> Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            weight: Some("w".to_string()),
            ..CsvOptions::default()
        };
        read_csv(text.as_bytes(), &options).unwrap()
    }

    /// Returns the loss of the model `y = 2 * x` over the table.
    fn loss_of_double(table: &Table) -> f64 {
        let candidate = Candidate::parse("y = 2 * x", table).unwrap();
        Evaluation::new(table).loss(&candidate).unwrap().total()
    }

    #[test]
    fn weighted_loss_is_the_loss_with_each_row_repeated() {
        // A weight of 3 is the same as 3 copies of the row.
        let weighted = weighted_table("x,w,y\n0,3,1\n1,1,3\n2,1,7\n");
        let repeated = table("x,y\n0,1\n0,1\n0,1\n1,3\n2,7\n", &["y"]);
        assert!((loss_of_double(&weighted) - loss_of_double(&repeated)).abs() < 1e-12);
    }

    #[test]
    fn weighted_loss_of_the_weighted_mean_is_one() {
        let table = weighted_table("x,w,y\n0,3,1\n1,1,3\n2,1,7\n");
        // The weighted mean is (3 * 1 + 3 + 7) / 5.
        let candidate = Candidate::parse("y = 13 / 5", &table).unwrap();
        let loss = Evaluation::new(&table).loss(&candidate).unwrap();
        assert!((loss.total() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn loss_depends_only_on_the_ratios_of_the_weights() {
        let small = weighted_table("x,w,y\n0,0.3,1\n1,0.1,3\n2,0.1,7\n");
        let large = weighted_table("x,w,y\n0,30,1\n1,10,3\n2,10,7\n");
        assert!((loss_of_double(&small) - loss_of_double(&large)).abs() < 1e-12);
    }

    #[test]
    fn row_with_a_small_weight_has_a_small_effect_on_the_loss() {
        // The model is exact for each row but the last row.
        let table = weighted_table("x,w,y\n0,1,0\n1,1,2\n2,1,4\n3,0.000001,60\n");
        assert!(loss_of_double(&table) < 1e-3);
    }

    #[test]
    fn prediction_of_a_table_with_weights_has_the_weighted_loss() {
        let table = weighted_table("x,w,y\n0,3,1\n1,1,3\n2,1,7\n");
        let model: Model = "y = 2 * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert!((predictions[0].loss.unwrap() - loss_of_double(&table)).abs() < 1e-12);
    }
}
