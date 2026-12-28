//! The evaluation of a candidate over a table: the batches of each
//! output, the loss, and the validity checks.

use std::borrow::Cow;

use minicas::core::ast::Node;
use minicas::stats::{Batch, BatchTrace, Pass, Program};

use crate::candidate::{Candidate, Model, trunk_name};
use crate::error::ModelError;
use crate::table::{Table, Values};

/// The reason that a candidate is not valid for a table.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Invalid {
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

/// The loss of a candidate: the loss of each output and their sum.
///
/// The loss of one output is the mean squared error divided by the
/// variance of the targets of that output. An expression that always gives
/// the mean of the targets has a loss of 1.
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

/// Returns the mean squared residual divided by the variance, or `None` if
/// a residual is missing. The position of the first missing residual is
/// the error value.
fn relative_loss(
    residuals: impl ExactSizeIterator<Item = Option<f64>>,
    variance: f64,
) -> Result<f64, usize> {
    let count = residuals.len() as f64;
    residuals
        .enumerate()
        .try_fold(0.0, |sum, (row, residual)| {
            residual.map(|r| sum + r * r).ok_or(row)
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

/// Returns the value of the expression for each row of the batch, or `None`
/// if a row has no real value.
pub(crate) fn all_values(node: &Node, batch: &Batch) -> Option<Vec<f64>> {
    values(node, batch).into_iter().collect()
}

/// Returns the batch for a trunk expression of the table and the number of
/// samples of the batch for each row. `inputs` is the batch of the inputs
/// and `slot_inputs` is the batch of the slots, if the table has slots.
fn trunk_batch<'a>(
    node: &Node,
    table: &Table,
    inputs: &'a Batch,
    slot_inputs: Option<&'a Batch>,
) -> (&'a Batch, usize) {
    match (slot_inputs, table.slot_count()) {
        (Some(batch), Some(slots)) if table.uses_stem(node) => (batch, slots),
        _ => (inputs, 1),
    }
}

/// Returns the value of a trunk expression for each row of the table, or
/// `None` for a row where the expression has no real value. See
/// [`trunk_batch`] for the batches.
fn trunk_values(
    node: &Node,
    table: &Table,
    inputs: &Batch,
    slot_inputs: Option<&Batch>,
) -> Vec<Option<f64>> {
    let (batch, slots) = trunk_batch(node, table, inputs, slot_inputs);
    let samples = values(node, batch);
    if slots == 1 {
        return samples;
    }
    samples
        .chunks(slots)
        .map(|row| row.iter().copied().sum::<Option<f64>>())
        .collect()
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
    variances: Vec<f64>,
    /// See [`Evaluation::orders`].
    orders: Vec<Vec<usize>>,
}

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
        Self {
            fit_sample,
            ..Self::without_fit_sample(table)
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
        Self {
            orders,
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
            variances: (0..table.outputs().len())
                .map(|i| table.output_variance(i))
                .collect(),
        }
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

    /// Returns the batch for a trunk expression and the number of samples
    /// of the batch for each row of the table. A slot sum uses the batch
    /// of the slots. Each other trunk expression uses the batch of the
    /// inputs, with one sample for each row.
    pub(crate) fn trunk_batch(&self, node: &Node) -> (&Batch, usize) {
        trunk_batch(node, &self.table, &self.inputs, self.slot_inputs.as_ref())
    }

    /// Returns the value of a trunk expression for each row, or `None` for
    /// a row where the expression has no real value. The value of a slot
    /// sum is the sum of the values of the expression for each slot of the
    /// row.
    pub(crate) fn trunk_values(&self, node: &Node) -> Vec<Option<f64>> {
        trunk_values(node, &self.table, &self.inputs, self.slot_inputs.as_ref())
    }

    /// Returns the value of each trunk expression for each row, as the
    /// extra columns of a batch.
    ///
    /// # Errors
    ///
    /// Returns [`Invalid::TrunkNoValue`] if a trunk expression has no real
    /// value for a row.
    fn trunk_columns(&self, trunk: &[Node]) -> Result<Vec<(String, Vec<f64>)>, Invalid> {
        trunk
            .iter()
            .enumerate()
            .map(|(i, node)| {
                self.trunk_values(node)
                    .into_iter()
                    .enumerate()
                    .map(|(row, value)| {
                        value
                            .filter(|v| v.is_finite())
                            .ok_or(Invalid::TrunkNoValue {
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
    /// Returns [`Invalid::TrunkNoValue`] if a trunk expression has no real
    /// value for a row.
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

    /// Returns the loss and the residuals of one output expression over its
    /// batch.
    fn evaluate_output(
        &self,
        output_index: usize,
        node: &Node,
        batch: &Batch,
    ) -> Result<(f64, Vec<f64>), Invalid> {
        let name = || self.table.outputs()[output_index].name().to_string();
        let residuals = BatchTrace::collect(node, batch)
            .residuals()
            .enumerate()
            .map(|(row, residual)| {
                residual.ok_or_else(|| Invalid::NoValue {
                    output: name(),
                    row: row + 1,
                })
            })
            .collect::<Result<Vec<f64>, _>>()?;
        let squares: f64 = residuals.iter().map(|r| r * r).sum();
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
    /// has no real value for a row, or if a loss is not finite.
    pub fn evaluate(&self, candidate: &Candidate) -> Result<Evaluated, Invalid> {
        let batches = self.batches(candidate)?;
        let (outputs, residuals): (Vec<f64>, Vec<Vec<f64>>) = candidate
            .outputs()
            .iter()
            .zip(batches.iter())
            .enumerate()
            .map(|(i, (node, batch))| self.evaluate_output(i, node, batch))
            .collect::<Result<Vec<_>, _>>()?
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
/// The categories of a column can be in a different order in the table and
/// in the embeddings of the model. The table can also have only some of
/// the categories of an embedding.
///
/// # Errors
///
/// Returns the errors of [`Model::check_variables`]. A category of the
/// table that an embedding does not have gives
/// [`ModelError::WrongVariants`].
pub fn predict(model: &Model, table: &Table) -> Result<Vec<Prediction>, ModelError> {
    // The type of a category column has the categories in the order of
    // their first row, so two tables with the same categories can have
    // different types. Use the types of the model.
    let table = &table.with_category_types(|name| model.embedding_ty(name));
    model.check_variables(table)?;
    let inputs = table
        .batch_for(None, &[])
        .expect("the table checked its columns");
    let slot_inputs = table.slot_batch();
    let trunk: Vec<Vec<Option<f64>>> = model
        .trunk()
        .iter()
        .map(|node| trunk_values(node, table, &inputs, slot_inputs.as_ref()))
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
    Ok(model
        .outputs()
        .iter()
        .map(|(name, node)| {
            let values: Vec<Option<f64>> = values(node, &batch)
                .into_iter()
                .zip(&complete)
                .map(|(value, complete)| value.filter(|_| *complete))
                .collect();
            let loss = table
                .outputs()
                .iter()
                .position(|output| output.name() == name)
                .and_then(|i| {
                    let residuals = values
                        .iter()
                        .zip(table.outputs()[i].values())
                        .map(|(value, target)| value.map(|v| target - v));
                    relative_loss(residuals, table.output_variance(i)).ok()
                });
            Prediction {
                name: name.clone(),
                values,
                loss,
            }
        })
        .collect())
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
    fn prediction_accepts_a_table_with_some_of_the_categories() {
        let table = table("x,c\n1,Yes\n3,Yes\n", &[]);
        let model: Model = "y = c[No: 1, Yes: 2] * x".parse().unwrap();
        let predictions = predict(&model, &table).unwrap();
        assert_eq!(predictions[0].values, vec![Some(2.0), Some(6.0)]);
    }

    #[test]
    fn prediction_with_a_category_that_the_model_does_not_have_is_an_error() {
        let table = table("x,c\n1,Yes\n1,Maybe\n", &[]);
        let model: Model = "y = c[No: 1, Yes: 2] * x".parse().unwrap();
        assert!(matches!(
            predict(&model, &table),
            Err(ModelError::WrongVariants { variable, .. }) if variable == "c"
        ));
    }
}
