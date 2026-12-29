//! The table of data: the input columns and the output columns.

use std::sync::Arc;

use minicas::core::ast::Node;
use minicas::core::{EnumTy, Variant};
use minicas::stats::{Batch, BatchError};
use rand::seq::SliceRandom;

use crate::error::TableError;
use crate::rng::holdout_rng;

/// The values of an input column.
#[derive(Debug, Clone, PartialEq)]
pub enum Values {
    /// A real value for each row.
    Real(Vec<f64>),
    /// A category for each row. Each variant is of the type `ty`.
    Category {
        /// The enumeration type of the column. It has one variant for each
        /// category.
        ty: EnumTy,
        /// The variant of each row.
        variants: Vec<Variant>,
    },
}

impl Values {
    /// Returns the number of values.
    fn len(&self) -> usize {
        match self {
            Self::Real(values) => values.len(),
            Self::Category { variants, .. } => variants.len(),
        }
    }

    /// Returns the values at the rows, in that order. A category column
    /// keeps its type, with every category, also if some categories have
    /// no row.
    fn select(&self, rows: &[usize]) -> Self {
        match self {
            Self::Real(values) => Self::Real(rows.iter().map(|row| values[*row]).collect()),
            Self::Category { ty, variants } => Self::Category {
                ty: ty.clone(),
                variants: rows.iter().map(|row| variants[*row].clone()).collect(),
            },
        }
    }
}

/// An input column: a variable that an expression can use.
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    name: String,
    values: Values,
}

impl Input {
    /// Returns an input column with the name and the values.
    pub fn new(name: impl Into<String>, values: Values) -> Self {
        Self {
            name: name.into(),
            values,
        }
    }

    /// Returns the name of the column.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the values of the column.
    pub fn values(&self) -> &Values {
        &self.values
    }
}

/// An output column: the values that a model must calculate.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    name: String,
    values: Vec<f64>,
}

impl Output {
    /// Returns an output column with the name and the value of each row.
    pub fn new(name: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            values,
        }
    }

    /// Returns the name of the column.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the value of each row.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// A table of data. Each row is one sample: the values of the input
/// columns and the values of the output columns.
///
/// The constructor checks that the table has at least one row and one
/// input, that each column has one value for each row, that each real
/// value is finite, and that the column names are valid, unique and not
/// reserved. A table can have no output columns. A search needs at least
/// one output column, but the evaluation of a model does not.
///
/// A table can have slots. See [`Table::with_slots`]. A table can have a
/// weight for each row. See [`Table::with_weights`].
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    inputs: Vec<Input>,
    outputs: Vec<Output>,
    rows: usize,
    /// The stems of the slot columns. All stems have the same number of
    /// slots. The list is empty if the table has no slots.
    stems: Vec<Stem>,
    /// The weight of each row in the loss, or `None` if all rows have the
    /// same weight. See [`Table::with_weights`].
    weights: Option<Vec<f64>>,
}

/// A group of input columns with the same meaning for each slot of a row,
/// such as the distance to each neighbour of an atom. The columns have the
/// name of the stem followed by the number of the slot, from 1.
///
/// A trunk expression can use the name of the stem as a variable. The
/// expression is then a slot sum: its value for a row is the sum of the
/// values of the expression for each slot of the row.
#[derive(Debug, Clone, PartialEq)]
pub struct Stem {
    name: String,
    /// The index of the input column of each slot.
    columns: Vec<usize>,
    /// The enumeration type of a category stem: each category of each
    /// column of the stem. `None` for a real stem.
    ty: Option<EnumTy>,
}

impl Stem {
    /// Returns the name of the stem.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the index of the input column of each slot.
    pub(crate) fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// Returns the enumeration type of a category stem, or `None` for a
    /// real stem.
    pub fn ty(&self) -> Option<&EnumTy> {
        self.ty.as_ref()
    }
}

/// Returns each element `count` times, in order.
fn repeat_each<T: Clone>(values: &[T], count: usize) -> impl Iterator<Item = T> + '_ {
    values
        .iter()
        .flat_map(move |value| std::iter::repeat_n(value.clone(), count))
}

/// Returns true if the name is a letter or `_`, then letters, digits and
/// `_`. This is the rule of minicas for the name of a variable.
pub(crate) fn is_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Returns true if the name is a valid name and minicas reads it as one
/// variable with that name. minicas reads `true` and `false` as boolean
/// values, and not as variables.
fn is_identifier(name: &str) -> bool {
    is_name(name)
        && name
            .parse::<Node>()
            .is_ok_and(|node| node.as_var().is_some_and(|var| var.ident() == name))
}

/// Returns true if the name is `t` followed by one or more digits. These
/// names are for the trunk expressions of a model.
pub(crate) fn is_trunk_name(name: &str) -> bool {
    name.strip_prefix('t')
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
}

/// Returns an error if the name cannot be the name of a column.
fn check_name(name: &str) -> Result<(), TableError> {
    if !is_identifier(name) {
        Err(TableError::InvalidName(name.to_string()))
    } else if is_trunk_name(name) {
        Err(TableError::ReservedName(name.to_string()))
    } else {
        Ok(())
    }
}

/// Returns an error if a value is not finite. The row in the error counts
/// from 1.
fn check_finite(name: &str, values: &[f64]) -> Result<(), TableError> {
    values
        .iter()
        .position(|value| !value.is_finite())
        .map_or(Ok(()), |row| {
            Err(TableError::NonFinite {
                row: row + 1,
                column: name.to_string(),
            })
        })
}

/// Returns `true` if the value can be the weight of a row: a finite number
/// larger than zero.
pub(crate) fn is_weight(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl Table {
    /// Returns a table with the input columns and the output columns.
    ///
    /// # Errors
    ///
    /// Returns [`TableError::NoInputs`] if there are no inputs,
    /// [`TableError::NoRows`] if the columns are empty,
    /// [`TableError::LengthMismatch`] if two columns have different
    /// lengths, [`TableError::NonFinite`] if a real value is NaN or
    /// infinite, [`TableError::WrongEnum`] if a category column has a
    /// variant of a different type, and [`TableError::InvalidName`],
    /// [`TableError::ReservedName`] or [`TableError::DuplicateName`] for a
    /// column name that cannot be used.
    pub fn new(inputs: Vec<Input>, outputs: Vec<Output>) -> Result<Self, TableError> {
        let rows = inputs.first().ok_or(TableError::NoInputs)?.values.len();
        if rows == 0 {
            return Err(TableError::NoRows);
        }
        let columns = inputs
            .iter()
            .map(|input| (input.name.as_str(), input.values.len()))
            .chain(
                outputs
                    .iter()
                    .map(|output| (output.name.as_str(), output.values.len())),
            );
        columns
            .clone()
            .enumerate()
            .try_for_each(|(i, (name, len))| {
                check_name(name)?;
                if columns.clone().take(i).any(|(earlier, _)| earlier == name) {
                    return Err(TableError::DuplicateName(name.to_string()));
                }
                if len != rows {
                    return Err(TableError::LengthMismatch {
                        name: name.to_string(),
                        expected: rows,
                        found: len,
                    });
                }
                Ok(())
            })?;
        inputs.iter().try_for_each(|input| match &input.values {
            Values::Real(values) => check_finite(&input.name, values),
            Values::Category { ty, variants } => {
                if variants.iter().all(|variant| variant.ty() == ty) {
                    Ok(())
                } else {
                    Err(TableError::WrongEnum(input.name.clone()))
                }
            }
        })?;
        outputs
            .iter()
            .try_for_each(|output| check_finite(&output.name, &output.values))?;
        Ok(Self {
            inputs,
            outputs,
            rows,
            stems: Vec::new(),
            weights: None,
        })
    }

    /// Returns the table with a weight for each row. The loss of a model
    /// is then the weighted mean of the squared errors of the rows, so a
    /// row with a small weight has a small effect on the search. Only the
    /// ratios of the weights have an effect: the table with each weight
    /// multiplied by the same factor gives the same loss.
    ///
    /// # Errors
    ///
    /// Returns [`TableError::WeightCount`] if there is not one weight for
    /// each row, and [`TableError::InvalidWeight`] if a weight is not a
    /// finite number larger than zero.
    pub fn with_weights(self, weights: Vec<f64>) -> Result<Self, TableError> {
        if weights.len() != self.rows {
            return Err(TableError::WeightCount {
                expected: self.rows,
                found: weights.len(),
            });
        }
        if let Some(row) = weights.iter().position(|weight| !is_weight(*weight)) {
            return Err(TableError::InvalidWeight { row: row + 1 });
        }
        Ok(Self {
            weights: Some(weights),
            ..self
        })
    }

    /// Returns the weight of each row, or `None` if all rows have the same
    /// weight.
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Returns the weight of each row, with a mean of 1 over the rows of
    /// this table, or `None` if all rows have the same weight.
    pub(crate) fn relative_weights(&self) -> Option<Vec<f64>> {
        self.weights.as_ref().map(|weights| {
            let mean = weights.iter().sum::<f64>() / weights.len() as f64;
            weights.iter().map(|weight| weight / mean).collect()
        })
    }

    /// Returns the table with the weights of `other`. Both tables have the
    /// same rows.
    pub(crate) fn with_weights_of(self, other: &Self) -> Self {
        debug_assert_eq!(self.rows, other.rows);
        Self {
            weights: other.weights.clone(),
            ..self
        }
    }

    /// Returns the table with the slot columns of the stems. For the stem
    /// `r`, the slot columns are the input columns `r1`, `r2` and so on,
    /// up to the first number with no column.
    ///
    /// The slot columns stay input columns of the table. An empty list of
    /// stems gives a table with no slots.
    ///
    /// A trunk expression of a candidate that uses a stem has one value
    /// for each slot of each row. An output that uses the trunk expression
    /// gets the sum of the values of the slots of the row. A later trunk
    /// expression that uses a stem can use the value of the slot.
    ///
    /// # Errors
    ///
    /// Returns [`TableError::InvalidName`] if a stem is not a valid name,
    /// [`TableError::InvalidStem`] if a stem ends with a digit,
    /// [`TableError::ReservedName`] if a stem is the name of a trunk
    /// expression, [`TableError::DuplicateName`] if a stem occurs two
    /// times or is the name of a column, [`TableError::NoSlotColumn`] if
    /// the table has no column for slot 1 of a stem,
    /// [`TableError::SlotCountMismatch`] if two stems have different
    /// numbers of slots, and [`TableError::SlotTypeMismatch`] if the
    /// columns of a stem are not all real or all category columns.
    pub fn with_slots<S: AsRef<str>>(self, stems: &[S]) -> Result<Self, TableError> {
        let stems = stems
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let name = name.as_ref();
                // A digit at the end of a stem would be read as a part of
                // the number of the slot.
                if name.ends_with(|c: char| c.is_ascii_digit()) {
                    return Err(TableError::InvalidStem(name.to_string()));
                }
                check_name(name)?;
                let is_column = self
                    .inputs
                    .iter()
                    .map(|input| input.name.as_str())
                    .chain(self.outputs.iter().map(|output| output.name.as_str()))
                    .any(|column| column == name);
                if is_column || stems[..i].iter().any(|earlier| earlier.as_ref() == name) {
                    return Err(TableError::DuplicateName(name.to_string()));
                }
                self.stem(name)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some((first, other)) = stems.first().and_then(|first| {
            stems
                .iter()
                .find(|stem| stem.columns.len() != first.columns.len())
                .map(|other| (first, other))
        }) {
            return Err(TableError::SlotCountMismatch {
                stem: other.name.clone(),
                expected: first.columns.len(),
                found: other.columns.len(),
            });
        }
        Ok(Self { stems, ..self })
    }

    /// Returns the stem with the name and the slot columns of the table.
    fn stem(&self, name: &str) -> Result<Stem, TableError> {
        let columns: Vec<usize> = (1..)
            .map_while(|slot| {
                let column = format!("{name}{slot}");
                self.inputs.iter().position(|input| input.name == column)
            })
            .collect();
        if columns.is_empty() {
            return Err(TableError::NoSlotColumn(name.to_string()));
        }
        let types: Vec<&EnumTy> = columns
            .iter()
            .filter_map(|column| match &self.inputs[*column].values {
                Values::Category { ty, .. } => Some(ty),
                Values::Real(_) => None,
            })
            .collect();
        let ty = if types.is_empty() {
            None
        } else if types.len() == columns.len() {
            // Each category of each column, in the order of the first
            // column that has it.
            let names =
                types
                    .iter()
                    .flat_map(|ty| ty.names())
                    .fold(Vec::new(), |mut names, name| {
                        if !names.contains(&name) {
                            names.push(name);
                        }
                        names
                    });
            Some(EnumTy::new(names).expect("the names are valid, distinct and not empty"))
        } else {
            return Err(TableError::SlotTypeMismatch(name.to_string()));
        };
        Ok(Stem {
            name: name.to_string(),
            columns,
            ty,
        })
    }

    /// Returns the stems of the slot columns. The list is empty if the
    /// table has no slots.
    pub fn stems(&self) -> &[Stem] {
        &self.stems
    }

    /// Returns true if the expression uses a stem as a variable or as the
    /// selector of an embedding. A trunk expression that uses a stem is a
    /// slot sum.
    pub fn uses_stem(&self, node: &Node) -> bool {
        !self.stems.is_empty()
            && node.iter().any(|n| {
                let name = n
                    .as_var()
                    .map(|var| var.ident())
                    .or_else(|| n.as_embed().map(|embed| embed.selector().ident()));
                name.is_some_and(|name| self.stems.iter().any(|stem| stem.name == name))
            })
    }

    /// Returns the number of slots of each row, or `None` if the table
    /// has no slots.
    pub fn slot_count(&self) -> Option<usize> {
        self.stems.first().map(|stem| stem.columns.len())
    }

    /// Returns a batch with one sample for each slot of each row, or
    /// `None` if the table has no slots. The samples of a row are
    /// adjacent, in the order of the slots. The batch has a column for
    /// each stem, with the value of the slot, and a column for each input
    /// column, with the value of the row.
    pub(crate) fn slot_batch(&self) -> Option<Batch> {
        let slots = self.slot_count()?;
        let real = |index: usize| match &self.inputs[index].values {
            Values::Real(values) => values.as_slice(),
            Values::Category { .. } => unreachable!("a real stem has real columns"),
        };
        let reals = self
            .inputs
            .iter()
            .filter_map(|input| match &input.values {
                Values::Real(values) => {
                    Some((input.name.clone(), repeat_each(values, slots).collect()))
                }
                Values::Category { .. } => None,
            })
            .chain(
                self.stems
                    .iter()
                    .filter(|stem| stem.ty.is_none())
                    .map(|stem| {
                        let values: Vec<f64> = (0..self.rows)
                            .flat_map(|row| {
                                stem.columns.iter().map(move |column| real(*column)[row])
                            })
                            .collect();
                        (stem.name.clone(), values)
                    }),
            );
        let batch = Batch::new(reals).expect("the columns are finite and have distinct names");
        let batch = self
            .inputs
            .iter()
            .fold(batch, |batch, input| match &input.values {
                Values::Real(_) => batch,
                Values::Category { ty, variants } => batch
                    .with_categories(input.name.clone(), ty.clone(), repeat_each(variants, slots))
                    .expect("the column has a variant for each row and a distinct name"),
            });
        Some(self.stems.iter().fold(batch, |batch, stem| {
            let Some(ty) = &stem.ty else {
                return batch;
            };
            let variants: Vec<Variant> = (0..self.rows)
                .flat_map(|row| {
                    stem.columns
                        .iter()
                        .map(move |column| match &self.inputs[*column].values {
                            Values::Category { variants, .. } => ty
                                .variant(variants[row].name())
                                .expect("the type of the stem has each category of its columns"),
                            Values::Real(_) => unreachable!("a category stem has category columns"),
                        })
                })
                .collect();
            batch
                .with_categories(stem.name.clone(), ty.clone(), variants)
                .expect("the stem has a variant for each sample and a distinct name")
        }))
    }

    /// Returns the table with each category column in the type that
    /// `ty_of` gives for the name of the column. The categories of the rows
    /// do not change. Only the type of the column changes, and with it the
    /// order of the variants.
    ///
    /// A column keeps its type if `ty_of` gives no type, or if the type
    /// does not have each category of the column. The same rules apply to
    /// the type of a category stem.
    pub(crate) fn with_category_types<'a>(
        &self,
        ty_of: impl Fn(&str) -> Option<&'a EnumTy>,
    ) -> Self {
        let inputs = self
            .inputs
            .iter()
            .map(|input| {
                let Values::Category { variants, .. } = &input.values else {
                    return input.clone();
                };
                ty_of(&input.name)
                    .and_then(|ty| {
                        let variants = variants
                            .iter()
                            .map(|variant| ty.variant(variant.name()))
                            .collect::<Option<Vec<_>>>()?;
                        Some(Input::new(
                            input.name.as_str(),
                            Values::Category {
                                ty: ty.clone(),
                                variants,
                            },
                        ))
                    })
                    .unwrap_or_else(|| input.clone())
            })
            .collect();
        let stems = self
            .stems
            .iter()
            .map(|stem| {
                let ty = stem.ty.as_ref().map(|own| {
                    ty_of(&stem.name)
                        .filter(|ty| own.names().all(|name| ty.variant(name).is_some()))
                        .unwrap_or(own)
                        .clone()
                });
                Stem { ty, ..stem.clone() }
            })
            .collect();
        Self {
            inputs,
            outputs: self.outputs.clone(),
            rows: self.rows,
            stems,
            weights: self.weights.clone(),
        }
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the input columns.
    pub fn inputs(&self) -> &[Input] {
        &self.inputs
    }

    /// Returns the output columns.
    pub fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    /// Returns the input column with the name, or `None` if the table has
    /// no input column with that name.
    pub fn input(&self, name: &str) -> Option<&Input> {
        self.inputs.iter().find(|input| input.name == name)
    }

    /// Returns a table with at most `max_rows` rows, at equal distances in
    /// the table. A table with `max_rows` rows or fewer is returned whole.
    pub(crate) fn subsample(&self, max_rows: usize) -> Self {
        if self.rows <= max_rows {
            return self.clone();
        }
        self.select(&self.subsample_rows(max_rows))
    }

    /// Returns the table with the rows of the range, in the order of this
    /// table.
    pub(crate) fn rows_in(&self, range: std::ops::Range<usize>) -> Self {
        self.select(&range.collect::<Vec<_>>())
    }

    /// Returns the indices of the rows of [`Table::subsample`] for a table
    /// with more than `max_rows` rows.
    pub(crate) fn subsample_rows(&self, max_rows: usize) -> Vec<usize> {
        (0..max_rows).map(|i| i * self.rows / max_rows).collect()
    }

    /// Returns `count` tables with `rows` rows each. The rows of each table
    /// are at equal distances in this table, and no two of the tables have
    /// a row in common. This table has at least `count * rows` rows.
    pub(crate) fn disjoint_subsamples(&self, rows: usize, count: usize) -> Vec<Self> {
        (0..count)
            .map(|phase| {
                let picked: Vec<usize> = (0..rows)
                    .map(|i| (i * count + phase) * self.rows / (rows * count))
                    .collect();
                self.select(&picked)
            })
            .collect()
    }

    /// Returns the table with the rows at the indices, in that order.
    fn select(&self, rows: &[usize]) -> Self {
        Self {
            inputs: self
                .inputs
                .iter()
                .map(|input| Input::new(input.name.as_str(), input.values.select(rows)))
                .collect(),
            outputs: self
                .outputs
                .iter()
                .map(|output| {
                    let values = rows.iter().map(|row| output.values[*row]).collect();
                    Output::new(output.name.as_str(), values)
                })
                .collect(),
            rows: rows.len(),
            stems: self.stems.clone(),
            weights: self
                .weights
                .as_ref()
                .map(|weights| rows.iter().map(|row| weights[*row]).collect()),
        }
    }

    /// Splits the rows at random into a training table and a holdout
    /// table. The holdout table has `round(holdout_fraction * rows)` rows.
    /// The same seed gives the same split.
    ///
    /// # Errors
    ///
    /// Returns [`TableError::InvalidHoldout`] if either table would have no
    /// rows.
    pub fn split(&self, holdout_fraction: f64, seed: u64) -> Result<(Table, Table), TableError> {
        let holdout = (holdout_fraction * self.rows as f64).round();
        if !(holdout >= 1.0 && holdout < self.rows as f64) {
            return Err(TableError::InvalidHoldout {
                fraction: holdout_fraction,
                rows: self.rows,
            });
        }
        // The value is between 1 and the number of rows, so the conversion
        // is exact.
        let holdout = holdout as usize;
        let mut order: Vec<usize> = (0..self.rows).collect();
        order.shuffle(&mut holdout_rng(seed));
        let (test, train) = order.split_at(holdout);
        let sorted = |rows: &[usize]| {
            let mut rows = rows.to_vec();
            rows.sort_unstable();
            rows
        };
        Ok((self.select(&sorted(train)), self.select(&sorted(test))))
    }

    /// Returns the name of each output column, in order. Each candidate for
    /// the table shares the list.
    pub(crate) fn output_names(&self) -> Arc<[String]> {
        self.outputs.iter().map(|o| o.name.clone()).collect()
    }

    /// Returns the variance of the values of an output column. Returns 1 if
    /// the variance is zero, because the loss divides by the variance. If
    /// the table has weights, the mean and the variance are the weighted
    /// mean and the weighted variance.
    ///
    /// # Panics
    ///
    /// Panics if the table has no output at `output_index`.
    pub fn output_variance(&self, output_index: usize) -> f64 {
        let values = &self.outputs[output_index].values;
        let count = values.len() as f64;
        let variance = match self.relative_weights() {
            None => {
                let mean = values.iter().sum::<f64>() / count;
                values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count
            }
            Some(weights) => {
                let mean = values.iter().zip(&weights).map(|(v, w)| w * v).sum::<f64>() / count;
                let squares = values
                    .iter()
                    .zip(&weights)
                    .map(|(v, w)| w * (v - mean) * (v - mean));
                squares.sum::<f64>() / count
            }
        };
        if variance > 0.0 { variance } else { 1.0 }
    }

    /// Returns a batch with the input columns and the `extra` columns. If
    /// `output_index` is given, the values of that output are the targets
    /// of the batch.
    ///
    /// # Errors
    ///
    /// Returns an error if an `extra` column does not have one value for
    /// each row, has a value that is not finite, or has the name of
    /// another column.
    ///
    /// # Panics
    ///
    /// Panics if the table has no output at `output_index`.
    pub fn batch_for(
        &self,
        output_index: Option<usize>,
        extra: &[(String, Vec<f64>)],
    ) -> Result<Batch, BatchError> {
        let reals = self
            .inputs
            .iter()
            .filter_map(|input| match &input.values {
                Values::Real(values) => Some((input.name.clone(), values.clone())),
                Values::Category { .. } => None,
            })
            .chain(extra.iter().cloned());
        let batch = self
            .inputs
            .iter()
            .try_fold(Batch::new(reals)?, |batch, input| match &input.values {
                Values::Real(_) => Ok(batch),
                Values::Category { ty, variants } => {
                    batch.with_categories(input.name.clone(), ty.clone(), variants.iter().cloned())
                }
            })?;
        match output_index {
            Some(index) => batch.with_targets(self.outputs[index].values.clone()),
            None => Ok(batch),
        }
    }
}

/// Returns a table with 3 slots for tests. The stems are `el` (the
/// categories `A` and `B`), `r` and `u`. The table also has the real input
/// `x` and the output `y = 0.5 * x + sum over the slots of a * (r - 1) *
/// u`, where `a` is 2 for `A` and 3 for `B`.
#[cfg(test)]
pub(crate) fn slot_table(rows: usize) -> Table {
    use crate::csv::{CsvOptions, read_csv};

    // A value between 0 and 1 that changes with each index.
    let value = |i: usize| (i * 37 % 101) as f64 / 101.0;
    let lines: Vec<String> = (0..rows)
        .map(|row| {
            let x = value(row + 500);
            let slots: Vec<(&str, f64, f64)> = (0..3)
                .map(|slot| {
                    let i = 3 * row + slot;
                    let el = if (i * 7 + row) % 3 == 0 { "B" } else { "A" };
                    (el, 0.5 + 2.0 * value(i), 2.0 * value(i + 50) - 1.0)
                })
                .collect();
            let y: f64 = 0.5 * x
                + slots
                    .iter()
                    .map(|(el, r, u)| if *el == "A" { 2.0 } else { 3.0 } * (r - 1.0) * u)
                    .sum::<f64>();
            let cells: Vec<String> = slots
                .iter()
                .map(|(el, r, u)| format!("{el},{r},{u}"))
                .collect();
            format!("{},{x},{y}", cells.join(","))
        })
        .collect();
    let text = format!("el1,r1,u1,el2,r2,u2,el3,r3,u3,x,y\n{}", lines.join("\n"));
    let options = CsvOptions {
        outputs: vec!["y".to_string()],
        slots: vec!["el".to_string(), "r".to_string(), "u".to_string()],
        ..CsvOptions::default()
    };
    read_csv(text.as_bytes(), &options).unwrap()
}

/// Returns a table with 3 slots and 2 outputs for tests. The stems are
/// `el` (the categories `A` and `B`), `r`, `ux` and `uy`. The outputs are
/// `fa`, the sum over the slots of `g * ux`, and `fb`, the sum of `g *
/// uy`, where `g = a * (r - 1)` and `a` is 2 for `A` and 3 for `B`.
#[cfg(test)]
pub(crate) fn shared_slot_table(rows: usize) -> Table {
    use crate::csv::{CsvOptions, read_csv};

    // A value between 0 and 1 that changes with each index.
    let value = |i: usize| (i * 37 % 101) as f64 / 101.0;
    let lines: Vec<String> = (0..rows)
        .map(|row| {
            let slots: Vec<(&str, f64, f64, f64)> = (0..3)
                .map(|slot| {
                    let i = 3 * row + slot;
                    let el = if (i * 7 + row) % 3 == 0 { "B" } else { "A" };
                    let r = 0.5 + 2.0 * value(i);
                    (
                        el,
                        r,
                        2.0 * value(i + 50) - 1.0,
                        2.0 * value(2 * i + 7) - 1.0,
                    )
                })
                .collect();
            let g = |el: &str, r: f64| if el == "A" { 2.0 } else { 3.0 } * (r - 1.0);
            let fa: f64 = slots.iter().map(|(el, r, ux, _)| g(el, *r) * ux).sum();
            let fb: f64 = slots.iter().map(|(el, r, _, uy)| g(el, *r) * uy).sum();
            let cells: Vec<String> = slots
                .iter()
                .map(|(el, r, ux, uy)| format!("{el},{r},{ux},{uy}"))
                .collect();
            format!("{},{fa},{fb}", cells.join(","))
        })
        .collect();
    let header = "el1,r1,ux1,uy1,el2,r2,ux2,uy2,el3,r3,ux3,uy3,fa,fb";
    let options = CsvOptions {
        outputs: vec!["fa".to_string(), "fb".to_string()],
        slots: ["el", "r", "ux", "uy"].map(String::from).to_vec(),
        ..CsvOptions::default()
    };
    read_csv(
        format!("{header}\n{}", lines.join("\n")).as_bytes(),
        &options,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_batch_has_one_sample_for_each_slot_of_each_row() {
        let table = slot_table(4);
        assert_eq!(table.slot_count(), Some(3));
        assert_eq!(table.slot_batch().unwrap().sample_count(), 12);
    }

    #[test]
    fn stem_errors() {
        let table = || {
            Table::new(
                vec![
                    real("a1", &[1.0]),
                    real("a2", &[1.0]),
                    real("b1", &[1.0]),
                    real("c", &[1.0]),
                ],
                Vec::new(),
            )
            .unwrap()
        };
        assert_eq!(
            table().with_slots(&["z"]),
            Err(TableError::NoSlotColumn("z".to_string()))
        );
        assert_eq!(
            table().with_slots(&["c"]),
            Err(TableError::DuplicateName("c".to_string()))
        );
        assert_eq!(
            table().with_slots(&["a", "b"]),
            Err(TableError::SlotCountMismatch {
                stem: "b".to_string(),
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            table().with_slots(&["a1"]),
            Err(TableError::InvalidStem("a1".to_string()))
        );
        assert_eq!(table().with_slots(&["a"]).unwrap().slot_count(), Some(2));
    }

    fn real(name: &str, values: &[f64]) -> Input {
        Input::new(name, Values::Real(values.to_vec()))
    }

    #[test]
    fn rejects_invalid_and_reserved_names() {
        let output = |name: &str| vec![Output::new(name, vec![1.0])];
        assert_eq!(
            Table::new(vec![real("x", &[1.0])], output("t3")),
            Err(TableError::ReservedName("t3".to_string()))
        );
        assert_eq!(
            Table::new(vec![real("x-1", &[1.0])], output("y")),
            Err(TableError::InvalidName("x-1".to_string()))
        );
        assert_eq!(
            Table::new(vec![real("true", &[1.0])], output("y")),
            Err(TableError::InvalidName("true".to_string()))
        );
        assert!(Table::new(vec![real("x_1", &[1.0])], output("max_rate2_b")).is_ok());
        assert!(Table::new(vec![real("_x", &[1.0])], output("t_3")).is_ok());
        assert_eq!(
            Table::new(vec![real("1x", &[1.0])], output("y")),
            Err(TableError::InvalidName("1x".to_string()))
        );
        assert!(Table::new(vec![real("speed2", &[1.0])], output("t")).is_ok());
    }

    #[test]
    fn rejects_duplicate_names() {
        assert_eq!(
            Table::new(vec![real("x", &[1.0])], vec![Output::new("x", vec![1.0])]),
            Err(TableError::DuplicateName("x".to_string()))
        );
    }

    #[test]
    fn split_is_deterministic_and_keeps_every_row() {
        let values: Vec<f64> = (0..10).map(f64::from).collect();
        let table = Table::new(
            vec![real("x", &values)],
            vec![Output::new("y", values.clone())],
        )
        .unwrap();
        let (train, holdout) = table.split(0.3, 7).unwrap();
        assert_eq!((train.rows(), holdout.rows()), (7, 3));
        assert_eq!(
            table.split(0.3, 7).unwrap(),
            (train.clone(), holdout.clone())
        );
        let mut all: Vec<f64> = train.outputs()[0]
            .values()
            .iter()
            .chain(holdout.outputs()[0].values())
            .copied()
            .collect();
        all.sort_by(f64::total_cmp);
        assert_eq!(all, values);
    }

    #[test]
    fn split_with_an_empty_part_is_an_error() {
        let table = Table::new(vec![real("x", &[1.0, 2.0])], Vec::new()).unwrap();
        assert!(table.split(0.1, 0).is_err());
        assert!(table.split(0.9, 0).is_err());
    }

    #[test]
    fn variance_of_a_constant_output_is_one() {
        let table = Table::new(
            vec![real("x", &[1.0, 2.0])],
            vec![Output::new("y", vec![3.0, 3.0])],
        )
        .unwrap();
        assert_eq!(table.output_variance(0), 1.0);
    }

    /// Returns a table with the input `x` and the output `y`.
    fn xy(x: &[f64], y: &[f64]) -> Table {
        Table::new(vec![real("x", x)], vec![Output::new("y", y.to_vec())]).unwrap()
    }

    #[test]
    fn a_table_has_no_weights_by_default() {
        assert_eq!(xy(&[1.0, 2.0], &[1.0, 2.0]).weights(), None);
    }

    #[test]
    fn rejects_a_list_of_weights_with_the_wrong_length() {
        assert_eq!(
            xy(&[1.0, 2.0], &[1.0, 2.0]).with_weights(vec![1.0]),
            Err(TableError::WeightCount {
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn rejects_a_weight_that_is_not_a_finite_number_larger_than_zero() {
        [0.0, -1.0, f64::NAN, f64::INFINITY]
            .into_iter()
            .for_each(|weight| {
                assert_eq!(
                    xy(&[1.0, 2.0], &[1.0, 2.0]).with_weights(vec![1.0, weight]),
                    Err(TableError::InvalidWeight { row: 2 }),
                    "{weight}"
                );
            });
    }

    #[test]
    fn each_part_of_a_split_keeps_the_weights_of_its_rows() {
        // The weight of each row is its value of `x`.
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        let table = xy(&x, &x).with_weights(x.clone()).unwrap();
        let (train, test) = table.split(0.3, 7).unwrap();
        [train, test].iter().for_each(|part| {
            let Values::Real(x) = part.inputs()[0].values() else {
                panic!("the column is real");
            };
            assert_eq!(part.weights(), Some(x.as_slice()));
        });
    }

    #[test]
    fn a_subsample_keeps_the_weights_of_its_rows() {
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        let sample = xy(&x, &x).with_weights(x.clone()).unwrap().subsample(5);
        assert_eq!(sample.weights(), Some(&[1.0, 3.0, 5.0, 7.0, 9.0][..]));
    }

    #[test]
    fn weighted_variance_is_the_variance_with_each_row_repeated() {
        // A weight of 3 is the same as 3 copies of the row.
        let weighted = xy(&[1.0, 2.0, 3.0], &[0.0, 4.0, 6.0])
            .with_weights(vec![3.0, 1.0, 1.0])
            .unwrap();
        let repeated = xy(&[1.0, 1.0, 1.0, 2.0, 3.0], &[0.0, 0.0, 0.0, 4.0, 6.0]);
        assert!((weighted.output_variance(0) - repeated.output_variance(0)).abs() < 1e-12);
    }

    #[test]
    fn equal_weights_do_not_change_the_variance() {
        let table = xy(&[1.0, 2.0, 3.0], &[0.0, 4.0, 6.0]);
        let weighted = table.clone().with_weights(vec![0.5; 3]).unwrap();
        assert!((weighted.output_variance(0) - table.output_variance(0)).abs() < 1e-12);
    }
}
