//! The table of data: the input columns and the output columns.

use minicas::core::ast::Node;
use minicas::core::{EnumTy, Variant};
use minicas::stats::{Batch, BatchError};

use crate::error::TableError;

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
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    inputs: Vec<Input>,
    outputs: Vec<Output>,
    rows: usize,
}

/// Returns true if the name is letters followed by optional digits, and
/// minicas reads it as one variable with that name.
fn is_identifier(name: &str) -> bool {
    let digits = name.trim_end_matches(|c: char| c.is_ascii_digit());
    !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_alphabetic())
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
        })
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

    /// Returns the variance of the values of an output column. Returns 1 if
    /// the variance is zero, because the loss divides by the variance.
    ///
    /// # Panics
    ///
    /// Panics if the table has no output at `output_index`.
    pub fn output_variance(&self, output_index: usize) -> f64 {
        let values = &self.outputs[output_index].values;
        let count = values.len() as f64;
        let mean = values.iter().sum::<f64>() / count;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count;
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

#[cfg(test)]
mod tests {
    use super::*;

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
            Table::new(vec![real("x_1", &[1.0])], output("y")),
            Err(TableError::InvalidName("x_1".to_string()))
        );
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
    fn variance_of_a_constant_output_is_one() {
        let table = Table::new(
            vec![real("x", &[1.0, 2.0])],
            vec![Output::new("y", vec![3.0, 3.0])],
        )
        .unwrap();
        assert_eq!(table.output_variance(0), 1.0);
    }
}
