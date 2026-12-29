//! The error types of autofit-core.

use minicas::core::ast::ParseError;

/// An error from the construction of a [`Table`](crate::Table).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum TableError {
    /// The table has no rows.
    #[error("the table has no rows")]
    NoRows,
    /// The table has no input columns.
    #[error("the table has no input columns")]
    NoInputs,
    /// A column name or a stem is not a valid minicas identifier.
    #[error(
        "the name `{0}` is not a valid identifier: use a letter or `_`, then letters, digits and `_` (for example `x`, `speed2` or `r_ij`), and not `true` or `false`"
    )]
    InvalidName(String),
    /// A stem ends with a digit.
    #[error(
        "the stem `{0}` ends with a digit: the digits at the end of a slot column are the number of the slot"
    )]
    InvalidStem(String),
    /// A column name is `t` followed by digits. These names are for the
    /// trunk expressions of a model.
    #[error(
        "the column name `{0}` is reserved: `t` followed by digits is the name of a trunk expression"
    )]
    ReservedName(String),
    /// Two columns have the same name.
    #[error("the table has two columns with the name `{0}`")]
    DuplicateName(String),
    /// A column does not have one value for each row.
    #[error("column `{name}` has {found} values, but the table has {expected} rows")]
    LengthMismatch {
        /// The name of the column.
        name: String,
        /// The number of rows of the table.
        expected: usize,
        /// The number of values in the column.
        found: usize,
    },
    /// A real column has a value that is NaN or infinite.
    #[error("row {row}, column `{column}`: the value is not a finite number")]
    NonFinite {
        /// The row, counted from 1.
        row: usize,
        /// The name of the column.
        column: String,
    },
    /// A holdout fraction gives a training table or a holdout table with
    /// no rows.
    #[error(
        "a holdout fraction of {fraction} of {rows} rows leaves no rows for the search or for the holdout"
    )]
    InvalidHoldout {
        /// The holdout fraction.
        fraction: f64,
        /// The number of rows of the table.
        rows: usize,
    },
    /// A category column has a variant of a different enumeration type.
    #[error("column `{0}` has a variant that is not of the type of the column")]
    WrongEnum(String),
    /// The table has no column for the first slot of a stem.
    #[error("the table has no input column `{0}1` for the first slot of the stem `{0}`")]
    NoSlotColumn(String),
    /// Two stems have different numbers of slots.
    #[error("the stem `{stem}` has {found} slots, but the first stem has {expected} slots")]
    SlotCountMismatch {
        /// The name of the stem.
        stem: String,
        /// The number of slots of the first stem.
        expected: usize,
        /// The number of slots of this stem.
        found: usize,
    },
    /// The columns of a stem are not all real or all category columns.
    #[error("the columns of the stem `{0}` are not all real columns or all category columns")]
    SlotTypeMismatch(String),
    /// The list of weights does not have one weight for each row.
    #[error("there are {found} weights, but the table has {expected} rows")]
    WeightCount {
        /// The number of rows of the table.
        expected: usize,
        /// The number of weights.
        found: usize,
    },
    /// A weight is not a finite number larger than zero.
    #[error("row {row}: the weight is not a finite number larger than zero")]
    InvalidWeight {
        /// The row, counted from 1.
        row: usize,
    },
}

/// An error from the conversion of CSV text to a [`Table`](crate::Table).
///
/// A row number counts the data rows from 1. The header is not a data row.
#[derive(Debug, thiserror::Error)]
pub enum CsvError {
    /// The CSV text cannot be read.
    #[error("cannot read the CSV data")]
    Read(#[source] ::csv::Error),
    /// The header names an output column that is not in the table.
    #[error("the output column `{0}` is not in the table")]
    UnknownOutput(String),
    /// The header names an ignored column that is not in the table.
    #[error("the ignored column `{0}` is not in the table")]
    UnknownIgnored(String),
    /// The caller names a column as an output and as ignored.
    #[error("the column `{0}` is an output and is also ignored")]
    OutputIgnored(String),
    /// The caller names a weight column that is not in the table.
    #[error("the weight column `{0}` is not in the table")]
    UnknownWeight(String),
    /// The caller names a column as the weight column and also as an
    /// output or as ignored.
    #[error("the weight column `{0}` is also an output or an ignored column")]
    WeightColumnInUse(String),
    /// A cell of the weight column is not a finite number larger than
    /// zero.
    #[error(
        "row {row}, column `{column}`: the weight `{text}` is not a finite number larger than zero"
    )]
    InvalidWeight {
        /// The row, counted from 1.
        row: usize,
        /// The name of the column.
        column: String,
        /// The text of the cell.
        text: String,
    },
    /// A cell is empty.
    #[error("row {row}, column `{column}`: the cell is empty")]
    EmptyCell {
        /// The row, counted from 1.
        row: usize,
        /// The name of the column.
        column: String,
    },
    /// A cell of an output column is not a number.
    #[error("row {row}, column `{column}`: the output value `{text}` is not a number")]
    OutputNotReal {
        /// The row, counted from 1.
        row: usize,
        /// The name of the column.
        column: String,
        /// The text of the cell.
        text: String,
    },
    /// A cell is a number that is NaN or infinite.
    #[error("row {row}, column `{column}`: the value `{text}` is not a finite number")]
    NonFinite {
        /// The row, counted from 1.
        row: usize,
        /// The name of the column.
        column: String,
        /// The text of the cell.
        text: String,
    },
    /// A cell of a category column is not a valid variant name.
    #[error(
        "row {row}, column `{column}`: the category `{text}` is not a valid name: use a letter or `_`, then letters, digits and `_`"
    )]
    InvalidCategory {
        /// The row, counted from 1.
        row: usize,
        /// The name of the column.
        column: String,
        /// The text of the cell.
        text: String,
    },
    /// The columns do not make a valid table.
    #[error("the CSV data is not a valid table")]
    Table(#[from] TableError),
}

/// An error in the text of a model, or a model that does not agree with a
/// table.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ModelError {
    /// A line is not of the form `name = expression`.
    #[error("line {line}: expected `name = expression`")]
    MissingEquals {
        /// The line, counted from 1.
        line: usize,
    },
    /// The name on the left of `=` is not a valid identifier.
    #[error("line {line}: `{name}` is not a valid name")]
    InvalidName {
        /// The line, counted from 1.
        line: usize,
        /// The name.
        name: String,
    },
    /// The expression on the right of `=` does not parse.
    #[error("line {line}: the expression of `{name}` does not parse")]
    Parse {
        /// The line, counted from 1.
        line: usize,
        /// The name on the left of `=`.
        name: String,
        /// The error of the parser.
        #[source]
        source: ParseError,
    },
    /// A trunk expression is not in its place. Trunk expressions come
    /// first, in the order `t0`, `t1`, and so on.
    #[error(
        "line {line}: expected the trunk expression `t{expected}` or an output, found `{found}`"
    )]
    TrunkOrder {
        /// The line, counted from 1.
        line: usize,
        /// The index of the next trunk expression.
        expected: usize,
        /// The name on the line.
        found: String,
    },
    /// Two lines give the same output.
    #[error("line {line}: the output `{name}` occurs two times")]
    DuplicateOutput {
        /// The line, counted from 1.
        line: usize,
        /// The name of the output.
        name: String,
    },
    /// The model has no output.
    #[error("the model has no output")]
    NoOutputs,
    /// The model has no expression for an output column of the table.
    #[error("the model has no expression for the output `{0}`")]
    MissingOutput(String),
    /// The model has an expression for a column that is not an output of
    /// the table.
    #[error("the model has an expression for `{0}`, which is not an output of the table")]
    UnknownOutput(String),
    /// An expression uses a variable that it cannot use. A trunk expression
    /// can use the input columns. An output can use the input columns and
    /// the trunk expressions.
    #[error("the expression of `{expression}` uses `{variable}`, which is not an input column")]
    UnknownVariable {
        /// The name of the expression.
        expression: String,
        /// The name of the variable.
        variable: String,
    },
    /// An expression uses a category column as a number, or a real column
    /// as the selector of an embedding.
    #[error("the expression of `{expression}` uses the column `{variable}` with the wrong type")]
    WrongType {
        /// The name of the expression.
        expression: String,
        /// The name of the variable.
        variable: String,
    },
    /// An embedding does not have one entry for each category of its
    /// column, in the order of the column.
    #[error(
        "the expression of `{expression}` has an embedding over `{variable}` whose variants are not the categories of the column"
    )]
    WrongVariants {
        /// The name of the expression.
        expression: String,
        /// The name of the selector variable.
        variable: String,
    },
}
