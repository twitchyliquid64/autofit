//! Reads a [`Table`] from CSV text.

use std::collections::HashMap;
use std::io;

use minicas::core::EnumTy;

use crate::error::CsvError;
use crate::table::{Input, Output, Table, Values, is_name, is_weight};

/// What [`read_csv`] does with an output name that is not in the header.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MissingOutput {
    /// Return [`CsvError::UnknownOutput`].
    #[default]
    Error,
    /// Leave the output out of the table. The evaluation of a model uses
    /// this, because the table does not need the output columns.
    Skip,
}

/// The options to read a table from CSV text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CsvOptions {
    /// The names of the output columns, in the order of the outputs of the
    /// table.
    pub outputs: Vec<String>,
    /// The names of the columns to leave out of the table.
    pub ignore: Vec<String>,
    /// What to do with an output name that is not in the header.
    pub missing_output: MissingOutput,
    /// The stems of the slot columns. See [`Table::with_slots`].
    pub slots: Vec<String>,
    /// The name of the column with the weight of each row, or `None` if
    /// all rows have the same weight. The column is not an input. See
    /// [`Table::with_weights`].
    pub weight: Option<String>,
}

/// The cells of one column, with the row of each cell counted from 1.
struct Cells<'a> {
    name: &'a str,
    cells: Vec<&'a str>,
}

impl Cells<'_> {
    /// Returns an iterator over the row (counted from 1) and the text of
    /// each cell.
    fn rows(&self) -> impl Iterator<Item = (usize, &str)> {
        self.cells
            .iter()
            .enumerate()
            .map(|(i, cell)| (i + 1, *cell))
    }

    /// Returns the value of each cell as an `f64`, or `None` if a cell is
    /// not a number. A number can be NaN or infinite.
    fn parse(&self) -> Option<Vec<f64>> {
        self.cells.iter().map(|cell| cell.parse().ok()).collect()
    }

    /// Returns an error if a value is NaN or infinite.
    fn check_finite(&self, values: &[f64]) -> Result<(), CsvError> {
        self.rows()
            .zip(values)
            .find(|(_, value)| !value.is_finite())
            .map_or(Ok(()), |((row, text), _)| {
                Err(CsvError::NonFinite {
                    row,
                    column: self.name.to_string(),
                    text: text.to_string(),
                })
            })
    }

    /// Returns the values of an output column.
    fn output(&self) -> Result<Output, CsvError> {
        let values = self
            .rows()
            .map(|(row, text)| {
                text.parse::<f64>().map_err(|_| CsvError::OutputNotReal {
                    row,
                    column: self.name.to_string(),
                    text: text.to_string(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.check_finite(&values)?;
        Ok(Output::new(self.name, values))
    }

    /// Returns the weight of each row.
    fn weights(&self) -> Result<Vec<f64>, CsvError> {
        self.rows()
            .map(|(row, text)| {
                text.parse::<f64>()
                    .ok()
                    .filter(|weight| is_weight(*weight))
                    .ok_or_else(|| CsvError::InvalidWeight {
                        row,
                        column: self.name.to_string(),
                        text: text.to_string(),
                    })
            })
            .collect()
    }

    /// Returns the values of an input column. The column is real if every
    /// cell is a number. Otherwise it is a category column.
    fn input(&self) -> Result<Input, CsvError> {
        match self.parse() {
            Some(values) => {
                self.check_finite(&values)?;
                Ok(Input::new(self.name, Values::Real(values)))
            }
            None => self.categories(),
        }
    }

    /// Returns a category column. The variants are the distinct cell texts
    /// in the order of their first row.
    fn categories(&self) -> Result<Input, CsvError> {
        if let Some((row, text)) = self.rows().find(|(_, text)| !is_name(text)) {
            return Err(CsvError::InvalidCategory {
                row,
                column: self.name.to_string(),
                text: text.to_string(),
            });
        }
        let (names, positions) = self.cells.iter().fold(
            (Vec::new(), HashMap::new()),
            |(mut names, mut positions), cell| {
                positions.entry(*cell).or_insert_with(|| {
                    names.push(*cell);
                    names.len() - 1
                });
                (names, positions)
            },
        );
        let ty = EnumTy::new(names)
            .expect("the names are valid, distinct, and not empty because the table has rows");
        let variants = self
            .cells
            .iter()
            .map(|cell| {
                ty.variant_at(positions[cell])
                    .expect("each position is the position of a name of the type")
            })
            .collect();
        Ok(Input::new(self.name, Values::Category { ty, variants }))
    }
}

/// Reads a table from CSV text with a header row. The columns in
/// `options.outputs` are the outputs. The columns in `options.ignore` are
/// not in the table. The column `options.weight`, if given, has the weight
/// of each row (see [`Table::with_weights`]). Every other column is an
/// input. The reader removes the spaces at the start and the end of each
/// cell.
///
/// An input column is real if every cell is a finite number. Otherwise it
/// is a category column, and each distinct cell text is a category.
///
/// A column name is a letter or `_`, then letters, digits and `_`, such as
/// `x`, `speed2` or `r_ij`. It is not `true` or `false`, and it is not `t`
/// followed by digits.
///
/// `options.slots` names the stems of the slot columns. For the stem `r`,
/// the input columns `r1`, `r2`, ... are the slots of a row. See
/// [`Table::with_slots`].
///
/// # Errors
///
/// Returns [`CsvError::Read`] if the text is not valid CSV,
/// [`CsvError::UnknownOutput`] if an output is not in the header and
/// `options.missing_output` is [`MissingOutput::Error`],
/// [`CsvError::UnknownIgnored`] if an ignored column is not in the header, [`CsvError::OutputIgnored`] if a
/// column is an output and ignored, [`CsvError::UnknownWeight`] if the
/// weight column is not in the header, [`CsvError::WeightColumnInUse`] if
/// the weight column is also an output or ignored,
/// [`CsvError::InvalidWeight`] for a weight that is not a finite number
/// larger than zero, [`CsvError::EmptyCell`] for an empty cell, [`CsvError::OutputNotReal`] for an output cell that is not a
/// number, [`CsvError::NonFinite`] for a number that is NaN or infinite,
/// [`CsvError::InvalidCategory`] for a category that is not a valid
/// variant name, and [`CsvError::Table`] if the columns do not make a
/// valid table or if the table does not have the slot columns of
/// `options.slots`.
pub fn read_csv(reader: impl io::Read, options: &CsvOptions) -> Result<Table, CsvError> {
    let mut reader = ::csv::ReaderBuilder::new()
        .trim(::csv::Trim::All)
        .from_reader(reader);
    let header = reader.headers().map_err(CsvError::Read)?.clone();
    let records = reader
        .records()
        .collect::<Result<Vec<_>, _>>()
        .map_err(CsvError::Read)?;
    let has = |name: &String| header.iter().any(|column| column == name);
    let outputs: Vec<&String> = match options.missing_output {
        MissingOutput::Error => match options.outputs.iter().find(|name| !has(name)) {
            Some(name) => return Err(CsvError::UnknownOutput(name.clone())),
            None => options.outputs.iter().collect(),
        },
        MissingOutput::Skip => options.outputs.iter().filter(|name| has(name)).collect(),
    };
    if let Some(name) = options.ignore.iter().find(|name| !has(name)) {
        return Err(CsvError::UnknownIgnored(name.clone()));
    }
    if let Some(name) = outputs.iter().find(|name| options.ignore.contains(name)) {
        return Err(CsvError::OutputIgnored(name.to_string()));
    }
    if let Some(name) = &options.weight {
        if !has(name) {
            return Err(CsvError::UnknownWeight(name.clone()));
        }
        if options.outputs.contains(name) || options.ignore.contains(name) {
            return Err(CsvError::WeightColumnInUse(name.clone()));
        }
    }
    let is_weight_column = |name: &str| options.weight.as_deref() == Some(name);
    let columns = header
        .iter()
        .enumerate()
        .filter(|(_, name)| !options.ignore.iter().any(|ignored| ignored == name))
        .map(|(index, name)| {
            let cells: Vec<&str> = records
                .iter()
                .map(|record| record.get(index).unwrap_or(""))
                .collect();
            match cells.iter().position(|cell| cell.is_empty()) {
                Some(row) => Err(CsvError::EmptyCell {
                    row: row + 1,
                    column: name.to_string(),
                }),
                None => Ok(Cells { name, cells }),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let inputs = columns
        .iter()
        .filter(|cells| !outputs.iter().any(|output| *output == cells.name))
        .filter(|cells| !is_weight_column(cells.name))
        .map(Cells::input)
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = outputs
        .iter()
        .map(|name| {
            columns
                .iter()
                .find(|cells| cells.name == name.as_str())
                .expect("each output is in the header")
                .output()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let weights = columns
        .iter()
        .find(|cells| is_weight_column(cells.name))
        .map(Cells::weights)
        .transpose()?;
    let table = Table::new(inputs, outputs)?.with_slots(&options.slots)?;
    Ok(match weights {
        Some(weights) => table.with_weights(weights)?,
        None => table,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::TableError;

    fn options(outputs: &[&str]) -> CsvOptions {
        CsvOptions {
            outputs: outputs.iter().map(|name| name.to_string()).collect(),
            ..CsvOptions::default()
        }
    }

    fn read(text: &str, outputs: &[&str]) -> Result<Table, CsvError> {
        read_csv(text.as_bytes(), &options(outputs))
    }

    #[test]
    fn reads_real_columns() {
        let table = read("x, y\n1, 2\n3, 4.5\n", &["y"]).unwrap();
        assert_eq!(table.rows(), 2);
        assert_eq!(table.inputs()[0].values(), &Values::Real(vec![1.0, 3.0]));
        assert_eq!(table.outputs()[0].values(), &[2.0, 4.5]);
    }

    #[test]
    fn detects_a_category_column() {
        let table = read("x,colour,y\n1,red,2\n2,blue,3\n3,red,4\n", &["y"]).unwrap();
        let Values::Category { ty, variants } = table.input("colour").unwrap().values() else {
            panic!("the column is not a category column");
        };
        assert_eq!(ty.names().collect::<Vec<_>>(), vec!["red", "blue"]);
        let names: Vec<&str> = variants.iter().map(|v| v.name()).collect();
        assert_eq!(names, vec!["red", "blue", "red"]);
    }

    #[test]
    fn empty_cell_names_row_and_column() {
        let error = read("x,y\n1,2\n,3\n", &["y"]).unwrap_err();
        assert!(matches!(error, CsvError::EmptyCell { row: 2, ref column } if column == "x"));
        assert_eq!(error.to_string(), "row 2, column `x`: the cell is empty");
    }

    #[test]
    fn output_that_is_not_a_number_names_row_and_column() {
        let error = read("x,y\n1,2\n2,big\n", &["y"]).unwrap_err();
        assert!(
            matches!(error, CsvError::OutputNotReal { row: 2, ref column, .. } if column == "y")
        );
    }

    #[test]
    fn non_finite_number_names_row_and_column() {
        let error = read("x,y\n1,2\ninf,3\n", &["y"]).unwrap_err();
        assert!(matches!(error, CsvError::NonFinite { row: 2, ref column, .. } if column == "x"));
    }

    #[test]
    fn invalid_category_names_row_and_column() {
        let error = read("x,y\na,2\n2b,3\n", &["y"]).unwrap_err();
        assert!(
            matches!(error, CsvError::InvalidCategory { row: 2, ref column, .. } if column == "x")
        );
    }

    #[test]
    fn unknown_output_is_an_error() {
        assert!(matches!(
            read("x,y\n1,2\n", &["z"]),
            Err(CsvError::UnknownOutput(name)) if name == "z"
        ));
    }

    #[test]
    fn missing_output_can_be_skipped() {
        let options = CsvOptions {
            outputs: vec!["y".to_string(), "z".to_string()],
            missing_output: MissingOutput::Skip,
            ..CsvOptions::default()
        };
        let table = read_csv("x,y\n1,2\n".as_bytes(), &options).unwrap();
        assert_eq!(table.outputs().len(), 1);
        assert_eq!(table.outputs()[0].name(), "y");
    }

    #[test]
    fn no_rows_is_an_error() {
        assert!(matches!(
            read("x,y\n", &["y"]),
            Err(CsvError::Table(TableError::NoRows))
        ));
    }

    #[test]
    fn no_inputs_is_an_error() {
        assert!(matches!(
            read("y\n1\n", &["y"]),
            Err(CsvError::Table(TableError::NoInputs))
        ));
    }

    #[test]
    fn ignored_column_is_not_in_the_table() {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ignore: vec!["id".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv("id,x,y\nA1,1,2\n".as_bytes(), &options).unwrap();
        assert!(table.input("id").is_none());
        assert!(table.input("x").is_some());
    }

    #[test]
    fn reserved_column_name_is_an_error() {
        assert!(matches!(
            read("t0,y\n1,2\n", &["y"]),
            Err(CsvError::Table(TableError::ReservedName(name))) if name == "t0"
        ));
    }

    /// Reads the text with the output `y` and the weight column `w`.
    fn read_weighted(text: &str) -> Result<Table, CsvError> {
        let options = CsvOptions {
            weight: Some("w".to_string()),
            ..options(&["y"])
        };
        read_csv(text.as_bytes(), &options)
    }

    #[test]
    fn weight_column_gives_the_weights_and_is_not_an_input() {
        let table = read_weighted("x,w,y\n1,0.5,2\n2,1,4\n").unwrap();
        assert_eq!(table.weights(), Some(&[0.5, 1.0][..]));
        assert_eq!(table.inputs().len(), 1);
        assert!(table.input("w").is_none());
    }

    #[test]
    fn column_is_an_input_if_it_is_not_named_as_the_weight_column() {
        let table = read("x,w,y\n1,0.5,2\n", &["y"]).unwrap();
        assert_eq!(table.weights(), None);
        assert!(table.input("w").is_some());
    }

    #[test]
    fn invalid_weight_names_row_and_column() {
        ["0", "-1", "nan", "inf", "high"]
            .into_iter()
            .for_each(|cell| {
                let text = format!("x,w,y\n1,1,2\n2,{cell},4\n");
                assert!(
                    matches!(
                        read_weighted(&text),
                        Err(CsvError::InvalidWeight { row: 2, column, text })
                            if column == "w" && text == cell
                    ),
                    "{cell}"
                );
            });
    }

    #[test]
    fn unknown_weight_column_is_an_error() {
        assert!(matches!(
            read_weighted("x,y\n1,2\n"),
            Err(CsvError::UnknownWeight(name)) if name == "w"
        ));
    }

    #[test]
    fn weight_column_that_is_an_output_or_ignored_is_an_error() {
        let as_output = CsvOptions {
            weight: Some("y".to_string()),
            ..options(&["y"])
        };
        let as_ignored = CsvOptions {
            weight: Some("w".to_string()),
            ignore: vec!["w".to_string()],
            ..options(&["y"])
        };
        [(as_output, "y"), (as_ignored, "w")]
            .into_iter()
            .for_each(|(options, expected)| {
                assert!(matches!(
                    read_csv("x,w,y\n1,1,2\n".as_bytes(), &options),
                    Err(CsvError::WeightColumnInUse(name)) if name == expected
                ));
            });
    }
}
