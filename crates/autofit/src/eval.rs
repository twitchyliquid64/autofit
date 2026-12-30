//! The `eval` command: evaluates a model over a table.

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

use autofit_core::{CsvOptions, MissingOutput, Model, Prediction, predict, read_csv};
use clap::Args;

use crate::error::CliError;

/// The arguments of the `eval` command.
#[derive(Args)]
pub struct EvalArgs {
    /// The model file
    model: PathBuf,
    /// The table file (CSV with a header row). A column name is a letter
    /// or `_`, then letters, digits and `_`
    table: PathBuf,
    /// An output column of the table (repeat for several). The default is
    /// each output of the model that the table has
    #[arg(short, long = "output", value_name = "COLUMN")]
    outputs: Vec<String>,
    /// A column to leave out (repeat for several)
    #[arg(long, value_name = "COLUMN")]
    ignore: Vec<String>,
    /// The column with the weight of each row in the loss. The column is
    /// not an input
    #[arg(long, value_name = "COLUMN")]
    weight_column: Option<String>,
    /// The stems of the slot columns that the search used, separated by
    /// commas
    #[arg(long, value_name = "STEMS", value_delimiter = ',')]
    slots: Vec<String>,
    /// The number of threads (default: one for each core)
    #[arg(short = 'j', long)]
    threads: Option<usize>,
}

/// Returns the text of a file.
fn read_file(path: &PathBuf) -> Result<String, CliError> {
    fs::read_to_string(path).map_err(|source| CliError::ReadFile {
        path: path.clone(),
        source,
    })
}

/// Writes the value of each output for each row as CSV. A row with no real
/// value has an empty cell.
fn write_predictions(out: &mut impl Write, predictions: &[Prediction]) -> io::Result<()> {
    let header: Vec<&str> = predictions.iter().map(|p| p.name.as_str()).collect();
    writeln!(out, "{}", header.join(","))?;
    let rows = predictions.first().map_or(0, |p| p.values.len());
    (0..rows).try_for_each(|row| {
        let cells: Vec<String> = predictions
            .iter()
            .map(|p| p.values[row].map_or_else(String::new, |v| v.to_string()))
            .collect();
        writeln!(out, "{}", cells.join(","))
    })
}

/// Runs the `eval` command. It writes the values to the standard output
/// and the loss of each output to the standard error. An output with no
/// real value for a row has no loss, and the command prints a warning
/// with the number of such rows.
pub fn run(args: EvalArgs) -> Result<(), CliError> {
    let model: Model = read_file(&args.model)?
        .parse()
        .map_err(|source| CliError::Model {
            path: args.model.clone(),
            source,
        })?;
    let (outputs, missing_output) = if args.outputs.is_empty() {
        let names = model.outputs().iter().map(|(name, _)| name.clone());
        (names.collect(), MissingOutput::Skip)
    } else {
        (args.outputs, MissingOutput::Error)
    };
    let options = CsvOptions {
        outputs,
        ignore: args.ignore,
        missing_output,
        slots: args.slots,
        weight: args.weight_column,
    };
    let table = read_csv(read_file(&args.table)?.as_bytes(), &options).map_err(|source| {
        CliError::Table {
            path: args.table.clone(),
            source,
        }
    })?;
    model
        .missing_categories(&table)
        .iter()
        .for_each(|missing| {
            eprintln!(
                "warning: the model has no entry for the category `{}` of `{}`; using the mean of the entries",
                missing.category, missing.column
            );
        });
    // With 0 threads, rayon uses one thread for each core.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads.unwrap_or(0))
        .build()
        .map_err(CliError::Threads)?;
    let predictions =
        pool.install(|| predict(&model, &table))
            .map_err(|source| CliError::Model {
                path: args.model.clone(),
                source,
            })?;
    write_predictions(&mut io::stdout().lock(), &predictions).map_err(CliError::Write)?;
    predictions.iter().for_each(|p| {
        let missing = p.values.iter().filter(|value| value.is_none()).count();
        match p.loss {
            Some(loss) => eprintln!("loss of {}: {loss:.6e}", p.name),
            None if missing > 0 => eprintln!(
                "warning: no loss of {}: the model has no real value for {missing} rows",
                p.name
            ),
            // The table does not have the output column.
            None => {}
        }
    });
    Ok(())
}
