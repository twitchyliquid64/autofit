//! Tests of a search on a table with a weight for each row.

use autofit_core::{
    Candidate, CsvOptions, Evaluation, NodeCountPenalty, PopulationOptions, Search, SearchOptions,
    StrategyOptions, Table, read_csv,
};

/// The number of rows with the correct output.
const GOOD_ROWS: usize = 60;

/// The number of rows with an output that is not correct.
const BAD_ROWS: usize = 20;

/// Returns the CSV text of a table with the input `x`, the output `y` and
/// the weight column `w`. The output of a good row is `3 * x + 2`. The
/// output of a bad row is `40 - 5 * x`. The bad rows are spread through
/// the table and have the weight `bad_weight`. The good rows have the
/// weight 1.
fn text(bad_weight: f64) -> String {
    let rows = GOOD_ROWS + BAD_ROWS;
    let period = rows / BAD_ROWS;
    (0..rows).fold("x,w,y\n".to_string(), |text, row| {
        let x = row as f64 * 0.1;
        let line = if row % period == 0 {
            format!("{x},{bad_weight},{}\n", 40.0 - 5.0 * x)
        } else {
            format!("{x},1,{}\n", 3.0 * x + 2.0)
        };
        text + &line
    })
}

/// Reads the table of [`text`]. With `weights`, `w` is the weight column.
/// Else the table does not have the column.
fn table(bad_weight: f64, weights: bool) -> Table {
    let base = CsvOptions {
        outputs: vec!["y".to_string()],
        ..CsvOptions::default()
    };
    let options = if weights {
        CsvOptions {
            weight: Some("w".to_string()),
            ..base
        }
    } else {
        CsvOptions {
            ignore: vec!["w".to_string()],
            ..base
        }
    };
    read_csv(text(bad_weight).as_bytes(), &options).unwrap()
}

/// Returns the largest absolute error of the candidate over the good rows
/// of the table.
fn largest_error_on_good_rows(candidate: &Candidate, table: &Table) -> f64 {
    let period = (GOOD_ROWS + BAD_ROWS) / BAD_ROWS;
    Evaluation::new(table)
        .evaluate(candidate)
        .unwrap()
        .residuals[0]
        .iter()
        .enumerate()
        .filter(|(row, _)| row % period != 0)
        .map(|(_, residual)| residual.abs())
        .fold(0.0, f64::max)
}

/// Runs a search on the table and returns the best candidate.
fn best(table: &Table) -> Candidate {
    let options = SearchOptions {
        population: PopulationOptions {
            capacity: 50,
            ..PopulationOptions::default()
        },
        strategy: StrategyOptions::default(),
        seed: 1,
        threads: 1,
        ..SearchOptions::default()
    };
    let objective = Box::new(NodeCountPenalty::default());
    let mut search = Search::new(table, objective, options).unwrap();
    (0..10).for_each(|_| {
        search.round();
    });
    search.best().candidate().clone()
}

#[test]
fn search_fits_the_rows_with_a_large_weight() {
    let table = table(1e-6, true);
    let error = largest_error_on_good_rows(&best(&table), &table);
    assert!(error < 1e-2, "the largest error is {error}");
}

#[test]
fn search_without_the_weights_does_not_fit_the_good_rows() {
    // The same table without the weights. This shows that the weights are
    // the cause of the result of the test above.
    let table = table(1e-6, false);
    let error = largest_error_on_good_rows(&best(&table), &table);
    assert!(error > 1.0, "the largest error is {error}");
}
