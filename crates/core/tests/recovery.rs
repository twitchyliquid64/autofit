//! Recovery tests: synthetic tables made from a known formula. Each test
//! runs the search and asserts that the loss of the best model is small.
//! The tests do not check the expression, because many expressions give
//! the same values.
//!
//! The slow tests are marked `#[ignore]`. Run them with
//! `cargo test --test recovery -- --include-ignored`.

use autofit_core::{
    CsvOptions, NodeCountPenalty, PopulationOptions, Search, SearchOptions, SearchRng, Table,
    read_csv,
};
use rand::{RngExt, SeedableRng};

/// Returns a table with the columns `inputs` and `outputs`. `row` gives
/// the input values and the output values of one row from a generator
/// with a fixed seed. Each input value is a text, so a category column is
/// possible.
fn table(
    inputs: &[&str],
    outputs: &[&str],
    rows: usize,
    row: impl Fn(&mut SearchRng) -> (Vec<String>, Vec<f64>),
) -> Table {
    let mut rng = SearchRng::seed_from_u64(42);
    let header = inputs
        .iter()
        .chain(outputs)
        .copied()
        .collect::<Vec<_>>()
        .join(",");
    let lines: Vec<String> = (0..rows)
        .map(|_| {
            let (inputs, outputs) = row(&mut rng);
            inputs
                .into_iter()
                .chain(outputs.iter().map(f64::to_string))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect();
    let text = format!("{header}\n{}", lines.join("\n"));
    let options = CsvOptions {
        outputs: outputs.iter().map(|name| name.to_string()).collect(),
        ..CsvOptions::default()
    };
    read_csv(text.as_bytes(), &options).expect("the generated table is valid")
}

/// Returns a uniform random value in `[low, high)`.
fn uniform(rng: &mut SearchRng, low: f64, high: f64) -> f64 {
    rng.random_range(low..high)
}

/// Runs the search with the seed for at most `rounds` rounds, and stops
/// early when the loss is below `target`. Returns the loss of the best
/// model.
fn search(table: &Table, seed: u64, rounds: u64, target: f64) -> f64 {
    let options = SearchOptions {
        population: PopulationOptions {
            capacity: 100,
            ..PopulationOptions::default()
        },
        seed,
        ..SearchOptions::default()
    };
    let mut search = Search::new(table, Box::new(NodeCountPenalty::default()), options)
        .expect("the search starts");
    let loss = (0..rounds)
        .map(|_| search.round().best_loss)
        .find(|loss| *loss < target)
        .unwrap_or_else(|| search.best().loss().total());
    eprintln!(
        "after {} rounds: loss {loss:e}\n{}",
        search.rounds(),
        search.best().candidate()
    );
    loss
}

/// Asserts that the search finds a model with a loss below `target`.
fn assert_recovers(table: &Table, rounds: u64, target: f64) {
    let loss = search(table, 7, rounds, target);
    assert!(loss < target, "the best loss is {loss:e}, above {target:e}");
}

/// Asserts that the search with one of the seeds finds a model with a loss
/// below `target`. A problem that the search does not recover with each
/// seed uses this function.
fn assert_recovers_with_a_seed(table: &Table, seeds: &[u64], rounds: u64, target: f64) {
    let losses: Vec<f64> = seeds
        .iter()
        .map(|seed| search(table, *seed, rounds, target))
        .take_while(|loss| *loss >= target)
        .collect();
    assert!(
        losses.len() < seeds.len(),
        "the best losses are {losses:?}, above {target:e}"
    );
}

#[test]
fn linear() {
    let table = table(&["x"], &["y"], 50, |rng| {
        let x = uniform(rng, -3.0, 3.0);
        (vec![x.to_string()], vec![3.0 * x + 2.0])
    });
    assert_recovers(&table, 10, 1e-9);
}

#[test]
fn product_plus_variable() {
    let table = table(&["a", "b", "c"], &["y"], 100, |rng| {
        let (a, b, c) = (
            uniform(rng, -2.0, 2.0),
            uniform(rng, -2.0, 2.0),
            uniform(rng, -2.0, 2.0),
        );
        (
            vec![a.to_string(), b.to_string(), c.to_string()],
            vec![a * b + c],
        )
    });
    assert_recovers(&table, 40, 1e-9);
}

#[test]
fn category_scale() {
    let table = table(&["x", "colour"], &["y"], 90, |rng| {
        let x = uniform(rng, -2.0, 2.0);
        let (colour, scale) = *[("Red", 1.0), ("Green", 2.0), ("Blue", -3.0)]
            .get(rng.random_range(0..3))
            .expect("the index is in the list");
        (
            vec![x.to_string(), colour.to_string()],
            vec![scale * x + 1.0],
        )
    });
    assert_recovers(&table, 40, 1e-9);
}

#[test]
fn polynomial() {
    let table = table(&["x"], &["y"], 100, |rng| {
        let x = uniform(rng, -2.0, 2.0);
        (vec![x.to_string()], vec![x * x * x - 2.0 * x + 1.0])
    });
    assert_recovers(&table, 100, 1e-9);
}

#[test]
#[ignore = "slow"]
fn rational() {
    let table = table(&["a", "b"], &["y"], 200, |rng| {
        let (a, b) = (uniform(rng, -2.0, 2.0), uniform(rng, -2.0, 2.0));
        (
            vec![a.to_string(), b.to_string()],
            vec![(a + 1.0) / (b * b + 1.0)],
        )
    });
    // The search recovers this problem with about half of the seeds.
    assert_recovers_with_a_seed(&table, &[7, 8, 9], 200, 1e-6);
}

#[test]
fn piecewise() {
    let table = table(&["x"], &["y"], 100, |rng| {
        let x = uniform(rng, -3.0, 3.0);
        let y = if x < 1.0 { 2.0 * x } else { 3.0 - x };
        (vec![x.to_string()], vec![y])
    });
    assert_recovers(&table, 200, 1e-6);
}

#[test]
fn absolute_value() {
    let table = table(&["x"], &["y"], 100, |rng| {
        let x = uniform(rng, -3.0, 3.0);
        (vec![x.to_string()], vec![(x - 1.0).abs() + 0.5 * x])
    });
    assert_recovers(&table, 100, 1e-9);
}

#[test]
#[ignore = "slow"]
fn square_root() {
    let table = table(&["x"], &["y"], 100, |rng| {
        let x = uniform(rng, 0.0, 5.0);
        (vec![x.to_string()], vec![3.0 * (x + 2.0).sqrt()])
    });
    assert_recovers(&table, 100, 1e-9);
}

#[test]
#[ignore = "slow"]
fn two_outputs_with_a_shared_subexpression() {
    let table = table(&["a", "b", "c"], &["y1", "y2"], 200, |rng| {
        let (a, b, c) = (
            uniform(rng, -2.0, 2.0),
            uniform(rng, -2.0, 2.0),
            uniform(rng, -1.0, 1.0),
        );
        let shared = a * b + 0.7 * c;
        (
            vec![a.to_string(), b.to_string(), c.to_string()],
            vec![shared * shared, 3.0 * shared - 1.0],
        )
    });
    // The search does not recover this problem with each seed.
    assert_recovers_with_a_seed(&table, &[7, 8, 9], 200, 1e-9);
}

#[test]
fn noisy_quadratic() {
    // The output has a standard deviation of about 2.6. The noise has a
    // standard deviation of 0.026, which is 1% of it, so the best loss is
    // about 1e-4.
    let table = table(&["a", "b"], &["y"], 400, |rng| {
        let (a, b) = (uniform(rng, -2.0, 2.0), uniform(rng, -2.0, 2.0));
        // A sum of 12 uniform values has the variance 1.
        let noise: f64 = (0..12).map(|_| uniform(rng, 0.0, 1.0)).sum::<f64>() - 6.0;
        (
            vec![a.to_string(), b.to_string()],
            vec![2.0 * a - b * b + 0.026 * noise],
        )
    });
    assert_recovers(&table, 100, 1e-3);
}
