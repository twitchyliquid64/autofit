//! A benchmark of one round of the search on a table with 1000 rows.

use autofit_core::{
    CsvOptions, NodeCountPenalty, PopulationOptions, Search, SearchOptions, SearchRng, read_csv,
};
use criterion::{Criterion, criterion_group, criterion_main};
use rand::{RngExt, SeedableRng};

/// Returns the CSV text of a table with 1000 rows of `y = (ab + c) / (1 + d^2)`.
fn table_text() -> String {
    let mut rng = SearchRng::seed_from_u64(1);
    let rows: Vec<String> = (0..1000)
        .map(|_| {
            let values: Vec<f64> = (0..4).map(|_| rng.random_range(-2.0..2.0)).collect();
            let (a, b, c, d) = (values[0], values[1], values[2], values[3]);
            format!("{a},{b},{c},{d},{}", (a * b + c) / (1.0 + d * d))
        })
        .collect();
    format!("a,b,c,d,y\n{}", rows.join("\n"))
}

fn round(criterion: &mut Criterion) {
    let options = CsvOptions {
        outputs: vec!["y".to_string()],
        ..CsvOptions::default()
    };
    let table = read_csv(table_text().as_bytes(), &options).expect("the table is valid");
    let options = SearchOptions {
        population: PopulationOptions::default(),
        seed: 1,
        ..SearchOptions::default()
    };
    let mut search = Search::new(&table, Box::new(NodeCountPenalty::default()), options)
        .expect("the search starts");
    let mut group = criterion.benchmark_group("search");
    // One round takes a large fraction of a second, so fewer samples
    // are enough.
    group.sample_size(10);
    group.bench_function("round of 1000 rows", |b| b.iter(|| search.round()));
    group.finish();
}

criterion_group!(benches, round);
criterion_main!(benches);
