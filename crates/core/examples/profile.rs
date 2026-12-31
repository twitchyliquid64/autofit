//! Prints where the search spends its time on one synthetic problem.
//!
//! ```sh
//! cargo run --release --example profile -- NAME [SEED] [ROUNDS] [THREADS]
//! ```
//!
//! `NAME` selects the first problem with that text in its name. The
//! defaults are seed 1, 40 rounds and one thread for each core. The search
//! runs all the rounds and does not stop at the target loss.
//!
//! The first table gives, for each strategy, the number of jobs, the time
//! to make the candidates and the time of each step of the
//! post-processing. These times are summed over the threads. The second
//! table gives the wall-clock time of the rounds and of each phase of the
//! rounds. The searches for the terms run at the same time as the jobs,
//! so their times overlap. The
//! utilization is the sum of the times of the jobs divided by the
//! wall-clock time of the parallel phase times the number of threads.

use std::num::NonZero;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

// The example uses only the tables of the problems.
#[allow(dead_code)]
#[path = "../tests/problems/mod.rs"]
mod problems;

use autofit_core::{
    FinishTimes, NodeCountPenalty, PopulationOptions, RoundTimes, Search, SearchOptions,
    StrategyCount, StrategyKind, StrategyOptions,
};

/// Returns the time in milliseconds.
fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// Returns the sum of the counts and the times of two rounds.
fn add(a: StrategyCount, b: StrategyCount) -> StrategyCount {
    let mut finish = a.finish;
    finish += b.finish;
    StrategyCount {
        jobs: a.jobs + b.jobs,
        candidates: a.candidates + b.candidates,
        inserted: a.inserted + b.inserted,
        propose: a.propose + b.propose,
        finish,
    }
}

/// Returns the sum of the times of the phases of two rounds.
fn add_times(a: RoundTimes, b: RoundTimes) -> RoundTimes {
    RoundTimes {
        snapshot: a.snapshot + b.snapshot,
        jobs: a.jobs + b.jobs,
        insert: a.insert + b.insert,
        terms: a.terms + b.terms,
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let number = |index: usize, default: u64| {
        arguments
            .get(index)
            .map_or(Ok(default), |text| text.parse::<u64>())
    };
    let (Some(name), Ok(seed), Ok(rounds), Ok(threads)) =
        (arguments.first(), number(1, 1), number(2, 40), number(3, 0))
    else {
        eprintln!("usage: profile NAME [SEED] [ROUNDS] [THREADS]");
        return ExitCode::FAILURE;
    };
    let Some(problem) = problems::all()
        .into_iter()
        .find(|p| p.name.contains(name.as_str()))
    else {
        eprintln!("profile: no problem has `{name}` in its name");
        return ExitCode::FAILURE;
    };
    let threads = usize::try_from(threads).expect("the number of threads fits in a usize");
    let options = SearchOptions {
        population: PopulationOptions {
            capacity: 100,
            ..PopulationOptions::default()
        },
        strategy: StrategyOptions::default(),
        seed,
        threads,
        ..SearchOptions::default()
    };
    let objective = Box::new(NodeCountPenalty::default());
    let mut search = Search::new(&problem.table(), objective, options).expect("the search starts");
    let empty = (
        vec![StrategyCount::default(); StrategyKind::ALL.len()],
        RoundTimes::default(),
    );
    let started = Instant::now();
    let (counts, times) = (0..rounds).fold(empty, |(counts, times), _| {
        let report = search.round();
        let counts = counts
            .into_iter()
            .zip(&report.strategies)
            .map(|(total, (_, count))| add(total, *count))
            .collect();
        (counts, add_times(times, report.times))
    });

    let wall = started.elapsed();
    let job_time = |count: &StrategyCount| count.propose + count.finish.total();
    let all: Duration = counts.iter().map(job_time).sum();
    println!(
        "{} with seed {seed}, {rounds} rounds, best loss {:.3e}",
        problem.name,
        search.best().loss().total()
    );
    println!(
        "{:<14} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>6} {:>8}",
        "strategy",
        "jobs",
        "propose",
        "prepare",
        "fit",
        "tune",
        "evaluate",
        "total",
        "ms/job",
        "share",
        "inserted"
    );
    let mut rows: Vec<(StrategyKind, StrategyCount)> = StrategyKind::ALL
        .into_iter()
        .zip(counts)
        .filter(|(_, count)| count.jobs > 0)
        .collect();
    rows.sort_by_key(|(_, count)| std::cmp::Reverse(job_time(count)));
    let row = |name: &str, jobs: usize, propose: Duration, finish: FinishTimes, inserted: usize| {
        let total = propose + finish.total();
        println!(
            "{name:<14} {jobs:>6} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>8.2} {:>5.1}% {inserted:>8}",
            ms(propose),
            ms(finish.prepare),
            ms(finish.fit),
            ms(finish.tune),
            ms(finish.evaluate),
            ms(total),
            ms(total) / jobs.max(1) as f64,
            100.0 * total.as_secs_f64() / all.as_secs_f64(),
        );
    };
    rows.iter().for_each(|(kind, count)| {
        row(
            &kind.to_string(),
            count.jobs,
            count.propose,
            count.finish,
            count.inserted,
        );
    });
    let total = rows
        .iter()
        .fold(StrategyCount::default(), |total, (_, count)| {
            add(total, *count)
        });
    row(
        "all",
        total.jobs,
        total.propose,
        total.finish,
        total.inserted,
    );

    let threads = match threads {
        0 => thread::available_parallelism().map_or(1, NonZero::get),
        n => n,
    };
    println!();
    println!(
        "wall {:.1} ms: snapshot {:.1}, jobs {:.1}, insert {:.1}, terms {:.1}",
        ms(wall),
        ms(times.snapshot),
        ms(times.jobs),
        ms(times.insert),
        ms(times.terms)
    );
    println!(
        "utilization of the parallel phase with {threads} threads: {:.0}%",
        100.0 * all.as_secs_f64() / (times.jobs.as_secs_f64() * threads as f64)
    );
    ExitCode::SUCCESS
}
