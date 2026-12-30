//! Prints how often the search recovers each synthetic problem.
//!
//! ```sh
//! cargo run --release --example recovery_report -- [SEEDS] [ROUNDS] [NAME | SETTING...]
//! ```
//!
//! The defaults are 8 seeds, 60 rounds and every problem. A `NAME` selects
//! the problems with that text in their name. A `SETTING` changes an option
//! of the strategies: `KIND=WEIGHT` sets the weight of a strategy, for
//! example `pieces=0.5`, `simplify=P` sets the probability of the
//! simplification, `focus=uniform`, `focus=affine:P` or
//! `focus=curvature:P` selects how an edit chooses its subexpression
//! (`SiteFocus`), `complexity=P` sets the penalty of the objective for
//! each node, `relative=P` sets the penalty for each node as a part of the
//! loss, `decade=P` sets the number of nodes that a constant counts as for
//! each factor of 10 above 10000, `max-trunk=N` sets the largest number of trunk expressions,
//! `jobs=one` or `jobs=N:P` selects how a round divides its jobs
//! (`JobAllocation`, `N` jobs for each elite member and the pressure `P`),
//! `method=lm` or `method=gradient` selects the method of the fit of the
//! constants (`FitMethod`), and after `method=gradient`, `steps=N`,
//! `long-steps=N` and `rates=A,B,...` set the options of the gradient
//! descent (`GradientOptions`),
//! `rows=N` gives each problem a table of `N` rows, and
//! `first-seed=N` makes the seeds `N` to `N + SEEDS - 1`
//! instead of 1 to `SEEDS`. `models=failed` also prints the loss and the
//! best model of each run that does not recover. The seeds run at the same
//! time, with one thread for each search. The number of recovered seeds and
//! the losses are the same for each run. The times are not.
//!
//! `gap` is the median score of the best model minus the score of the true
//! model. If a problem is not recovered, a positive gap shows that the
//! search did not find the best model. A negative gap shows that the
//! objective prefers a different model.

use std::num::NonZero;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

#[path = "../tests/problems/mod.rs"]
mod problems;

use autofit_core::{
    FitMethod, GradientOptions, JobAllocation, NodeCountPenalty, SiteFocus, StrategyKind,
    StrategyOptions,
};
use problems::{Outcome, Problem};

/// Returns the middle value of a list that is not empty.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Runs the search of each job, a problem and a seed, with one thread for
/// each core. Returns the position of the problem, the outcome and the time
/// in seconds of each job.
///
/// The threads are not rayon threads. A search waits for its own rayon
/// pool, and a rayon thread that waits can start a different job, so the
/// time of a search would include other searches.
fn run(
    problems: &[Problem],
    jobs: &[(usize, u64)],
    rounds: u64,
    strategy: &StrategyOptions,
    objective: NodeCountPenalty,
) -> Vec<(usize, Outcome, f64)> {
    let next = AtomicUsize::new(0);
    let work = || {
        std::iter::from_fn(|| jobs.get(next.fetch_add(1, Ordering::Relaxed)))
            .map(|&(problem, seed)| {
                let start = Instant::now();
                let outcome = problems[problem].search(seed, rounds, 1, strategy, objective);
                (problem, outcome, start.elapsed().as_secs_f64())
            })
            .collect::<Vec<_>>()
    };
    let threads = thread::available_parallelism().map_or(1, NonZero::get);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a search does not panic"))
            .collect()
    })
}

/// The settings of a run.
struct Settings {
    /// The options of the strategies.
    strategy: StrategyOptions,
    /// The objective of the search.
    objective: NodeCountPenalty,
    /// The first seed.
    first_seed: u64,
    /// The number of rows of each table, or `None` for the number of the
    /// problem.
    rows: Option<usize>,
    /// Whether the report prints the best model of each run that does not
    /// recover.
    failed_models: bool,
}

/// Returns the settings with the setting `KEY=VALUE` applied, or a message
/// for the user if the setting is not valid.
fn apply(mut settings: Settings, setting: &str) -> Result<Settings, String> {
    let (key, value) = setting
        .split_once('=')
        .ok_or_else(|| format!("`{setting}` is not KEY=VALUE"))?;
    let invalid = |error: &dyn std::fmt::Display| format!("`{setting}`: {error}");
    match key {
        "first-seed" => settings.first_seed = value.parse().map_err(|e| invalid(&e))?,
        "rows" => settings.rows = Some(value.parse().map_err(|e| invalid(&e))?),
        "complexity" => settings.objective.per_node = value.parse().map_err(|e| invalid(&e))?,
        "relative" => settings.objective.relative = value.parse().map_err(|e| invalid(&e))?,
        "decade" => settings.objective.per_decade = value.parse().map_err(|e| invalid(&e))?,
        "focus" => {
            settings.strategy.focus = match value.split_once(':') {
                None if value == "uniform" => SiteFocus::Uniform,
                Some(("affine", share)) => SiteFocus::Affine {
                    share: share.parse().map_err(|e| invalid(&e))?,
                },
                Some(("curvature", share)) => SiteFocus::Curvature {
                    share: share.parse().map_err(|e| invalid(&e))?,
                },
                _ => return Err(invalid(&"use uniform, affine:P or curvature:P")),
            };
        }
        "jobs" => {
            settings.strategy.allocation = match value.split_once(':') {
                None if value == "one" => JobAllocation::OneForEachMember,
                Some((jobs, pressure)) => JobAllocation::Elite {
                    jobs: jobs.parse().map_err(|e| invalid(&e))?,
                    pressure: pressure.parse().map_err(|e| invalid(&e))?,
                },
                None => return Err(invalid(&"use one or N:P")),
            };
        }
        "models" if value == "failed" => settings.failed_models = true,
        "models" => return Err(invalid(&"use failed")),
        "max-trunk" => settings.strategy.max_trunk = value.parse().map_err(|e| invalid(&e))?,
        "method" => {
            settings.strategy.fit_method = match value {
                "lm" => FitMethod::LevenbergMarquardt,
                "gradient" => FitMethod::GradientDescent(GradientOptions::default()),
                _ => return Err(invalid(&"use lm or gradient")),
            };
        }
        "steps" | "long-steps" | "rates" => {
            let FitMethod::GradientDescent(gradient) = &mut settings.strategy.fit_method else {
                return Err(invalid(&"give method=gradient first"));
            };
            match key {
                "steps" => gradient.steps = value.parse().map_err(|e| invalid(&e))?,
                "long-steps" => gradient.long_steps = value.parse().map_err(|e| invalid(&e))?,
                _ => {
                    gradient.rates = value
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .map_err(|e| invalid(&e))?;
                }
            }
        }
        "simplify" => {
            settings.strategy.simplify_probability = value.parse().map_err(|e| invalid(&e))?;
        }
        _ => {
            let kind: StrategyKind = key.parse().map_err(|e| invalid(&e))?;
            let weight = value.parse().map_err(|e| invalid(&e))?;
            settings.strategy.weights.set(kind, weight);
        }
    }
    Ok(settings)
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let number = |index: usize, default: u64| {
        arguments
            .get(index)
            .map_or(Ok(default), |text| text.parse::<u64>())
    };
    let (Ok(seeds @ 1..), Ok(rounds)) = (number(0, 8), number(1, 60)) else {
        eprintln!("usage: recovery_report [SEEDS] [ROUNDS] [NAME | SETTING...]");
        return ExitCode::FAILURE;
    };
    let (settings, names): (Vec<&String>, Vec<&String>) = arguments
        .get(2..)
        .unwrap_or_default()
        .iter()
        .partition(|argument| argument.contains('='));
    let start = Settings {
        strategy: StrategyOptions::default(),
        objective: NodeCountPenalty::default(),
        first_seed: 1,
        rows: None,
        failed_models: false,
    };
    let settings = match settings
        .iter()
        .try_fold(start, |settings, setting| apply(settings, setting))
    {
        Ok(settings) => settings,
        Err(message) => {
            eprintln!("recovery_report: {message}");
            return ExitCode::FAILURE;
        }
    };
    let selected: Vec<_> = problems::all()
        .into_iter()
        .filter(|p| names.is_empty() || names.iter().any(|name| p.name.contains(name.as_str())))
        .map(|p| match settings.rows {
            Some(rows) => p.rows(rows),
            None => p,
        })
        .collect();
    let first = settings.first_seed;
    let jobs: Vec<(usize, u64)> = (0..selected.len())
        .flat_map(|problem| (first..first + seeds).map(move |seed| (problem, seed)))
        .collect();
    let results = run(
        &selected,
        &jobs,
        rounds,
        &settings.strategy,
        settings.objective,
    );
    println!(
        "{:<42} {:>9} {:>7} {:>10} {:>8} {:>8}",
        "problem", "recovered", "rounds", "loss", "gap", "seconds"
    );
    let recovered: usize = selected
        .iter()
        .enumerate()
        .map(|(index, problem)| {
            let runs: Vec<_> = results.iter().filter(|(p, ..)| *p == index).collect();
            let recovered = runs
                .iter()
                .filter(|(_, outcome, _)| problem.is_recovered(outcome))
                .count();
            let column = |f: fn(&(usize, Outcome, f64)) -> f64| {
                median(runs.iter().map(|run| f(run)).collect())
            };
            let gap = problem
                .true_loss_and_score(settings.objective)
                .map_or("-".to_string(), |(_, score)| {
                    format!("{:.4}", column(|(_, outcome, _)| outcome.score) - score)
                });
            println!(
                "{:<42} {:>9} {:>7} {:>10.1e} {:>8} {:>8.1}",
                problem.name,
                format!("{recovered}/{seeds}"),
                column(|(_, outcome, _)| outcome.rounds as f64),
                column(|(_, outcome, _)| outcome.loss),
                gap,
                column(|(_, _, seconds)| *seconds),
            );
            if settings.failed_models {
                runs.iter()
                    .filter(|(_, outcome, _)| !problem.is_recovered(outcome))
                    .for_each(|(_, outcome, _)| {
                        let model = outcome.model.replace('\n', "; ");
                        println!("    {:.1e}  {model}", outcome.loss);
                    });
            }
            recovered
        })
        .sum();
    println!("total {recovered}/{}", results.len());
    ExitCode::SUCCESS
}
