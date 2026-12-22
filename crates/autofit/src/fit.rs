//! The `fit` command: searches for a model of a table.

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

use autofit_core::{
    CsvOptions, NodeCountPenalty, PopulationOptions, RoundReport, Scored, Search, SearchOptions,
    StrategyKind, StrategyOptions, Weights, read_csv,
};
use clap::Args;

use crate::error::CliError;

/// The arguments of the `fit` command.
#[derive(Args)]
pub struct FitArgs {
    /// The table file (CSV with a header row)
    table: PathBuf,
    /// An output column (repeat for several)
    #[arg(short, long = "output", value_name = "COLUMN", required = true)]
    outputs: Vec<String>,
    /// A column to leave out (repeat for several)
    #[arg(long, value_name = "COLUMN")]
    ignore: Vec<String>,
    /// The number of members of the population
    #[arg(short = 'n', long, default_value_t = 200)]
    population: usize,
    /// The fraction of the population that is elite
    #[arg(long, default_value_t = 0.1)]
    elite: f64,
    /// The similarity at or above which two candidates are in the same niche
    #[arg(long, default_value_t = 0.7)]
    niche: f64,
    /// The weight of the similarity in the crowded score
    #[arg(long, default_value_t = 1.0)]
    crowding: f64,
    /// The score penalty for each node of a model
    #[arg(long, default_value_t = 0.001)]
    complexity: f64,
    /// The largest number of nodes of one expression
    #[arg(long, default_value_t = 60)]
    max_nodes: usize,
    /// The weight of a strategy, for example `fit=2` (repeat for several)
    #[arg(long = "weight", value_name = "KIND=WEIGHT", value_parser = parse_weight)]
    weights: Vec<(StrategyKind, f64)>,
    /// The seed of the random number generators
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Stop after this number of rounds
    #[arg(long, required = true)]
    rounds: u64,
    /// The number of models to print, best first
    #[arg(long, default_value_t = 1)]
    top: usize,
}

/// Parses `kind=weight`.
fn parse_weight(text: &str) -> Result<(StrategyKind, f64), String> {
    let (kind, weight) = text
        .split_once('=')
        .ok_or_else(|| format!("expected KIND=WEIGHT, found `{text}`"))?;
    let kind = kind.trim().parse::<StrategyKind>().map_err(|e| {
        let names: Vec<&str> = StrategyKind::ALL.iter().map(|k| k.name()).collect();
        format!("{e}; the strategies are {}", names.join(", "))
    })?;
    let weight = weight
        .trim()
        .parse::<f64>()
        .map_err(|e| format!("the weight `{weight}` is not a number: {e}"))?;
    Ok((kind, weight))
}

impl FitArgs {
    /// Returns the options of the search.
    fn search_options(&self) -> SearchOptions {
        let weights =
            self.weights
                .iter()
                .fold(Weights::default(), |mut weights, (kind, weight)| {
                    weights.set(*kind, *weight);
                    weights
                });
        SearchOptions {
            population: PopulationOptions {
                capacity: self.population,
                elite_fraction: self.elite,
                niche_similarity: self.niche,
                crowding: self.crowding,
            },
            strategy: StrategyOptions {
                weights,
                max_nodes: self.max_nodes,
                ..StrategyOptions::default()
            },
            seed: self.seed,
        }
    }
}

/// Writes the progress line of one round to stderr.
fn print_progress(report: &RoundReport) {
    let inserted: Vec<String> = report
        .strategies
        .iter()
        .filter(|(_, count)| count.jobs > 0)
        .map(|(kind, count)| format!("{kind} {}/{}", count.inserted, count.jobs))
        .collect();
    eprintln!(
        "round {}: best loss {:.6e}, score {:.6e}, population {}, inserted/jobs: {}",
        report.round,
        report.best_loss,
        report.best_score,
        report.population,
        inserted.join(", ")
    );
}

/// Writes one model with a comment line that has its loss, score and node
/// count.
fn write_model(out: &mut impl Write, scored: &Scored) -> io::Result<()> {
    writeln!(
        out,
        "# loss {:.6e}, score {:.6e}, nodes {}",
        scored.loss().total(),
        scored.score(),
        scored.candidate().node_count()
    )?;
    write!(out, "{}", scored.candidate())
}

/// Runs the `fit` command.
pub fn run(args: FitArgs) -> Result<(), CliError> {
    let text = fs::read_to_string(&args.table).map_err(|source| CliError::ReadFile {
        path: args.table.clone(),
        source,
    })?;
    let options = CsvOptions {
        outputs: args.outputs.clone(),
        ignore: args.ignore.clone(),
        ..CsvOptions::default()
    };
    let table = read_csv(text.as_bytes(), &options).map_err(|source| CliError::Table {
        path: args.table.clone(),
        source,
    })?;
    let objective = NodeCountPenalty {
        per_node: args.complexity,
    };
    let mut search = Search::new(&table, Box::new(objective), args.search_options())
        .map_err(CliError::Search)?;
    (0..args.rounds).for_each(|_| print_progress(&search.round()));
    let mut members: Vec<&Scored> = search.population().iter().collect();
    members.sort_by(|a, b| a.score().total_cmp(&b.score()));
    let mut out = io::stdout().lock();
    members
        .iter()
        .take(args.top)
        .enumerate()
        .try_for_each(|(i, scored)| {
            if i > 0 {
                writeln!(out)?;
            }
            write_model(&mut out, scored)
        })
        .map_err(CliError::Write)
}
