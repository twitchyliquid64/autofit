//! The `refine` command: improves one model with the strategies that the
//! user selects.

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use autofit_core::{
    Candidate, Checkpoint, CsvOptions, Model, NodeCountPenalty, NodeGrowth, PopulationOptions,
    RoundReport, Search, SearchOptions, StrategyKind, StrategyOptions, Weights, read_csv,
};
use clap::Args;

use crate::error::CliError;
use crate::fit::{PROGRESS_INTERVAL, parse_duration, print_progress, read_file, write_model};
use crate::memory::MemoryArgs;
use crate::method::MethodArgs;

/// The arguments of the `refine` command.
#[derive(Args)]
pub struct RefineArgs {
    /// The model file
    model: PathBuf,
    /// The table file (CSV with a header row). The outputs of the model
    /// are the output columns
    table: PathBuf,
    /// A strategy to use, for example `prune`, or `fit=3` for a weight
    /// of 3 (repeat for several). The search uses no other strategy
    #[arg(short, long = "strategy", value_name = "KIND[=WEIGHT]", required = true, value_parser = parse_strategy)]
    strategies: Vec<(StrategyKind, f64)>,
    /// Stop after this number of rounds
    #[arg(long, default_value_t = 20)]
    rounds: u64,
    /// Stop after this time, for example `30s`, `10m` or `2h`
    #[arg(long, value_parser = parse_duration)]
    time: Option<Duration>,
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
    /// The number of members of the population. The population starts
    /// with the model and random edits of it, up to half this number,
    /// and keeps the new models
    #[arg(short = 'n', long, default_value_t = 50)]
    population: usize,
    /// The score penalty for each node of a model, as a part of the
    /// variance of an output
    #[arg(long, default_value_t = NodeCountPenalty::default().per_node)]
    complexity: f64,
    /// The score penalty for each node of a model, as a part of the loss
    #[arg(long, default_value_t = NodeCountPenalty::default().relative)]
    relative_complexity: f64,
    /// The number of nodes that a constant counts as in the score for
    /// each factor of 10 of its magnitude above 10000
    #[arg(long, default_value_t = NodeCountPenalty::default().per_decade)]
    constant_complexity: f64,
    /// The largest number of nodes of one expression (default: the
    /// number of nodes of the model, or 60 if that is more)
    #[arg(long)]
    max_nodes: Option<usize>,
    #[command(flatten)]
    method: MethodArgs,
    #[command(flatten)]
    memory: MemoryArgs,
    /// The seed of the random number generators
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// The number of threads (default: one for each core)
    #[arg(short = 'j', long)]
    threads: Option<usize>,
    /// The number of models to print, best first
    #[arg(long, default_value_t = 1)]
    top: usize,
}

/// Parses `kind` or `kind=weight`. The weight of `kind` is 1.
fn parse_strategy(text: &str) -> Result<(StrategyKind, f64), String> {
    let (kind, weight) = text.split_once('=').unwrap_or((text, "1"));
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

/// The smallest default of the largest number of nodes of one expression.
const MIN_MAX_NODES: usize = 60;

/// The smallest default of the largest number of trunk expressions.
const MIN_MAX_TRUNK: usize = 16;

impl RefineArgs {
    /// Returns the options of the search for the candidate of the model.
    ///
    /// Only the selected strategies have a weight. The limits of the size
    /// are constant and not below the size of the model, so that a
    /// change of a large model is not discarded.
    fn search_options(&self, candidate: &Candidate) -> SearchOptions {
        let none = StrategyKind::ALL
            .iter()
            .fold(Weights::default(), |mut weights, kind| {
                weights.set(*kind, 0.0);
                weights
            });
        let weights = self
            .strategies
            .iter()
            .fold(none, |mut weights, (kind, weight)| {
                weights.set(*kind, *weight);
                weights
            });
        SearchOptions {
            population: PopulationOptions {
                capacity: self.population,
                ..PopulationOptions::default()
            },
            strategy: StrategyOptions {
                weights,
                max_nodes: Some(
                    self.max_nodes
                        .unwrap_or_else(|| candidate.node_count().max(MIN_MAX_NODES)),
                ),
                node_growth: NodeGrowth::Constant,
                fit_method: self.method.fit_method(),
                max_trunk: candidate.trunk().len().max(MIN_MAX_TRUNK),
                // The population starts small. One job for each place of
                // the population uses the threads from the first round.
                min_jobs: self.population,
                ..StrategyOptions::default()
            },
            seed: self.seed,
            threads: self.threads.unwrap_or(0),
            memory: self.memory.limit(),
        }
    }
}

/// Runs the `refine` command. It writes the progress to the standard
/// error and the best models to the standard output.
pub fn run(args: RefineArgs) -> Result<(), CliError> {
    let model_error = |source| CliError::Model {
        path: args.model.clone(),
        source,
    };
    let model: Model = read_file(&args.model)?.parse().map_err(model_error)?;
    let options = CsvOptions {
        outputs: model
            .outputs()
            .iter()
            .map(|(name, _)| name.clone())
            .collect(),
        ignore: args.ignore.clone(),
        slots: args.slots.clone(),
        weight: args.weight_column.clone(),
        ..CsvOptions::default()
    };
    let table = read_csv(read_file(&args.table)?.as_bytes(), &options).map_err(|source| {
        CliError::Table {
            path: args.table.clone(),
            source,
        }
    })?;
    let candidate = Candidate::new(model, &table).map_err(model_error)?;
    let objective = Box::new(NodeCountPenalty {
        per_node: args.complexity,
        relative: args.relative_complexity,
        per_decade: args.constant_complexity,
        ..NodeCountPenalty::default()
    });
    let search_options = args.search_options(&candidate);
    let checkpoint = Checkpoint::of_candidate(candidate);
    let mut search =
        Search::resume(&table, objective, search_options, &checkpoint).map_err(CliError::Search)?;
    {
        let start = search.best();
        eprintln!(
            "start: loss {:.6e}, score {:.6e}, nodes {}",
            start.loss().total(),
            start.score(),
            start.candidate().node_count()
        );
    }
    let start = Instant::now();
    let mut last_progress: Option<Instant> = None;
    let mut unprinted: Option<RoundReport> = None;
    while search.rounds() < args.rounds && args.time.is_none_or(|limit| start.elapsed() < limit) {
        let report = search.round();
        if last_progress.is_none_or(|time| time.elapsed() >= PROGRESS_INTERVAL) {
            print_progress(&report);
            last_progress = Some(Instant::now());
            unprinted = None;
        } else {
            unprinted = Some(report);
        }
    }
    if let Some(report) = &unprinted {
        print_progress(report);
    }
    let mut out = io::stdout().lock();
    search
        .ranked()
        .into_iter()
        .take(args.top)
        .enumerate()
        .try_for_each(|(i, scored)| {
            if i > 0 {
                writeln!(out)?;
            }
            write_model(&mut out, scored, None)
        })
        .map_err(CliError::Write)
}
