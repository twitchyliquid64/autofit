//! The `fit` command: searches for a model of a table.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use autofit_core::{
    Checkpoint, CsvOptions, HoldoutResult, JobAllocation, NodeCountPenalty, PopulationOptions,
    RoundReport, Scored, Search, SearchOptions, StrategyKind, StrategyOptions, Table, Weights,
    read_csv, write_checkpoint,
};
use clap::{ArgGroup, Args};

use crate::error::CliError;
use crate::memory::MemoryArgs;
use crate::method::MethodArgs;

/// The arguments of the `fit` command.
#[derive(Args)]
#[command(group(ArgGroup::new("limit").required(true).multiple(true).args(["rounds", "time", "target_loss"])))]
pub struct FitArgs {
    /// The table file (CSV with a header row). A column name is a letter
    /// or `_`, then letters, digits and `_`
    table: PathBuf,
    /// An output column (repeat for several)
    #[arg(short, long = "output", value_name = "COLUMN", required = true)]
    outputs: Vec<String>,
    /// A column to leave out (repeat for several)
    #[arg(long, value_name = "COLUMN")]
    ignore: Vec<String>,
    /// The column with the weight of each row in the loss. A row with a
    /// small weight has a small effect on the search. Each weight is a
    /// number larger than zero. The column is not an input
    #[arg(long, value_name = "COLUMN")]
    weight_column: Option<String>,
    /// The stems of the slot columns, separated by commas. For the stem
    /// `r`, the columns `r1`, `r2`, ... are the slots of a row. A trunk
    /// expression that uses `r` is the sum of its values over the slots
    #[arg(long, value_name = "STEMS", value_delimiter = ',')]
    slots: Vec<String>,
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
    /// The score penalty for each node of a model, as a part of the
    /// variance of an output
    #[arg(long, default_value_t = NodeCountPenalty::default().per_node)]
    complexity: f64,
    /// The score penalty for each node of a model, as a part of the loss
    #[arg(long, default_value_t = NodeCountPenalty::default().relative)]
    relative_complexity: f64,
    /// The number of nodes that a constant counts as in the score for
    /// each factor of 10 of its magnitude above 10000. With 0, the
    /// magnitude of a constant has no effect on the score
    #[arg(long, default_value_t = NodeCountPenalty::default().per_decade)]
    constant_complexity: f64,
    /// The largest number of nodes of one expression. A table of constants
    /// over a category counts as 4 nodes (default: 60, or more
    /// for a table with many input columns)
    #[arg(long)]
    max_nodes: Option<usize>,
    /// The largest number of trunk expressions that the outputs share
    #[arg(long, default_value_t = 16)]
    max_trunk: usize,
    /// The number of jobs of each elite member in a round. A random
    /// selection of the other members gets the other jobs of the round
    /// (default: one job for each member)
    #[arg(long, value_name = "N")]
    elite_jobs: Option<usize>,
    /// The exponent of the weight of a member in that selection. A larger
    /// value gives more jobs to the members with a low score
    #[arg(long, value_name = "P", default_value_t = 3.0, requires = "elite_jobs")]
    elite_pressure: f64,
    /// The weight of a strategy, for example `fit=2` (repeat for several)
    #[arg(long = "weight", value_name = "KIND=WEIGHT", value_parser = parse_weight)]
    weights: Vec<(StrategyKind, f64)>,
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
    /// Stop after this number of rounds
    #[arg(long)]
    rounds: Option<u64>,
    /// Stop after this time, for example `30s`, `10m` or `2h`
    #[arg(long, value_parser = parse_duration)]
    time: Option<Duration>,
    /// Stop when the loss of the best model is below this value
    #[arg(long)]
    target_loss: Option<f64>,
    /// The fraction of the rows to keep out of the search. The answer is
    /// the elite model with the best score on these rows
    #[arg(long, value_name = "FRACTION")]
    holdout: Option<f64>,
    /// Write the population to this file every 10 rounds and at the end
    #[arg(long, value_name = "FILE")]
    checkpoint: Option<PathBuf>,
    /// Start from the population in this checkpoint file
    #[arg(long, value_name = "FILE")]
    resume: Option<PathBuf>,
    /// The number of models to print, best first
    #[arg(long, default_value_t = 1)]
    top: usize,
}

/// The number of rounds between two checkpoints.
const CHECKPOINT_INTERVAL: u64 = 10;

/// The shortest time between two progress lines.
pub(crate) const PROGRESS_INTERVAL: Duration = Duration::from_secs(1);

/// Parses a duration: a number with the unit `s`, `m` or `h`. A number with
/// no unit is a number of seconds.
pub(crate) fn parse_duration(text: &str) -> Result<Duration, String> {
    let text = text.trim();
    let (number, unit) = match text.char_indices().last() {
        Some((i, 's')) => (&text[..i], 1.0),
        Some((i, 'm')) => (&text[..i], 60.0),
        Some((i, 'h')) => (&text[..i], 3600.0),
        _ => (text, 1.0),
    };
    number
        .trim()
        .parse::<f64>()
        .ok()
        .and_then(|n| Duration::try_from_secs_f64(n * unit).ok())
        .ok_or_else(|| format!("`{text}` is not a duration such as 30s, 10m or 2h"))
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
                max_trunk: self.max_trunk,
                fit_method: self.method.fit_method(),
                allocation: self
                    .elite_jobs
                    .map_or(JobAllocation::OneForEachMember, |jobs| {
                        JobAllocation::Elite {
                            jobs,
                            pressure: self.elite_pressure,
                        }
                    }),
                ..StrategyOptions::default()
            },
            seed: self.seed,
            threads: self.threads.unwrap_or(0),
            memory: self.memory.limit(),
        }
    }

    /// Returns true if a limit of the search is reached.
    fn is_done(&self, rounds: u64, start: Instant, best_loss: f64) -> bool {
        self.rounds.is_some_and(|limit| rounds >= limit)
            || self.time.is_some_and(|limit| start.elapsed() >= limit)
            || self.target_loss.is_some_and(|target| best_loss < target)
    }
}

/// Writes the progress line of one round to stderr.
pub(crate) fn print_progress(report: &RoundReport) {
    let inserted: Vec<String> = report
        .strategies
        .iter()
        .filter(|(_, count)| count.jobs > 0)
        .map(|(kind, count)| format!("{kind} {}+{}", count.jobs, count.inserted))
        .collect();
    eprintln!(
        "round {}: best loss {:.6e}, score {:.6e}, population {}, jobs+inserted: {}",
        report.round,
        report.best_loss,
        report.best_score,
        report.population,
        inserted.join(", ")
    );
}

/// Writes one model with a comment line that has its loss, score and node
/// count, and the loss and score on the holdout rows if there are any.
pub(crate) fn write_model(
    out: &mut impl Write,
    scored: &Scored,
    holdout: Option<&HoldoutResult<'_>>,
) -> io::Result<()> {
    write!(
        out,
        "# loss {:.6e}, score {:.6e}, nodes {}",
        scored.loss().total(),
        scored.score(),
        scored.candidate().node_count()
    )?;
    if let Some(result) = holdout {
        write!(
            out,
            ", holdout loss {:.6e}, holdout score {:.6e}",
            result.loss.total(),
            result.score
        )?;
    }
    writeln!(out)?;
    write!(out, "{}", scored.candidate())
}

/// Returns the text of a file.
pub(crate) fn read_file(path: &Path) -> Result<String, CliError> {
    fs::read_to_string(path).map_err(|source| CliError::ReadFile {
        path: path.to_path_buf(),
        source,
    })
}

/// Writes a checkpoint to a temporary file, then renames it to `path`,
/// so an interrupted write does not destroy the last checkpoint.
fn save_checkpoint(path: &Path, search: &Search, args: &FitArgs) -> Result<(), CliError> {
    let error = |source| CliError::WriteFile {
        path: path.to_path_buf(),
        source,
    };
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    let mut text = Vec::new();
    let settings = [
        ("complexity", args.complexity.to_string()),
        ("relative-complexity", args.relative_complexity.to_string()),
        ("constant-complexity", args.constant_complexity.to_string()),
    ];
    write_checkpoint(&mut text, search, &settings).map_err(error)?;
    fs::write(&temporary, text).map_err(error)?;
    fs::rename(&temporary, path).map_err(error)
}

/// Writes the best models to stdout. With holdout rows, the models are
/// the elite members in the order of their holdout score. Otherwise they
/// are the members in the order of their score.
fn print_models(search: &Search, holdout: Option<&Table>, top: usize) -> Result<(), CliError> {
    let ranking = holdout.map_or_else(Vec::new, |table| search.holdout_ranking(table));
    if holdout.is_some() && ranking.is_empty() {
        eprintln!("no elite model is valid for the holdout rows; printing the best models");
    }
    let models: Vec<(&Scored, Option<&HoldoutResult<'_>>)> = if ranking.is_empty() {
        search.ranked().into_iter().map(|m| (m, None)).collect()
    } else {
        ranking.iter().map(|r| (r.member, Some(r))).collect()
    };
    let mut out = io::stdout().lock();
    models
        .iter()
        .take(top)
        .enumerate()
        .try_for_each(|(i, (scored, holdout))| {
            if i > 0 {
                writeln!(out)?;
            }
            write_model(&mut out, scored, *holdout)
        })
        .map_err(CliError::Write)
}

/// Runs the `fit` command.
pub fn run(args: FitArgs) -> Result<(), CliError> {
    let options = CsvOptions {
        outputs: args.outputs.clone(),
        ignore: args.ignore.clone(),
        slots: args.slots.clone(),
        weight: args.weight_column.clone(),
        ..CsvOptions::default()
    };
    let table_error = |source| CliError::Table {
        path: args.table.clone(),
        source,
    };
    let table = read_csv(read_file(&args.table)?.as_bytes(), &options).map_err(table_error)?;
    let (train, holdout) = match args.holdout {
        Some(fraction) => {
            let (train, holdout) = table
                .split(fraction, args.seed)
                .map_err(|e| table_error(e.into()))?;
            (train, Some(holdout))
        }
        None => (table, None),
    };
    let objective = || {
        Box::new(NodeCountPenalty {
            per_node: args.complexity,
            relative: args.relative_complexity,
            per_decade: args.constant_complexity,
            ..NodeCountPenalty::default()
        })
    };
    let mut search = match &args.resume {
        Some(path) => {
            let checkpoint = Checkpoint::read(&read_file(path)?, &train).map_err(|source| {
                CliError::Checkpoint {
                    path: path.clone(),
                    source,
                }
            })?;
            Search::resume(&train, objective(), args.search_options(), &checkpoint)
        }
        None => Search::new(&train, objective(), args.search_options()),
    }
    .map_err(CliError::Search)?;
    let start = Instant::now();
    let first_round = search.rounds();
    let mut last_progress: Option<(Instant, RoundReport)> = None;
    let mut unprinted: Option<RoundReport> = None;
    while !args.is_done(
        search.rounds() - first_round,
        start,
        search.best().loss().total(),
    ) {
        let report = search.round();
        if last_progress
            .as_ref()
            .is_none_or(|(time, _)| time.elapsed() >= PROGRESS_INTERVAL)
        {
            print_progress(&report);
            last_progress = Some((Instant::now(), report));
            unprinted = None;
        } else {
            unprinted = Some(report);
        }
        if let Some(path) = &args.checkpoint
            && search.rounds().is_multiple_of(CHECKPOINT_INTERVAL)
        {
            save_checkpoint(path, &search, &args)?;
        }
    }
    if let Some(report) = &unprinted {
        print_progress(report);
    }
    if let Some(path) = &args.checkpoint {
        save_checkpoint(path, &search, &args)?;
    }
    print_models(&search, holdout.as_ref(), args.top)
}
