//! The command-line frontend of autofit.

mod error;
mod eval;
mod fit;
mod memory;
mod method;
mod refine;

use std::error::Error;
use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};
use clap_complete::Shell;
use mimalloc::MiMalloc;

use crate::error::CliError;

/// The memory allocator of the program. The search allocates and frees
/// many small vectors on every thread. mimalloc keeps a heap for each
/// thread, so the threads do not wait for one lock. The allocator of the
/// system is slow for this on some targets, such as musl. The allocator
/// does not change the result of a search.
#[global_allocator]
static ALLOCATOR: MiMalloc = MiMalloc;

#[derive(Parser)]
#[command(name = "autofit", version)]
#[command(about = "Fit a minicas expression to a table of data")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Search for a model of a table
    #[command(
        long_about = "Search for a model of a table.\n\nRuns an evolutionary search for minicas expressions that calculate the output columns from the other columns. Prints the progress to stderr and the best models to stdout."
    )]
    Fit(Box<fit::FitArgs>),
    /// Evaluate a model over a table
    #[command(
        long_about = "Evaluate a model over a table.\n\nPrints the value of each output of the model for each row as CSV. If the table has the output columns, prints the loss of each output to stderr."
    )]
    Eval(eval::EvalArgs),
    /// Improve one model with the strategies that you select
    #[command(
        long_about = "Improve one model with the strategies that you select.\n\nStarts a search from the model, with only the strategies of `--strategy`. Each round, each member of the population gets one of these strategies, and a new model stays only if its score is better. Prints the progress to stderr and the best models to stdout. The model is not fitted or simplified at the start: select `fit` for that."
    )]
    Refine(Box<refine::RefineArgs>),
    /// Generate shell completion script
    #[command(
        long_about = "Generate a shell tab-completion script for autofit.\nSupported shells include bash, zsh, elvish and fish.\n\n   source <(autofit completions bash)"
    )]
    Completions(CompletionsArgs),
}

#[derive(Args)]
struct CompletionsArgs {
    /// The shell to generate the script for
    shell: Shell,
}

/// Prints the error and each error of its `source()` chain to stderr, on
/// one line: `error: message: cause: cause of the cause`. A command that
/// keeps only the first line or the last line of the output, such as
/// `head -1` or `tail -1`, then shows the cause.
fn report(error: &CliError) {
    let causes: Vec<String> = std::iter::successors(error.source(), |e| (*e).source())
        .map(|cause| cause.to_string())
        .collect();
    let chain = std::iter::once(error.to_string())
        .chain(causes)
        .collect::<Vec<_>>()
        .join(": ");
    eprintln!("error: {chain}");
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Fit(args) => fit::run(*args),
        Command::Eval(args) => eval::run(args),
        Command::Refine(args) => refine::run(*args),
        Command::Completions(args) => {
            clap_complete::generate(
                args.shell,
                &mut Cli::command(),
                "autofit",
                &mut std::io::stdout(),
            );
            Ok(())
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            report(&error);
            ExitCode::FAILURE
        }
    }
}
