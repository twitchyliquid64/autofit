//! The command-line frontend of autofit.

mod error;
mod eval;

use std::error::Error;
use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};
use clap_complete::Shell;

use crate::error::CliError;

#[derive(Parser)]
#[command(name = "autofit", version)]
#[command(about = "Fit a minicas expression to a table of data")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Evaluate a model over a table
    #[command(
        long_about = "Evaluate a model over a table.\n\nPrints the value of each output of the model for each row as CSV. If the table has the output columns, prints the loss of each output to stderr."
    )]
    Eval(eval::EvalArgs),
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

/// Prints the error and each error of its `source()` chain to stderr.
fn report(error: &CliError) {
    eprintln!("error: {error}");
    std::iter::successors(error.source(), |e| (*e).source())
        .for_each(|cause| eprintln!("  caused by: {cause}"));
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Eval(args) => eval::run(args),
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
