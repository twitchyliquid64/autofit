//! The command-line frontend of autofit.

use std::process::ExitCode;

use clap::{Args, CommandFactory, Parser, Subcommand};
use clap_complete::Shell;

#[derive(Parser)]
#[command(name = "autofit", version)]
#[command(about = "Fit a minicas expression to a table of data")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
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

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Completions(args) => {
            clap_complete::generate(
                args.shell,
                &mut Cli::command(),
                "autofit",
                &mut std::io::stdout(),
            );
            ExitCode::SUCCESS
        }
    }
}
