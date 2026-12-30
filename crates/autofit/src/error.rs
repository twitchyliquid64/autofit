//! The errors of the command line.

use std::io;
use std::path::PathBuf;

use autofit_core::{CheckpointError, CsvError, ModelError, SearchError};

/// An error of a command. A file error names the file.
#[derive(Debug, thiserror::Error)]
pub enum CliError {
    /// A file cannot be read.
    #[error("cannot read `{path}`")]
    ReadFile {
        /// The path of the file.
        path: PathBuf,
        /// The error of the read.
        #[source]
        source: io::Error,
    },
    /// A table file is not a valid table.
    #[error("the table `{path}` is not valid")]
    Table {
        /// The path of the file.
        path: PathBuf,
        /// The error of the CSV reader.
        #[source]
        source: CsvError,
    },
    /// A model file is not a valid model, or the model does not agree with
    /// the table.
    #[error("the model `{path}` is not valid")]
    Model {
        /// The path of the file.
        path: PathBuf,
        /// The error of the model.
        #[source]
        source: ModelError,
    },
    /// A checkpoint file is not valid for the table.
    #[error("the checkpoint `{path}` is not valid")]
    Checkpoint {
        /// The path of the file.
        path: PathBuf,
        /// The error of the checkpoint.
        #[source]
        source: CheckpointError,
    },
    /// A file cannot be written.
    #[error("cannot write `{path}`")]
    WriteFile {
        /// The path of the file.
        path: PathBuf,
        /// The error of the write.
        #[source]
        source: io::Error,
    },
    /// The search cannot start.
    #[error("cannot start the search")]
    Search(#[source] SearchError),
    /// The threads of a command cannot start.
    #[error("cannot start the threads")]
    Threads(#[source] rayon::ThreadPoolBuildError),
    /// The result cannot be written to the standard output.
    #[error("cannot write the result")]
    Write(#[source] io::Error),
}
