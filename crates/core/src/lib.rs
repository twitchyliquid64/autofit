//! The library of autofit.
//!
//! autofit reads a table of data. Each row of the table is one sample: the
//! values of the input variables and the value of the output. autofit runs an
//! evolutionary search for a [`minicas`] expression that calculates the output
//! from the inputs.
//!
//! This crate has no command-line code. The `autofit` crate is the
//! command-line frontend.

#![warn(missing_docs)]

pub use minicas;

mod analysis;
mod candidate;
mod checkpoint;
mod csv;
mod error;
mod evaluate;
mod expr;
mod finish;
mod focus;
mod groups;
mod identity;
mod joint_fit;
mod linalg;
mod mutate;
mod objective;
mod population;
mod represent;
mod rng;
mod search;
mod strategy;
mod table;
mod terms;

pub use candidate::{Candidate, MissingCategory, Model, Scored};
pub use checkpoint::{Checkpoint, CheckpointError, write_checkpoint};
pub use csv::{CsvOptions, MissingOutput, read_csv};
pub use error::{CsvError, ModelError, TableError};
pub use evaluate::{Evaluated, Evaluation, Invalid, Loss, Prediction, predict};
pub use finish::{Events, FinishTimes, FitEffort};
pub use focus::SiteFocus;
pub use identity::{CandidateKey, CandidateSignature};
pub use joint_fit::{FitMethod, GradientOptions};
pub use objective::{NodeCountPenalty, Objective};
pub use population::{Inserted, Population, PopulationOptions};
pub use rng::{SearchRng, derive};
pub use search::{
    HoldoutResult, MemoryLimit, RoundReport, RoundTimes, Search, SearchError, SearchOptions,
    StrategyCount,
};
pub use strategy::{
    JobAllocation, NodeGrowth, StrategyKind, StrategyOptions, UnknownStrategy, Weights,
};
pub use table::{Input, Output, Table, Values};
