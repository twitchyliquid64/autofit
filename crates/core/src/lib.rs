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
