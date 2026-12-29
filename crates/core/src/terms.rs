//! The searches for the terms of an output.
//!
//! If the output is a sum of terms with different columns, a separate search
//! finds each term. Such a search has fewer columns and a simpler target
//! than the search for the whole output, so it needs fewer rounds.

use std::sync::Arc;

use minicas::core::ast::{Binary, Node};
use rayon::ThreadPool;
use rayon::prelude::*;

use crate::candidate::Candidate;
use crate::groups::term_tables;
use crate::objective::NodeCountPenalty;
use crate::population::PopulationOptions;
use crate::rng::term_seed;
use crate::search::{Search, SearchError, SearchOptions};
use crate::strategy::StrategyOptions;
use crate::table::Table;

/// The number of rounds of the search for each term.
const ROUNDS: u64 = 40;

/// The number of rounds between two sums of the terms.
const INTERVAL: u64 = 5;

/// The largest population of the search for a term.
const CAPACITY: usize = 100;

/// The score penalty for each node of a term. It is larger than the usual
/// penalty, because the targets of a term have the errors of an estimate.
const PER_NODE: f64 = 0.002;

/// The searches for the terms of an output, one for each term.
pub(crate) struct TermSearches {
    searches: Vec<Search>,
    names: Arc<[String]>,
}

impl TermSearches {
    /// Returns the searches for the terms of the output. The list of
    /// searches is empty if the data does not show terms with different
    /// columns.
    ///
    /// # Errors
    ///
    /// Returns a [`SearchError`] if the search for a term cannot start.
    pub(crate) fn new(
        table: &Table,
        options: &SearchOptions,
        pool: &Arc<ThreadPool>,
    ) -> Result<Self, SearchError> {
        let searches = pool
            .install(|| term_tables(table))
            .iter()
            .zip(0..)
            .map(|(table, term)| {
                let options = SearchOptions {
                    population: PopulationOptions {
                        capacity: options.population.capacity.min(CAPACITY),
                        ..options.population.clone()
                    },
                    // A trunk expression has no use for one output, and a
                    // sum of terms has no trunk.
                    strategy: StrategyOptions {
                        max_trunk: 0,
                        ..options.strategy.clone()
                    },
                    seed: term_seed(options.seed, term),
                    ..options.clone()
                };
                let objective = Box::new(NodeCountPenalty {
                    per_node: PER_NODE,
                    relative: 0.0,
                    ..NodeCountPenalty::default()
                });
                Search::for_term(table, objective, options, Arc::clone(pool))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            searches,
            names: table.output_names(),
        })
    }

    /// Runs one round of each search. The searches run in parallel. Each
    /// search has its own seed and population, so the result does not
    /// depend on the order in which they run. Returns the sum of the best
    /// terms after each interval, and `None` after the other rounds. When
    /// the searches are complete, the function has no effect.
    pub(crate) fn round(&mut self) -> Option<Candidate> {
        self.searches.par_iter_mut().for_each(|search| {
            // The report of a round of a term search has no use here.
            search.round();
        });
        let rounds = self.searches.first()?.rounds();
        let sum = rounds.is_multiple_of(INTERVAL).then(|| self.sum())?;
        if rounds >= ROUNDS {
            self.searches.clear();
        }
        sum
    }

    /// Returns the number of searches that are not complete.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.searches.len()
    }

    /// Returns the sum of the best expression of each search.
    fn sum(&self) -> Option<Candidate> {
        self.searches
            .iter()
            .filter_map(|search| search.best().candidate().outputs().first().cloned())
            .reduce(|a, b| Node::from(Binary::add(a, b)))
            .map(|sum| Candidate::from_parts(Vec::new(), vec![sum], Arc::clone(&self.names)))
    }
}
