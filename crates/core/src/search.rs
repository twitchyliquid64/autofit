//! The search: the initial population and the rounds.

use std::sync::Arc;

use minicas::core::ast::{Binary, Embed, Node};
use rand::RngExt;
use rand::seq::IndexedRandom;

use crate::candidate::{Candidate, Scored};
use crate::evaluate::Evaluation;
use crate::finish::{Events, FitEffort, finish};
use crate::mutate::{Variables, constant, mutate};
use crate::objective::Objective;
use crate::population::{Inserted, Population, PopulationOptions};
use crate::rng::{SearchRng, initial_rng, member_rng};
use crate::strategy::{self, Context, StrategyKind, StrategyOptions};
use crate::table::Table;

/// The options of a [`Search`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchOptions {
    /// The options of the population.
    pub population: PopulationOptions,
    /// The options of the strategies.
    pub strategy: StrategyOptions,
    /// The seed of the random number generators. The same seed and the
    /// same table give the same result.
    pub seed: u64,
}

/// An error from the construction of a [`Search`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SearchError {
    /// The table has no output column.
    #[error("the table has no output column")]
    NoOutputs,
    /// The capacity of the population is zero.
    #[error("the capacity of the population must be at least 1")]
    ZeroCapacity,
    /// A strategy weight is negative or not finite, or no weight is
    /// positive.
    #[error(
        "the strategy weights must be finite and not negative, and at least one must be positive"
    )]
    InvalidWeights,
    /// No initial candidate is valid for the table.
    #[error("no initial candidate is valid for the table")]
    EmptyPopulation,
}

/// The counts of one strategy in one round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrategyCount {
    /// The number of jobs that used the strategy. A job whose strategy
    /// returned nothing uses `Mutation` and counts there.
    pub jobs: usize,
    /// The number of candidates that the strategy made and that the
    /// post-processing kept.
    pub candidates: usize,
    /// The number of candidates that changed the population.
    pub inserted: usize,
}

/// The result of one round.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundReport {
    /// The number of the round, counted from 1.
    pub round: u64,
    /// The loss of the member with the lowest score.
    pub best_loss: f64,
    /// The lowest score.
    pub best_score: f64,
    /// The number of members.
    pub population: usize,
    /// The counts of each strategy, in the order of [`StrategyKind::ALL`].
    pub strategies: Vec<(StrategyKind, StrategyCount)>,
    /// The events of the post-processing.
    pub events: Events,
}

/// The kind of a seed expression of the initial population.
#[derive(Debug, Clone, PartialEq)]
enum Seed {
    /// A constant.
    Constant,
    /// `a * x + b` for one real input `x`.
    Linear(String),
    /// The sum of `a_i * x_i` over all real inputs, plus `b`.
    AllLinear,
    /// An embedding of constants over one category input.
    Embedding(usize),
}

impl Seed {
    /// Returns every kind of seed for the variables.
    fn all(variables: &Variables) -> Vec<Seed> {
        let linear = variables.reals.iter().cloned().map(Seed::Linear);
        let all_linear = (variables.reals.len() > 1).then_some(Seed::AllLinear);
        let embeddings = (0..variables.categories.len()).map(Seed::Embedding);
        std::iter::once(Seed::Constant)
            .chain(linear)
            .chain(all_linear)
            .chain(embeddings)
            .collect()
    }

    /// Returns the expression of the seed. The constants are not 0 or 1,
    /// because the simplification removes `1 * x` and `x + 0` before the fit
    /// can change them. A coefficient is not `1/n`, because the
    /// simplification writes `1/n * x` as `x / n`, and the fit of a divisor
    /// can diverge.
    fn expression(&self, variables: &Variables) -> Node {
        let term = |name: &str| Node::from(Binary::mul(constant(0.75), Node::var(name)));
        match self {
            Self::Constant => constant(0.5),
            Self::Linear(name) => Binary::add(term(name), constant(0.25)).into(),
            Self::AllLinear => variables
                .reals
                .iter()
                .map(|name| term(name))
                .fold(constant(0.25), |sum, t| Binary::add(sum, t).into()),
            Self::Embedding(index) => {
                let (name, ty) = &variables.categories[*index];
                // The entries differ, because the fold removes an embedding
                // with equal entries.
                let entries = (0..ty.len()).map(|i| constant(i as f64 / 4.0));
                Embed::new(name.as_str(), ty.clone(), entries)
                    .expect("the embedding has one rational entry for each variant")
                    .into()
            }
        }
    }
}

/// A long-running evolutionary search for a model of a table.
///
/// The search does not loop and does not print. The caller calls
/// [`Search::round`] until a limit is reached.
pub struct Search {
    evaluation: Evaluation,
    objective: Box<dyn Objective>,
    population: Population,
    options: SearchOptions,
    variables: Variables,
    round: u64,
}

impl Search {
    /// Returns a search with its initial population.
    ///
    /// The initial population has one candidate for each kind of seed
    /// (a constant, `a * x + b` for each real input, a sum of all real
    /// inputs, an embedding for each category input), where each output
    /// uses the same kind of seed. Random mutations of the seeds then fill
    /// the population to half its capacity, with at most 10 times the
    /// capacity attempts.
    ///
    /// # Errors
    ///
    /// Returns a [`SearchError`] if the table has no outputs, if the
    /// options are not valid, or if no initial candidate is valid.
    pub fn new(
        table: &Table,
        objective: Box<dyn Objective>,
        options: SearchOptions,
    ) -> Result<Self, SearchError> {
        if table.outputs().is_empty() {
            return Err(SearchError::NoOutputs);
        }
        if options.population.capacity == 0 {
            return Err(SearchError::ZeroCapacity);
        }
        if !options.strategy.weights.is_valid() {
            return Err(SearchError::InvalidWeights);
        }
        let mut search = Self {
            evaluation: Evaluation::new(table),
            population: Population::new(options.population.clone()),
            variables: Variables::of(table),
            objective,
            options,
            round: 0,
        };
        search.initialize();
        if search.population.is_empty() {
            return Err(SearchError::EmptyPopulation);
        }
        Ok(search)
    }

    /// Runs the post-processing on a candidate and inserts the result.
    fn finish_and_insert(&mut self, candidate: &Candidate, events: &mut Events) -> Inserted {
        finish(
            candidate,
            FitEffort::Normal,
            &self.evaluation,
            self.objective.as_ref(),
            self.options.strategy.max_nodes,
            events,
        )
        .map_or(Inserted::Rejected, |scored| self.population.insert(scored))
    }

    /// Fills the initial population.
    fn initialize(&mut self) {
        let names: Arc<[String]> = self
            .evaluation
            .table()
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect();
        let outputs = names.len();
        let seeds: Vec<Candidate> = Seed::all(&self.variables)
            .iter()
            .map(|seed| {
                let node = seed.expression(&self.variables);
                Candidate::from_parts(Vec::new(), vec![node; outputs], Arc::clone(&names))
            })
            .collect();
        let mut events = Events::default();
        seeds.iter().for_each(|seed| {
            self.finish_and_insert(seed, &mut events);
        });
        let mut rng = initial_rng(self.options.seed);
        let target = self.options.population.capacity.div_ceil(2);
        let attempts = 10 * self.options.population.capacity;
        for _ in 0..attempts {
            if self.population.len() >= target {
                break;
            }
            let start = seeds.choose(&mut rng).expect("there is at least one seed");
            let mutated = self.mutate_times(&mut rng, start, 3);
            self.finish_and_insert(&mutated, &mut events);
        }
    }

    /// Returns the candidate after `count` random edits, each of a random
    /// output. An edit that does not apply leaves the candidate unchanged.
    fn mutate_times(&self, rng: &mut SearchRng, start: &Candidate, count: usize) -> Candidate {
        (0..count).fold(start.clone(), |candidate, _| {
            let output = rng.random_range(0..candidate.outputs().len());
            mutate(
                rng,
                &candidate.outputs()[output],
                &self.variables,
                self.options.strategy.max_nodes,
            )
            .map_or(candidate.clone(), |node| {
                candidate.with_output(output, node)
            })
        })
    }

    /// Runs one round and returns its report.
    ///
    /// Each member of the population at the start of the round is one
    /// job. A job selects a strategy with its own random number generator,
    /// makes new candidates and runs the post-processing on them. The
    /// results are inserted in the order of the members, so the result
    /// does not depend on the order in which the jobs run.
    pub fn round(&mut self) -> RoundReport {
        self.round += 1;
        let snapshot: Vec<Scored> = self.population.members().to_vec();
        let ctx = Context {
            evaluation: &self.evaluation,
            objective: self.objective.as_ref(),
            options: &self.options.strategy,
            variables: &self.variables,
        };
        let (seed, round) = (self.options.seed, self.round);
        let jobs: Vec<Job> = snapshot
            .iter()
            .enumerate()
            .map(|(i, member)| run_job(member, &ctx, &mut member_rng(seed, round, i)))
            .collect();
        let mut counts = [StrategyCount::default(); StrategyKind::ALL.len()];
        let mut events = Events::default();
        for job in jobs {
            let count = &mut counts[position(job.kind)];
            count.jobs += 1;
            count.candidates += job.offspring.len();
            events += job.events;
            for scored in job.offspring {
                if self.population.insert(scored) != Inserted::Rejected {
                    count.inserted += 1;
                }
            }
        }
        let best = self.best();
        RoundReport {
            round: self.round,
            best_loss: best.loss().total(),
            best_score: best.score(),
            population: self.population.len(),
            strategies: StrategyKind::ALL.into_iter().zip(counts).collect(),
            events,
        }
    }

    /// Returns the member with the lowest score.
    pub fn best(&self) -> &Scored {
        self.population
            .best()
            .expect("the population is not empty after the construction")
    }

    /// Returns the members of the population.
    pub fn population(&self) -> &[Scored] {
        self.population.members()
    }

    /// Returns the number of rounds that ran.
    pub fn rounds(&self) -> u64 {
        self.round
    }

    /// Returns the evaluation of the table.
    pub fn evaluation(&self) -> &Evaluation {
        &self.evaluation
    }
}

/// Returns the position of the kind in [`StrategyKind::ALL`].
fn position(kind: StrategyKind) -> usize {
    StrategyKind::ALL
        .iter()
        .position(|k| *k == kind)
        .expect("each kind is in the list of all kinds")
}

/// The result of one job.
struct Job {
    /// The strategy that made the candidates.
    kind: StrategyKind,
    /// The candidates after the post-processing.
    offspring: Vec<Scored>,
    /// The events of the post-processing.
    events: Events,
}

/// Runs the job of one member: selects a strategy, makes new candidates
/// and runs the post-processing on them. If the strategy returns nothing,
/// the job uses `Mutation`.
fn run_job(member: &Scored, ctx: &Context<'_>, rng: &mut SearchRng) -> Job {
    let chosen = strategy::choose(ctx.options, rng);
    let (kind, proposed) = match strategy::propose(chosen, member, ctx, rng) {
        proposed if proposed.is_empty() && chosen != StrategyKind::Mutation => (
            StrategyKind::Mutation,
            strategy::propose(StrategyKind::Mutation, member, ctx, rng),
        ),
        proposed => (chosen, proposed),
    };
    let mut events = Events::default();
    let offspring = proposed
        .iter()
        .filter_map(|o| {
            finish(
                &o.candidate,
                o.effort,
                ctx.evaluation,
                ctx.objective,
                ctx.options.max_nodes,
                &mut events,
            )
        })
        .collect();
    Job {
        kind,
        offspring,
        events,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::objective::NodeCountPenalty;

    fn table(header: &str, rows: impl Iterator<Item = Vec<f64>>) -> Table {
        let text: String = std::iter::once(header.to_string())
            .chain(rows.map(|row| row.iter().map(f64::to_string).collect::<Vec<_>>().join(",")))
            .collect::<Vec<_>>()
            .join("\n");
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv(text.as_bytes(), &options).unwrap()
    }

    fn search(table: &Table, capacity: usize) -> Search {
        let options = SearchOptions {
            population: PopulationOptions {
                capacity,
                ..PopulationOptions::default()
            },
            seed: 1,
            ..SearchOptions::default()
        };
        Search::new(table, Box::new(NodeCountPenalty::default()), options).unwrap()
    }

    #[test]
    fn finds_a_linear_function() {
        let rows = (0..20).map(|i| {
            let x = f64::from(i) / 4.0 - 2.0;
            vec![x, 3.0 * x + 2.0]
        });
        let table = table("x,y", rows);
        let mut search = search(&table, 20);
        (0..3).for_each(|_| {
            search.round();
        });
        assert!(search.best().loss().total() < 1e-9);
    }

    #[test]
    fn finds_a_product_plus_a_variable() {
        let rows = (0..40).map(|i| {
            let x1 = f64::from(i % 7) - 3.0;
            let x2 = f64::from(i % 5) / 2.0 - 1.0;
            let x3 = f64::from(i % 3) - 0.5 * f64::from(i % 4);
            vec![x1, x2, x3, x1 * x2 + x3]
        });
        let table = table("xa,xb,xc,y", rows);
        let mut search = search(&table, 40);
        (0..30).for_each(|_| {
            search.round();
        });
        assert!(
            search.best().loss().total() < 1e-6,
            "best: {} with loss {}",
            search.best().candidate(),
            search.best().loss().total()
        );
    }

    #[test]
    fn same_seed_gives_the_same_population() {
        let rows = (0..20).map(|i| {
            let x = f64::from(i) / 4.0;
            vec![x, x * x + 1.0]
        });
        let table = table("x,y", rows);
        let texts = || {
            let mut search = search(&table, 20);
            (0..3).for_each(|_| {
                search.round();
            });
            search
                .population()
                .iter()
                .map(|m| m.candidate().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(texts(), texts());
    }

    #[test]
    fn table_with_no_outputs_is_an_error() {
        let options = CsvOptions::default();
        let table = read_csv("x\n1\n".as_bytes(), &options).unwrap();
        assert!(matches!(
            Search::new(
                &table,
                Box::new(NodeCountPenalty::default()),
                SearchOptions::default()
            ),
            Err(SearchError::NoOutputs)
        ));
    }
}
