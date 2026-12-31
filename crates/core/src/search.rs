//! The search: the initial population and the rounds.

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use minicas::core::ast::{Binary, Embed, Node, fold};
use rand::RngExt;
use rand::distr::Distribution;
use rand::distr::weighted::WeightedIndex;
use rand::seq::IndexedRandom;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

use crate::candidate::{Candidate, Scored};
use crate::checkpoint::Checkpoint;
use crate::evaluate::{Evaluation, Loss};
use crate::expr::constant;
use crate::finish::{
    Events, FinishOptions, FinishTimes, FitEffort, Simplifications, all_rows_fit_bytes, finish,
};
use crate::joint_fit::FitMethod;
use crate::mutate::{Variables, mutate};
use crate::objective::Objective;
use crate::population::{Inserted, Population, PopulationOptions};
use crate::rng::{SearchRng, allocation_rng, initial_rng, member_rng};
use crate::strategy::{self, Context, JobAllocation, StrategyKind, StrategyOptions, max_nodes_for};
use crate::table::Table;
use crate::terms::TermSearches;

/// The options of a [`Search`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchOptions {
    /// The options of the population.
    pub population: PopulationOptions,
    /// The options of the strategies.
    pub strategy: StrategyOptions,
    /// The seed of the random number generators. The same seed and the
    /// same table give the same result, for any number of threads.
    pub seed: u64,
    /// The number of threads. 0 means one thread for each core.
    pub threads: usize,
    /// The limit of the memory of the fits on all rows of a large table
    /// that run at the same time. The limit does not change the result of
    /// a search.
    pub memory: MemoryLimit,
}

/// The limit of the memory of the fits on all rows of a large table that
/// run at the same time.
///
/// A fit on all rows holds a copy of the columns and several values for
/// each node and each sample, for all rows at the same time. A round
/// runs these fits after its other work, in groups. The estimates of the
/// memory of the fits of one group have a sum of at most the limit, and a
/// group has at least one fit. Each fit uses the threads of the search
/// for the chunks of the table.
///
/// The limit applies only to these fits. It does not include the memory
/// of the table and of the other work of a round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryLimit {
    /// All the fits on all rows of a round run at the same time.
    Unlimited,
    /// The largest sum of the estimates, in bytes.
    Bytes(u64),
}

impl MemoryLimit {
    /// The default limit: 32 GiB.
    pub const DEFAULT_BYTES: u64 = 32 << 30;
}

impl Default for MemoryLimit {
    /// Returns the limit of [`MemoryLimit::DEFAULT_BYTES`]. One fit on
    /// all rows of a table with a million rows and 16 slots has an
    /// estimate of some gigabytes, so a few such fits run at the same
    /// time.
    fn default() -> Self {
        Self::Bytes(Self::DEFAULT_BYTES)
    }
}

/// Returns the groups of the fits that run at the same time, as ranges of
/// the indices of `estimates`, in order. `estimates` has the estimate of
/// the memory of each fit, in bytes. The sum of the estimates of a group
/// is at most the limit, or the group has one fit.
fn memory_groups(estimates: &[u64], limit: MemoryLimit) -> Vec<Range<usize>> {
    let limit = match limit {
        MemoryLimit::Unlimited => u64::MAX,
        MemoryLimit::Bytes(bytes) => bytes,
    };
    let (mut groups, last, _) = estimates.iter().enumerate().fold(
        (Vec::new(), 0..0, 0_u64),
        |(mut groups, open, sum): (Vec<Range<usize>>, Range<usize>, u64), (i, estimate)| {
            if open.is_empty() || sum.saturating_add(*estimate) <= limit {
                (groups, open.start..i + 1, sum.saturating_add(*estimate))
            } else {
                groups.push(open);
                (groups, i..i + 1, *estimate)
            }
        },
    );
    if !last.is_empty() {
        groups.push(last);
    }
    groups
}

/// An error from the construction of a [`Search`].
#[derive(Debug, thiserror::Error)]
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
    /// The probability of the simplification is not from 0 to 1.
    #[error("the probability of the simplification must be from 0 to 1")]
    InvalidSimplifyProbability,
    /// The options of the gradient descent have no step, no learning
    /// rate, or a learning rate that is not finite and larger than 0.
    #[error(
        "the gradient descent must have at least 1 step and 1 learning rate, and each learning rate must be finite and larger than 0"
    )]
    InvalidGradientOptions,
    /// The allocation of the jobs gives no job to an elite member, or its
    /// pressure is negative or not finite.
    #[error(
        "each elite member must have at least 1 job, and the pressure must be finite and not negative"
    )]
    InvalidAllocation,
    /// No initial candidate is valid for the table.
    #[error("no initial candidate is valid for the table")]
    EmptyPopulation,
    /// The thread pool cannot start.
    #[error("cannot start the thread pool")]
    ThreadPool(#[source] ThreadPoolBuildError),
}

/// The counts and the times of one strategy in one round. The times do
/// not change the result of the search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrategyCount {
    /// The number of jobs that used the strategy. A job counts for the
    /// strategy that made its candidates, and not for the strategies that
    /// did not apply.
    pub jobs: usize,
    /// The number of candidates that the strategy made and that the
    /// post-processing kept.
    pub candidates: usize,
    /// The number of candidates that changed the population.
    pub inserted: usize,
    /// The time to choose the strategy and to make the candidates,
    /// summed over the jobs. This includes the strategies that did not
    /// apply before this strategy.
    pub propose: Duration,
    /// The time of the post-processing of the candidates, summed over the
    /// jobs.
    pub finish: FinishTimes,
}

/// The wall-clock time of each phase of one round. The times do not
/// change the result of the search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoundTimes {
    /// The copy of the population for the jobs.
    pub snapshot: Duration,
    /// The jobs, which run in parallel. The phase ends when the last job
    /// ends.
    pub jobs: Duration,
    /// The insertion of the new candidates, in the order of the members,
    /// and the insertion of the sum of the terms.
    pub insert: Duration,
    /// The rounds of the searches for the terms of the output. These
    /// rounds run at the same time as the jobs, so this time and the time
    /// of the jobs overlap.
    pub terms: Duration,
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
    /// The time of each phase of the round.
    pub times: RoundTimes,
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
    /// can change them.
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
    pool: Arc<ThreadPool>,
    /// The searches for the terms of the output. A search for a term and a
    /// search from a checkpoint have none.
    terms: Option<TermSearches>,
}

/// The largest number of candidates in the initial population that come
/// from the scan of the shapes.
const SCANNED_SHAPES: usize = 6;

/// The factor between the score limit of the population and the largest
/// score on a subsample of a large table for which a candidate gets a
/// score on all rows (see [`Population::score_limit`]).
///
/// The loss on a subsample is an estimate of the loss on all rows. With
/// the margin, an estimate that is too high by less than a quarter does
/// not discard a candidate that the population accepts.
const SCREEN_MARGIN: f64 = 1.25;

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
    /// If the data shows that the output is a sum of terms with different
    /// columns, [`Search::round`] also runs a smaller search for each term
    /// and inserts the sum of the terms.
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
        let pool = thread_pool(&options)?;
        let mut search = Self::empty(table, objective, options, pool)?;
        search.initialize();
        search.terms = Some(TermSearches::new(table, &search.options, &search.pool)?);
        search.check_not_empty()
    }

    /// Returns a search for one term of an output. It uses the threads of
    /// the search for the output.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Search::new`].
    pub(crate) fn for_term(
        table: &Table,
        objective: Box<dyn Objective>,
        options: SearchOptions,
        pool: Arc<ThreadPool>,
    ) -> Result<Self, SearchError> {
        let mut search = Self::empty(table, objective, options, pool)?;
        search.initialize();
        search.check_not_empty()
    }

    /// Returns a search that continues from a checkpoint. The candidates
    /// of the checkpoint are the members of the population, with no
    /// change. The search folds the constants of each candidate, because
    /// the text of a fraction parses as a quotient, and evaluates the
    /// candidate on the table, with the threads of the search. It does not
    /// simplify the candidate or fit its constants again. A candidate that is not valid on the table is not
    /// a member. If the checkpoint has more candidates than the capacity,
    /// the rules of the insertion select the members. If the population
    /// then has fewer members than half its capacity, random edits of the
    /// members fill it to half its capacity, as [`Search::new`] does with
    /// the seeds. The next round has the number after the round of the
    /// checkpoint.
    ///
    /// # Errors
    ///
    /// Returns a [`SearchError`] if the table has no outputs, if the
    /// options are not valid, or if no candidate of the checkpoint is
    /// valid.
    pub fn resume(
        table: &Table,
        objective: Box<dyn Objective>,
        options: SearchOptions,
        checkpoint: &Checkpoint,
    ) -> Result<Self, SearchError> {
        let pool = thread_pool(&options)?;
        let mut search = Self::empty(table, objective, options, pool)?;
        // The evaluation of a candidate does not read the population, so
        // the candidates run at the same time. `collect` keeps the order
        // of the checkpoint, so the population does not depend on the
        // number of threads.
        let members: Vec<Option<Scored>> = {
            let (evaluation, objective) = (&search.evaluation, search.objective.as_ref());
            search.pool.install(|| {
                checkpoint
                    .candidates()
                    .par_iter()
                    .map(|candidate| {
                        // The text `1/4` parses as the quotient of two
                        // constants. The fold makes it one constant, as
                        // it was in the member that the checkpoint holds.
                        let candidate = candidate.try_map(|node| {
                            let mut node = node.clone();
                            fold(&mut node).ok()?;
                            Some(node)
                        })?;
                        // A candidate that is not valid on this table
                        // cannot be a member, so the error is not kept.
                        let evaluated = evaluation.evaluate(&candidate).ok()?;
                        let evaluated = evaluation.for_statistics(evaluated);
                        Some(Scored::new(candidate, evaluated, objective))
                    })
                    .collect()
            })
        };
        members.into_iter().flatten().for_each(|scored| {
            search.population.insert(scored);
        });
        search.round = checkpoint.round();
        let search = search.check_not_empty()?;
        Ok(search.filled())
    }

    /// Returns the search with its population filled to half its
    /// capacity with random edits of the members, as
    /// [`Search::new`] fills it with random edits of the seeds. A
    /// population with at least half its capacity does not change and
    /// uses no random number.
    ///
    /// Without this step, a search that continues from one model has one
    /// job in its first round, and the population can only double in each
    /// round.
    fn filled(mut self) -> Self {
        let starts: Vec<Candidate> = self
            .population
            .members()
            .iter()
            .map(|member| member.candidate().clone())
            .collect();
        let mut rng = initial_rng(self.options.seed);
        self.fill(&starts, &mut rng);
        self
    }

    /// Returns a search with an empty population.
    fn empty(
        table: &Table,
        objective: Box<dyn Objective>,
        options: SearchOptions,
        pool: Arc<ThreadPool>,
    ) -> Result<Self, SearchError> {
        if table.outputs().is_empty() {
            return Err(SearchError::NoOutputs);
        }
        if options.population.capacity == 0 {
            return Err(SearchError::ZeroCapacity);
        }
        let mut options = options;
        if table.slot_count().is_none() {
            // The strategy applies only to a table with slots. With a
            // weight of 0, a search on a table with no slots draws the
            // same strategies as it did before the strategy existed.
            options.strategy.weights.set(StrategyKind::Slots, 0.0);
            options.strategy.weights.set(StrategyKind::SharedSlots, 0.0);
            options
                .strategy
                .weights
                .set(StrategyKind::SlotProducts, 0.0);
        }
        if !options.strategy.weights.is_valid() {
            return Err(SearchError::InvalidWeights);
        }
        if !(0.0..=1.0).contains(&options.strategy.simplify_probability) {
            return Err(SearchError::InvalidSimplifyProbability);
        }
        if let FitMethod::GradientDescent(gradient) = &options.strategy.fit_method
            && !gradient.is_valid()
        {
            return Err(SearchError::InvalidGradientOptions);
        }
        if let JobAllocation::Elite { jobs, pressure } = options.strategy.allocation
            && (jobs == 0 || !pressure.is_finite() || pressure < 0.0)
        {
            return Err(SearchError::InvalidAllocation);
        }
        let variables = Variables::of(table);
        options
            .strategy
            .max_nodes
            .get_or_insert_with(|| max_nodes_for(variables.sum_node_count()));
        Ok(Self {
            evaluation: Evaluation::new(table),
            population: Population::new(options.population.clone()),
            variables,
            objective,
            options,
            round: 0,
            pool,
            terms: None,
        })
    }

    /// Returns the search, or an error if the population is empty.
    fn check_not_empty(self) -> Result<Self, SearchError> {
        if self.population.is_empty() {
            Err(SearchError::EmptyPopulation)
        } else {
            Ok(self)
        }
    }

    /// Returns the options of the post-processing for a candidate that
    /// does not come from a job.
    fn finish_options(&self) -> FinishOptions<'_> {
        FinishOptions {
            effort: FitEffort::Normal,
            simplifications: Simplifications::ALL,
            evaluation: &self.evaluation,
            objective: self.objective.as_ref(),
            strategy: &self.options.strategy,
            polish_sample: 0,
            screen: None,
        }
    }

    /// Runs the post-processing on a candidate and inserts the result.
    fn finish_and_insert(&mut self, candidate: &Candidate, events: &mut Events) -> Inserted {
        finish(candidate, &self.finish_options(), events)
            .map_or(Inserted::Rejected, |scored| self.population.insert(scored))
    }

    /// Runs the post-processing on each candidate, with the threads of the
    /// search. Returns the results in the order of the candidates, so the
    /// result does not depend on the number of threads.
    fn finish_all(&self, candidates: &[Candidate]) -> Vec<Option<Scored>> {
        let options = self.finish_options();
        self.pool.install(|| {
            candidates
                .par_iter()
                .map(|candidate| finish(candidate, &options, &mut Events::default()))
                .collect()
        })
    }

    /// Fills the initial population: the seeds, random edits of the seeds,
    /// and the expressions of the scan of the shapes.
    ///
    /// The post-processing of a candidate does not read the population,
    /// so the candidates of each step run at the same time. The
    /// insertions are in the order of the candidates. The population is
    /// the same as with one candidate after the other.
    fn initialize(&mut self) {
        let names = self.evaluation.table().output_names();
        let outputs = names.len();
        let seeds: Vec<Candidate> = Seed::all(&self.variables)
            .iter()
            .map(|seed| {
                let node = seed.expression(&self.variables);
                Candidate::from_parts(Vec::new(), vec![node; outputs], Arc::clone(&names))
            })
            .collect();
        self.finish_all(&seeds)
            .into_iter()
            .flatten()
            .for_each(|scored| {
                self.population.insert(scored);
            });
        let mut rng = initial_rng(self.options.seed);
        self.fill(&seeds, &mut rng);
        // The scan makes the expressions of the shapes on the threads of
        // the search.
        let scanned = {
            let (pool, evaluation) = (&self.pool, &self.evaluation);
            pool.install(|| strategy::scan(evaluation, SCANNED_SHAPES, &mut rng))
        };
        self.finish_all(&scanned)
            .into_iter()
            .flatten()
            .for_each(|scored| {
                self.population.insert(scored);
            });
    }

    /// Fills the population to half its capacity with random edits of the
    /// start candidates, with at most 10 times the capacity attempts.
    /// Each attempt makes 3 random edits of one random start candidate
    /// and runs the post-processing on the result.
    ///
    /// # Panics
    ///
    /// Panics if `starts` is empty and the population is below half its
    /// capacity.
    fn fill(&mut self, starts: &[Candidate], rng: &mut SearchRng) {
        let target = self.options.population.capacity.div_ceil(2);
        let mut attempts = 10 * self.options.population.capacity;
        // Side effects dominate: each batch changes the population and
        // the number of attempts.
        while attempts > 0 && self.population.len() < target {
            // One candidate adds at most one member, so a batch with one
            // candidate for each free place reaches the target with its
            // last candidate or not at all. The generator then gives the
            // same numbers as with one candidate after the other. The
            // size of a batch does not depend on the number of threads.
            let count = (target - self.population.len()).min(attempts);
            attempts -= count;
            let batch: Vec<Candidate> = (0..count)
                .map(|_| {
                    let start = starts
                        .choose(rng)
                        .expect("there is at least one start candidate");
                    self.mutate_times(rng, start, 3)
                })
                .collect();
            self.finish_all(&batch)
                .into_iter()
                .flatten()
                .for_each(|scored| {
                    self.population.insert(scored);
                });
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
                self.options.strategy.node_limit(),
                None,
            )
            .map_or(candidate.clone(), |node| {
                candidate.with_output(output, node)
            })
        })
    }

    /// Runs one round and returns its report.
    ///
    /// Each member of the population at the start of the round is one
    /// job. With `min_jobs` of the options above the number of members,
    /// the round has `min_jobs` jobs and a member gets several of them.
    /// The jobs run in parallel. A job selects a strategy with its own
    /// random number generator, makes new candidates and runs the
    /// post-processing on them. The results are inserted in the order of
    /// the members, so the result does not depend on the number of threads
    /// or on the order in which the jobs run.
    pub fn round(&mut self) -> RoundReport {
        let growth = self.options.strategy.node_growth;
        let strategy_options = StrategyOptions {
            max_nodes: Some(growth.limit(
                self.round,
                self.variables.sum_node_count(),
                self.options.strategy.node_limit(),
            )),
            ..self.options.strategy.clone()
        };
        self.round += 1;
        let start = Instant::now();
        let snapshot: Vec<Scored> = self.population.members().to_vec();
        // The limit is that of the start of the round. An insertion of
        // the round can change the crowded scores, and the margin allows
        // for a small change.
        let screen = self
            .population
            .score_limit()
            .map(|limit| SCREEN_MARGIN * limit);
        let snapshot_time = start.elapsed();
        let ctx = Context {
            evaluation: self.evaluation.statistics(),
            whole: &self.evaluation,
            objective: self.objective.as_ref(),
            population: &snapshot,
            options: &strategy_options,
            variables: &self.variables,
        };
        let (seed, round) = (self.options.seed, self.round);
        let memory = self.options.memory;
        let members = allocate(
            &snapshot,
            self.population.elite_count(),
            strategy_options.allocation,
            strategy_options.min_jobs,
            &mut allocation_rng(seed, round),
        );
        let terms = &mut self.terms;
        // Each job reads only the snapshot and its own generator, and
        // `collect` keeps the order of the jobs. The searches for the
        // terms do not read the population, so they run at the same time
        // as the jobs.
        let ((jobs, jobs_time), (sum, terms_time)) = self.pool.install(|| {
            rayon::join(
                || {
                    let start = Instant::now();
                    let mut jobs: Vec<Job> = members
                        .par_iter()
                        .enumerate()
                        .map(|(i, &member)| {
                            run_job(
                                &snapshot[member],
                                &ctx,
                                screen,
                                &mut member_rng(seed, round, i),
                            )
                        })
                        .collect();
                    finish_all_rows(&mut jobs, &ctx, screen, memory);
                    (jobs, start.elapsed())
                },
                || {
                    let start = Instant::now();
                    let sum = terms.as_mut().and_then(TermSearches::round);
                    (sum, start.elapsed())
                },
            )
        });
        let start = Instant::now();
        let mut counts = [StrategyCount::default(); StrategyKind::ALL.len()];
        let mut events = Events::default();
        for job in jobs {
            let count = &mut counts[job.kind.index()];
            count.jobs += 1;
            count.propose += job.propose;
            count.finish += job.events.times;
            events += job.events;
            for pending in job.offspring {
                let Pending::Finished(scored) = pending else {
                    unreachable!("the round ran each post-processing with a fit on all rows");
                };
                if let Some(scored) = scored {
                    count.candidates += 1;
                    if self.population.insert(scored) != Inserted::Rejected {
                        count.inserted += 1;
                    }
                }
            }
        }
        if let Some(sum) = sum {
            self.finish_and_insert(&sum, &mut events);
        }
        let times = RoundTimes {
            snapshot: snapshot_time,
            jobs: jobs_time,
            insert: start.elapsed(),
            terms: terms_time,
        };
        let best = self.best();
        RoundReport {
            round: self.round,
            best_loss: best.loss().total(),
            best_score: best.score(),
            population: self.population.len(),
            strategies: StrategyKind::ALL.into_iter().zip(counts).collect(),
            events,
            times,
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

    /// Returns the options of the search.
    pub fn options(&self) -> &SearchOptions {
        &self.options
    }

    /// Returns the members, in the order of their score, best first.
    pub fn ranked(&self) -> Vec<&Scored> {
        let mut members: Vec<&Scored> = self.population.members().iter().collect();
        members.sort_by(|a, b| a.score().total_cmp(&b.score()));
        members
    }

    /// Returns the elite members, in the order of their score, best first.
    pub fn elites(&self) -> Vec<&Scored> {
        let mut ranked = self.ranked();
        ranked.truncate(self.population.elite_count());
        ranked
    }

    /// Returns the elite members that are valid for the holdout table,
    /// with their loss and score on that table, in the order of the
    /// holdout score, best first. The holdout table must have the columns
    /// of the table of the search.
    pub fn holdout_ranking(&self, holdout: &Table) -> Vec<HoldoutResult<'_>> {
        let evaluation = Evaluation::new(holdout);
        let mut results: Vec<HoldoutResult<'_>> = self
            .elites()
            .into_iter()
            .filter_map(|member| {
                let loss = evaluation.loss(member.candidate()).ok()?;
                let score = self.objective.score(loss.total(), member.candidate());
                Some(HoldoutResult {
                    member,
                    loss,
                    score,
                })
            })
            .collect();
        results.sort_by(|a, b| a.score.total_cmp(&b.score));
        results
    }
}

/// An elite member with its loss and score on the holdout table.
#[derive(Debug, Clone)]
pub struct HoldoutResult<'a> {
    /// The member, with its loss and score on the training table.
    pub member: &'a Scored,
    /// The loss on the holdout table.
    pub loss: Loss,
    /// The score on the holdout table.
    pub score: f64,
}

/// Returns the thread pool for the options.
fn thread_pool(options: &SearchOptions) -> Result<Arc<ThreadPool>, SearchError> {
    ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map(Arc::new)
        .map_err(SearchError::ThreadPool)
}

/// The result of one job.
struct Job {
    /// The strategy that made the candidates.
    kind: StrategyKind,
    /// The candidates, in the order of the strategy.
    offspring: Vec<Pending>,
    /// The events of the post-processing.
    events: Events,
    /// The time to choose the strategy and to make the candidates.
    propose: Duration,
}

/// A candidate of a job.
enum Pending {
    /// The result of the post-processing: the scored candidate, or `None`
    /// if the candidate is discarded.
    Finished(Option<Scored>),
    /// A candidate with a fit on all rows. Its post-processing runs after
    /// the jobs of the round, within the memory limit of the search.
    AllRows(Deferred),
}

/// A candidate with a post-processing that runs after the jobs of the
/// round, and the settings of that post-processing. The job draws the
/// settings, so the random numbers do not depend on the time of the
/// post-processing.
struct Deferred {
    candidate: Candidate,
    effort: FitEffort,
    simplifications: Simplifications,
    polish_sample: usize,
}

impl Deferred {
    /// Returns the options of the post-processing of the candidate.
    fn options<'a>(&self, ctx: &Context<'a>, screen: Option<f64>) -> FinishOptions<'a> {
        FinishOptions {
            effort: self.effort,
            simplifications: self.simplifications,
            evaluation: ctx.whole,
            objective: ctx.objective,
            strategy: ctx.options,
            polish_sample: self.polish_sample,
            screen,
        }
    }
}

/// Runs the post-processing of each candidate of the jobs that has a fit
/// on all rows, and puts the result in the place of the candidate.
///
/// The candidates run in groups, in the order of the jobs. The estimates
/// of the memory of the fits of one group have a sum of at most `limit`
/// (see [`memory_groups`]). The candidates of a group run at the same
/// time on the threads of the current rayon pool, and each fit also
/// calculates the chunks of the table on these threads. The results do
/// not depend on the groups.
fn finish_all_rows(jobs: &mut [Job], ctx: &Context<'_>, screen: Option<f64>, limit: MemoryLimit) {
    let places: Vec<(usize, usize)> = jobs
        .iter()
        .enumerate()
        .flat_map(|(job, found)| {
            found
                .offspring
                .iter()
                .enumerate()
                .filter(|(_, pending)| matches!(pending, Pending::AllRows(_)))
                .map(move |(place, _)| (job, place))
        })
        .collect();
    let deferred = |(job, place): (usize, usize)| match &jobs[job].offspring[place] {
        Pending::AllRows(deferred) => deferred,
        Pending::Finished(_) => unreachable!("the place has a candidate with a fit on all rows"),
    };
    let estimates: Vec<u64> = places
        .iter()
        .map(|place| all_rows_fit_bytes(&deferred(*place).candidate, ctx.whole, ctx.options))
        .collect();
    let results: Vec<(Option<Scored>, Events)> = memory_groups(&estimates, limit)
        .into_iter()
        .flat_map(|group| {
            let group: Vec<(Option<Scored>, Events)> = places[group]
                .par_iter()
                .map(|place| {
                    let deferred = deferred(*place);
                    let mut events = Events::default();
                    let options = deferred.options(ctx, screen);
                    let scored = finish(&deferred.candidate, &options, &mut events);
                    (scored, events)
                })
                .collect();
            group
        })
        .collect();
    // Side effects dominate: each result changes one place of one job.
    for ((job, place), (scored, events)) in places.into_iter().zip(results) {
        jobs[job].offspring[place] = Pending::Finished(scored);
        jobs[job].events += events;
    }
}

/// Returns the slot of the member of each job of a round. The number of
/// jobs is the number of members, or `min_jobs` if that is larger. With
/// more jobs than members, a member gets several jobs, each with its own
/// random numbers.
fn allocate(
    members: &[Scored],
    elite_count: usize,
    allocation: JobAllocation,
    min_jobs: usize,
    rng: &mut SearchRng,
) -> Vec<usize> {
    let count = members.len().max(min_jobs);
    let JobAllocation::Elite { jobs, pressure } = allocation else {
        return (0..members.len()).cycle().take(count).collect();
    };
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_by(|&a, &b| {
        members[a]
            .score()
            .total_cmp(&members[b].score())
            .then(a.cmp(&b))
    });
    let (elites, others) = order.split_at(elite_count);
    let lowest = others.first().map_or(1.0, |&slot| members[slot].score());
    let weights = others
        .iter()
        .map(|&slot| (lowest / members[slot].score()).powf(pressure));
    match WeightedIndex::new(weights) {
        Ok(choice) => {
            let elite_jobs = (jobs * elites.len()).min(count);
            elites
                .iter()
                .cycle()
                .take(elite_jobs)
                .copied()
                .chain(
                    std::iter::repeat_with(|| others[choice.sample(rng)]).take(count - elite_jobs),
                )
                .collect()
        }
        // No other member has a valid weight, so the elite members get all
        // the jobs. Without elite members, each member gets one job.
        Err(_) if elites.is_empty() => order.iter().cycle().take(count).copied().collect(),
        Err(_) => elites.iter().cycle().take(count).copied().collect(),
    }
}

/// Runs the job of one member: selects a strategy that applies to the
/// member, makes new candidates and runs the post-processing on them.
///
/// `screen` is the largest score on a subsample of a large table for which
/// a candidate gets a score on all rows, or `None` for no such limit.
fn run_job(member: &Scored, ctx: &Context<'_>, screen: Option<f64>, rng: &mut SearchRng) -> Job {
    let start = Instant::now();
    let (kind, proposed) = strategy::propose_any(member, ctx, rng);
    let propose = start.elapsed();
    let mut events = Events::default();
    let offspring = proposed
        .into_iter()
        .map(|o| {
            let deferred = Deferred {
                candidate: o.candidate,
                effort: o.effort,
                simplifications: Simplifications::choose(ctx.options.simplify_probability, rng),
                // A table that is not large gets no random number here,
                // so its search has the same random numbers as before.
                polish_sample: match ctx.whole.polish_sample_count() {
                    0 => 0,
                    count => rng.random_range(0..count),
                },
            };
            match deferred.effort {
                FitEffort::LongAllRows => Pending::AllRows(deferred),
                FitEffort::Normal | FitEffort::Long => {
                    let options = deferred.options(ctx, screen);
                    Pending::Finished(finish(&deferred.candidate, &options, &mut events))
                }
            }
        })
        .collect();
    Job {
        kind,
        offspring,
        events,
        propose,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::objective::NodeCountPenalty;

    #[test]
    fn the_fits_of_a_group_are_within_the_memory_limit() {
        let estimates = [3, 3, 3, 9, 1, 1];
        assert_eq!(
            memory_groups(&estimates, MemoryLimit::Bytes(6)),
            vec![0..2, 2..3, 3..4, 4..6]
        );
    }

    #[test]
    fn a_fit_above_the_memory_limit_runs_alone() {
        assert_eq!(
            memory_groups(&[5, 50, 5], MemoryLimit::Bytes(10)),
            vec![0..1, 1..2, 2..3]
        );
    }

    #[test]
    fn all_fits_are_one_group_with_no_memory_limit() {
        assert_eq!(
            memory_groups(&[u64::MAX, u64::MAX, 1], MemoryLimit::Unlimited),
            vec![0..3]
        );
        assert!(memory_groups(&[], MemoryLimit::Unlimited).is_empty());
    }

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
    fn finds_a_function_of_columns_with_underscores() {
        let rows = (0..20).map(|i| {
            let x = f64::from(i) / 4.0 - 2.0;
            vec![x, 3.0 * x + 2.0]
        });
        let table = table("x_in,y", rows);
        let mut search = search(&table, 20);
        (0..3).for_each(|_| {
            search.round();
        });
        assert!(search.best().loss().total() < 1e-9);
        // The model text has the names of the columns and parses again.
        let text = search.best().candidate().to_string();
        assert!(text.contains("x_in"), "{text}");
        assert_eq!(
            Candidate::parse(&text, &table).unwrap(),
            *search.best().candidate()
        );
    }

    #[test]
    fn finds_a_slot_sum() {
        // y = 0.5 * x + the sum over 3 slots of a[el] * (r - 1) * u.
        let table = crate::table::slot_table(120);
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
    fn finds_a_slot_expression_that_two_outputs_share() {
        // fa is the sum of g * ux and fb is the sum of g * uy, with
        // g = a[el] * (r - 1).
        let table = crate::table::shared_slot_table(120);
        let options = SearchOptions {
            population: PopulationOptions {
                capacity: 40,
                ..PopulationOptions::default()
            },
            seed: 1,
            ..SearchOptions::default()
        };
        let mut search =
            Search::new(&table, Box::new(NodeCountPenalty::default()), options).unwrap();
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
    fn elite_allocation_gives_each_elite_member_its_jobs() {
        let rows = (0..30).map(|i| {
            let x = f64::from(i) / 4.0;
            vec![x, x * x - 2.0 * x + 1.0]
        });
        let table = table("x,y", rows);
        let mut search = search(&table, 30);
        (0..3).for_each(|_| {
            search.round();
        });
        let members = search.population();
        let elite_count = search.elites().len();
        let allocation = JobAllocation::Elite {
            jobs: 3,
            pressure: 1.0,
        };
        let jobs = allocate(
            members,
            elite_count,
            allocation,
            0,
            &mut allocation_rng(1, 1),
        );
        assert_eq!(jobs.len(), members.len());
        let mut counts: Vec<(f64, usize)> = members
            .iter()
            .enumerate()
            .map(|(slot, m)| (m.score(), jobs.iter().filter(|&&job| job == slot).count()))
            .collect();
        counts.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(counts[..elite_count].iter().all(|&(_, count)| count == 3));
    }

    #[test]
    fn min_jobs_gives_a_small_population_more_jobs_than_members() {
        let table = table("x,y", (0..10).map(|i| vec![f64::from(i), f64::from(i)]));
        let search = search(&table, 4);
        let members = search.population();
        let count = members.len();
        let jobs = |allocation: JobAllocation, min_jobs: usize| {
            allocate(members, 1, allocation, min_jobs, &mut allocation_rng(1, 1))
        };
        let elite = JobAllocation::Elite {
            jobs: 2,
            pressure: 1.0,
        };
        // A minimum below the number of members has no effect.
        assert_eq!(jobs(JobAllocation::OneForEachMember, 1).len(), count);
        assert_eq!(jobs(elite, 1).len(), count);
        // Each member gets a job before a member gets a second job.
        let more = jobs(JobAllocation::OneForEachMember, 3 * count + 1);
        assert_eq!(more.len(), 3 * count + 1);
        assert!((0..count).all(|slot| more.iter().filter(|&&job| job == slot).count() >= 3));
        assert_eq!(jobs(elite, 3 * count + 1).len(), 3 * count + 1);
    }

    #[test]
    fn a_gradient_descent_without_a_learning_rate_is_an_error() {
        let table = table("x,y", (0..10).map(|i| vec![f64::from(i), f64::from(i)]));
        let options = SearchOptions {
            strategy: StrategyOptions {
                fit_method: FitMethod::GradientDescent(crate::GradientOptions {
                    rates: Vec::new(),
                    ..crate::GradientOptions::default()
                }),
                ..StrategyOptions::default()
            },
            ..SearchOptions::default()
        };
        let result = Search::new(&table, Box::new(NodeCountPenalty::default()), options);
        assert!(matches!(result, Err(SearchError::InvalidGradientOptions)));
    }

    #[test]
    fn elite_allocation_without_jobs_is_an_error() {
        let table = table("x,y", (0..10).map(|i| vec![f64::from(i), f64::from(i)]));
        let options = SearchOptions {
            strategy: StrategyOptions {
                allocation: JobAllocation::Elite {
                    jobs: 0,
                    pressure: 1.0,
                },
                ..StrategyOptions::default()
            },
            ..SearchOptions::default()
        };
        let result = Search::new(&table, Box::new(NodeCountPenalty::default()), options);
        assert!(matches!(result, Err(SearchError::InvalidAllocation)));
    }

    #[test]
    fn number_of_threads_does_not_change_the_result() {
        let rows = (0..30).map(|i| {
            let x = f64::from(i) / 4.0;
            vec![x, x * x - 2.0 * x + 1.0]
        });
        let table = table("x,y", rows);
        let texts = |threads| {
            let options = SearchOptions {
                population: PopulationOptions {
                    capacity: 30,
                    ..PopulationOptions::default()
                },
                seed: 5,
                threads,
                ..SearchOptions::default()
            };
            let mut search =
                Search::new(&table, Box::new(NodeCountPenalty::default()), options).unwrap();
            (0..5).for_each(|_| {
                search.round();
            });
            search
                .population()
                .iter()
                .map(|m| m.candidate().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(texts(1), texts(4));
    }

    #[test]
    fn the_memory_limit_does_not_change_the_result() {
        // 36 000 samples: a large table, so the `Fit` strategy uses all
        // rows for a quarter of its longer fits.
        let table = crate::table::slot_table(12_000);
        let texts = |memory| {
            let mut weights = crate::strategy::Weights::default();
            StrategyKind::ALL
                .iter()
                .for_each(|kind| weights.set(*kind, 0.0));
            weights.set(StrategyKind::Fit, 1.0);
            let options = SearchOptions {
                population: PopulationOptions {
                    capacity: 24,
                    ..PopulationOptions::default()
                },
                strategy: StrategyOptions {
                    weights,
                    ..StrategyOptions::default()
                },
                seed: 3,
                threads: 4,
                memory,
            };
            let mut search =
                Search::new(&table, Box::new(NodeCountPenalty::default()), options).unwrap();
            (0..3).for_each(|_| {
                search.round();
            });
            search
                .population()
                .iter()
                .map(|m| m.candidate().to_string())
                .collect::<Vec<_>>()
        };
        // With a limit of 1 byte, each fit on all rows runs alone.
        assert_eq!(texts(MemoryLimit::Bytes(1)), texts(MemoryLimit::Unlimited));
    }

    #[test]
    fn number_of_threads_does_not_change_the_result_with_searches_for_terms() {
        // y = a * b + c with random inputs: a sum of two terms with
        // different columns.
        let mut rng = <SearchRng as rand::SeedableRng>::seed_from_u64(42);
        let rows: Vec<Vec<f64>> = (0..200)
            .map(|_| {
                let [a, b, c] = [(); 3].map(|()| rng.random_range(-2.0..2.0));
                vec![a, b, c, a * b + c]
            })
            .collect();
        let table = table("a,b,c,y", rows.into_iter());
        let texts = |threads| {
            let options = SearchOptions {
                population: PopulationOptions {
                    capacity: 30,
                    ..PopulationOptions::default()
                },
                seed: 5,
                threads,
                ..SearchOptions::default()
            };
            let mut search =
                Search::new(&table, Box::new(NodeCountPenalty::default()), options).unwrap();
            assert!(search.terms.as_ref().is_some_and(|terms| terms.len() > 1));
            // The fifth round inserts the first sum of the terms.
            (0..6).for_each(|_| {
                search.round();
            });
            search
                .population()
                .iter()
                .map(|m| m.candidate().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(texts(1), texts(4));
    }

    #[test]
    fn a_round_reports_the_time_of_the_jobs_and_of_their_steps() {
        let rows = (0..20).map(|i| {
            let x = f64::from(i) / 4.0;
            vec![x, x * x + 1.0]
        });
        let table = table("x,y", rows);
        let report = search(&table, 20).round();
        let finish: FinishTimes =
            report
                .strategies
                .iter()
                .fold(FinishTimes::default(), |mut total, (_, count)| {
                    total += count.finish;
                    total
                });
        assert!(report.times.jobs > Duration::ZERO);
        assert!(finish.total() > Duration::ZERO);
    }

    /// Returns the largest number of nodes that a search uses for a table
    /// with 20 input columns.
    fn node_limit_of_a_wide_table(max_nodes: Option<usize>) -> Option<usize> {
        let names: Vec<String> = (0..20).map(|i| format!("x{i}")).collect();
        let rows = (0..30).map(|row| (0..21).map(|i| f64::from((row * i) % 7)).collect());
        let table = table(&format!("{},y", names.join(",")), rows);
        let options = SearchOptions {
            strategy: StrategyOptions {
                max_nodes,
                ..StrategyOptions::default()
            },
            ..SearchOptions::default()
        };
        let search = Search::new(&table, Box::new(NodeCountPenalty::default()), options).unwrap();
        search.options().strategy.max_nodes
    }

    #[test]
    fn a_wide_table_increases_the_default_node_limit() {
        assert_eq!(node_limit_of_a_wide_table(None), Some(162));
    }

    #[test]
    fn a_wide_table_does_not_change_the_node_limit_of_the_caller() {
        assert_eq!(node_limit_of_a_wide_table(Some(50)), Some(50));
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
