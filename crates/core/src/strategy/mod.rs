//! The strategies: the ways to make new candidates from a member of the
//! population.

mod affine;
mod crossover;
mod dependence;
mod fit;
mod geometry;
mod hinges;
mod mutation;
mod pieces;
mod power;
mod products;
mod prune;
mod ratio;
mod redundancy;
mod regression;
mod remainders;
mod rescale;
mod reshape;
mod reuse;
mod sample;
mod scaled;
mod scan;
mod shape;
mod shapes;
mod similar;
mod site;
mod slot_products;
mod slots;
mod snap;
mod split;
mod thresholds;
mod trunk;
mod waves;

use std::fmt;
use std::str::FromStr;

use rand::RngExt;

use crate::candidate::{Candidate, Scored};
use crate::evaluate::Evaluation;
use crate::finish::FitEffort;
use crate::focus::SiteFocus;
use crate::joint_fit::FitMethod;
use crate::mutate::Variables;
use crate::objective::Objective;
use crate::rng::SearchRng;
pub(crate) use geometry::{Point, points};
pub(crate) use scan::scan;
use site::Site;
pub(crate) use thresholds::tune_all;

/// The kind of a strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StrategyKind {
    /// Fit the constants again, from the current values and from random
    /// starting values.
    Fit,
    /// Move the constants of comparisons.
    Thresholds,
    /// Remove the parts of an expression that the data does not use,
    /// replace an embedding of almost equal constants with one constant,
    /// and remove the terms of a sum with very small values.
    Prune,
    /// Remove a constant that can change with other constants without an
    /// effect on the values.
    Redundancy,
    /// Add an offset and a scale to a subexpression.
    Affine,
    /// Make an expression a piecewise function where the residual changes
    /// sign.
    Split,
    /// Make a subexpression depend on a column of the table.
    Dependence,
    /// Replace an expression with a ratio of two short sums, with the
    /// square root of such a ratio, or with a sum plus such a root. Or add
    /// a ratio or a root to the expression.
    Ratio,
    /// Replace an expression with two short polynomials that a limit or a
    /// condition joins, or add such an expression to it.
    Pieces,
    /// Fit each shape of `Shape::ALL` to the values that a part of
    /// an output must have, and replace the part with the best result.
    Shapes,
    /// Replace a nonlinear operation with a linear function of its operand
    /// that has almost the same values.
    Linearize,
    /// Replace a minimum or a maximum with a condition that has almost the
    /// same values.
    Step,
    /// Replace constants with simple fractions.
    Snap,
    /// Make one random edit.
    Mutation,
    /// Take a subexpression from another member.
    Crossover,
    /// Move a structure that occurs more than once in the outputs into a
    /// new trunk expression.
    Hoist,
    /// Replace subexpressions with similar values with one trunk
    /// expression.
    Share,
    /// Make one output a trunk expression, and write the other outputs as
    /// short sums of terms of it.
    Reuse,
    /// Add the distance between two points of the table, the norm of a
    /// point or the dot product of two points to the trunk, and use a
    /// power of it in an output. A point is a group of columns such as
    /// `x1`, `y1` and `z1`.
    Geometry,
    /// Add a slot sum to an output: a trunk expression over the stems of
    /// the table, added over the slots of each row. The strategy applies
    /// only to a table with slots.
    Slots,
    /// Add one trunk expression of the slot level, and the sum of it over
    /// the slots, with a stem as a factor, to two or more outputs. The
    /// strategy applies only to a table with slots and two or more
    /// outputs.
    SharedSlots,
    /// Add the product of two new slot sums to an output: a term that
    /// depends on two slots of a row together. The strategy applies only
    /// to a table with slots.
    SlotProducts,
    /// Move a constant factor or a constant term between a trunk
    /// expression and its uses, to remove a constant or to make large
    /// constants smaller. The strategy applies only to a member with a
    /// trunk.
    Rescale,
}

impl StrategyKind {
    /// Every kind, in a fixed order.
    pub const ALL: [StrategyKind; 23] = [
        Self::Fit,
        Self::Thresholds,
        Self::Prune,
        Self::Redundancy,
        Self::Affine,
        Self::Split,
        Self::Dependence,
        Self::Ratio,
        Self::Pieces,
        Self::Shapes,
        Self::Linearize,
        Self::Step,
        Self::Snap,
        Self::Mutation,
        Self::Crossover,
        Self::Hoist,
        Self::Share,
        Self::Reuse,
        Self::Geometry,
        Self::Slots,
        Self::SharedSlots,
        Self::SlotProducts,
        Self::Rescale,
    ];

    /// Returns the name of the kind, as the command line writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fit => "fit",
            Self::Thresholds => "thresholds",
            Self::Prune => "prune",
            Self::Redundancy => "redundancy",
            Self::Affine => "affine",
            Self::Split => "split",
            Self::Dependence => "dependence",
            Self::Ratio => "ratio",
            Self::Pieces => "pieces",
            Self::Shapes => "shapes",
            Self::Linearize => "linearize",
            Self::Step => "step",
            Self::Snap => "snap",
            Self::Mutation => "mutation",
            Self::Crossover => "crossover",
            Self::Hoist => "hoist",
            Self::Share => "share",
            Self::Reuse => "reuse",
            Self::Geometry => "geometry",
            Self::Slots => "slots",
            Self::SharedSlots => "shared-slots",
            Self::SlotProducts => "slot-products",
            Self::Rescale => "rescale",
        }
    }

    /// Returns the default weight of the kind. This is the one table of
    /// the default weights.
    fn default_weight(self) -> f64 {
        match self {
            Self::Mutation => 4.0,
            Self::Dependence => 2.0,
            Self::Fit
            | Self::Thresholds
            | Self::Prune
            | Self::Redundancy
            | Self::Affine
            | Self::Split
            | Self::Ratio
            | Self::Snap
            | Self::Crossover => 1.0,
            Self::Linearize | Self::Step => 0.3,
            // One use fits many expressions, so it costs more than one use
            // of the other strategies.
            Self::Shapes => 1.0,
            Self::Reuse => 0.5,
            // The strategy applies only to a table with points.
            Self::Geometry => 0.5,
            // The two strategies apply only to a table with slots. A slot
            // sum is the first term of a model for such a table, and with
            // the weight 1 a round of 50 jobs has only 1 to 4 jobs of the
            // two strategies.
            Self::Slots | Self::SharedSlots => 4.0,
            // The strategy applies only to a table with slots. The weight
            // is not tuned yet.
            Self::SlotProducts => 2.0,
            // With a larger weight, approximations with two pieces can fill
            // the population.
            Self::Pieces => 0.2,
            Self::Hoist | Self::Share => 0.2,
            // The strategy applies only to a member with a trunk, and it
            // needs no evaluation.
            Self::Rescale => 0.5,
        }
    }

    /// Returns the position of the kind in [`StrategyKind::ALL`]. The list
    /// has the order of the declaration of the kinds.
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for StrategyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An error from the conversion of text to a [`StrategyKind`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("`{0}` is not a strategy")]
pub struct UnknownStrategy(String);

impl FromStr for StrategyKind {
    type Err = UnknownStrategy;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.name() == text)
            .ok_or_else(|| UnknownStrategy(text.to_string()))
    }
}

/// The weight of each strategy. A member selects its strategy at random,
/// with a probability in proportion to the weight. A weight of 0 turns a
/// strategy off.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights([f64; StrategyKind::ALL.len()]);

impl Default for Weights {
    fn default() -> Self {
        Self(StrategyKind::ALL.map(StrategyKind::default_weight))
    }
}

impl Weights {
    /// Returns the weight of the kind.
    pub fn get(&self, kind: StrategyKind) -> f64 {
        self.0[kind.index()]
    }

    /// Sets the weight of the kind.
    pub fn set(&mut self, kind: StrategyKind, weight: f64) {
        self.0[kind.index()] = weight;
    }

    /// Returns true if each weight is finite and not negative, and at
    /// least one weight is positive.
    pub fn is_valid(&self) -> bool {
        self.0.iter().all(|w| w.is_finite() && *w >= 0.0) && self.0.iter().any(|w| *w > 0.0)
    }

    /// Returns the weights for a member whose residuals have a step of the
    /// size `step` (see [`Analysis::step`]).
    ///
    /// Residuals with a large step have structure that a new term can
    /// explain. Residuals with a small step are similar to noise, so
    /// simpler expressions and better constants are more useful.
    ///
    /// [`Analysis::step`]: crate::analysis::Analysis::step
    fn for_step(&self, step: f64) -> Self {
        let position = ((step - SMALL_STEP) / (LARGE_STEP - SMALL_STEP)).clamp(0.0, 1.0);
        let mut weights = self.clone();
        STEP_FACTORS.iter().for_each(|(kind, small, large)| {
            let factor = small + (large - small) * position;
            weights.set(*kind, self.get(*kind) * factor);
        });
        weights
    }

    /// Returns a random kind, with a probability in proportion to its
    /// weight. The weights must be valid.
    fn choose(&self, rng: &mut SearchRng) -> StrategyKind {
        let index = pick_index(rng, &self.0).expect("the weights are valid");
        StrategyKind::ALL[index]
    }
}

/// The sizes of a step in the residuals at which the factors of
/// [`STEP_FACTORS`] stop changing.
const SMALL_STEP: f64 = 0.1;
const LARGE_STEP: f64 = 0.35;

/// The strategies whose weight depends on the step in the residuals, with
/// the factor for a small step and the factor for a large step. A factor is
/// larger where the strategy made more of the ancestors of the solutions of
/// the test problems. The factors are near 1, because larger changes did not
/// increase the recovery.
const STEP_FACTORS: [(StrategyKind, f64, f64); 5] = [
    (StrategyKind::Ratio, 0.75, 1.25),
    (StrategyKind::Affine, 0.9, 1.15),
    (StrategyKind::Fit, 1.125, 0.875),
    (StrategyKind::Snap, 1.125, 0.875),
    (StrategyKind::Prune, 1.15, 0.8),
];

/// Returns a random index with a probability in proportion to its weight,
/// or `None` if no weight is positive. If the sum of the weights is not
/// positive, each index has the same probability.
pub(crate) fn pick_index(rng: &mut SearchRng, weights: &[f64]) -> Option<usize> {
    if weights.is_empty() {
        return None;
    }
    let total: f64 = weights.iter().map(|w| w.max(0.0)).sum();
    if !(total > 0.0 && total.is_finite()) {
        return Some(rng.random_range(0..weights.len()));
    }
    let target = rng.random::<f64>() * total;
    let index = weights
        .iter()
        .scan(0.0, |sum, w| {
            *sum += w.max(0.0);
            Some(*sum)
        })
        .position(|sum| sum > target);
    // Rounding can put the target at the sum. The last index with a
    // positive weight is then the result.
    index.or_else(|| weights.iter().rposition(|w| *w > 0.0))
}

/// Returns up to `count` items, chosen at random without replacement, with
/// a probability in proportion to `weight`.
fn pick_weighted<T>(
    rng: &mut SearchRng,
    mut items: Vec<T>,
    weight: impl Fn(&T) -> f64,
    count: usize,
) -> Vec<T> {
    let mut chosen = Vec::with_capacity(count.min(items.len()));
    while chosen.len() < count {
        let weights: Vec<f64> = items.iter().map(&weight).collect();
        match pick_index(rng, &weights) {
            Some(index) => chosen.push(items.swap_remove(index)),
            None => break,
        }
    }
    chosen
}

/// How the limit of the number of nodes of one expression changes during
/// the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeGrowth {
    /// The limit is `max_nodes` in each round.
    Constant,
    /// The limit starts at `start` and increases by 1 at each step, until
    /// it is `max_nodes`. The first step comes after `rounds` rounds. Each
    /// next step takes one round more than the step before, because the
    /// number of expressions increases quickly with the number of nodes.
    Slowing {
        /// The smallest limit in the first round. If the table has many
        /// input columns, the limit starts higher: at 1.5 times the number
        /// of nodes of a sum with one term for each column.
        start: usize,
        /// The number of rounds before the first step.
        rounds: u64,
    },
}

impl Default for NodeGrowth {
    fn default() -> Self {
        Self::Slowing {
            start: 52,
            rounds: 5,
        }
    }
}

impl NodeGrowth {
    /// Returns the limit after `round` complete rounds. It is never more
    /// than `max_nodes`. `sum_nodes` is the number of nodes of a sum with
    /// one term for each input column.
    pub(crate) fn limit(self, round: u64, sum_nodes: usize, max_nodes: usize) -> usize {
        match self {
            Self::Constant => max_nodes,
            Self::Slowing { start, rounds } => {
                let start = start.max(sum_nodes * 3 / 2);
                // The round of each step: `rounds`, then `rounds + 1` later,
                // then `rounds + 2` later.
                let steps = (rounds..).scan(0, |total, length| {
                    *total += length;
                    Some(*total)
                });
                let steps = steps
                    .take(max_nodes.saturating_sub(start))
                    .take_while(|step| *step <= round)
                    .count();
                (start + steps).min(max_nodes)
            }
        }
    }
}

/// The options of the strategies.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyOptions {
    /// The weight of each strategy.
    pub weights: Weights,
    /// The largest number of candidates that one strategy returns when a
    /// minicas function gives several proposals.
    pub proposals_per_strategy: usize,
    /// The largest number of nodes of one expression. If it is `None`, the
    /// search uses 60, or 2 times the number of nodes of a sum with one
    /// term for each input column if that is more. [`Search::options`]
    /// returns the number that the search uses.
    ///
    /// [`Search::options`]: crate::Search::options
    pub max_nodes: Option<usize>,
    /// How the limit of the number of nodes increases to `max_nodes`.
    pub node_growth: NodeGrowth,
    /// The largest number of trunk expressions of a candidate.
    pub max_trunk: usize,
    /// The probability that the post-processing of a new candidate
    /// simplifies it before the fit, and the probability that it
    /// simplifies it after the fit. The two choices are independent. The
    /// initial candidates always get both simplifications.
    pub simplify_probability: f64,
    /// The method of the fit of the constants of a new candidate.
    pub fit_method: FitMethod,
    /// How `Mutation` and `Shapes` choose the subexpression that they
    /// change.
    pub focus: SiteFocus,
    /// How a round divides its jobs between the members.
    pub allocation: JobAllocation,
    /// The smallest number of jobs of a round. A round has one job for
    /// each member. If the population has fewer members than this number,
    /// the round has this number of jobs, and a member gets several jobs.
    /// With the default of 0, the number of jobs is the number of members.
    ///
    /// A search that starts from one model has a small population at
    /// first. With a minimum, its first rounds use each thread.
    pub min_jobs: usize,
}

/// How a round divides its jobs between the members. The number of jobs
/// of a round is the number of members in each case, or
/// [`StrategyOptions::min_jobs`] if that is larger.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum JobAllocation {
    /// One job for each member.
    #[default]
    OneForEachMember,
    /// Several jobs for each elite member. A random selection of the other
    /// members gets the other jobs.
    Elite {
        /// The number of jobs of each elite member.
        jobs: usize,
        /// The exponent of the weight of a member that is not elite. The
        /// weight is `(lowest / score) ^ pressure`, where `lowest` is the
        /// lowest score of these members. With 0, each of these members
        /// has the same probability.
        pressure: f64,
    },
}

impl Default for StrategyOptions {
    fn default() -> Self {
        Self {
            weights: Weights::default(),
            proposals_per_strategy: 3,
            max_nodes: None,
            node_growth: NodeGrowth::default(),
            max_trunk: 16,
            simplify_probability: 0.35,
            fit_method: FitMethod::default(),
            focus: SiteFocus::default(),
            allocation: JobAllocation::default(),
            min_jobs: 0,
        }
    }
}

/// The smallest value of `max_nodes` that comes from the input columns.
const MIN_MAX_NODES: usize = 60;

/// Returns the largest number of nodes of one expression for a table.
/// `sum_nodes` is the number of nodes of a sum with one term for each input
/// column.
pub(crate) fn max_nodes_for(sum_nodes: usize) -> usize {
    (2 * sum_nodes).max(MIN_MAX_NODES)
}

impl StrategyOptions {
    /// Returns the largest number of nodes of one expression. The search
    /// sets `max_nodes` at its start, so the smallest default applies only
    /// to options that no search uses.
    pub(crate) fn node_limit(&self) -> usize {
        self.max_nodes.unwrap_or(MIN_MAX_NODES)
    }
}

/// The data that a strategy reads. All of it is read-only during a round.
pub(crate) struct Context<'a> {
    /// The rows that the strategies use, and their batches. See
    /// [`Evaluation::statistics`]. The residuals of each member of the
    /// population are the residuals of these rows.
    pub(crate) evaluation: &'a Evaluation,
    /// All rows of the table, for the post-processing of a new candidate.
    pub(crate) whole: &'a Evaluation,
    /// The objective of the search.
    pub(crate) objective: &'a dyn Objective,
    /// The population at the start of the round.
    pub(crate) population: &'a [Scored],
    /// The options of the strategies.
    pub(crate) options: &'a StrategyOptions,
    /// The variables that a random expression can use.
    pub(crate) variables: &'a Variables,
}

/// A new candidate from a strategy, before the post-processing.
#[derive(Debug, Clone)]
pub(crate) struct Offspring {
    /// The candidate.
    pub(crate) candidate: Candidate,
    /// The effort of the fit in the post-processing.
    pub(crate) effort: FitEffort,
}

impl Offspring {
    /// Returns offspring with the usual fit.
    fn normal(candidate: Candidate) -> Self {
        Self {
            candidate,
            effort: FitEffort::Normal,
        }
    }
}

/// Returns the new candidates of the strategy for the member, or none if
/// the strategy does not apply to the member. `Mutation` and
/// `Crossover` change a random output. `Mutation` can also change a
/// trunk expression of the slot level. `Hoist`, `Share`, `Reuse`,
/// `Geometry`, `Slots`, `SharedSlots`, `SlotProducts` and `Rescale` change the trunk. Each other
/// strategy changes a random output or a random trunk expression.
///
/// A strategy returns `None` if it does not apply. A strategy that makes one
/// candidate returns the candidate, and the candidate gets the usual fit.
pub(crate) fn propose(
    kind: StrategyKind,
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let candidate = member.candidate();
    let output = |rng: &mut SearchRng| rng.random_range(0..candidate.outputs().len());
    let site = |rng: &mut SearchRng| Site::choose(candidate, ctx.evaluation.table(), rng);
    let one = |changed: Candidate| vec![Offspring::normal(changed)];
    let many = |changed: Vec<Candidate>| changed.into_iter().map(Offspring::normal).collect();
    let proposed = match kind {
        StrategyKind::Fit => fit::propose(candidate, site(rng), ctx.whole, rng),
        StrategyKind::Thresholds => thresholds::tune(candidate, site(rng), ctx.evaluation).map(one),
        StrategyKind::Prune => prune::propose(member, site(rng), ctx, rng).map(many),
        StrategyKind::Redundancy => redundancy::propose(candidate, site(rng), ctx, rng).map(one),
        StrategyKind::Affine => affine::propose(member, site(rng), ctx, rng),
        StrategyKind::Split => split::propose(member, site(rng), ctx, rng),
        StrategyKind::Dependence => dependence::propose(candidate, site(rng), ctx, rng),
        StrategyKind::Ratio => ratio::propose(member, site(rng), ctx, rng),
        StrategyKind::Pieces => pieces::propose(member, site(rng), ctx, rng),
        StrategyKind::Shapes => shapes::propose(member, site(rng), ctx, rng),
        StrategyKind::Linearize => reshape::linearize(candidate, site(rng), ctx, rng),
        StrategyKind::Step => reshape::step(candidate, site(rng), ctx, rng),
        StrategyKind::Snap => snap::propose(candidate, site(rng), ctx).map(one),
        StrategyKind::Mutation => mutation::propose(member, output(rng), ctx, rng).map(one),
        StrategyKind::Crossover => crossover::propose(candidate, output(rng), ctx, rng).map(one),
        StrategyKind::Hoist => trunk::hoist(candidate, ctx, rng).map(one),
        StrategyKind::Share => similar::share(candidate, ctx, rng).map(one),
        StrategyKind::Reuse => reuse::propose(member, ctx, rng).map(one),
        StrategyKind::Geometry => geometry::propose(member, ctx, rng),
        StrategyKind::Slots => slots::propose(member, output(rng), ctx, rng).map(one),
        StrategyKind::SharedSlots => slots::propose_shared(member, ctx, rng).map(one),
        StrategyKind::SlotProducts => {
            slot_products::propose(member, output(rng), ctx, rng).map(one)
        }
        StrategyKind::Rescale => rescale::propose(member, ctx).map(one),
    };
    proposed.unwrap_or_default()
}

/// Selects a random strategy for the member, and returns its kind and its
/// new candidates. If the strategy does not apply to the member, the
/// function selects again from the other strategies. The list is empty if
/// no strategy with a positive weight applies.
pub(crate) fn propose_any(
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> (StrategyKind, Vec<Offspring>) {
    let mut weights = ctx
        .options
        .weights
        .for_step(member.analysis.step(ctx.evaluation));
    loop {
        let kind = weights.choose(rng);
        let proposed = propose(kind, member, ctx, rng);
        weights.set(kind, 0.0);
        if !proposed.is_empty() || !weights.is_valid() {
            return (kind, proposed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::finish::{Events, FinishOptions, Simplifications, finish};
    use crate::objective::NodeCountPenalty;
    use crate::table::Table;
    use rand::{RngExt, SeedableRng};

    /// Returns a table with the columns of `header` and the rows of
    /// `rows`. The last column is the output `y`.
    fn table(header: &str, rows: impl Iterator<Item = Vec<f64>>) -> Table {
        let text: String = std::iter::once(header.to_string())
            .chain(rows.map(|row| {
                let cells: Vec<String> = row.iter().map(f64::to_string).collect();
                cells.join(",")
            }))
            .collect::<Vec<_>>()
            .join("\n");
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv(text.as_bytes(), &options).unwrap()
    }

    /// Returns the member with the model text, scored with no
    /// post-processing.
    fn member(text: &str, evaluation: &Evaluation, objective: &dyn Objective) -> Scored {
        let candidate = Candidate::parse(text, evaluation.table()).unwrap();
        let evaluated = evaluation.evaluate(&candidate).unwrap();
        Scored::new(candidate, evaluated, objective)
    }

    /// Runs the strategy on the member with each seed in `seeds`, runs the
    /// post-processing on each result, and returns the loss of the member
    /// and the results.
    fn run(
        kind: StrategyKind,
        table: &Table,
        text: &str,
        donors: &[&str],
        seeds: std::ops::Range<u64>,
    ) -> (Scored, Vec<Scored>) {
        run_where(kind, table, text, donors, seeds, |_, _| true)
    }

    /// Runs the strategy as [`run`] does, and keeps only the candidates
    /// that change the trunk and no output.
    fn run_on_trunk(kind: StrategyKind, table: &Table, text: &str) -> (Scored, Vec<Scored>) {
        run_where(kind, table, text, &[], 0..8, |member, changed| {
            member.outputs() == changed.outputs() && member.trunk() != changed.trunk()
        })
    }

    /// Runs the strategy as [`run`] does, and keeps only the candidates for
    /// which `keep` returns true. `keep` gets the member and the new
    /// candidate before the post-processing.
    fn run_where(
        kind: StrategyKind,
        table: &Table,
        text: &str,
        donors: &[&str],
        seeds: std::ops::Range<u64>,
        keep: impl Fn(&Candidate, &Candidate) -> bool,
    ) -> (Scored, Vec<Scored>) {
        let evaluation = Evaluation::new(table);
        let objective = NodeCountPenalty::default();
        let member = member(text, &evaluation, &objective);
        let population: Vec<Scored> = donors
            .iter()
            .map(|donor| self::member(donor, &evaluation, &objective))
            .collect();
        let options = StrategyOptions::default();
        let variables = Variables::of(table);
        let ctx = Context {
            evaluation: &evaluation,
            whole: &evaluation,
            objective: &objective,
            population: &population,
            options: &options,
            variables: &variables,
        };
        let results = seeds
            .flat_map(|seed| {
                let mut rng = SearchRng::seed_from_u64(seed);
                propose(kind, &member, &ctx, &mut rng)
            })
            .filter(|o| keep(member.candidate(), &o.candidate))
            .filter_map(|o| {
                let mut events = Events::default();
                let finish_options = FinishOptions {
                    effort: o.effort,
                    simplifications: Simplifications::ALL,
                    evaluation: &evaluation,
                    objective: &objective,
                    strategy: &options,
                    polish_sample: 0,
                    screen: None,
                };
                finish(&o.candidate, &finish_options, &mut events)
            })
            .collect();
        (member, results)
    }

    /// Returns the lowest loss of the results.
    fn best_loss(results: &[Scored]) -> f64 {
        results
            .iter()
            .map(|r| r.loss().total())
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn thresholds_moves_a_wrong_step() {
        let rows = (-5..=5).map(|x| {
            let x = f64::from(x);
            vec![x, if x < 2.5 { 0.0 } else { 10.0 }]
        });
        let table = table("x,y", rows);
        let (member, results) = run(
            StrategyKind::Thresholds,
            &table,
            "y = {0 if x < 0; otherwise 10}",
            &[],
            0..1,
        );
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn redundancy_removes_a_redundant_constant() {
        let rows = (0..10).map(|x| {
            let x = f64::from(x);
            vec![x, 2.0 * x + 1.0]
        });
        let table = table("x,y", rows);
        let (member, results) = run(
            StrategyKind::Redundancy,
            &table,
            "y = 3/4 * x * (5/4) + 1/4",
            &[],
            0..1,
        );
        let fewer = results.iter().find(|r| {
            r.candidate().node_count() < member.candidate().node_count() && r.loss().total() < 1e-9
        });
        assert!(fewer.is_some(), "{results:?}");
    }

    #[test]
    fn linearize_replaces_a_square_that_is_almost_linear() {
        let rows = (0..40).map(|x| {
            let x = f64::from(x) / 10.0;
            vec![x, 3.0 * x + 1.0]
        });
        let table = table("x,y", rows);
        let (member, results) = run(
            StrategyKind::Linearize,
            &table,
            "y = 3/100 * pow(x + 50, 2) - 75",
            &[],
            0..1,
        );
        assert!(member.loss().total() > 1e-6);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn linearize_does_not_replace_a_square_that_is_not_linear() {
        let rows = (-20..20).map(|x| vec![f64::from(x), f64::from(x * x)]);
        let table = table("x,y", rows);
        let (_, results) = run(StrategyKind::Linearize, &table, "y = pow(x, 2)", &[], 0..4);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn step_replaces_a_steep_function_with_a_condition() {
        let rows = (0..60).map(|i| {
            let (a, b) = (f64::from(i % 8), f64::from((i * 5) % 11));
            vec![a, b, if a + b < 7.5 { a } else { 2.0 * b }]
        });
        let table = table("a,b,y", rows);
        let (member, results) = run(
            StrategyKind::Step,
            &table,
            "y = a + min(max(a + b - 69/10, 0), 1) * (2 * b - a)",
            &[],
            0..2,
        );
        assert!(member.loss().total() > 0.0);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn step_does_not_replace_a_maximum_that_is_not_steep() {
        let rows = (-20..20).map(|x| vec![f64::from(x), f64::from(x.max(0))]);
        let table = table("x,y", rows);
        let (_, results) = run(StrategyKind::Step, &table, "y = max(x, 0)", &[], 0..4);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn affine_scales_and_offsets_a_subexpression() {
        let rows = (0..10).map(|x| {
            let x = f64::from(x);
            vec![x, 3.0 * x + 1.0]
        });
        let table = table("x,y", rows);
        let (member, results) = run(StrategyKind::Affine, &table, "y = x", &[], 0..1);
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn split_fits_a_step_function() {
        let rows = (-10..10).map(|i| {
            let x = f64::from(i) + 0.5;
            vec![x, if x < 0.0 { -1.0 } else { 1.0 }]
        });
        let table = table("x,y", rows);
        let (member, results) = run(StrategyKind::Split, &table, "y = 0 * x", &[], 0..1);
        assert!(member.loss().total() > 0.1);
        let texts: Vec<String> = results
            .iter()
            .map(|r| format!("{} {}", r.loss().total(), r.candidate()))
            .collect();
        assert!(best_loss(&results) < 1e-6, "{texts:?}");
    }

    #[test]
    fn snap_replaces_a_constant_with_a_simple_fraction() {
        let rows = (1..10).map(|x| {
            let x = f64::from(x);
            vec![x, 3.0 * x]
        });
        let table = table("x,y", rows);
        let (member, results) = run(StrategyKind::Snap, &table, "y = 2.9999 * x", &[], 0..1);
        assert!(member.loss().total() > 0.0);
        let snapped = results
            .iter()
            .find(|r| r.candidate().to_string() == "y = 3x\n");
        assert!(
            snapped.is_some_and(|r| r.loss().total() == 0.0),
            "{results:?}"
        );
    }

    /// Returns the kind and the number of candidates from [`propose_any`]
    /// for `y = 2 * x`, where only the strategies in the list have a weight.
    fn propose_with(kinds: &[StrategyKind], seed: u64) -> (StrategyKind, usize) {
        let table = table("x,y", (0..20).map(|i| vec![f64::from(i), f64::from(i * i)]));
        let evaluation = Evaluation::new(&table);
        let objective = NodeCountPenalty::default();
        let mut weights = Weights(StrategyKind::ALL.map(|_| 0.0));
        kinds.iter().for_each(|kind| weights.set(*kind, 1.0));
        let options = StrategyOptions {
            weights,
            ..StrategyOptions::default()
        };
        let candidate = Candidate::parse("y = 2 * x", &table).unwrap();
        let evaluated = evaluation.evaluate(&candidate).unwrap();
        let member = Scored::new(candidate, evaluated, &objective);
        let ctx = Context {
            evaluation: &evaluation,
            whole: &evaluation,
            objective: &objective,
            population: std::slice::from_ref(&member),
            options: &options,
            variables: &Variables::of(&table),
        };
        let (kind, proposed) = propose_any(&member, &ctx, &mut SearchRng::seed_from_u64(seed));
        (kind, proposed.len())
    }

    #[test]
    fn a_strategy_that_does_not_apply_gives_its_turn_to_a_different_strategy() {
        // The expression has no comparison and the candidate has no trunk.
        let kinds = [
            StrategyKind::Thresholds,
            StrategyKind::Hoist,
            StrategyKind::Fit,
        ];
        (0..10).for_each(|seed| {
            let (kind, count) = propose_with(&kinds, seed);
            assert_eq!(kind, StrategyKind::Fit);
            assert!(count > 0);
        });
    }

    #[test]
    fn a_large_step_increases_the_weight_of_ratio_and_decreases_the_weight_of_fit() {
        let weights = Weights::default();
        let (small, large) = (weights.for_step(0.0), weights.for_step(1.0));
        assert!(small.get(StrategyKind::Ratio) < large.get(StrategyKind::Ratio));
        assert!(small.get(StrategyKind::Fit) > large.get(StrategyKind::Fit));
        assert_eq!(
            small.get(StrategyKind::Mutation),
            large.get(StrategyKind::Mutation)
        );
    }

    #[test]
    fn no_candidate_comes_from_strategies_that_do_not_apply() {
        let kinds = [StrategyKind::Thresholds, StrategyKind::Hoist];
        assert_eq!(propose_with(&kinds, 1).1, 0);
    }

    #[test]
    fn the_slowing_node_limit_takes_longer_for_each_step() {
        let growth = NodeGrowth::Slowing {
            start: 40,
            rounds: 5,
        };
        let limits = [0, 4, 5, 10, 11, 17, 18, 10_000].map(|round| growth.limit(round, 9, 60));
        assert_eq!(limits, [40, 40, 41, 41, 42, 42, 43, 60]);
        assert_eq!(growth.limit(100, 9, 30), 30);
    }

    #[test]
    fn the_largest_number_of_nodes_increases_with_the_columns() {
        assert_eq!(max_nodes_for(9), 60);
        assert_eq!(max_nodes_for(61), 122);
    }

    #[test]
    fn the_node_limit_starts_higher_for_a_table_with_many_columns() {
        let growth = NodeGrowth::Slowing {
            start: 32,
            rounds: 5,
        };
        assert_eq!(growth.limit(0, 9, 60), 32);
        assert_eq!(growth.limit(0, 41, 82), 61);
        assert_eq!(growth.limit(0, 41, 50), 50);
    }

    /// Asserts that the ratio strategy finds the formula `f` of `x` and `z`
    /// from a constant. The smallest values of `x` and `z` are `low`.
    fn assert_ratio_finds(low: f64, f: impl Fn(f64, f64) -> f64) {
        let rows = (0..60).map(|i| {
            let (x, z) = (f64::from(i % 10) / 4.0 + low, f64::from(i / 10) / 2.0 + low);
            vec![x, z, f(x, z)]
        });
        let table = table("x,z,y", rows);
        let (_, results) = run(StrategyKind::Ratio, &table, "y = 1", &[], 0..20);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    /// Asserts that the pieces strategy finds the formula `f` of `x` and `z`
    /// from a constant.
    fn assert_pieces_finds(f: impl Fn(f64, f64) -> f64) {
        let rows = (0..100).map(|i| {
            let x = f64::from(i * 37 % 100) / 25.0 - 1.97;
            let z = f64::from(i) / 25.0 - 1.93;
            vec![x, z, f(x, z)]
        });
        let table = table("x,z,y", rows);
        let (_, results) = run(StrategyKind::Pieces, &table, "y = 1", &[], 0..20);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn pieces_finds_a_limit_of_a_polynomial() {
        assert_pieces_finds(|x, z| (x.powi(3) - 2.0 * x + z).max(0.0) + z * z);
    }

    #[test]
    fn pieces_finds_a_condition_with_two_polynomials() {
        assert_pieces_finds(|x, z| if x < 0.41 { x * z } else { 2.0 * z - 1.0 });
    }

    #[test]
    fn pieces_finds_a_limit_with_a_column_as_a_factor() {
        assert_pieces_finds(|x, z| (x * z - 0.5).max(0.0) * x + z);
    }

    #[test]
    fn reuse_writes_an_output_as_a_ratio_of_a_different_output() {
        let options = CsvOptions {
            outputs: vec!["u".to_string(), "v".to_string()],
            ..CsvOptions::default()
        };
        let rows: String = (0..40)
            .map(|i| {
                let (a, b, c) = (
                    f64::from(i % 7) / 3.0 + 0.2,
                    f64::from(i % 5) / 2.0,
                    f64::from(i % 3),
                );
                let u = a * b + c * c;
                format!("{a},{b},{c},{u},{}\n", u / (a + 1.0))
            })
            .collect();
        let table = read_csv(format!("a,b,c,u,v\n{rows}").as_bytes(), &options).unwrap();
        let start = "u = a * b + pow(c, 2)\nv = a";
        let (member, results) = run(StrategyKind::Reuse, &table, start, &[], 0..10);
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn shapes_finds_a_part_below_a_quotient() {
        let rows = (0..100).map(|i| {
            let a = f64::from(i * 37 % 100) / 50.0 + 0.3;
            let b = f64::from(i) / 50.0 + 0.3;
            vec![a, b, a / (1.0 + (a * b).sqrt())]
        });
        let table = table("a,b,y", rows);
        let (member, results) = run(StrategyKind::Shapes, &table, "y = a / (b + 1)", &[], 0..60);
        assert!(member.loss().total() > 1e-3);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn shapes_finds_a_part_of_a_trunk_expression() {
        let rows = (0..100).map(|i| {
            let a = f64::from(i * 37 % 100) / 50.0 + 0.3;
            let b = f64::from(i) / 50.0 + 0.3;
            vec![a, b, 2.0 * a / (1.0 + (a * b).sqrt()) + 1.0]
        });
        let table = table("a,b,y", rows);
        let start = "t0 = a / (b + 1)\ny = 2 * t0 + 1";
        let (member, results) = run_where(
            StrategyKind::Shapes,
            &table,
            start,
            &[],
            0..60,
            |member, changed| {
                member.outputs() == changed.outputs() && member.trunk() != changed.trunk()
            },
        );
        assert!(member.loss().total() > 1e-3);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn shapes_finds_a_part_below_a_limit_with_inexact_constants() {
        // The output is `kind[...] * min(d, root(a / (1 + b) + c, 2)) + a`.
        // The start has a linear function in the place of the root, and
        // constants of `kind` that were fitted to this function. In the
        // rows where the limit is `d`, the data gives no value of the root.
        let mut rng = SearchRng::seed_from_u64(9);
        let lines: Vec<String> = (0..300_usize)
            .map(|i| {
                let [a, b, c, d]: [f64; 4] = [(); 4].map(|()| rng.random_range(0.2..2.0));
                // The first rows have each variant.
                let k = if i < 3 { i } else { rng.random_range(0..3) };
                let y = [1.0, 2.0, -1.0][k] * (a / (1.0 + b) + c).sqrt().min(d) + a;
                format!("{a},{b},{c},{d},{},{y}", ["P", "Q", "R"][k])
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("a,b,c,d,kind,y\n{}", lines.join("\n"));
        let table = read_csv(text.as_bytes(), &options).unwrap();
        let start = "y = kind[P: 0.987, Q: 1.99, R: -0.999] \
                     * min(d, 0.428 * c + 0.219 * a + 0.567) + a";
        let (member, results) = run(StrategyKind::Shapes, &table, start, &[], 0..60);
        assert!(member.loss().total() > 1e-3);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn shapes_finds_a_part_of_a_limit() {
        let rows = (0..100).map(|i| {
            let x = f64::from(i * 37 % 100) / 25.0 - 1.97;
            let z = f64::from(i) / 25.0 - 1.93;
            vec![x, z, (x * z - 0.5).max(0.0) * x + z]
        });
        let table = table("x,z,y", rows);
        let start = "y = x * z + z";
        let (_, results) = run(StrategyKind::Shapes, &table, start, &[], 0..60);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn reuse_writes_an_output_as_a_function_of_a_different_output() {
        let options = CsvOptions {
            outputs: vec!["u".to_string(), "v".to_string()],
            ..CsvOptions::default()
        };
        let rows: String = (0..40)
            .map(|i| {
                let (a, b) = (f64::from(i % 7) - 2.5, f64::from(i % 5) - 1.5);
                let u = (a * b).abs() + b;
                format!("{a},{b},{u},{}\n", u * a + 1.0)
            })
            .collect();
        let table = read_csv(format!("a,b,u,v\n{rows}").as_bytes(), &options).unwrap();
        let start = "u = |a * b| + b\nv = a";
        let (member, results) = run(StrategyKind::Reuse, &table, start, &[], 0..10);
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn ratio_finds_a_quotient_of_sums() {
        assert_ratio_finds(-1.3, |x, z| (x + 1.0) / (z * z + 1.0));
    }

    #[test]
    fn ratio_finds_a_root_of_a_sum() {
        assert_ratio_finds(0.5, |x, z| x.hypot(z));
    }

    #[test]
    fn ratio_finds_a_sum_of_two_ratios() {
        // `run` uses one seed for each round. Few seeds select both terms.
        let rows = (0..100).map(|i| {
            let (x, z) = (f64::from(i % 10) / 3.0 + 0.5, f64::from(i / 10) / 3.0 + 0.5);
            vec![x, z, 3.0 / (x + 1.0) + z / (z + 2.0)]
        });
        let table = table("x,z,y", rows);
        let (_, results) = run(StrategyKind::Ratio, &table, "y = 1", &[], 0..200);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn ratio_finds_a_variable_plus_a_root() {
        assert_ratio_finds(0.5, |x, z| 2.0 * x + (z * z + 3.0).sqrt());
    }

    #[test]
    fn ratio_finds_a_root_of_a_quadratic_equation() {
        assert_ratio_finds(3.0, |x, z| ((x * x - z).sqrt() - x) / 2.0);
    }

    #[test]
    fn ratio_adds_a_ratio_to_the_expression() {
        let rows = (0..60).map(|i| {
            let (x, z) = (f64::from(i % 10) / 4.0 + 0.5, f64::from(i / 10) / 2.0 + 0.5);
            vec![x, z, x * x * x * z + z / (x + 2.0)]
        });
        let table = table("x,z,y", rows);
        let start = "y = pow(x, 3) * z";
        let (_, results) = run(StrategyKind::Ratio, &table, start, &[], 0..20);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn ratio_finds_a_negative_root_of_a_quotient() {
        assert_ratio_finds(0.5, |x, z| -3.0 * (x / z).sqrt());
    }

    #[test]
    fn crossover_takes_a_part_of_another_member() {
        let rows = (0..20).map(|i| {
            let (x, z) = (f64::from(i % 5), f64::from(i / 5));
            vec![x, z, x * z + 1.0]
        });
        let table = table("x,z,y", rows);
        let (member, results) = run(
            StrategyKind::Crossover,
            &table,
            "y = x + 5/4",
            &["y = x * z"],
            0..20,
        );
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    /// Returns a table with the inputs `x` and `z` and the output `y`,
    /// calculated by `f`.
    fn table_of(f: impl Fn(f64, f64) -> f64) -> Table {
        let rows = (0..40).map(|i| {
            let (x, z) = (f64::from(i % 8) - 3.5, f64::from(i / 8) - 2.0);
            vec![x, z, f(x, z)]
        });
        table("x,z,y", rows)
    }

    /// Asserts that the strategy decreases the loss to almost zero with a
    /// change of the trunk only.
    fn assert_improves_trunk(kind: StrategyKind, table: &Table, text: &str) {
        let (member, results) = run_on_trunk(kind, table, text);
        assert!(member.loss().total() > 1e-3, "{}", member.loss().total());
        assert!(best_loss(&results) < 1e-9, "{kind}: {results:?}");
    }

    #[test]
    fn dependence_adds_a_table_that_two_category_columns_share() {
        let radius = [1.0, 2.0, 4.0];
        let rows: String = (0..36_usize)
            .map(|i| {
                let (a, b) = (i % 3, (i / 3) % 3);
                let x = (i % 5) as f64 - 2.0;
                let names = ["H", "C", "O"];
                let y = (radius[a] + radius[b]) * x;
                format!("{x},{},{},{y}\n", names[a], names[b])
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(format!("x,type1,type2,y\n{rows}").as_bytes(), &options).unwrap();
        // One embedding of one column cannot fit the data, so only the
        // shared table of both columns gives an exact result in one step.
        let (member, results) = run(StrategyKind::Dependence, &table, "y = 3 * x", &[], 0..4);
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    #[test]
    fn dependence_scales_a_subexpression_by_a_category() {
        let scales = [1.0, -2.0, 3.0];
        let table = table_of_vectors(|a, b, kind| scales[kind] * (a[0] * b[0] + a[1]));
        let (member, results) = run(
            StrategyKind::Dependence,
            &table,
            "y = ax * bx + ay",
            &[],
            0..4,
        );
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    #[test]
    fn dependence_changes_a_trunk_expression() {
        let table = table_of(|x, z| (x + z + 5.0).powi(2));
        assert_improves_trunk(
            StrategyKind::Dependence,
            &table,
            "t0 = x + 5\ny = pow(t0, 2)",
        );
    }

    #[test]
    fn affine_changes_a_trunk_expression() {
        let table = table_of(|x, _| (x + 6.0).powi(2));
        assert_improves_trunk(StrategyKind::Affine, &table, "t0 = x\ny = pow(t0, 2)");
    }

    #[test]
    fn split_changes_a_trunk_expression() {
        let table = table_of(|x, z| if x < 0.0 { z - 3.0 } else { z + 3.0 });
        assert_improves_trunk(StrategyKind::Split, &table, "t0 = 0 * x\ny = 3 * t0 + z");
    }

    #[test]
    fn thresholds_changes_a_trunk_expression() {
        let table = table_of(|x, z| if x < 2.0 { z } else { z + 20.0 });
        assert_improves_trunk(
            StrategyKind::Thresholds,
            &table,
            "t0 = {0 if x < 0; otherwise 10}\ny = 2 * t0 + z",
        );
    }

    #[test]
    fn fit_perturbs_a_trunk_expression() {
        let table = table_of(|x, z| (3.0 * x + 1.0) * z);
        assert_improves_trunk(StrategyKind::Fit, &table, "t0 = 2 * x + 2\ny = t0 * z");
    }

    #[test]
    fn snap_changes_a_trunk_expression() {
        let table = table_of(|x, z| 3.0 * x * z);
        let (_, results) = run_on_trunk(StrategyKind::Snap, &table, "t0 = 2.9999 * x\ny = t0 * z");
        assert!(
            results
                .iter()
                .any(|r| r.candidate().trunk()[0].to_string() == "3x"),
            "{results:?}"
        );
    }

    #[test]
    fn prune_and_redundancy_make_a_trunk_expression_smaller() {
        let table = table_of(|x, z| (2.0 * x + 1.0) * z);
        [
            (StrategyKind::Prune, "t0 = max(2 * x + 1, -100)\ny = t0 * z"),
            (
                StrategyKind::Redundancy,
                "t0 = 3/4 * x * (8/3) + 1\ny = t0 * z",
            ),
        ]
        .into_iter()
        .for_each(|(kind, text)| {
            let (member, results) = run_on_trunk(kind, &table, text);
            assert!(
                results.iter().any(|r| {
                    r.candidate().node_count() < member.candidate().node_count()
                        && r.loss().total() < 1e-9
                }),
                "{kind}: {results:?}"
            );
        });
    }

    #[test]
    fn fit_finds_constants_from_a_different_start() {
        // The fit must change the sign of the constant.
        let rows = (0..40).map(|i| {
            let x = f64::from(i) / 10.0;
            vec![x, (x - 3.0).powi(2)]
        });
        let table = table("x,y", rows);
        let (member, results) = run(StrategyKind::Fit, &table, "y = pow(x + 3, 2)", &[], 0..20);
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn fit_does_not_apply_to_an_expression_with_no_constant() {
        let table = table_of(|x, z| x * z);
        let (_, results) = run(StrategyKind::Fit, &table, "y = x * z", &[], 0..4);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn prune_removes_a_part_of_an_output_that_the_data_does_not_use() {
        let table = table_of(|x, _| 2.0 * x + 1.0);
        let (member, results) = run(
            StrategyKind::Prune,
            &table,
            "y = max(2 * x + 1, -100)",
            &[],
            0..1,
        );
        let smaller = results.iter().any(|r| {
            r.candidate().node_count() < member.candidate().node_count() && r.loss().total() < 1e-9
        });
        assert!(smaller, "{results:?}");
    }

    #[test]
    fn prune_does_not_apply_when_the_data_uses_each_part() {
        let table = table_of(|x, _| x.max(0.0));
        let (_, results) = run(StrategyKind::Prune, &table, "y = max(x, 0)", &[], 0..4);
        assert!(results.is_empty(), "{results:?}");
    }

    /// Returns true if an expression of the candidate has an embedding.
    fn has_embedding(candidate: &Candidate) -> bool {
        candidate
            .outputs()
            .iter()
            .chain(candidate.trunk())
            .any(|node| node.iter().any(|n| n.as_embed().is_some()))
    }

    #[test]
    fn prune_replaces_an_embedding_of_almost_equal_constants_with_a_constant() {
        // The correct factor is 200 for each variant.
        let table = table_of_vectors(|a, b, _| 200.0 * a[0] + b[0]);
        let (member, results) = run(
            StrategyKind::Prune,
            &table,
            "y = kind[A: 201, B: 199, C: 200] * ax + bx",
            &[],
            0..1,
        );
        assert!(has_embedding(member.candidate()));
        assert!(
            results
                .iter()
                .any(|r| !has_embedding(r.candidate()) && r.loss().total() < 1e-9),
            "{results:?}"
        );
    }

    #[test]
    fn prune_removes_a_term_with_very_small_values() {
        let table = table_of_vectors(|a, b, _| 2.0 * a[0] + b[0] + 30.0);
        let text = "y = 2 * ax + bx + 30 + 1/10000000 * (ay * by)";
        let (member, results) = run(StrategyKind::Prune, &table, text, &[], 0..1);
        assert!(
            results.iter().any(|r| {
                r.candidate().node_count() + 6 <= member.candidate().node_count()
                    && r.loss().total() < 1e-9
            }),
            "{results:?}"
        );
    }

    #[test]
    fn prune_keeps_a_term_with_small_values_that_the_data_needs() {
        // The term is small next to the offset, but it is the only part
        // that changes.
        let table = table_of_vectors(|a, _, _| 10000.0 + a[0]);
        let text = "y = 10000 + ax";
        let (member, results) = run(StrategyKind::Prune, &table, text, &[], 0..1);
        // One result has no term with `ax`, and its loss is 1.
        assert!(!results.is_empty());
        assert!(
            results.iter().all(|r| r.score() > member.score()),
            "{results:?}"
        );
    }

    #[test]
    fn prune_replaces_an_embedding_of_embeddings_of_almost_equal_constants() {
        let names = ["H", "C", "O"];
        let rows: String = (0..36_usize)
            .map(|i| {
                let x = (i % 5) as f64 - 2.0;
                format!(
                    "{x},{},{},{}\n",
                    names[i % 3],
                    names[(i / 3) % 3],
                    200.0 * x
                )
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(format!("x,type1,type2,y\n{rows}").as_bytes(), &options).unwrap();
        let text = "y = type1[H: type2[H: 201, C: 199, O: 200], \
                    C: type2[H: 198, C: 202, O: 200], O: 203] * x";
        let (member, results) = run(StrategyKind::Prune, &table, text, &[], 0..1);
        assert!(has_embedding(member.candidate()));
        assert!(
            results
                .iter()
                .any(|r| !has_embedding(r.candidate()) && r.loss().total() < 1e-9),
            "{results:?}"
        );
    }

    #[test]
    fn prune_keeps_an_embedding_of_different_constants() {
        let table = table_of_vectors(|a, b, kind| [1.0, 2.0, 3.0][kind] * a[0] + b[0]);
        let (_, results) = run(
            StrategyKind::Prune,
            &table,
            "y = kind[A: 1, B: 2, C: 3] * ax + bx",
            &[],
            0..2,
        );
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn rescale_moves_a_large_scale_out_of_a_trunk_expression() {
        let table = table_of(|x, z| (3.0 * x + 1.0) * z);
        [
            // The trunk expression has the large constants.
            "t0 = 300000 * x + 100000\ny = 1/100000 * (t0 * z)",
            "t0 = max(300000 * x, -5000000) + 100000\ny = 1/100000 * (t0 * z)",
            // The use has the large constant.
            "t0 = 3/100000 * x + 1/100000\ny = 100000 * (t0 * z)",
        ]
        .into_iter()
        .for_each(|text| {
            let (member, results) = run(StrategyKind::Rescale, &table, text, &[], 0..1);
            assert!(member.candidate().large_constant_decades(1e4) > 0.0);
            assert!(
                results.iter().any(|r| {
                    r.candidate().large_constant_decades(1e4) == 0.0
                        && r.loss().total() < 1e-9
                        && r.score() < member.score()
                }),
                "{text}: {results:?}"
            );
        });
    }

    #[test]
    fn rescale_moves_a_constant_term_of_a_trunk_expression_to_its_use() {
        let table = table_of(|x, z| (3.0 * x + 1.0) * z);
        let text = "t0 = 3 * x + 51\ny = (t0 - 50) * z";
        let (member, results) = run(StrategyKind::Rescale, &table, text, &[], 0..1);
        assert!(
            results.iter().any(|r| {
                r.candidate().node_count() < member.candidate().node_count()
                    && r.loss().total() < 1e-9
            }),
            "{results:?}"
        );
    }

    #[test]
    fn rescale_moves_a_constant_term_of_a_slot_sum_one_time_for_each_slot() {
        // Each row has 3 slots, so the term 5 adds 15 to the output.
        let table = crate::table::slot_table(40);
        let text = "t0 = el[B: 3, A: 2] * (r - 1) * u + 5\ny = t0 + 1/2 * x - 15";
        let (member, results) = run(StrategyKind::Rescale, &table, text, &[], 0..1);
        assert!(member.loss().total() < 1e-9, "{}", member.loss().total());
        assert!(
            results.iter().any(|r| {
                r.candidate().node_count() < member.candidate().node_count()
                    && r.loss().total() < 1e-9
            }),
            "{results:?}"
        );
    }

    #[test]
    fn rescale_removes_a_factor_that_a_trunk_expression_and_its_uses_share() {
        let table = table_of(|x, z| (8.0 * z + 20.0) * (x + 2.0 * z));
        [
            // The two uses have different factors.
            "t0 = 4 * x + 8 * z\ny = 2 * (t0 * z) + 5 * t0",
            "t0 = (x + 2 * z) * 4\ny = 2 * (t0 * z) + 5 * t0",
        ]
        .into_iter()
        .for_each(|text| {
            let (member, results) = run(StrategyKind::Rescale, &table, text, &[], 0..1);
            assert!(member.loss().total() < 1e-9, "{}", member.loss().total());
            assert!(
                results.iter().any(|r| {
                    r.candidate().node_count() < member.candidate().node_count()
                        && r.loss().total() < 1e-9
                }),
                "{text}: {results:?}"
            );
        });
    }

    #[test]
    fn rescale_moves_a_constant_term_of_a_piecewise_trunk_expression() {
        let table = table_of(|x, z| if x < 1.0 { 3.0 * x + 1.0 } else { 2.0 * x } * z);
        let text = "t0 = {3 * x + 51 if x < 1; otherwise 2 * x + 50}\ny = (t0 - 50) * z";
        let (member, results) = run(StrategyKind::Rescale, &table, text, &[], 0..1);
        assert!(member.loss().total() < 1e-9, "{}", member.loss().total());
        assert!(
            results.iter().any(|r| {
                r.candidate().node_count() + 4 <= member.candidate().node_count()
                    && r.loss().total() < 1e-9
            }),
            "{results:?}"
        );
    }

    #[test]
    fn rescale_changes_each_trunk_expression_in_one_use() {
        let table = table_of(|x, z| (3.0 * x + 1.0) * z + x);
        let text = "t0 = 3 * x + 51\nt1 = x + 70\ny = (t0 - 50) * z + t1 - 70";
        let (_, results) = run(StrategyKind::Rescale, &table, text, &[], 0..1);
        assert!(
            results.iter().any(|r| {
                r.candidate().trunk().iter().all(|node| {
                    node.iter().all(|n| {
                        n.as_const()
                            .is_none_or(|c| c.value().to_f64().is_some_and(|v| v.abs() < 10.0))
                    })
                }) && r.loss().total() < 1e-9
            }),
            "{results:?}"
        );
    }

    #[test]
    fn rescale_does_not_apply_with_no_large_constant_and_no_constant_term() {
        let table = table_of(|x, z| (3.0 * x + 1.0) * z);
        let text = "t0 = 3 * x + 1\ny = t0 * z";
        let (_, results) = run(StrategyKind::Rescale, &table, text, &[], 0..4);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn dependence_makes_an_output_depend_on_a_column() {
        let table = table_of(|x, z| (x + z + 5.0).powi(2));
        let (member, results) = run(
            StrategyKind::Dependence,
            &table,
            "y = pow(x + 5, 2)",
            &[],
            0..4,
        );
        assert!(member.loss().total() > 1e-3);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    /// Returns a table with the inputs `x` and `z` and the outputs `u` and
    /// `v`.
    fn two_outputs() -> Table {
        let options = CsvOptions {
            outputs: vec!["u".to_string(), "v".to_string()],
            ..CsvOptions::default()
        };
        let rows: String = (0..20)
            .map(|i| {
                let (x, z) = (f64::from(i % 5), f64::from(i / 5));
                format!("{x},{z},{},{}\n", x + z, x * z)
            })
            .collect();
        read_csv(format!("x,z,u,v\n{rows}").as_bytes(), &options).unwrap()
    }

    /// Returns the candidates of the strategy for the candidate `text` for
    /// each seed in `seeds`, before the post-processing. The population
    /// contains the candidates in `donors`.
    fn proposals(
        kind: StrategyKind,
        table: &Table,
        text: &str,
        donors: &[&str],
        options: &StrategyOptions,
        seeds: std::ops::Range<u64>,
    ) -> Vec<Candidate> {
        let evaluation = Evaluation::new(table);
        let objective = NodeCountPenalty::default();
        let member = member(text, &evaluation, &objective);
        let population: Vec<Scored> = donors
            .iter()
            .map(|donor| self::member(donor, &evaluation, &objective))
            .collect();
        let ctx = Context {
            evaluation: &evaluation,
            whole: &evaluation,
            objective: &objective,
            population: &population,
            options,
            variables: &Variables::of(table),
        };
        seeds
            .flat_map(|seed| propose(kind, &member, &ctx, &mut SearchRng::seed_from_u64(seed)))
            .map(|o| o.candidate)
            .collect()
    }

    #[test]
    fn mutation_changes_one_output_and_keeps_the_node_limit() {
        let table = two_outputs();
        let text = "u = x + z\nv = x * z";
        let member = Candidate::parse(text, &table).unwrap();
        let options = StrategyOptions {
            max_nodes: Some(8),
            ..StrategyOptions::default()
        };
        let results = proposals(StrategyKind::Mutation, &table, text, &[], &options, 0..40);
        assert!(!results.is_empty());
        results.iter().for_each(|r| {
            let changed = r
                .outputs()
                .iter()
                .zip(member.outputs())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(changed, 1, "{r}");
            assert_eq!(r.trunk(), member.trunk(), "{r}");
            assert!(
                r.outputs()
                    .iter()
                    .all(|o| minicas::core::ast::NodeIndex::new(o).node_count() <= 8),
                "{r}"
            );
        });
    }

    #[test]
    fn mutation_edits_a_trunk_expression_of_the_row_level() {
        let table = table_of(|x, z| x * z);
        let text = "t0 = x + z\ny = 2 * t0";
        let member = Candidate::parse(text, &table).unwrap();
        let options = StrategyOptions::default();
        let results = proposals(StrategyKind::Mutation, &table, text, &[], &options, 0..40);
        let on_trunk: Vec<&Candidate> = results
            .iter()
            .filter(|r| r.trunk() != member.trunk())
            .collect();
        assert!(!on_trunk.is_empty());
        on_trunk.iter().for_each(|r| {
            assert_eq!(r.outputs(), member.outputs(), "{r}");
            // An expression of the row level uses no trunk expression.
            assert!(!crate::expr::uses_variable(&r.trunk()[0], "t0"), "{r}");
            assert!(Candidate::parse(&r.to_string(), &table).is_ok(), "{r}");
        });
        // The other results change the output only.
        assert!(results.iter().any(|r| r.outputs() != member.outputs()));
    }

    #[test]
    fn crossover_takes_a_part_of_a_trunk_expression_of_another_member() {
        let table = table_of(|x, z| x * z);
        let (member, results) = run_where(
            StrategyKind::Crossover,
            &table,
            "t0 = x + 5/4\ny = t0",
            &["t0 = x * z\ny = t0 + 1"],
            0..40,
            |before, after| before.trunk() != after.trunk() && before.outputs() == after.outputs(),
        );
        assert!(member.loss().total() > 0.1);
        assert!(best_loss(&results) < 1e-9, "{}", best_loss(&results));
    }

    #[test]
    fn crossover_does_not_take_a_part_that_uses_a_missing_trunk_expression() {
        // The only part of the donor output is `t0`.
        let table = table_of(|x, z| x * z);
        let options = StrategyOptions::default();
        let donors = ["t0 = x * z\ny = t0"];
        let results = proposals(
            StrategyKind::Crossover,
            &table,
            "y = x + 5/4",
            &donors,
            &options,
            0..20,
        );
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn snap_does_not_replace_a_constant_that_the_data_needs() {
        let rows = (1..10).map(|x| {
            let x = f64::from(x);
            vec![x, std::f64::consts::E * x]
        });
        let table = table("x,y", rows);
        let text = format!("y = {} * x", std::f64::consts::E);
        let (_, results) = run(StrategyKind::Snap, &table, &text, &[], 0..1);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn each_strategy_gives_the_same_candidates_for_the_same_seed() {
        let table = two_outputs();
        let text = "t0 = x + 1/2\nu = t0 + z\nv = 3/2 * x * z";
        let options = StrategyOptions::default();
        StrategyKind::ALL.into_iter().for_each(|kind| {
            let first = proposals(kind, &table, text, &[text], &options, 0..3);
            let second = proposals(kind, &table, text, &[text], &options, 0..3);
            assert_eq!(first, second, "{kind}");
        });
    }

    /// Returns a table with two points `(x1, y1, z1)` and `(x2, y2, z2)`, a
    /// category `kind` and the output `f(r, kind)`, where `r` is the
    /// distance between the points.
    fn table_of_distance(f: impl Fn(f64, usize) -> f64) -> Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let rows: String = (0..60)
            .map(|i| {
                let a = [i % 5, i % 7, i % 3].map(|v| f64::from(v) / 2.0);
                let b = [i % 4, i % 6, 3].map(|v| f64::from(v) + 1.5);
                let r = a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| (b - a).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let kind = (i % 3) as usize;
                let [x1, y1, z1] = a;
                let [x2, y2, z2] = b;
                let name = ["A", "B", "C"][kind];
                format!("{x1},{y1},{z1},{x2},{y2},{z2},{name},{}\n", f(r, kind))
            })
            .collect();
        read_csv(
            format!("x1,y1,z1,x2,y2,z2,kind,y\n{rows}").as_bytes(),
            &options,
        )
        .unwrap()
    }

    #[test]
    fn geometry_divides_an_output_by_the_distance_between_two_points() {
        let charges = [2.0, -1.0, 3.0];
        let table = table_of_distance(|r, kind| charges[kind] / r);
        let (member, results) = run(
            StrategyKind::Geometry,
            &table,
            "y = kind[A: 1, B: -1/2, C: 3/2]",
            &[],
            0..1,
        );
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    #[test]
    fn geometry_adds_a_power_of_the_distance_as_a_term() {
        let table = table_of_distance(|r, kind| f64::from(kind as u8) + 5000.0 / r.powi(6));
        let (member, results) = run(
            StrategyKind::Geometry,
            &table,
            "y = kind[A: 0, B: 1, C: 2]",
            &[],
            0..1,
        );
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    /// Returns a table with two points `(ax, ay)` and `(bx, by)`, a
    /// category `kind` and the output `f(a, b, kind)`.
    fn table_of_vectors(f: impl Fn([f64; 2], [f64; 2], usize) -> f64) -> Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let rows: String = (0..60)
            .map(|i| {
                let a = [f64::from(i % 5) - 1.5, f64::from(i % 7) - 2.5];
                let b = [f64::from(i % 4) - 1.5, f64::from(i % 3) + 0.5];
                let kind = (i % 3) as usize;
                let name = ["A", "B", "C"][kind];
                format!(
                    "{},{},{},{},{name},{}\n",
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    f(a, b, kind)
                )
            })
            .collect();
        read_csv(format!("ax,ay,bx,by,kind,y\n{rows}").as_bytes(), &options).unwrap()
    }

    #[test]
    fn geometry_multiplies_an_output_by_the_norm_of_a_point() {
        let scales = [1.0, 2.0, 3.0];
        let table = table_of_vectors(|a, _, kind| scales[kind] * a[0].hypot(a[1]));
        let (member, results) = run(
            StrategyKind::Geometry,
            &table,
            "y = kind[A: 1, B: 2, C: 3]",
            &[],
            0..1,
        );
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    #[test]
    fn geometry_adds_the_dot_product_of_two_points() {
        let table = table_of_vectors(|a, b, _| 2.0 * (a[0] * b[0] + a[1] * b[1]) + 1.0);
        let (member, results) = run(StrategyKind::Geometry, &table, "y = 1", &[], 0..1);
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    #[test]
    fn geometry_adds_a_quadratic_in_a_shared_power_of_the_distance() {
        // A Lennard-Jones potential: `a * u + b * u^2` with `u = pow(c / r, 6)`.
        let table = table_of_distance(|r, _| 0.4 * ((3.5 / r).powi(12) - (3.5 / r).powi(6)));
        let (member, results) = run(StrategyKind::Geometry, &table, "y = 1/4", &[], 0..1);
        assert!(member.loss().total() > 1e-2);
        assert!(best_loss(&results) < 1e-9, "{results:?}");
    }

    #[test]
    fn geometry_does_not_apply_to_a_table_with_no_points() {
        let table = table_of(|x, z| x * z);
        let (_, results) = run(StrategyKind::Geometry, &table, "y = x", &[], 0..4);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn zero_weight_is_never_chosen() {
        let mut weights = Weights::default();
        weights.set(StrategyKind::Mutation, 0.0);
        let mut rng = SearchRng::seed_from_u64(0);
        (0..1000).for_each(|_| assert_ne!(weights.choose(&mut rng), StrategyKind::Mutation));
    }

    #[test]
    fn the_index_of_a_kind_is_its_position_in_the_list_of_all_kinds() {
        StrategyKind::ALL
            .iter()
            .enumerate()
            .for_each(|(position, kind)| assert_eq!(kind.index(), position));
    }

    #[test]
    fn kind_names_round_trip() {
        StrategyKind::ALL
            .iter()
            .for_each(|kind| assert_eq!(kind.name().parse::<StrategyKind>(), Ok(*kind)));
    }

    #[test]
    fn pick_weighted_returns_distinct_items() {
        let mut rng = SearchRng::seed_from_u64(0);
        let chosen = pick_weighted(&mut rng, vec![1, 2, 3, 4], |x| f64::from(*x), 3);
        assert_eq!(chosen.len(), 3);
        assert!(chosen.iter().all(|x| (1..=4).contains(x)));
        assert!(
            chosen
                .iter()
                .enumerate()
                .all(|(i, x)| !chosen[..i].contains(x))
        );
    }

    #[test]
    fn dependence_changes_an_expression_that_two_slot_sums_share() {
        // The true shared expression is `el[A: 2, B: 3] * (r - 1)`.
        let table = crate::table::shared_slot_table(120);
        let start = "t0 = 2 * (r - 1)\nt1 = t0 * ux\nt2 = t0 * uy\nfa = t1\nfb = t2";
        let (member, results) = run_on_trunk(StrategyKind::Dependence, &table, start);
        let best = results
            .iter()
            .map(|result| result.loss().total())
            .fold(f64::INFINITY, f64::min);
        assert!(
            best < 0.2 * member.loss().total(),
            "the best loss is {best} of {}",
            member.loss().total()
        );
    }

    #[test]
    fn each_strategy_runs_on_a_candidate_with_a_shared_slot_expression() {
        let table = crate::table::shared_slot_table(60);
        let start = "t0 = {2 * (r - 1) if r < 3/2; otherwise 3 * r - 5/2} + 1/7\n\
                     t1 = t0 * ux + 1/5\nt2 = t0 * uy\nfa = t1 + t0 / 9\nfb = t2 + 1/3";
        let changed: usize = StrategyKind::ALL
            .into_iter()
            .map(|kind| {
                let (member, results) = run_where(kind, &table, start, &[start], 0..6, |m, c| {
                    m.outputs() == c.outputs() && m.trunk() != c.trunk()
                });
                results
                    .iter()
                    .filter(|result| result.loss().total() < member.loss().total())
                    .count()
            })
            .sum();
        assert!(changed > 0);
    }
}
