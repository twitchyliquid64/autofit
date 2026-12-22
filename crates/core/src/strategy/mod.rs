//! The strategies: the ways to make new candidates from a member of the
//! population.

mod dependence;
mod fit;
mod mutation;
mod prune;

use std::fmt;
use std::str::FromStr;

use rand::RngExt;

use crate::candidate::{Candidate, Scored};
use crate::evaluate::Evaluation;
use crate::finish::FitEffort;
use crate::mutate::Variables;
use crate::objective::Objective;
use crate::rng::SearchRng;

/// The kind of a strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StrategyKind {
    /// Fit the constants again, from the current values and from random
    /// starting values.
    Fit,
    /// Remove the parts of an expression that the data does not use.
    Prune,
    /// Make a subexpression depend on a column of the table.
    Dependence,
    /// Make one random edit.
    Mutation,
}

impl StrategyKind {
    /// Every kind, in a fixed order.
    pub const ALL: [StrategyKind; 4] = [Self::Fit, Self::Prune, Self::Dependence, Self::Mutation];

    /// Returns the name of the kind, as the command line writes it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fit => "fit",
            Self::Prune => "prune",
            Self::Dependence => "dependence",
            Self::Mutation => "mutation",
        }
    }

    /// Returns the default weight of the kind.
    fn default_weight(self) -> f64 {
        match self {
            Self::Mutation => 3.0,
            Self::Dependence => 2.0,
            Self::Fit | Self::Prune => 1.0,
        }
    }

    /// Returns the position of the kind in [`StrategyKind::ALL`].
    fn position(self) -> usize {
        Self::ALL
            .iter()
            .position(|kind| *kind == self)
            .expect("each kind is in the list of all kinds")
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
        self.0[kind.position()]
    }

    /// Sets the weight of the kind.
    pub fn set(&mut self, kind: StrategyKind, weight: f64) {
        self.0[kind.position()] = weight;
    }

    /// Returns true if each weight is finite and not negative, and at
    /// least one weight is positive.
    pub fn is_valid(&self) -> bool {
        self.0.iter().all(|w| w.is_finite() && *w >= 0.0) && self.0.iter().any(|w| *w > 0.0)
    }

    /// Returns a random kind, with a probability in proportion to its
    /// weight. The weights must be valid.
    fn choose(&self, rng: &mut SearchRng) -> StrategyKind {
        let index = pick_index(rng, &self.0).expect("the weights are valid");
        StrategyKind::ALL[index]
    }
}

/// Returns a random index with a probability in proportion to its weight,
/// or `None` if no weight is positive. If the sum of the weights is not
/// positive, each index has the same probability.
fn pick_index(rng: &mut SearchRng, weights: &[f64]) -> Option<usize> {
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

/// The options of the strategies.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyOptions {
    /// The weight of each strategy.
    pub weights: Weights,
    /// The largest number of candidates that one strategy returns when a
    /// minicas function gives several proposals.
    pub proposals_per_strategy: usize,
    /// The largest number of nodes of one expression.
    pub max_nodes: usize,
}

impl Default for StrategyOptions {
    fn default() -> Self {
        Self {
            weights: Weights::default(),
            proposals_per_strategy: 3,
            max_nodes: 60,
        }
    }
}

/// The data that a strategy reads. All of it is read-only during a round.
pub(crate) struct Context<'a> {
    /// The table and its batches.
    pub(crate) evaluation: &'a Evaluation,
    /// The objective of the search.
    pub(crate) objective: &'a dyn Objective,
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
/// the strategy does not apply to the member. A strategy changes one
/// output, which it selects at random.
pub(crate) fn propose(
    kind: StrategyKind,
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let candidate = member.candidate();
    let output = rng.random_range(0..candidate.outputs().len());
    match kind {
        StrategyKind::Fit => fit::propose(candidate, output, rng),
        StrategyKind::Prune => prune::propose(candidate, output, ctx),
        StrategyKind::Dependence => dependence::propose(candidate, output, ctx, rng),
        StrategyKind::Mutation => mutation::propose(candidate, output, ctx, rng),
    }
}

/// Returns a random strategy for one job.
pub(crate) fn choose(options: &StrategyOptions, rng: &mut SearchRng) -> StrategyKind {
    options.weights.choose(rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn zero_weight_is_never_chosen() {
        let mut weights = Weights::default();
        weights.set(StrategyKind::Mutation, 0.0);
        let mut rng = SearchRng::seed_from_u64(0);
        (0..1000).for_each(|_| assert_ne!(weights.choose(&mut rng), StrategyKind::Mutation));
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
}
