//! The `Pieces` strategy: fit two short polynomials to two sets of rows, and
//! join them with a limit or with a condition.
//!
//! A limit gives `q + max(d, 0)` or `q + min(d, 0)`. A condition gives
//! `q + {d if v < a; otherwise 0}`. In each form, `q` applies to all rows
//! and `d` applies to one set of rows. If the sets are known, the
//! constants of `q` and `d` come from one linear regression.
//!
//! A random edit rarely finds such an expression. A limit has a use only if
//! its operand is almost correct, and a smooth polynomial has a lower loss
//! than a limit with a wrong operand.

use minicas::core::ast::{Binary, Node, Piecewise};
use rand::RngExt;
use rand::seq::SliceRandom;

use super::ratio::without_a_term;
use super::regression::{Feature, Regression, Term, Use, all_values};
use super::similar::sampled_rows;
use super::{Context, Offspring, Site};
use crate::candidate::Scored;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The largest number of columns that the polynomials of one proposal use.
const MAX_COLUMNS: usize = 3;

/// The number of random first sets of rows for a limit.
const STARTS: usize = 6;

/// The largest number of times that the fit of a limit changes the sets.
const MAX_STEPS: usize = 20;

/// The number of positions to try for a condition on one column.
const POSITIONS: usize = 15;

/// The increases of the loss for which the strategy removes a term. The loss
/// is a part of the variance of the targets. Each value gives one proposal.
const REMOVE_LIMITS: [f64; 2] = [3e-3, 1e-4];

/// How an expression joins the two polynomials.
#[derive(Debug, Clone)]
enum Join {
    /// The larger value of the two polynomials.
    Max,
    /// The smaller value of the two polynomials.
    Min,
    /// The first polynomial where the variable is less than the constant.
    Condition { variable: Node, at: f64 },
}

/// The two sets of rows: true for a row of the first set.
type Sides = Vec<bool>;

/// The rows and the terms of one proposal.
struct Data {
    /// The names and the values of the columns.
    columns: Vec<(String, Vec<f64>)>,
    terms: Vec<Term>,
    targets: Vec<f64>,
}

/// Returns the terms 1, each `x`, `x^2` and `x^3`, and each `x * z`.
fn polynomial_terms(columns: &[(String, Vec<f64>)], rows: usize) -> Vec<Term> {
    let powers = columns.iter().flat_map(|(name, x)| {
        (1..=3).map(move |exponent| Term {
            node: match exponent {
                1 => Node::var(name.as_str()),
                _ => Binary::pow(Node::var(name.as_str()), Node::constant(exponent)).into(),
            },
            values: x.iter().map(|v| v.powi(exponent)).collect(),
        })
    });
    let products = columns.iter().enumerate().flat_map(|(i, (name, x))| {
        columns.iter().skip(i + 1).map(move |(other, z)| Term {
            node: Binary::mul(Node::var(name.as_str()), Node::var(other.as_str())).into(),
            values: x.iter().zip(z).map(|(a, b)| a * b).collect(),
        })
    });
    std::iter::once(Term::one(rows))
        .chain(powers)
        .chain(products)
        .filter(|term| term.values.iter().all(|v| v.is_finite()))
        .collect()
}

impl Data {
    /// Returns the value of the polynomial with the least squares fit to the
    /// rows of one set, for each row. Returns `None` if the set has too few
    /// rows.
    fn fit_side(&self, sides: &[bool], side: bool) -> Option<Vec<f64>> {
        let rows = || sides.iter().map(|s| *s == side);
        if rows().filter(|used| *used).count() < self.terms.len() + 2 {
            return None;
        }
        let select: Vec<f64> = rows().map(|used| if used { 1.0 } else { 0.0 }).collect();
        // The regression has only the terms that are not zero in the set.
        let (terms, features): (Vec<&Term>, Vec<Feature>) = self
            .terms
            .iter()
            .filter_map(|term| Some((term, Feature::new(term, Use::Multiplied, &select)?)))
            .unzip();
        let norms: Vec<f64> = features.iter().map(Feature::norm).collect();
        let all: Vec<usize> = (0..features.len()).collect();
        let (solution, _) = Regression::new(features, &self.targets).solve(&all)?;
        Some(
            (0..sides.len())
                .map(|row| {
                    terms
                        .iter()
                        .zip(&solution)
                        .zip(&norms)
                        .map(|((t, c), n)| c / n * t.values[row])
                        .sum()
                })
                .collect(),
        )
    }

    /// Returns the values of the two polynomials for each row, and the sum
    /// of the squared errors if each row uses the polynomial of its set.
    fn fit_sides(&self, sides: &[bool]) -> Option<(Vec<f64>, Vec<f64>, f64)> {
        let first = self.fit_side(sides, true)?;
        let second = self.fit_side(sides, false)?;
        let error = sides
            .iter()
            .zip(first.iter().zip(&second))
            .zip(&self.targets)
            .map(|((side, (p, q)), y)| (y - if *side { p } else { q }).powi(2))
            .sum();
        Some((first, second, error))
    }

    /// Returns the sets of a random condition on a random column.
    fn random_sides(&self, rng: &mut SearchRng) -> Sides {
        let (_, x) = &self.columns[rng.random_range(0..self.columns.len())];
        let at = x[rng.random_range(0..x.len())];
        x.iter().map(|v| *v < at).collect()
    }

    /// Returns the sets of rows for the larger or the smaller value of two
    /// polynomials.
    ///
    /// The function fits a polynomial to each set, then moves each row to
    /// the set of the polynomial that the join selects for the row. It
    /// repeats this until no row moves.
    fn limit_sides(&self, join: &Join, rng: &mut SearchRng) -> Option<Sides> {
        let select = |p: f64, q: f64| match join {
            Join::Min => p < q,
            _ => p > q,
        };
        (0..STARTS)
            .filter_map(|_| {
                let start = self.random_sides(rng);
                let mut best: Option<(Sides, f64)> = None;
                let mut sides = start;
                for _ in 0..MAX_STEPS {
                    let Some((first, second, _)) = self.fit_sides(&sides) else {
                        break;
                    };
                    let next: Sides = first
                        .iter()
                        .zip(&second)
                        .map(|(p, q)| select(*p, *q))
                        .collect();
                    let error = first
                        .iter()
                        .zip(&second)
                        .zip(&next)
                        .zip(&self.targets)
                        .map(|(((p, q), side), y)| (y - if *side { p } else { q }).powi(2))
                        .sum();
                    if best.as_ref().is_none_or(|(_, e)| error < *e) {
                        best = Some((next.clone(), error));
                    }
                    if next == sides {
                        break;
                    }
                    sides = next;
                }
                best
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(sides, _)| sides)
    }

    /// Returns the condition on one column with the smallest error, and its
    /// sets of rows.
    fn condition_sides(&self) -> Option<(Join, Sides)> {
        self.columns
            .iter()
            .flat_map(|(name, x)| {
                let mut sorted = x.clone();
                sorted.sort_by(f64::total_cmp);
                sorted.dedup();
                let count = sorted.len();
                (1..=POSITIONS).filter_map(move |i| {
                    let position = i * count / (POSITIONS + 1);
                    let below = sorted.get(position.checked_sub(1)?)?;
                    Some((name, x, f64::midpoint(*below, *sorted.get(position)?)))
                })
            })
            .filter_map(|(name, x, at)| {
                let sides: Sides = x.iter().map(|v| *v < at).collect();
                let (_, _, error) = self.fit_sides(&sides)?;
                Some((name, at, sides, error))
            })
            .min_by(|a, b| a.3.total_cmp(&b.3))
            .map(|(name, at, sides, _)| {
                (
                    Join::Condition {
                        variable: Node::var(name.as_str()),
                        at,
                    },
                    sides,
                )
            })
    }

    /// Returns expressions with the join and few terms, for the sets of
    /// rows.
    fn expressions(&self, join: &Join, sides: &[bool]) -> Vec<Node> {
        // `d` can apply to each of the two sets.
        let forms: Vec<(bool, Regression)> = [true, false]
            .into_iter()
            .map(|side| {
                let select: Vec<f64> = sides
                    .iter()
                    .map(|s| if *s == side { 1.0 } else { 0.0 })
                    .collect();
                let features = self
                    .terms
                    .iter()
                    .flat_map(|term| {
                        [Use::Alone, Use::Multiplied].map(|kind| Feature::new(term, kind, &select))
                    })
                    .flatten()
                    .collect();
                (side, Regression::new(features, &self.targets))
            })
            .collect();
        let mean = self.targets.iter().sum::<f64>() / self.targets.len() as f64;
        let variance: f64 = self.targets.iter().map(|y| (y - mean).powi(2)).sum();
        REMOVE_LIMITS
            .iter()
            .filter_map(|limit| {
                forms
                    .iter()
                    .filter_map(|(side, regression)| {
                        Some((*side, regression, regression.reduced(limit * variance)?))
                    })
                    .min_by_key(|(_, _, selected)| selected.len())
            })
            .filter_map(|(side, regression, selected)| {
                let rest = regression.sum(&selected, Use::Multiplied, 1.0)?;
                let zero = Node::constant(0);
                let joined: Node = match (join, side) {
                    (Join::Max, _) => Binary::max(rest, zero).into(),
                    (Join::Min, _) => Binary::min(rest, zero).into(),
                    (Join::Condition { variable, at }, side) => {
                        let condition = Binary::lt(variable.clone(), constant(*at));
                        let (below, above) = if side { (rest, zero) } else { (zero, rest) };
                        Piecewise::new(vec![(below, condition.into())], above).into()
                    }
                };
                Some(match regression.sum(&selected, Use::Alone, 1.0) {
                    Some(base) => base + joined,
                    None => joined,
                })
            })
            .collect()
    }
}

/// Returns candidates where two polynomials with a limit or a condition
/// replace one expression, or are added to the expression without one of
/// its terms.
pub(super) fn propose(
    member: &Scored,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let candidate = member.candidate();
    let node = site.node(candidate);
    let kept = rng.random_bool(0.3).then(|| without_a_term(node, rng));
    let join = match rng.random_range(0..4) {
        0 => Some(Join::Max),
        1 => Some(Join::Min),
        _ => None,
    };
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = sampled_rows(batch.sample_count()).collect();
    let targets: Option<Vec<f64>> = match &kept {
        None => Some(rows.iter().map(|row| targets[*row]).collect()),
        Some(kept) => all_values(kept, &batch).map(|values| {
            rows.iter()
                .map(|row| targets[*row] - values[*row])
                .collect()
        }),
    };
    let Some(targets) = targets else {
        return Vec::new();
    };
    let mut columns: Vec<(String, Vec<f64>)> = batch
        .names()
        .filter_map(|name| {
            let column = batch.column(name)?;
            Some((
                name.to_string(),
                rows.iter().map(|row| column[*row]).collect(),
            ))
        })
        .collect();
    columns.shuffle(rng);
    columns.truncate(MAX_COLUMNS);
    if columns.is_empty() {
        return Vec::new();
    }
    let data = Data {
        terms: polynomial_terms(&columns, rows.len()),
        columns,
        targets,
    };
    let found = match join {
        Some(join) => data.limit_sides(&join, rng).map(|sides| (join, sides)),
        None => data.condition_sides(),
    };
    found
        .map_or_else(Vec::new, |(join, sides)| data.expressions(&join, &sides))
        .into_iter()
        .map(|new| match &kept {
            Some(kept) => kept.clone() + new,
            None => new,
        })
        .take(ctx.options.proposals_per_strategy)
        .map(|new| Offspring::normal(site.replace(candidate, new)))
        .collect()
}
