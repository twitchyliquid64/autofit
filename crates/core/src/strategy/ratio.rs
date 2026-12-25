//! The `Ratio` strategy: fit a ratio of two short sums, the square root of
//! such a ratio, or a sum plus such a square root.
//!
//! Let `z` be the target or the square of the target. The equation
//! `z = p / (1 + q)` is the same as `z = p - z * q`. If `p` and `q` are sums
//! of terms with one constant each, the second form is linear in the
//! constants. A linear regression of `z` on the terms `t` and `-z * t` thus
//! finds the constants, and a selection of the terms finds the structure.
//! The result is similar to a Pade approximant, but the data gives the
//! constants and not a Taylor series.
//!
//! The equation `y = l + root(r, 2)` is the same as
//! `y^2 = 2 * l * y + (r - l^2)`. This form is also linear in the constants,
//! so a regression of `y^2` on the terms `t` and `y * t` finds `l`. A second
//! regression of `(y - l)^2` finds `r`. This is similar to a quadratic Pade
//! approximant.
//!
//! For a sum of ratios of different variables, the strategy uses partial
//! fractions: `x / (x + 2)` is `1 - 2 / (x + 2)`. A regression selects terms
//! `1 / (x + m)` from a list of values of `m`. The fit of the constants in
//! the post-processing then finds the exact `m`.

use minicas::core::ast::{Binary, BinaryOp, Node};
use minicas::stats::Batch;
use rand::RngExt;
use rand::seq::SliceRandom;

use super::regression::{Feature, Regression, Term, Use, all_values, roots, terms};
use super::similar::sampled_rows;
use super::{Context, Offspring, Site};
use crate::candidate::Scored;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The largest number of columns that the terms of one proposal use.
const MAX_COLUMNS: usize = 5;

/// The probability that a proposal can use a term. The selection of the
/// terms is greedy, so a different set of terms can give a better result.
const KEEP_TERM: f64 = 0.8;

/// The part of the expression that the ratio is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    /// The ratio, or its root, replaces the expression.
    Whole,
    /// The ratio, or its root, is added to the expression. If the
    /// expression is a sum, the ratio can replace one of its terms.
    Residual,
    /// A sum plus the root of a ratio replaces the expression.
    SumAndRoot,
    /// A sum of fractions `c / (x + m)` and linear terms replaces the
    /// expression.
    Fractions,
    /// The ratio, or its root, replaces the expression, and its terms also
    /// include roots of the columns with only positive values. The roots
    /// are not in the terms of the other parts: with them, an approximation
    /// often has a better selection than the exact terms. Only the shapes
    /// of the scan and of `Shapes` use this part.
    Roots,
}

impl Part {
    /// Returns a random part. The part is never [`Part::Roots`].
    fn choose(rng: &mut SearchRng) -> Self {
        match rng.random_range(0..10) {
            0..3 => Self::Whole,
            3..6 => Self::Residual,
            6..8 => Self::SumAndRoot,
            _ => Self::Fractions,
        }
    }
}

/// The quantity that the ratio is equal to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// The ratio is the target.
    Plain,
    /// The ratio is the square of the target. Each target has the sign.
    Root { negative: bool },
}

impl Form {
    /// Returns a random form that is possible for the targets.
    fn choose(targets: &[f64], rng: &mut SearchRng) -> Self {
        let negative = targets.iter().all(|y| *y <= 0.0);
        let one_sign = negative || targets.iter().all(|y| *y >= 0.0);
        if one_sign && rng.random_bool(0.5) {
            Self::Root { negative }
        } else {
            Self::Plain
        }
    }

    /// Returns the ratio, or its square root with the sign of the targets.
    fn apply(self, ratio: Node) -> Node {
        match self {
            Self::Plain => ratio,
            Self::Root { negative } => {
                let root: Node = Binary::root(ratio, Node::constant(2)).into();
                if negative {
                    Node::constant(-1) * root
                } else {
                    root
                }
            }
        }
    }
}

/// The distances of the poles of the fractions from the smallest and the
/// largest value of a column, as a part of the range of the column.
const POLE_DISTANCES: [f64; 5] = [0.05, 0.2, 0.5, 1.0, 2.0];

/// Returns the term `x` and the terms `1 / (x + m)` for values of `m` where
/// `x + m` has the same sign in each row. The fit of the constants then
/// moves `m`. Returns no term if the column is constant.
fn fractions(name: &str, x: &[f64]) -> Vec<Term> {
    let low = x.iter().copied().fold(f64::INFINITY, f64::min);
    let high = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let range = high - low;
    if !(range > 0.0 && range.is_finite()) {
        return Vec::new();
    }
    let offsets = POLE_DISTANCES
        .into_iter()
        .flat_map(|d| [d * range - low, -d * range - high]);
    std::iter::once(Term {
        node: Node::var(name),
        values: x.to_vec(),
    })
    .chain(offsets.map(|m| Term {
        node: Binary::div(Node::constant(1), Node::var(name) + constant(m)).into(),
        values: x.iter().map(|v| 1.0 / (v + m)).collect(),
    }))
    .collect()
}

/// The rows that the regressions use.
struct Sample {
    /// The terms of the columns.
    terms: Vec<Term>,
    /// The targets.
    targets: Vec<f64>,
}

impl Sample {
    /// Returns a random part of the features of the terms. The features
    /// with the use `Multiplied` are the terms for which `multiplied` is
    /// true.
    fn features(
        &self,
        multiplier: &[f64],
        multiplied: impl Fn(&Term) -> bool,
        rng: &mut SearchRng,
    ) -> Vec<Feature> {
        self.terms
            .iter()
            .flat_map(|term| {
                let second = multiplied(term).then_some(Use::Multiplied);
                std::iter::once(Use::Alone)
                    .chain(second)
                    .filter_map(|kind| Feature::new(term, kind, multiplier))
                    .collect::<Vec<_>>()
            })
            .filter(|_| rng.random_bool(KEEP_TERM))
            .collect()
    }

    /// Returns ratios, or roots of ratios, that approximate the targets.
    fn ratios(&self, form: Form, rng: &mut SearchRng) -> Vec<Node> {
        let z: Vec<f64> = match form {
            Form::Plain => self.targets.clone(),
            Form::Root { .. } => self.targets.iter().map(|y| y * y).collect(),
        };
        let multiplier: Vec<f64> = z.iter().map(|z| -z).collect();
        // `1 + q` has the constant 1, so `q` has no constant.
        let features = self.features(&multiplier, |term| term.node.as_const().is_none(), rng);
        let regression = Regression::new(features, &z);
        regression
            .selections()
            .iter()
            .filter_map(|selected| {
                let numerator = regression.sum(selected, Use::Alone, 1.0)?;
                let ratio = match regression.sum(selected, Use::Multiplied, 1.0) {
                    Some(q) => Binary::div(numerator, q + Node::constant(1)).into(),
                    None => numerator,
                };
                Some(form.apply(ratio))
            })
            .collect()
    }

    /// Returns sums of the terms that approximate the targets.
    fn sums(&self, rng: &mut SearchRng) -> Vec<Node> {
        let regression = Regression::new(self.features(&[], |_| false, rng), &self.targets);
        regression
            .selections()
            .iter()
            .filter_map(|selected| regression.sum(selected, Use::Alone, 1.0))
            .collect()
    }

    /// Returns expressions `l + root(r, 2)` or `l - root(r, 2)` that
    /// approximate the targets, where `l` is a sum and `r` is a ratio.
    fn sums_and_roots(&self, batch: &Batch, rows: &[usize], rng: &mut SearchRng) -> Vec<Node> {
        let squares: Vec<f64> = self.targets.iter().map(|y| y * y).collect();
        let regression = Regression::new(self.features(&self.targets, |_| true, rng), &squares);
        regression
            .selections()
            .iter()
            .filter_map(|selected| {
                // The regression gives `2 * l`.
                let sum = regression.sum(selected, Use::Multiplied, 0.5)?;
                let all = all_values(&sum, batch)?;
                let residuals: Vec<f64> = rows
                    .iter()
                    .zip(&self.targets)
                    .map(|(row, y)| y - all[*row])
                    .collect();
                let form = Form::Root {
                    negative: residuals.iter().sum::<f64>() < 0.0,
                };
                let rest = Self {
                    terms: self.terms.clone(),
                    targets: residuals,
                };
                Some(
                    rest.ratios(form, rng)
                        .into_iter()
                        .map(move |root| sum.clone() + root)
                        .collect::<Vec<_>>(),
                )
            })
            .flatten()
            .collect()
    }
}

/// Returns ratios `p / (1 + q)` of two sums of the terms that approximate
/// the targets. Each term has one value for each target.
pub(super) fn ratios_of(terms: Vec<Term>, targets: Vec<f64>, rng: &mut SearchRng) -> Vec<Node> {
    Sample { terms, targets }.ratios(Form::Plain, rng)
}

/// Returns the terms of the sum. An expression that is not an addition is
/// one term.
fn addends(node: &Node) -> Vec<&Node> {
    match node.as_binary() {
        Some(sum) if sum.op() == BinaryOp::Add => [addends(sum.lhs()), addends(sum.rhs())].concat(),
        _ => vec![node],
    }
}

/// Returns the expression without one random term, if it is a sum. With the
/// same probability as each term, returns the expression unchanged.
pub(super) fn without_a_term(node: &Node, rng: &mut SearchRng) -> Node {
    let terms = addends(node);
    let removed = rng.random_range(0..=terms.len());
    if terms.len() == 1 || removed == terms.len() {
        return node.clone();
    }
    terms
        .into_iter()
        .enumerate()
        .filter(|(i, _)| *i != removed)
        .map(|(_, term)| term.clone())
        .reduce(|sum, term| sum + term)
        .expect("a sum has at least two terms")
}

/// Returns the expressions that can replace `node`, for the targets of the
/// batch. `known` is the residuals of `node`, if they are known.
fn expressions(
    node: &Node,
    known: Option<&[f64]>,
    part: Part,
    batch: &Batch,
    rng: &mut SearchRng,
) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = sampled_rows(batch.sample_count()).collect();
    let sample = |values: &[f64]| rows.iter().map(|row| values[*row]).collect::<Vec<f64>>();
    let targets = sample(targets);
    // Returns the targets minus the values of the expression.
    let residuals = |kept: &Node| -> Option<Vec<f64>> {
        if let Some(known) = known.filter(|_| kept == node) {
            return Some(sample(known));
        }
        let values = sample(&all_values(kept, batch)?);
        Some(targets.iter().zip(values).map(|(y, v)| y - v).collect())
    };
    let mut columns: Vec<(&str, Vec<f64>)> = batch
        .names()
        .filter_map(|name| Some((name, sample(batch.column(name)?))))
        .collect();
    columns.shuffle(rng);
    columns.truncate(MAX_COLUMNS);
    let data = |columns: &[(&str, Vec<f64>)], targets: Vec<f64>| Sample {
        terms: terms(columns, rows.len()),
        targets,
    };
    // Returns ratios for the targets, or for the residuals of `kept` with
    // `kept` added to each ratio.
    let ratios = |columns: &[(&str, Vec<f64>)], kept: Option<&Node>, rng: &mut SearchRng| {
        let Some(targets) = kept.map_or_else(|| Some(targets.clone()), &residuals) else {
            return Vec::new();
        };
        let form = Form::choose(&targets, rng);
        let found = data(columns, targets).ratios(form, rng);
        found
            .into_iter()
            .map(|ratio| match kept {
                Some(kept) => kept.clone() + ratio,
                None => ratio,
            })
            .collect::<Vec<Node>>()
    };
    match part {
        Part::Whole => ratios(&columns, None, rng),
        Part::Residual => ratios(&columns, Some(&without_a_term(node, rng)), rng),
        Part::SumAndRoot => {
            let mut found = data(&columns, targets.clone()).sums_and_roots(batch, &rows, rng);
            found.shuffle(rng);
            found
        }
        Part::Roots => {
            let terms: Vec<Term> = terms(&columns, rows.len())
                .into_iter()
                .chain(roots(&columns))
                .filter(|term| term.values.iter().all(|v| v.is_finite()))
                .collect();
            let form = Form::choose(&targets, rng);
            Sample { terms, targets }.ratios(form, rng)
        }
        Part::Fractions => {
            let terms: Vec<Term> = std::iter::once(Term::one(rows.len()))
                .chain(columns.iter().flat_map(|(name, x)| fractions(name, x)))
                .collect();
            Sample { terms, targets }.sums(rng)
        }
    }
}

/// Returns expressions of the part that approximate the targets of the
/// batch. The part must not be `Residual`.
pub(super) fn whole(part: Part, batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    // The expression has an effect only on the part `Residual`.
    expressions(&Node::constant(0), None, part, batch, rng)
}

/// Returns candidates where a ratio of two sums, or the square root of such
/// a ratio, replaces one expression, is added to it or replaces a term of
/// it, or where a sum plus such a root or a sum of fractions replaces it.
/// The sums of a ratio have 2, 3 and 4 terms in total. The part, the columns, the terms and the use of the root are
/// random. The post-processing discards a root with a negative operand.
pub(super) fn propose(
    member: &Scored,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Vec<Offspring> {
    let candidate = member.candidate();
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    let known = match site {
        Site::Output(index) => Some(member.analysis.residuals(index)),
        // The batch of a trunk expression has different rows.
        Site::Trunk(_) => None,
    };
    expressions(site.node(candidate), known, Part::choose(rng), &batch, rng)
        .into_iter()
        .take(ctx.options.proposals_per_strategy)
        .map(|node| Offspring::normal(site.replace(candidate, node)))
        .collect()
}
