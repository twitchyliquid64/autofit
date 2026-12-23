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

use super::similar::sampled_rows;
use super::{Context, Offspring, Site};
use crate::candidate::Scored;
use crate::evaluate::values;
use crate::joint_fit::solve_cholesky;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The largest number of columns that the terms of one proposal use.
const MAX_COLUMNS: usize = 5;

/// The probability that a proposal can use a term. The selection of the
/// terms is greedy, so a different set of terms can give a better result.
const KEEP_TERM: f64 = 0.8;

/// The number of terms after the forward selection.
const FORWARD_TERMS: usize = 6;

/// The smallest and the largest number of terms of a proposal.
const MIN_TERMS: usize = 2;
const MAX_TERMS: usize = 4;

/// A small term on the diagonal of the normal equations. The columns have
/// the norm 1. It keeps the matrix positive definite if two terms are
/// almost equal.
const RIDGE: f64 = 1e-13;

/// The part of the expression that the ratio is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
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
}

impl Part {
    /// Returns a random part.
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

/// A term of a sum, without its constant.
#[derive(Clone)]
struct Term {
    node: Node,
    values: Vec<f64>,
}

impl Term {
    /// Returns the term 1.
    fn one(rows: usize) -> Self {
        Self {
            node: Node::constant(1),
            values: vec![1.0; rows],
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

/// Returns the terms of the columns: 1, each `x`, `x^2` and `1 / x`, and
/// each `x * z` and `x / z`. A term with a value that is not finite is not
/// in the list.
fn terms(columns: &[(&str, Vec<f64>)], rows: usize) -> Vec<Term> {
    let single = columns.iter().flat_map(|(name, x)| {
        let variable = || Node::var(*name);
        [
            Term {
                node: variable(),
                values: x.clone(),
            },
            Term {
                node: Binary::pow(variable(), Node::constant(2)).into(),
                values: x.iter().map(|v| v * v).collect(),
            },
            Term {
                node: Binary::div(Node::constant(1), variable()).into(),
                values: x.iter().map(|v| 1.0 / v).collect(),
            },
        ]
    });
    let pairs = columns.iter().enumerate().flat_map(|(i, (name, x))| {
        columns
            .iter()
            .enumerate()
            .filter(move |(j, _)| *j != i)
            .flat_map(move |(j, (other, z))| {
                let zip =
                    |f: fn(f64, f64) -> f64| x.iter().zip(z).map(|(a, b)| f(*a, *b)).collect();
                let product = (i < j).then(|| Term {
                    node: Binary::mul(Node::var(*name), Node::var(*other)).into(),
                    values: zip(|a, b| a * b),
                });
                let quotient = Term {
                    node: Binary::div(Node::var(*name), Node::var(*other)).into(),
                    values: zip(|a, b| a / b),
                };
                product.into_iter().chain([quotient])
            })
    });
    std::iter::once(Term::one(rows))
        .chain(single)
        .chain(pairs)
        .filter(|term| term.values.iter().all(|v| v.is_finite()))
        .collect()
}

/// How a regression uses a term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Use {
    /// The column is the term. For a ratio, the term is in the numerator.
    Alone,
    /// The column is the term times the multiplier of the regression. For a
    /// ratio, the multiplier is `-z` and the term is in the denominator. For
    /// a sum plus a root, the multiplier is `y` and the term is in the sum.
    Multiplied,
}

/// A column of the regression: a term, its use, and the norm of the column
/// before the division by the norm.
struct Feature {
    term: Node,
    kind: Use,
    norm: f64,
    column: Vec<f64>,
}

impl Feature {
    /// Returns the feature, or `None` if the column is zero or not finite.
    fn new(term: &Term, kind: Use, multiplier: &[f64]) -> Option<Self> {
        let column: Vec<f64> = match kind {
            Use::Alone => term.values.clone(),
            Use::Multiplied => term
                .values
                .iter()
                .zip(multiplier)
                .map(|(t, m)| t * m)
                .collect(),
        };
        let norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        (norm > 0.0 && norm.is_finite()).then(|| Self {
            term: term.node.clone(),
            kind,
            norm,
            column: column.iter().map(|v| v / norm).collect(),
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The regression of `z` on the features.
struct Regression {
    features: Vec<Feature>,
    /// The products of each pair of columns.
    gram: Vec<Vec<f64>>,
    /// The product of each column with `z`.
    moments: Vec<f64>,
}

impl Regression {
    fn new(features: Vec<Feature>, z: &[f64]) -> Self {
        let gram = features
            .iter()
            .map(|a| features.iter().map(|b| dot(&a.column, &b.column)).collect())
            .collect();
        let moments = features.iter().map(|f| dot(&f.column, z)).collect();
        Self {
            features,
            gram,
            moments,
        }
    }

    /// Returns the constants of the selected features and the part of the
    /// sum of squares of `z` that they explain.
    fn solve(&self, selected: &[usize]) -> Option<(Vec<f64>, f64)> {
        let matrix: Vec<Vec<f64>> = selected
            .iter()
            .map(|&i| {
                selected
                    .iter()
                    .map(|&j| self.gram[i][j] + if i == j { RIDGE } else { 0.0 })
                    .collect()
            })
            .collect();
        let right: Vec<f64> = selected.iter().map(|&i| self.moments[i]).collect();
        let solution = solve_cholesky(&matrix, &right)?;
        let explained = dot(&solution, &right);
        explained.is_finite().then_some((solution, explained))
    }

    /// Returns the selection from the list that explains the most.
    fn best(&self, selections: impl Iterator<Item = Vec<usize>>) -> Option<Vec<usize>> {
        selections
            .filter_map(|s| self.solve(&s).map(|(_, explained)| (s, explained)))
            .reduce(|best, s| if s.1 > best.1 { s } else { best })
            .map(|(selection, _)| selection)
    }

    /// Returns selections with 4, 3 and 2 features. The function adds the
    /// best feature until there are 6, then removes the worst feature
    /// until there are 2.
    fn selections(&self) -> Vec<Vec<usize>> {
        let forward = (0..FORWARD_TERMS).try_fold(Vec::new(), |selected: Vec<usize>, _| {
            self.best(
                (0..self.features.len())
                    .filter(|i| !selected.contains(i))
                    .map(|i| selected.iter().copied().chain([i]).collect()),
            )
        });
        std::iter::successors(forward, |selected| {
            (selected.len() > MIN_TERMS)
                .then(|| {
                    self.best(
                        selected
                            .iter()
                            .map(|out| selected.iter().copied().filter(|i| i != out).collect()),
                    )
                })
                .flatten()
        })
        .filter(|selected| selected.len() <= MAX_TERMS)
        .collect()
    }

    /// Returns the sum of the terms with their constants, for the terms with
    /// this use. Each constant is multiplied by `scale`. Returns `None` if
    /// there is no such term or if a constant is not finite.
    fn sum(&self, selected: &[usize], kind: Use, scale: f64) -> Option<Node> {
        let (solution, _) = self.solve(selected)?;
        selected
            .iter()
            .zip(solution)
            .map(|(&i, c)| (&self.features[i], scale * c / self.features[i].norm))
            .filter(|(feature, _)| feature.kind == kind)
            .map(|(feature, c)| {
                c.is_finite().then(|| {
                    if feature.term.as_const().is_some() {
                        constant(c)
                    } else {
                        constant(c) * feature.term.clone()
                    }
                })
            })
            .reduce(|sum, term| Some(sum? + term?))?
    }
}

/// Returns the value of the expression for each row, or `None` if a row has
/// no real value.
fn all_values(node: &Node, batch: &Batch) -> Option<Vec<f64>> {
    values(node, batch).into_iter().collect()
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
fn without_a_term(node: &Node, rng: &mut SearchRng) -> Node {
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
        Part::Fractions => {
            let terms: Vec<Term> = std::iter::once(Term::one(rows.len()))
                .chain(columns.iter().flat_map(|(name, x)| fractions(name, x)))
                .collect();
            Sample { terms, targets }.sums(rng)
        }
    }
}

/// Returns candidates where a ratio of two sums, or the square root of such
/// a ratio, replaces one expression, is added to it or replaces a term of
/// it, or where a sum plus such a root or a sum of fractions replaces it. The sums of a ratio have 2, 3 and 4 terms in
/// total. The part, the columns, the terms and the use of the root are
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
