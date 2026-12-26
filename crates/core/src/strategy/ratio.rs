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
use rand::seq::{IndexedRandom, SliceRandom};

use super::regression::{Criterion, Feature, Regression, Term, Use, roots, terms};
use super::sample::{Column, random_subset, real_columns, sampled_rows, select};
use super::{Context, Offspring, Site};
use crate::candidate::Scored;
use crate::evaluate::all_values;
use crate::expr::{constant, without_a_term};
use crate::rng::SearchRng;

/// The largest number of columns that the terms of one proposal use.
const MAX_COLUMNS: usize = 5;

/// The probability that a proposal can use a term. The selection of the
/// terms is greedy, so a different set of terms can give a better result.
const KEEP_TERM: f64 = 0.8;

/// The leading term of the divisor of a ratio. The divisor is the leading
/// term plus a sum of other terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lead {
    /// The divisor is `1 + q`.
    One,
    /// The divisor is `x * z + q` for a random product of two columns. A
    /// divisor such as `a * d - b * c` has no constant term and no term of
    /// one column, so it needs this leading term.
    Product,
}

/// The kind of expression that the module fits to the targets of a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// A ratio of two sums, or the square root of such a ratio.
    Ratio,
    /// A sum plus the square root of a ratio.
    SumAndRoot,
    /// A sum of fractions `c / (x + m)` and linear terms.
    Fractions,
    /// A ratio, or its square root, whose terms also include roots of the
    /// columns with only positive values. The roots are not in the terms of
    /// the other kinds: with them, an approximation often has a better
    /// selection than the exact terms. Only the shapes of the scan and of
    /// `Shapes` use this kind.
    RatioWithRoots,
    /// A ratio, or its square root, whose divisor leads with a product of
    /// two columns and not with 1. Only the shapes of the scan and of
    /// `Shapes` use this kind.
    RatioWithLead,
}

/// How the strategy changes an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Change {
    /// An expression of the kind replaces the expression.
    Replace(Kind),
    /// A ratio, or its root, is added to the expression. If the expression
    /// is a sum, the ratio can replace one of its terms.
    Add,
}

impl Change {
    /// Returns a random change. The kind is never [`Kind::RatioWithRoots`]
    /// or [`Kind::RatioWithLead`].
    fn choose(rng: &mut SearchRng) -> Self {
        match rng.random_range(0..10) {
            0..3 => Self::Replace(Kind::Ratio),
            3..6 => Self::Add,
            6..8 => Self::Replace(Kind::SumAndRoot),
            _ => Self::Replace(Kind::Fractions),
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
fn fractions(x: &Column<'_>) -> Vec<Term> {
    let low = x.values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = x.values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let range = high - low;
    if !(range > 0.0 && range.is_finite()) {
        return Vec::new();
    }
    let offsets = POLE_DISTANCES
        .into_iter()
        .flat_map(|d| [d * range - low, -d * range - high]);
    std::iter::once(Term {
        node: x.variable(),
        values: x.values.clone(),
    })
    .chain(offsets.map(|m| Term {
        node: Binary::div(Node::constant(1), x.variable() + constant(m)).into(),
        values: x.map(|v| 1.0 / (v + m)),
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
    ///
    /// The divisor is the leading term of `lead` plus a sum of terms.
    /// Returns no expression if the leading term is a product and the
    /// terms have no product.
    fn ratios(&self, form: Form, lead: Lead, rng: &mut SearchRng) -> Vec<Node> {
        let z: Vec<f64> = match form {
            Form::Plain => self.targets.clone(),
            Form::Root { .. } => self.targets.iter().map(|y| y * y).collect(),
        };
        let multiplier: Vec<f64> = z.iter().map(|z| -z).collect();
        let lead = match lead {
            Lead::One => None,
            // A quotient term `x / z` gives a divisor that leads with one
            // column, so only a product is a new leading term.
            Lead::Product => {
                let products: Vec<&Term> = self
                    .terms
                    .iter()
                    .filter(|term| {
                        term.node
                            .as_binary()
                            .is_some_and(|binary| binary.op() == BinaryOp::Mul)
                    })
                    .collect();
                match products.choose(rng) {
                    Some(product) => Some(*product),
                    None => return Vec::new(),
                }
            }
        };
        // The leading term is not a term of `q`. With the leading term 1,
        // `q` has no constant.
        let leading = |term: &Term| match lead {
            Some(lead) => term.node == lead.node,
            None => term.node.as_const().is_some(),
        };
        let features = self.features(&multiplier, |term| !leading(term), rng);
        let target: Vec<f64> = match lead {
            Some(lead) => z.iter().zip(&lead.values).map(|(z, l)| z * l).collect(),
            None => z.clone(),
        };
        let regression = Regression::new(features, &target);
        let lead_node = lead.map_or_else(|| Node::constant(1), |lead| lead.node.clone());
        regression
            .selections(Criterion::RatioError { z: &z })
            .iter()
            .filter_map(|selected| {
                let numerator = regression.sum(selected, Use::Alone, 1.0)?;
                let divisor = match regression.sum(selected, Use::Multiplied, 1.0) {
                    Some(q) => q + lead_node.clone(),
                    None => lead_node.clone(),
                };
                let ratio = if divisor.as_const().is_some() {
                    numerator
                } else {
                    Binary::div(numerator, divisor).into()
                };
                Some(form.apply(ratio))
            })
            .collect()
    }

    /// Returns sums of the terms that approximate the targets.
    fn sums(&self, rng: &mut SearchRng) -> Vec<Node> {
        let regression = Regression::new(self.features(&[], |_| false, rng), &self.targets);
        regression
            .selections(Criterion::Explained)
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
            .selections(Criterion::Explained)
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
                    rest.ratios(form, Lead::One, rng)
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
    Sample { terms, targets }.ratios(Form::Plain, Lead::One, rng)
}

/// The sampled rows of a batch, with some of its real columns.
struct Rows<'a> {
    batch: &'a Batch,
    /// The positions of the rows in the batch.
    rows: Vec<usize>,
    /// At most [`MAX_COLUMNS`] real columns, chosen at random.
    columns: Vec<Column<'a>>,
    targets: Vec<f64>,
}

impl<'a> Rows<'a> {
    /// Returns the sampled rows with random columns, or `None` if the batch
    /// has no targets.
    fn new(batch: &'a Batch, rng: &mut SearchRng) -> Option<Self> {
        let rows: Vec<usize> = sampled_rows(batch.sample_count()).collect();
        let targets = select(batch.targets()?, &rows);
        let columns = real_columns(batch, |values| select(values, &rows));
        Some(Self {
            batch,
            columns: random_subset(columns, MAX_COLUMNS, rng),
            targets,
            rows,
        })
    }

    /// Returns the terms of the columns, with the targets.
    fn sample(&self, targets: Vec<f64>) -> Sample {
        Sample {
            terms: terms(&self.columns, self.rows.len()),
            targets,
        }
    }

    /// Returns ratios of the terms of the columns, or roots of such ratios,
    /// that approximate the targets.
    fn ratios(&self, targets: Vec<f64>, rng: &mut SearchRng) -> Vec<Node> {
        let form = Form::choose(&targets, rng);
        self.sample(targets).ratios(form, Lead::One, rng)
    }

    /// Returns expressions of the kind that approximate the targets of the
    /// batch.
    fn expressions(&self, kind: Kind, rng: &mut SearchRng) -> Vec<Node> {
        let targets = self.targets.clone();
        match kind {
            Kind::Ratio => self.ratios(targets, rng),
            Kind::SumAndRoot => {
                let sample = self.sample(targets);
                let mut found = sample.sums_and_roots(self.batch, &self.rows, rng);
                found.shuffle(rng);
                found
            }
            Kind::RatioWithRoots => {
                let terms: Vec<Term> = terms(&self.columns, self.rows.len())
                    .into_iter()
                    .chain(roots(&self.columns))
                    .filter(Term::is_finite)
                    .collect();
                let form = Form::choose(&targets, rng);
                Sample { terms, targets }.ratios(form, Lead::One, rng)
            }
            Kind::RatioWithLead => {
                let form = Form::choose(&targets, rng);
                self.sample(targets).ratios(form, Lead::Product, rng)
            }
            Kind::Fractions => {
                let terms: Vec<Term> = std::iter::once(Term::one(self.rows.len()))
                    .chain(self.columns.iter().flat_map(fractions))
                    .collect();
                Sample { terms, targets }.sums(rng)
            }
        }
    }

    /// Returns the sums of `kept` and a ratio that approximates the
    /// residuals of `kept`. `known` is the residuals of `kept` for each row
    /// of the batch, if they are known. Returns no expression if `kept` has
    /// no value for a row.
    fn added(&self, kept: &Node, known: Option<&[f64]>, rng: &mut SearchRng) -> Vec<Node> {
        let residuals = match known {
            Some(known) => Some(select(known, &self.rows)),
            None => all_values(kept, self.batch).map(|values| {
                let values = select(&values, &self.rows);
                self.targets
                    .iter()
                    .zip(values)
                    .map(|(y, v)| y - v)
                    .collect()
            }),
        };
        residuals.map_or_else(Vec::new, |residuals| {
            let ratios = self.ratios(residuals, rng);
            ratios
                .into_iter()
                .map(|ratio| kept.clone() + ratio)
                .collect()
        })
    }
}

/// Returns expressions of the kind that approximate the targets of the
/// batch.
pub(super) fn expressions(kind: Kind, batch: &Batch, rng: &mut SearchRng) -> Vec<Node> {
    Rows::new(batch, rng).map_or_else(Vec::new, |rows| rows.expressions(kind, rng))
}

/// Returns candidates where a ratio of two sums, or the square root of such
/// a ratio, replaces one expression, is added to it or replaces a term of
/// it, or where a sum plus such a root or a sum of fractions replaces it.
/// The sums of a ratio have 2, 3 and 4 terms in total. The change, the
/// columns, the terms and the use of the root are random. The
/// post-processing discards a root with a negative operand.
pub(super) fn propose(
    member: &Scored,
    site: Site,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Vec<Offspring>> {
    let candidate = member.candidate();
    let node = site.node(candidate);
    let batch = site.batch(candidate, ctx.evaluation)?;
    let change = Change::choose(rng);
    let rows = Rows::new(&batch, rng)?;
    let found = match change {
        Change::Replace(kind) => rows.expressions(kind, rng),
        Change::Add => {
            let kept = without_a_term(node, rng);
            let known = match site {
                Site::Output(index) if kept == *node => Some(member.analysis.residuals(index)),
                // The batch of a trunk expression has different rows.
                _ => None,
            };
            rows.added(&kept, known, rng)
        }
    };
    let new = found.into_iter().take(ctx.options.proposals_per_strategy);
    Some(site.offspring(candidate, new))
}
