//! The `Pieces` strategy: fit two short polynomials to two sets of rows, and
//! join them with a limit or with a condition.
//!
//! A limit gives `q + max(d, 0)` or `q + min(d, 0)`. A condition gives
//! `q + {d if v < a; otherwise 0}`. In each form, `q` applies to all rows
//! and `d` applies to one set of rows. If the sets are known, the
//! constants of `q` and `d` come from one linear regression.
//!
//! A limit can also have a column `w` as a factor: `q + w * max(d, 0)` or
//! `q + w * min(d, 0)`. In the set of rows where the limit is not zero, the
//! expression is `q + w * d`, which is also linear in the constants.
//!
//! A random edit rarely finds such an expression. A limit has a use only if
//! its operand is almost correct, and a smooth polynomial has a lower loss
//! than a limit with a wrong operand.

use minicas::core::ast::{Binary, Node, Piecewise};
use minicas::stats::Batch;
use rand::RngExt;
use rand::seq::SliceRandom;

use super::ratio::without_a_term;
use super::regression::{Feature, RIDGE, Regression, Term, Use, all_values};
use super::similar::sampled_rows;
use super::{Context, Offspring, Site};
use crate::candidate::Scored;
use crate::joint_fit::solve_cholesky;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The largest number of columns that the polynomials of one proposal use.
const MAX_COLUMNS: usize = 3;

/// The number of random first sets of rows for a limit.
const STARTS: usize = 6;

/// The largest number of times that the fit of a limit changes the sets.
const MAX_STEPS: usize = 20;

/// The probability that a limit has a column as a factor.
const FACTOR_PROBABILITY: f64 = 0.4;

/// The number of positions to try for a condition on one value.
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
    /// The first polynomial where the value is less than the constant.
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
    /// The name and the values of the column that is a factor of the
    /// limit, if the limit has one.
    factor: Option<(String, Vec<f64>)>,
    /// The design of the terms.
    plain: Design,
    /// The design of the terms and of each term times the factor, if the
    /// limit has a factor.
    factored: Option<Design>,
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

/// The values of the terms of a polynomial for each row, in the order of
/// the rows. A least-squares fit to a set of rows needs only the sums of
/// [`Sums`], so the fits to many sets share one pass over the rows.
struct Design {
    /// The number of terms.
    width: usize,
    /// The value of each term for each row: row `r` is
    /// `values[r * width..(r + 1) * width]`.
    values: Vec<f64>,
}

/// The sums over a set of rows that a least-squares fit needs.
#[derive(Clone)]
struct Sums {
    /// The sum of the product of each pair of terms, `width * width` values.
    gram: Vec<f64>,
    /// The sum of the product of each term with the target.
    moments: Vec<f64>,
    /// The sum of the squares of the targets.
    squares: f64,
    /// The number of rows.
    rows: usize,
}

impl Sums {
    /// Returns the sums over no rows.
    fn zero(width: usize) -> Self {
        Self {
            gram: vec![0.0; width * width],
            moments: vec![0.0; width],
            squares: 0.0,
            rows: 0,
        }
    }

    /// Adds a row with the values `phi` of the terms and the target `y`.
    fn add(&mut self, phi: &[f64], y: f64) {
        let width = phi.len();
        self.gram
            .chunks_mut(width)
            .zip(phi)
            .for_each(|(row, a)| row.iter_mut().zip(phi).for_each(|(g, b)| *g += a * b));
        self.moments
            .iter_mut()
            .zip(phi)
            .for_each(|(m, a)| *m += a * y);
        self.squares += y * y;
        self.rows += 1;
    }
}

impl Design {
    /// Returns the design of the terms.
    fn new<'a>(terms: impl IntoIterator<Item = &'a [f64]>, rows: usize) -> Self {
        let columns: Vec<&[f64]> = terms.into_iter().collect();
        let values = (0..rows)
            .flat_map(|row| columns.iter().map(move |column| column[row]))
            .collect();
        Self {
            width: columns.len(),
            values,
        }
    }

    /// Returns the values of the terms for the row.
    fn row(&self, row: usize) -> &[f64] {
        &self.values[row * self.width..(row + 1) * self.width]
    }

    /// Returns the sums over the rows in the order of `rows`, after each
    /// count of rows in `counts`. `counts` is in increasing order.
    fn prefix_sums(
        &self,
        targets: &[f64],
        rows: impl Iterator<Item = usize>,
        counts: &[usize],
    ) -> Vec<Sums> {
        let mut sums = Sums::zero(self.width);
        let mut wanted = counts.iter().peekable();
        let mut found = Vec::with_capacity(counts.len());
        // A count of 0 needs no row.
        while wanted.next_if(|count| **count == 0).is_some() {
            found.push(sums.clone());
        }
        for row in rows {
            sums.add(self.row(row), targets[row]);
            while wanted.next_if(|count| **count == sums.rows).is_some() {
                found.push(sums.clone());
            }
        }
        found
    }

    /// Returns the sums over the rows of one set.
    fn sums(&self, targets: &[f64], sides: &[bool], side: bool) -> Sums {
        sides.iter().enumerate().filter(|(_, s)| **s == side).fold(
            Sums::zero(self.width),
            |mut sums, (row, _)| {
                sums.add(self.row(row), targets[row]);
                sums
            },
        )
    }

    /// Returns the constants of the least-squares fit, one for each term,
    /// and the sum of the squared errors. A term that is zero on all rows
    /// of the sums has the constant 0. Each term is scaled to the norm 1
    /// before the fit, as in [`Regression`].
    fn solve(&self, sums: &Sums) -> Option<(Vec<f64>, f64)> {
        let width = self.width;
        let norms: Vec<f64> = (0..width)
            .map(|i| sums.gram[i * width + i].sqrt())
            .collect();
        let active: Vec<usize> = (0..width)
            .filter(|&i| norms[i] > 0.0 && norms[i].is_finite())
            .collect();
        let matrix: Vec<Vec<f64>> = active
            .iter()
            .map(|&i| {
                active
                    .iter()
                    .map(|&j| {
                        sums.gram[i * width + j] / (norms[i] * norms[j])
                            + if i == j { RIDGE } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let right: Vec<f64> = active.iter().map(|&i| sums.moments[i] / norms[i]).collect();
        let solution = solve_cholesky(&matrix, &right)?;
        let explained: f64 = solution.iter().zip(&right).map(|(c, m)| c * m).sum();
        let constants =
            active
                .iter()
                .zip(&solution)
                .fold(vec![0.0; width], |mut constants, (&i, c)| {
                    constants[i] = c / norms[i];
                    constants
                });
        let error = sums.squares - explained;
        error.is_finite().then_some((constants, error.max(0.0)))
    }

    /// Returns the value of the polynomial with the constants for each row.
    fn predict(&self, constants: &[f64]) -> Vec<f64> {
        self.values
            .chunks(self.width)
            .map(|phi| phi.iter().zip(constants).map(|(v, c)| v * c).sum())
            .collect()
    }
}

impl Data {
    /// Returns the data of a proposal. The terms are the polynomial terms
    /// of the columns.
    fn new(
        columns: Vec<(String, Vec<f64>)>,
        targets: Vec<f64>,
        factor: Option<(String, Vec<f64>)>,
    ) -> Self {
        let rows = targets.len();
        let terms = polynomial_terms(&columns, rows);
        let plain = Design::new(terms.iter().map(|t| t.values.as_slice()), rows);
        let factored = factor.as_ref().map(|(_, w)| {
            let times: Vec<Vec<f64>> = terms
                .iter()
                .map(|t| t.values.iter().zip(w).map(|(v, w)| v * w).collect())
                .collect();
            Design::new(
                terms
                    .iter()
                    .map(|t| t.values.as_slice())
                    .chain(times.iter().map(Vec::as_slice)),
                rows,
            )
        });
        Self {
            columns,
            terms,
            targets,
            factor,
            plain,
            factored,
        }
    }

    /// Returns the values of the factor of the limit times `select`, or
    /// `select` if the limit has no factor.
    fn with_factor(&self, select: &[f64]) -> Vec<f64> {
        match &self.factor {
            Some((_, w)) => select.iter().zip(w).map(|(s, w)| s * w).collect(),
            None => select.to_vec(),
        }
    }

    /// Returns the value of the polynomial with the least squares fit to the
    /// rows of one set, for each row. Returns `None` if the set has too few
    /// rows. If the limit has a factor, the polynomial of the first set
    /// also has each term times the factor.
    fn fit_side(&self, sides: &[bool], side: bool) -> Option<Vec<f64>> {
        let design = match &self.factored {
            Some(factored) if side => factored,
            _ => &self.plain,
        };
        let sums = design.sums(&self.targets, sides, side);
        if sums.rows < design.width + 2 {
            return None;
        }
        let (constants, _) = design.solve(&sums)?;
        Some(design.predict(&constants))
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
        // With a factor `w`, the first set has `q + w * d`, so `d` has the
        // sign of `(p - q) * w`.
        let factor = |row: usize| self.factor.as_ref().map_or(1.0, |(_, w)| w[row]);
        let select = |row: usize, p: f64, q: f64| match join {
            Join::Min => (p - q) * factor(row) < 0.0,
            _ => (p - q) * factor(row) > 0.0,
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
                        .enumerate()
                        .map(|(row, (p, q))| select(row, *p, *q))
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

    /// Returns the values that a condition can compare with a constant: each
    /// column, and the sum, the difference and the product of each pair of
    /// columns.
    fn condition_values(&self) -> Vec<(Node, Vec<f64>)> {
        let single = self
            .columns
            .iter()
            .map(|(name, x)| (Node::var(name.as_str()), x.clone()));
        let pairs = self.columns.iter().enumerate().flat_map(|(i, (name, x))| {
            self.columns.iter().skip(i + 1).flat_map(move |(other, z)| {
                let zip =
                    |f: fn(f64, f64) -> f64| x.iter().zip(z).map(|(a, b)| f(*a, *b)).collect();
                let (a, b) = (Node::var(name.as_str()), Node::var(other.as_str()));
                [
                    (a.clone() + b.clone(), zip(|a, b| a + b)),
                    (Binary::sub(a.clone(), b.clone()).into(), zip(|a, b| a - b)),
                    (a * b, zip(|a, b| a * b)),
                ]
            })
        });
        single.chain(pairs).collect()
    }

    /// Returns the condition with the smallest error, and its sets of rows.
    ///
    /// For each value, the rows in the order of the value give the sums of
    /// the rows below each position and above it in one pass each.
    fn condition_sides(&self) -> Option<(Join, Sides)> {
        let design = &self.plain;
        let min_rows = design.width + 2;
        self.condition_values()
            .into_iter()
            .filter_map(|(variable, x)| {
                let mut sorted = x.clone();
                sorted.sort_by(f64::total_cmp);
                sorted.dedup();
                let count = sorted.len();
                let positions: Vec<f64> = (1..=POSITIONS)
                    .filter_map(|i| {
                        let position = i * count / (POSITIONS + 1);
                        let below = sorted.get(position.checked_sub(1)?)?;
                        Some(f64::midpoint(*below, *sorted.get(position)?))
                    })
                    .collect();
                let mut order: Vec<usize> = (0..x.len()).collect();
                order.sort_by(|a, b| x[*a].total_cmp(&x[*b]));
                // The number of rows below each position.
                let below: Vec<usize> = positions
                    .iter()
                    .map(|at| order.partition_point(|row| x[*row] < *at))
                    .collect();
                let above: Vec<usize> = below.iter().rev().map(|k| x.len() - k).collect();
                let lower = design.prefix_sums(&self.targets, order.iter().copied(), &below);
                let upper = design.prefix_sums(&self.targets, order.iter().rev().copied(), &above);
                positions
                    .iter()
                    .zip(&lower)
                    .zip(upper.iter().rev())
                    .filter(|((_, lower), upper)| lower.rows >= min_rows && upper.rows >= min_rows)
                    .filter_map(|((at, lower), upper)| {
                        let (_, first) = design.solve(lower)?;
                        let (_, second) = design.solve(upper)?;
                        Some((*at, first + second))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(at, error)| {
                        let sides: Sides = x.iter().map(|v| *v < at).collect();
                        (Join::Condition { variable, at }, sides, error)
                    })
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(join, sides, _)| (join, sides))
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
                let select = self.with_factor(&select);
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
                let times = |limit: Node| match &self.factor {
                    Some((name, _)) => Node::var(name.as_str()) * limit,
                    None => limit,
                };
                let joined: Node = match (join, side) {
                    (Join::Max, _) => times(Binary::max(rest, zero).into()),
                    (Join::Min, _) => times(Binary::min(rest, zero).into()),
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

/// The form of the expression that joins the two polynomials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    Max,
    Min,
    Condition,
}

impl Form {
    /// Returns a random form.
    fn choose(rng: &mut SearchRng) -> Self {
        match rng.random_range(0..4) {
            0 => Self::Max,
            1 => Self::Min,
            _ => Self::Condition,
        }
    }
}

/// Returns expressions of the form that approximate the targets of the
/// batch. If there is an expression `kept`, each result is the sum of it
/// and an approximation of its residuals.
pub(super) fn expressions(
    form: Form,
    kept: Option<&Node>,
    batch: &Batch,
    rng: &mut SearchRng,
) -> Vec<Node> {
    let Some(targets) = batch.targets() else {
        return Vec::new();
    };
    let rows: Vec<usize> = sampled_rows(batch.sample_count()).collect();
    let targets: Option<Vec<f64>> = match kept {
        None => Some(rows.iter().map(|row| targets[*row]).collect()),
        Some(kept) => all_values(kept, batch).map(|values| {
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
    // A condition has no factor.
    let factor = (form != Form::Condition && rng.random_bool(FACTOR_PROBABILITY))
        .then(|| columns[rng.random_range(0..columns.len())].clone());
    let data = Data::new(columns, targets, factor);
    let limit = |join: Join, rng: &mut SearchRng| {
        let sides = data.limit_sides(&join, rng)?;
        Some((join, sides))
    };
    let found = match form {
        Form::Max => limit(Join::Max, rng),
        Form::Min => limit(Join::Min, rng),
        Form::Condition => data.condition_sides(),
    };
    found
        .map_or_else(Vec::new, |(join, sides)| data.expressions(&join, &sides))
        .into_iter()
        .map(|new| match kept {
            Some(kept) => kept.clone() + new,
            None => new,
        })
        .collect()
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
    let form = Form::choose(rng);
    let Some(batch) = site.batch(candidate, ctx.evaluation) else {
        return Vec::new();
    };
    expressions(form, kept.as_ref(), &batch, rng)
        .into_iter()
        .take(ctx.options.proposals_per_strategy)
        .map(|new| Offspring::normal(site.replace(candidate, new)))
        .collect()
}
