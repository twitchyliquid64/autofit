//! The `Geometry` strategy: add a geometric quantity of the points of the
//! table as a trunk expression, and use a power of it in an output. The
//! quantity is the distance between two points, the norm of one point, or
//! the dot product of two points.
//!
//! The strategy can also add a shared power `u = pow(c / q, m)` of a
//! quantity `q` to the trunk, and add `a0 + b * (u^2 + p * u)` to the
//! output. The Lennard-Jones potential `4 * e * (pow(s / r, 12) -
//! pow(s / r, 6))` has this form with `u = pow(s / r, 6)`. The constants `c`
//! and `b` each occur one time, so the `Dependence` strategy can make each
//! of them depend on a category, for example as a sum or a product of one
//! embedding for each of two atom types.
//!
//! A point is a group of real input columns whose names differ only in the
//! axis letter, for example `x1`, `y1` and `z1`. These quantities are common
//! in physical data. The search cannot easily find them with random edits,
//! because one part of the sum explains little of the output.

use std::collections::BTreeSet;

use minicas::core::ast::{Binary, Node};
use rand::seq::IndexedRandom;

use super::{Context, Offspring};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::all_values;
use crate::expr::constant;
use crate::rng::SearchRng;

/// The axis letters of a point, in order.
const AXES: [char; 3] = ['x', 'y', 'z'];

/// The exponents of the powers of the quantity that the strategy tries.
const EXPONENTS: [i32; 6] = [1, -1, -2, -3, -6, -12];

/// The exponents `m` of the shared powers `pow(c / q, m)`.
const SHARED_EXPONENTS: [i32; 4] = [1, 2, 3, 6];

/// A point: the names of the real input columns of its coordinates, in the
/// order of [`AXES`]. A point has two or three coordinates.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Point(Vec<String>);

impl Point {
    /// Returns the coordinate columns of the point.
    fn coordinates(&self) -> &[String] {
        &self.0
    }
}

/// Returns the points of the real input columns `reals`. A point is a
/// prefix and a suffix for which the columns `{prefix}x{suffix}` and
/// `{prefix}y{suffix}` exist. The column `{prefix}z{suffix}` is the third
/// coordinate if it exists.
pub(crate) fn points(reals: &[String]) -> Vec<Point> {
    let present: BTreeSet<&str> = reals.iter().map(String::as_str).collect();
    let keys: BTreeSet<(&str, &str)> = reals
        .iter()
        .flat_map(|name| {
            name.char_indices()
                .filter(|(_, c)| AXES.contains(c))
                .map(move |(i, c)| (&name[..i], &name[i + c.len_utf8()..]))
        })
        .collect();
    keys.into_iter()
        .map(|(prefix, suffix)| {
            let coordinates: Vec<String> = AXES
                .iter()
                .map(|axis| format!("{prefix}{axis}{suffix}"))
                .take_while(|name| present.contains(name.as_str()))
                .collect();
            Point(coordinates)
        })
        .filter(|point| point.coordinates().len() >= 2)
        .collect()
}

/// Returns the sum of `f(a, b)` over the coordinates of the two points.
/// The points have the same number of coordinates.
fn sum_over(a: &Point, b: &Point, f: impl Fn(Node, Node) -> Node) -> Node {
    a.coordinates()
        .iter()
        .zip(b.coordinates())
        .map(|(a, b)| f(Node::var(a.as_str()), Node::var(b.as_str())))
        .reduce(|sum, term| Binary::add(sum, term).into())
        .expect("a point has at least two coordinates")
}

/// Returns the expression of the norm of the point.
fn norm(a: &Point) -> Node {
    let squares = sum_over(a, a, |x, _| Binary::pow(x, Node::constant(2)).into());
    Binary::root(squares, Node::constant(2)).into()
}

/// Returns the expression of the dot product of the two points.
fn dot(a: &Point, b: &Point) -> Node {
    sum_over(a, b, |x, y| Binary::mul(x, y).into())
}

/// Returns the expression of the distance between the two points.
fn distance(a: &Point, b: &Point) -> Node {
    let squares = a
        .coordinates()
        .iter()
        .zip(b.coordinates())
        .map(|(a, b)| {
            let difference = Binary::sub(Node::var(b.as_str()), Node::var(a.as_str()));
            Node::from(Binary::pow(difference, Node::constant(2)))
        })
        .reduce(|sum, square| Binary::add(sum, square).into())
        .expect("a point has at least two coordinates");
    Binary::root(squares, Node::constant(2)).into()
}

/// The way a choice uses the power of the distance in the output.
#[derive(Debug, Clone, Copy)]
enum Use {
    /// The output times the power.
    Factor,
    /// The output plus a multiple of the power.
    Term,
}

/// One way to use a quantity: the trunk and the new output expression of
/// the new candidate, and the sum of the squared residuals of the output
/// before the post-processing.
struct Choice {
    /// The trunk of the new candidate.
    trunk: Vec<Node>,
    /// The new output expression.
    output: Node,
    /// The sum of the squared residuals of the new output.
    squares: f64,
}

/// Returns the expressions of the quantities of the points: the distance
/// and the dot product of each pair of points with the same number of
/// coordinates, and the norm of each point.
fn quantities(points: &[Point]) -> Vec<Node> {
    let pairs = points
        .iter()
        .enumerate()
        .flat_map(|(i, a)| points[i + 1..].iter().map(move |b| (a, b)))
        .filter(|(a, b)| a.coordinates().len() == b.coordinates().len());
    pairs
        .flat_map(|(a, b)| [distance(a, b), dot(a, b)])
        .chain(points.iter().map(norm))
        .collect()
}

/// Returns `pow(t * scale, exponent)`, where `t` is the trunk variable with
/// the name.
fn power(name: &str, scale: f64, exponent: i32) -> Node {
    let scaled = Binary::mul(Node::var(name), constant(scale));
    Binary::pow(scaled, Node::constant(exponent)).into()
}

/// The data of one output that each choice uses.
struct Data<'a> {
    /// The trunk of the new candidate.
    trunk: &'a [Node],
    /// The output expression.
    output: &'a Node,
    /// The name of the trunk variable of the quantity.
    name: &'a str,
    /// The mean of the absolute value of the quantity.
    mean: f64,
    /// The targets of the output.
    targets: &'a [f64],
    /// The residuals of the output: the target minus the value.
    residuals: &'a [f64],
    /// The sum of the squares of the residuals.
    current: f64,
}

/// Returns the sum of the squares of the values.
fn sum_of_squares(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(|v| v * v).sum()
}

impl Data<'_> {
    /// Returns the choice with the new output and the sum of its squared
    /// residuals, or `None` if the sum is not less than the sum of the
    /// squared residuals of the output at present.
    fn improved(&self, squares: f64, output: impl FnOnce() -> Node) -> Option<Choice> {
        (squares < self.current).then(|| Choice {
            trunk: self.trunk.to_vec(),
            output: output(),
            squares,
        })
    }

    /// Returns the choice for the use and the exponent, with the constants
    /// of the least squares fit, or `None` if the fit has no valid result
    /// or does not decrease the squared residuals. `g` is the value of
    /// `pow(d / mean, exponent)` for each row, where `d` is the quantity.
    fn choice(&self, kind: Use, exponent: i32, g: &[f64]) -> Option<Choice> {
        match kind {
            Use::Term => {
                // The fit of `residual ≈ c * g`.
                let (rg, gg) = self
                    .residuals
                    .iter()
                    .zip(g)
                    .fold((0.0, 0.0), |(rg, gg), (r, g)| (rg + r * g, gg + g * g));
                let c = rg / gg;
                if !c.is_finite() {
                    return None;
                }
                let squares = sum_of_squares(self.residuals.iter().zip(g).map(|(r, g)| r - c * g));
                self.improved(squares, || {
                    self.output.clone() + constant(c) * power(self.name, 1.0 / self.mean, exponent)
                })
            }
            Use::Factor => {
                // The fit of `target ≈ a * value * g`. `a` moves into the
                // scale of the quantity, because `a * pow(s * t, k)` is equal
                // to `pow(s * a^(1/k) * t, k)`. A negative `a` has a real
                // root only for an odd `k`.
                let products: Vec<f64> = self
                    .targets
                    .iter()
                    .zip(self.residuals)
                    .zip(g)
                    .map(|((y, r), g)| (y - r) * g)
                    .collect();
                let (yp, pp) = self
                    .targets
                    .iter()
                    .zip(&products)
                    .fold((0.0, 0.0), |(yp, pp), (y, p)| (yp + y * p, pp + p * p));
                let a = yp / pp;
                let root = a.abs().powf(1.0 / f64::from(exponent)) / self.mean;
                let scale = if a > 0.0 { root } else { -root };
                let real = a > 0.0 || (a < 0.0 && exponent % 2 != 0);
                if !(real && scale.is_finite() && scale != 0.0) {
                    return None;
                }
                let squares =
                    sum_of_squares(self.targets.iter().zip(&products).map(|(y, p)| y - a * p));
                self.improved(squares, || {
                    self.output.clone() * power(self.name, scale, exponent)
                })
            }
        }
    }
}

/// Returns the choices with the quantity `expression` in the trunk and a
/// power of it in the output at `output`, for each exponent of
/// [`EXPONENTS`]. Returns `None` if the trunk is full or the quantity has no
/// value for a row.
fn powers(
    member: &Scored,
    expression: &Node,
    output: usize,
    ctx: &Context<'_>,
) -> Option<Vec<Choice>> {
    let candidate = member.candidate();
    let (trunk, index) = with_trunk(candidate, expression, ctx)?;
    let batches = ctx.evaluation.batches(candidate).ok()?;
    let batch = &batches[output];
    let targets = batch.targets()?;
    let d = all_values(expression, batch)?;
    let mean = d.iter().map(|d| d.abs()).sum::<f64>() / d.len() as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    let name = trunk_name(index);
    let residuals = member.analysis.residuals(output);
    let data = Data {
        trunk: &trunk,
        output: &candidate.outputs()[output],
        name: &name,
        mean,
        targets,
        residuals,
        current: sum_of_squares(residuals.iter().copied()),
    };
    let choices = EXPONENTS
        .iter()
        .flat_map(|exponent| {
            let g: Vec<f64> = d.iter().map(|d| (d / mean).powi(*exponent)).collect();
            let finite = g.iter().all(|g| g.is_finite());
            [Use::Factor, Use::Term]
                .into_iter()
                .filter(|_| finite)
                .filter_map(|kind| data.choice(kind, *exponent, &g))
                .collect::<Vec<_>>()
        })
        .collect();
    Some(choices)
}

/// Returns the trunk with the expression added, or with the index of an
/// equal trunk expression, and the index. Returns `None` if the trunk is
/// full.
fn with_trunk(
    candidate: &Candidate,
    expression: &Node,
    ctx: &Context<'_>,
) -> Option<(Vec<Node>, usize)> {
    match candidate.trunk().iter().position(|t| t == expression) {
        Some(index) => Some((candidate.trunk().to_vec(), index)),
        None if candidate.trunk().len() < ctx.options.max_trunk => {
            let trunk = candidate.trunk_with(expression.clone());
            Some((trunk, candidate.trunk().len()))
        }
        None => None,
    }
}

/// Returns the least squares fit `(a0, a, b)` of `r ≈ a0 + a * u + b * u^2`
/// and the sum of the squared errors, or `None` if the fit has no finite
/// result. The fit of `a` and `b` uses the values minus their means, so
/// `a0` comes from the means.
fn quadratic_fit(u: &[f64], r: &[f64]) -> Option<(f64, f64, f64, f64)> {
    let count = u.len() as f64;
    let mean = |values: &mut dyn Iterator<Item = f64>| values.sum::<f64>() / count;
    let (mu, mu2, mr) = (
        mean(&mut u.iter().copied()),
        mean(&mut u.iter().map(|u| u * u)),
        mean(&mut r.iter().copied()),
    );
    let (s11, s12, s22, s1r, s2r) = u.iter().zip(r).fold(
        (0.0, 0.0, 0.0, 0.0, 0.0),
        |(s11, s12, s22, s1r, s2r), (u, r)| {
            let (x, y, z) = (u - mu, u * u - mu2, r - mr);
            (
                s11 + x * x,
                s12 + x * y,
                s22 + y * y,
                s1r + x * z,
                s2r + y * z,
            )
        },
    );
    let determinant = s11 * s22 - s12 * s12;
    let a = (s1r * s22 - s2r * s12) / determinant;
    let b = (s2r * s11 - s1r * s12) / determinant;
    let a0 = mr - a * mu - b * mu2;
    let squares = u
        .iter()
        .zip(r)
        .map(|(u, r)| (r - a0 - a * u - b * u * u).powi(2))
        .sum();
    (a0.is_finite() && a.is_finite() && b.is_finite() && determinant > 0.0)
        .then_some((a0, a, b, squares))
}

/// Returns the choices with a shared power `u = pow(c / q, m)` of the
/// quantity `q` in the trunk and `a0 + b * (u^2 + p * u)` added to the
/// output at `output`, for each exponent of [`SHARED_EXPONENTS`]. `c` is the mean of
/// the absolute value of `q`, so `u` is near 1. Returns `None` if the
/// quantity has no value for a row.
fn shared_powers(
    member: &Scored,
    quantity: &Node,
    output: usize,
    ctx: &Context<'_>,
) -> Option<Vec<Choice>> {
    let candidate = member.candidate();
    let batches = ctx.evaluation.batches(candidate).ok()?;
    let q = all_values(quantity, &batches[output])?;
    let c = q.iter().map(|q| q.abs()).sum::<f64>() / q.len() as f64;
    if !(c > 0.0 && c.is_finite()) {
        return None;
    }
    let residuals = member.analysis.residuals(output);
    let current = sum_of_squares(residuals.iter().copied());
    let choices = SHARED_EXPONENTS
        .iter()
        .filter_map(|m| {
            let u: Vec<f64> = q.iter().map(|q| (c / q).powi(*m)).collect();
            if !u.iter().all(|u| u.is_finite()) {
                return None;
            }
            let (a0, a, b, squares) = quadratic_fit(&u, residuals)?;
            if squares >= current {
                return None;
            }
            let shared = Binary::pow(
                Binary::div(constant(c), quantity.clone()),
                Node::constant(*m),
            );
            let (trunk, index) = with_trunk(candidate, &shared.into(), ctx)?;
            let name = trunk_name(index);
            let variable = || Node::var(name.as_str());
            let square = Binary::pow(variable(), Node::constant(2));
            // The bracket is `b * (u^2 + p * u)` with `p = a / b`. The factor
            // `b` occurs one time, so the `Dependence` strategy can make the
            // scale of both terms depend on a category. The offset is outside
            // the bracket, so that a scale of the bracket does not scale it.
            if b == 0.0 {
                return None;
            }
            let inner = Node::from(square) + constant(a / b) * variable();
            let bracket = constant(b) * inner;
            let node = &candidate.outputs()[output];
            Some(Choice {
                trunk,
                output: node.clone() + constant(a0) + bracket,
                squares,
            })
        })
        .collect();
    Some(choices)
}

/// Returns candidates with a quantity of the points in the trunk and a power
/// of it in a random output. The candidate keeps a trunk expression of the
/// same quantity if it has one. The strategy tries each quantity, with each
/// exponent of [`EXPONENTS`] as a factor of the output and as a new term.
/// It returns the choices with the lowest loss, if the loss is lower than
/// the loss of the output. The fit of each choice has a closed form, so the
/// strategy can try all of them.
///
/// Returns no candidate if the table has no point, or if the trunk is full.
pub(super) fn propose(
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Vec<Offspring>> {
    let candidate = member.candidate();
    let outputs: Vec<usize> = (0..candidate.outputs().len()).collect();
    let output = *outputs.choose(rng)?;
    let quantities = quantities(&ctx.variables.points);
    let choices = |find: fn(&Scored, &Node, usize, &Context<'_>) -> Option<Vec<Choice>>| {
        quantities
            .iter()
            .filter_map(move |quantity| find(member, quantity, output, ctx))
            .flatten()
    };
    let mut found: Vec<Choice> = choices(powers).chain(choices(shared_powers)).collect();
    found.sort_by(|a, b| a.squares.total_cmp(&b.squares));
    let offspring = found
        .into_iter()
        .take(ctx.options.proposals_per_strategy)
        .map(|choice| {
            let mut outputs = candidate.outputs().to_vec();
            outputs[output] = choice.output;
            Offspring::normal(candidate.with_parts(choice.trunk, outputs))
        })
        .collect();
    Some(offspring)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn finds_points_from_the_names_of_the_columns() {
        let found = points(&names(&[
            "x1", "y1", "z1", "x2", "y2", "z2", "ax", "ay", "q",
        ]));
        let expected = [
            Point(names(&["x1", "y1", "z1"])),
            Point(names(&["x2", "y2", "z2"])),
            Point(names(&["ax", "ay"])),
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn a_column_with_no_partner_is_not_a_point() {
        assert!(points(&names(&["x", "z", "zeta", "xy"])).is_empty());
    }
}
