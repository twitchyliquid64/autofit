//! The `Geometry` strategy: add a geometric quantity of the points of the
//! table as a trunk expression, and use a power of it in an output. The
//! quantity is the distance between two points, the norm of one point, or
//! the dot product of two points.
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
use crate::evaluate::values;
use crate::mutate::constant;
use crate::rng::SearchRng;

/// The axis letters of a point, in order.
const AXES: [char; 3] = ['x', 'y', 'z'];

/// The exponents of the powers of the quantity that the strategy tries.
const EXPONENTS: [i32; 6] = [1, -1, -2, -3, -6, -12];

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

/// One way to use the distance: the new output expression and the sum of
/// its squared residuals before the post-processing.
struct Choice {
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
}

impl Data<'_> {
    /// Returns the choice for the use and the exponent, with the constants
    /// of the least squares fit, or `None` if the fit has no valid result.
    /// `g` is the value of `pow(d / mean, exponent)` for each row, where
    /// `d` is the quantity.
    fn choice(&self, kind: Use, exponent: i32, g: &[f64]) -> Option<Choice> {
        let sum_of_squares =
            |errors: &mut dyn Iterator<Item = f64>| -> f64 { errors.map(|e| e * e).sum() };
        match kind {
            Use::Term => {
                // The fit of `residual ≈ c * g`.
                let (rg, gg) = self
                    .residuals
                    .iter()
                    .zip(g)
                    .fold((0.0, 0.0), |(rg, gg), (r, g)| (rg + r * g, gg + g * g));
                let c = rg / gg;
                let term = Binary::mul(constant(c), power(self.name, 1.0 / self.mean, exponent));
                c.is_finite().then(|| Choice {
                    output: Binary::add(self.output.clone(), term).into(),
                    squares: sum_of_squares(
                        &mut self.residuals.iter().zip(g).map(|(r, g)| r - c * g),
                    ),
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
                (real && scale.is_finite() && scale != 0.0).then(|| Choice {
                    output: Binary::mul(self.output.clone(), power(self.name, scale, exponent))
                        .into(),
                    squares: sum_of_squares(
                        &mut self.targets.iter().zip(&products).map(|(y, p)| y - a * p),
                    ),
                })
            }
        }
    }
}

/// Returns the choices for one quantity in a random output, with the trunk
/// of the new candidate, or nothing if the trunk is full or the quantity has
/// no use. `output` is the index of the output.
fn choices_for(
    member: &Scored,
    expression: &Node,
    output: usize,
    ctx: &Context<'_>,
) -> Option<(Vec<Node>, Vec<Choice>)> {
    let candidate = member.candidate();
    let (index, trunk) = match candidate.trunk().iter().position(|t| t == expression) {
        Some(index) => (index, candidate.trunk().to_vec()),
        None if candidate.trunk().len() < ctx.options.max_trunk => {
            let trunk = candidate
                .trunk()
                .iter()
                .cloned()
                .chain([expression.clone()]);
            (candidate.trunk().len(), trunk.collect())
        }
        None => return None,
    };
    let batches = ctx.evaluation.batches(candidate).ok()?;
    let batch = &batches[output];
    let targets = batch.targets()?;
    let d: Vec<f64> = values(expression, batch)
        .into_iter()
        .collect::<Option<_>>()?;
    let mean = d.iter().map(|d| d.abs()).sum::<f64>() / d.len() as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    let residuals = member.analysis.residuals(output);
    let current: f64 = residuals.iter().map(|r| r * r).sum();
    let name = trunk_name(index);
    let data = Data {
        output: &candidate.outputs()[output],
        name: &name,
        mean,
        targets,
        residuals,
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
        .filter(|choice| choice.squares < current)
        .collect();
    Some((trunk, choices))
}

/// Returns candidates with a quantity of the points in the trunk and a power
/// of it in a random output. The candidate keeps a trunk expression of the
/// same quantity if it has one. The strategy tries each quantity, with each
/// exponent of [`EXPONENTS`] as a factor of the output and as a new term.
/// It returns the choices with the lowest loss, if the loss is lower than
/// the loss of the output. The fit of each choice has a closed form, so the
/// strategy can try all of them.
///
/// Returns nothing if the table has no point, or if the trunk is full.
pub(super) fn propose(member: &Scored, ctx: &Context<'_>, rng: &mut SearchRng) -> Vec<Offspring> {
    let candidate = member.candidate();
    let outputs: Vec<usize> = (0..candidate.outputs().len()).collect();
    let Some(&output) = outputs.choose(rng) else {
        return Vec::new();
    };
    let mut found: Vec<(Vec<Node>, Choice)> = quantities(&ctx.variables.points)
        .iter()
        .filter_map(|expression| choices_for(member, expression, output, ctx))
        .flat_map(|(trunk, choices)| {
            choices
                .into_iter()
                .map(move |choice| (trunk.clone(), choice))
        })
        .collect();
    found.sort_by(|a, b| a.1.squares.total_cmp(&b.1.squares));
    found
        .into_iter()
        .take(ctx.options.proposals_per_strategy)
        .map(|(trunk, choice)| {
            let mut outputs = candidate.outputs().to_vec();
            outputs[output] = choice.output;
            Offspring::normal(Candidate::from_parts(
                trunk,
                outputs,
                candidate.shared_names().clone(),
            ))
        })
        .collect()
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
