//! The `Distance` strategy: add the distance between two points of the
//! table as a trunk expression, and use a power of it in an output.
//!
//! A point is a group of real input columns whose names differ only in the
//! axis letter, for example `x1`, `y1` and `z1`. The distance between two
//! points is a common quantity of physical data. The search cannot easily
//! find it with random edits, because a part of the sum of squares explains
//! little of the output.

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

/// The exponents of the powers of the distance that the strategy tries.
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

/// Returns the expression of the distance between the two points. The
/// points have the same number of coordinates.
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
    /// The name of the trunk variable of the distance.
    name: &'a str,
    /// The mean of the distance.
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
    /// `d` is the distance.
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
                // The fit of `target ≈ a * value * g`. A positive `a` moves
                // into the scale of the distance, because `a * pow(s * t, k)`
                // is equal to `pow(s * a^(1/k) * t, k)`.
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
                let scale = a.powf(1.0 / f64::from(exponent)) / self.mean;
                (a > 0.0 && scale.is_finite() && scale > 0.0).then(|| Choice {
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

/// Returns candidates with the distance between two random points in the
/// trunk and a power of it in a random output. The candidate keeps a trunk
/// expression of the same distance if it has one. The strategy tries each
/// exponent of [`EXPONENTS`] as a factor of the output and as a new term,
/// and returns the choices with the lowest loss, if the loss is lower than
/// the loss of the output.
///
/// Returns nothing if the table has fewer than two points with the same
/// number of coordinates, or if the trunk is full.
pub(super) fn propose(member: &Scored, ctx: &Context<'_>, rng: &mut SearchRng) -> Vec<Offspring> {
    let points = &ctx.variables.points;
    let pairs: Vec<(&Point, &Point)> = points
        .iter()
        .enumerate()
        .flat_map(|(i, a)| points[i + 1..].iter().map(move |b| (a, b)))
        .filter(|(a, b)| a.coordinates().len() == b.coordinates().len())
        .collect();
    let Some((a, b)) = pairs.choose(rng) else {
        return Vec::new();
    };
    let candidate = member.candidate();
    let expression = distance(a, b);
    let (index, trunk) = match candidate.trunk().iter().position(|t| *t == expression) {
        Some(index) => (index, candidate.trunk().to_vec()),
        None if candidate.trunk().len() < ctx.options.max_trunk => {
            let trunk = candidate
                .trunk()
                .iter()
                .cloned()
                .chain([expression.clone()]);
            (candidate.trunk().len(), trunk.collect())
        }
        None => return Vec::new(),
    };
    let outputs: Vec<usize> = (0..candidate.outputs().len()).collect();
    let Some(&output) = outputs.choose(rng) else {
        return Vec::new();
    };
    let Ok(batches) = ctx.evaluation.batches(candidate) else {
        return Vec::new();
    };
    let batch = &batches[output];
    let (Some(targets), Some(d)) = (
        batch.targets(),
        values(&expression, batch)
            .into_iter()
            .collect::<Option<Vec<f64>>>(),
    ) else {
        return Vec::new();
    };
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return Vec::new();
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
    let mut choices: Vec<Choice> = EXPONENTS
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
    choices.sort_by(|a, b| a.squares.total_cmp(&b.squares));
    choices
        .into_iter()
        .take(ctx.options.proposals_per_strategy)
        .map(|choice| {
            let mut outputs = candidate.outputs().to_vec();
            outputs[output] = choice.output;
            let changed =
                Candidate::from_parts(trunk.clone(), outputs, candidate.shared_names().clone());
            Offspring::normal(changed)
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
