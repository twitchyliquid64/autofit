//! The `SlotProducts` strategy adds the product of two slot sums to an
//! output.
//!
//! A slot sum is one sum over the slots of a row, so it cannot give a
//! term that depends on two slots together. The product of two slot sums
//! is the sum over each pair of slots of the product of their values. For
//! a table with the unit vector `(ux, uy, uz)` of each slot, the sum of
//! `f(r) * ux * ux` times the sum of `g(r) * ux`, plus the same products
//! with `uy` and `uz` in the second place, is the sum over the pairs of
//! slots of `f(r_i) * g(r_j) * ux_i * cos(angle)`: a term with the angle
//! between two slots. The strategy fits each product of two simple slot
//! sums to the residuals of an output and adds one of them.

use minicas::core::ast::{Binary, Node};

use super::sample::{MAX_FIT_ROWS, select, spaced_rows};
use super::slots::{
    RealStem, Selector, choice_weights, divisible, embedding, real_stems, row_selectors,
};
use super::{Context, pick_index};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::expr::constant;
use crate::linalg::dot;
use crate::rng::SearchRng;

/// A function of one real stem `s` with no coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Power {
    /// `1`.
    One,
    /// `s`.
    Linear,
    /// `1 / s`.
    Inverse,
    /// `1 / s^2`.
    InverseSquare,
    /// `1 / s^6`.
    InverseSixth,
}

impl Power {
    /// Each power of a stem.
    const OF_STEM: [Power; 4] = [
        Power::Linear,
        Power::Inverse,
        Power::InverseSquare,
        Power::InverseSixth,
    ];

    /// Returns the value of the function.
    fn of(self, s: f64) -> f64 {
        match self {
            Self::One => 1.0,
            Self::Linear => s,
            Self::Inverse => 1.0 / s,
            Self::InverseSquare => 1.0 / (s * s),
            Self::InverseSixth => 1.0 / (s * s).powi(3),
        }
    }
}

/// A slot sum with no constant: a power of one stem times at most two
/// other stems.
#[derive(Clone)]
struct Factor<'a> {
    power: Power,
    /// The stem of the power, or `None` for [`Power::One`].
    of: Option<&'a RealStem<'a>>,
    /// The stems that multiply the power.
    weights: Vec<&'a RealStem<'a>>,
}

impl Factor<'_> {
    /// Returns the sum over the slots for each of the rows.
    fn values(&self, rows: &[usize]) -> Vec<f64> {
        let slots = self
            .of
            .into_iter()
            .chain(self.weights.iter().copied())
            .next()
            .map_or(0, |stem| stem.slots.len());
        rows.iter()
            .map(|row| {
                (0..slots)
                    .map(|slot| {
                        let power = self.of.map_or(1.0, |s| self.power.of(s.slots[slot][*row]));
                        self.weights
                            .iter()
                            .fold(power, |value, w| value * w.slots[slot][*row])
                    })
                    .sum()
            })
            .collect()
    }

    /// Returns the expression of the slot sum.
    fn node(&self) -> Node {
        let s = || Node::var(self.of.expect("a power of a stem has the stem").name);
        let pow = |exponent: i64| -> Node { Binary::pow(s(), Node::constant(exponent)).into() };
        let weights = self
            .weights
            .iter()
            .map(|w| Node::var(w.name))
            .reduce(|product, w| Binary::mul(product, w).into());
        let times = |node: Node| match weights.clone() {
            Some(weights) => Binary::mul(node, weights).into(),
            None => node,
        };
        let over = |divisor: Node| -> Node {
            Binary::div(
                weights.clone().unwrap_or_else(|| Node::constant(1)),
                divisor,
            )
            .into()
        };
        match self.power {
            Power::One => weights
                .clone()
                .expect("a factor with no stem of a power has a weight"),
            Power::Linear => times(s()),
            Power::Inverse => over(s()),
            Power::InverseSquare => over(pow(2)),
            Power::InverseSixth => over(pow(6)),
        }
    }
}

/// Returns each factor with at most `max_weights` stems that multiply the
/// power. A power that divides by a stem needs a stem with no value near
/// zero. A stem with a value near zero is only a weight: its powers are
/// the weights again, or they are not finite.
fn factors<'a>(reals: &'a [RealStem<'a>], max_weights: usize) -> Vec<Factor<'a>> {
    let powers = std::iter::once((Power::One, None)).chain(
        reals
            .iter()
            .filter(|stem| divisible(stem))
            .flat_map(|stem| Power::OF_STEM.map(|power| (power, Some(stem)))),
    );
    powers
        .flat_map(|(power, of)| {
            let others: Vec<&RealStem<'_>> = reals
                .iter()
                .filter(|stem| of.is_none_or(|of| of.name != stem.name))
                .collect();
            // No weight, each stem, and each pair of stems. A pair can
            // have one stem two times.
            let single = others.iter().map(|w| vec![*w]);
            let pairs = others
                .iter()
                .enumerate()
                .flat_map(|(i, a)| others[i..].iter().map(move |b| vec![*a, *b]));
            std::iter::once(Vec::new())
                .chain(single)
                .chain(pairs)
                .filter(|weights| weights.len() <= max_weights)
                .map(|weights| Factor { power, of, weights })
                .collect::<Vec<_>>()
        })
        // The sum of 1 over the slots is the same for each row.
        .filter(|factor| !(factor.power == Power::One && factor.weights.is_empty()))
        .collect()
}

/// Returns the coefficient of the product for each variant of the
/// selector, or one coefficient with no selector, and the part of
/// `squares` that the fit removes. `product` and `targets` have one value
/// for each of the rows. A variant with no row has the coefficient 0.
fn fit(
    product: &[f64],
    targets: &[f64],
    rows: &[usize],
    selector: Option<&Selector<'_>>,
    squares: f64,
) -> (Vec<f64>, f64) {
    let groups = selector.map_or(1, |s| s.ty.len());
    // For each group, the sum of the squares of the product and the sum
    // of the product times the target.
    let mut sums = vec![(0.0, 0.0); groups];
    product
        .iter()
        .zip(targets)
        .zip(rows)
        .for_each(|((p, y), row)| {
            let group = selector.map_or(0, |s| s.slots[0][*row]);
            sums[group].0 += p * p;
            sums[group].1 += p * y;
        });
    let coefficients: Vec<f64> = sums
        .iter()
        .map(|(pp, py)| if *pp > 0.0 { py / pp } else { 0.0 })
        .collect();
    let removed: f64 = sums
        .iter()
        .zip(&coefficients)
        .map(|((_, py), c)| c * py)
        .sum();
    let gain = removed / squares;
    if gain.is_finite() && coefficients.iter().all(|c| c.is_finite()) {
        (coefficients, gain)
    } else {
        (coefficients, 0.0)
    }
}

/// The `SlotProducts` strategy. Returns the candidate with two new slot
/// sums `ta` and `tb` and the term `c * ta * tb` added to the output.
/// Returns `None` if the table has no slots, the trunk has no room, or no
/// product decreases the residuals of the output.
///
/// `ta` is a power of a stem times at most two other stems, and `tb` is a
/// power of a stem times at most one other stem. `c` is a constant, or an
/// embedding over a category column of the row. The strategy fits `c` for
/// each product to the residuals, on at most [`MAX_FIT_ROWS`] rows, and
/// chooses one product at random with the weights of [`choice_weights`].
pub(super) fn propose(
    member: &Scored,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
    let table = ctx.evaluation.table();
    table.slot_count()?;
    if candidate.trunk().len() + 2 > ctx.options.max_trunk {
        return None;
    }
    let rows: Vec<usize> = spaced_rows(table.rows(), MAX_FIT_ROWS).collect();
    let residuals = select(member.analysis.residuals(output), &rows);
    let squares = dot(&residuals, &residuals);
    if squares.is_nan() || squares <= 0.0 {
        return None;
    }
    let reals = real_stems(table);
    let row_selectors = row_selectors(table);
    let selectors: Vec<Option<&Selector<'_>>> = std::iter::once(None)
        .chain(row_selectors.iter().map(Some))
        .collect();
    let left = factors(&reals, 2);
    // The positions in `left` of the factors with at most one weight.
    let right: Vec<usize> = left
        .iter()
        .enumerate()
        .filter(|(_, factor)| factor.weights.len() <= 1)
        .map(|(position, _)| position)
        .collect();
    let values: Vec<Vec<f64>> = left.iter().map(|factor| factor.values(&rows)).collect();
    // Each product one time: `a * b` and `b * a` are the same if `a` is
    // also a second factor.
    let wide: Vec<bool> = left.iter().map(|factor| factor.weights.len() > 1).collect();
    let pairs = (0..left.len()).flat_map(|a| {
        let (right, wide) = (&right, &wide);
        right
            .iter()
            .filter(move |b| **b >= a || wide[a])
            .map(move |b| (a, *b))
    });
    let choices: Vec<(usize, usize, usize)> = pairs
        .flat_map(|(a, b)| (0..selectors.len()).map(move |selector| (a, b, selector)))
        .collect();
    let mut product = vec![0.0; rows.len()];
    let fits: Vec<(Vec<f64>, f64)> = choices
        .iter()
        .map(|(a, b, selector)| {
            product
                .iter_mut()
                .zip(values[*a].iter().zip(&values[*b]))
                .for_each(|(p, (x, y))| *p = x * y);
            fit(&product, &residuals, &rows, selectors[*selector], squares)
        })
        .collect();
    let gains: Vec<f64> = fits.iter().map(|(_, gain)| *gain).collect();
    let weights = choice_weights(&gains);
    if !weights.iter().any(|weight| *weight > 0.0) {
        return None;
    }
    let chosen = pick_index(rng, &weights)?;
    let (a, b, selector) = choices[chosen];
    let coefficients = &fits[chosen].0;
    let selection: Vec<&Selector<'_>> = selectors[selector].into_iter().collect();
    let coefficient = embedding(&selection, &|group| constant(coefficients[group]))?;
    let first = candidate.trunk().len();
    let term: Node = Binary::mul(
        Binary::mul(coefficient, Node::var(trunk_name(first))),
        Node::var(trunk_name(first + 1)),
    )
    .into();
    let trunk = candidate
        .trunk()
        .iter()
        .cloned()
        .chain([left[a].node(), left[b].node()])
        .collect();
    let mut outputs = candidate.outputs().to_vec();
    outputs[output] = Binary::add(outputs[output].clone(), term).into();
    Some(candidate.with_parts(trunk, outputs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::Evaluation;
    use crate::mutate::Variables;
    use crate::objective::NodeCountPenalty;
    use crate::strategy::StrategyOptions;
    use crate::table::{Table, slot_table};

    /// Returns a table with 4 slots, the stems `r` (0.8 to 4) and `u` (-1
    /// to 1), and the category column `c` of the row. The output `y` is
    /// `scale(c)` times the sum of `u / r^2` times the sum of `r * u`.
    fn product_table(scale: impl Fn(&str) -> f64) -> Table {
        let value = |i: usize| (i * 37 % 101) as f64 / 101.0;
        let lines: Vec<String> = (0..120)
            .map(|row| {
                let slots: Vec<(f64, f64)> = (0..4)
                    .map(|slot| {
                        let i = 4 * row + slot;
                        (0.8 + 3.2 * value(i), 2.0 * value(i + 50) - 1.0)
                    })
                    .collect();
                let c = if row % 3 == 0 { "P" } else { "Q" };
                let first: f64 = slots.iter().map(|(r, u)| u / (r * r)).sum();
                let second: f64 = slots.iter().map(|(r, u)| r * u).sum();
                let cells: Vec<String> = slots.iter().map(|(r, u)| format!("{r},{u}")).collect();
                format!("{},{c},{}", cells.join(","), scale(c) * first * second)
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            slots: vec!["r".to_string(), "u".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("r1,u1,r2,u2,r3,u3,r4,u4,c,y\n{}", lines.join("\n"));
        read_csv(text.as_bytes(), &options).unwrap()
    }

    /// Returns the result of the strategy for the candidate of the text,
    /// for each of 20 seeds.
    fn propose_all(table: &Table, text: &str) -> Vec<Candidate> {
        let evaluation = Evaluation::new(table);
        let objective = NodeCountPenalty::default();
        let candidate = Candidate::parse(text, table).unwrap();
        let member = Scored::new(
            candidate.clone(),
            evaluation.evaluate(&candidate).unwrap(),
            &objective,
        );
        let ctx = Context {
            evaluation: &evaluation,
            whole: &evaluation,
            objective: &objective,
            population: &[],
            options: &StrategyOptions::default(),
            variables: &Variables::of(table),
        };
        (0..20)
            .filter_map(|seed| propose(&member, 0, &ctx, &mut SearchRng::seed_from_u64(seed)))
            .collect()
    }

    /// Returns the lowest loss of the candidates.
    fn best_loss(table: &Table, results: &[Candidate]) -> f64 {
        let evaluation = Evaluation::new(table);
        results
            .iter()
            .map(|result| evaluation.loss(result).unwrap().total())
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn finds_the_product_of_two_slot_sums() {
        let table = product_table(|_| 0.7);
        let results = propose_all(&table, "y = 0");
        assert!(!results.is_empty());
        results.iter().for_each(|result| {
            assert_eq!(result.trunk().len(), 2, "{result}");
            assert!(result.trunk().iter().all(|node| table.uses_stem(node)));
        });
        let best = best_loss(&table, &results);
        assert!(best < 1e-12, "the best loss is {best}");
    }

    #[test]
    fn finds_a_coefficient_for_each_variant_of_a_column_of_the_row() {
        let table = product_table(|c| if c == "P" { 0.7 } else { -1.5 });
        let best = best_loss(&table, &propose_all(&table, "y = 0"));
        assert!(best < 1e-12, "the best loss is {best}");
    }

    #[test]
    fn does_not_apply_to_a_table_with_no_slots() {
        let table = slot_table(20).with_slots::<&str>(&[]).unwrap();
        assert!(propose_all(&table, "y = x / 2").is_empty());
    }
}
