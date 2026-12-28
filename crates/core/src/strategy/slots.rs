//! The `Slots` strategy: adds a slot sum to an output.
//!
//! A slot sum is a trunk expression that uses the stems of the table. Its
//! value for a row is the sum of its values for each slot of the row. The
//! strategy fits slot sums of a few simple forms to the residuals of an
//! output by linear least squares, and adds one of them to the output.

use minicas::core::EnumTy;
use minicas::core::ast::{Binary, Embed, Node};

use super::{Context, pick_index};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::expr::constant;
use crate::linalg::{dot, solve_cholesky};
use crate::rng::SearchRng;
use crate::table::{Stem, Table, Values};

/// The smallest part of the squared residuals that a slot sum must remove.
const MIN_GAIN: f64 = 1e-4;

/// The term that the weight of a shape adds to the part of the squared
/// residuals that stays. It limits the weight of a shape with no error.
const REMAINDER_FLOOR: f64 = 0.01;

/// The smallest absolute value of a stem that a slot sum divides by.
const MIN_DIVISOR: f64 = 1e-6;

/// A function of one real stem `s` that is linear in its coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// `a`.
    Constant,
    /// `a * s`.
    Linear,
    /// `a / s`.
    Inverse,
    /// `a + b * s`.
    Affine,
    /// `a + b / s`.
    AffineInverse,
}

impl Form {
    /// Every form that uses a stem.
    const WITH_STEM: [Form; 4] = [
        Form::Linear,
        Form::Inverse,
        Form::Affine,
        Form::AffineInverse,
    ];

    /// Returns the functions of `s` that the coefficients multiply.
    fn basis(self) -> &'static [fn(f64) -> f64] {
        const ONE: fn(f64) -> f64 = |_| 1.0;
        const SAME: fn(f64) -> f64 = |s| s;
        const INVERSE: fn(f64) -> f64 = |s| 1.0 / s;
        match self {
            Self::Constant => &[ONE],
            Self::Linear => &[SAME],
            Self::Inverse => &[INVERSE],
            Self::Affine => &[ONE, SAME],
            Self::AffineInverse => &[ONE, INVERSE],
        }
    }

    /// Returns true if the form divides by the stem.
    fn divides(self) -> bool {
        matches!(self, Self::Inverse | Self::AffineInverse)
    }

    /// Returns the expression of the form with the coefficients. Each
    /// coefficient is an expression with no stem of the form.
    fn node(self, coefficients: Vec<Node>, stem: Option<&str>) -> Node {
        let s = || Node::var(stem.expect("a form with a stem has the name of the stem"));
        let mut coefficients = coefficients.into_iter();
        let mut next = || {
            coefficients
                .next()
                .expect("one coefficient for each basis function")
        };
        match self {
            Self::Constant => next(),
            Self::Linear => Binary::mul(next(), s()).into(),
            Self::Inverse => Binary::div(next(), s()).into(),
            Self::Affine => {
                let offset = next();
                Binary::add(offset, Binary::mul(next(), s())).into()
            }
            Self::AffineInverse => {
                let offset = next();
                Binary::add(offset, Binary::div(next(), s())).into()
            }
        }
    }
}

/// The values of a real stem: for each slot, the value of each row.
struct RealStem<'a> {
    name: &'a str,
    slots: Vec<&'a [f64]>,
}

/// A category selector of the coefficients of a slot sum.
struct Selector<'a> {
    name: &'a str,
    ty: &'a EnumTy,
    /// For each slot, the index of the variant of each row. A column of
    /// the row has the same indices for each slot.
    slots: Vec<Vec<usize>>,
}

/// The form of a slot sum: `coefficients(selectors) applied to form(of) *
/// weight`, added over the slots.
struct Shape<'a> {
    /// The category selectors of the coefficients, outermost first.
    selectors: Vec<&'a Selector<'a>>,
    form: Form,
    /// The stem of the form, or `None` for [`Form::Constant`].
    of: Option<&'a RealStem<'a>>,
    /// The stem that multiplies the form.
    weight: Option<&'a RealStem<'a>>,
}

impl Shape<'_> {
    /// Returns the number of combinations of the variants of the selectors.
    fn groups(&self) -> usize {
        self.selectors.iter().map(|s| s.ty.len()).product()
    }

    /// Returns the value of each feature for each row. The feature of a
    /// group of variants and a basis function is the sum over the slots
    /// with that group of the basis function times the weight. The order
    /// is each group, and for each group each basis function.
    fn features(&self, rows: usize, slots: usize) -> Vec<Vec<f64>> {
        let basis = self.form.basis();
        let mut features = vec![vec![0.0; rows]; self.groups() * basis.len()];
        for slot in 0..slots {
            for row in 0..rows {
                let group = self
                    .selectors
                    .iter()
                    .fold(0, |group, s| group * s.ty.len() + s.slots[slot][row]);
                let weight = self.weight.map_or(1.0, |w| w.slots[slot][row]);
                let of = self.of.map_or(1.0, |s| s.slots[slot][row]);
                basis.iter().enumerate().for_each(|(b, function)| {
                    features[group * basis.len() + b][row] += function(of) * weight;
                });
            }
        }
        features
    }

    /// Returns the expression of the slot sum with the coefficients, in
    /// the order of [`Shape::features`].
    fn node(&self, coefficients: &[f64]) -> Option<Node> {
        let width = self.form.basis().len();
        // The coefficient of each basis function is an embedding over the
        // selectors, or a constant if there is no selector.
        let coefficient = |b: usize| {
            embedding(&self.selectors, &|group| {
                constant(coefficients[group * width + b])
            })
        };
        let coefficients = (0..width).map(coefficient).collect::<Option<Vec<_>>>()?;
        let form = self.form.node(coefficients, self.of.map(|s| s.name));
        Some(match self.weight {
            Some(weight) => Binary::mul(form, Node::var(weight.name)).into(),
            None => form,
        })
    }
}

/// Returns an embedding over the selectors, outermost first, with the
/// entry of `entry` for each group of variants. With no selector, the
/// result is the entry of group 0.
fn embedding(selectors: &[&Selector<'_>], entry: &dyn Fn(usize) -> Node) -> Option<Node> {
    let Some((first, inner)) = selectors.split_first() else {
        return Some(entry(0));
    };
    let stride: usize = inner.iter().map(|s| s.ty.len()).product();
    let entries = (0..first.ty.len())
        .map(|variant| embedding(inner, &|group| entry(variant * stride + group)))
        .collect::<Option<Vec<_>>>()?;
    Embed::new(first.name, first.ty.clone(), entries)
        .ok()
        .map(Node::from)
}

/// Returns the coefficients of the least squares fit of the features to
/// the targets, and the part of the squared targets that the fit removes.
fn fit(features: &[Vec<f64>], targets: &[f64], squares: f64) -> Option<(Vec<f64>, f64)> {
    let products: Vec<Vec<f64>> = features
        .iter()
        .map(|a| features.iter().map(|b| dot(a, b)).collect())
        .collect();
    let largest = products
        .iter()
        .enumerate()
        .map(|(i, row)| row[i])
        .fold(0.0, f64::max);
    // A group with no row has a zero on the diagonal. The small term keeps
    // the matrix positive definite.
    let damped: Vec<Vec<f64>> = products
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row[i] += 1e-9 * largest.max(1e-300);
            row
        })
        .collect();
    let with_targets: Vec<f64> = features.iter().map(|a| dot(a, targets)).collect();
    let coefficients = solve_cholesky(&damped, &with_targets)?;
    let gain = dot(&coefficients, &with_targets) / squares;
    (gain.is_finite() && coefficients.iter().all(|c| c.is_finite())).then_some((coefficients, gain))
}

/// Returns the real stems of the table.
fn real_stems(table: &Table) -> Vec<RealStem<'_>> {
    table
        .stems()
        .iter()
        .filter_map(|stem| {
            let slots = stem
                .columns()
                .iter()
                .map(|column| match table.inputs()[*column].values() {
                    Values::Real(values) => Some(values.as_slice()),
                    Values::Category { .. } => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some(RealStem {
                name: stem.name(),
                slots,
            })
        })
        .collect()
}

/// Returns the selector of a category stem.
fn stem_selector<'a>(table: &'a Table, stem: &'a Stem) -> Option<Selector<'a>> {
    let ty = stem.ty()?;
    let slots = stem
        .columns()
        .iter()
        .map(|column| match table.inputs()[*column].values() {
            Values::Category { variants, .. } => variants
                .iter()
                .map(|variant| ty.variant(variant.name()).map(|v| v.index()))
                .collect::<Option<Vec<_>>>(),
            Values::Real(_) => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Selector {
        name: stem.name(),
        ty,
        slots,
    })
}

/// Returns the selector of each category column of the table that is not a
/// slot column.
fn row_selectors(table: &Table) -> Vec<Selector<'_>> {
    let slots = table.slot_count().unwrap_or(0);
    table
        .inputs()
        .iter()
        .enumerate()
        .filter(|(index, _)| !table.stems().iter().any(|s| s.columns().contains(index)))
        .filter_map(|(_, input)| match input.values() {
            Values::Category { ty, variants } => Some(Selector {
                name: input.name(),
                ty,
                slots: vec![variants.iter().map(|v| v.index()).collect(); slots],
            }),
            Values::Real(_) => None,
        })
        .collect()
}

/// Returns each shape of slot sum for the selections of selectors and the
/// real stems: each selection, each weight (no stem or one stem) and each
/// form of each other stem. A form that divides by a stem needs a stem
/// with no value near zero.
fn shapes<'a>(
    selections: &'a [Vec<&'a Selector<'a>>],
    reals: &'a [RealStem<'a>],
) -> Vec<Shape<'a>> {
    let divisible = |stem: &RealStem<'_>| {
        stem.slots
            .iter()
            .all(|values| values.iter().all(|v| v.abs() > MIN_DIVISOR))
    };
    selections
        .iter()
        .flat_map(|selectors| {
            std::iter::once(None)
                .chain(reals.iter().map(Some))
                .map(move |weight| (selectors, weight))
        })
        .flat_map(|(selectors, weight)| {
            let with_stem = reals
                .iter()
                .filter(move |of| weight.is_none_or(|w| w.name != of.name))
                .flat_map(|of| Form::WITH_STEM.map(|form| (form, Some(of))));
            std::iter::once((Form::Constant, None))
                .chain(with_stem)
                .map(move |(form, of)| Shape {
                    selectors: selectors.clone(),
                    form,
                    of,
                    weight,
                })
        })
        // A constant with no selector and no weight has the same value for
        // each row.
        .filter(|shape| {
            !(shape.form == Form::Constant && shape.weight.is_none() && shape.selectors.is_empty())
        })
        .filter(|shape| !shape.form.divides() || shape.of.is_some_and(divisible))
        .collect()
}

/// Returns the candidate with a new slot sum added to the output, or
/// `None` if the table has no slots, the trunk is full, or no slot sum
/// decreases the residuals of the output.
///
/// The strategy fits each shape of slot sum to the residuals. It chooses
/// one shape at random. The weight of a shape is the part of the squared
/// residuals that the shape removes, divided by the part that stays plus
/// [`REMAINDER_FLOOR`].
pub(super) fn propose(
    member: &Scored,
    output: usize,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
    let table = ctx.evaluation.table();
    let slots = table.slot_count()?;
    if candidate.trunk().len() >= ctx.options.max_trunk {
        return None;
    }
    let residuals = member.analysis.residuals(output);
    let squares = dot(residuals, residuals);
    if squares.is_nan() || squares <= 0.0 {
        return None;
    }
    let reals = real_stems(table);
    let stem_selectors: Vec<Selector<'_>> = table
        .stems()
        .iter()
        .filter_map(|stem| stem_selector(table, stem))
        .collect();
    let row_selectors = row_selectors(table);
    // No selector, each stem selector, and each row selector with each
    // stem selector.
    let selections: Vec<Vec<&Selector<'_>>> = std::iter::once(Vec::new())
        .chain(stem_selectors.iter().map(|s| vec![s]))
        .chain(
            row_selectors
                .iter()
                .flat_map(|row| stem_selectors.iter().map(move |s| vec![row, s])),
        )
        .collect();
    let shapes = shapes(&selections, &reals);
    let fits: Vec<(Vec<f64>, f64)> = shapes
        .iter()
        .map(|shape| {
            fit(&shape.features(table.rows(), slots), residuals, squares)
                .filter(|(_, gain)| *gain > MIN_GAIN)
                .unwrap_or((Vec::new(), 0.0))
        })
        .collect();
    // A shape that removes almost all of the residuals has a much larger
    // weight than a shape that removes half of them.
    let weights: Vec<f64> = fits
        .iter()
        .map(|(_, gain)| gain / (1.0 - gain.min(1.0) + REMAINDER_FLOOR))
        .collect();
    // With no positive weight, `pick_index` gives each index the same
    // probability. No shape decreases the residuals, so the strategy does
    // not apply.
    if !weights.iter().any(|weight| *weight > 0.0) {
        return None;
    }
    let chosen = pick_index(rng, &weights)?;
    let sum = shapes[chosen].node(&fits[chosen].0)?;
    let name = trunk_name(candidate.trunk().len());
    let changed: Node = Binary::add(candidate.outputs()[output].clone(), Node::var(name)).into();
    let mut outputs = candidate.outputs().to_vec();
    outputs[output] = changed;
    Some(candidate.with_parts(candidate.trunk_with(sum), outputs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    use crate::evaluate::Evaluation;
    use crate::mutate::Variables;
    use crate::objective::NodeCountPenalty;
    use crate::strategy::StrategyOptions;
    use crate::table::slot_table;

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
            objective: &objective,
            population: &[],
            options: &StrategyOptions::default(),
            variables: &Variables::of(table),
        };
        (0..20)
            .filter_map(|seed| propose(&member, 0, &ctx, &mut SearchRng::seed_from_u64(seed)))
            .collect()
    }

    #[test]
    fn adds_a_slot_sum_that_decreases_the_loss() {
        // y = 0.5 * x + the sum over the slots of a[el] * (r - 1) * u.
        let table = slot_table(80);
        let evaluation = Evaluation::new(&table);
        let text = "y = x / 2";
        let before = evaluation
            .loss(&Candidate::parse(text, &table).unwrap())
            .unwrap()
            .total();
        let results = propose_all(&table, text);
        assert!(!results.is_empty());
        results.iter().for_each(|result| {
            assert_eq!(result.trunk().len(), 1, "{result}");
            assert!(table.uses_stem(&result.trunk()[0]), "{result}");
            let loss = evaluation.loss(result).unwrap().total();
            assert!(loss < before, "{result} has the loss {loss}");
        });
        // The shape of the formula, with the constants of the fit, has no
        // error.
        let best = results
            .iter()
            .map(|result| evaluation.loss(result).unwrap().total())
            .fold(f64::INFINITY, f64::min);
        assert!(best < 1e-12, "the best loss is {best}");
    }

    #[test]
    fn does_not_apply_if_no_slot_sum_decreases_the_residuals() {
        // The residuals of this candidate are rounding errors.
        let text = "t0 = el[B: 3, A: 2] * (r - 1) * u\ny = t0 + x / 2";
        assert!(propose_all(&slot_table(80), text).is_empty());
    }

    #[test]
    fn does_not_apply_to_a_table_with_no_slots() {
        let table = slot_table(20).with_slots::<&str>(&[]).unwrap();
        assert!(propose_all(&table, "y = x / 2").is_empty());
    }

    #[test]
    fn slot_variables_are_the_stems_and_the_columns_of_the_row() {
        let variables = Variables::of_slots(&slot_table(20)).unwrap();
        assert_eq!(variables.reals, ["x", "r", "u"]);
        let categories: Vec<&str> = variables
            .categories
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(categories, ["el"]);
    }
}
