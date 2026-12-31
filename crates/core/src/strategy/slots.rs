//! The `Slots` strategy adds a slot sum to an output. The `SharedSlots`
//! strategy adds one expression of the slot level with a slot sum for each
//! of several outputs.
//!
//! A slot sum is a trunk expression that uses the stems of the table. Its
//! value for a row is the sum of its values for each slot of the row. The
//! strategy fits slot sums of a few simple forms to the residuals of an
//! output by linear least squares, and adds one of them to the output.
//! Two of the forms decrease fast with a stem (`a / s^2` and
//! `a / s^2 + b / s^6`), for a table where the slots with a large value
//! of the stem add almost nothing.
//!
//! The outputs of a table often use one function of a slot with different
//! factors, as the components of a force use one function of the distance
//! with the components of a direction. For a table with two or more
//! outputs, `SharedSlots` fits one shared expression `g` and the sums of
//! `g * w` for a stem `w` of each output, to the residuals of all the
//! outputs together.

use minicas::core::EnumTy;
use minicas::core::ast::{Binary, Embed, Node};

use rand::seq::SliceRandom;

use super::sample::{MAX_FIT_ROWS, select, spaced_rows};
use super::{Context, pick_index};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::expr::{constant, node_count};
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
    /// `a / s^2`.
    InverseSquare,
    /// `a / s^2 + b / s^6`.
    InversePowers,
}

impl Form {
    /// Every form that uses a stem.
    ///
    /// [`Form::InverseSquare`] and [`Form::InversePowers`] decrease to
    /// zero faster than `1 / s`. With many slots for each row, a slot with
    /// a large `s` often adds almost nothing to the output, as a distant
    /// atom adds almost no force. The other forms cannot be near zero for
    /// these slots and fit the slots with a small `s`.
    const WITH_STEM: [Form; 6] = [
        Form::Linear,
        Form::Inverse,
        Form::Affine,
        Form::AffineInverse,
        Form::InverseSquare,
        Form::InversePowers,
    ];

    /// Returns the functions of `s` that the coefficients multiply.
    fn basis(self) -> &'static [fn(f64) -> f64] {
        const ONE: fn(f64) -> f64 = |_| 1.0;
        const SAME: fn(f64) -> f64 = |s| s;
        const INVERSE: fn(f64) -> f64 = |s| 1.0 / s;
        const INVERSE_SQUARE: fn(f64) -> f64 = |s| 1.0 / (s * s);
        const INVERSE_SIXTH: fn(f64) -> f64 = |s| 1.0 / (s * s).powi(3);
        match self {
            Self::Constant => &[ONE],
            Self::Linear => &[SAME],
            Self::Inverse => &[INVERSE],
            Self::Affine => &[ONE, SAME],
            Self::AffineInverse => &[ONE, INVERSE],
            Self::InverseSquare => &[INVERSE_SQUARE],
            Self::InversePowers => &[INVERSE_SQUARE, INVERSE_SIXTH],
        }
    }

    /// Returns true if the form divides by the stem.
    fn divides(self) -> bool {
        matches!(
            self,
            Self::Inverse | Self::AffineInverse | Self::InverseSquare | Self::InversePowers
        )
    }

    /// Returns the expression of the form with the coefficients. Each
    /// coefficient is an expression with no stem of the form.
    fn node(self, coefficients: Vec<Node>, stem: Option<&str>) -> Node {
        let s = || Node::var(stem.expect("a form with a stem has the name of the stem"));
        let power = |exponent: i64| -> Node { Binary::pow(s(), Node::constant(exponent)).into() };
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
            Self::InverseSquare => Binary::div(next(), power(2)).into(),
            Self::InversePowers => {
                let square = Binary::div(next(), power(2));
                Binary::add(square, Binary::div(next(), power(6))).into()
            }
        }
    }
}

/// The values of a real stem: for each slot, the value of each row.
pub(super) struct RealStem<'a> {
    pub(super) name: &'a str,
    pub(super) slots: Vec<&'a [f64]>,
}

/// A category selector of the coefficients of a slot sum.
pub(super) struct Selector<'a> {
    pub(super) name: &'a str,
    pub(super) ty: &'a EnumTy,
    /// For each slot, the index of the variant of each row. A column of
    /// the row has the same indices for each slot.
    pub(super) slots: Vec<Vec<usize>>,
}

/// The form of a slot sum: `coefficients(selectors) applied to form(of) *
/// weight`, added over the slots.
#[derive(Clone)]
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

    /// Returns the value of each feature for each of the rows. The feature
    /// of a group of variants and a basis function is the sum over the
    /// slots with that group of the basis function times the weight. The
    /// order is each group, and for each group each basis function.
    fn features(&self, rows: &[usize], slots: usize) -> Vec<Vec<f64>> {
        let basis = self.form.basis();
        let mut features = vec![vec![0.0; rows.len()]; self.groups() * basis.len()];
        for slot in 0..slots {
            for (position, row) in rows.iter().enumerate() {
                let group = self
                    .selectors
                    .iter()
                    .fold(0, |group, s| group * s.ty.len() + s.slots[slot][*row]);
                let weight = self.weight.map_or(1.0, |w| w.slots[slot][*row]);
                let of = self.of.map_or(1.0, |s| s.slots[slot][*row]);
                basis.iter().enumerate().for_each(|(b, function)| {
                    features[group * basis.len() + b][position] += function(of) * weight;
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
pub(super) fn embedding(
    selectors: &[&Selector<'_>],
    entry: &dyn Fn(usize) -> Node,
) -> Option<Node> {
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

/// Returns the sum of the products of each pair of features: the matrix of
/// the normal equations of a least squares fit.
fn products(features: &[Vec<f64>]) -> Vec<Vec<f64>> {
    features
        .iter()
        .map(|a| features.iter().map(|b| dot(a, b)).collect())
        .collect()
}

/// Returns the solution of the normal equations `products * c =
/// with_targets`, and the part of `squares` that the fit removes.
/// `squares` is the sum of the squared targets.
fn solve(products: &[Vec<f64>], with_targets: &[f64], squares: f64) -> Option<(Vec<f64>, f64)> {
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
    let coefficients = solve_cholesky(&damped, with_targets)?;
    let gain = dot(&coefficients, with_targets) / squares;
    (gain.is_finite() && coefficients.iter().all(|c| c.is_finite())).then_some((coefficients, gain))
}

/// Returns the coefficients of the least squares fit of the features to
/// the targets, and the part of the squared targets that the fit removes.
fn fit(features: &[Vec<f64>], targets: &[f64], squares: f64) -> Option<(Vec<f64>, f64)> {
    let with_targets: Vec<f64> = features.iter().map(|a| dot(a, targets)).collect();
    solve(&products(features), &with_targets, squares)
}

/// Returns the real stems of the table.
pub(super) fn real_stems(table: &Table) -> Vec<RealStem<'_>> {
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
pub(super) fn row_selectors(table: &Table) -> Vec<Selector<'_>> {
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

/// Returns true if no value of the stem is near zero.
pub(super) fn divisible(stem: &RealStem<'_>) -> bool {
    stem.slots
        .iter()
        .all(|values| values.iter().all(|v| v.abs() > MIN_DIVISOR))
}

/// Returns each shape with no weight for the selections of selectors and
/// the real stems: each selection and each form of each stem. A form that
/// divides by a stem needs a stem with no value near zero.
fn bases<'a>(selections: &'a [Vec<&'a Selector<'a>>], reals: &'a [RealStem<'a>]) -> Vec<Shape<'a>> {
    selections
        .iter()
        .flat_map(|selectors| {
            let with_stem = reals
                .iter()
                .flat_map(|of| Form::WITH_STEM.map(|form| (form, Some(of))));
            std::iter::once((Form::Constant, None))
                .chain(with_stem)
                .map(move |(form, of)| Shape {
                    selectors: selectors.clone(),
                    form,
                    of,
                    weight: None,
                })
        })
        .filter(|shape| !shape.form.divides() || shape.of.is_some_and(divisible))
        .collect()
}

/// Returns the shape with each weight: no stem, and each real stem that is
/// not the stem of the form.
fn with_weights<'a>(base: &Shape<'a>, reals: &'a [RealStem<'a>]) -> Vec<Shape<'a>> {
    std::iter::once(None)
        .chain(reals.iter().map(Some))
        .filter(|weight| match (weight, base.of) {
            (Some(weight), Some(of)) => weight.name != of.name,
            _ => true,
        })
        .map(|weight| Shape {
            weight,
            ..base.clone()
        })
        .collect()
}

/// Returns each shape of slot sum for the selections of selectors and the
/// real stems: each shape of [`bases`] with each weight of
/// [`with_weights`].
fn shapes<'a>(
    selections: &'a [Vec<&'a Selector<'a>>],
    reals: &'a [RealStem<'a>],
) -> Vec<Shape<'a>> {
    bases(selections, reals)
        .iter()
        .flat_map(|base| with_weights(base, reals))
        // A constant with no selector and no weight has the same value for
        // each row.
        .filter(|shape| {
            !(shape.form == Form::Constant && shape.weight.is_none() && shape.selectors.is_empty())
        })
        .collect()
}

/// Returns the selections of selectors for the coefficients of a slot sum:
/// no selector, each stem selector, and each row selector with each stem
/// selector.
fn selections<'a>(
    stem_selectors: &'a [Selector<'a>],
    row_selectors: &'a [Selector<'a>],
) -> Vec<Vec<&'a Selector<'a>>> {
    std::iter::once(Vec::new())
        .chain(stem_selectors.iter().map(|s| vec![s]))
        .chain(
            row_selectors
                .iter()
                .flat_map(|row| stem_selectors.iter().map(move |s| vec![row, s])),
        )
        .collect()
}

/// Returns the weight of a fit for the random choice. A fit that removes
/// almost all of the residuals has a much larger weight than a fit that
/// removes half of them.
fn choice_weight(gain: f64) -> f64 {
    if gain > MIN_GAIN {
        gain / (1.0 - gain.min(1.0) + REMAINDER_FLOOR)
    } else {
        0.0
    }
}

/// The part of the largest gain below which a fit gets no weight.
const MIN_GAIN_FRACTION: f64 = 0.25;

/// Returns the weight of each fit for the random choice, from the part of
/// the squared residuals that each fit removes. A fit that removes less
/// than [`MIN_GAIN_FRACTION`] of the largest part gets the weight 0.
///
/// A table with many stems has several hundred shapes. If each shape
/// removes only a small part, the weights of [`choice_weight`] are almost
/// in proportion to the parts, and the many shapes that remove almost
/// nothing get most of the choices together.
pub(super) fn choice_weights(gains: &[f64]) -> Vec<f64> {
    let largest = gains.iter().copied().fold(0.0, f64::max);
    gains
        .iter()
        .map(|gain| {
            if *gain >= MIN_GAIN_FRACTION * largest {
                choice_weight(*gain)
            } else {
                0.0
            }
        })
        .collect()
}

/// The largest number of rows that the fit of a shared expression uses.
const SHARED_ROWS: usize = 1000;

/// The largest number of outputs that get a slot sum of one shared
/// expression.
const SHARED_OUTPUTS: usize = 4;

/// The sums of one shape with no weight, for the fit of a shared
/// expression.
struct SharedFit<'a> {
    /// The shape with each weight.
    options: Vec<Shape<'a>>,
    /// The products of the features of each option.
    products: Vec<Vec<Vec<f64>>>,
    /// For each output and each option, the products of the features and
    /// the scaled residuals of the output.
    with_targets: Vec<Vec<Vec<f64>>>,
}

impl SharedFit<'_> {
    /// Returns the number of assignments: each output has no slot sum, or
    /// the slot sum of one option.
    fn assignments(&self) -> usize {
        (self.options.len() + 1).pow(self.with_targets.len() as u32)
    }

    /// Returns the option of each output for the assignment with the
    /// number `code`, or `None` for an output with no slot sum.
    fn assignment(&self, code: usize) -> Vec<Option<usize>> {
        let radix = self.options.len() + 1;
        (0..self.with_targets.len())
            .scan(code, |rest, _| {
                let digit = *rest % radix;
                *rest /= radix;
                Some(digit.checked_sub(1))
            })
            .collect()
    }

    /// Returns the coefficients of the shared expression for the
    /// assignment, and the part of `squares` that the fit removes. Returns
    /// `None` if fewer than two outputs have a slot sum. `scales` is the
    /// factor of the squared residuals of each output in the loss.
    fn solve(&self, code: usize, scales: &[f64], squares: f64) -> Option<(Vec<f64>, f64)> {
        let assignment = self.assignment(code);
        if assignment.iter().flatten().count() < 2 {
            return None;
        }
        let width = self.products[0].len();
        let used = || {
            assignment
                .iter()
                .zip(scales)
                .enumerate()
                .filter_map(|(output, (option, scale))| Some((output, (*option)?, *scale)))
        };
        let products = used().fold(
            vec![vec![0.0; width]; width],
            |mut sum, (_, option, scale)| {
                sum.iter_mut()
                    .zip(&self.products[option])
                    .for_each(|(row, add)| {
                        row.iter_mut()
                            .zip(add)
                            .for_each(|(cell, value)| *cell += scale * value);
                    });
                sum
            },
        );
        let with_targets = used().fold(vec![0.0; width], |mut sum, (output, option, scale)| {
            sum.iter_mut()
                .zip(&self.with_targets[output][option])
                .for_each(|(cell, value)| *cell += scale * value);
            sum
        });
        solve(&products, &with_targets, squares)
    }
}

/// The `SharedSlots` strategy. Returns the candidate with a new trunk
/// expression of the slot level, and the sum of it over the slots, with a
/// stem as a factor, added to two or more outputs. Returns `None` if the
/// candidate has fewer than two outputs, the trunk has no room or no fit
/// decreases the residuals.
///
/// For each shape with no weight, and for each assignment of a weight or
/// of no slot sum to each output, one linear least squares fit gives the
/// coefficients of the shape from the residuals of all the outputs. The
/// residuals of an output have the scale of the output in the loss. The
/// strategy chooses one fit at random with the weight of
/// [`choice_weight`].
pub(super) fn propose_shared(
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
    let table = ctx.evaluation.table();
    let slots = table.slot_count()?;
    // The outputs that can get a slot sum.
    let mut outputs: Vec<usize> = (0..candidate.outputs().len()).collect();
    outputs.shuffle(rng);
    outputs.truncate(SHARED_OUTPUTS);
    outputs.sort_unstable();
    // The shared expression and one slot sum for each output need room.
    if candidate.trunk().len() + 1 + outputs.len() > ctx.options.max_trunk {
        return None;
    }
    let rows: Vec<usize> = spaced_rows(table.rows(), SHARED_ROWS).collect();
    let residuals: Vec<Vec<f64>> = outputs
        .iter()
        .map(|output| select(member.analysis.residuals(*output), &rows))
        .collect();
    let scales: Vec<f64> = outputs
        .iter()
        .map(|output| 1.0 / ctx.evaluation.variances()[*output])
        .collect();
    let squares: f64 = residuals
        .iter()
        .zip(&scales)
        .map(|(r, scale)| scale * dot(r, r))
        .sum();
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
    let selections = selections(&stem_selectors, &row_selectors);
    let fits: Vec<SharedFit<'_>> = bases(&selections, &reals)
        .iter()
        .map(|base| {
            let options = with_weights(base, &reals);
            let features: Vec<Vec<Vec<f64>>> = options
                .iter()
                .map(|option| option.features(&rows, slots))
                .collect();
            SharedFit {
                products: features.iter().map(|f| products(f)).collect(),
                with_targets: residuals
                    .iter()
                    .map(|targets| {
                        features
                            .iter()
                            .map(|f| f.iter().map(|feature| dot(feature, targets)).collect())
                            .collect()
                    })
                    .collect(),
                options,
            }
        })
        .collect();
    // Each fit: the position of its shape and the number of its assignment.
    let choices: Vec<(usize, usize)> = fits
        .iter()
        .enumerate()
        .flat_map(|(position, fit)| (0..fit.assignments()).map(move |code| (position, code)))
        .collect();
    let gains: Vec<f64> = choices
        .iter()
        .map(|(position, code)| {
            fits[*position]
                .solve(*code, &scales, squares)
                .map_or(0.0, |(_, gain)| gain)
        })
        .collect();
    let weights = choice_weights(&gains);
    if !weights.iter().any(|weight| *weight > 0.0) {
        return None;
    }
    let (position, code) = choices[pick_index(rng, &weights)?];
    let fit = &fits[position];
    let (coefficients, _) = fit.solve(code, &scales, squares)?;
    // The shared expression is the shape with no weight, which is the
    // first option.
    let shared_index = candidate.trunk().len();
    let shared = Node::var(trunk_name(shared_index));
    let mut trunk = candidate.trunk_with(fit.options[0].node(&coefficients)?);
    let mut changed = candidate.outputs().to_vec();
    // The trunk expression of the sum for each option that an output uses.
    let mut sums: Vec<(usize, usize)> = Vec::new();
    for (output, option) in outputs.iter().zip(fit.assignment(code)) {
        let Some(option) = option else {
            continue;
        };
        let index = match (
            fit.options[option].weight,
            sums.iter().find(|(o, _)| *o == option),
        ) {
            // With no weight, the output uses the sum of the shared
            // expression.
            (None, _) => shared_index,
            (Some(_), Some((_, index))) => *index,
            (Some(weight), None) => {
                trunk.push(Binary::mul(shared.clone(), Node::var(weight.name)).into());
                sums.push((option, trunk.len() - 1));
                trunk.len() - 1
            }
        };
        changed[*output] =
            Binary::add(changed[*output].clone(), Node::var(trunk_name(index))).into();
    }
    Some(candidate.with_parts(trunk, changed))
}

/// Returns the candidate with a new slot sum added to the output, or
/// `None` if the table has no slots, the trunk is full, or no slot sum
/// decreases the residuals of the output.
///
/// The strategy fits each shape of slot sum to the residuals, on at most
/// [`MAX_FIT_ROWS`] rows. It chooses one shape at random. The weight of a
/// shape is the part of the squared residuals that the shape removes,
/// divided by the part that stays plus [`REMAINDER_FLOOR`]. A shape with
/// more nodes than the limit, or that removes less than
/// [`MIN_GAIN_FRACTION`] of the largest part, has the weight 0.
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
    // A large table gives rows at equal distances. See [`MAX_FIT_ROWS`].
    let rows: Vec<usize> = spaced_rows(table.rows(), MAX_FIT_ROWS).collect();
    let residuals = select(member.analysis.residuals(output), &rows);
    let squares = dot(&residuals, &residuals);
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
    let selections = selections(&stem_selectors, &row_selectors);
    let shapes = shapes(&selections, &reals);
    let fits: Vec<(Vec<f64>, f64)> = shapes
        .iter()
        .map(|shape| {
            fit(&shape.features(&rows, slots), &residuals, squares).unwrap_or((Vec::new(), 0.0))
        })
        .collect();
    // A slot sum with more nodes than the limit is discarded after the
    // fit, so it gets no weight. A shape with more categories has a
    // larger gain and more nodes.
    let limit = ctx.options.node_limit();
    let gains: Vec<f64> = shapes
        .iter()
        .zip(&fits)
        .map(|(shape, (coefficients, gain))| {
            let fits_limit = shape
                .node(coefficients)
                .is_some_and(|node| node_count(&node) <= limit);
            if fits_limit { *gain } else { 0.0 }
        })
        .collect();
    let weights = choice_weights(&gains);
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
    use crate::table::{shared_slot_table, slot_table};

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
    fn finds_a_slot_sum_that_decreases_fast_with_the_stem() {
        use crate::csv::{CsvOptions, read_csv};

        // 4 slots with `r` from 0.8 to 4 and `u` from -1 to 1. The output
        // is the sum over the slots of (2 / r^2 - 1 / r^6) * u.
        let value = |i: usize| (i * 37 % 101) as f64 / 101.0;
        let lines: Vec<String> = (0..120)
            .map(|row| {
                let slots: Vec<(f64, f64)> = (0..4)
                    .map(|slot| {
                        let i = 4 * row + slot;
                        (0.8 + 3.2 * value(i), 2.0 * value(i + 50) - 1.0)
                    })
                    .collect();
                let y: f64 = slots
                    .iter()
                    .map(|(r, u)| (2.0 / r.powi(2) - 1.0 / r.powi(6)) * u)
                    .sum();
                let cells: Vec<String> = slots.iter().map(|(r, u)| format!("{r},{u}")).collect();
                format!("{},{y}", cells.join(","))
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            slots: vec!["r".to_string(), "u".to_string()],
            ..CsvOptions::default()
        };
        let text = format!("r1,u1,r2,u2,r3,u3,r4,u4,y\n{}", lines.join("\n"));
        let table = read_csv(text.as_bytes(), &options).unwrap();
        let evaluation = Evaluation::new(&table);
        let best = propose_all(&table, "y = 0")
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
    fn adds_a_shared_expression_for_two_outputs() {
        // fa is the sum of g * ux and fb is the sum of g * uy, with
        // g = a[el] * (r - 1).
        let table = shared_slot_table(80);
        let evaluation = Evaluation::new(&table);
        let objective = NodeCountPenalty::default();
        let candidate = Candidate::parse("fa = 1/2\nfb = 1/2", &table).unwrap();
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
            variables: &Variables::of(&table),
        };
        let results: Vec<Candidate> = (0..20)
            .filter_map(|seed| propose_shared(&member, &ctx, &mut SearchRng::seed_from_u64(seed)))
            .collect();
        assert!(!results.is_empty());
        results.iter().for_each(|result| {
            // The first new trunk expression is the shared expression,
            // and a later one uses it.
            let uses_shared = result.trunk()[1..]
                .iter()
                .any(|node| crate::evaluate::trunk_uses(node).any(|used| used == 0));
            let direct = result
                .outputs()
                .iter()
                .any(|node| crate::expr::uses_variable(node, "t0"));
            assert!(uses_shared || direct, "{result}");
            assert!(evaluation.loss(result).is_ok(), "{result}");
        });
        // The outputs have the mean 1/2 only by the start of the test, so
        // the best fit leaves the error of the two constants.
        let best = results
            .iter()
            .map(|result| evaluation.loss(result).unwrap().total())
            .fold(f64::INFINITY, f64::min);
        let before = evaluation.loss(&candidate).unwrap().total();
        assert!(best < 0.2 * before, "the best loss is {best} of {before}");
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
