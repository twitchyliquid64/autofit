//! The `Fit` strategy: fit the constants again with more iterations, and
//! from random starting values.

use minicas::core::ast::Node;
use minicas::stats::{Program, fittable_constants};
use rand::RngExt;

use super::{Offspring, Site};
use crate::candidate::Candidate;
use crate::evaluate::Evaluation;
use crate::finish::FitEffort;
use crate::rng::SearchRng;

/// The number of copies with random starting values.
const RESTARTS: usize = 2;

/// The probability that the longer fit of a large table uses all rows.
const ALL_ROWS_PROBABILITY: f64 = 0.25;

/// Returns the expression with each fittable constant multiplied by a
/// random factor in `[0.5, 2]`, and with its sign changed with the
/// probability 0.1.
fn perturb(node: &Node, rng: &mut SearchRng) -> Option<Node> {
    let program = Program::new(node);
    let fittable = fittable_constants(node);
    let constants: Vec<f64> = program
        .constants(node)
        .expect("the program is the program of the expression");
    let changed: Vec<f64> = program
        .constant_ids()
        .iter()
        .zip(constants)
        .map(|(id, value)| {
            if fittable.contains(id) {
                let sign = if rng.random_bool(0.1) { -1.0 } else { 1.0 };
                value * rng.random_range(0.5..=2.0) * sign
            } else {
                value
            }
        })
        .collect();
    program.with_constants(node, &changed).ok()
}

/// Returns the candidate unchanged, for a fit with more iterations, and
/// copies with random starting values for the constants of one
/// expression. Returns `None` if the expression has no fittable constant.
///
/// A copy that reaches the same minimum has the same structure and a
/// score that is not better, so the population rejects it.
///
/// The fit of a large table uses a subsample of the rows
/// ([`Evaluation::polish_sample`]). For such a table, the longer fit uses
/// all rows with the probability [`ALL_ROWS_PROBABILITY`].
pub(super) fn propose(
    candidate: &Candidate,
    site: Site,
    evaluation: &Evaluation,
    rng: &mut SearchRng,
) -> Option<Vec<Offspring>> {
    let node = site.node(candidate);
    if fittable_constants(node).is_empty() {
        return None;
    }
    // A table that is not large gets no random number here, so its search
    // has the same random numbers as before.
    let all_rows = evaluation.polish_sample_count() > 0 && rng.random_bool(ALL_ROWS_PROBABILITY);
    let long = Offspring {
        candidate: candidate.clone(),
        effort: if all_rows {
            FitEffort::LongAllRows
        } else {
            FitEffort::Long
        },
    };
    let starts = (0..RESTARTS).filter_map(|_| perturb(node, rng));
    let restarts = site.offspring(candidate, starts);
    Some(std::iter::once(long).chain(restarts).collect())
}
