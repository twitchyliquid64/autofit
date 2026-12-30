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

/// The largest probability that the longer fit of a large table uses all
/// rows.
const ALL_ROWS_PROBABILITY: f64 = 0.25;

/// The number of samples of a table up to which the longer fit uses all
/// rows with the probability [`ALL_ROWS_PROBABILITY`]. A sample is a row,
/// or a slot of a row for a table with slots.
const ALL_ROWS_SAMPLES: usize = 65_536;

/// Returns the probability that the longer fit of a large table uses all
/// rows: [`ALL_ROWS_PROBABILITY`] for a table with at most
/// [`ALL_ROWS_SAMPLES`] samples, and in inverse proportion to the number
/// of samples above that.
///
/// The time and the memory of a fit on all rows increase in proportion to
/// the number of samples. With this probability, the mean cost of these
/// fits in a round does not increase with the table.
fn all_rows_probability(evaluation: &Evaluation) -> f64 {
    let table = evaluation.table();
    let samples = table.rows() * table.slot_count().unwrap_or(1);
    ALL_ROWS_PROBABILITY * (ALL_ROWS_SAMPLES as f64 / samples as f64).min(1.0)
}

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
/// all rows with the probability of [`all_rows_probability`].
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
    let all_rows =
        evaluation.polish_sample_count() > 0 && rng.random_bool(all_rows_probability(evaluation));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probability_of_all_rows_decreases_above_the_sample_limit() {
        // 12 000 rows with 3 slots: 36 000 samples.
        let small = Evaluation::new(&crate::table::slot_table(12_000));
        assert_eq!(all_rows_probability(&small), ALL_ROWS_PROBABILITY);
        // 131 072 samples: two times the limit.
        let large = Evaluation::new(&crate::table::slot_table(2 * ALL_ROWS_SAMPLES / 3 + 1));
        let probability = all_rows_probability(&large);
        assert!(
            (probability - ALL_ROWS_PROBABILITY / 2.0).abs() < 1e-4,
            "{probability}"
        );
    }
}
