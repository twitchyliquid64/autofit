//! The `Fit` strategy: fit the constants again with more iterations, and
//! from random starting values.

use minicas::core::ast::Node;
use minicas::stats::{Program, fittable_constants};
use rand::RngExt;

use super::Offspring;
use crate::candidate::Candidate;
use crate::finish::FitEffort;
use crate::rng::SearchRng;

/// The number of copies with random starting values.
const RESTARTS: usize = 2;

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
/// copies with random starting values for the constants of one output.
/// Returns nothing if the output has no fittable constant.
///
/// A copy that reaches the same minimum has the same structure and a
/// score that is not better, so the population rejects it.
pub(super) fn propose(candidate: &Candidate, output: usize, rng: &mut SearchRng) -> Vec<Offspring> {
    let node = &candidate.outputs()[output];
    if fittable_constants(node).is_empty() {
        return Vec::new();
    }
    let long = Offspring {
        candidate: candidate.clone(),
        effort: FitEffort::Long,
    };
    let restarts = (0..RESTARTS).filter_map(|_| {
        perturb(node, rng).map(|start| Offspring::normal(candidate.with_output(output, start)))
    });
    std::iter::once(long).chain(restarts).collect()
}
