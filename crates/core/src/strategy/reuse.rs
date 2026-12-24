//! The `Reuse` strategy: make one output a shared expression, and write the
//! other outputs as short sums of terms of its values, or as ratios of two
//! such sums.
//!
//! A search finds the outputs of a table one at a time. If one output is
//! correct, a different output can be a simple function of it, such as its
//! square, its product with a variable or its ratio to a sum. This strategy
//! tests that directly with linear regressions. The regression of a ratio
//! is the regression of the `Ratio` strategy.

use minicas::core::ast::{Node, NodeIndex};
use rand::seq::SliceRandom;

use super::ratio::ratios_of;
use super::regression::{Feature, Regression, Use, all_values, terms};
use super::similar::sampled_rows;
use super::{Context, pick_index};
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::values;
use crate::finish::drop_unused_trunk;
use crate::identity::inline_trunk;
use crate::rng::SearchRng;

/// The largest number of input columns that the terms use.
const MAX_COLUMNS: usize = 4;

/// The smallest number of nodes of an output that becomes a shared
/// expression.
const MIN_NODES: usize = 3;

/// The part of the loss of an output that one node is worth.
const NODE_COST: f64 = 1e-3;

fn node_count(node: &Node) -> usize {
    NodeIndex::new(node).node_count()
}

/// Returns the candidate with one output or one trunk expression as the
/// shared expression, and with each other output replaced by a sum of terms
/// of the shared values, or by a ratio of two such sums, if the result is
/// better. An output with a small loss
/// has a larger probability. Returns `None` if no output changes.
pub(super) fn propose(
    member: &Scored,
    ctx: &Context<'_>,
    rng: &mut SearchRng,
) -> Option<Candidate> {
    let candidate = member.candidate();
    let losses = member.loss().outputs();
    if losses.len() < 2 {
        return None;
    }
    // A trunk expression has no loss. Its weight is the weight of an output
    // with a loss of 0.1.
    let new_allowed = candidate.trunk().len() < ctx.options.max_trunk;
    let weights: Vec<f64> = candidate
        .outputs()
        .iter()
        .zip(losses)
        .map(|(node, loss)| {
            if new_allowed && node_count(node) >= MIN_NODES {
                1.0 / (loss + 0.01)
            } else {
                0.0
            }
        })
        .chain(candidate.trunk().iter().map(|_| 1.0 / 0.11))
        .collect();
    if weights.iter().all(|w| *w == 0.0) {
        return None;
    }
    let source = pick_index(rng, &weights)?;
    let mut trunk = candidate.trunk().to_vec();
    let mut outputs = candidate.outputs().to_vec();
    let shared = match source.checked_sub(outputs.len()) {
        Some(index) => index,
        None => {
            trunk.push(inline_trunk(&outputs[source], candidate.trunk()));
            trunk.len() - 1
        }
    };
    let name = trunk_name(shared);
    let inputs = ctx.evaluation.inputs();
    let rows: Vec<usize> = sampled_rows(inputs.sample_count()).collect();
    let sample = |values: &[f64]| rows.iter().map(|row| values[*row]).collect::<Vec<f64>>();
    let shared_values = all_values(&trunk[shared], inputs)?;
    // A batch of the inputs and the shared values gives the values of a
    // ratio.
    let with_shared = ctx
        .evaluation
        .table()
        .batch_for(None, &[(name.clone(), shared_values.clone())])
        .ok()?;
    let sampled = sample(&shared_values);
    let mut columns: Vec<(&str, Vec<f64>)> = inputs
        .names()
        .filter_map(|column| Some((column, sample(inputs.column(column)?))))
        .collect();
    columns.shuffle(rng);
    columns.truncate(MAX_COLUMNS);
    columns.push((&name, sampled));
    let terms = terms(&columns, rows.len());
    let batches = ctx.evaluation.batches(candidate).ok()?;
    let changes: Vec<(usize, Node)> = (0..outputs.len())
        .filter(|k| *k != source)
        .filter_map(|k| {
            let targets = sample(batches[k].targets()?);
            let features = terms
                .iter()
                .filter_map(|term| Feature::new(term, Use::Alone, &[]))
                .collect();
            let regression = Regression::new(features, &targets);
            let squares: f64 = targets.iter().map(|y| y * y).sum();
            let scale = 1.0 / (rows.len() as f64 * ctx.evaluation.variances()[k]);
            let old = losses[k] + NODE_COST * node_count(&outputs[k]) as f64;
            let sums = regression.selections().into_iter().filter_map(|selected| {
                let (_, explained) = regression.solve(&selected)?;
                let node = regression.sum(&selected, Use::Alone, 1.0)?;
                Some((node, (squares - explained) * scale))
            });
            // The regression of a ratio does not give its loss, so the
            // values of the ratio give it.
            let ratios = ratios_of(terms.clone(), targets.clone(), rng)
                .into_iter()
                .filter_map(|node| {
                    let all = values(&node, &with_shared);
                    let error = rows
                        .iter()
                        .zip(&targets)
                        .try_fold(0.0, |sum, (row, y)| Some(sum + (all[*row]? - y).powi(2)))?;
                    let loss = error * scale;
                    loss.is_finite().then_some((node, loss))
                })
                .collect::<Vec<_>>();
            sums.chain(ratios)
                .map(|(node, loss)| {
                    let score = loss + NODE_COST * node_count(&node) as f64;
                    (node, score)
                })
                .filter(|(node, score)| *score < old && node.variables().any(|v| v.ident() == name))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(node, _)| (k, node))
        })
        .collect();
    if changes.is_empty() {
        return None;
    }
    changes.into_iter().for_each(|(k, node)| outputs[k] = node);
    if source < outputs.len() {
        outputs[source] = Node::var(name.as_str());
    }
    Some(drop_unused_trunk(&Candidate::from_parts(
        trunk,
        outputs,
        candidate.shared_names().clone(),
    )))
}
