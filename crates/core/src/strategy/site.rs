//! The expression of a candidate that a strategy changes: an output or a
//! trunk expression.

use std::borrow::Cow;

use minicas::core::ast::{Node, NodeId};
use minicas::stats::{Batch, ExprStats, Loss, Program};
use rand::seq::IndexedRandom;

use super::Offspring;
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{Evaluation, Level, trunk_levels, values};
use crate::rng::SearchRng;
use crate::table::Table;

/// The damping of the targets of a trunk expression, as a fraction of the
/// mean curvature of the loss.
const DAMPING: f64 = 1e-3;

/// The position of one expression of a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Site {
    /// The output at the index.
    Output(usize),
    /// The trunk expression at the index.
    Trunk(usize),
}

impl Site {
    /// Returns a random site of the candidate for the table. Each site of
    /// [`Site::all`] has the same probability.
    pub(super) fn choose(candidate: &Candidate, table: &Table, rng: &mut SearchRng) -> Self {
        let sites: Vec<Self> = Self::all(candidate, table).collect();
        *sites
            .choose(rng)
            .expect("a candidate has at least one output")
    }

    /// Returns each output, then each trunk expression of the row level.
    /// The batch of an expression of the slot level has one sample for
    /// each slot and no targets, so the strategies that change a site do
    /// not apply to it. A candidate with a trunk that is not valid has
    /// only its outputs.
    pub(super) fn all(candidate: &Candidate, table: &Table) -> impl Iterator<Item = Self> + use<> {
        let levels = trunk_levels(candidate.trunk(), table).unwrap_or_default();
        (0..candidate.outputs().len()).map(Self::Output).chain(
            levels
                .into_iter()
                .enumerate()
                .filter(|(_, level)| *level == Level::Row)
                .map(|(index, _)| Self::Trunk(index)),
        )
    }

    /// Returns the expression at the site.
    pub(super) fn node(self, candidate: &Candidate) -> &Node {
        match self {
            Self::Output(index) => &candidate.outputs()[index],
            Self::Trunk(index) => &candidate.trunk()[index],
        }
    }

    /// Returns a copy of the candidate with a different expression at the
    /// site.
    pub(super) fn replace(self, candidate: &Candidate, node: Node) -> Candidate {
        match self {
            Self::Output(index) => candidate.with_output(index, node),
            Self::Trunk(index) => candidate.with_trunk(index, node),
        }
    }

    /// Returns the batch for the statistics of the expression at the site,
    /// or `None` if the candidate has no real value for a row or if no
    /// output depends on the trunk expression.
    ///
    /// The batch of an output has the targets of the output. For the batch
    /// of a trunk expression, see [`trunk_batch`].
    pub(super) fn batch<'a>(
        self,
        candidate: &Candidate,
        evaluation: &'a Evaluation,
    ) -> Option<Cow<'a, Batch>> {
        let batches = evaluation.batches(candidate).ok()?;
        match self {
            Self::Output(index) => Some(match batches {
                Cow::Borrowed(batches) => Cow::Borrowed(&batches[index]),
                Cow::Owned(mut batches) => Cow::Owned(batches.swap_remove(index)),
            }),
            Self::Trunk(index) => {
                trunk_batch(index, candidate, &batches, evaluation).map(Cow::Owned)
            }
        }
    }

    /// Returns one new candidate for each expression, with the expression
    /// at the site.
    pub(super) fn offspring(
        self,
        candidate: &Candidate,
        nodes: impl IntoIterator<Item = Node>,
    ) -> Vec<Offspring> {
        nodes
            .into_iter()
            .map(|node| Offspring::normal(self.replace(candidate, node)))
            .collect()
    }

    /// Returns the statistics of each node of the expression at the site, or
    /// `None` if [`Site::batch`] returns `None`. The strategies share the
    /// statistics of an output.
    pub(super) fn stats<'a>(
        self,
        member: &'a Scored,
        evaluation: &Evaluation,
    ) -> Option<Cow<'a, ExprStats>> {
        let candidate = member.candidate();
        match self {
            Self::Output(index) => Some(Cow::Borrowed(
                member.analysis.stats(index, candidate, evaluation),
            )),
            Self::Trunk(_) => {
                let batch = self.batch(candidate, evaluation)?;
                let stats = ExprStats::collect(self.node(candidate), &batch, Loss::SquaredError);
                Some(Cow::Owned(stats))
            }
        }
    }
}

/// The first-order model of the loss as a function of the value of a trunk
/// expression, for one row.
#[derive(Debug, Clone, Copy, Default)]
struct Pull {
    /// The sum over the outputs of `w * g * r`, where `w` is 1 divided by
    /// the variance of the output, `g` is the derivative of the output with
    /// respect to the trunk value, and `r` is the residual of the output.
    gradient: f64,
    /// The sum over the outputs of `w * g * g`.
    curvature: f64,
}

/// Returns the target of the trunk expression at `index` and the weight of
/// the target, for each row of the table. Returns `None` if no output
/// depends on the trunk expression.
///
/// The table has no targets for a trunk expression, so the errors of the
/// outputs give them. The backward pass of each output gives the
/// derivative of the output with respect to the trunk value `t`. To first
/// order, a change `d` of `t` in one row changes the loss of the row by
/// `curvature * d^2 - 2 * gradient * d` (see [`Pull`]). With a small
/// damping `m`, this is `(curvature + m) * (d - gradient / (curvature +
/// m))^2` plus a constant. The target is thus `t + gradient / (curvature +
/// m)`, and the row has the weight `curvature + m`.
pub(super) fn trunk_targets(
    index: usize,
    candidate: &Candidate,
    batches: &[Batch],
    evaluation: &Evaluation,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let rows = evaluation.inputs().sample_count();
    let name = trunk_name(index);
    let pulls = candidate
        .outputs()
        .iter()
        .zip(batches)
        .zip(evaluation.variances())
        .try_fold(
            vec![Pull::default(); rows],
            |mut pulls, ((node, batch), variance)| {
                let program = Program::new(node);
                let ids: Vec<NodeId> = program.variable_ids(&name).collect();
                if ids.is_empty() {
                    return Some(pulls);
                }
                let constants: Vec<f64> = program
                    .constants(node)
                    .expect("the program is the program of the expression");
                let mut evaluator = program.evaluator::<f64>(batch);
                for (row, pull) in pulls.iter_mut().enumerate() {
                    let backward = evaluator.forward(row, &constants)?.backward();
                    let residual = backward.residual()?;
                    let slope: f64 = ids.iter().filter_map(|id| backward.sensitivity(*id)).sum();
                    let gradient = slope * residual / variance;
                    let curvature = slope * slope / variance;
                    // A root or a quotient can have an infinite derivative.
                    // Such a row gives no information.
                    if gradient.is_finite() && curvature.is_finite() {
                        pull.gradient += gradient;
                        pull.curvature += curvature;
                    }
                }
                Some(pulls)
            },
        )?;
    let mean = pulls.iter().map(|p| p.curvature).sum::<f64>() / rows as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    let weights: Vec<f64> = pulls.iter().map(|p| p.curvature + DAMPING * mean).collect();
    let targets = values(&candidate.trunk()[index], evaluation.inputs())
        .into_iter()
        .zip(pulls.iter().zip(&weights))
        .map(|(value, (pull, weight))| value.map(|v| v + pull.gradient / weight))
        .collect::<Option<Vec<_>>>()?;
    Some((targets, weights))
}

/// Returns a batch of the input columns with a target for the trunk
/// expression at `index`, or `None` if no output depends on it. See
/// [`trunk_targets`].
///
/// A batch has no weights, so the function draws the rows in proportion
/// to their weights. The squared error over the batch is then in
/// proportion to the first-order model of the loss of the candidate.
fn trunk_batch(
    index: usize,
    candidate: &Candidate,
    batches: &[Batch],
    evaluation: &Evaluation,
) -> Option<Batch> {
    let (targets, weights) = trunk_targets(index, candidate, batches, evaluation)?;
    // An overflow can make a target or the sum of the weights infinite.
    // The trunk expression then has no batch.
    evaluation
        .inputs()
        .clone()
        .with_targets(targets)
        .and_then(|batch| batch.resample(&weights, weights.len()))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::table::Table;

    /// Returns a table with the inputs `x` and `z` and the outputs `a` and
    /// `b`, calculated by `f`.
    fn table(f: impl Fn(f64, f64) -> (f64, f64)) -> Table {
        let rows: Vec<String> = (0..40)
            .map(|i| {
                let (x, z) = (f64::from(i % 8) - 3.5, f64::from(i / 8) - 2.0);
                let (a, b) = f(x, z);
                format!("{x},{z},{a},{b}")
            })
            .collect();
        let options = CsvOptions {
            outputs: vec!["a".to_string(), "b".to_string()],
            ..CsvOptions::default()
        };
        read_csv(format!("x,z,a,b\n{}", rows.join("\n")).as_bytes(), &options).unwrap()
    }

    fn batch(table: &Table, text: &str) -> Option<Batch> {
        let candidate = Candidate::parse(text, table).unwrap();
        Site::Trunk(0)
            .batch(&candidate, &Evaluation::new(table))
            .map(Cow::into_owned)
    }

    #[test]
    fn trunk_targets_are_the_values_that_the_outputs_need() {
        // The outputs are linear in the trunk value, so the first-order
        // model is exact, and the targets are close to `x * z`.
        let table = table(|x, z| (2.0 * x * z, 1.0 - x * z));
        let batch = batch(&table, "t0 = x\na = 2 * t0\nb = 1 - t0").unwrap();
        let (x, z) = (batch.column("x").unwrap(), batch.column("z").unwrap());
        batch
            .targets()
            .unwrap()
            .iter()
            .zip(x.iter().zip(z))
            .for_each(|(target, (x, z))| {
                assert!((target - x * z).abs() < 0.02, "{target} for {x} * {z}");
            });
    }

    #[test]
    fn rows_that_no_output_depends_on_have_almost_no_weight() {
        // The output uses the trunk only where `x` is positive.
        let table = table(|x, z| (if x > 0.0 { z } else { 0.0 }, 0.0));
        let batch = batch(&table, "t0 = x\na = {t0 if x > 0; otherwise 0}\nb = 0").unwrap();
        let ignored = batch
            .column("x")
            .unwrap()
            .iter()
            .filter(|x| **x < 0.0)
            .count();
        assert!(ignored <= 1, "{ignored} rows");
    }

    #[test]
    fn a_trunk_with_no_effect_has_no_batch() {
        let table = table(|x, z| (x, z));
        assert!(batch(&table, "t0 = x\na = 0 * t0\nb = z").is_none());
    }
}
