//! The expression of a candidate that a strategy changes: an output or a
//! trunk expression.

use std::borrow::Cow;

use minicas::core::ast::{Node, NodeId};
use minicas::stats::{Batch, ExprStats, Loss, Program};
use rand::seq::IndexedRandom;

use super::Offspring;
use crate::candidate::{Candidate, Scored, trunk_name};
use crate::evaluate::{Evaluation, Level, TrunkValues, trunk_levels, trunk_uses, values};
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

    /// Returns each output, then each trunk expression. A candidate with
    /// a trunk that is not valid has only its outputs.
    pub(super) fn all(candidate: &Candidate, table: &Table) -> impl Iterator<Item = Self> + use<> {
        let trunk = trunk_levels(candidate.trunk(), table).map_or(0, |levels| levels.len());
        (0..candidate.outputs().len())
            .map(Self::Output)
            .chain((0..trunk).map(Self::Trunk))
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

/// The trunk expressions that the value of one trunk expression changes.
struct Chain {
    /// The index of the trunk expression, then the index of each later
    /// trunk expression that uses it, directly or through other trunk
    /// expressions. The later expressions are of the slot level.
    members: Vec<usize>,
    /// For each member after the first, and for each earlier member that
    /// it uses: the position of the used member, and the derivative of
    /// the value of each sample with respect to the used value.
    links: Vec<Vec<(usize, Vec<f64>)>>,
}

impl Chain {
    /// Returns the chain of the trunk expression at `index`, or `None` if
    /// a member has no real value for a sample. `values` gives the values
    /// of the trunk expressions. It is needed only if a later trunk
    /// expression uses the expression.
    fn new(
        index: usize,
        candidate: &Candidate,
        evaluation: &Evaluation,
        values: Option<&TrunkValues>,
    ) -> Option<Self> {
        let trunk = candidate.trunk();
        let members =
            (index + 1..trunk.len()).fold(vec![index], |mut members: Vec<usize>, later| {
                if trunk_uses(&trunk[later]).any(|used| members.contains(&used)) {
                    members.push(later);
                }
                members
            });
        let links = members[1..]
            .iter()
            .map(|member| {
                let node = &trunk[*member];
                let batch = evaluation.slot_batch_before(*member, values?)?;
                let program = Program::new(node);
                let constants: Vec<f64> = program
                    .constants(node)
                    .expect("the program is the program of the expression");
                let used: Vec<(usize, Vec<NodeId>)> = members
                    .iter()
                    .enumerate()
                    .map(|(position, earlier)| {
                        let ids = program.variable_ids(&trunk_name(*earlier)).collect();
                        (position, ids)
                    })
                    .filter(|(_, ids): &(usize, Vec<NodeId>)| !ids.is_empty())
                    .collect();
                let mut evaluator = program.evaluator::<f64>(&batch);
                let mut slopes = vec![vec![0.0; batch.sample_count()]; used.len()];
                for sample in 0..batch.sample_count() {
                    let backward = evaluator.forward(sample, &constants)?.backward();
                    used.iter().zip(&mut slopes).for_each(|((_, ids), slopes)| {
                        slopes[sample] =
                            ids.iter().filter_map(|id| backward.sensitivity(*id)).sum();
                    });
                }
                Some(used.into_iter().map(|(p, _)| p).zip(slopes).collect())
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { members, links })
    }

    /// Returns the derivative of an output with respect to the value of
    /// each sample of the first member. `direct` has, for each member, the
    /// derivative of the output of each row with respect to the value of
    /// the member for the row. `samples` is the number of samples of the
    /// first member for each row, and `slots` is the number of slots.
    fn slopes(&self, direct: &[Vec<f64>], samples: usize, slots: usize) -> Vec<f64> {
        if self.members.len() == 1 {
            return direct[0].clone();
        }
        // The derivative with respect to each sample of each later member,
        // from the last member to the first. A member has an effect
        // through the output and through each later member that uses it.
        let mut later: Vec<Vec<f64>> = vec![Vec::new(); self.members.len()];
        for position in (1..self.members.len()).rev() {
            let mut slopes: Vec<f64> = direct[position]
                .iter()
                .flat_map(|slope| std::iter::repeat_n(*slope, slots))
                .collect();
            self.add_later(position, &later, &mut slopes, 1);
            later[position] = slopes;
        }
        let mut slopes: Vec<f64> = direct[0]
            .iter()
            .flat_map(|slope| std::iter::repeat_n(*slope, samples))
            .collect();
        self.add_later(0, &later, &mut slopes, slots / samples);
        slopes
    }

    /// Adds to `slopes` the effect of the member at `position` through
    /// each later member that uses it. One value of `slopes` is for
    /// `group` samples of a later member.
    fn add_later(&self, position: usize, later: &[Vec<f64>], slopes: &mut [f64], group: usize) {
        self.links
            .iter()
            .enumerate()
            .skip(position)
            .for_each(|(link, uses)| {
                let through = &later[link + 1];
                uses.iter()
                    .filter(|(used, _)| *used == position)
                    .for_each(|(_, derivative)| {
                        slopes
                            .iter_mut()
                            .zip(through.chunks(group).zip(derivative.chunks(group)))
                            .for_each(|(slope, (through, derivative))| {
                                *slope += through
                                    .iter()
                                    .zip(derivative)
                                    .map(|(t, d)| t * d)
                                    .sum::<f64>();
                            });
                    });
            });
    }
}

/// Returns the target of the trunk expression at `index` and the weight of
/// the target, for each sample of the expression: each row of the table,
/// or each slot of each row for an expression of the slot level. Returns
/// `None` if no output depends on the trunk expression.
///
/// The table has no targets for a trunk expression, so the errors of the
/// outputs give them. The backward pass of each output gives the
/// derivative of the output with respect to the trunk value `t`. To first
/// order, a change `d` of `t` in one sample changes the loss of the row by
/// `curvature * d^2 - 2 * gradient * d` (see [`Pull`]). With a small
/// damping `m`, this is `(curvature + m) * (d - gradient / (curvature +
/// m))^2` plus a constant. The target is thus `t + gradient / (curvature +
/// m)`, and the sample has the weight `curvature + m`.
///
/// An output depends on a value of the slot level through the sum over the
/// slots, and through each later trunk expression that uses the value
/// (see [`Chain`]). The target of a slot does not use the changes of the
/// other slots of the row. Each slot thus gets the whole error of the
/// row, as in one step of the fit of an additive model.
pub(super) fn trunk_targets(
    index: usize,
    candidate: &Candidate,
    batches: &[Batch],
    evaluation: &Evaluation,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let rows = evaluation.inputs().sample_count();
    let trunk = candidate.trunk();
    let level = trunk_levels(trunk, evaluation.table())?[index];
    let slots = evaluation.table().slot_count().unwrap_or(1);
    let samples = match level {
        Level::Row => 1,
        Level::Slot => slots,
    };
    // A table with no slots does not need the values of the trunk.
    let trunk_values = match evaluation.table().slot_count() {
        Some(_) => Some(evaluation.trunk_values(trunk)?),
        None => None,
    };
    let chain = Chain::new(index, candidate, evaluation, trunk_values.as_ref())?;
    let names: Vec<String> = chain.members.iter().map(|m| trunk_name(*m)).collect();
    let pulls = candidate
        .outputs()
        .iter()
        .zip(batches)
        .zip(evaluation.variances())
        .try_fold(
            vec![Pull::default(); rows * samples],
            |mut pulls, ((node, batch), variance)| {
                let program = Program::new(node);
                let ids: Vec<Vec<NodeId>> = names
                    .iter()
                    .map(|name| program.variable_ids(name).collect())
                    .collect();
                if ids.iter().all(Vec::is_empty) {
                    return Some(pulls);
                }
                let constants: Vec<f64> = program
                    .constants(node)
                    .expect("the program is the program of the expression");
                let mut evaluator = program.evaluator::<f64>(batch);
                let mut residuals = Vec::with_capacity(rows);
                let mut direct = vec![vec![0.0; rows]; ids.len()];
                for row in 0..rows {
                    let backward = evaluator.forward(row, &constants)?.backward();
                    residuals.push(backward.residual()?);
                    ids.iter().zip(&mut direct).for_each(|(ids, direct)| {
                        direct[row] = ids.iter().filter_map(|id| backward.sensitivity(*id)).sum();
                    });
                }
                let slopes = chain.slopes(&direct, samples, slots);
                pulls
                    .chunks_mut(samples)
                    .zip(slopes.chunks(samples))
                    .zip(&residuals)
                    .for_each(|((pulls, slopes), residual)| {
                        pulls.iter_mut().zip(slopes).for_each(|(pull, slope)| {
                            let gradient = slope * residual / variance;
                            let curvature = slope * slope / variance;
                            // A root or a quotient can have an infinite
                            // derivative. Such a sample gives no
                            // information.
                            if gradient.is_finite() && curvature.is_finite() {
                                pull.gradient += gradient;
                                pull.curvature += curvature;
                            }
                        });
                    });
                Some(pulls)
            },
        )?;
    let mean = pulls.iter().map(|p| p.curvature).sum::<f64>() / pulls.len() as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    let weights: Vec<f64> = pulls.iter().map(|p| p.curvature + DAMPING * mean).collect();
    let current: Vec<Option<f64>> = match (level, trunk_values) {
        (Level::Slot, Some(mut values)) => values.samples.swap_remove(index),
        _ => values(&trunk[index], evaluation.inputs()),
    };
    let targets = current
        .into_iter()
        .zip(pulls.iter().zip(&weights))
        .map(|(value, (pull, weight))| value.map(|v| v + pull.gradient / weight))
        .collect::<Option<Vec<_>>>()?;
    Some((targets, weights))
}

/// Returns the batch of the columns that the trunk expression at `index`
/// can use, with a target for each sample, and the weight of each sample.
/// Returns `None` if no output depends on the expression. See
/// [`trunk_targets`].
///
/// The batch of an expression of the row level has the input columns. The
/// batch of an expression of the slot level has one sample for each slot
/// of each row, with the stems and each earlier trunk expression.
pub(super) fn trunk_site(
    index: usize,
    candidate: &Candidate,
    batches: &[Batch],
    evaluation: &Evaluation,
) -> Option<(Batch, Vec<f64>)> {
    let (targets, weights) = trunk_targets(index, candidate, batches, evaluation)?;
    let trunk = candidate.trunk();
    let batch = match trunk_levels(trunk, evaluation.table())?[index] {
        Level::Row => evaluation.inputs().clone(),
        Level::Slot => evaluation.slot_batch_before(index, &evaluation.trunk_values(trunk)?)?,
    };
    // An overflow can make a target infinite. The trunk expression then
    // has no batch.
    batch
        .with_targets(targets)
        .ok()
        .map(|batch| (batch, weights))
}

/// Returns the batch of [`trunk_site`] with the rows drawn in proportion
/// to their weights, or `None` if no output depends on the expression.
///
/// A batch has no weights, so the function draws the samples in
/// proportion to their weights. The squared error over the batch is then
/// in proportion to the first-order model of the loss of the candidate.
/// The batch has one sample for each row of the table.
fn trunk_batch(
    index: usize,
    candidate: &Candidate,
    batches: &[Batch],
    evaluation: &Evaluation,
) -> Option<Batch> {
    let (batch, weights) = trunk_site(index, candidate, batches, evaluation)?;
    // An overflow can make the sum of the weights infinite. The trunk
    // expression then has no batch.
    batch
        .resample(&weights, evaluation.inputs().sample_count())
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

    /// Returns the values, the targets and the weights of the trunk
    /// expression at `index` of the model over the table with 2 outputs
    /// that share `g = a[el] * (r - 1)`.
    fn slot_targets(text: &str, index: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let table = crate::table::shared_slot_table(200);
        let evaluation = Evaluation::new(&table);
        let candidate = Candidate::parse(text, &table).unwrap();
        let batches = evaluation.batches(&candidate).unwrap();
        let (targets, weights) = trunk_targets(index, &candidate, &batches, &evaluation).unwrap();
        let values = evaluation.trunk_values(candidate.trunk()).unwrap().samples[index]
            .iter()
            .map(|value| value.unwrap())
            .collect();
        (values, targets, weights)
    }

    #[test]
    fn slot_targets_of_an_exact_model_are_the_values() {
        let text = "t0 = el[B: 3, A: 2] * (r - 1)\nt1 = t0 * ux\nt2 = t0 * uy\nfa = t1\nfb = t2";
        (0..3).for_each(|index| {
            let (values, targets, _) = slot_targets(text, index);
            // One value for each of the 3 slots of each row.
            assert_eq!(values.len(), 600);
            values.iter().zip(&targets).for_each(|(value, target)| {
                assert!((value - target).abs() < 1e-9, "{target} for {value}");
            });
        });
    }

    #[test]
    fn slot_targets_of_a_shared_expression_have_the_scale_that_the_outputs_need() {
        // The shared expression is half of the true one. The outputs use
        // it only through `t1` and `t2`. The weighted least squares fit of
        // `targets = c * values` gives a factor between 1 and 2. The
        // factor is less than 2, because the target of a slot does not
        // use the errors of the other slots.
        let text = "t0 = el[B: 3/2, A: 1] * (r - 1)\nt1 = t0 * ux\nt2 = t0 * uy\nfa = t1\nfb = t2";
        let (values, targets, weights) = slot_targets(text, 0);
        let sum = |f: &dyn Fn(usize) -> f64| (0..values.len()).map(f).sum::<f64>();
        let factor = sum(&|i| weights[i] * values[i] * targets[i])
            / sum(&|i| weights[i] * values[i] * values[i]);
        assert!((1.4..2.2).contains(&factor), "the factor is {factor}");
    }

    #[test]
    fn a_slot_sum_has_a_batch_with_a_sample_for_each_row() {
        let table = crate::table::shared_slot_table(50);
        let evaluation = Evaluation::new(&table);
        let text = "t0 = r - 1\nt1 = t0 * ux\nfa = t1\nfb = t0";
        let candidate = Candidate::parse(text, &table).unwrap();
        let sites: Vec<Site> = Site::all(&candidate, &table).collect();
        assert_eq!(
            sites,
            [
                Site::Output(0),
                Site::Output(1),
                Site::Trunk(0),
                Site::Trunk(1)
            ]
        );
        let batch = Site::Trunk(1).batch(&candidate, &evaluation).unwrap();
        assert_eq!(batch.sample_count(), 50);
        // The batch has the stems and the earlier trunk expression.
        assert!(batch.column("r").is_some() && batch.column("t0").is_some());
        assert!(Site::Trunk(0).batch(&candidate, &evaluation).is_some());
    }
}
