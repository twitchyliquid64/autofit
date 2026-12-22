//! The post-processing of each new candidate: simplification, the fit of
//! the constants, the validity checks and the score.

use std::ops::AddAssign;

use minicas::core::ast::{Node, NodeIndex, fold};
use minicas::rules::simplify;
use minicas::stats::{
    Batch, BatchTrace, ExprStats, FitOptions, Loss, Parameters, fit_constants, fittable_constants,
    log_space_candidates,
};

use crate::candidate::{Candidate, Scored};
use crate::evaluate::Evaluation;
use crate::objective::Objective;

/// The number of iterations of the fit of the constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitEffort {
    /// The usual fit: 50 iterations of Levenberg-Marquardt.
    Normal,
    /// A longer fit: 200 iterations. The `Fit` strategy uses it when the
    /// usual fit did not converge.
    Long,
}

impl FitEffort {
    /// Returns the largest number of iterations.
    fn iterations(self) -> usize {
        match self {
            Self::Normal => 50,
            Self::Long => 200,
        }
    }
}

/// The counts of the events of the post-processing. A minicas function
/// that fails for one candidate is not a failure of the search. The
/// candidate is discarded or kept as it is, and the event is counted here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Events {
    /// Candidates discarded because the fold or the simplification failed.
    pub simplify_failed: usize,
    /// Candidates discarded because an expression has too many nodes.
    pub too_large: usize,
    /// Fits that returned an error. The output keeps the constants that it
    /// had before the fit.
    pub fit_failed: usize,
    /// Candidates discarded because they have no real value for a row or
    /// their loss is not finite.
    pub invalid: usize,
}

impl AddAssign for Events {
    fn add_assign(&mut self, other: Self) {
        self.simplify_failed += other.simplify_failed;
        self.too_large += other.too_large;
        self.fit_failed += other.fit_failed;
        self.invalid += other.invalid;
    }
}

/// Returns the expression with each constant subexpression replaced by
/// its value, then simplified, or `None` if either step fails.
///
/// The fold comes first. The text `1/4` parses as the quotient of two
/// constants, and the fold makes it one constant. The simplification
/// keeps a constant as one node.
fn prepare(node: &Node) -> Option<Node> {
    let mut node = node.clone();
    fold(&mut node).ok()?;
    simplify(&mut node).ok()?;
    Some(node)
}

/// Returns the expression with its constants fitted to the targets of
/// the batch. If the fit fails, returns the expression unchanged and
/// counts the failure.
///
/// The constants to fit on a log scale come from the statistics of the
/// expression over `sample`, a batch with fewer rows, because the
/// statistics of each node are costly.
fn fit_output(
    node: &Node,
    batch: &Batch,
    sample: &Batch,
    effort: FitEffort,
    events: &mut Events,
) -> Node {
    if fittable_constants(node).is_empty() {
        return node.clone();
    }
    let stats = ExprStats::collect(node, sample, Loss::SquaredError);
    let log = log_space_candidates(node, &stats)
        .expect("the statistics are of the expression, so they are not stale");
    let options = FitOptions {
        parameters: Parameters::with_log_scale(node, &log),
        max_iterations: effort.iterations(),
        ..FitOptions::default()
    };
    match fit_constants(&BatchTrace::collect(node, batch), &options) {
        Ok(report) => report.expr,
        Err(_) => {
            events.fit_failed += 1;
            node.clone()
        }
    }
}

/// Returns the candidate after the post-processing, or `None` if the
/// candidate is discarded. Each discard and each failed fit is counted in
/// `events`.
///
/// 1. Fold and simplify each expression. Discard on failure.
/// 2. Discard if an expression has more than `max_nodes` nodes.
/// 3. Fit the constants of each output.
/// 4. Simplify each expression again. Discard on failure.
/// 5. Evaluate. Discard if the candidate is not valid.
/// 6. Score the candidate.
pub(crate) fn finish(
    candidate: &Candidate,
    effort: FitEffort,
    evaluation: &Evaluation,
    objective: &dyn Objective,
    max_nodes: usize,
    events: &mut Events,
) -> Option<Scored> {
    let Some(prepared) = candidate.try_map(prepare) else {
        events.simplify_failed += 1;
        return None;
    };
    let too_large = prepared
        .trunk()
        .iter()
        .chain(prepared.outputs())
        .any(|node| NodeIndex::new(node).node_count() > max_nodes);
    if too_large {
        events.too_large += 1;
        return None;
    }
    let batches = match evaluation.batches(&prepared) {
        Ok(batches) => batches,
        Err(_) => {
            events.invalid += 1;
            return None;
        }
    };
    // A candidate with a trunk needs the trunk values, so its statistics
    // use the full batches.
    let samples = if prepared.trunk().is_empty() {
        evaluation.sample_batches()
    } else {
        &batches
    };
    let fitted_outputs = prepared
        .outputs()
        .iter()
        .zip(batches.iter().zip(samples))
        .map(|(node, (batch, sample))| fit_output(node, batch, sample, effort, events))
        .collect();
    let fitted = Candidate::from_parts(
        prepared.trunk().to_vec(),
        fitted_outputs,
        prepared.shared_names().clone(),
    );
    let Some(simplified) = fitted.try_map(|node| {
        let mut node = node.clone();
        simplify(&mut node).ok().map(|()| node)
    }) else {
        events.simplify_failed += 1;
        return None;
    };
    match evaluation.loss(&simplified) {
        Ok(loss) => Some(Scored::new(simplified, loss, objective)),
        Err(_) => {
            events.invalid += 1;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::objective::NodeCountPenalty;
    use crate::table::Table;

    fn table() -> Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv("x,y\n0,2\n1,5\n2,8\n3,11\n".as_bytes(), &options).unwrap()
    }

    fn run(text: &str) -> (Option<Scored>, Events) {
        let table = table();
        let candidate = Candidate::parse(text, &table).unwrap();
        let mut events = Events::default();
        let result = finish(
            &candidate,
            FitEffort::Normal,
            &Evaluation::new(&table),
            &NodeCountPenalty::default(),
            60,
            &mut events,
        );
        (result, events)
    }

    #[test]
    fn fits_the_constants() {
        let (scored, _) = run("y = 3/4 * x + 1/4");
        let scored = scored.unwrap();
        assert!(
            scored.loss().total() < 1e-20,
            "{} {}",
            scored.candidate(),
            scored.loss().total()
        );
    }

    #[test]
    fn discards_an_invalid_candidate() {
        let (scored, events) = run("y = 1 / x");
        assert!(scored.is_none());
        assert_eq!(events.invalid, 1);
    }

    #[test]
    fn discards_a_candidate_with_too_many_nodes() {
        // Each level adds 3 nodes that the simplification cannot remove.
        let nested = (0..25).fold("x".to_string(), |inner, _| format!("|x + {inner}|"));
        let (scored, events) = run(&format!("y = {nested}"));
        assert!(scored.is_none());
        assert_eq!(events.too_large, 1);
    }

    #[test]
    fn keeps_a_candidate_with_no_constants() {
        let (scored, events) = run("y = x");
        assert!(scored.is_some());
        assert_eq!(events, Events::default());
    }
}
