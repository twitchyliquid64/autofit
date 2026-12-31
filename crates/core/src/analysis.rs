//! The data about the errors of a candidate that the scoring and the
//! strategies share.

use std::sync::OnceLock;

use minicas::stats::{ExprStats, Loss as LossKind};

use crate::candidate::Candidate;
use crate::evaluate::Evaluation;

/// The smallest number of rows on each side of a step.
const MIN_SIDE: usize = 5;

/// The residuals of a candidate, and the statistics that come from them.
///
/// The scoring calculates the residuals. The first strategy that needs a
/// statistic calculates it, and the later strategies use the same value.
/// Several jobs of one round can use the analysis of one member at the
/// same time.
#[derive(Debug, Default)]
pub(crate) struct Analysis {
    /// The residuals of each output, one for each row that the strategies
    /// use. See [`Evaluation::statistics`].
    residuals: Vec<Vec<f64>>,
    /// The result of [`Analysis::step`].
    step: OnceLock<f64>,
    /// The result of [`Analysis::stats`] for each output.
    stats: Vec<OnceLock<ExprStats>>,
}

impl Analysis {
    /// Returns the analysis of a candidate with these residuals.
    pub(crate) fn new(residuals: Vec<Vec<f64>>) -> Self {
        Self {
            stats: residuals.iter().map(|_| OnceLock::new()).collect(),
            step: OnceLock::new(),
            residuals,
        }
    }

    /// Returns the residuals of the output, one for each row that the
    /// strategies use: the target minus the value.
    pub(crate) fn residuals(&self, output: usize) -> &[f64] {
        &self.residuals[output]
    }

    /// Returns the statistics of each node of the output expression over
    /// the rows of `evaluation`, which are the rows that the strategies
    /// use. The candidate must be the candidate of the analysis.
    pub(crate) fn stats(
        &self,
        output: usize,
        candidate: &Candidate,
        evaluation: &Evaluation,
    ) -> &ExprStats {
        let cell = &self.stats[output];
        if let Some(stats) = cell.get() {
            return stats;
        }
        // The calculation is not inside `get_or_init`. For a large table
        // it waits for the thread pool, and a thread that waits can start
        // a second job for the same member. That job would wait for the
        // cell, which its own thread initializes, and never continue.
        // Two jobs can calculate the statistics at the same time. They
        // get equal values, and the cell keeps the first.
        let batches = evaluation
            .batches(candidate)
            .expect("a scored candidate has a real value for each row");
        let stats = ExprStats::collect(
            &candidate.outputs()[output],
            &batches[output],
            LossKind::SquaredError,
        );
        cell.get_or_init(|| stats)
    }

    /// Returns the size of the largest step in the residuals, in the range
    /// from 0 to 1: the largest part of the variance of the residuals of
    /// one output that two constants explain, one for the rows below a
    /// value of a real input column and one for the rows above it.
    pub(crate) fn step(&self, evaluation: &Evaluation) -> f64 {
        *self.step.get_or_init(|| {
            self.residuals
                .iter()
                .flat_map(|residuals| {
                    evaluation
                        .orders()
                        .iter()
                        .map(|order| largest_step(residuals, order))
                })
                .fold(0.0, f64::max)
        })
    }
}

/// Returns the largest part of the variance of the residuals that two
/// constants explain, one for the first rows of the order and one for the
/// other rows. Returns 0 if the residuals are all equal.
fn largest_step(residuals: &[f64], order: &[usize]) -> f64 {
    let count = residuals.len() as f64;
    let mean = residuals.iter().sum::<f64>() / count;
    let total: f64 = residuals.iter().map(|r| (r - mean).powi(2)).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let explained = order
        .iter()
        .scan(0.0, |sum, row| {
            *sum += residuals[*row] - mean;
            Some(*sum)
        })
        .enumerate()
        .take(order.len().saturating_sub(MIN_SIDE))
        .skip(MIN_SIDE - 1)
        .map(|(i, sum)| {
            let below = (i + 1) as f64;
            sum * sum * (1.0 / below + 1.0 / (count - below))
        })
        .fold(0.0, f64::max);
    explained / total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};

    /// Returns the evaluation of a table with the columns `x` and `y`.
    fn evaluation(y: impl Fn(f64) -> f64) -> Evaluation {
        let rows: Vec<String> = (0..20)
            .map(|i| f64::from((i * 7) % 20))
            .map(|x| format!("{x},{}", y(x)))
            .collect();
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv(format!("x,y\n{}", rows.join("\n")).as_bytes(), &options).unwrap();
        Evaluation::new(&table)
    }

    fn analysis(evaluation: &Evaluation, text: &str) -> (Candidate, Analysis) {
        let candidate = Candidate::parse(text, evaluation.table()).unwrap();
        let residuals = evaluation.evaluate(&candidate).unwrap().residuals;
        (candidate, Analysis::new(residuals))
    }

    #[test]
    fn a_step_in_the_residuals_explains_all_of_their_variance() {
        let evaluation = evaluation(|x| if x < 9.5 { 1.0 } else { 4.0 });
        let step = analysis(&evaluation, "y = 2").1.step(&evaluation);
        assert!((step - 1.0).abs() < 1e-12, "{step}");
    }

    #[test]
    fn residuals_that_change_sign_in_each_row_have_a_small_step() {
        let evaluation = evaluation(|x| if x % 2.0 == 0.0 { 1.0 } else { -1.0 });
        let step = analysis(&evaluation, "y = 0").1.step(&evaluation);
        assert!(step < 0.05, "{step}");
    }

    #[test]
    fn an_exact_candidate_has_no_step() {
        let evaluation = evaluation(|x| x);
        assert_eq!(analysis(&evaluation, "y = x").1.step(&evaluation), 0.0);
    }

    #[test]
    fn the_residuals_are_the_targets_minus_the_values() {
        let evaluation = evaluation(|x| x + 3.0);
        let (_, analysis) = analysis(&evaluation, "y = x");
        assert_eq!(analysis.residuals(0), [3.0; 20]);
    }

    #[test]
    fn the_statistics_are_calculated_one_time() {
        let evaluation = evaluation(|x| x + 3.0);
        let (candidate, analysis) = analysis(&evaluation, "y = 2 * x");
        let first: *const ExprStats = analysis.stats(0, &candidate, &evaluation);
        assert!(std::ptr::eq(
            first,
            analysis.stats(0, &candidate, &evaluation)
        ));
    }

    #[test]
    fn jobs_for_one_member_get_the_statistics_at_the_same_time() {
        use rayon::prelude::*;
        use std::sync::Arc;
        use std::sync::mpsc;
        use std::time::Duration;

        let table = crate::table::slot_table(400);
        let text = "t0 = el[B: 3, A: 2] * (r - 3/4)\nt1 = t0 * u\ny = t1 + x / 3";
        let candidate = Arc::new(Candidate::parse(text, &table).unwrap());
        // The trunk values come from the chunks on several threads.
        let evaluation = Arc::new(Evaluation::with_chunk_rows(&table, 4));
        let (sender, receiver) = mpsc::channel();
        // The work runs on its own thread, so that a deadlock fails the
        // test and does not stop it.
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(16)
                .build()
                .unwrap();
            pool.install(|| {
                (0..300).for_each(|_| {
                    let residuals = evaluation.evaluate(&candidate).unwrap().residuals;
                    let analysis = Analysis::new(residuals);
                    (0..64).into_par_iter().for_each(|_| {
                        analysis.stats(0, &candidate, &evaluation);
                    });
                });
            });
            sender.send(()).unwrap();
        });
        assert!(receiver.recv_timeout(Duration::from_secs(60)).is_ok());
    }
}
