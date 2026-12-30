//! The objective: the score of a candidate from its loss and its
//! complexity.

use crate::candidate::Candidate;
use crate::expr::LARGE_CONSTANT;

/// The score of a candidate. The population compares candidates by their
/// score. A lower score is better.
pub trait Objective: Send + Sync {
    /// Returns the score of a candidate with this loss. Lower is better.
    fn score(&self, loss: f64, candidate: &Candidate) -> f64;
}

/// An objective that adds a penalty in proportion to the number of nodes
/// of the candidate:
/// `score = loss * (1 + relative * size) + per_node * size`, with
/// `size = nodes + per_decade * decades`.
///
/// `nodes` is the sum over the trunk expressions and the outputs. Each
/// trunk expression counts one time. An embedding counts as 4 nodes, and
/// an entry of an embedding with no variable counts as 0 nodes.
///
/// `decades` is the size of the large constants: each constant with a
/// magnitude above `large_constant` adds the number of factors of 10
/// between its magnitude and `large_constant`. An entry of an embedding
/// counts here. Two models with the same values can differ in the
/// magnitude of their constants, for example `t0 = 100000 * x`,
/// `y = 1/100000 * t0 * z`. The fit does not change such a pair of
/// constants, and large constants make the fit less exact and the model
/// more difficult to read. With this part, the model with the smaller
/// constants has the better score.
///
/// The loss of an output is relative to the variance of its targets. With
/// the defaults, a node must decrease the loss by about 0.1% of the loss,
/// and by at least 0.001% of the variance of an output, to improve the
/// score.
///
/// The default of `relative` comes from the large tables. A first term of
/// a model for a table with many columns or several outputs has tens of
/// nodes and removes a few percent of the total loss. With a penalty of
/// 1% or more for each node, the search returns constants for such a
/// table. The synthetic problems recover a little less often with the
/// small penalty than with 10% (`EXPERIMENTS.md`).
///
/// The relative penalty adapts to the noise in the targets. The loss of
/// the best model is about the variance of the noise. A node that fits the
/// noise decreases this loss by a small part only, so it does not improve
/// the score. A node of the correct structure decreases the loss by a
/// large part, for small noise and for large noise. A penalty that is the
/// same for each loss is too large for small noise or too small for large
/// noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeCountPenalty {
    /// The penalty for each node, as a part of the variance of an output.
    pub per_node: f64,
    /// The penalty for each node, as a part of the loss.
    pub relative: f64,
    /// The number of nodes that a constant counts as for each factor of 10
    /// of its magnitude above `large_constant`. With 0, the magnitude of a
    /// constant has no effect on the score.
    pub per_decade: f64,
    /// The magnitude above which a constant adds to the score.
    pub large_constant: f64,
}

impl Default for NodeCountPenalty {
    fn default() -> Self {
        Self {
            per_node: 1e-5,
            relative: 0.001,
            per_decade: 1.0,
            large_constant: LARGE_CONSTANT,
        }
    }
}

impl Objective for NodeCountPenalty {
    fn score(&self, loss: f64, candidate: &Candidate) -> f64 {
        let decades = if self.per_decade == 0.0 {
            0.0
        } else {
            candidate.large_constant_decades(self.large_constant)
        };
        let size = candidate.node_count() as f64 + self.per_decade * decades;
        loss * (1.0 + self.relative * size) + self.per_node * size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};

    #[test]
    fn penalty_counts_the_nodes_of_the_trunk_and_the_outputs() {
        let options = CsvOptions {
            outputs: vec!["a".to_string(), "b".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv("x,a,b\n1,2,3\n".as_bytes(), &options).unwrap();
        // The trunk has 3 nodes, `a` has 1 node and `b` has 3 nodes.
        let candidate = Candidate::parse("t0 = x * x\na = t0\nb = t0 + 1", &table).unwrap();
        let objective = NodeCountPenalty {
            per_node: 0.5,
            relative: 0.0,
            ..NodeCountPenalty::default()
        };
        assert_eq!(objective.score(1.0, &candidate), 1.0 + 0.5 * 7.0);
    }

    #[test]
    fn relative_penalty_is_in_proportion_to_the_loss() {
        let candidate = Candidate::parse("y = c[Yes: 1, No: 2] * x", &category_table()).unwrap();
        let objective = NodeCountPenalty {
            per_node: 0.0,
            relative: 0.1,
            ..NodeCountPenalty::default()
        };
        // The candidate has 6 nodes.
        assert_eq!(objective.score(0.0, &candidate), 0.0);
        assert!((objective.score(2.0, &candidate) - 2.0 * 1.6).abs() < 1e-12);
    }

    #[test]
    fn a_node_that_decreases_a_large_loss_by_a_small_part_does_not_improve_the_score() {
        let table = category_table();
        let short = Candidate::parse("y = x", &table).unwrap();
        let long = Candidate::parse("y = x + 1", &table).unwrap();
        // Each node costs 10% of the loss.
        let objective = NodeCountPenalty {
            relative: 0.1,
            ..NodeCountPenalty::default()
        };
        // 2 more nodes decrease the loss by 5%.
        assert!(objective.score(0.0095, &long) > objective.score(0.01, &short));
        // 2 more nodes decrease the loss by 50%.
        assert!(objective.score(0.005, &long) < objective.score(0.01, &short));
    }

    #[test]
    fn a_large_constant_counts_as_nodes() {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv("x,y\n1,2\n".as_bytes(), &options).unwrap();
        let small = Candidate::parse("y = 10000 * x", &table).unwrap();
        let large = Candidate::parse("y = 10000000 * x", &table).unwrap();
        let objective = NodeCountPenalty {
            per_node: 1.0,
            relative: 0.0,
            ..NodeCountPenalty::default()
        };
        assert_eq!(objective.score(0.0, &small), 3.0);
        // The constant is 3 factors of 10 above the limit.
        assert!((objective.score(0.0, &large) - 6.0).abs() < 1e-9);
        let off = NodeCountPenalty {
            per_decade: 0.0,
            ..objective
        };
        assert_eq!(off.score(0.0, &large), 3.0);
    }

    fn category_table() -> crate::table::Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        read_csv("x,c,y\n1,Yes,2\n2,No,3\n".as_bytes(), &options).unwrap()
    }

    #[test]
    fn embedding_of_constants_counts_as_four_nodes() {
        let candidate = Candidate::parse("y = c[Yes: 1, No: 2] * x", &category_table()).unwrap();
        // The embedding counts 4, the product 1 and `x` 1.
        assert_eq!(
            NodeCountPenalty {
                per_node: 1.0,
                relative: 0.0,
                ..NodeCountPenalty::default()
            }
            .score(0.0, &candidate),
            6.0
        );
    }

    #[test]
    fn embedding_entry_with_a_variable_counts_its_nodes() {
        let candidate = Candidate::parse("y = c[Yes: 2 * x, No: 1]", &category_table()).unwrap();
        // The embedding counts 4, the entry `2 * x` 3 and the entry `1` 0.
        assert_eq!(
            NodeCountPenalty {
                per_node: 1.0,
                relative: 0.0,
                ..NodeCountPenalty::default()
            }
            .score(0.0, &candidate),
            7.0
        );
    }
}
