//! The objective: the score of a candidate from its loss and its
//! complexity.

use crate::candidate::Candidate;

/// The score of a candidate. The population compares candidates by their
/// score. A lower score is better.
pub trait Objective: Send + Sync {
    /// Returns the score of a candidate with this loss. Lower is better.
    fn score(&self, loss: f64, candidate: &Candidate) -> f64;
}

/// An objective that adds a penalty in proportion to the number of nodes
/// of the candidate: `score = loss + per_node * nodes`.
///
/// The loss of an output is relative to the variance of its targets. With
/// the default of 0.001, a node must decrease the loss by 0.1% of the
/// variance of an output to improve the score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeCountPenalty {
    /// The penalty for each node.
    pub per_node: f64,
}

impl Default for NodeCountPenalty {
    fn default() -> Self {
        Self { per_node: 0.001 }
    }
}

impl Objective for NodeCountPenalty {
    fn score(&self, loss: f64, candidate: &Candidate) -> f64 {
        loss + self.per_node * candidate.node_count() as f64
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
        let objective = NodeCountPenalty { per_node: 0.5 };
        assert_eq!(objective.score(1.0, &candidate), 1.0 + 0.5 * 7.0);
    }
}
