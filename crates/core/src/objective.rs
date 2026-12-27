//! The objective: the score of a candidate from its loss and its
//! complexity.

use minicas::core::ast::Node;

use crate::candidate::Candidate;

/// The number of nodes that an embedding counts as, without its entries.
const EMBEDDING_NODES: usize = 4;

/// Returns the number of nodes of the expression for the penalty. An
/// embedding counts as 4 nodes. An entry of an embedding that has no
/// variable counts as 0 nodes, because a table of constants is one choice
/// per category and not a more complex expression. Each other entry and
/// each other node counts as usual.
fn penalty_nodes(node: &Node) -> usize {
    match node.as_embed() {
        Some(embed) => {
            let entries: usize = embed
                .entries()
                .filter(|(_, entry)| entry.variables().next().is_some())
                .map(|(_, entry)| penalty_nodes(entry))
                .sum();
            EMBEDDING_NODES + entries
        }
        None => 1 + node.children().map(penalty_nodes).sum::<usize>(),
    }
}

/// The score of a candidate. The population compares candidates by their
/// score. A lower score is better.
pub trait Objective: Send + Sync {
    /// Returns the score of a candidate with this loss. Lower is better.
    fn score(&self, loss: f64, candidate: &Candidate) -> f64;
}

/// An objective that adds a penalty in proportion to the number of nodes
/// of the candidate:
/// `score = loss * (1 + relative * nodes) + per_node * nodes`.
///
/// `nodes` is the sum over the trunk expressions and the outputs. Each
/// trunk expression counts one time. An embedding counts as 4 nodes, and
/// an entry of an embedding with no variable counts as 0 nodes.
///
/// The loss of an output is relative to the variance of its targets. With
/// the defaults, a node must decrease the loss by about 10% of the loss,
/// and by at least 0.001% of the variance of an output, to improve the
/// score.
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
}

impl Default for NodeCountPenalty {
    fn default() -> Self {
        Self {
            per_node: 1e-5,
            relative: 0.1,
        }
    }
}

impl Objective for NodeCountPenalty {
    fn score(&self, loss: f64, candidate: &Candidate) -> f64 {
        let nodes: usize = candidate
            .trunk()
            .iter()
            .chain(candidate.outputs())
            .map(penalty_nodes)
            .sum();
        let nodes = nodes as f64;
        loss * (1.0 + self.relative * nodes) + self.per_node * nodes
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
        };
        assert_eq!(objective.score(1.0, &candidate), 1.0 + 0.5 * 7.0);
    }

    #[test]
    fn relative_penalty_is_in_proportion_to_the_loss() {
        let candidate = Candidate::parse("y = c[Yes: 1, No: 2] * x", &category_table()).unwrap();
        let objective = NodeCountPenalty {
            per_node: 0.0,
            relative: 0.1,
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
        let objective = NodeCountPenalty::default();
        // 2 more nodes decrease the loss by 5%.
        assert!(objective.score(0.0095, &long) > objective.score(0.01, &short));
        // 2 more nodes decrease the loss by 50%.
        assert!(objective.score(0.005, &long) < objective.score(0.01, &short));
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
                relative: 0.0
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
                relative: 0.0
            }
            .score(0.0, &candidate),
            7.0
        );
    }
}
