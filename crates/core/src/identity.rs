//! The identity of a candidate: a key of its structure, and a signature
//! that gives the similarity of two structures.
//!
//! Both ignore the values of the fitted constants. Both use the outputs
//! with the trunk expressions inlined, so a subexpression that moves into
//! the trunk does not change the identity.

use minicas::core::ast::Node;
use minicas::rules::Cancellation;
use minicas::stats::{StructureKey, StructureSignature};

use crate::candidate::{Candidate, trunk_name};
use crate::expr::{node_count, substitute};
use crate::finish::{shorten_constants, simplify};

/// The largest number of nodes of an inlined output that the identity
/// simplifies.
///
/// A trunk expression with several uses can make an inlined output with
/// hundreds of nodes. The limit prevents a long simplification of such an
/// output. The limit is larger than the usual limit of 60 nodes for
/// one expression, so a candidate with no trunk rarely has the same
/// structure as such an output.
const MAX_SIMPLIFIED_NODES: usize = 100;

/// Returns the expression with each use of a trunk expression replaced by
/// the expression. A trunk expression that uses earlier trunk expressions
/// has them replaced first.
pub(crate) fn inline_trunk(node: &Node, trunk: &[Node]) -> Node {
    let names: Vec<String> = (0..trunk.len()).map(trunk_name).collect();
    let inline = |node: &Node, inlined: &[Node]| {
        substitute(node, |name| {
            let index = names.iter().position(|used| used == name)?;
            inlined.get(index).cloned()
        })
    };
    let inlined = trunk
        .iter()
        .fold(Vec::with_capacity(trunk.len()), |mut inlined, node| {
            let next = inline(node, &inlined);
            inlined.push(next);
            inlined
        });
    inline(node, &inlined)
}

/// Returns the outputs of the candidate with each use of a trunk
/// expression replaced by the expression, then simplified. If the
/// simplification fails or the output has more than 100 nodes, the output
/// keeps the form before the simplification. A candidate with no trunk
/// gives its outputs.
///
/// The simplification never has the cancellation step, which is slow. Two
/// equal candidates must get the same simplification, so a random choice
/// is not possible here.
///
/// All constants are short (see [`shorten_constants`]). The key contains
/// the constants of comparisons and exponents, so a candidate with no
/// trunk also gets short constants.
fn inlined_outputs(candidate: &Candidate) -> Vec<Node> {
    if candidate.trunk().is_empty() {
        return candidate
            .outputs()
            .iter()
            .cloned()
            .map(|mut output| {
                shorten_constants(&mut output);
                output
            })
            .collect();
    }
    candidate
        .outputs()
        .iter()
        .map(|output| {
            let mut node = inline_trunk(output, candidate.trunk());
            shorten_constants(&mut node);
            if node_count(&node) > MAX_SIMPLIFIED_NODES {
                return node;
            }
            let inlined = node.clone();
            // A failed simplification leaves a valid expression. The
            // identity then uses the expression before the simplification.
            simplify(&mut node, Cancellation::Skip).map_or(inlined, |()| node)
        })
        .collect()
}

/// A key of the structure of a candidate: equal for two candidates whose
/// outputs have the same structures, in the same order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CandidateKey(u64);

impl CandidateKey {
    /// Returns the key of the list of output keys.
    fn of(keys: impl IntoIterator<Item = StructureKey>) -> Self {
        // Combine the keys in order with the FNV-1a step on each 64-bit
        // key. The result depends on the order of the outputs.
        Self(keys.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, key| {
            (hash ^ key.value()).wrapping_mul(0x0000_0100_0000_01b3)
        }))
    }
}

/// The structure of each output of a candidate. It gives the similarity
/// of two candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateSignature {
    outputs: Vec<StructureSignature>,
    key: CandidateKey,
}

impl CandidateSignature {
    /// Returns the signature of the candidate.
    pub fn of(candidate: &Candidate) -> Self {
        let outputs: Vec<StructureSignature> = inlined_outputs(candidate)
            .iter()
            .map(StructureSignature::of)
            .collect();
        let key = CandidateKey::of(outputs.iter().map(StructureSignature::key));
        Self { outputs, key }
    }

    /// Returns the key of the structure.
    pub fn key(&self) -> CandidateKey {
        self.key
    }

    /// Returns the similarity of two candidates, in the range from 0 to 1:
    /// the mean of the similarities of the outputs. Two candidates with the
    /// same structure have the similarity 1.
    pub fn similarity(&self, other: &Self) -> f64 {
        let sum: f64 = self
            .outputs
            .iter()
            .zip(&other.outputs)
            .map(|(a, b)| a.similarity(b))
            .sum();
        sum / self.outputs.len().max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::table::Table;

    fn table() -> Table {
        let options = CsvOptions {
            outputs: vec!["a".to_string(), "b".to_string()],
            ..CsvOptions::default()
        };
        read_csv("x,y,a,b\n1,2,3,4\n".as_bytes(), &options).unwrap()
    }

    fn signature(text: &str) -> CandidateSignature {
        CandidateSignature::of(&Candidate::parse(text, &table()).unwrap())
    }

    #[test]
    fn a_long_threshold_in_the_trunk_does_not_change_the_key() {
        let inline = "a = {x * y if x < 1.23456789012345; otherwise y}\nb = x";
        let trunk = "t0 = {x * y if x < 1.23456789012345; otherwise y}\na = t0\nb = x";
        assert_eq!(signature(inline).key(), signature(trunk).key());
    }

    #[test]
    fn constants_do_not_change_the_key() {
        assert_eq!(
            signature("a = 2 * x + 1\nb = y").key(),
            signature("a = 5 * x + 3\nb = y").key()
        );
    }

    #[test]
    fn order_of_the_outputs_changes_the_key() {
        assert_ne!(
            signature("a = x\nb = y").key(),
            signature("a = y\nb = x").key()
        );
    }

    #[test]
    fn trunk_is_inlined() {
        let with_trunk = signature("t0 = x * y\na = t0 + 1\nb = 2t0");
        let without = signature("a = x * y + 1\nb = 2 * x * y");
        assert_eq!(with_trunk.key(), without.key());
        assert_eq!(with_trunk.similarity(&without), 1.0);
    }

    #[test]
    fn similarity_is_the_mean_of_the_outputs() {
        let a = signature("a = x\nb = x + y");
        let b = signature("a = x\nb = x * y");
        // The first outputs are the same. The second outputs have the
        // similarity 0.25 (see `StructureSignature::similarity`).
        assert_eq!(a.similarity(&b), (1.0 + 0.25) / 2.0);
    }

    #[test]
    fn a_large_inlined_output_has_an_identity_without_a_long_calculation() {
        // The expansion of the inlined output has a very large number of
        // terms, so the simplification of it takes many seconds.
        let table = read_csv(
            "a,b,c,y\n1,2,3,4\n2,3,5,1\n".as_bytes(),
            &CsvOptions {
                outputs: vec!["y".to_string()],
                ..CsvOptions::default()
            },
        )
        .unwrap();
        let text = "t0 = 2/7 * (1121/3 * ((((3/7 * a + 5/3) * b + 2/9) * a + 7/5) * (b + (5/7 * a + 1/3))) - 6/5 * a)\n\
            y = 1/3 * |((((2/9 * t0 + 1/7) * (3/5 * b + 2/3) + 4/9) * (t0 + 5/9)) * (c + 3/7 * t0 - 2/5 * a - 1/9) + 5/4) * (a + (t0 + 7/6)) - 9/8 * t0 + 2/7| - 1/6";
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let candidate = Candidate::parse(text, &table).unwrap();
            sender.send(CandidateSignature::of(&candidate)).unwrap();
        });
        let result = receiver.recv_timeout(std::time::Duration::from_secs(2));
        assert!(result.is_ok(), "the calculation takes too long");
    }
}
