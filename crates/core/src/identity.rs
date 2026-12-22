//! The identity of a candidate: a key of its structure, and a signature
//! that gives the similarity of two structures.
//!
//! Both ignore the values of the fitted constants. Both use the outputs
//! with the trunk expressions inlined, so a subexpression that moves into
//! the trunk does not change the identity.

use minicas::core::ast::{Node, Order};
use minicas::rules::simplify;
use minicas::stats::{StructureKey, StructureSignature};

use crate::candidate::{Candidate, trunk_name};

/// Returns the outputs of the candidate with each use of a trunk
/// expression replaced by the expression, then simplified. If the
/// simplification fails, the output keeps the form before the
/// simplification. A candidate with no trunk gives its outputs.
fn inlined_outputs(candidate: &Candidate) -> Vec<Node> {
    if candidate.trunk().is_empty() {
        return candidate.outputs().to_vec();
    }
    let names: Vec<String> = (0..candidate.trunk().len()).map(trunk_name).collect();
    candidate
        .outputs()
        .iter()
        .map(|output| {
            let mut node = output.clone();
            node.walk_mut(Order::Pre, &mut |n| {
                let trunk = n
                    .as_var()
                    .and_then(|var| names.iter().position(|name| name == var.ident()));
                if let Some(i) = trunk {
                    *n = candidate.trunk()[i].clone();
                }
            });
            let inlined = node.clone();
            // A failed simplification leaves a valid expression. The
            // identity then uses the expression before the simplification.
            simplify(&mut node).map_or(inlined, |()| node)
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
}
