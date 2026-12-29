//! Functions on expressions that several modules use.

use minicas::core::ast::{BinaryOp, Node, Order};
use minicas::core::{Path, Ty, TyValue};
use rand::RngExt;

use crate::rng::SearchRng;

/// Returns the constant with the exact value of the float.
///
/// # Panics
///
/// Panics if the value is NaN or infinite.
pub(crate) fn constant(value: f64) -> Node {
    Node::constant(TyValue::try_from(value).expect("the constant is finite"))
}

/// Returns `scale * node + offset`.
pub(crate) fn affine(scale: f64, node: Node, offset: f64) -> Node {
    constant(scale) * node + constant(offset)
}

/// Returns true if the node can have a real value. A comparison has a
/// boolean value, and an edit must not change it to a real expression.
pub(crate) fn is_real(node: &Node) -> bool {
    !matches!(node.returns(), Some(Ty::Bool | Ty::Enum(_)))
}

/// The number of nodes that an embedding counts as, without its entries.
const EMBEDDING_NODES: usize = 4;

/// Returns the number of nodes of the expression. The score, each limit
/// of the size and the size of a model in a report use this number.
///
/// An embedding counts as 4 nodes. An entry of an embedding that has no
/// variable counts as 0 nodes, because a table of constants is one choice
/// for each category and not a more complex expression. Each other entry
/// and each other node counts as 1 node for each node of the tree.
pub(crate) fn node_count(node: &Node) -> usize {
    match node.as_embed() {
        Some(embed) => {
            let entries: usize = embed
                .entries()
                .filter(|(_, entry)| entry.variables().next().is_some())
                .map(|(_, entry)| node_count(entry))
                .sum();
            EMBEDDING_NODES + entries
        }
        None => 1 + node.children().map(node_count).sum::<usize>(),
    }
}

/// The magnitude above which a constant is large for the default
/// objective and for the `Rescale` strategy.
pub(crate) const LARGE_CONSTANT: f64 = 1e4;

/// Returns the size of the large constants of the expression: the sum,
/// over the constants with a magnitude above `limit`, of the number of
/// factors of 10 between the magnitude and `limit`. A constant of
/// `1000 * limit` adds 3. The sum includes the entries of each embedding.
pub(crate) fn large_constant_decades(node: &Node, limit: f64) -> f64 {
    node.iter()
        .filter_map(|n| n.as_const()?.value().to_f64())
        .map(|value| (value.abs() / limit).log10())
        .filter(|decades| *decades > 0.0)
        .sum()
}

/// Returns true if the expression uses the variable with the name.
pub(crate) fn uses_variable(node: &Node, name: &str) -> bool {
    node.variables().any(|var| var.ident() == name)
}

/// Returns the expression with each variable replaced by the result of
/// `new` for its name. A variable for which `new` returns `None` does not
/// change.
pub(crate) fn substitute(node: &Node, new: impl Fn(&str) -> Option<Node>) -> Node {
    let mut node = node.clone();
    node.walk_mut(Order::Pre, &mut |n| {
        if let Some(replacement) = n.as_var().and_then(|var| new(var.ident())) {
            *n = replacement;
        }
    });
    node
}

/// Returns the expression with `new` in the place of the subexpression at
/// the path, or `None` if the expression has no such path.
pub(crate) fn replace_at(node: &Node, path: &Path, new: Node) -> Option<Node> {
    let mut node = node.clone();
    *node.get_mut(path.iter())? = new;
    Some(node)
}

/// Returns the terms of the sum. An expression that is not an addition is
/// one term.
pub(crate) fn addends(node: &Node) -> Vec<&Node> {
    match node.as_binary() {
        Some(sum) if sum.op() == BinaryOp::Add => [addends(sum.lhs()), addends(sum.rhs())].concat(),
        _ => vec![node],
    }
}

/// Returns the expression without one random term, if it is a sum. With the
/// same probability as each term, returns the expression unchanged.
pub(crate) fn without_a_term(node: &Node, rng: &mut SearchRng) -> Node {
    let terms = addends(node);
    let removed = rng.random_range(0..=terms.len());
    if terms.len() == 1 || removed == terms.len() {
        return node.clone();
    }
    terms
        .into_iter()
        .enumerate()
        .filter(|(i, _)| *i != removed)
        .map(|(_, term)| term.clone())
        .reduce(|sum, term| sum + term)
        .expect("a sum has at least two terms")
}

#[cfg(test)]
mod tests {
    use super::*;
    use minicas::core::ast::NodeIndex;

    #[test]
    fn an_embedding_counts_as_four_nodes_and_its_entries_with_a_variable() {
        let count = |text: &str| node_count(&text.parse::<Node>().unwrap());
        // Each entry is a constant.
        assert_eq!(count("c[A: 1, B: 2]"), 4);
        assert_eq!(count("c[A: 1, B: 2, C: 3, D: 4]"), 4);
        // The entry `2 * x` has 3 nodes.
        assert_eq!(count("c[A: 2 * x, B: 1]"), 7);
        // The product and `x` have 1 node each.
        assert_eq!(count("c[A: 1, B: 2] * x"), 6);
        // An embedding of constants in an entry with a variable counts as 4.
        assert_eq!(count("c[A: x * d[P: 1, Q: 2], B: 1]"), 10);
        // An entry that is an embedding has the variable of its category,
        // so it counts.
        assert_eq!(count("c[A: d[P: 1, Q: 2], B: d[P: 3, Q: 4]]"), 12);
    }

    #[test]
    fn large_constant_decades_adds_the_factors_of_ten_above_the_limit() {
        let decades = |text: &str| {
            let mut node: Node = text.parse().unwrap();
            minicas::core::ast::fold(&mut node).unwrap();
            large_constant_decades(&node, 1e4)
        };
        assert_eq!(decades("9999 * x + 1/100000"), 0.0);
        assert!((decades("1000000 * x - 100000") - 3.0).abs() < 1e-12);
        // The entries of an embedding count, and the sign does not.
        assert!((decades("c[A: -10000000, B: 2] * x") - 3.0).abs() < 1e-12);
    }

    #[test]
    fn the_node_count_with_no_embedding_is_the_count_of_the_node_index() {
        [
            "x",
            "2 * x + 1",
            "{x + 1 if x < 2; otherwise max(x, z) / 3}",
            "2 * x * root(pow(x, 3), 2) - |z|",
        ]
        .iter()
        .for_each(|text| {
            let node: Node = text.parse().unwrap();
            assert_eq!(
                node_count(&node),
                NodeIndex::new(&node).node_count(),
                "{text}"
            );
        });
    }

    #[test]
    fn substitute_replaces_only_the_variables_with_a_new_expression() {
        let node: Node = "x * z + x".parse().unwrap();
        let new = substitute(&node, |name| (name == "x").then(|| Node::var("w")));
        assert_eq!(new, "w * z + w".parse::<Node>().unwrap());
    }

    #[test]
    fn uses_variable_finds_a_variable_in_a_subexpression() {
        let node: Node = "2 * (x + 1)".parse().unwrap();
        assert!(uses_variable(&node, "x"));
        assert!(!uses_variable(&node, "z"));
    }
}
