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

/// Returns the number of nodes of the expression.
pub(crate) fn node_count(node: &Node) -> usize {
    1 + node.children().map(node_count).sum::<usize>()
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
fn addends(node: &Node) -> Vec<&Node> {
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
    fn the_node_count_is_the_count_of_the_node_index() {
        [
            "x",
            "2 * x + 1",
            "{x + 1 if x < 2; otherwise max(x, z) / 3}",
            "c[A: 2 * x, B: 1] * root(pow(x, 3), 2) - |z|",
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
