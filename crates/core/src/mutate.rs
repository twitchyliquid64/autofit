//! Random expressions and random edits of an expression.

use std::borrow::Cow;

use minicas::core::ast::{Binary, BinaryOp, Embed, Node, NodeIndex, Unary, typecheck};
use minicas::core::{EnumTy, Path, Ty, TyValue};
use rand::RngExt;
use rand::seq::IndexedRandom;

use crate::candidate::trunk_name;
use crate::rng::SearchRng;
use crate::table::{Table, Values};

/// The variables that a random expression can use.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Variables {
    /// The names of the real variables.
    pub(crate) reals: Vec<String>,
    /// The name and the enumeration type of each category variable.
    pub(crate) categories: Vec<(String, EnumTy)>,
}

impl Variables {
    /// Returns the input columns of the table.
    pub(crate) fn of(table: &Table) -> Self {
        Self {
            reals: table
                .inputs()
                .iter()
                .filter(|input| matches!(input.values(), Values::Real(_)))
                .map(|input| input.name().to_string())
                .collect(),
            categories: table
                .inputs()
                .iter()
                .filter_map(|input| match input.values() {
                    Values::Category { ty, .. } => Some((input.name().to_string(), ty.clone())),
                    Values::Real(_) => None,
                })
                .collect(),
        }
    }
}

impl Variables {
    /// Returns the variables with the names of `count` trunk expressions
    /// added to the real variables. An output can use these names.
    pub(crate) fn with_trunk(&self, count: usize) -> Cow<'_, Self> {
        if count == 0 {
            return Cow::Borrowed(self);
        }
        let mut variables = self.clone();
        variables.reals.extend((0..count).map(trunk_name));
        Cow::Owned(variables)
    }
}

/// Returns the constant with the exact value of the float.
///
/// # Panics
///
/// Panics if the value is NaN or infinite.
pub(crate) fn constant(value: f64) -> Node {
    Node::constant(TyValue::try_from(value).expect("the constant is finite"))
}

/// Returns a random constant `k / 4` in `[-2, 2]`, with `k` not zero. The
/// value is not zero, because the simplification removes a term of zero.
fn random_constant(rng: &mut SearchRng) -> Node {
    let k = rng.random_range(1..=8);
    let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    constant(sign * f64::from(k) / 4.0)
}

/// Returns a random leaf: a real variable (70%) or a constant (30%). If
/// there is no real variable, the leaf is a constant.
fn random_leaf(rng: &mut SearchRng, variables: &Variables) -> Node {
    match variables.reals.choose(rng) {
        Some(name) if rng.random_bool(0.7) => Node::var(name.as_str()),
        _ => random_constant(rng),
    }
}

/// Returns a random expression with at most `depth` levels of operations
/// above the leaves.
pub(crate) fn random_expression(rng: &mut SearchRng, variables: &Variables, depth: usize) -> Node {
    if depth == 0 || rng.random_bool(0.3) {
        return random_leaf(rng, variables);
    }
    let operand = |rng: &mut SearchRng| random_expression(rng, variables, depth - 1);
    match rng.random_range(0..9) {
        0 => Binary::add(operand(rng), operand(rng)).into(),
        1 => Binary::sub(operand(rng), operand(rng)).into(),
        2 => Binary::mul(operand(rng), operand(rng)).into(),
        3 => Binary::div(operand(rng), operand(rng)).into(),
        4 => {
            let exponent = *[2, 3, -1].choose(rng).expect("the list is not empty");
            Binary::pow(operand(rng), Node::constant(exponent)).into()
        }
        5 => Binary::root(operand(rng), Node::constant(2)).into(),
        6 => Unary::abs(operand(rng)).into(),
        7 => Binary::min(operand(rng), operand(rng)).into(),
        _ => Binary::max(operand(rng), operand(rng)).into(),
    }
}

/// Returns true if the node can have a real value. A comparison has a
/// boolean value, and an edit must not change it to a real expression.
pub(crate) fn is_real(node: &Node) -> bool {
    !matches!(node.returns(), Some(Ty::Bool | Ty::Enum(_)))
}

/// Returns the path of a random node for which `select` is true, or `None`
/// if there is no such node.
fn random_path(rng: &mut SearchRng, node: &Node, select: impl Fn(&Node) -> bool) -> Option<Path> {
    let index = NodeIndex::new(node);
    let ids: Vec<_> = index
        .ids()
        .filter(|id| index.node(node, *id).is_some_and(&select))
        .collect();
    ids.choose(rng).and_then(|id| index.path(*id)).cloned()
}

/// Returns the expression with the subexpression at the path replaced by
/// the result of `edit`, or `None` if `edit` returns `None`.
fn edit_at(node: &Node, path: &Path, edit: impl FnOnce(&Node) -> Option<Node>) -> Option<Node> {
    let mut result = node.clone();
    let target = result.get_mut(path.iter())?;
    *target = edit(target)?;
    Some(result)
}

/// Applies `edit` to a random real subexpression.
fn edit_random_real(
    rng: &mut SearchRng,
    node: &Node,
    edit: impl FnOnce(&mut SearchRng, &Node) -> Option<Node>,
) -> Option<Node> {
    let path = random_path(rng, node, is_real)?;
    edit_at(node, &path, |target| edit(rng, target))
}

/// The arithmetic operators that [`Edit::ChangeOperator`] exchanges.
const ARITHMETIC: [BinaryOp; 4] = [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div];

/// One kind of random edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edit {
    /// Replace a subexpression with a random expression of depth 2 or less.
    ReplaceSubtree,
    /// Replace a variable with a different real variable.
    ReplaceVariable,
    /// Change the operator of an arithmetic operation to a different
    /// arithmetic operator.
    ChangeOperator,
    /// Replace a subexpression `e` with `c1 * e + c0`.
    WrapAffine,
    /// Replace a subexpression `e` with `|e|` or `pow(e, 2)`.
    WrapNonlinear,
    /// Replace a subexpression `e` with `e * v` or `e + v` for a random
    /// real variable `v`.
    CombineVariable,
    /// Replace a subexpression with one of its operands.
    Hoist,
    /// Add 1 to or subtract 1 from an integer exponent.
    ChangeExponent,
    /// Replace a subexpression `e` with an embedding over a random category
    /// variable. Each entry is `e` plus a different constant.
    WrapEmbedding,
}

/// Every kind of edit. A mutation selects one with equal probability.
const EDITS: [Edit; 9] = [
    Edit::ReplaceSubtree,
    Edit::ReplaceVariable,
    Edit::ChangeOperator,
    Edit::WrapAffine,
    Edit::WrapNonlinear,
    Edit::CombineVariable,
    Edit::Hoist,
    Edit::ChangeExponent,
    Edit::WrapEmbedding,
];

/// Returns the integer value of the constant node, or `None` if the node is
/// not an integer constant.
fn integer(node: &Node) -> Option<i64> {
    let value = node.as_const()?.value().to_f64()?;
    // The cast is exact for an integer with a magnitude below 2^53.
    (value.fract() == 0.0 && value.abs() < 9.0e15).then_some(value as i64)
}

impl Edit {
    /// Returns the expression with the edit applied, or `None` if the edit
    /// does not apply to the expression.
    fn apply(self, rng: &mut SearchRng, node: &Node, variables: &Variables) -> Option<Node> {
        match self {
            Self::ReplaceSubtree => edit_random_real(rng, node, |rng, _| {
                Some(random_expression(rng, variables, 2))
            }),
            Self::ReplaceVariable => {
                let path = random_path(rng, node, |n| n.as_var().is_some())?;
                edit_at(node, &path, |target| {
                    let current = target.as_var()?.ident();
                    let others: Vec<&String> =
                        variables.reals.iter().filter(|v| *v != current).collect();
                    others.choose(rng).map(|name| Node::var(name.as_str()))
                })
            }
            Self::ChangeOperator => {
                let path = random_path(rng, node, |n| {
                    n.as_binary().is_some_and(|b| ARITHMETIC.contains(&b.op()))
                })?;
                edit_at(node, &path, |target| {
                    let binary = target.as_binary()?;
                    let others: Vec<BinaryOp> = ARITHMETIC
                        .into_iter()
                        .filter(|op| *op != binary.op())
                        .collect();
                    let op = *others.choose(rng)?;
                    Some(Binary::new(op, binary.lhs().clone(), binary.rhs().clone()).into())
                })
            }
            // The constants are not 1 and 0, because the simplification
            // removes `1 * e + 0` before the fit can change the constants.
            // The scale is not `1/n`, because the simplification writes
            // `1/n * e` as `e / n`, and the fit of a divisor can diverge.
            Self::WrapAffine => edit_random_real(rng, node, |rng, target| {
                let scale = constant(*[0.75, 1.25, 1.5, 2.0].choose(rng)?);
                Some(Binary::add(Binary::mul(scale, target.clone()), random_constant(rng)).into())
            }),
            Self::WrapNonlinear => edit_random_real(rng, node, |rng, target| {
                Some(if rng.random_bool(0.5) {
                    Unary::abs(target.clone()).into()
                } else {
                    Binary::pow(target.clone(), Node::constant(2)).into()
                })
            }),
            Self::CombineVariable => edit_random_real(rng, node, |rng, target| {
                let variable = Node::var(variables.reals.choose(rng)?.as_str());
                Some(if rng.random_bool(0.5) {
                    Binary::mul(target.clone(), variable).into()
                } else {
                    Binary::add(target.clone(), variable).into()
                })
            }),
            Self::Hoist => {
                let path = random_path(rng, node, |n| is_real(n) && n.children().any(is_real))?;
                edit_at(node, &path, |target| {
                    let operands: Vec<&Node> = target.children().filter(|c| is_real(c)).collect();
                    operands.choose(rng).map(|operand| (*operand).clone())
                })
            }
            Self::ChangeExponent => {
                let path = random_path(rng, node, |n| {
                    n.as_binary()
                        .is_some_and(|b| b.op() == BinaryOp::Pow && integer(b.rhs()).is_some())
                })?;
                edit_at(node, &path, |target| {
                    let binary = target.as_binary()?;
                    let exponent = integer(binary.rhs())?;
                    let step = if rng.random_bool(0.5) { 1 } else { -1 };
                    let next = if exponent + step == 0 {
                        exponent - step
                    } else {
                        exponent + step
                    };
                    Some(Binary::pow(binary.lhs().clone(), Node::constant(next)).into())
                })
            }
            Self::WrapEmbedding => {
                let (selector, ty) = variables.categories.choose(rng)?;
                // The entries differ, because an embedding with equal
                // entries does not depend on its selector and the fold
                // removes it.
                edit_random_real(rng, node, |_, target| {
                    let entries: Vec<Node> = (0..ty.len())
                        .map(|i| {
                            let offset = constant((i + 1) as f64 / 4.0);
                            Binary::add(target.clone(), offset).into()
                        })
                        .collect();
                    Embed::new(selector.as_str(), ty.clone(), entries)
                        .ok()
                        .map(Node::from)
                })
            }
        }
    }
}

/// Returns the expression after one random edit, or `None` if the edit
/// does not apply, does not change the expression, gives an expression
/// with more than `max_nodes` nodes, or gives an expression that does not
/// type-check.
pub(crate) fn mutate(
    rng: &mut SearchRng,
    node: &Node,
    variables: &Variables,
    max_nodes: usize,
) -> Option<Node> {
    let edit = *EDITS.choose(rng).expect("the list of edits is not empty");
    edit.apply(rng, node, variables).filter(|result| {
        result != node
            && NodeIndex::new(result).node_count() <= max_nodes
            && typecheck(result).is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use rand::SeedableRng;

    fn variables() -> Variables {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let table = read_csv("x,z,c,y\n1,2,Yes,3\n2,3,No,4\n".as_bytes(), &options).unwrap();
        Variables::of(&table)
    }

    #[test]
    fn mutations_type_check_and_stay_under_the_node_limit() {
        let variables = variables();
        let mut rng = SearchRng::seed_from_u64(1);
        let max_nodes = 30;
        let start: Node = "{x if z < 1; otherwise pow(x, 2) * 3}".parse().unwrap();
        let (_, changed) = (0..1000).fold((start, 0), |(node, changed), _| {
            match mutate(&mut rng, &node, &variables, max_nodes) {
                Some(next) => {
                    assert!(typecheck(&next).is_ok(), "{next} does not type-check");
                    assert!(NodeIndex::new(&next).node_count() <= max_nodes, "{next}");
                    (next, changed + 1)
                }
                None => (node, changed),
            }
        });
        // Most edits apply.
        assert!(changed > 500, "only {changed} edits applied");
    }

    #[test]
    fn random_expressions_type_check() {
        let variables = variables();
        let mut rng = SearchRng::seed_from_u64(2);
        (0..200).for_each(|_| {
            let node = random_expression(&mut rng, &variables, 2);
            assert!(typecheck(&node).is_ok(), "{node} does not type-check");
        });
    }
}
