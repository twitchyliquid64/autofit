//! Random expressions and random edits of an expression.

use std::borrow::Cow;

use minicas::core::ast::{Binary, BinaryOp, Embed, Node, NodeIndex, Unary, typecheck};
use minicas::core::{EnumTy, Path, Ty, TyValue};
use rand::RngExt;
use rand::seq::IndexedRandom;

use crate::candidate::trunk_name;
use crate::focus::{Focus, choose_path};
use crate::rng::SearchRng;
use crate::strategy::{Point, pick_index, points};
use crate::table::{Table, Values};

/// The variables that a random expression can use.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Variables {
    /// The names of the real variables.
    pub(crate) reals: Vec<String>,
    /// The name and the enumeration type of each category variable.
    pub(crate) categories: Vec<(String, EnumTy)>,
    /// The points of the real variables. See [`points`].
    pub(crate) points: Vec<Point>,
}

impl Variables {
    /// Returns the input columns of the table.
    pub(crate) fn of(table: &Table) -> Self {
        let reals: Vec<String> = table
            .inputs()
            .iter()
            .filter(|input| matches!(input.values(), Values::Real(_)))
            .map(|input| input.name().to_string())
            .collect();
        Self {
            points: points(&reals),
            reals,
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
    /// Returns the number of nodes of a sum with one term for each
    /// variable and an offset. The term of a real variable is `c * x`. The
    /// term of a category variable is an embedding of constants.
    pub(crate) fn sum_node_count(&self) -> usize {
        // Each term has one more node for its addition.
        let reals = 4 * self.reals.len();
        let categories: usize = self.categories.iter().map(|(_, ty)| ty.len() + 2).sum();
        reals + categories + 1
    }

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

/// Returns the product of a random constant and the node.
fn scaled(rng: &mut SearchRng, node: Node) -> Node {
    Binary::mul(random_constant(rng), node).into()
}

/// Returns `c2 * pow(e, 2) + c1 * e`, or with probability 0.3
/// `c3 * pow(e, 3) + c2 * pow(e, 2) + c1 * e`, with random constants.
fn polynomial(rng: &mut SearchRng, e: &Node) -> Node {
    let degree = if rng.random_bool(0.3) { 3 } else { 2 };
    (2..=degree).fold(scaled(rng, e.clone()), |sum, exponent| {
        let power = Binary::pow(e.clone(), Node::constant(exponent)).into();
        Binary::add(scaled(rng, power), sum).into()
    })
}

/// Returns an embedding of constants over a random category variable, or
/// `None` if there is no category variable. The constants differ, because
/// the fold removes an embedding with equal entries.
fn random_embedding(rng: &mut SearchRng, variables: &Variables) -> Option<Node> {
    let (selector, ty) = variables.categories.choose(rng)?;
    let entries = (0..ty.len()).map(|i| constant((i + 1) as f64 / 4.0));
    Embed::new(selector.as_str(), ty.clone(), entries)
        .ok()
        .map(Node::from)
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

/// Applies `edit` to a real subexpression that `focus` chooses.
fn edit_random_real(
    rng: &mut SearchRng,
    node: &Node,
    focus: Option<&Focus>,
    edit: impl FnOnce(&mut SearchRng, &Node) -> Option<Node>,
) -> Option<Node> {
    let path = choose_path(rng, node, is_real, focus)?;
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
    /// Replace a subexpression `e` with `e + p(v)`, where `p` is a
    /// polynomial of degree 2 or 3 in a random real variable `v`.
    AddPolynomial,
    /// Replace a subexpression `e` with a polynomial of degree 2 or 3 in
    /// `e`.
    WrapPolynomial,
    /// Replace a subexpression `e` with `e + c * v * w` for two random real
    /// variables.
    AddProduct,
    /// Replace a subexpression `e` with `e * (c1 * v + c0)` for a random
    /// real variable `v`.
    MultiplyLinear,
    /// Replace a subexpression `e` with `e + k`, where `k` is an embedding
    /// of constants.
    AddEmbedding,
    /// Replace a subexpression `e` with `e * k`, where `k` is an embedding
    /// of constants.
    MultiplyEmbedding,
    /// Replace a subexpression `e` with `min(e, l)` or `max(e, l)`, where
    /// `l` is a random leaf.
    WrapLimit,
    /// Replace a subexpression with a random subexpression below its
    /// operands. The edit removes at least two levels.
    HoistDeep,
    /// Replace an operation with a random leaf.
    Collapse,
}

/// Every kind of edit.
const EDITS: [Edit; 18] = [
    Edit::ReplaceSubtree,
    Edit::ReplaceVariable,
    Edit::ChangeOperator,
    Edit::WrapAffine,
    Edit::WrapNonlinear,
    Edit::CombineVariable,
    Edit::Hoist,
    Edit::ChangeExponent,
    Edit::WrapEmbedding,
    Edit::AddPolynomial,
    Edit::WrapPolynomial,
    Edit::AddProduct,
    Edit::MultiplyLinear,
    Edit::AddEmbedding,
    Edit::MultiplyEmbedding,
    Edit::WrapLimit,
    Edit::HoistDeep,
    Edit::Collapse,
];

/// Returns the integer value of the constant node, or `None` if the node is
/// not an integer constant.
fn integer(node: &Node) -> Option<i64> {
    let value = node.as_const()?.value().to_f64()?;
    // The cast is exact for an integer with a magnitude below 2^53.
    (value.fract() == 0.0 && value.abs() < 9.0e15).then_some(value as i64)
}

impl Edit {
    /// Returns the weight of the edit. A mutation selects an edit with a
    /// probability in proportion to its weight.
    fn weight(self) -> f64 {
        match self {
            // The only edit that adds each kind of operation.
            Self::ReplaceSubtree => 1.5,
            // No strategy adds a minimum or a maximum.
            Self::WrapLimit => 4.0,
            // This edit makes the expression smaller.
            Self::Hoist => 2.0,
            // These edits make the expression smaller, but few of the
            // solutions of the test problems come from them.
            Self::HoistDeep | Self::Collapse => 0.7,
            // Many of the solutions of the test problems come from these
            // edits.
            Self::AddProduct | Self::ChangeExponent => 1.5,
            Self::MultiplyEmbedding
            | Self::ReplaceVariable
            | Self::ChangeOperator
            | Self::WrapNonlinear
            | Self::CombineVariable
            | Self::WrapEmbedding
            | Self::MultiplyLinear
            | Self::AddPolynomial
            | Self::AddEmbedding => 1.0,
            // The fit and the affine strategy do most of this work.
            Self::WrapAffine => 0.5,
            // This edit adds many nodes.
            Self::WrapPolynomial => 0.8,
        }
    }

    /// Returns the expression with the edit applied, or `None` if the edit
    /// does not apply to the expression.
    fn apply(
        self,
        rng: &mut SearchRng,
        node: &Node,
        variables: &Variables,
        focus: Option<&Focus>,
    ) -> Option<Node> {
        match self {
            Self::ReplaceSubtree => edit_random_real(rng, node, focus, |rng, _| {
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
            Self::WrapAffine => edit_random_real(rng, node, focus, |rng, target| {
                let scale = constant(*[0.75, 1.25, 1.5, 2.0].choose(rng)?);
                Some(Binary::add(Binary::mul(scale, target.clone()), random_constant(rng)).into())
            }),
            Self::WrapNonlinear => edit_random_real(rng, node, focus, |rng, target| {
                Some(if rng.random_bool(0.5) {
                    Unary::abs(target.clone()).into()
                } else {
                    Binary::pow(target.clone(), Node::constant(2)).into()
                })
            }),
            Self::CombineVariable => edit_random_real(rng, node, focus, |rng, target| {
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
            Self::HoistDeep => {
                let path = random_path(rng, node, |n| {
                    is_real(n) && n.children().any(|c| c.children().any(is_real))
                })?;
                edit_at(node, &path, |target| {
                    let index = NodeIndex::new(target);
                    let below: Vec<&Node> = index
                        .ids()
                        .filter(|id| index.path(*id).is_some_and(|path| path.iter().count() >= 2))
                        .filter_map(|id| index.node(target, id))
                        .filter(|n| is_real(n))
                        .collect();
                    below.choose(rng).map(|n| (*n).clone())
                })
            }
            Self::Collapse => {
                let path = random_path(rng, node, |n| is_real(n) && n.children().next().is_some())?;
                edit_at(node, &path, |_| Some(random_leaf(rng, variables)))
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
                edit_random_real(rng, node, focus, |_, target| {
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
            Self::AddPolynomial => edit_random_real(rng, node, focus, |rng, target| {
                let variable = Node::var(variables.reals.choose(rng)?.as_str());
                Some(Binary::add(target.clone(), polynomial(rng, &variable)).into())
            }),
            Self::WrapPolynomial => edit_random_real(rng, node, focus, |rng, target| {
                Some(Binary::add(polynomial(rng, target), random_constant(rng)).into())
            }),
            Self::AddProduct => edit_random_real(rng, node, focus, |rng, target| {
                let first = Node::var(variables.reals.choose(rng)?.as_str());
                let second = Node::var(variables.reals.choose(rng)?.as_str());
                let product = scaled(rng, Binary::mul(first, second).into());
                Some(Binary::add(target.clone(), product).into())
            }),
            Self::MultiplyLinear => edit_random_real(rng, node, focus, |rng, target| {
                let variable = Node::var(variables.reals.choose(rng)?.as_str());
                let linear = Binary::add(scaled(rng, variable), random_constant(rng));
                Some(Binary::mul(target.clone(), linear).into())
            }),
            Self::AddEmbedding => edit_random_real(rng, node, focus, |rng, target| {
                Some(Binary::add(target.clone(), random_embedding(rng, variables)?).into())
            }),
            Self::WrapLimit => edit_random_real(rng, node, focus, |rng, target| {
                let limit = random_leaf(rng, variables);
                Some(if rng.random_bool(0.5) {
                    Binary::min(target.clone(), limit).into()
                } else {
                    Binary::max(target.clone(), limit).into()
                })
            }),
            Self::MultiplyEmbedding => edit_random_real(rng, node, focus, |rng, target| {
                Some(Binary::mul(target.clone(), random_embedding(rng, variables)?).into())
            }),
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
    focus: Option<&Focus>,
) -> Option<Node> {
    let index = pick_index(rng, &EDITS.map(Edit::weight)).expect("the list of edits is not empty");
    let edit = EDITS[index];
    edit.apply(rng, node, variables, focus).filter(|result| {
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
            match mutate(&mut rng, &node, &variables, max_nodes, None) {
                Some(next) => {
                    assert!(typecheck(&next).is_ok(), "{next} does not type-check");
                    assert!(NodeIndex::new(&next).node_count() <= max_nodes, "{next}");
                    (next, changed + 1)
                }
                None => (node, changed),
            }
        });
        // The limit rejects many of the edits that add several nodes.
        assert!(changed > 300, "only {changed} edits applied");
    }

    /// Returns the results of 200 applications of the edit to the text.
    fn results(edit: Edit, text: &str) -> Vec<Node> {
        let node: Node = text.parse().unwrap();
        let mut rng = SearchRng::seed_from_u64(3);
        (0..200)
            .filter_map(|_| edit.apply(&mut rng, &node, &variables(), None))
            .collect()
    }

    /// Asserts that the edit gives each of the expected expressions for the
    /// text, and no other expression.
    fn assert_gives(edit: Edit, text: &str, expected: &[Node]) {
        let results = results(edit, text);
        results
            .iter()
            .for_each(|n| assert!(expected.contains(n), "{edit:?} gives {n}"));
        expected
            .iter()
            .for_each(|n| assert!(results.contains(n), "{edit:?} does not give {n}"));
    }

    fn x() -> Node {
        Node::var("x")
    }

    fn z() -> Node {
        Node::var("z")
    }

    /// Returns the operator and the operands of an operation.
    fn operation(node: &Node) -> (BinaryOp, &Node, &Node) {
        let binary = node.as_binary().expect("the node is a binary operation");
        (binary.op(), binary.lhs(), binary.rhs())
    }

    /// Asserts that the node is `c1 * e`, where `c1` is a constant, and
    /// returns `e`.
    fn without_scale(node: &Node) -> &Node {
        let (op, scale, e) = operation(node);
        assert_eq!(op, BinaryOp::Mul, "{node}");
        assert!(scale.as_const().is_some(), "{node}");
        e
    }

    /// Asserts that the node is an embedding of two different constants.
    fn assert_constant_embedding(node: &Node) {
        let entries: Vec<&Node> = node.children().filter(|n| n.as_const().is_some()).collect();
        assert_eq!(entries.len(), 2, "{node}");
        assert_ne!(entries[0], entries[1], "{node}");
        assert!(node.variables().any(|v| v.ident() == "c"), "{node}");
    }

    #[test]
    fn each_edit_applies_and_keeps_the_types() {
        // The comparison is not real, so an edit must not replace it.
        let text = "{|x * z| + 1 if z < 1; otherwise pow(x, 2) * 3}";
        EDITS.into_iter().for_each(|edit| {
            let results = results(edit, text);
            assert!(!results.is_empty(), "{edit:?} does not apply");
            results.iter().for_each(|n| {
                assert!(typecheck(n).is_ok(), "{edit:?} gives {n}");
            });
        });
    }

    #[test]
    fn each_weight_is_positive() {
        EDITS.into_iter().for_each(|edit| {
            assert!(edit.weight() > 0.0 && edit.weight().is_finite(), "{edit:?}");
        });
    }

    #[test]
    fn replace_subtree_gives_many_different_expressions() {
        let results = results(Edit::ReplaceSubtree, "x");
        let different = results
            .iter()
            .enumerate()
            .filter(|(i, n)| !results[..*i].contains(n))
            .count();
        assert!(different > 50, "only {different} expressions");
    }

    #[test]
    fn replace_variable_uses_a_different_variable() {
        assert_gives(Edit::ReplaceVariable, "|x|", &[Unary::abs(z()).into()]);
    }

    #[test]
    fn change_operator_uses_each_other_arithmetic_operator() {
        let expected = [
            Binary::sub(x(), z()).into(),
            Binary::mul(x(), z()).into(),
            Binary::div(x(), z()).into(),
        ];
        assert_gives(Edit::ChangeOperator, "x + z", &expected);
    }

    #[test]
    fn wrap_affine_adds_a_scale_and_an_offset() {
        results(Edit::WrapAffine, "x").iter().for_each(|n| {
            let (op, scaled, offset) = operation(n);
            assert_eq!(op, BinaryOp::Add, "{n}");
            assert_eq!(without_scale(scaled), &x());
            assert!(offset.as_const().is_some(), "{n}");
        });
    }

    #[test]
    fn wrap_nonlinear_gives_the_absolute_value_or_the_square() {
        let expected = [
            Unary::abs(x()).into(),
            Binary::pow(x(), Node::constant(2)).into(),
        ];
        assert_gives(Edit::WrapNonlinear, "x", &expected);
    }

    #[test]
    fn combine_variable_multiplies_or_adds_a_variable() {
        let expected = [
            Binary::mul(x(), x()).into(),
            Binary::mul(x(), z()).into(),
            Binary::add(x(), x()).into(),
            Binary::add(x(), z()).into(),
        ];
        assert_gives(Edit::CombineVariable, "x", &expected);
    }

    #[test]
    fn hoist_replaces_an_operation_with_an_operand() {
        let expected = [x(), Unary::abs(z()).into(), Binary::mul(x(), z()).into()];
        assert_gives(Edit::Hoist, "x * |z|", &expected);
    }

    #[test]
    fn collapse_replaces_an_operation_with_a_leaf() {
        let results = results(Edit::Collapse, "x * z");
        assert!(results.contains(&x()) && results.contains(&z()));
        assert!(results.iter().any(|n| n.as_const().is_some()));
        assert!(results.iter().all(|n| n.children().next().is_none()));
    }

    #[test]
    fn change_exponent_never_gives_an_exponent_of_zero() {
        let power = |exponent: i64| Binary::pow(x(), Node::constant(exponent)).into();
        assert_gives(Edit::ChangeExponent, "pow(x, 2)", &[power(1), power(3)]);
        assert_gives(Edit::ChangeExponent, "pow(x, 1)", &[power(2)]);
    }

    #[test]
    fn wrap_embedding_has_the_expression_in_each_entry() {
        results(Edit::WrapEmbedding, "x").iter().for_each(|n| {
            let entries: Vec<&Node> = n.children().filter(|e| e.as_binary().is_some()).collect();
            assert_eq!(entries.len(), 2, "{n}");
            entries
                .iter()
                .for_each(|entry| assert_eq!(operation(entry).1, &x()));
        });
    }

    #[test]
    fn the_constant_embedding_edits_keep_the_expression() {
        [
            (Edit::AddEmbedding, BinaryOp::Add),
            (Edit::MultiplyEmbedding, BinaryOp::Mul),
        ]
        .into_iter()
        .for_each(|(edit, expected)| {
            results(edit, "x").iter().for_each(|n| {
                let (op, target, embedding) = operation(n);
                assert_eq!((op, target), (expected, &x()));
                assert_constant_embedding(embedding);
            });
        });
    }

    #[test]
    fn the_embedding_edits_do_not_apply_without_a_category() {
        let variables = Variables {
            categories: Vec::new(),
            ..variables()
        };
        let mut rng = SearchRng::seed_from_u64(3);
        [
            Edit::WrapEmbedding,
            Edit::AddEmbedding,
            Edit::MultiplyEmbedding,
        ]
        .into_iter()
        .for_each(|edit| assert_eq!(edit.apply(&mut rng, &x(), &variables, None), None));
    }

    #[test]
    fn add_polynomial_keeps_the_expression_and_adds_powers_of_one_variable() {
        results(Edit::AddPolynomial, "|x|").iter().for_each(|n| {
            // The edit changes the operation or its operand.
            let target = n.as_unary().map_or(n, |unary| unary.operand());
            let (op, kept, added) = operation(target);
            assert_eq!(op, BinaryOp::Add, "{n}");
            assert!(kept == &x() || kept == &Unary::abs(x()).into(), "{n}");
            let first = added.variables().next().unwrap();
            assert!(added.variables().all(|v| v == first), "{n}");
        });
    }

    #[test]
    fn wrap_polynomial_has_degree_two_or_three() {
        let square: Node = Binary::pow(x(), Node::constant(2)).into();
        let cube: Node = Binary::pow(x(), Node::constant(3)).into();
        let has = |n: &Node, power: &Node| {
            let index = NodeIndex::new(n);
            index.ids().any(|id| index.node(n, id) == Some(power))
        };
        let results = results(Edit::WrapPolynomial, "x");
        assert!(results.iter().all(|n| has(n, &square)));
        assert!(results.iter().any(|n| has(n, &cube)));
        assert!(results.iter().any(|n| !has(n, &cube)));
    }

    #[test]
    fn add_product_adds_a_scaled_product_of_two_variables() {
        results(Edit::AddProduct, "x").iter().for_each(|n| {
            let (op, target, added) = operation(n);
            assert_eq!((op, target), (BinaryOp::Add, &x()));
            let (op, first, second) = operation(without_scale(added));
            assert_eq!(op, BinaryOp::Mul, "{n}");
            assert!(first.as_var().is_some() && second.as_var().is_some(), "{n}");
        });
    }

    #[test]
    fn multiply_linear_multiplies_by_a_linear_function() {
        results(Edit::MultiplyLinear, "x").iter().for_each(|n| {
            let (op, target, linear) = operation(n);
            assert_eq!((op, target), (BinaryOp::Mul, &x()));
            let (op, scaled, offset) = operation(linear);
            assert_eq!(op, BinaryOp::Add, "{n}");
            assert!(without_scale(scaled).as_var().is_some(), "{n}");
            assert!(offset.as_const().is_some(), "{n}");
        });
    }

    #[test]
    fn wrap_limit_gives_a_minimum_and_a_maximum() {
        let results = results(Edit::WrapLimit, "x");
        [BinaryOp::Min, BinaryOp::Max].into_iter().for_each(|op| {
            assert!(results.iter().any(|n| operation(n).0 == op), "{op:?}");
        });
        assert!(results.iter().all(|n| operation(n).1 == &x()));
    }

    #[test]
    fn deep_hoist_replaces_an_operation_with_a_nested_subexpression() {
        let results = results(Edit::HoistDeep, "(2 * |x + z| + 1) / 3");
        let nested: Node = "x + z".parse().unwrap();
        assert!(results.contains(&nested), "{results:?}");
    }

    #[test]
    fn deep_hoist_does_not_apply_without_a_nested_subexpression() {
        assert!(results(Edit::HoistDeep, "x + z").is_empty());
    }

    #[test]
    fn the_shrinking_edits_remove_nodes() {
        let text = "(2 * |x + z| + 1) / (x - 3)";
        let count = |node: &Node| NodeIndex::new(node).node_count();
        let start: Node = text.parse().unwrap();
        [Edit::Hoist, Edit::HoistDeep, Edit::Collapse]
            .into_iter()
            .flat_map(|edit| results(edit, text))
            .for_each(|result| assert!(count(&result) < count(&start), "{result}"));
    }

    #[test]
    fn the_node_count_of_the_sum_is_the_count_of_the_expression() {
        let embedding = Embed::new(
            "c",
            variables().categories[0].1.clone(),
            [Node::constant(1), Node::constant(2)],
        )
        .unwrap();
        let sum = Node::constant(3) * x()
            + Node::constant(4) * z()
            + Node::from(embedding)
            + Node::constant(5);
        assert_eq!(
            variables().sum_node_count(),
            NodeIndex::new(&sum).node_count()
        );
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
