//! Random expressions and random edits of an expression.

use std::borrow::Cow;

use minicas::core::ast::{Binary, BinaryOp, Embed, Node, NodeIndex, Unary, typecheck};
use minicas::core::{EnumTy, Path};
use rand::RngExt;
use rand::seq::IndexedRandom;

use crate::candidate::trunk_name;
use crate::expr::{constant, is_real, node_count};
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
    /// Returns the variables that a slot sum of the table can use: the
    /// stems, and the input columns that are not slot columns. Returns
    /// `None` if the table has no slots.
    ///
    /// A slot sum can also use a slot column, but the value of a slot
    /// column is the same for each slot of a row, so a random expression
    /// does not use it.
    pub(crate) fn of_slots(table: &Table) -> Option<Self> {
        table.slot_count()?;
        let is_slot_column =
            |index: usize| table.stems().iter().any(|s| s.columns().contains(&index));
        let row_inputs = || {
            table
                .inputs()
                .iter()
                .enumerate()
                .filter(|(index, _)| !is_slot_column(*index))
                .map(|(_, input)| input)
        };
        Some(Self {
            reals: row_inputs()
                .filter(|input| matches!(input.values(), Values::Real(_)))
                .map(|input| input.name().to_string())
                .chain(
                    table
                        .stems()
                        .iter()
                        .filter(|stem| stem.ty().is_none())
                        .map(|stem| stem.name().to_string()),
                )
                .collect(),
            categories: row_inputs()
                .filter_map(|input| match input.values() {
                    Values::Category { ty, .. } => Some((input.name().to_string(), ty.clone())),
                    Values::Real(_) => None,
                })
                .chain(
                    table.stems().iter().filter_map(|stem| {
                        stem.ty().map(|ty| (stem.name().to_string(), ty.clone()))
                    }),
                )
                .collect(),
            points: Vec::new(),
        })
    }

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

/// The use of a new constant in its operation. The simplification removes
/// a constant that has no effect in its operation, and the expression then
/// has no constant for the fit to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConstantRole {
    /// An operand of a product or of a quotient. The value is not 0, 1 or
    /// -1.
    Factor,
    /// An operand of a different operation, or a constant whose operation
    /// is not known. The value is not 0.
    Term,
}

/// The numerators `k` of the constants `k / 4` of a factor.
const FACTOR_NUMERATORS: [i32; 7] = [1, 2, 3, 5, 6, 7, 8];

/// Returns a random constant `k / 4` or `-k / 4` for the role, with `k`
/// from 1 to 8. A factor does not have `k = 4`.
fn random_constant(rng: &mut SearchRng, role: ConstantRole) -> Node {
    let k = match role {
        ConstantRole::Factor => *FACTOR_NUMERATORS
            .choose(rng)
            .expect("the list is not empty"),
        ConstantRole::Term => rng.random_range(1..=8),
    };
    let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    constant(sign * f64::from(k) / 4.0)
}

/// Returns the product of a random factor and the node.
fn scaled(rng: &mut SearchRng, node: Node) -> Node {
    Binary::mul(random_constant(rng, ConstantRole::Factor), node).into()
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

/// Returns a random leaf: a real variable (70%) or a constant for the role
/// (30%). If there is no real variable, the leaf is a constant.
fn random_leaf(rng: &mut SearchRng, variables: &Variables, role: ConstantRole) -> Node {
    match variables.reals.choose(rng) {
        Some(name) if rng.random_bool(0.7) => Node::var(name.as_str()),
        _ => random_constant(rng, role),
    }
}

/// The probability that a random operation is a sine or a cosine. Each of
/// the two has the probability 0.1. Each of the 9 other operations has the
/// probability 0.089.
const PERIODIC_PROBABILITY: f64 = 0.2;

/// Returns the sine or the cosine of the operand, each with the same
/// probability.
fn periodic(rng: &mut SearchRng, operand: Node) -> Node {
    if rng.random_bool(0.5) {
        Unary::sin(operand).into()
    } else {
        Unary::cos(operand).into()
    }
}

/// The probability that a random operation is a remainder.
const REMAINDER_PROBABILITY: f64 = 0.05;

/// Returns a random divisor of a remainder: a whole number from 2 to 12
/// (75%) or a real variable (25%). If there is no real variable, the
/// divisor is a whole number.
///
/// The loss is not continuous in a divisor, so the fit of the constants
/// does not find it. Most tables with a remainder have a divisor that is a
/// small whole number, such as 2, 7 or 12.
fn random_divisor(rng: &mut SearchRng, variables: &Variables) -> Node {
    match variables.reals.choose(rng) {
        Some(name) if rng.random_bool(0.25) => Node::var(name.as_str()),
        _ => Node::constant(rng.random_range(2..=12)),
    }
}

/// Returns a random expression with at most `depth` levels of operations
/// above the leaves. If the expression is a constant, it is a constant for
/// the role.
fn random_expression(
    rng: &mut SearchRng,
    variables: &Variables,
    depth: usize,
    role: ConstantRole,
) -> Node {
    if depth == 0 || rng.random_bool(0.3) {
        return random_leaf(rng, variables, role);
    }
    let term =
        |rng: &mut SearchRng| random_expression(rng, variables, depth - 1, ConstantRole::Term);
    let factor =
        |rng: &mut SearchRng| random_expression(rng, variables, depth - 1, ConstantRole::Factor);
    if rng.random_bool(PERIODIC_PROBABILITY) {
        let operand = term(rng);
        return periodic(rng, operand);
    }
    if rng.random_bool(REMAINDER_PROBABILITY) {
        let dividend = term(rng);
        return Binary::rem(dividend, random_divisor(rng, variables)).into();
    }
    match rng.random_range(0..9) {
        0 => Binary::add(term(rng), term(rng)).into(),
        1 => Binary::sub(term(rng), term(rng)).into(),
        2 => Binary::mul(factor(rng), factor(rng)).into(),
        3 => Binary::div(factor(rng), factor(rng)).into(),
        4 => {
            let exponent = *[2, 3, -1].choose(rng).expect("the list is not empty");
            Binary::pow(term(rng), Node::constant(exponent)).into()
        }
        5 => Binary::root(term(rng), Node::constant(2)).into(),
        6 => Unary::abs(term(rng)).into(),
        7 => Binary::min(term(rng), term(rng)).into(),
        _ => Binary::max(term(rng), term(rng)).into(),
    }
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
    /// Change the operator of an arithmetic operation to a different
    /// arithmetic operator.
    ChangeOperator,
    /// Replace a subexpression `e` with `|e|` or `pow(e, 2)`.
    WrapNonlinear,
    /// Replace a subexpression `e` with `e * v` or `e + v` for a random
    /// real variable `v`.
    CombineVariable,
    /// Add 1 to or subtract 1 from an integer exponent.
    ChangeExponent,
    /// Replace a subexpression `e` with an embedding over a random category
    /// variable. Each entry is `e` plus a different constant.
    WrapEmbedding,
    /// Replace a subexpression `e` with `e + c * v * w` for two random real
    /// variables.
    AddProduct,
    /// Replace a subexpression `e` with `e * (c1 * v + c0)` for a random
    /// real variable `v`.
    MultiplyLinear,
    /// Replace a subexpression `e` with `e * k`, where `k` is an embedding
    /// of constants.
    MultiplyEmbedding,
    /// Replace a subexpression `e` with `min(e, l)` or `max(e, l)`, where
    /// `l` is a random leaf.
    WrapLimit,
    /// Replace a subexpression `e` with `sin(c * e)` or `cos(c * e)`.
    WrapPeriodic,
    /// Replace a subexpression `e` with `rem(e, d)`, where `d` is a whole
    /// number from 2 to 12 or a random real variable.
    WrapRemainder,
}

/// Every kind of edit.
const EDITS: [Edit; 12] = [
    Edit::ReplaceSubtree,
    Edit::ChangeOperator,
    Edit::WrapNonlinear,
    Edit::CombineVariable,
    Edit::ChangeExponent,
    Edit::WrapEmbedding,
    Edit::AddProduct,
    Edit::MultiplyLinear,
    Edit::MultiplyEmbedding,
    Edit::WrapLimit,
    Edit::WrapPeriodic,
    Edit::WrapRemainder,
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
            // Many of the solutions of the test problems come from these
            // edits.
            Self::AddProduct | Self::ChangeExponent => 1.5,
            Self::MultiplyEmbedding
            | Self::ChangeOperator
            | Self::WrapNonlinear
            | Self::CombineVariable
            | Self::WrapEmbedding
            | Self::MultiplyLinear => 1.0,
            // No strategy adds a sine or a cosine. The weight is about 10%
            // of the sum of the weights.
            Self::WrapPeriodic => 1.5,
            // About 3% of the sum of the weights. The edit helps only if
            // its divisor is the divisor of the formula.
            Self::WrapRemainder => 0.5,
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
                // The operation above the subexpression is not known.
                Some(random_expression(rng, variables, 2, ConstantRole::Term))
            }),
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
            Self::AddProduct => edit_random_real(rng, node, focus, |rng, target| {
                let first = Node::var(variables.reals.choose(rng)?.as_str());
                let second = Node::var(variables.reals.choose(rng)?.as_str());
                let product = scaled(rng, Binary::mul(first, second).into());
                Some(Binary::add(target.clone(), product).into())
            }),
            Self::MultiplyLinear => edit_random_real(rng, node, focus, |rng, target| {
                let variable = Node::var(variables.reals.choose(rng)?.as_str());
                let offset = random_constant(rng, ConstantRole::Term);
                let linear = Binary::add(scaled(rng, variable), offset);
                Some(Binary::mul(target.clone(), linear).into())
            }),
            Self::WrapLimit => edit_random_real(rng, node, focus, |rng, target| {
                let limit = random_leaf(rng, variables, ConstantRole::Term);
                Some(if rng.random_bool(0.5) {
                    Binary::min(target.clone(), limit).into()
                } else {
                    Binary::max(target.clone(), limit).into()
                })
            }),
            Self::WrapPeriodic => edit_random_real(rng, node, focus, |rng, target| {
                // The fit changes the factor, which sets the period.
                let operand = scaled(rng, target.clone());
                Some(periodic(rng, operand))
            }),
            Self::WrapRemainder => edit_random_real(rng, node, focus, |rng, target| {
                Some(Binary::rem(target.clone(), random_divisor(rng, variables)).into())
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
        result != node && node_count(result) <= max_nodes && typecheck(result).is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use minicas::core::ast::UnaryOp;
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
        // No edit removes nodes. The sequence of edits starts again from
        // the first expression when an edit does not apply.
        let (_, changed) = (0..1000).fold((start.clone(), 0), |(node, changed), _| {
            match mutate(&mut rng, &node, &variables, max_nodes, None) {
                Some(next) => {
                    assert!(typecheck(&next).is_ok(), "{next} does not type-check");
                    assert!(NodeIndex::new(&next).node_count() <= max_nodes, "{next}");
                    (next, changed + 1)
                }
                None => (start.clone(), changed),
            }
        });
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
    fn change_operator_uses_each_other_arithmetic_operator() {
        let expected = [
            Binary::sub(x(), z()).into(),
            Binary::mul(x(), z()).into(),
            Binary::div(x(), z()).into(),
        ];
        assert_gives(Edit::ChangeOperator, "x + z", &expected);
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
    fn multiply_embedding_keeps_the_expression() {
        results(Edit::MultiplyEmbedding, "x").iter().for_each(|n| {
            let (op, target, embedding) = operation(n);
            assert_eq!((op, target), (BinaryOp::Mul, &x()));
            assert_constant_embedding(embedding);
        });
    }

    #[test]
    fn the_embedding_edits_do_not_apply_without_a_category() {
        let variables = Variables {
            categories: Vec::new(),
            ..variables()
        };
        let mut rng = SearchRng::seed_from_u64(3);
        [Edit::WrapEmbedding, Edit::MultiplyEmbedding]
            .into_iter()
            .for_each(|edit| assert_eq!(edit.apply(&mut rng, &x(), &variables, None), None));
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
    fn wrap_periodic_gives_a_sine_and_a_cosine_of_a_scaled_expression() {
        let results = results(Edit::WrapPeriodic, "x");
        [UnaryOp::Sin, UnaryOp::Cos].into_iter().for_each(|op| {
            assert!(
                results
                    .iter()
                    .any(|n| n.as_unary().is_some_and(|unary| unary.op() == op)),
                "{op:?}"
            );
        });
        results.iter().for_each(|n| {
            let unary = n.as_unary().expect("the node is a unary operation");
            assert_eq!(without_scale(unary.operand()), &x());
        });
    }

    #[test]
    fn wrap_remainder_divides_by_a_whole_number_or_a_variable() {
        let results = results(Edit::WrapRemainder, "x");
        results.iter().for_each(|n| {
            let (op, dividend, divisor) = operation(n);
            assert_eq!((op, dividend), (BinaryOp::Rem, &x()));
            let whole = integer(divisor).is_some_and(|d| (2..=12).contains(&d));
            assert!(whole || divisor.as_var().is_some(), "{n}");
        });
        assert!(results.iter().any(|n| operation(n).2.as_var().is_some()));
        assert!(results.iter().any(|n| operation(n).2.as_const().is_some()));
    }

    #[test]
    fn some_random_expressions_are_periodic() {
        let periodic = |n: &Node| {
            n.as_unary()
                .is_some_and(|unary| matches!(unary.op(), UnaryOp::Sin | UnaryOp::Cos))
        };
        let count = random_expressions()
            .iter()
            .filter(|node| any_node(node, &periodic))
            .count();
        // About 70% of the expressions have an operation, and 20% of the
        // first operations are periodic.
        assert!((40..200).contains(&count), "{count} of 500 expressions");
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
            let node = random_expression(&mut rng, &variables, 2, ConstantRole::Term);
            assert!(typecheck(&node).is_ok(), "{node} does not type-check");
        });
    }

    /// Returns true if `select` is true for the node or for a node below
    /// it.
    fn any_node(node: &Node, select: &dyn Fn(&Node) -> bool) -> bool {
        select(node) || node.children().any(|child| any_node(child, select))
    }

    /// Returns the float value of a constant node.
    fn value(node: &Node) -> Option<f64> {
        node.as_const().and_then(|c| c.value().to_f64())
    }

    /// Returns 500 random expressions of depth 2 or less.
    fn random_expressions() -> Vec<Node> {
        let variables = variables();
        let mut rng = SearchRng::seed_from_u64(4);
        (0..500)
            .map(|_| random_expression(&mut rng, &variables, 2, ConstantRole::Term))
            .collect()
    }

    #[test]
    fn a_new_factor_is_not_zero_or_one_or_minus_one() {
        let unit_factor = |n: &Node| {
            n.as_binary().is_some_and(|b| {
                matches!(b.op(), BinaryOp::Mul | BinaryOp::Div)
                    && [b.lhs(), b.rhs()]
                        .into_iter()
                        .filter_map(value)
                        .any(|v| v == 0.0 || v.abs() == 1.0)
            })
        };
        let edited = [Edit::AddProduct, Edit::MultiplyLinear]
            .into_iter()
            .flat_map(|edit| results(edit, "x"));
        random_expressions()
            .into_iter()
            .chain(edited)
            .for_each(|node| assert!(!any_node(&node, &unit_factor), "{node}"));
    }

    #[test]
    fn a_new_constant_is_not_zero() {
        random_expressions().iter().for_each(|node| {
            assert!(!any_node(node, &|n| value(n) == Some(0.0)), "{node}");
        });
    }
}
