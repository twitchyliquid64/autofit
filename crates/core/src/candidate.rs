//! The candidate model and its text format.

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use minicas::core::EnumTy;
use minicas::core::ast::{Embed, Node, Order};

use crate::analysis::Analysis;
use crate::error::ModelError;
use crate::evaluate::{Evaluated, Level, Loss, trunk_levels};
use crate::expr::{constant, is_real, large_constant_decades, node_count};
use crate::identity::CandidateSignature;
use crate::objective::Objective;
use crate::table::{Table, Values, is_name, is_trunk_name};

/// Returns the name of the trunk expression at `index`.
pub(crate) fn trunk_name(index: usize) -> String {
    format!("t{index}")
}

/// A model as text gives it: the trunk expressions and one named
/// expression for each output. A model is not checked against a table.
/// [`Candidate::new`] checks it.
///
/// The text format has one line `t{i} = expression` for each trunk
/// expression, in order, then one line `name = expression` for each
/// output. A line that starts with `#` is a comment. Empty lines are
/// ignored.
///
/// ```
/// # use autofit_core::Model;
/// let model: Model = "t0 = x * y\ny1 = 2t0 + 1\n".parse().unwrap();
/// assert_eq!(model.trunk().len(), 1);
/// assert_eq!(model.outputs()[0].0, "y1");
/// assert_eq!(model.to_string(), "t0 = x * y\ny1 = 2t0 + 1\n");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    trunk: Vec<Node>,
    outputs: Vec<(String, Node)>,
}

impl Model {
    /// Returns the trunk expressions. The expression at index `i` has the
    /// name `t{i}`.
    pub fn trunk(&self) -> &[Node] {
        &self.trunk
    }

    /// Returns the name and the expression of each output.
    pub fn outputs(&self) -> &[(String, Node)] {
        &self.outputs
    }

    /// Returns the expressions of the model: each trunk expression, then
    /// each output.
    fn expressions(&self) -> impl Iterator<Item = &Node> {
        self.trunk
            .iter()
            .chain(self.outputs.iter().map(|(_, node)| node))
    }

    /// Returns the model with each embedding in the type of its category
    /// column, or of its category stem, in the table. The search and
    /// [`predict`](crate::predict) need the embeddings in these types.
    ///
    /// The function matches the entries of an embedding to the categories
    /// of the table by name, so the order of the categories in the model
    /// has no effect. A category of the table that the embedding does not
    /// have gets a default entry: the mean of the entries of the
    /// embedding. [`Model::missing_categories`] lists these categories.
    /// The result has no entry for a category that the table does not
    /// have.
    ///
    /// An embedding does not change if its selector is not a category
    /// column or a category stem of the table.
    pub fn for_table(&self, table: &Table) -> Self {
        Self {
            trunk: self
                .trunk
                .iter()
                .map(|node| with_table_categories(node, table))
                .collect(),
            outputs: self
                .outputs
                .iter()
                .map(|(name, node)| (name.clone(), with_table_categories(node, table)))
                .collect(),
        }
    }

    /// Returns each category of the table that an embedding of the model
    /// over its column, or over its stem, does not have. The list has each
    /// pair of a column and a category one time, in the order of the
    /// model. [`Model::for_table`] gives a default entry to each of them.
    pub fn missing_categories(&self, table: &Table) -> Vec<MissingCategory> {
        self.expressions()
            .flat_map(|node| node.iter())
            .filter_map(|n| n.as_embed())
            .filter_map(|embed| {
                let column = embed.selector().ident();
                Some((column, embed, category_ty(table, column)?))
            })
            .flat_map(|(column, embed, ty)| {
                ty.names()
                    .filter(|name| embed.ty().variant(name).is_none())
                    .map(move |name| MissingCategory {
                        column: column.to_string(),
                        category: name.to_string(),
                    })
            })
            .fold(Vec::new(), |mut missing, category| {
                if !missing.contains(&category) {
                    missing.push(category);
                }
                missing
            })
    }

    /// Returns an error if an expression of the model uses a variable that
    /// is not an input of the table, or uses an input with the wrong type.
    /// A trunk expression can use the inputs and the stems of the table.
    /// A trunk expression of the slot level can also use the earlier trunk
    /// expressions. An output can use the inputs and
    /// the trunk expressions.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::UnknownVariable`], [`ModelError::WrongType`]
    /// or [`ModelError::WrongVariants`].
    pub fn check_variables(&self, table: &Table) -> Result<(), ModelError> {
        self.trunk
            .iter()
            .enumerate()
            .map(|(i, node)| {
                // A trunk expression that is not of the slot level, or
                // that is not valid, can use no trunk expression.
                let usable = trunk_levels(&self.trunk[..=i], table)
                    .filter(|levels| levels[i] == Level::Slot)
                    .map_or(0, |_| i);
                (trunk_name(i), node, Scope::Trunk(usable))
            })
            .chain(
                self.outputs
                    .iter()
                    .map(|(name, node)| (name.clone(), node, Scope::Output(self.trunk.len()))),
            )
            .try_for_each(|(name, node, scope)| check_expression(&name, node, table, scope))
    }
}

/// A category of a table that an embedding of a model does not have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingCategory {
    /// The name of the category column or of the category stem.
    pub column: String,
    /// The name of the category.
    pub category: String,
}

/// Returns the type of the category column, or of the category stem, with
/// the name. Returns `None` if the table has no such column and no such
/// stem, or if it is real.
fn category_ty<'a>(table: &'a Table, name: &str) -> Option<&'a EnumTy> {
    match table.input(name).map(|input| input.values()) {
        Some(Values::Category { ty, .. }) => Some(ty),
        Some(Values::Real(_)) => None,
        None => table
            .stems()
            .iter()
            .find(|stem| stem.name() == name)
            .and_then(|stem| stem.ty()),
    }
}

/// Returns the entry for a category that the embedding does not have: the
/// mean of the entries.
///
/// The mean is a constant if each entry is a constant. Otherwise it is
/// the sum of the entries divided by their number. If the entries are not
/// real, the result is the first entry, because such entries have no
/// mean.
fn default_entry(embed: &Embed) -> Node {
    let count = embed.entries().len() as f64;
    let values: Option<Vec<f64>> = embed
        .entries()
        .map(|(_, entry)| entry.as_const()?.value().to_f64())
        .collect();
    let mean = values
        .map(|values| values.iter().map(|value| value / count).sum::<f64>())
        .filter(|mean| mean.is_finite());
    let mut entries = embed.entries().map(|(_, entry)| entry.clone());
    match mean {
        Some(mean) => constant(mean),
        None => {
            let first = entries.next().expect("an enumeration type has a variant");
            if is_real(&first) {
                entries.fold(first, |sum, entry| sum + entry) / constant(count)
            } else {
                first
            }
        }
    }
}

/// Returns the embedding in the type of its selector in the table (see
/// [`Model::for_table`]). Returns `None` if the selector is not a
/// category column or a category stem of the table, or if the embedding
/// has that type.
fn retyped(embed: &Embed, table: &Table) -> Option<Node> {
    let name = embed.selector().ident();
    let ty = category_ty(table, name).filter(|ty| *ty != embed.ty())?;
    let default = default_entry(embed);
    let entries: Vec<Node> = ty
        .names()
        .map(|category| {
            embed
                .ty()
                .variant(category)
                .and_then(|variant| embed.entry(&variant))
                .cloned()
                .unwrap_or_else(|| default.clone())
        })
        .collect();
    let embed = Embed::new(name, ty.clone(), entries)
        .expect("there is one entry for each variant, and each has the type of the old entries");
    Some(embed.into())
}

/// Returns the expression with each embedding in the type of its selector
/// in the table (see [`Model::for_table`]).
fn with_table_categories(node: &Node, table: &Table) -> Node {
    let mut node = node.clone();
    // Visit an embedding after its entries, so that the default entry has
    // the new entries of the embeddings inside it.
    node.walk_mut(Order::Post, &mut |n| {
        if let Some(new) = n.as_embed().and_then(|embed| retyped(embed, table)) {
            *n = new;
        }
    });
    node
}

/// The variables that an expression of a model can use, with the input
/// columns of the table.
#[derive(Debug, Clone, Copy)]
enum Scope {
    /// A trunk expression can use the stems of the table, and the trunk
    /// expressions with an index below the count.
    Trunk(usize),
    /// An output can use the trunk expressions with an index below the
    /// count.
    Output(usize),
}

/// Returns an error if the expression uses a variable that is not a real
/// input or a real variable of the scope, or an embedding whose selector
/// is not a category input or a category stem with the same categories.
fn check_expression(
    expression: &str,
    node: &Node,
    table: &Table,
    scope: Scope,
) -> Result<(), ModelError> {
    let trunk_count = match scope {
        Scope::Trunk(count) | Scope::Output(count) => count,
    };
    // The values of a stem: `Some(None)` for a real stem and
    // `Some(Some(ty))` for a category stem.
    let stem = |name: &str| match scope {
        Scope::Trunk(_) => table
            .stems()
            .iter()
            .find(|stem| stem.name() == name)
            .map(|stem| stem.ty()),
        Scope::Output(_) => None,
    };
    let unknown = |variable: &str| ModelError::UnknownVariable {
        expression: expression.to_string(),
        variable: variable.to_string(),
    };
    let wrong_type = |variable: &str| ModelError::WrongType {
        expression: expression.to_string(),
        variable: variable.to_string(),
    };
    node.iter().try_for_each(|n| {
        if let Some(var) = n.as_var() {
            let name = var.ident();
            let is_trunk = (0..trunk_count).any(|i| trunk_name(i) == name);
            match (table.input(name).map(|input| input.values()), stem(name)) {
                _ if is_trunk => Ok(()),
                (Some(Values::Real(_)), _) | (None, Some(None)) => Ok(()),
                (Some(Values::Category { .. }), _) | (None, Some(Some(_))) => Err(wrong_type(name)),
                (None, None) => Err(unknown(name)),
            }
        } else if let Some(embed) = n.as_embed() {
            let name = embed.selector().ident();
            let ty = match (table.input(name).map(|input| input.values()), stem(name)) {
                (Some(Values::Category { ty, .. }), _) | (None, Some(Some(ty))) => ty,
                (Some(Values::Real(_)), _) | (None, Some(None)) => return Err(wrong_type(name)),
                (None, None) => return Err(unknown(name)),
            };
            if ty == embed.ty() {
                Ok(())
            } else {
                Err(ModelError::WrongVariants {
                    expression: expression.to_string(),
                    variable: name.to_string(),
                })
            }
        } else {
            Ok(())
        }
    })
}

impl FromStr for Model {
    type Err = ModelError;

    /// Reads a model from its text format.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingEquals`], [`ModelError::InvalidName`],
    /// [`ModelError::Parse`], [`ModelError::TrunkOrder`],
    /// [`ModelError::DuplicateOutput`] or [`ModelError::NoOutputs`].
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let model =
            text.lines()
                .enumerate()
                .map(|(i, line)| (i + 1, line.trim()))
                .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
                .try_fold(
                    Model {
                        trunk: Vec::new(),
                        outputs: Vec::new(),
                    },
                    |mut model, (line, text)| {
                        let (name, expression) = text
                            .split_once('=')
                            .ok_or(ModelError::MissingEquals { line })?;
                        let name = name.trim();
                        if !is_name(name) {
                            return Err(ModelError::InvalidName {
                                line,
                                name: name.to_string(),
                            });
                        }
                        let node = expression.trim().parse::<Node>().map_err(|source| {
                            ModelError::Parse {
                                line,
                                name: name.to_string(),
                                source,
                            }
                        })?;
                        if is_trunk_name(name) {
                            if !model.outputs.is_empty() || name != trunk_name(model.trunk.len()) {
                                return Err(ModelError::TrunkOrder {
                                    line,
                                    expected: model.trunk.len(),
                                    found: name.to_string(),
                                });
                            }
                            model.trunk.push(node);
                        } else if model.outputs.iter().any(|(known, _)| known == name) {
                            return Err(ModelError::DuplicateOutput {
                                line,
                                name: name.to_string(),
                            });
                        } else {
                            model.outputs.push((name.to_string(), node));
                        }
                        Ok(model)
                    },
                )?;
        if model.outputs.is_empty() {
            Err(ModelError::NoOutputs)
        } else {
            Ok(model)
        }
    }
}

/// Writes the lines of a model in the text format.
fn write_model<'a>(
    f: &mut fmt::Formatter<'_>,
    trunk: &[Node],
    outputs: impl IntoIterator<Item = (&'a str, &'a Node)>,
) -> fmt::Result {
    trunk
        .iter()
        .enumerate()
        .try_for_each(|(i, node)| writeln!(f, "{} = {node}", trunk_name(i)))?;
    outputs
        .into_iter()
        .try_for_each(|(name, node)| writeln!(f, "{name} = {node}"))
}

impl fmt::Display for Model {
    /// Writes the model in the text format.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_model(
            f,
            &self.trunk,
            self.outputs
                .iter()
                .map(|(name, node)| (name.as_str(), node)),
        )
    }
}

/// A candidate of the search: the trunk expressions and one expression
/// for each output column of a table, in the order of the table.
///
/// The constructor checks the candidate against the table. A trunk
/// expression uses only input columns, and the stems of a table with
/// slots. A trunk expression that uses a stem can also use the earlier
/// trunk expressions. An output uses only input columns and the names of
/// the trunk expressions.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    trunk: Vec<Node>,
    outputs: Vec<Node>,
    names: Arc<[String]>,
}

impl Candidate {
    /// Returns the candidate of a model for the table. The order of the
    /// outputs in the model can differ from the order in the table.
    ///
    /// The categories of an embedding can also differ from the categories
    /// of its column: the candidate has the embeddings of
    /// [`Model::for_table`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::MissingOutput`] if the model has no
    /// expression for an output of the table,
    /// [`ModelError::UnknownOutput`] if the model has an expression for a
    /// column that is not an output of the table, and the errors of
    /// [`Model::check_variables`].
    pub fn new(model: Model, table: &Table) -> Result<Self, ModelError> {
        let model = model.for_table(table);
        model.check_variables(table)?;
        if let Some((name, _)) = model
            .outputs
            .iter()
            .find(|(name, _)| !table.outputs().iter().any(|o| o.name() == name))
        {
            return Err(ModelError::UnknownOutput(name.clone()));
        }
        let Model { trunk, mut outputs } = model;
        let ordered = table
            .outputs()
            .iter()
            .map(|output| {
                outputs
                    .iter()
                    .position(|(name, _)| name == output.name())
                    .map(|i| outputs.swap_remove(i).1)
                    .ok_or_else(|| ModelError::MissingOutput(output.name().to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_parts(trunk, ordered, table.output_names()))
    }

    /// Returns a candidate from its parts. The caller makes sure that the
    /// parts agree with the table: each expression uses only the
    /// variables that the table and the trunk give, and `names` has the
    /// names of the outputs of the table.
    pub(crate) fn from_parts(trunk: Vec<Node>, outputs: Vec<Node>, names: Arc<[String]>) -> Self {
        Self {
            trunk,
            outputs,
            names,
        }
    }

    /// Returns a copy of the candidate with a different trunk and different
    /// outputs. The caller makes sure that each expression uses only the
    /// variables that the table and the new trunk give.
    pub(crate) fn with_parts(&self, trunk: Vec<Node>, outputs: Vec<Node>) -> Self {
        Self::from_parts(trunk, outputs, Arc::clone(&self.names))
    }

    /// Returns the trunk expressions with one more expression at the end.
    pub(crate) fn trunk_with(&self, expression: Node) -> Vec<Node> {
        self.trunk.iter().cloned().chain([expression]).collect()
    }

    /// Returns a copy of the candidate with a different expression for the
    /// output at `index`.
    pub(crate) fn with_output(&self, index: usize, node: Node) -> Self {
        let mut outputs = self.outputs.clone();
        outputs[index] = node;
        self.with_parts(self.trunk.clone(), outputs)
    }

    /// Returns a copy of the candidate with a different trunk expression at
    /// `index`.
    pub(crate) fn with_trunk(&self, index: usize, node: Node) -> Self {
        let mut trunk = self.trunk.clone();
        trunk[index] = node;
        self.with_parts(trunk, self.outputs.clone())
    }

    /// Returns the candidate with `f` applied to each trunk expression and
    /// each output, or `None` if `f` returns `None` for an expression.
    pub(crate) fn try_map(&self, mut f: impl FnMut(&Node) -> Option<Node>) -> Option<Self> {
        let trunk = self.trunk.iter().map(&mut f).collect::<Option<Vec<_>>>()?;
        let outputs = self
            .outputs
            .iter()
            .map(&mut f)
            .collect::<Option<Vec<_>>>()?;
        Some(self.with_parts(trunk, outputs))
    }

    /// Returns the candidate of the model text for the table.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Model::from_str`] and [`Candidate::new`].
    pub fn parse(text: &str, table: &Table) -> Result<Self, ModelError> {
        Self::new(text.parse()?, table)
    }

    /// Returns the trunk expressions. The expression at index `i` has the
    /// name `t{i}`.
    pub fn trunk(&self) -> &[Node] {
        &self.trunk
    }

    /// Returns the expression of each output, in the order of the table.
    pub fn outputs(&self) -> &[Node] {
        &self.outputs
    }

    /// Returns the name of each output, in the order of the table.
    pub fn output_names(&self) -> &[String] {
        &self.names
    }

    /// Returns the number of nodes of the trunk expressions and the
    /// outputs. Each trunk expression counts one time. An embedding counts
    /// as 4 nodes, and an entry of an embedding counts only if it has a
    /// variable.
    pub fn node_count(&self) -> usize {
        self.trunk.iter().chain(&self.outputs).map(node_count).sum()
    }

    /// Returns the size of the large constants of the trunk expressions
    /// and the outputs: the sum, over the constants with a magnitude above
    /// `limit`, of the number of factors of 10 between the magnitude and
    /// `limit`.
    pub fn large_constant_decades(&self, limit: f64) -> f64 {
        self.trunk
            .iter()
            .chain(&self.outputs)
            .map(|node| large_constant_decades(node, limit))
            .sum()
    }

    /// Returns the model of the candidate.
    pub fn to_model(&self) -> Model {
        Model {
            trunk: self.trunk.clone(),
            outputs: self
                .names
                .iter()
                .cloned()
                .zip(self.outputs.clone())
                .collect(),
        }
    }
}

/// A candidate with its loss, its score and its signature. The
/// population holds scored candidates.
#[derive(Debug, Clone)]
pub struct Scored {
    pub(crate) candidate: Candidate,
    pub(crate) loss: Loss,
    pub(crate) score: f64,
    pub(crate) signature: CandidateSignature,
    /// The copies of a member in the snapshots of the rounds share the
    /// analysis.
    pub(crate) analysis: Arc<Analysis>,
}

impl Scored {
    /// Returns the scored candidate. The objective gives the score from
    /// the total loss. `evaluated` is the result of the evaluation of the
    /// candidate.
    pub fn new(candidate: Candidate, evaluated: Evaluated, objective: &dyn Objective) -> Self {
        let Evaluated { loss, residuals } = evaluated;
        Self {
            analysis: Arc::new(Analysis::new(residuals)),
            score: objective.score(loss.total(), &candidate),
            signature: CandidateSignature::of(&candidate),
            candidate,
            loss,
        }
    }

    /// Returns the candidate.
    pub fn candidate(&self) -> &Candidate {
        &self.candidate
    }

    /// Returns the loss of the candidate.
    pub fn loss(&self) -> &Loss {
        &self.loss
    }

    /// Returns the score of the candidate. A lower score is better.
    pub fn score(&self) -> f64 {
        self.score
    }

    /// Returns the signature of the structure of the candidate.
    pub fn signature(&self) -> &CandidateSignature {
        &self.signature
    }
}

impl fmt::Display for Candidate {
    /// Writes the candidate in the text format of a model.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_model(
            f,
            &self.trunk,
            self.names.iter().map(String::as_str).zip(&self.outputs),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};

    fn table() -> Table {
        let options = CsvOptions {
            outputs: vec!["y1".to_string(), "y2".to_string()],
            ..CsvOptions::default()
        };
        read_csv(
            "x,y,z,c,y1,y2\n1,2,3,Yes,4,5\n2,3,4,No,5,6\n".as_bytes(),
            &options,
        )
        .unwrap()
    }

    #[test]
    fn model_text_round_trip_is_exact() {
        let text = "t0 = x * y\ny1 = 2t0 + 1\ny2 = t0 / (z + 3)\n";
        let model: Model = text.parse().unwrap();
        assert_eq!(model.to_string(), text);
        let candidate = Candidate::new(model, &table()).unwrap();
        assert_eq!(candidate.to_string(), text);
        assert_eq!(Candidate::parse(text, &table()).unwrap(), candidate);
    }

    #[test]
    fn round_trip_of_an_embedding_and_a_piecewise_function() {
        let text = "y1 = c[Yes: 2 * x, No: 1]\ny2 = {x if z < 1; otherwise y}\n";
        let candidate = Candidate::parse(text, &table()).unwrap();
        let again = Candidate::parse(&candidate.to_string(), &table()).unwrap();
        assert_eq!(again, candidate);
    }

    #[test]
    fn large_and_small_constants_round_trip() {
        use minicas::core::ast::fold;
        [2f64.powi(-104), -3.0 * 2f64.powi(70), 1e-300, 6.02e23, 0.0]
            .into_iter()
            .for_each(|value| {
                let node = crate::expr::constant(value) * Node::var("x");
                let candidate = Candidate::from_parts(
                    Vec::new(),
                    vec![node, Node::var("y")],
                    Arc::from(vec!["y1".to_string(), "y2".to_string()]),
                );
                let mut again = Candidate::parse(&candidate.to_string(), &table()).unwrap();
                fold(&mut again.outputs[0]).unwrap();
                assert_eq!(again, candidate, "{value}");
            });
    }

    #[test]
    fn comments_and_empty_lines_are_ignored() {
        let model: Model = "# loss 0.1\n\ny1 = x\n".parse().unwrap();
        assert_eq!(model.to_string(), "y1 = x\n");
    }

    #[test]
    fn outputs_take_the_order_of_the_table() {
        let candidate = Candidate::parse("y2 = y\ny1 = x\n", &table()).unwrap();
        assert_eq!(candidate.to_string(), "y1 = x\ny2 = y\n");
    }

    #[test]
    fn trunk_expressions_must_be_in_order() {
        assert_eq!(
            "t1 = x\ny1 = t1\n".parse::<Model>(),
            Err(ModelError::TrunkOrder {
                line: 1,
                expected: 0,
                found: "t1".to_string()
            })
        );
    }

    #[test]
    fn model_names_can_have_underscores() {
        let model: Model = "t0 = x_1 * 2\ny_out = t0 + _b\n".parse().unwrap();
        assert_eq!(model.outputs()[0].0, "y_out");
        assert_eq!(model.to_string().parse::<Model>().unwrap(), model);
        assert!(matches!(
            "y-out = x".parse::<Model>(),
            Err(ModelError::InvalidName { line: 1, .. })
        ));
    }

    #[test]
    fn missing_output_is_an_error() {
        assert_eq!(
            Candidate::parse("y1 = x\n", &table()),
            Err(ModelError::MissingOutput("y2".to_string()))
        );
    }

    #[test]
    fn trunk_expression_cannot_use_the_trunk() {
        assert!(matches!(
            Candidate::parse("t0 = x\nt1 = t0\ny1 = t1\ny2 = x\n", &table()),
            Err(ModelError::UnknownVariable { variable, .. }) if variable == "t0"
        ));
    }

    #[test]
    fn unknown_variable_is_an_error() {
        assert!(matches!(
            Candidate::parse("y1 = w\ny2 = x\n", &table()),
            Err(ModelError::UnknownVariable { variable, .. }) if variable == "w"
        ));
    }

    #[test]
    fn category_column_used_as_a_number_is_an_error() {
        assert!(matches!(
            Candidate::parse("y1 = c\ny2 = x\n", &table()),
            Err(ModelError::WrongType { variable, .. }) if variable == "c"
        ));
    }

    /// Returns a table with the real input `x`, the category input `c`
    /// with the categories of `cells` in that order, and the output `y`.
    fn category_table(cells: &[&str]) -> Table {
        let body: String = cells.iter().map(|cell| format!("1,{cell},1\n")).collect();
        let options = crate::CsvOptions {
            outputs: vec!["y".to_string()],
            ..crate::CsvOptions::default()
        };
        crate::read_csv(format!("x,c,y\n{body}").as_bytes(), &options).unwrap()
    }

    #[test]
    fn candidate_has_the_entries_in_the_order_of_the_table() {
        let table = category_table(&["Mg", "Cl", "K"]);
        let candidate = Candidate::parse("y = c[Cl: 1, K: 2, Mg: 3] * x", &table).unwrap();
        assert_eq!(
            candidate,
            Candidate::parse("y = c[Mg: 3, Cl: 1, K: 2] * x", &table).unwrap()
        );
    }

    #[test]
    fn category_that_the_model_does_not_have_gets_the_mean_of_the_entries() {
        let table = category_table(&["Mg", "Cl", "K"]);
        let model: Model = "y = c[Cl: 1, K: 4] * x".parse().unwrap();
        assert_eq!(
            model.missing_categories(&table),
            vec![MissingCategory {
                column: "c".to_string(),
                category: "Mg".to_string()
            }]
        );
        assert_eq!(
            Candidate::new(model, &table).unwrap(),
            Candidate::parse("y = c[Mg: 2.5, Cl: 1, K: 4] * x", &table).unwrap()
        );
    }

    #[test]
    fn default_entry_of_entries_with_a_variable_is_their_mean() {
        let table = category_table(&["Cl", "Mg"]);
        let model: Model = "y = c[Cl: 2 * x] + c[Cl: c[Cl: 3]]".parse().unwrap();
        let expected: Model =
            "y = c[Cl: 2 * x, Mg: 2 * x / 1] + c[Cl: c[Cl: 3, Mg: 3], Mg: c[Cl: 3, Mg: 3] / 1]"
                .parse()
                .unwrap();
        assert_eq!(model.for_table(&table), expected);
    }

    #[test]
    fn embedding_over_a_stem_can_have_the_categories_in_any_order() {
        // The stem `el` has the categories of its slot columns, in the
        // order of the first column that has each.
        let table = crate::table::slot_table(30);
        let a_first = "t0 = el[A: 2, B: 3] * (r - 1) * u\ny = t0 + 1/2 * x";
        let b_first = "t0 = el[B: 3, A: 2] * (r - 1) * u\ny = t0 + 1/2 * x";
        assert_eq!(
            Candidate::parse(a_first, &table).unwrap(),
            Candidate::parse(b_first, &table).unwrap()
        );
        // A category that the model does not have gets the mean.
        let one = Candidate::parse("t0 = el[B: 3] * u\ny = t0", &table).unwrap();
        let both = Candidate::parse("t0 = el[B: 3, A: 3] * u\ny = t0", &table).unwrap();
        assert_eq!(one, both);
    }

    #[test]
    fn candidate_has_no_entry_for_a_category_that_the_table_does_not_have() {
        let table = category_table(&["Cl", "K"]);
        let candidate = Candidate::parse("y = c[Mg: 3, Cl: 1, K: 2] * x", &table).unwrap();
        assert_eq!(
            candidate,
            Candidate::parse("y = c[Cl: 1, K: 2] * x", &table).unwrap()
        );
        let model: Model = "y = c[Mg: 3, Cl: 1, K: 2] * x".parse().unwrap();
        assert!(model.missing_categories(&table).is_empty());
    }

    #[test]
    fn check_of_an_embedding_with_other_variants_is_an_error() {
        let model: Model = "y1 = c[No: 1, Yes: 2]\ny2 = x\n".parse().unwrap();
        assert!(matches!(
            model.check_variables(&table()),
            Err(ModelError::WrongVariants { variable, .. }) if variable == "c"
        ));
    }
}
