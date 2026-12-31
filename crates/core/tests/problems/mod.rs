//! Synthetic problems with a known formula. The recovery tests and the
//! `recovery_report` example use them.

use std::f64::consts::{PI, TAU};

use autofit_core::{
    Candidate, CsvOptions, Evaluation, NodeCountPenalty, Objective, PopulationOptions, Search,
    SearchOptions, SearchRng, StrategyOptions, Table, read_csv,
};
use rand::{RngExt, SeedableRng};

/// The loss below which a model with no noise is exact.
const EXACT: f64 = 1e-9;

/// An input column of a problem.
#[derive(Debug, Clone, Copy)]
enum Column {
    /// Uniform random numbers in `[low, high)`.
    Real(&'static str, f64, f64),
    /// Uniform random whole numbers from the first to the last value.
    Whole(&'static str, i64, i64),
    /// Random variants. The formula gets the position of the variant.
    Category(&'static str, &'static [&'static str]),
}

/// The best model that is possible for a problem.
#[derive(Debug, Clone, Copy)]
pub enum Truth {
    /// The text of a model with a loss below the target.
    Model(&'static str),
    /// No expression of minicas is equal to the formula. The search can
    /// only find an approximation.
    Approximate,
}

/// A table to make and the loss that a good model of it has.
pub struct Problem {
    /// The name, which is unique.
    pub name: &'static str,
    /// The best model that is possible.
    pub truth: Truth,
    /// A model that recovers the problem has a loss below this value.
    pub target: f64,
    columns: Vec<Column>,
    outputs: &'static [&'static str],
    rows: usize,
    /// The standard deviation of the noise that the table adds to each
    /// output.
    noise: f64,
    /// Returns true if a row with these input values is in the table. The
    /// table draws the inputs of a row again until this is true.
    accept: fn(&[f64]) -> bool,
    formula: fn(&[f64]) -> Vec<f64>,
}

impl Problem {
    /// Returns a problem with the output `y`, 100 rows and no noise.
    fn new(
        name: &'static str,
        columns: &[Column],
        model: &'static str,
        formula: fn(&[f64]) -> Vec<f64>,
    ) -> Self {
        Self {
            name,
            truth: Truth::Model(model),
            target: EXACT,
            columns: columns.to_vec(),
            outputs: &["y"],
            rows: 100,
            noise: 0.0,
            accept: |_| true,
            formula,
        }
    }

    /// Returns a problem that no expression of minicas is equal to.
    fn approximate(
        name: &'static str,
        columns: &[Column],
        target: f64,
        formula: fn(&[f64]) -> Vec<f64>,
    ) -> Self {
        Self {
            truth: Truth::Approximate,
            target,
            ..Self::new(name, columns, "", formula)
        }
    }

    /// Returns the problem with a table of `rows` rows.
    pub fn rows(self, rows: usize) -> Self {
        Self { rows, ..self }
    }

    fn outputs(self, outputs: &'static [&'static str]) -> Self {
        Self { outputs, ..self }
    }

    /// Keeps only the rows whose input values `accept` returns true for.
    fn accept(self, accept: fn(&[f64]) -> bool) -> Self {
        Self { accept, ..self }
    }

    /// Adds noise with the standard deviation `noise`. The noise limits
    /// the loss, so the problem has its own target.
    fn noise(self, noise: f64, target: f64) -> Self {
        Self {
            noise,
            target,
            ..self
        }
    }

    /// Returns a copy of the problem with the name and with noise. The
    /// standard deviation of the noise is `part` of the standard deviation
    /// of the first output. The loss of the true model is about `part^2`,
    /// and the target is 3 times this value.
    fn with_relative_noise(self, name: &'static str, part: f64) -> Self {
        let table = self.table();
        let values = table.outputs()[0].values();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        Self { name, ..self }.noise(part * variance.sqrt(), 3.0 * part * part)
    }

    /// Returns the loss and the score of the true model with the objective,
    /// or `None` if the problem has no true model.
    pub fn true_loss_and_score(&self, objective: NodeCountPenalty) -> Option<(f64, f64)> {
        let Truth::Model(text) = self.truth else {
            return None;
        };
        let table = self.table();
        let candidate =
            Candidate::parse(text, &table).expect("the true model agrees with the table");
        let loss = Evaluation::new(&table)
            .loss(&candidate)
            .expect("the true model has a value for each row")
            .total();
        let score = objective.score(loss, &candidate);
        Some((loss, score))
    }

    /// Returns true if the outcome is a model with a loss below the target.
    pub fn is_recovered(&self, outcome: &Outcome) -> bool {
        outcome.loss < self.target
    }

    /// Returns the table of the problem. It is the same for each call.
    pub fn table(&self) -> Table {
        let mut rng = SearchRng::seed_from_u64(42);
        let names = self.columns.iter().map(|column| match column {
            Column::Real(name, ..) | Column::Whole(name, ..) | Column::Category(name, _) => *name,
        });
        let header: Vec<&str> = names.chain(self.outputs.iter().copied()).collect();
        let lines = (0..self.rows).map(|row| {
            let (cells, values) = std::iter::repeat_with(|| self.inputs(row, &mut rng))
                .find(|(_, values)| (self.accept)(values))
                .expect("the iterator does not end");
            let outputs = (self.formula)(&values).into_iter().map(|value| {
                if self.noise == 0.0 {
                    return value.to_string();
                }
                // A sum of 12 uniform values has the variance 1.
                let sum: f64 = (0..12).map(|_| rng.random_range(0.0..1.0)).sum();
                (value + self.noise * (sum - 6.0)).to_string()
            });
            cells
                .into_iter()
                .chain(outputs)
                .collect::<Vec<_>>()
                .join(",")
        });
        let text = std::iter::once(header.join(","))
            .chain(lines)
            .collect::<Vec<_>>()
            .join("\n");
        let options = CsvOptions {
            outputs: self.outputs.iter().map(|name| name.to_string()).collect(),
            ..CsvOptions::default()
        };
        read_csv(text.as_bytes(), &options).expect("the generated table is valid")
    }

    /// Returns the cells and the values of the input columns of the row
    /// at `row`.
    fn inputs(&self, row: usize, rng: &mut SearchRng) -> (Vec<String>, Vec<f64>) {
        self.columns
            .iter()
            .map(|column| match column {
                Column::Real(_, low, high) => {
                    let value = rng.random_range(*low..*high);
                    (value.to_string(), value)
                }
                Column::Whole(_, low, high) => {
                    let value = rng.random_range(*low..=*high);
                    (value.to_string(), value as f64)
                }
                Column::Category(_, variants) => {
                    // A table has the variants in the order of their
                    // first rows. The first rows have each variant in
                    // turn, so this is the order of the column.
                    let random = rng.random_range(0..variants.len());
                    let index = if row < variants.len() { row } else { random };
                    (variants[index].to_string(), index as f64)
                }
            })
            .unzip()
    }

    /// Runs the search with the seed, the options of the strategies and the
    /// objective for at most `rounds` rounds, and stops early when the loss
    /// is below the target. `threads` is the number of threads, where 0
    /// means one for each core.
    pub fn search(
        &self,
        seed: u64,
        rounds: u64,
        threads: usize,
        strategy: &StrategyOptions,
        objective: NodeCountPenalty,
    ) -> Outcome {
        let options = SearchOptions {
            population: PopulationOptions {
                capacity: 100,
                ..PopulationOptions::default()
            },
            strategy: strategy.clone(),
            seed,
            threads,
            ..SearchOptions::default()
        };
        let objective = Box::new(objective);
        let mut search = Search::new(&self.table(), objective, options).expect("the search starts");
        // The best member has the best score. A different member can have a
        // lower loss.
        let loss = (0..rounds)
            .map(|_| search.round().best_loss)
            .find(|loss| *loss < self.target)
            .unwrap_or_else(|| search.best().loss().total());
        Outcome {
            loss,
            score: search.best().score(),
            rounds: search.rounds(),
            model: search.best().candidate().to_string(),
        }
    }
}

/// The result of one search.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The loss of the best model.
    pub loss: f64,
    /// The score of the best model.
    pub score: f64,
    /// The number of rounds that the search ran.
    pub rounds: u64,
    /// The text of the best model.
    pub model: String,
}

/// Returns every problem.
pub fn all() -> Vec<Problem> {
    [
        polynomials(),
        rationals_and_roots(),
        conditions(),
        categories(),
        combinations(),
        several_outputs(),
        difficult_data(),
        approximations(),
        forcefields(),
        applications(),
        known_failures(),
        exponents(),
        ladders(),
        nested_shapes(),
        mixed_shapes(),
        structured_conditions(),
        categories_with_structure(),
        hidden_trunks(),
        order_statistics(),
        small_networks(),
        formulas_for_each_variant(),
        counting(),
        linear_algebra(),
        statistics(),
        compositions(),
        nesting_ladder(),
        periodic(),
        remainders(),
        noisy_copies(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

use Column::{Category, Real, Whole};

/// The input columns `a`, `b` and `c` in `[-2, 2)`.
const ABC: [Column; 3] = [
    Real("a", -2.0, 2.0),
    Real("b", -2.0, 2.0),
    Real("c", -2.0, 2.0),
];

/// The input columns `b`, `c` and `d` in `[-2, 2)`, and `a` and `e` in
/// `[0.3, 2)`.
const FIVE: [Column; 5] = [
    Real("a", 0.3, 2.0),
    Real("b", -2.0, 2.0),
    Real("c", -2.0, 2.0),
    Real("d", -2.0, 2.0),
    Real("e", 0.3, 2.0),
];

/// The input columns `a` and `b` in `[-2, 2)`.
const AB: [Column; 2] = [Real("a", -2.0, 2.0), Real("b", -2.0, 2.0)];

fn polynomials() -> Vec<Problem> {
    let x = [Real("x", -2.0, 2.0)];
    vec![
        Problem::new("linear", &[Real("x", -3.0, 3.0)], "y = 3x + 2", |v| {
            vec![3.0 * v[0] + 2.0]
        })
        .rows(50),
        Problem::new("product_plus_variable", &ABC, "y = a * b + c", |v| {
            vec![v[0] * v[1] + v[2]]
        }),
        Problem::new("polynomial", &x, "y = pow(x, 3) - 2x + 1", |v| {
            vec![v[0].powi(3) - 2.0 * v[0] + 1.0]
        }),
        Problem::new(
            "quintic",
            &[Real("x", -1.5, 1.5)],
            "y = pow(x, 5) - 2 * pow(x, 3) + x",
            |v| vec![v[0].powi(5) - 2.0 * v[0].powi(3) + v[0]],
        ),
        Problem::new(
            "square_of_a_difference",
            &AB,
            "y = pow(a - 2b + 1, 2)",
            |v| vec![(v[0] - 2.0 * v[1] + 1.0).powi(2)],
        ),
        Problem::new("triple_product", &ABC, "y = 2 * a * b * c - 1", |v| {
            vec![2.0 * v[0] * v[1] * v[2] - 1.0]
        }),
        Problem::new(
            "kinetic_energy",
            &[Real("m", 1.0, 10.0), Real("v", 0.0, 20.0)],
            "y = 1/2 * m * pow(v, 2)",
            |v| vec![0.5 * v[0] * v[1] * v[1]],
        ),
        Problem::new(
            "falling_body",
            &[
                Real("h", 0.0, 100.0),
                Real("v", -10.0, 10.0),
                Real("s", 0.0, 5.0),
            ],
            "y = h + v * s - 981/200 * pow(s, 2)",
            |v| vec![v[0] + v[1] * v[2] - 4.905 * v[2] * v[2]],
        ),
    ]
}

fn rationals_and_roots() -> Vec<Problem> {
    vec![
        Problem::new("rational", &AB, "y = (a + 1) / (pow(b, 2) + 1)", |v| {
            vec![(v[0] + 1.0) / (v[1] * v[1] + 1.0)]
        })
        .rows(200),
        Problem::new(
            "square_root",
            &[Real("x", 0.0, 5.0)],
            "y = 3 * root(x + 2, 2)",
            |v| vec![3.0 * (v[0] + 2.0).sqrt()],
        ),
        Problem::new(
            "hypotenuse",
            &[Real("a", 0.5, 5.0), Real("b", 0.5, 5.0)],
            "y = root(pow(a, 2) + pow(b, 2), 2)",
            |v| vec![v[0].hypot(v[1])],
        ),
        Problem::new(
            "parallel_resistors",
            &[Real("a", 1.0, 10.0), Real("b", 1.0, 10.0)],
            "y = a * b / (a + b)",
            |v| vec![v[0] * v[1] / (v[0] + v[1])],
        ),
        Problem::new(
            "ideal_gas",
            &[
                Real("n", 0.5, 5.0),
                Real("k", 250.0, 400.0),
                Real("v", 0.01, 0.1),
            ],
            "y = 8314/1000 * n * k / v",
            |v| vec![8.314 * v[0] * v[1] / v[2]],
        ),
        Problem::new(
            "gravity",
            &[
                Real("m", 1.0, 10.0),
                Real("n", 1.0, 10.0),
                Real("r", 1.0, 5.0),
            ],
            "y = 667/100 * m * n / pow(r, 2)",
            |v| vec![6.67 * v[0] * v[1] / (v[2] * v[2])],
        ),
        Problem::new(
            "enzyme_rate",
            &[Real("s", 0.1, 20.0)],
            "y = 5s / (s + 3)",
            |v| vec![5.0 * v[0] / (v[0] + 3.0)],
        ),
        Problem::new(
            "hill_curve",
            &[Real("s", 0.0, 8.0)],
            "y = pow(s, 2) / (pow(s, 2) + 4)",
            |v| vec![v[0] * v[0] / (v[0] * v[0] + 4.0)],
        ),
        Problem::new(
            "pendulum",
            &[Real("l", 0.1, 3.0), Real("g", 1.0, 25.0)],
            "y = 6283185307/1000000000 * root(l / g, 2)",
            |v| vec![TAU * (v[0] / v[1]).sqrt()],
        ),
        Problem::new(
            "lorentz_factor",
            &[Real("v", 0.0, 0.95)],
            "y = 1 / root(1 - pow(v, 2), 2)",
            |v| vec![1.0 / (1.0 - v[0] * v[0]).sqrt()],
        ),
        Problem::new(
            "sum_of_velocities",
            &[Real("u", -0.9, 0.9), Real("v", -0.9, 0.9)],
            "y = (u + v) / (1 + u * v)",
            |v| vec![(v[0] + v[1]) / (1.0 + v[0] * v[1])],
        ),
        Problem::new(
            "root_plus_variable",
            &ABC,
            "y = 2a + root(pow(b, 2) + pow(c, 2), 2)",
            |v| vec![2.0 * v[0] + v[1].hypot(v[2])],
        ),
        Problem::new(
            "product_with_a_ratio",
            &ABC,
            "y = a * (b + 1) / (pow(c, 2) + 1)",
            |v| vec![v[0] * (v[1] + 1.0) / (v[2] * v[2] + 1.0)],
        ),
        Problem::new(
            "sum_of_two_ratios",
            &[Real("a", 0.5, 4.0), Real("b", 0.5, 4.0)],
            "y = 3 / (a + 1) + b / (b + 2)",
            |v| vec![3.0 / (v[0] + 1.0) + v[1] / (v[1] + 2.0)],
        ),
        Problem::new(
            "line_plus_two_fractions",
            &[
                Real("a", -2.0, 2.0),
                Real("b", 0.0, 4.0),
                Real("c", 0.0, 4.0),
            ],
            "y = 2a + 5 / (b + 1) - 6 / (c + 2)",
            |v| vec![2.0 * v[0] + 5.0 / (v[1] + 1.0) - 6.0 / (v[2] + 2.0)],
        ),
        Problem::new(
            "quadratic_formula",
            &[Real("b", 3.0, 5.0), Real("c", 0.2, 2.2)],
            "y = (root(pow(b, 2) - 4c, 2) - b) / 2",
            |v| vec![((v[0] * v[0] - 4.0 * v[1]).sqrt() - v[0]) / 2.0],
        ),
    ]
}

fn conditions() -> Vec<Problem> {
    let x = [Real("x", -3.0, 3.0)];
    vec![
        Problem::new("piecewise", &x, "y = {2x if x < 1; otherwise 3 - x}", |v| {
            vec![if v[0] < 1.0 { 2.0 * v[0] } else { 3.0 - v[0] }]
        }),
        Problem::new("absolute_value", &x, "y = |x - 1| + 1/2 * x", |v| {
            vec![(v[0] - 1.0).abs() + 0.5 * v[0]]
        }),
        Problem::new("limits", &x, "y = max(min(2x, 3), -1)", |v| {
            vec![(2.0 * v[0]).clamp(-1.0, 3.0)]
        }),
        Problem::new("larger_of_two", &AB, "y = max(a, 2b) + 1", |v| {
            vec![v[0].max(2.0 * v[1]) + 1.0]
        }),
        Problem::new(
            "three_slopes",
            &[Real("x", 0.0, 100.0)],
            "y = {x if x < 30; 60 - x if x < 70; otherwise x - 80}",
            |v| {
                vec![match v[0] {
                    x if x < 30.0 => x,
                    x if x < 70.0 => 60.0 - x,
                    x => x - 80.0,
                }]
            },
        ),
        Problem::new(
            "condition_on_another_column",
            &ABC,
            "y = {2a + b if c < 2/5; otherwise a * b - 1}",
            |v| {
                vec![if v[2] < 0.4 {
                    2.0 * v[0] + v[1]
                } else {
                    v[0] * v[1] - 1.0
                }]
            },
        ),
        Problem::new(
            "band",
            &ABC,
            "y = a * c + {0 if b < -7/10; 3 if b < 9/10; otherwise 0}",
            |v| {
                let inside = (-0.7..0.9).contains(&v[1]);
                vec![v[0] * v[2] + if inside { 3.0 } else { 0.0 }]
            },
        ),
        Problem::new(
            "condition_on_a_sum",
            &ABC,
            "y = {a if a + b < 3/5; otherwise 2c}",
            |v| vec![if v[0] + v[1] < 0.6 { v[0] } else { 2.0 * v[2] }],
        )
        .rows(200),
    ]
}

fn categories() -> Vec<Problem> {
    let x = Real("x", -2.0, 2.0);
    vec![
        Problem::new(
            "category_scale",
            &[x, Category("colour", &["Red", "Green", "Blue"])],
            "y = colour[Red: 1, Green: 2, Blue: -3] * x + 1",
            |v| vec![[1.0, 2.0, -3.0][v[1] as usize] * v[0] + 1.0],
        )
        .rows(90),
        Problem::new(
            "category_scale_and_offset",
            &[x, Category("colour", &["Red", "Green", "Blue"])],
            "y = colour[Red: x + 4, Green: 2x - 1, Blue: -3x]",
            |v| {
                let i = v[1] as usize;
                vec![[1.0, 2.0, -3.0][i] * v[0] + [4.0, -1.0, 0.0][i]]
            },
        ),
        Problem::new(
            "two_categories",
            &[
                x,
                Category("size", &["Small", "Large"]),
                Category("metal", &["Iron", "Gold", "Zinc"]),
            ],
            "y = size[Small: 1, Large: 3] * x + metal[Iron: 0, Gold: 5, Zinc: 2]",
            |v| vec![[1.0, 3.0][v[1] as usize] * v[0] + [0.0, 5.0, 2.0][v[2] as usize]],
        ),
        Problem::new(
            "many_variants",
            &[
                x,
                Category("day", &["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]),
            ],
            "y = pow(x, 2) + day[Mo: 1, Tu: 3, We: 2, Th: 5, Fr: 4, Sa: 9, Su: 8]",
            |v| vec![v[0] * v[0] + [1.0, 3.0, 2.0, 5.0, 4.0, 9.0, 8.0][v[1] as usize]],
        )
        .rows(150),
        Problem::new(
            "different_formula_for_each_variant",
            &[
                Real("a", 0.5, 4.0),
                Real("b", 0.5, 4.0),
                Category("shape", &["Square", "Triangle", "Ellipse"]),
            ],
            "y = shape[Square: a * a, Triangle: 1/2 * a * b, Ellipse: 3141592654/1000000000 * a * b]",
            |v| {
                vec![match v[2] as usize {
                    0 => v[0] * v[0],
                    1 => 0.5 * v[0] * v[1],
                    _ => PI * v[0] * v[1],
                }]
            },
        )
        .rows(150),
    ]
}

/// Problems that combine polynomials, products and categories.
fn combinations() -> Vec<Problem> {
    let size = Category("size", &["Small", "Medium", "Large"]);
    let site = Category("site", &["North", "East", "South", "West"]);
    vec![
        Problem::new(
            "house_price",
            &[Real("area", 0.5, 3.0), Real("age", 0.0, 5.0), size, site],
            "y = size[Small: 1, Medium: 2, Large: 4] * area * (6 - age) + \
             site[North: 3, East: -2, South: 5, West: 0]",
            |v| {
                let scale = [1.0, 2.0, 4.0][v[2] as usize];
                vec![scale * v[0] * (6.0 - v[1]) + [3.0, -2.0, 5.0, 0.0][v[3] as usize]]
            },
        )
        .rows(200),
        Problem::new(
            "curve_for_each_category",
            &[Real("x", -2.0, 2.0), Real("z", -2.0, 2.0), size],
            "y = size[Small: 1, Medium: -2, Large: 3] * (pow(x, 2) - x + 1) + z * x",
            |v| {
                let scale = [1.0, -2.0, 3.0][v[2] as usize];
                vec![scale * (v[0] * v[0] - v[0] + 1.0) + v[1] * v[0]]
            },
        )
        .rows(200),
        Problem::new(
            "two_category_factors",
            &[Real("x", -2.0, 2.0), Real("z", -2.0, 2.0), size, site],
            "y = size[Small: 1, Medium: 2, Large: 4] * \
             site[North: 1, East: -1, South: 3, West: 2] * (x + 2z + 1)",
            |v| {
                let scale = [1.0, 2.0, 4.0][v[2] as usize] * [1.0, -1.0, 3.0, 2.0][v[3] as usize];
                vec![scale * (v[0] + 2.0 * v[1] + 1.0)]
            },
        )
        .rows(200),
        Problem::new(
            "full_quadratic",
            &ABC,
            "y = 2 * pow(a, 2) - 3 * a * b + pow(b, 2) + b * c - 2 * pow(c, 2) + a - 4c + 1",
            |v| {
                let (a, b, c) = (v[0], v[1], v[2]);
                vec![2.0 * a * a - 3.0 * a * b + b * b + b * c - 2.0 * c * c + a - 4.0 * c + 1.0]
            },
        ),
        Problem::new(
            "product_of_polynomials",
            &AB,
            "y = (pow(a, 2) - a + 2) * (pow(b, 3) - 2b + 1)",
            |v| {
                let (a, b) = (v[0], v[1]);
                vec![(a * a - a + 2.0) * (b.powi(3) - 2.0 * b + 1.0)]
            },
        ),
        Problem::new(
            "limited_polynomial",
            &[Real("x", -2.0, 2.0), Real("z", -2.0, 2.0)],
            "y = max(pow(x, 3) - 2x + z, 0) + pow(z, 2)",
            |v| vec![(v[0].powi(3) - 2.0 * v[0] + v[1]).max(0.0) + v[1] * v[1]],
        ),
        Problem::new(
            "product_with_a_limit",
            &[Real("x", -2.0, 2.0), Real("z", -2.0, 2.0)],
            "y = max(x * z - 1/2, 0) * x + z",
            |v| vec![(v[0] * v[1] - 0.5).max(0.0) * v[0] + v[1]],
        ),
        Problem::new(
            "limited_ratio",
            &[Real("x", 0.2, 3.0), Real("z", 0.2, 3.0)],
            "y = min(x / z, 2) + z",
            |v| vec![(v[0] / v[1]).min(2.0) + v[1]],
        ),
        Problem::new(
            "three_pieces",
            &[Real("x", -3.0, 3.0), Real("z", -2.0, 2.0)],
            "y = {-x if x < -1; z if x < 1; otherwise x * z}",
            |v| {
                vec![match v[0] {
                    x if x < -1.0 => -x,
                    x if x < 1.0 => v[1],
                    x => x * v[1],
                }]
            },
        ),
        Problem::new(
            "condition_on_a_product",
            &[Real("x", -2.0, 2.0), Real("z", -2.0, 2.0)],
            "y = {pow(x, 2) if x * z < 1/2; otherwise z - 1}",
            |v| {
                vec![if v[0] * v[1] < 0.5 {
                    v[0] * v[0]
                } else {
                    v[1] - 1.0
                }]
            },
        ),
    ]
}

fn several_outputs() -> Vec<Problem> {
    vec![
        Problem::new(
            "two_outputs_with_a_shared_subexpression",
            &[
                Real("a", -2.0, 2.0),
                Real("b", -2.0, 2.0),
                Real("c", -1.0, 1.0),
            ],
            "t0 = a * b + 7/10 * c\ny1 = pow(t0, 2)\ny2 = 3 * t0 - 1",
            |v| {
                let shared = v[0] * v[1] + 0.7 * v[2];
                vec![shared * shared, 3.0 * shared - 1.0]
            },
        )
        .outputs(&["y1", "y2"])
        .rows(200),
        Problem::new(
            "outputs_with_nothing_in_common",
            &ABC,
            "y1 = 2a - 1\ny2 = b * c",
            |v| vec![2.0 * v[0] - 1.0, v[1] * v[2]],
        )
        .outputs(&["y1", "y2"]),
        Problem::new(
            "cylinder",
            &[Real("r", 0.5, 3.0), Real("h", 0.5, 5.0)],
            "t0 = 3141592654/1000000000 * r\nside = 2 * t0 * h\nvolume = t0 * r * h\nbase = t0 * r",
            |v| {
                let area = PI * v[0] * v[0];
                vec![TAU * v[0] * v[1], area * v[1], area]
            },
        )
        .outputs(&["side", "volume", "base"]),
        Problem::new(
            "three_outputs_with_a_shared_condition",
            &ABC,
            "t0 = |a - 1/2| * b + c\ny1 = pow(t0, 2)\ny2 = t0 * a + 1\ny3 = 3 * t0",
            |v| {
                let shared = (v[0] - 0.5).abs() * v[1] + v[2];
                vec![shared * shared, shared * v[0] + 1.0, 3.0 * shared]
            },
        )
        .outputs(&["y1", "y2", "y3"]),
        // No output is the shared subexpression.
        Problem::new(
            "root_and_ratio_of_a_shared_sum",
            &[
                Real("a", 0.2, 2.0),
                Real("b", 0.2, 2.0),
                Real("c", 0.2, 2.0),
            ],
            "t0 = a * b + pow(c, 2)\ny1 = root(t0, 2)\ny2 = t0 / (a + 1)",
            |v| {
                let shared = v[0] * v[1] + v[2] * v[2];
                vec![shared.sqrt(), shared / (v[0] + 1.0)]
            },
        )
        .outputs(&["y1", "y2"]),
        Problem::new(
            "product_and_square_of_a_shared_limit",
            &ABC,
            "t0 = max(a, b) + c\ny1 = t0 * a\ny2 = pow(t0, 2) - b",
            |v| {
                let shared = v[0].max(v[1]) + v[2];
                vec![shared * v[0], shared * shared - v[1]]
            },
        )
        .outputs(&["y1", "y2"]),
        Problem::new(
            "ratio_plus_a_product_with_a_difference",
            &FIVE,
            "y = b * c / (a + 1) + |d - e| * e",
            |v| vec![v[1] * v[2] / (v[0] + 1.0) + (v[3] - v[4]).abs() * v[4]],
        )
        .rows(300),
        Problem::new(
            "limit_plus_ratio_of_other_columns",
            &FIVE,
            "y = max(a * b, 1/2) + c * d / (e + 1)",
            |v| vec![(v[0] * v[1]).max(0.5) + v[2] * v[3] / (v[4] + 1.0)],
        )
        .rows(300),
    ]
}

fn difficult_data() -> Vec<Problem> {
    vec![
        // The output has a standard deviation of about 2.6. The noise has a
        // standard deviation of 0.026, which is 1% of it, so the best loss
        // is about 1e-4.
        Problem::new("noisy_quadratic", &AB, "y = 2a - pow(b, 2)", |v| {
            vec![2.0 * v[0] - v[1] * v[1]]
        })
        .rows(400)
        .noise(0.026, 1e-3),
        // The noise is about 10% of the output, so the best loss is about
        // 0.01.
        Problem::new("very_noisy_line", &AB, "y = 2a + 1", |v| {
            vec![2.0 * v[0] + 1.0]
        })
        .rows(400)
        .noise(0.23, 0.015),
        Problem::new(
            "noisy_step",
            &[Real("x", -3.0, 3.0)],
            "y = {-1 if x < 1/2; otherwise 2}",
            |v| vec![if v[0] < 0.5 { -1.0 } else { 2.0 }],
        )
        .rows(200)
        .noise(0.05, 5e-3),
        Problem::new("constant_output", &AB, "y = 21/5", |_| vec![4.2]).rows(30),
        Problem::new(
            "columns_with_no_effect",
            &[
                Real("a", -2.0, 2.0),
                Real("b", -2.0, 2.0),
                Real("c", -2.0, 2.0),
                Real("d", -2.0, 2.0),
                Real("f", -2.0, 2.0),
                Real("g", -2.0, 2.0),
                Real("h", -2.0, 2.0),
                Real("k", -2.0, 2.0),
            ],
            "y = a * k + 2d",
            |v| vec![v[0] * v[7] + 2.0 * v[3]],
        ),
        Problem::new(
            "many_columns",
            &["a", "b", "c", "d", "f", "g", "h", "k", "m", "n"].map(|name| Real(name, -2.0, 2.0)),
            "y = 4a + 5b - 3c + 4d - 5f + 6g - 7h + 8k - 9m + 5n + 3 * a * b",
            |v| {
                let scales = [4.0, 5.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0, 5.0];
                let sum: f64 = scales.iter().zip(v).map(|(scale, x)| scale * x).sum();
                vec![sum + 3.0 * v[0] * v[1]]
            },
        ),
        // Each term decreases the loss by more than the penalty for its
        // nodes, so the best model has every term.
        Problem::new(
            "very_many_columns",
            &[
                "a", "b", "c", "d", "f", "g", "h", "k", "m", "n", "p", "q", "r", "s", "u", "v",
            ]
            .map(|name| Real(name, -2.0, 2.0)),
            "y = 4a + 5b - 3c + 4d - 5f + 6g - 7h + 8k - 9m + 5n + 4p - 3q + 5r - 6s + 7u - 8v \
             + 3 * a * b",
            |v| {
                let scales = [
                    4.0, 5.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0, -9.0, 5.0, 4.0, -3.0, 5.0, -6.0,
                    7.0, -8.0,
                ];
                let sum: f64 = scales.iter().zip(v).map(|(scale, x)| scale * x).sum();
                vec![sum + 3.0 * v[0] * v[1]]
            },
        ),
        Problem::new("few_rows", &AB, "y = a * b + 1", |v| {
            vec![v[0] * v[1] + 1.0]
        })
        .rows(8),
        Problem::new(
            "large_values",
            &[Real("x", 1e5, 1e6), Real("z", 1e3, 1e4)],
            "y = x * z + 5000 * x",
            |v| vec![v[0] * v[1] + 5e3 * v[0]],
        ),
        Problem::new(
            "small_values",
            &[Real("x", 1e-6, 1e-5), Real("z", 1e-3, 1e-2)],
            "y = 3 * x / z",
            |v| vec![3.0 * v[0] / v[1]],
        ),
        Problem::new(
            "large_offset",
            &[Real("x", 0.0, 1.0)],
            "y = pow(x, 2) + 100000",
            |v| vec![v[0] * v[0] + 1e5],
        ),
        Problem::new(
            "inputs_far_from_zero",
            &[Real("year", 1990.0, 2020.0)],
            "y = 1/2 * pow(year - 2005, 2) + 3",
            |v| vec![0.5 * (v[0] - 2005.0).powi(2) + 3.0],
        ),
    ]
}

/// The targets are not lower than the penalty for about 5 nodes. The
/// objective does not prefer a model with more nodes and a loss far below
/// that.
fn approximations() -> Vec<Problem> {
    vec![
        Problem::approximate("exponential", &[Real("x", -1.0, 2.0)], 1e-3, |v| {
            vec![v[0].exp()]
        }),
        Problem::approximate("bell_curve", &[Real("x", -3.0, 3.0)], 5e-3, |v| {
            vec![(-v[0] * v[0]).exp()]
        }),
        Problem::approximate("logarithm", &[Real("x", 0.2, 10.0)], 5e-3, |v| {
            vec![v[0].ln()]
        }),
        Problem::approximate("damped_wave", &[Real("x", 0.0, 6.0)], 1e-2, |v| {
            vec![(-0.5 * v[0]).exp() * (2.0 * v[0]).cos()]
        }),
    ]
}

/// The atom types of the force field problems.
const ATOMS: &[&str] = &["H", "C", "O"];

/// The input columns of the force field problems: the coordinates in
/// angstroms of two atoms and the type of each atom. Both atoms are in the
/// same box, so the direction from one atom to the other is random.
/// [`in_shell`] selects the rows.
const PAIR: [Column; 8] = [
    Real("x1", 0.0, 6.0),
    Real("y1", 0.0, 6.0),
    Real("z1", 0.0, 6.0),
    Real("x2", 0.0, 6.0),
    Real("y2", 0.0, 6.0),
    Real("z2", 0.0, 6.0),
    Category("type1", ATOMS),
    Category("type2", ATOMS),
];

/// The Lennard-Jones radius sigma of each atom type in angstroms, in the
/// order of [`ATOMS`].
const SIGMA: [f64; 3] = [2.5, 3.5, 3.0];

/// The square root of the Lennard-Jones well depth epsilon of each atom
/// type, in kcal/mol, in the order of [`ATOMS`]. The values are near the
/// values of the OPLS force field.
const ROOT_EPSILON: [f64; 3] = [0.17, 0.26, 0.41];

/// The partial charge of each atom type in units of the elementary charge,
/// in the order of [`ATOMS`].
const CHARGE: [f64; 3] = [0.4, -0.2, -0.6];

/// The Coulomb constant in kcal angstrom / (mol e^2).
const COULOMB: f64 = 332.06;

/// Returns the square of the distance between the two atoms of a row of
/// [`PAIR`].
fn squared_distance(v: &[f64]) -> f64 {
    v[..3]
        .iter()
        .zip(&v[3..6])
        .map(|(a, b)| (b - a).powi(2))
        .sum()
}

/// The smallest and the largest distance between the two atoms of a row.
/// The smallest distance is not much below the radius of a pair, so the
/// repulsion does not make outliers. A cutoff limits the largest distance,
/// as in a simulation.
const SHELL: (f64, f64) = (3.1, 7.0);

/// Returns true if the distance between the two atoms of a row of [`PAIR`]
/// is in [`SHELL`].
fn in_shell(v: &[f64]) -> bool {
    (SHELL.0 * SHELL.0..=SHELL.1 * SHELL.1).contains(&squared_distance(v))
}

/// The input columns of the force field problems that get the distance:
/// the distance `r` in angstroms between two atoms in [`SHELL`], and the
/// type of each atom.
const DISTANCE: [Column; 3] = [
    Real("r", SHELL.0, SHELL.1),
    Category("type1", ATOMS),
    Category("type2", ATOMS),
];

/// Returns the row of [`PAIR`] for a row of [`DISTANCE`]: the first atom at
/// the origin and the second atom on the x axis.
fn on_axis(v: &[f64]) -> [f64; 8] {
    [0.0, 0.0, 0.0, v[0], 0.0, 0.0, v[1], v[2]]
}

/// Returns the types of the two atoms of a row of [`PAIR`].
fn types(v: &[f64]) -> (usize, usize) {
    (v[6] as usize, v[7] as usize)
}

/// Returns the Lennard-Jones energy of a row of [`PAIR`]. The parameters
/// of a pair come from the Lorentz-Berthelot rules: sigma is the mean of
/// the two radii, and epsilon is the geometric mean of the two depths.
fn lennard_jones(v: &[f64]) -> f64 {
    let (i, j) = types(v);
    let sigma = (SIGMA[i] + SIGMA[j]) / 2.0;
    let epsilon = ROOT_EPSILON[i] * ROOT_EPSILON[j];
    let ratio = sigma * sigma / squared_distance(v);
    4.0 * epsilon * (ratio.powi(6) - ratio.powi(3))
}

/// Returns the Coulomb energy of a row of [`PAIR`].
fn coulomb(v: &[f64]) -> f64 {
    let (i, j) = types(v);
    COULOMB * CHARGE[i] * CHARGE[j] / squared_distance(v).sqrt()
}

/// The pair energy terms of a classical molecular dynamics force field.
/// The problems that end with `_of_distance` get the distance as an input
/// column, so the search does not have to find it from the coordinates.
/// The trunk expression `t0` of each true model is the square of the
/// distance. A trunk expression cannot use a different trunk expression,
/// so the ratio of the squared radius to `t0` occurs twice.
fn forcefields() -> Vec<Problem> {
    vec![
        Problem::new(
            "coulomb_pair",
            &PAIR,
            "t0 = pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2)\n\
             y = type1[H: 132.824, C: -66.412, O: -199.236] \
             * type2[H: 0.4, C: -0.2, O: -0.6] / root(t0, 2)",
            |v| vec![coulomb(v)],
        )
        .rows(300)
        .accept(in_shell),
        Problem::new(
            "lennard_jones_pair",
            &PAIR,
            "t0 = pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2)\n\
             y = type1[H: 0.68, C: 1.04, O: 1.64] * type2[H: 0.17, C: 0.26, O: 0.41] \
             * (pow(pow(type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5], 2) / t0, 6) \
             - pow(pow(type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5], 2) / t0, 3))",
            |v| vec![lennard_jones(v)],
        )
        .rows(300)
        .accept(in_shell),
        Problem::new(
            "pair_forcefield",
            &PAIR,
            "t0 = pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2)\n\
             y = type1[H: 0.68, C: 1.04, O: 1.64] * type2[H: 0.17, C: 0.26, O: 0.41] \
             * (pow(pow(type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5], 2) / t0, 6) \
             - pow(pow(type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5], 2) / t0, 3)) \
             + type1[H: 132.824, C: -66.412, O: -199.236] \
             * type2[H: 0.4, C: -0.2, O: -0.6] / root(t0, 2)",
            |v| vec![lennard_jones(v) + coulomb(v)],
        )
        .rows(300)
        .accept(in_shell),
        Problem::new(
            "coulomb_of_distance",
            &DISTANCE,
            "y = type1[H: 132.824, C: -66.412, O: -199.236] * type2[H: 0.4, C: -0.2, O: -0.6] / r",
            |v| vec![coulomb(&on_axis(v))],
        )
        .rows(300),
        Problem::new(
            "lennard_jones_of_distance",
            &DISTANCE,
            "y = type1[H: 0.68, C: 1.04, O: 1.64] * type2[H: 0.17, C: 0.26, O: 0.41] \
             * (pow((type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5]) / r, 12) \
             - pow((type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5]) / r, 6))",
            |v| vec![lennard_jones(&on_axis(v))],
        )
        .rows(300),
        Problem::new(
            "pair_forcefield_of_distance",
            &DISTANCE,
            "y = type1[H: 0.68, C: 1.04, O: 1.64] * type2[H: 0.17, C: 0.26, O: 0.41] \
             * (pow((type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5]) / r, 12) \
             - pow((type1[H: 1.25, C: 1.75, O: 1.5] + type2[H: 1.25, C: 1.75, O: 1.5]) / r, 6)) \
             + type1[H: 132.824, C: -66.412, O: -199.236] * type2[H: 0.4, C: -0.2, O: -0.6] / r",
            |v| vec![lennard_jones(&on_axis(v)) + coulomb(&on_axis(v))],
        )
        .rows(300),
    ]
}

/// The coordinates of two points in `[0, 6)`, then the columns `m1` and `m2`
/// in `[1, 5)`.
const BODIES: [Column; 8] = [
    Real("x1", 0.0, 6.0),
    Real("y1", 0.0, 6.0),
    Real("z1", 0.0, 6.0),
    Real("x2", 0.0, 6.0),
    Real("y2", 0.0, 6.0),
    Real("z2", 0.0, 6.0),
    Real("m1", 1.0, 5.0),
    Real("m2", 1.0, 5.0),
];

/// The coordinates of two atoms of a bond in `[0, 1.5)`.
const BOND: [Column; 6] = [
    Real("x1", 0.0, 1.5),
    Real("y1", 0.0, 1.5),
    Real("z1", 0.0, 1.5),
    Real("x2", 0.0, 1.5),
    Real("y2", 0.0, 1.5),
    Real("z2", 0.0, 1.5),
];

/// The columns `m` in `[1, 10)` and the components `vx`, `vy` and `vz` of a
/// velocity in `[-3, 3)`.
const VELOCITY: [Column; 4] = [
    Real("m", 1.0, 10.0),
    Real("vx", -3.0, 3.0),
    Real("vy", -3.0, 3.0),
    Real("vz", -3.0, 3.0),
];

/// Returns true if the distance between the two points of a row of
/// [`BODIES`] is between 2 and 6. A small distance makes outliers.
fn bodies_apart(v: &[f64]) -> bool {
    (4.0..=36.0).contains(&squared_distance(v))
}

/// Returns true if the distance between the two atoms of a row of [`BOND`]
/// is between 0.9 and 1.6, near the length of the bond.
fn bond_length(v: &[f64]) -> bool {
    (0.81..=2.56).contains(&squared_distance(v))
}

/// Returns true if neither vector of a row of `ax, ay, bx, by` is near zero,
/// so that the angle has a value.
fn vectors_not_small(v: &[f64]) -> bool {
    v[0].hypot(v[1]) > 0.3 && v[2].hypot(v[3]) > 0.3
}

/// Problems from physics, engineering, biochemistry and finance.
fn applications() -> Vec<Problem> {
    vec![
        Problem::new(
            "gravity_from_coordinates",
            &BODIES,
            "y = 6674/1000 * m1 * m2 / (pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2))",
            |v| vec![6.674 * v[6] * v[7] / squared_distance(v)],
        )
        .rows(300)
        .accept(bodies_apart),
        Problem::new(
            "harmonic_bond",
            &BOND,
            "y = 300 * pow(root(pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2), 2) - 6/5, 2)",
            |v| vec![300.0 * (squared_distance(v).sqrt() - 1.2).powi(2)],
        )
        .rows(300)
        .accept(bond_length),
        Problem::new(
            "kinetic_energy_from_velocity",
            &VELOCITY,
            "y = 1/2 * m * (pow(vx, 2) + pow(vy, 2) + pow(vz, 2))",
            |v| vec![0.5 * v[0] * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3])],
        ),
        Problem::new(
            "speed_from_velocity",
            &VELOCITY,
            "y = root(pow(vx, 2) + pow(vy, 2) + pow(vz, 2), 2)",
            |v| vec![(v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt()],
        ),
        Problem::new(
            "cosine_of_angle",
            &[
                Real("ax", -2.0, 2.0),
                Real("ay", -2.0, 2.0),
                Real("bx", -2.0, 2.0),
                Real("by", -2.0, 2.0),
            ],
            "y = (ax * bx + ay * by) / (root(pow(ax, 2) + pow(ay, 2), 2) * root(pow(bx, 2) + pow(by, 2), 2))",
            |v| vec![(v[0] * v[2] + v[1] * v[3]) / (v[0].hypot(v[1]) * v[2].hypot(v[3]))],
        )
        .rows(200)
        .accept(vectors_not_small),
        // A contribution with a floor at 40 and a rate of 0.1 above 100. A
        // polynomial does not fit the sharp changes of the rate. With
        // smooth changes, a parabola has a better score than the true
        // model.
        Problem::new(
            "contribution_with_floor_and_cap",
            &[Real("income", 0.0, 200.0)],
            "y = 1/2 * max(income - 40, 0) - 2/5 * max(income - 100, 0)",
            |v| vec![0.5 * (v[0] - 40.0).max(0.0) - 0.4 * (v[0] - 100.0).max(0.0)],
        )
        .rows(200),
        Problem::new(
            "thin_lens",
            &[Real("u", 2.0, 10.0), Real("f", 0.5, 1.5)],
            "y = u * f / (u - f)",
            |v| vec![v[0] * v[1] / (v[0] - v[1])],
        ),
        Problem::new(
            "competitive_inhibition",
            &[Real("s", 0.1, 10.0), Real("i", 0.0, 2.0)],
            "y = 10 * s / (2 * (1 + 2 * i) + s)",
            |v| vec![10.0 * v[0] / (2.0 * (1.0 + 2.0 * v[1]) + v[0])],
        )
        .rows(150),
        Problem::new(
            "doppler",
            &[
                Real("f", 200.0, 1000.0),
                Real("vo", -30.0, 30.0),
                Real("vs", -30.0, 30.0),
            ],
            "y = f * (343 + vo) / (343 - vs)",
            |v| vec![v[0] * (343.0 + v[1]) / (343.0 - v[2])],
        ),
        Problem::new(
            "drag_force",
            &[
                Real("v", 1.0, 30.0),
                Real("area", 0.1, 2.0),
                Category("shape", &["Sphere", "Cube", "Streamlined"]),
            ],
            "y = 49/80 * pow(v, 2) * area * shape[Sphere: 47/100, Cube: 21/20, Streamlined: 1/25]",
            |v| vec![0.6125 * v[0] * v[0] * v[1] * [0.47, 1.05, 0.04][v[2] as usize]],
        )
        .rows(150),
    ]
}

/// Problems that the search did not recover at the time of the scan of the
/// shapes (see `PLAN.md`).
fn known_failures() -> Vec<Problem> {
    let positive = [
        Real("a", -2.0, 2.0),
        Real("b", 0.2, 2.0),
        Real("c", 0.2, 2.0),
    ];
    vec![
        Problem::new(
            "ratio_with_a_root_in_the_divisor",
            &positive,
            "y = a / (1 + root(b * c, 2))",
            |v| vec![v[0] / (1.0 + (v[1] * v[2]).sqrt())],
        ),
        Problem::new(
            "two_outputs_with_a_shared_ratio",
            &positive,
            "t0 = a / (b + c)\ny1 = pow(t0, 2) - b\ny2 = t0 * c + a",
            |v| {
                let shared = v[0] / (v[1] + v[2]);
                vec![shared * shared - v[1], shared * v[2] + v[0]]
            },
        )
        .outputs(&["y1", "y2"]),
    ]
}

/// Power laws with an exponent that is not an integer. The fit does not
/// change an exponent, so only the edits and the snap of a constant can
/// find it. The true models use `root(pow(x, p), q)` for `x` to the power
/// `p / q`, because the exact evaluator accepts only integer exponents.
fn exponents() -> Vec<Problem> {
    vec![
        Problem::new(
            "orbital_period",
            &[Real("a", 0.3, 5.0)],
            "y = root(pow(a, 3), 2)",
            |v| vec![v[0].powf(1.5)],
        ),
        Problem::new(
            "power_of_two_fifths",
            &[Real("x", 0.5, 3.0)],
            "y = root(pow(x, 12), 5)",
            |v| vec![v[0].powf(2.4)],
        ),
        Problem::new(
            "production_function",
            &[Real("k", 1.0, 10.0), Real("l", 1.0, 10.0)],
            "y = 2 * root(k, 3) * root(pow(l, 2), 3)",
            |v| vec![2.0 * v[0].cbrt() * v[1].powf(2.0 / 3.0)],
        ),
        Problem::new(
            "power_plus_variable",
            &[Real("x", 0.5, 8.0), Real("z", -2.0, 2.0)],
            "y = root(pow(x, 2), 3) * z + 1",
            |v| vec![v[0].powf(2.0 / 3.0) * v[1] + 1.0],
        ),
    ]
}

/// The columns of the ladder of products. The names skip `e`, `i`, `j`
/// and `l`.
const PAIRS: [Column; 9] = [
    Real("a", -2.0, 2.0),
    Real("b", -2.0, 2.0),
    Real("c", -2.0, 2.0),
    Real("d", -2.0, 2.0),
    Real("f", -2.0, 2.0),
    Real("g", -2.0, 2.0),
    Real("h", -2.0, 2.0),
    Real("k", -2.0, 2.0),
    Real("m", -2.0, 2.0),
];

/// Returns the sum of the products of the adjacent columns: `v[0] * v[1] +
/// v[1] * v[2] + ...`. Each term shares a column with the next term, so the
/// search cannot fit the terms one at a time.
fn sum_of_chain(v: &[f64]) -> f64 {
    v.windows(2).map(|pair| pair[0] * pair[1]).sum()
}

/// Returns the polynomial in `x` that has the value 0 at each of `roots`
/// and the coefficient 1 for the largest power. The roots of the ladder of
/// polynomials are spread evenly over the range of `x`, so a polynomial of
/// a lower degree is not a good approximation.
fn product_of_roots(x: f64, roots: &[f64]) -> f64 {
    roots.iter().map(|root| x - root).product()
}

/// Returns a zigzag in `x` with `pieces` pieces of width 10. The value goes
/// up from 0 to 10 in the first piece, down to 0 in the next piece, and so
/// on.
fn zigzag(x: f64, pieces: usize) -> f64 {
    // The cast truncates a value in `[0, 10 * pieces)`, which is the piece.
    let piece = ((x / 10.0) as usize).min(pieces - 1);
    let start = 10.0 * piece as f64;
    if piece.is_multiple_of(2) {
        x - start
    } else {
        start + 10.0 - x
    }
}

/// Returns the continued fraction `v[0] / (1 + v[1] / (1 + ...))`.
fn continued_fraction(v: &[f64]) -> f64 {
    v.iter()
        .rev()
        .copied()
        .reduce(|rest, value| value / (1.0 + rest))
        .expect("the row has a column")
}

/// Families of problems of the same form and an increasing size. The
/// largest size that the search recovers measures its power better than
/// one problem that it recovers or does not recover.
fn ladders() -> Vec<Problem> {
    let x = [Real("x", -2.0, 2.0)];
    let positive = ["a", "b", "c", "d"].map(|name| Real(name, 0.3, 2.0));
    vec![
        Problem::new(
            "chain_of_4_products",
            &PAIRS[..5],
            "y = a * b + b * c + c * d + d * f",
            |v| vec![sum_of_chain(v)],
        )
        .rows(200),
        Problem::new(
            "chain_of_5_products",
            &PAIRS[..6],
            "y = a * b + b * c + c * d + d * f + f * g",
            |v| vec![sum_of_chain(v)],
        )
        .rows(250),
        Problem::new(
            "chain_of_6_products",
            &PAIRS[..7],
            "y = a * b + b * c + c * d + d * f + f * g + g * h",
            |v| vec![sum_of_chain(v)],
        )
        .rows(300),
        Problem::new(
            "chain_of_8_products",
            &PAIRS,
            "y = a * b + b * c + c * d + d * f + f * g + g * h + h * k + k * m",
            |v| vec![sum_of_chain(v)],
        )
        .rows(400),
        Problem::new(
            "polynomial_of_degree_5",
            &x,
            "y = (x + 9/5) * (x + 9/10) * x * (x - 9/10) * (x - 9/5)",
            |v| vec![product_of_roots(v[0], &[-1.8, -0.9, 0.0, 0.9, 1.8])],
        )
        .rows(125),
        Problem::new(
            "polynomial_of_degree_6",
            &x,
            "y = (x + 9/5) * (x + 27/25) * (x + 9/25) * (x - 9/25) * (x - 27/25) * (x - 9/5)",
            |v| {
                vec![product_of_roots(
                    v[0],
                    &[-1.8, -1.08, -0.36, 0.36, 1.08, 1.8],
                )]
            },
        )
        .rows(150),
        Problem::new(
            "polynomial_of_degree_7",
            &x,
            "y = (x + 9/5) * (x + 6/5) * (x + 3/5) * x * (x - 3/5) * (x - 6/5) * (x - 9/5)",
            |v| {
                vec![product_of_roots(
                    v[0],
                    &[-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8],
                )]
            },
        )
        .rows(175),
        Problem::new(
            "zigzag_of_2_pieces",
            &[Real("x", 0.0, 20.0)],
            "y = {x if x < 10; otherwise 20 - x}",
            |v| vec![zigzag(v[0], 2)],
        ),
        Problem::new(
            "zigzag_of_3_pieces",
            &[Real("x", 0.0, 30.0)],
            "y = {x if x < 10; 20 - x if x < 20; otherwise x - 20}",
            |v| vec![zigzag(v[0], 3)],
        )
        .rows(150),
        Problem::new(
            "zigzag_of_4_pieces",
            &[Real("x", 0.0, 40.0)],
            "y = {x if x < 10; 20 - x if x < 20; x - 20 if x < 30; otherwise 40 - x}",
            |v| vec![zigzag(v[0], 4)],
        )
        .rows(200),
        Problem::new(
            "zigzag_of_5_pieces",
            &[Real("x", 0.0, 50.0)],
            "y = {x if x < 10; 20 - x if x < 20; x - 20 if x < 30; 40 - x if x < 40; \
             otherwise x - 40}",
            |v| vec![zigzag(v[0], 5)],
        )
        .rows(250),
        Problem::new(
            "continued_fraction_of_depth_1",
            &positive[..2],
            "y = a / (1 + b)",
            |v| vec![continued_fraction(v)],
        ),
        Problem::new(
            "continued_fraction_of_depth_2",
            &positive[..3],
            "y = a / (1 + b / (1 + c))",
            |v| vec![continued_fraction(v)],
        ),
        Problem::new(
            "continued_fraction_of_depth_3",
            &positive,
            "y = a / (1 + b / (1 + c / (1 + d)))",
            |v| vec![continued_fraction(v)],
        )
        .rows(150),
    ]
}

/// The input columns `a`, `b` and `c` in `[0.2, 2)`.
const POSITIVE: [Column; 3] = [
    Real("a", 0.2, 2.0),
    Real("b", 0.2, 2.0),
    Real("c", 0.2, 2.0),
];

/// Problems with a shape inside a different shape: a power of a sum, a root
/// inside a ratio and a ratio inside a power.
fn nested_shapes() -> Vec<Problem> {
    vec![
        Problem::new(
            "power_of_a_sum",
            &POSITIVE[..2],
            "y = root(pow(a + 2b, 3), 4)",
            |v| vec![(v[0] + 2.0 * v[1]).powf(0.75)],
        ),
        Problem::new(
            "root_in_a_ratio",
            &[
                Real("a", -2.0, 2.0),
                Real("b", -2.0, 2.0),
                Real("c", 0.2, 2.0),
            ],
            "y = a / root(pow(b, 2) + c, 2)",
            |v| vec![v[0] / (v[1] * v[1] + v[2]).sqrt()],
        ),
        Problem::new(
            "power_of_a_ratio",
            &POSITIVE[..2],
            "y = root(pow(a / (1 + b), 3), 2)",
            |v| vec![(v[0] / (1.0 + v[1])).powf(1.5)],
        ),
        Problem::new(
            "ratio_of_roots",
            &[Real("a", 0.2, 4.0), Real("b", 0.2, 4.0)],
            "y = root(a, 2) / (1 + root(b, 3))",
            |v| vec![v[0].sqrt() / (1.0 + v[1].cbrt())],
        ),
        Problem::new(
            "root_of_a_ratio_plus_a_column",
            &POSITIVE,
            "y = root((a + b) / (c + 1), 2) + c",
            |v| vec![((v[0] + v[1]) / (v[2] + 1.0)).sqrt() + v[2]],
        ),
    ]
}

/// Problems with two different shapes in one formula. The search finds each
/// shape alone.
fn mixed_shapes() -> Vec<Problem> {
    vec![
        Problem::new(
            "root_plus_ratio",
            &POSITIVE,
            "y = root(a * b, 2) + a / (b + c)",
            |v| vec![(v[0] * v[1]).sqrt() + v[0] / (v[1] + v[2])],
        ),
        Problem::new(
            "root_times_ratio",
            &POSITIVE,
            "y = (1 + root(a, 2)) * b / (1 + c)",
            |v| vec![(1.0 + v[0].sqrt()) * v[1] / (1.0 + v[2])],
        ),
        Problem::new(
            "limit_of_a_root",
            &[
                Real("a", 0.2, 4.0),
                Real("b", 0.0, 2.0),
                Real("c", -2.0, 2.0),
            ],
            "y = max(root(a, 2) - b, 0) * c",
            |v| vec![(v[0].sqrt() - v[1]).max(0.0) * v[2]],
        )
        .rows(150),
        Problem::new(
            "power_plus_a_hinge",
            &[Real("a", 0.2, 3.0), Real("b", 0.0, 3.0)],
            "y = root(pow(a, 3), 2) + 2 * max(b - 1, 0)",
            |v| vec![v[0].powf(1.5) + 2.0 * (v[1] - 1.0).max(0.0)],
        ),
    ]
}

/// Problems with a condition on a derived quantity, a different shape in
/// each branch, or a threshold for each variant of a category.
fn structured_conditions() -> Vec<Problem> {
    vec![
        Problem::new(
            "condition_on_a_ratio",
            &[Real("a", 0.2, 3.0), Real("b", 0.2, 3.0)],
            "y = {a + b if a / b < 1; otherwise a * b}",
            |v| {
                vec![if v[0] / v[1] < 1.0 {
                    v[0] + v[1]
                } else {
                    v[0] * v[1]
                }]
            },
        )
        .rows(150),
        Problem::new(
            "different_shape_in_each_branch",
            &[Real("a", 0.2, 3.0), Real("b", -2.0, 2.0)],
            "y = {root(a, 2) * b if a < 1; otherwise b / a}",
            |v| {
                vec![if v[0] < 1.0 {
                    v[0].sqrt() * v[1]
                } else {
                    v[1] / v[0]
                }]
            },
        )
        .rows(150),
        Problem::new(
            "threshold_for_each_category",
            &[
                Real("x", 0.0, 4.0),
                Category("grade", &["Low", "Mid", "High"]),
            ],
            "y = {x if x < grade[Low: 1, Mid: 2, High: 3]; \
             otherwise 2x - grade[Low: 1, Mid: 2, High: 3]}",
            |v| {
                let threshold = [1.0, 2.0, 3.0][v[1] as usize];
                vec![if v[0] < threshold {
                    v[0]
                } else {
                    2.0 * v[0] - threshold
                }]
            },
        )
        .rows(150),
    ]
}

/// Problems with a category inside a shape: a pair rule as in a force
/// field, without the large powers of the Lennard-Jones energy.
fn categories_with_structure() -> Vec<Problem> {
    vec![
        Problem::new(
            "soft_pair_potential",
            &DISTANCE,
            "y = pow((type1[H: 5/4, C: 7/4, O: 3/2] + type2[H: 5/4, C: 7/4, O: 3/2]) / r, 2) \
             - (type1[H: 5/4, C: 7/4, O: 3/2] + type2[H: 5/4, C: 7/4, O: 3/2]) / r",
            |v| {
                let (i, j) = (v[1] as usize, v[2] as usize);
                let ratio = (SIGMA[i] + SIGMA[j]) / 2.0 / v[0];
                vec![ratio * ratio - ratio]
            },
        )
        .rows(300),
        Problem::new(
            "category_scale_on_a_root",
            &[
                Real("a", 0.2, 3.0),
                Real("b", 0.2, 3.0),
                Category("kind", &["P", "Q", "R"]),
            ],
            "y = kind[P: 1, Q: 3, R: -2] * root(a, 2) + a / (b + 1)",
            |v| vec![[1.0, 3.0, -2.0][v[2] as usize] * v[0].sqrt() + v[0] / (v[1] + 1.0)],
        )
        .rows(150),
    ]
}

/// Problems with several outputs that share a subexpression that no output
/// is equal to.
fn hidden_trunks() -> Vec<Problem> {
    vec![
        Problem::new(
            "three_outputs_with_a_shared_root",
            &POSITIVE,
            "t0 = root(a * b + c, 2)\ny1 = t0 * a\ny2 = t0 + b\ny3 = c / (t0 + 1)",
            |v| {
                let shared = (v[0] * v[1] + v[2]).sqrt();
                vec![shared * v[0], shared + v[1], v[2] / (shared + 1.0)]
            },
        )
        .outputs(&["y1", "y2", "y3"]),
        Problem::new(
            "two_outputs_with_a_shared_nested_ratio",
            &POSITIVE,
            "t0 = a / (1 + b * c)\ny1 = pow(t0, 2) + c\ny2 = t0 - a",
            |v| {
                let shared = v[0] / (1.0 + v[1] * v[2]);
                vec![shared * shared + v[2], shared - v[0]]
            },
        )
        .outputs(&["y1", "y2"]),
        // The best model has 5 trunk expressions, and 2 outputs use each
        // of them. A model with no trunk can have the same loss and more
        // nodes, so the gap of the score shows how many parts the search
        // shares.
        Problem::new(
            "ten_outputs_with_five_shared_parts",
            &NESTED[..4],
            "t0 = a / (1 + b)\nt1 = root(b + c, 2)\nt2 = d / (a + c)\nt3 = root(a * d, 2)\n\
             t4 = b / (1 + c * d)\ny1 = t0 * c\ny2 = t0 + d\ny3 = t1 * a\ny4 = t1 + d\n\
             y5 = t2 * b\ny6 = t2 + a\ny7 = t3 * c\ny8 = t3 + b\ny9 = t4 * a\ny10 = t4 + c",
            |v| {
                let (a, b, c, d) = (v[0], v[1], v[2], v[3]);
                let t = [
                    a / (1.0 + b),
                    (b + c).sqrt(),
                    d / (a + c),
                    (a * d).sqrt(),
                    b / (1.0 + c * d),
                ];
                vec![
                    t[0] * c,
                    t[0] + d,
                    t[1] * a,
                    t[1] + d,
                    t[2] * b,
                    t[2] + a,
                    t[3] * c,
                    t[3] + b,
                    t[4] * a,
                    t[4] + c,
                ]
            },
        )
        .outputs(&["y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8", "y9", "y10"])
        .rows(200),
    ]
}

/// Problems with the smallest, the largest or the middle value of several
/// expressions. The formulas have limits inside limits and no smooth part.
fn order_statistics() -> Vec<Problem> {
    vec![
        Problem::new(
            "median_of_three",
            &ABC,
            "y = max(min(a, b), min(max(a, b), c))",
            |v| vec![v[0].min(v[1]).max(v[0].max(v[1]).min(v[2]))],
        )
        .rows(200),
        Problem::new(
            "range_of_three",
            &ABC,
            "y = max(max(a, b), c) - min(min(a, b), c)",
            |v| vec![v[0].max(v[1]).max(v[2]) - v[0].min(v[1]).min(v[2])],
        )
        .rows(200),
        Problem::new(
            "sum_of_the_two_largest",
            &ABC,
            "y = a + b + c - min(min(a, b), c)",
            |v| vec![v[0] + v[1] + v[2] - v[0].min(v[1]).min(v[2])],
        )
        .rows(200),
        Problem::new(
            "overlap_of_two_intervals",
            &[
                Real("a", 0.0, 2.0),
                Real("u", 0.5, 2.0),
                Real("b", 0.0, 2.0),
                Real("w", 0.5, 2.0),
            ],
            "y = max(min(a + u, b + w) - max(a, b), 0)",
            |v| vec![((v[0] + v[1]).min(v[2] + v[3]) - v[0].max(v[2])).max(0.0)],
        )
        .rows(300),
        Problem::new(
            "distance_to_an_interval",
            &[
                Real("x", -3.0, 3.0),
                Real("l", -1.0, 0.0),
                Real("h", 0.5, 1.5),
            ],
            "y = max(max(l - x, x - h), 0)",
            |v| vec![(v[1] - v[0]).max(v[0] - v[2]).max(0.0)],
        )
        .rows(200),
        Problem::new(
            "cheapest_of_three_plans",
            &[Real("m", 0.0, 100.0), Real("d", 0.0, 10.0)],
            "y = min(min(10 + 1/2 * m + 2 * d, 25 + 1/10 * m + d), 45)",
            |v| {
                vec![
                    (10.0 + 0.5 * v[0] + 2.0 * v[1])
                        .min(25.0 + 0.1 * v[0] + v[1])
                        .min(45.0),
                ]
            },
        )
        .rows(300),
    ]
}

/// Problems with the formula of a small network of rectified linear units:
/// a sum of terms `max(l, 0)`, where `l` is a sum of columns, and one such
/// sum inside a second limit.
fn small_networks() -> Vec<Problem> {
    vec![
        Problem::new(
            "network_with_two_units",
            &AB,
            "y = 2 * max(a - b, 0) - max(a + b - 1, 0) + 1/2",
            |v| vec![2.0 * (v[0] - v[1]).max(0.0) - (v[0] + v[1] - 1.0).max(0.0) + 0.5],
        )
        .rows(200),
        Problem::new(
            "network_with_three_units",
            &ABC,
            "y = max(a + b, 0) - 2 * max(b - c + 1/2, 0) + max(c - a, 0)",
            |v| {
                vec![
                    (v[0] + v[1]).max(0.0) - 2.0 * (v[1] - v[2] + 0.5).max(0.0)
                        + (v[2] - v[0]).max(0.0),
                ]
            },
        )
        .rows(300),
        Problem::new(
            "network_with_two_layers",
            &AB,
            "y = max(2 * max(a, 0) - max(b + 1/2, 0), -1/2)",
            |v| vec![(2.0 * v[0].max(0.0) - (v[1] + 0.5).max(0.0)).max(-0.5)],
        )
        .rows(300),
    ]
}

/// Problems where each variant of a category has a different formula, and
/// not only a different constant.
fn formulas_for_each_variant() -> Vec<Problem> {
    let columns = [
        Real("a", 0.2, 3.0),
        Real("b", 0.2, 3.0),
        Category("kind", &["P", "Q", "R"]),
    ];
    vec![
        Problem::new(
            "operation_for_each_variant",
            &columns,
            "y = kind[P: a * b, Q: a + b, R: a / b]",
            |v| vec![[v[0] * v[1], v[0] + v[1], v[0] / v[1]][v[2] as usize]],
        )
        .rows(200),
        Problem::new(
            "shape_for_each_variant",
            &columns,
            "y = kind[P: root(a, 2), Q: 1 / (a + 1), R: max(a - 1, 0)] * b",
            |v| {
                let shape = [v[0].sqrt(), 1.0 / (v[0] + 1.0), (v[0] - 1.0).max(0.0)];
                vec![shape[v[2] as usize] * v[1]]
            },
        )
        .rows(200),
        Problem::new(
            "shape_and_scale_for_each_variant",
            &columns,
            "y = kind[P: a / (b + 1), Q: root(a * b, 2), R: min(a, b)] + kind[P: 1, Q: 2, R: 0] * a",
            |v| {
                let i = v[2] as usize;
                let shape = [v[0] / (v[1] + 1.0), (v[0] * v[1]).sqrt(), v[0].min(v[1])];
                vec![shape[i] + [1.0, 2.0, 0.0][i] * v[0]]
            },
        )
        .rows(250),
    ]
}

/// Problems with columns of whole numbers. A column has few different
/// values, so many expressions agree with the data.
fn counting() -> Vec<Problem> {
    vec![
        Problem::new(
            "interior_angle_of_a_polygon",
            &[Whole("n", 3, 14)],
            "y = 180 - 360 / n",
            |v| vec![180.0 - 360.0 / v[0]],
        ),
        Problem::new(
            "choices_of_three",
            &[Whole("n", 3, 20)],
            "y = 1/6 * n * (n - 1) * (n - 2)",
            |v| vec![v[0] * (v[0] - 1.0) * (v[0] - 2.0) / 6.0],
        ),
        Problem::new(
            "rectangles_in_a_grid",
            &[Whole("m", 1, 9), Whole("n", 1, 9)],
            "y = 1/4 * m * (m + 1) * n * (n + 1)",
            |v| vec![v[0] * (v[0] + 1.0) * v[1] * (v[1] + 1.0) / 4.0],
        )
        .rows(150),
        Problem::new(
            "mean_after_one_more_value",
            &[
                Whole("n", 1, 20),
                Real("m", -2.0, 2.0),
                Real("x", -5.0, 5.0),
            ],
            "y = (n * m + x) / (n + 1)",
            |v| vec![(v[0] * v[1] + v[2]) / (v[0] + 1.0)],
        )
        .rows(150),
    ]
}

/// Returns true if the determinant `a * d - b * c` of a row is not near 0.
fn determinant_not_small(v: &[f64]) -> bool {
    (v[0] * v[3] - v[1] * v[2]).abs() > 0.5
}

/// Problems from linear algebra: products of several columns with signs,
/// and ratios of such sums.
fn linear_algebra() -> Vec<Problem> {
    let matrix = [
        Real("a", -2.0, 2.0),
        Real("b", -2.0, 2.0),
        Real("c", -2.0, 2.0),
        Real("d", -2.0, 2.0),
        Real("e", -2.0, 2.0),
        Real("f", -2.0, 2.0),
        Real("g", -2.0, 2.0),
        Real("h", -2.0, 2.0),
        Real("k", -2.0, 2.0),
    ];
    vec![
        Problem::new(
            "inverse_of_a_matrix",
            &matrix[..4],
            "y = d / (a * d - b * c)",
            |v| vec![v[3] / (v[0] * v[3] - v[1] * v[2])],
        )
        .rows(200)
        .accept(determinant_not_small),
        Problem::new(
            "solution_of_two_equations",
            &matrix[..6],
            "y = (e * d - b * f) / (a * d - b * c)",
            |v| vec![(v[4] * v[3] - v[1] * v[5]) / (v[0] * v[3] - v[1] * v[2])],
        )
        .rows(300)
        .accept(determinant_not_small),
        Problem::new(
            "largest_eigenvalue",
            &matrix[..3],
            "y = (a + c) / 2 + root(pow(a - c, 2) / 4 + pow(b, 2), 2)",
            |v| vec![(v[0] + v[2]) / 2.0 + ((v[0] - v[2]).powi(2) / 4.0 + v[1] * v[1]).sqrt()],
        )
        .rows(200),
        Problem::new(
            "determinant_of_3_columns",
            &matrix,
            "y = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)",
            |v| {
                vec![
                    v[0] * (v[4] * v[8] - v[5] * v[7]) - v[1] * (v[3] * v[8] - v[5] * v[6])
                        + v[2] * (v[3] * v[7] - v[4] * v[6]),
                ]
            },
        )
        .rows(400),
    ]
}

/// Problems from statistics: ratios of sums of products, and roots of sums
/// of ratios.
fn statistics() -> Vec<Problem> {
    vec![
        Problem::new(
            "posterior_probability",
            &[
                Real("p", 0.05, 0.95),
                Real("s", 0.5, 1.0),
                Real("f", 0.5, 1.0),
            ],
            "y = p * s / (p * s + (1 - p) * (1 - f))",
            |v| vec![v[0] * v[1] / (v[0] * v[1] + (1.0 - v[0]) * (1.0 - v[2]))],
        )
        .rows(200),
        Problem::new(
            "score_from_three_counts",
            &[
                Real("t", 1.0, 50.0),
                Real("p", 1.0, 50.0),
                Real("n", 1.0, 50.0),
            ],
            "y = 2 * t / (2 * t + p + n)",
            |v| vec![2.0 * v[0] / (2.0 * v[0] + v[1] + v[2])],
        ),
        Problem::new(
            "harmonic_mean_of_three",
            &POSITIVE,
            "y = 3 / (1 / a + 1 / b + 1 / c)",
            |v| vec![3.0 / (1.0 / v[0] + 1.0 / v[1] + 1.0 / v[2])],
        ),
        Problem::new(
            "error_of_a_difference",
            &[
                Real("s", 0.5, 3.0),
                Real("n", 5.0, 50.0),
                Real("u", 0.5, 3.0),
                Real("m", 5.0, 50.0),
            ],
            "y = root(pow(s, 2) / n + pow(u, 2) / m, 2)",
            |v| vec![(v[0] * v[0] / v[1] + v[2] * v[2] / v[3]).sqrt()],
        )
        .rows(200),
        Problem::new(
            "mean_with_two_weights",
            &[
                Real("a", -2.0, 2.0),
                Real("w", 0.2, 3.0),
                Real("b", -2.0, 2.0),
                Real("u", 0.2, 3.0),
            ],
            "y = (w * a + u * b) / (w + u)",
            |v| vec![(v[1] * v[0] + v[3] * v[2]) / (v[1] + v[3])],
        )
        .rows(200),
    ]
}

/// The input columns `a`, `b`, `c` and `d` in `[0.2, 2)`, and the category
/// `kind`.
const NESTED: [Column; 5] = [
    Real("a", 0.2, 2.0),
    Real("b", 0.2, 2.0),
    Real("c", 0.2, 2.0),
    Real("d", 0.2, 2.0),
    Category("kind", &["P", "Q", "R"]),
];

/// Problems that put the formula of one problem of this file inside the
/// formula of a different one: a ratio of limits, a condition with a ratio
/// and a root in its branches, a category on a ratio of roots, and outputs
/// that share nested expressions.
fn compositions() -> Vec<Problem> {
    vec![
        Problem::new(
            "ratio_of_two_limits",
            &NESTED[..3],
            "y = min(a, 2 * b) / (1 + max(c, 1/2))",
            |v| vec![v[0].min(2.0 * v[1]) / (1.0 + v[2].max(0.5))],
        )
        .rows(200),
        Problem::new(
            "root_of_a_condition",
            &NESTED[..3],
            "y = root({a * b if a < 1; otherwise a + b} + c, 2)",
            |v| {
                let inner = if v[0] < 1.0 { v[0] * v[1] } else { v[0] + v[1] };
                vec![(inner + v[2]).sqrt()]
            },
        )
        .rows(200),
        Problem::new(
            "root_of_a_continued_fraction",
            &NESTED[..3],
            "y = root(a / (1 + b / (1 + c)), 2)",
            |v| vec![(v[0] / (1.0 + v[1] / (1.0 + v[2]))).sqrt()],
        ),
        Problem::new(
            "category_scale_on_a_ratio_of_roots",
            &[NESTED[0], NESTED[1], NESTED[4]],
            "y = kind[P: 1, Q: 3, R: -2] * root(a, 2) / (1 + root(b, 3))",
            |v| vec![[1.0, 3.0, -2.0][v[2] as usize] * v[0].sqrt() / (1.0 + v[1].cbrt())],
        )
        .rows(200),
        Problem::new(
            "lorentz_factor_of_a_sum_of_velocities",
            &[Real("u", 0.0, 0.9), Real("v", 0.0, 0.9)],
            "y = 1 / root(1 - pow((u + v) / (1 + u * v), 2), 2)",
            |v| {
                let sum = (v[0] + v[1]) / (1.0 + v[0] * v[1]);
                vec![1.0 / (1.0 - sum * sum).sqrt()]
            },
        )
        .rows(200),
        Problem::new(
            "condition_with_a_limited_ratio",
            &[Real("x", 0.2, 3.0), Real("z", 0.2, 3.0)],
            "y = {min(x / z, 2) + z if x < 3/2; otherwise x * z - 1}",
            |v| {
                vec![if v[0] < 1.5 {
                    (v[0] / v[1]).min(2.0) + v[1]
                } else {
                    v[0] * v[1] - 1.0
                }]
            },
        )
        .rows(250),
        Problem::new(
            "median_of_three_ratios",
            &NESTED[..3],
            "y = max(min(a / b, b / c), min(max(a / b, b / c), c / a))",
            |v| {
                let (p, q, r) = (v[0] / v[1], v[1] / v[2], v[2] / v[0]);
                vec![p.min(q).max(p.max(q).min(r))]
            },
        )
        .rows(300),
        Problem::new(
            "two_outputs_with_a_shared_root_of_a_ratio",
            &NESTED[..3],
            "t0 = root(a / (b + c), 2)\ny1 = t0 / (1 + t0)\ny2 = {t0 if a < 1; otherwise pow(t0, 2)} + b",
            |v| {
                let shared = (v[0] / (v[1] + v[2])).sqrt();
                let second = if v[0] < 1.0 { shared } else { shared * shared };
                vec![shared / (1.0 + shared), second + v[1]]
            },
        )
        .outputs(&["y1", "y2"])
        .rows(200),
        Problem::new(
            "two_outputs_with_two_shared_parts",
            &NESTED[..3],
            "t0 = a / (1 + b)\nt1 = root(b + c, 2)\ny1 = t0 * t1\ny2 = t1 / (1 + t0) + c",
            |v| {
                let first = v[0] / (1.0 + v[1]);
                let second = (v[1] + v[2]).sqrt();
                vec![first * second, second / (1.0 + first) + v[2]]
            },
        )
        .outputs(&["y1", "y2"])
        .rows(200),
    ]
}

/// Returns `min(root(a / (1 + b) + c, 2), d)`, the formula of depth 3 of
/// [`nesting_ladder`].
fn nested_limit(v: &[f64]) -> f64 {
    (v[0] / (1.0 + v[1]) + v[2]).sqrt().min(v[3])
}

/// The name of each problem that has a copy with noise, and the name of
/// the copy.
const NOISY_COPIES: [(&str, &str); 9] = [
    ("sawtooth_on_a_line", "noisy_sawtooth_on_a_line"),
    ("sawtooth_with_a_limit", "noisy_sawtooth_with_a_limit"),
    ("nesting_of_depth_1", "noisy_nesting_of_depth_1"),
    ("nesting_of_depth_2", "noisy_nesting_of_depth_2"),
    ("nesting_of_depth_3", "noisy_nesting_of_depth_3"),
    ("nesting_of_depth_4", "noisy_nesting_of_depth_4"),
    (
        "continued_fraction_of_depth_3",
        "noisy_continued_fraction_of_depth_3",
    ),
    (
        "solution_of_two_equations",
        "noisy_solution_of_two_equations",
    ),
    ("determinant_of_3_columns", "noisy_determinant_of_3_columns"),
];

/// Copies of nested problems and of problems that an exact shape recovers,
/// with noise of 1% of the standard deviation of the output. A model that
/// has an approximation in the place of an inner part has a loss of about
/// 1e-3, which is 10 times the loss of the true model.
fn noisy_copies() -> Vec<Problem> {
    [nesting_ladder(), ladders(), linear_algebra(), remainders()]
        .into_iter()
        .flatten()
        .filter_map(|problem| {
            let (_, name) = NOISY_COPIES
                .iter()
                .find(|(name, _)| *name == problem.name)?;
            Some(problem.with_relative_noise(name, 0.01))
        })
        .collect()
}

/// A ladder of the depth of the nesting. Each problem puts the formula of
/// the problem before it inside one more operation of a different kind: a
/// ratio, a root, a limit, a category, and a condition.
fn nesting_ladder() -> Vec<Problem> {
    vec![
        Problem::new("nesting_of_depth_1", &NESTED[..2], "y = a / (1 + b)", |v| {
            vec![v[0] / (1.0 + v[1])]
        }),
        Problem::new(
            "nesting_of_depth_2",
            &NESTED[..3],
            "y = root(a / (1 + b) + c, 2)",
            |v| vec![(v[0] / (1.0 + v[1]) + v[2]).sqrt()],
        ),
        Problem::new(
            "nesting_of_depth_3",
            &NESTED[..4],
            "y = min(root(a / (1 + b) + c, 2), d)",
            |v| vec![nested_limit(v)],
        )
        .rows(200),
        Problem::new(
            "nesting_of_depth_4",
            &NESTED,
            "y = kind[P: 1, Q: 2, R: -1] * min(root(a / (1 + b) + c, 2), d) + a",
            |v| vec![[1.0, 2.0, -1.0][v[4] as usize] * nested_limit(v) + v[0]],
        )
        .rows(300),
        Problem::new(
            "nesting_of_depth_5",
            &NESTED,
            "y = {kind[P: 1, Q: 2, R: -1] * min(root(a / (1 + b) + c, 2), d) + a if b < 1; otherwise a * d}",
            |v| {
                vec![if v[1] < 1.0 {
                    [1.0, 2.0, -1.0][v[4] as usize] * nested_limit(v) + v[0]
                } else {
                    v[0] * v[3]
                }]
            },
        )
        .rows(400),
    ]
}

/// The input column `x` of a wave, which is about 2 periods of `sin(2 * x)`.
const WAVE: [Column; 1] = [Real("x", 0.0, 6.0)];

/// Problems whose formula has a sine or a cosine. The search must find the
/// operator and the period. A sine has the same values as a cosine with a
/// different phase, so the best model can have either operator.
fn periodic() -> Vec<Problem> {
    vec![
        Problem::new("sine", &[Real("x", -3.0, 3.0)], "y = sin(x)", |v| {
            vec![v[0].sin()]
        }),
        Problem::new(
            "wave_with_a_phase",
            &WAVE,
            "y = 2 * sin(3/2 * x + 1/2)",
            |v| vec![2.0 * (1.5 * v[0] + 0.5).sin()],
        ),
        // The period is 1/5 of the range of `x`.
        Problem::new("wave_with_a_short_period", &WAVE, "y = cos(5 * x)", |v| {
            vec![(5.0 * v[0]).cos()]
        })
        .rows(200),
        Problem::new(
            "wave_on_a_line",
            &[Real("t", 0.0, 12.0)],
            "y = 3/10 * t + 2 * sin(3/2 * t) + 1",
            |v| vec![0.3 * v[0] + 2.0 * (1.5 * v[0]).sin() + 1.0],
        )
        .rows(200),
        Problem::new(
            "sum_of_two_waves",
            &WAVE,
            "y = sin(x) + 1/2 * cos(3 * x)",
            |v| vec![v[0].sin() + 0.5 * (3.0 * v[0]).cos()],
        )
        .rows(200),
        Problem::new(
            "wave_with_a_decreasing_amplitude",
            &WAVE,
            "y = cos(2 * x) / (1 + x)",
            |v| vec![(2.0 * v[0]).cos() / (1.0 + v[0])],
        ),
        Problem::new(
            "product_of_two_waves",
            &[Real("a", -3.0, 3.0), Real("b", -3.0, 3.0)],
            "y = sin(a) * cos(b)",
            |v| vec![v[0].sin() * v[1].cos()],
        )
        .rows(200),
        Problem::new(
            "range_of_a_projectile",
            &[Real("speed", 1.0, 20.0), Real("angle", 0.1, 1.5)],
            "y = pow(speed, 2) * sin(2 * angle) / 10",
            |v| vec![v[0] * v[0] * (2.0 * v[1]).sin() / 10.0],
        )
        .rows(200),
        // The third side of a triangle from two sides and their angle.
        Problem::new(
            "law_of_cosines",
            &[
                Real("a", 1.0, 5.0),
                Real("b", 1.0, 5.0),
                Real("angle", 0.2, 3.0),
            ],
            "y = root(pow(a, 2) + pow(b, 2) - 2 * a * b * cos(angle), 2)",
            |v| vec![(v[0] * v[0] + v[1] * v[1] - 2.0 * v[0] * v[1] * v[2].cos()).sqrt()],
        )
        .rows(200),
        // The operand of the sine is the formula of `nesting_of_depth_1`.
        Problem::new(
            "sine_of_a_ratio",
            &[Real("a", 0.5, 6.0), Real("b", 0.0, 2.0)],
            "y = sin(a / (1 + b))",
            |v| vec![(v[0] / (1.0 + v[1])).sin()],
        )
        .rows(200),
        Problem::new(
            "wave_with_an_amplitude_for_each_category",
            &[Real("x", 0.0, 6.0), Category("kind", &["P", "Q", "R"])],
            "y = kind[P: 1, Q: 2, R: -1] * sin(2 * x)",
            |v| vec![[1.0, 2.0, -1.0][v[1] as usize] * (2.0 * v[0]).sin()],
        )
        .rows(200),
        // A point after a rotation about the origin. The two outputs use
        // the same sine and the same cosine.
        Problem::new(
            "rotation_of_a_point",
            &[
                Real("px", -2.0, 2.0),
                Real("py", -2.0, 2.0),
                Real("angle", -3.0, 3.0),
            ],
            "qx = px * cos(angle) - py * sin(angle)\nqy = px * sin(angle) + py * cos(angle)",
            |v| {
                let (sin, cos) = v[2].sin_cos();
                vec![v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos]
            },
        )
        .outputs(&["qx", "qy"])
        .rows(200),
    ]
}

/// Problems whose formula has a remainder. The loss is not continuous in
/// the divisor of a remainder, so the fit of the constants does not find
/// the divisor.
fn remainders() -> Vec<Problem> {
    let x = [Real("x", 0.0, 10.0)];
    vec![
        Problem::new("sawtooth", &x, "y = rem(x, 2)", |v| {
            vec![v[0].rem_euclid(2.0)]
        }),
        // The divisor is not a whole number, and the steps are not at the
        // multiples of the divisor.
        Problem::new(
            "sawtooth_with_a_phase",
            &x,
            "y = 3 * rem(x + 7/10, 3/2)",
            |v| vec![3.0 * (v[0] + 0.7).rem_euclid(1.5)],
        )
        .rows(200),
        Problem::new(
            "sawtooth_on_a_line",
            &[Real("t", 0.0, 12.0)],
            "y = 1/2 * t + 2 * rem(t, 3)",
            |v| vec![0.5 * v[0] + 2.0 * v[0].rem_euclid(3.0)],
        )
        .rows(200),
        // The distance of `x` from the nearest odd number.
        Problem::new("triangle_wave", &x, "y = |rem(x, 2) - 1|", |v| {
            vec![(v[0].rem_euclid(2.0) - 1.0).abs()]
        })
        .rows(200),
        Problem::new(
            "parabola_in_each_period",
            &x,
            "y = pow(rem(x, 5/2) - 1, 2)",
            |v| vec![(v[0].rem_euclid(2.5) - 1.0).powi(2)],
        )
        .rows(200),
        // `x` without its part after the decimal point.
        Problem::new("whole_part", &x, "y = x - rem(x, 1)", |v| {
            vec![v[0].floor()]
        })
        .rows(200),
        Problem::new(
            "hour_of_the_day",
            &[Whole("hours", 0, 500)],
            "y = rem(hours, 24)",
            |v| vec![v[0].rem_euclid(24.0)],
        )
        .rows(200),
        Problem::new(
            "cost_with_a_charge_for_each_odd_number",
            &[Whole("n", 0, 60), Real("a", -2.0, 2.0)],
            "y = a + 3 * rem(n, 2)",
            |v| vec![v[1] + 3.0 * v[0].rem_euclid(2.0)],
        ),
        Problem::new(
            "items_left_after_full_boxes",
            &[Whole("items", 1, 100), Whole("size", 2, 9)],
            "y = rem(items, size)",
            |v| vec![v[0].rem_euclid(v[1])],
        )
        .rows(200),
        Problem::new(
            "number_of_full_boxes",
            &[Whole("items", 1, 100), Whole("size", 2, 9)],
            "y = (items - rem(items, size)) / size",
            |v| vec![(v[0] / v[1]).floor()],
        )
        .rows(200),
        // An angle that is the sum of two angles, in one turn of 6 units.
        Problem::new(
            "sum_of_two_angles_in_one_turn",
            &[Real("a", 0.0, 6.0), Real("b", 0.0, 6.0)],
            "y = rem(a + b, 6)",
            |v| vec![(v[0] + v[1]).rem_euclid(6.0)],
        )
        .rows(200),
        Problem::new(
            "sawtooth_with_an_amplitude_from_a_column",
            &[Real("x", 0.0, 10.0), Real("a", 0.5, 3.0)],
            "y = a * rem(x, 2)",
            |v| vec![v[1] * v[0].rem_euclid(2.0)],
        )
        .rows(200),
        // The next problems have a remainder inside a different operation
        // or two remainders.
        Problem::new(
            "sum_of_two_sawtooths",
            &[Real("x", 0.0, 10.0), Real("z", 0.0, 10.0)],
            "y = rem(x, 2) + 2 * rem(z, 3)",
            |v| vec![v[0].rem_euclid(2.0) + 2.0 * v[1].rem_euclid(3.0)],
        )
        .rows(300),
        Problem::new(
            "sawtooth_with_a_limit",
            &[Real("x", 0.0, 10.0), Real("a", 0.0, 2.0)],
            "y = min(rem(x, 2), a)",
            |v| vec![v[0].rem_euclid(2.0).min(v[1])],
        )
        .rows(300),
        Problem::new(
            "sawtooth_in_a_ratio",
            &[Real("x", 0.0, 10.0), Real("b", 0.0, 2.0)],
            "y = rem(x, 2) / (1 + b)",
            |v| vec![v[0].rem_euclid(2.0) / (1.0 + v[1])],
        )
        .rows(300),
        Problem::new(
            "root_of_a_sawtooth_plus_a_column",
            &[Real("x", 0.0, 10.0), Real("a", 0.0, 2.0)],
            "y = root(rem(x, 3) + a, 2)",
            |v| vec![(v[0].rem_euclid(3.0) + v[1]).sqrt()],
        )
        .rows(300),
        Problem::new(
            "sawtooth_with_an_amplitude_for_each_category",
            &[Real("x", 0.0, 10.0), Category("kind", &["P", "Q", "R"])],
            "y = kind[P: 1, Q: 2, R: -1] * rem(x, 2)",
            |v| vec![[1.0, 2.0, -1.0][v[1] as usize] * v[0].rem_euclid(2.0)],
        )
        .rows(300),
        // The dividend is the formula of `nesting_of_depth_1`.
        Problem::new(
            "remainder_of_a_ratio",
            &[Real("a", 0.5, 12.0), Real("b", 0.0, 2.0)],
            "y = rem(a / (1 + b), 2)",
            |v| vec![(v[0] / (1.0 + v[1])).rem_euclid(2.0)],
        )
        .rows(300),
    ]
}
