# autofit plan

autofit reads a table of empirical data and searches for
[minicas](https://docs.rs/minicas/0.6.2/minicas/) expressions that calculate
the output columns from the input columns. The search is a long-running,
multi-threaded evolutionary search that keeps a population of candidates:
the best by score (the elite set) and others that are structurally different
from each other.

This document is the specification. Work through the milestones in order.
Each milestone ends with a build that passes `cargo fmt`, `cargo clippy` and
`cargo test`, and gets its own commit. Read `CLAUDE.md` first: it has the
rules for comments, errors and tests.

## 1. Decisions already made

- The trunk (shared intermediate expressions) is the last milestone. Until
  then a candidate is one expression per output, with no shared parts.
- The population ranks on a **score**, which is the loss plus a complexity
  penalty. The penalty is behind a trait (`Objective`) so that it can be
  swapped.
- When trunk values are added to a `Batch`, copy the table into a new
  `Batch`. No subsampling, and no change to minicas.
- Use minicas from crates.io. If an algorithm seems to be missing, look in
  `~/projects/minicas/crates/minicas-stats/src` before you write it. If
  minicas needs a change, stop and tell the user.
- Results must be reproducible: the same seed and data give the same result
  for any number of threads (section 7).

## 2. What minicas gives us

Paths below are under `minicas::` (`core` = minicas-core, `rules` =
minicas-crs, `stats` = minicas-stats). `autofit-core` re-exports `minicas`.

### The expression

- `core::ast::Node`: `Const`, `Var`, `Unary`, `Binary`, `Piecewise`, `Embed`.
  It parses from text (`"2 * x + 1".parse::<Node>()`) and prints with
  `Display`. Constants are exact rationals.
- Operators: `UnaryOp::{Negate, Abs}`; `BinaryOp::{Add, Sub, Mul, Div, Pow,
  Root, Min, Max, Cmp(..), PlusOrMinus}`. There is **no** `exp`, `log` or
  `sin`. Never generate `PlusOrMinus` (it has two values).
- `Piecewise::new(vec![(body, condition)], otherwise)`, text form
  `{a if x < 1; otherwise b}`.
- `Embed`: a table with one expression per variant of an enumeration, text
  form `a[Yes: 2x, No: 1]`. This is how a category column is used.
- Constructors: `Node::constant(v)`, `Node::var("x")`, `Binary::add(a, b)`
  and the other `Binary::*` and `Unary::*` functions, all `Into<Node>`.
- Navigation: `Node::iter()`, `children()`, `get(path)`, `get_mut(path)`,
  `variables()`. `core::ast::NodeIndex::new(&node)` gives a `NodeId` to each
  node (pre-order) with `path(id)`, `id_at(path)`, `parent(id)`,
  `children(id)`, `node(&root, id)` and `node_count()`.
- `rules::simplify(&mut node) -> Result<(), SimplifyError>` folds constants
  and applies the rewrite rules. Call it before you take a structure key.

### Data and evaluation

- `stats::Batch::new([(name, Vec<f64>)])`, `.with_categories(name, EnumTy,
  variants)`, `.with_targets(Vec<f64>)`. It rejects NaN, infinity, unequal
  lengths and duplicate names. One batch has **one** target vector.
- `stats::BatchTrace::collect(&node, &batch)`: one float evaluation of the
  whole batch. `mean_loss(Loss::SquaredError)`, `residuals()`,
  `residual_count()` (the number of samples with a real value).
- `stats::ExprStats::collect(&node, &batch, Loss::SquaredError)`: the
  statistics for each node. Most proposal functions need it. It is stale
  after any change to the expression.
- `stats::Program::new(&node)` and `program.evaluator::<f64>(&batch)`:
  `forward(row, &constants)` gives `root()`, `value(id)`, `residual()`;
  `.backward()` gives `sensitivity(id)`, the derivative of the root with
  respect to any node (including a `Var` node). `program.constant_ids()`,
  `program.constants(&node)`, `program.with_constants(&node, &constants)`.

### Algorithms we call

| Function | Use |
|---|---|
| `stats::fit_constants(&trace, &FitOptions)` | Fits the constants. Default is Levenberg-Marquardt, 50 iterations. Returns `FitReport { expr, final_loss, .. }`. |
| `stats::log_space_candidates(&node, &stats)` | The constants to fit with `Scale::Log`; pass them through `Parameters::with_log_scale`. |
| `stats::tune_thresholds(&trace, Loss::SquaredError)` | Moves the constants of comparisons (they have no gradient). Returns `Proposal`s. |
| `stats::snap_constants(&node, &batch, &SnapOptions)` | Replaces constants with simple fractions if the loss stays almost the same. |
| `stats::prune(&node, &stats, &PruneOptions)` | Removes parts that the batch does not use. The proposals of one call can all be applied. |
| `stats::redundant_directions(&trace, &RedundancyOptions)` | Groups of constants that can change together with no effect on the values. |
| `stats::affine_corrections(&node, &stats, min_gain)` | Proposes `offset + (1 + scale) * v` for a node `v`. |
| `stats::residual_splits(&stats)` | Nodes and values where the mean residual changes sign: where a piecewise split helps. |
| `stats::dependences(&node, &batch, &DependenceOptions)` | Proposes that a subexpression depend on a batch column (`Add`, `Replace`) or a category (`Entries`, an embedding). Results are sorted; use `advantage()`. |
| `stats::health(&stats, &HealthLimits)` | Numerical problems, and the errors (for example division by zero) that start at each node. |
| `stats::StructureKey::of(&node)` | A hash of the structure, without the fitted constants. |
| `stats::StructureSignature::of(&node)` and `.similarity(&other)` | A similarity from 0 to 1 that ignores the fitted constants. |

A `stats::Proposal { path, replacement, kind }` is applied with
`proposal.apply(&node) -> Option<Node>`. `proposal.gain()` is the predicted
or measured decrease of the loss.

### What minicas does not give us

- More than one output, and expressions that share a trunk.
- The joint fit of trunk constants (section 9).
- Random mutation and crossover of a `Node`.
- The population, the round loop, threads, files and the command line.

## 3. Crate layout

All logic is in `crates/core` (`autofit-core`). `crates/autofit` only parses
arguments, reads and writes files, and prints.

```
crates/core/src/
  lib.rs          re-exports, crate docs
  error.rs        the error enums (thiserror)
  table.rs        Table, Column, Role; conversion to Batch
  csv.rs          reads a Table from CSV text
  candidate.rs    Candidate, Scored, the text format of a model
  evaluate.rs     per-output batches, loss of a candidate, validity checks
  objective.rs    Objective trait, NodeCountPenalty
  identity.rs     CandidateKey, CandidateSignature
  population.rs   Population and the insertion rules
  rng.rs          seed derivation for (seed, round, member)
  groups.rs       the input columns that act together
  terms.rs        the searches for the terms of an output
  mutate.rs       random expression generation, mutation, crossover
  strategy/
    mod.rs        Strategy trait, StrategyKind, weighted selection
    fit.rs  thresholds.rs  prune.rs  redundancy.rs  affine.rs
    split.rs  dependence.rs  snap.rs  mutation.rs  crossover.rs  trunk.rs
    site.rs  similar.rs
  search.rs       SearchOptions, Search, the round loop, threads
  checkpoint.rs   writes and reads the population
crates/autofit/src/
  main.rs         clap definitions, dispatch
  fit.rs  eval.rs commands
```

New workspace dependencies (pin in the root `Cargo.toml`): `thiserror` 2,
`rayon`, `rand`, `rand_chacha`, `csv`. Use the latest stable versions.

*(Changed in milestone 3: `rand` 0.10 has `ChaCha8Rng` behind its `chacha`
feature, so there is no `rand_chacha` dependency. The finish step is in
`finish.rs`, not in `strategy/`.)*

## 4. Data model

### Table (`table.rs`, `csv.rs`)

```rust
pub enum Values { Real(Vec<f64>), Category { ty: EnumTy, variants: Vec<Variant> } }
pub struct Input { name: String, values: Values }
pub struct Output { name: String, values: Vec<f64> }
pub struct Table { inputs: Vec<Input>, outputs: Vec<Output>, rows: usize }
```

*(Changed in milestone 1: separate `Input` and `Output` types replace
`Role`, so an output column cannot be a category column. A `Table` can have
no outputs, because `autofit eval` reads tables without the output columns.
`Search::new` must return an error for a table with no outputs.
`CsvOptions.missing_output` selects whether an output name that is not in
the header is an error or is left out.)*

- CSV with a header row. The caller names the output columns; every other
  column is an input (`--ignore` removes a column).
- A column where every cell parses as a finite `f64` is `Real`. Any other
  input column is a `Category` whose variants are the distinct cell texts in
  order of first appearance.
- Errors (name the row and column): an output column that is not real, an
  empty cell, a non-finite number, an unknown output name, no rows, no
  inputs, no outputs, a column name that is not a valid minicas identifier,
  a column name that starts with `t` followed by digits (reserved for the
  trunk).
- `Table::split(holdout_fraction, seed) -> (Table, Table)`: a deterministic
  shuffle, for the holdout set.
- `Table::batch_for(output_index: Option<usize>, extra: &[(String, Vec<f64>)])
  -> Result<Batch, BatchError>`: the input columns, plus `extra` (trunk
  values), with that output (if any) as the targets.
- `Table::output_variance(output_index)`: used to normalise the loss. If the
  variance is zero, use 1.

### Candidate (`candidate.rs`)

```rust
pub struct Candidate {
    trunk: Vec<Node>,      // trunk[i] has the name "t{i}"; empty before milestone 6
    outputs: Vec<Node>,    // one per output column, in table order
}
pub struct Scored { candidate: Candidate, loss: f64, score: f64, signature: CandidateSignature }
```

Invariants, checked by the constructor: one output per output column; a
trunk expression uses only input columns; an output uses only input columns
and existing trunk names.

Text format of a model, written by `Display` and read by `FromStr`:

```
t0 = x * y
y1 = 2 * t0 + 1
y2 = t0 / (z + 3)
```

One line per trunk expression, then one line per output, in order. Lines
that start with `#` are comments. The round trip must be exact (test it).

*(Changed in milestone 1: the text without a table parses to a `Model`
(`FromStr` and `Display`). `Candidate::new(model, &table)` checks the
invariants and puts the outputs in table order; `Candidate::parse(text,
&table)` does both. A `Candidate` keeps the output names (an `Arc<[String]>`
shared with its copies) so that it implements `Display`. The text uses the
minicas `Display` form, so `2 * t0` is written `2t0`.)*

### Loss and validity (`evaluate.rs`)

- Loss of one output = mean squared error / variance of that output's
  targets. *(minicas `Loss::SquaredError` is half the squared residual, so
  the loss is computed from `trace.residuals()` and not from `mean_loss`.)* Loss of a candidate = the sum over the outputs. A candidate that
  always predicts the mean has a loss of 1 per output.
- A candidate is **invalid** if any output has no real value for some row
  (`trace.residual_count() < rows`), or the loss is not finite. Invalid
  candidates are never inserted.
- `Evaluation::new(&table)` builds the per-output base batches once and is
  shared (read-only) by all threads.

### Objective (`objective.rs`)

```rust
pub trait Objective: Send + Sync {
    /// Returns the score of a candidate with this loss. Lower is better.
    fn score(&self, loss: f64, candidate: &Candidate) -> f64;
}
pub struct NodeCountPenalty { pub per_node: f64 }   // default 0.001
```

`NodeCountPenalty`: `score = loss + per_node * nodes`, where `nodes` is the
total node count of the outputs plus the trunk (each trunk expression
counted once). An embedding counts as 4 nodes, and an entry of an
embedding with no variable counts as 0 nodes, so a table of constants over
a category costs 4 for any number of categories. Every other node counts 1.
`max_nodes` and the `nodes` of the printed model still use
`NodeIndex::node_count()`. The loss is relative to the variance, so the
default means "a node must explain 0.1% of the variance of an output".
Everything that compares candidates uses `score`. The raw loss is kept for
reports. `Search` holds a `Box<dyn Objective>`.

### Identity (`identity.rs`)

Both are computed from the outputs **with the trunk inlined** (replace each
`Var("t{i}")` with `trunk[i]`, then `simplify`), so moving a subexpression
into the trunk does not look like a new structure.

- `CandidateKey`: a hash of the list of per-output `StructureKey`s.
- `CandidateSignature`: the per-output `StructureSignature`s and the key.
  `similarity(a, b)` = the mean of the per-output similarities.

## 5. Population (`population.rs`)

```rust
pub struct PopulationOptions {
    pub capacity: usize,            // default 200
    pub elite_fraction: f64,        // default 0.1
    pub niche_similarity: f64,      // default 0.7
    pub crowding: f64,              // λ, default 1.0
}
pub enum Inserted { ReplacedSameStructure, Added, ReplacedNeighbour, ReplacedCrowded, Rejected }
impl Population { pub fn insert(&mut self, new: Scored) -> Inserted; }
```

State: `Vec<Scored>` and `HashMap<CandidateKey, usize>` (key to slot).

`insert`, for a candidate that is already simplified, fitted, valid and
scored:

1. **Same structure.** If the key is present, keep whichever of the two has
   the lower score. Return `ReplacedSameStructure` or `Rejected`.
2. **Room.** If `len < capacity`, add it. Return `Added`.
3. **Full.** Find the member with the highest similarity to the newcomer
   (linear scan; ties go to the lower slot).
   - If that similarity is `>= niche_similarity`: the newcomer replaces that
     neighbour only if its score is lower. Otherwise `Rejected`.
   - Otherwise the newcomer is a new niche. Compute the crowded score of
     each member: `score * (1 + crowding * max similarity to any other
     member)`. The victim is the non-elite member with the worst crowded
     score. The newcomer replaces it if the newcomer's own crowded score
     (against the population without the victim) is better. Otherwise
     `Rejected`.

Guards:

- **Elites are immune** in the new-niche case. The elites are the
  `ceil(elite_fraction * capacity)` members with the lowest score. An elite
  is replaced only through step 1 or by a better close neighbour.
- **Inside a niche, only the score decides.** Similarity only selects which
  niche loses a slot.

*(Done in milestone 2: the population keeps the similarity of each pair of
members in an `n × n` matrix. An insertion computes the `n` similarities of
the newcomer one time and updates one row and one column on replacement.
The maximum similarity of each member is a scan of the matrix, with no new
similarity computations.)*

Tests, one per rule: same key keeps the better; fills to capacity; a close
neighbour is replaced only by a better newcomer; a new niche evicts the
worst crowded score; an elite is never evicted by a new niche; the key map
stays consistent with the slots after every kind of replacement.

## 6. Strategies (`strategy/`)

```rust
pub struct Context<'a> {
    pub evaluation: &'a Evaluation,
    pub objective: &'a dyn Objective,
    pub population: &'a [Scored],      // a read-only snapshot of this round
    pub options: &'a StrategyOptions,
}
pub trait Strategy: Send + Sync {
    fn kind(&self) -> StrategyKind;
    /// Returns new candidates (not yet fitted), or none if the strategy
    /// does not apply to this member.
    fn propose(&self, member: &Scored, ctx: &Context, rng: &mut impl Rng) -> Vec<Candidate>;
}
```

*(Changed in milestone 3: `propose` takes `&mut impl Rng`, so the trait
cannot be a trait object. The strategies are free functions, and
`strategy::propose(kind, member, ctx, rng)` selects one with a `match` on
`StrategyKind`. `propose` returns `Offspring { candidate, effort }`, where
`effort` is the fit effort of the post-processing (`Normal` 50 iterations,
`Long` 200 for `Fit`). `Context` also has the `Variables` that a random
expression can use. `StrategyKind` has only the implemented kinds; each
milestone adds its kinds.)*

A strategy picks one output at random (before milestone 6) and changes that
expression. Where a minicas function returns several proposals, take up to
`options.proposals_per_strategy` (default 3), chosen at random with a
probability in proportion to the gain, and return one candidate for each.

| Kind | What it does |
|---|---|
| `Fit` | Every candidate is already fitted in the common post-processing below, and Levenberg-Marquardt usually converges there. This strategy handles the cases where it did not. It returns the member unchanged, to be fitted with 200 iterations, and 2 copies with each fittable constant multiplied by a random factor in `[0.5, 2]` (and a random sign change with probability 0.1), to be fitted from a different start. A copy that reaches the same minimum has the same structure and a score that is not better, so the population rejects it. |
| `Thresholds` | `tune_thresholds`; apply the best proposal. Does not apply if the expression has no comparison. |
| `Prune` | `prune`; apply all proposals. |
| `Redundancy` | `redundant_directions`. For one direction, take the constant with the largest weight and replace it with the neutral value of its parent operator (0 for `Add`/`Sub`, 1 for `Mul`/`Div`), then simplify. Skip constants where no neutral value exists. |
| `Affine` | `affine_corrections` with `min_gain = 1e-6`. |
| `Split` | `residual_splits`. For a split at node `v`, value `a`: replace the output `e` with `{e + c1 if v < a; otherwise e + c2}`, with `c1 = below` and `c2 = above` (the mean residuals). |
| `Dependence` | `dependences` with each column of the batch and each pair of category columns with the same variants as regressors; a pair gives a shared table `e[a] + e[b]`. Keep results with a positive `advantage()`. Trunk columns are in the batch, so trunk variables are proposed too. |
| `Ratio` | One of four forms, at random. (1) `p / (1 + q)` or its square root replaces the expression. With `z` as the target or its square, `z = p - z * q` is linear in the constants of the sums `p` and `q`. (2) Such a ratio is added to the expression or replaces one term of it, from a fit to the residuals. (3) `l + root(r, 2)`: a regression of `y^2` on terms `t` and `y * t` finds `l`, then a fit of `(y - l)^2` finds `r`. (4) Partial fractions: a regression on 1, `x` and `1 / (x + m)` for a list of values of `m`. A greedy selection picks 2 to 4 terms for each regression. |
| `Pieces` | Fits `q + max(d, 0)`, `q + min(d, 0)` or `q + {d if v < a; otherwise 0}`, where `q` and `d` are short polynomials of at most 3 columns. For a limit, it fits one polynomial to each of two sets of rows and moves the rows between the sets until no row moves. For a condition, it tries 15 positions on each column and on the sum, the difference and the product of each pair of columns. One regression then gives `q` and `d`, and the strategy removes the terms that explain little. With probability 0.4, a limit has a random column `w` as a factor: `q + w * max(d, 0)` or `q + w * min(d, 0)`. The first set of rows then has `q + w * d`, and a row is in it if `(p - q) * w` has the sign of the limit. |
| `Reuse` | Only for tables with several outputs. Makes one output a trunk expression, or takes one that the trunk has. Replaces each other output with a sum of 2 to 4 terms of its values and the input columns, or with a ratio `p / (1 + q)` of such sums from the regression of `Ratio`, if the result has a better score. |
| `Shapes` | Replaces a random subexpression of an output with an unknown part, or adds an unknown term. Finds the value that the part must have in each row with Newton's method. Fits each shape of `Ratio` and `Pieces` to these values, and keeps the results with a better score than the output on 25% of the rows, which the fits do not use. |
| `Linearize` | For a nonlinear operation whose values have a squared correlation of at least 0.9 with the values of an operand `e`: replace the operation with `scale * e + offset` from the least squares fit. |
| `Step` | For nested `min` and `max` with an operand `e`: replace them with `{low if e < a; otherwise high}` if that explains at least 90% of the variance of their values. |
| `Snap` | `snap_constants` with the defaults and `max_increase = 1e-9`. |
| `Mutation` | One random edit from `mutate.rs`. |
| `Crossover` | Replace a random subtree with a random subtree of the same output of another member, chosen at random from the snapshot. |
| `Geometry` | Only for tables with points: groups of real columns whose names differ only in the axis letter, such as `x1`, `y1`, `z1`. The quantities are the distance `root(sum of pow(b - a, 2), 2)` and the dot product of each pair of points with the same number of coordinates, and the norm of each point. For a random output `e`, each quantity `t` and each exponent `k` in `{1, -1, -2, -3, -6, -12}`, tries `e * pow(s * t, k)` and `e + c * pow(t / mean, k)`, with `s` and `c` from a least squares fit and `mean` the mean of `abs(t)`. It also tries a shared power `u = pow(c / t, m)` for `m` in `{1, 2, 3, 6}` as the trunk expression, with `c` the mean of `abs(t)`, and adds `a0 + b * (u^2 + p * u)` to `e`, with `a0`, `b` and `p` from a least squares fit. The Lennard-Jones potential has this form with `m = 6`, and `c` and `b` each occur one time, so `Dependence` can make them depend on the atom types. The fits have a closed form, so the strategy tries every choice and keeps those with the lowest loss, if it is lower than the loss of `e`. The trunk expression is new, or the trunk expression that is equal to it. |
| `Hoist`, `Share`, `Inline`, `TrunkNew`, `TrunkMutation` | Section 9. |

### Random edits (`mutate.rs`)

- `random_expression(rng, inputs, depth)`: leaves are a real input variable
  (70%) or a constant in `[-2, 2]` (30%); inner nodes use `Add`, `Sub`,
  `Mul`, `Div`, `Pow` with an integer exponent from `{2, 3, -1}`, `Root`
  with index 2, `Abs`, `Min`, `Max`. Depth at most 2 for an inserted
  subtree.
- Edits, chosen with the weights in `Edit::weight` *(changed later, see below)*: replace a random subtree with a
  random expression; replace a variable with another input variable; change
  the operator of a `Binary` to another arithmetic operator; wrap a subtree
  as `c1 * subtree + c0` (c1 = 1, c0 = 0); wrap a subtree in `Abs` or
  `pow(_, 2)`; multiply or add a subtree by a random input variable; replace
  a subtree with one of its own children (hoist); change an integer
  exponent by ±1; wrap a subtree in an embedding over a random category
  column (each entry is a copy of the subtree), if the table has one.
- Never create `PlusOrMinus`, and never edit the selector of an `Embed`.
- *(Changed in milestone 3.)* A new constant is never 0 or 1. `simplify`
  removes `1 * e + 0`, so a wrap with `c1 = 1, c0 = 0` does nothing. This
  is in the like-terms step of minicas, so `SimplifyOptions::without` with
  the rules `elim-mul-by-1` and `elim-add-with-0` does not stop it. The
  affine wrap uses a scale from `{3/4, 5/4, 3/2, 2}` and a random
  offset; the seeds use `3/4 * x + 1/4`.
- *(Changed with minicas 0.5.2.)* autofit simplifies with
  `Coefficients::Whole` (`finish::simplify`), so `1/2 * e` stays a factor.
  The default form writes it as `e / 2`, and the fit of the divisor can
  diverge (seen with `x / 2 + 1/4` fitted to `3x + 2`).
- *(Changed with minicas 0.5.2.)* The fold and the simplification can
  multiply constants into a rational with thousands of bits in the
  numerator and the denominator. In minicas 0.5.2 the hash of such a
  constant overflowed the stack; minicas 0.5.3 fixes this. The rounding
  stays, because it keeps the constants and the text of the model short.
  `finish::round_large_constants` replaces each constant whose numerator
  and denominator both have more than 64 bits with the nearest float,
  after the fold and after each simplification.
- On `(a + 1) / (b^2 + 1)` and `3 sqrt(x + 2)`, 200 rounds with 24 seeds
  recover the formula in about 60% of the runs with either coefficient
  form, so the `rational` recovery test tries three seeds. The fold removes an
  embedding with equal entries, so the embedding wrap uses `e + (i+1)/4` as
  the entry of variant `i`, and the embedding seed uses `i/4`. This also
  applies to the `c * t` (c = 0) of the trunk move **New** in milestone 6.
- Reject a result with more than `max_nodes` nodes. The default is 60, or 2 times the number of
  nodes of a sum with one term for each input column if that is more. A
  sum over 15 real columns has 61 nodes.

- *(Changed later.)* More edits: add a polynomial in one variable, wrap a
  subtree in a polynomial, add a product of two variables, multiply by a
  linear function, add or multiply by an embedding of constants, and wrap
  in `min` or `max`. Two edits only remove nodes: `HoistDeep` replaces an
  operation with a subexpression at least two levels below it, and
  `Collapse` replaces an operation with a leaf.
  Each edit has a weight. Over 8 difficult problems and 40 seeds, the
  weights and the new edits recovered 195 of 320 runs, and the first 9
  edits with equal weights recovered 175. That test did not include
  `HoistDeep` and `Collapse`. With them the search recovered 80 of 128
  runs, and without them 83, which is not a clear difference.
- *(Added later.)* `StrategyOptions.node_growth` can start with a small node
  limit that increases. The default is `Slowing`: the limit starts at 52
  and increases by 1 after 5 rounds, then after 6 more, then after 7 more.
  It starts higher for a table with many columns: at 1.5 times the
  nodes of a sum with one term for each column. With a start of 32 for each
  table, the search recovered a sum of 10 columns with 2 of 8 seeds. The
  constant limit recovered it with 8 of 8.
  Each test of a growing limit recovered fewer runs than the constant
  limit, and no test was faster. Over 8 difficult problems, 16 seeds and 40
  rounds: constant 80 of 128, `Slowing` from 48 72, `Slowing` from 32 66.
  Over 40 seeds, 1 node every 4 rounds from 40 recovered 185 of 320, and
  the constant limit 195.
  In runs of 150 rounds there is no clear difference. Over the same 8
  problems and 32 seeds: constant 206 of 256 in 4953 s of CPU time,
  `Slowing` from 52 209 in 4393 s, `Slowing` from 40 210 in 4707 s.
- *(Test of the weights.)* 15 changes of the strategy weights and the edit
  weights, over 13 difficult problems and 16 seeds. The defaults recovered
  151 of 208 runs. 14 of the changes recovered 142 to 157, so most weights
  have little effect. The increase of
  `WrapLimit` was the only one with a clear effect on new seeds. Over 40 new
  seeds: a weight of 1 recovered 385 of 520, 2.5 recovered 399, and 4
  recovered 408. Over all problems and 20 more seeds, 1 recovered 1129 of
  1260 and 4 recovered 1142. The default is 4. `Mutation` 2 (382 of 520)
  and `Ratio` 1.2 (381 of 520) had no effect.
- *(Weights from the solutions.)* A trace of the ancestors of 894 solutions
  gives the part of each edit in the solutions. The new weights are nearer
  to these parts: `ReplaceSubtree` 1.5 (was 3), `HoistDeep` and `Collapse`
  0.7 (1.5), `AddProduct` and `ChangeExponent` 1.5 (1), `AddPolynomial` 1
  (0.5), `WrapPolynomial` 0.8 (0.5). Over 13 difficult problems and 96 new
  seeds, they recovered 1016 of 1248 runs, and the old weights 980. Over all
  problems and 16 more seeds: 966 and 953 of 1024. `limited_polynomial` has
  the largest increase, from 24 to 42 of 96. New strategy weights from the
  same trace gave no clear increase (493 and 486 of 624), and none together
  with the edit weights.
- *(Test of a bias for stagnation.)* When the moving average of the score
  improvement was near 0, the test increased the weights of the strategies
  that make new structures and decreased the weights of the strategies that
  refine. Over 12 difficult problems, 48 seeds and 60 rounds: no bias 493 of
  576, factor 2 498, factor 4 490, the reverse bias 484, and factor 3 with
  the average of the ancestors of each candidate 502. These differences are
  not larger than the noise, so the search does not have this bias.
- *(Thresholds in minicas 0.5.4.)* `tune_thresholds` of minicas 0.5.3 tried
  at most 32 thresholds for each comparison, so a threshold could stay one
  row from the correct position. Version 0.5.4 finds it. `three_slopes` went
  from 8 to 16 of 16 seeds (40 rounds).
- *(Test of fresh candidates.)* In each round, the test replaced some members
  of the worst 40% that were at least 4 rounds old with new random
  candidates. The worst member had the highest probability. Over 6 difficult
  problems, 16 seeds and 40 rounds: no replacement 68 of 96, replacement 68,
  and replacement with 8 rounds of protection 72. No solution had a new
  candidate as an ancestor, so the search does not do this. About 70% of the
  worst 40% are at most 1 round old.
- *(Linearize and Step, added later.)* Many runs that fail have a smooth
  approximation of the correct structure: a square with a large offset
  instead of a linear function, or a steep function between two limits
  instead of a condition. One use of these strategies made 2 of 10 such
  results exact. The effect on the recovery is not larger than the noise.
  Over 6 difficult problems and 16 seeds: weight 0 77 of 96, 0.5 75, 1 73.
  Over `condition_on_a_sum` and `limited_polynomial` and 40 seeds: weight 0
  47 of 80, 0.3 51. The default is 0.3.
- *(Pieces and Reuse, added later.)* The failed runs of `limited_polynomial`
  had smooth polynomials, and only 1 of 10 had a limit of a cubic
  polynomial. A smooth polynomial has a loss of about 0.01, so a limit with
  an operand that is not correct makes the loss worse. The failed runs of
  `three_outputs_with_a_shared_condition` often had one correct output that
  the other outputs did not use. `Pieces` and `Reuse` make these structures
  from the data. Recovered runs with 40 rounds:

  | Problems | Without | `Pieces` 0.2, `Reuse` 0.5 (selected) | Both 0.5 |
  |---|---|---|---|
  | `limited_polynomial` | 6 of 16 | 16 of 16 | 16 of 16 |
  | `three_outputs_with_a_shared_condition` | 1 of 12 | 15 of 16 | 12 of 12 |
  | `condition_on_a_sum` | 38 of 48 | 40 of 48 | 30 of 48 |
  | 6 new problems, not in the suite | 31 of 72 | 32 of 72 | 30 of 72 |

  The strategies thus help where the solution has their structure, and have
  no clear effect on other problems. A larger weight of `Pieces` decreased
  the recovery of a condition on a sum, because `Pieces` had only conditions
  on one column.
- *(Conditions on two columns, added later.)* `Pieces` also tries conditions
  on the sum, the difference and the product of two columns.
- *(Scan of the shapes, added later.)* `strategy/scan.rs` fits each shape of
  `Ratio` and `Pieces` to the targets one time, for the initial population. It
  also removes a possible outer operation from the targets: a square root, or
  a product or a quotient with a column. A shape gets 75% of the rows, and the
  other rows give its loss. The scan accepts only a loss of at most 1e-6. For
  several outputs, the inner expression becomes a trunk expression, and a
  regression gives the other outputs. With no limit of the loss, the scan put
  approximations with many nodes into the population, and one new problem
  went from 11 to 5 of 12. Recovered runs with 40 rounds:

  | Problems | Before | Conditions on two columns | With the scan (selected) |
  |---|---|---|---|
  | 6 problems that guided the work, now in the suite | 42 of 96 | 58 of 96 | 74 of 96 |
  | `condition_on_a_sum`, `quadratic_formula` | 55 of 64 | 61 of 64 | 63 of 64 |
  | 7 new problems, not in the suite | 40 of 84 | 45 of 84 | 47 of 84 |

  The change on the new problems is mostly from `pow(max(x, z), 2) - 3x`.
  Two of them have 0 of 12 in each version: `a / (1 + root(b * c, 2))`, and
  two outputs that use `a / (b + c)`.
- *(Shapes, added later.)* The scan of the shapes sees only the targets.
  `Shapes` fits the same shapes to a missing part of a member. Results with
  40 rounds and 8 seeds, for 9 problems with a low recovery and for 3
  problems with 5 columns that no version recovers:

  | Weight | Recovered, 9 problems | Median loss, 3 problems | Cycles |
  |---|---|---|---|
  | 0 | 37 of 72 | 0.024, 0.032, 0.041 | 1858 G |
  | 0.3 (selected) | 50 of 72 | 0.023, 0.024, 0.050 | 1981 G |

  With a weight of 1, the search recovered 82 of 108 runs of the 9 problems,
  and 65 with a weight of 0 and 64 rounds, which has a similar cost. But the
  losses of the 3 problems were then 0.031, 0.043 and 0.041, and 0.009, 0.017
  and 0.035 without the strategy. A limit that accepts only a large decrease
  of the loss did not help. The strategy does not use `make_subject` of
  minicas, because Newton's method also works for a part below `max`, `abs`
  or an even power.

### Common post-processing

Every candidate that a strategy returns goes through `finish`:

1. `fold`, then `simplify` each expression. On an error, discard the
   candidate. *(The fold was added in milestone 3: the text `1/4` parses as
   the quotient of two constants, and the fold makes it one constant node.)*
2. Discard if one expression has more than `max_nodes` nodes.
3. For each output: build the trace, fit with `fit_constants` (Levenberg-
   Marquardt, 50 iterations, log-scale parameters from
   `log_space_candidates`). If the fit returns an error, keep the unfitted
   expression.
   *(Changed later: for a table with at least 1000 rows, the normal fit
   first runs on a subsample of the rows at equal distances, then at most
   10 iterations on all rows. The subsample has 16 rows for each real input
   and for each variant of each category input, and at least 64 rows. The
   fit uses it only if the table has at least 4 times as many rows. With
   tables of 2000 rows, the search recovered as often as without the
   subsample, with a quarter less CPU time. On tables of 300 rows, a
   subsample of 64 rows made two problems recover less often and saved
   little time.)*
4. `simplify` again (a fitted zero or one can remove a term).
   *(Changed later: each of the two simplifications runs with the
   probability `simplify_probability`, default 0.25. The initial candidates
   always get both. The two steps took more than half of the time of a
   search. Over 8 problems and 32 seeds, "always" recovered 170 of 256 runs
   in 1613 s of CPU time with 30 rounds. A probability of 0.25 recovered 164
   in 1087 s with 30 rounds, and 181 in 1590 s with 45 rounds.)*
5. Evaluate. Discard if invalid.
6. Score, compute the signature, return a `Scored`.

### Choosing a strategy

`StrategyOptions.weights` is a map from `StrategyKind` to an `f64` weight.
The defaults are in one table in `strategy/mod.rs`: 1.0 for each kind except
`Mutation` 4.0, `Dependence` 2.0 and the five trunk kinds 0.2 each. A member gets one strategy per round,
drawn with these weights from its own generator. A weight of 0 turns a
strategy off. If the strategy returns nothing, select again from the other
strategies.

*(Changed later.)* The first version used `Mutation` if the strategy
returned nothing. That was about 29% of the jobs, because `Thresholds`,
`Inline` and `Prune` rarely apply. Over 13 difficult problems and 48 seeds:

| Selection | Recovered of 624 |
|---|---|
| `Mutation` if the strategy does not apply | 501 |
| Select again | 511 |
| Select again, weights from the residuals | 512 |
| Select again, stronger weights from the residuals | 496 |
| Select again, weights from the last strategy | 506 |
| Select again, weights from both | 508 |

The size of a step or a slope in the residuals predicts which strategy
improves its parent. For example, `Split` improves it in 65% of the jobs
with a large step and in 13% with a small step. Weights from these rates
did not increase the recovery.

A trace of the ancestors of 894 solutions gives different rates. A step in
the residuals increases the part of `Ratio` and `Affine` in the ancestors,
and decreases the part of `Fit`, `Snap` and `Prune`. It does not make
`Split` better than the average strategy. 21% of the ancestors did not
improve their parent. The weights use small factors from this trace
(`STEP_FACTORS`). `three_slopes` has 96 seeds and 100 rounds, and the 13
difficult problems have 48 seeds and 40 rounds:

| Factors | `three_slopes`, of 96 | 13 problems, of 624 |
|---|---|---|
| None | 65 | 503 |
| Half (selected) | 72 | 503 |
| Full | 68 | 507 |

These differences are not larger than the noise.

A scored candidate keeps its residuals and the statistics of its outputs
(`Analysis`). The step comes from the residuals with no new evaluation, and
`Split`, `Affine` and `Prune` share the statistics. This does not make the
search measurably faster, because the analysis is only about 5% of the time.

The weights do not favour `Fit`, because the fit is not one step of
gradient descent per round: every new candidate gets a full
Levenberg-Marquardt fit in the post-processing. The structure strategies are
where the search makes progress. The weights are easy to change: the command
line has `--weight <kind>=<value>` (section 8).

*(Notes from milestone 5.)* `Redundancy` uses 0 for an operand of `+` or `-`, 1 for an
operand of `*`, and 1 only for the divisor of `/`. `Snap` changes the
constants, then the post-processing fits them again; a snapped constant
stays only where the data fits it exactly. With `NodeCountPenalty`, a
snapped model and the fitted model have the same node count, so the snapped
one wins only if its loss is lower. An objective that charges for the
digits of a constant would let `Snap` win more often (open).

*(Removed later.)* Milestone 5 added adaptive weights: every 20 rounds the
weight of a strategy became `base * (0.1 + insertions per job)`. Over 13
difficult problems and 24 seeds, the search recovered 257 of 312 runs with
the adaptive weights and 259 with fixed weights. A version that counted
improvements of the parent every 5 rounds recovered 253.

## 7. The search loop (`search.rs`)

```rust
pub struct SearchOptions {
    pub population: PopulationOptions,
    pub strategy: StrategyOptions,
    pub seed: u64,
    pub threads: usize,              // 0 = all cores (milestone 4)
}
// (Changed in milestone 3: the limits `max_rounds`, `max_time` and
// `target_loss` are options of the command line, because the library does
// not loop.)
pub struct Search { /* evaluation, objective, population, options, round */ }
impl Search {
    pub fn new(table: &Table, objective: Box<dyn Objective>, options: SearchOptions) -> Result<Self, Error>;
    pub fn resume(table: &Table, objective: Box<dyn Objective>, options: SearchOptions, checkpoint: Checkpoint) -> Result<Self, Error>;
    pub fn round(&mut self) -> RoundReport;         // one round
    pub fn best(&self) -> &Scored;                  // lowest score
    pub fn population(&self) -> &[Scored];
}
```

The library does not loop on time or print. The command line calls
`round()` until a limit is reached, and prints the `RoundReport` (round,
best loss, best score, population size, insert counts per strategy).

### Initial population

For each output build: the constant `c`; `a * x + b` for each real input
`x`; the sum of `a_i * x_i` over all real inputs plus `b`; `e[..] ` an
embedding of constants for each category input. A seed candidate is one
choice per output: build the candidates where every output uses the same
kind of seed (for example all outputs linear in input 3). Then run 3 random
mutations on random seeds until the population has `capacity / 2` members
or 10 × capacity attempts are used. All go through `finish` and `insert`.

*(Added later.)* The scan of the shapes adds at most 6 candidates (see section
6).

### The terms of an output

*(Added later.)* The output is often a sum of terms with different columns,
such as `f(a, b) + g(c, d)`. `Search::new` finds such terms from the data
(`groups.rs`), and a smaller search then finds each term (`terms.rs`).

1. Kernel ridge regression on at most 300 rows estimates the output from all
   the columns. The error of each row comes from a regression without that
   row. If the loss is more than 0.1, the search does not use terms.
2. For each pair of columns, a sum of two functions, each without one of the
   columns, estimates the output. The columns act together if this estimate
   is worse.
3. Columns that act together, directly or through other columns, are in one
   group. If there is one group, the search does not use terms.
4. The part of a group is the output minus the estimates of the other groups.
5. The search for each term has its own population of at most 100 members, a
   penalty of 0.002 for each node and no trunk. It runs one round in each of
   the first 40 rounds of the main search. After every 5 rounds, the main
   search inserts the sum of the best terms.

This applies to a table with one output, 3 to 8 real inputs, no category
inputs and at least 100 rows. The groups take about 0.7 s of CPU time for 5
columns and 300 rows. A search from a checkpoint does not use terms.

Results with 6 seeds, for 4 problems with 5 columns and two terms:

| Version | Rounds | Recovered | Cycles |
|---|---|---|---|
| No terms | 40 | 4 of 24 | 778 G |
| No terms | 80 | 7 of 24 | 1407 G |
| 25 rounds for each term, sum after every 5 | 60 | 15 of 24 | 1249 G |
| 25 rounds for each term, one sum | 60 | 12 of 24 | 1565 G |
| 40 rounds for each term, sum after every 5 (selected) | 60 | 18 of 24 | 1378 G |

With 3 seeds and 40 rounds, all the problems went from 228 to 232 of 261, and
no problem lost a recovery.

Terms that share a column do not get separate searches. In a test outside the
library, sums of such terms recovered 0 of 12 runs of two problems, and the
usual search recovered 2 of 12.

### One round

1. Take a snapshot of the population (`Vec<Scored>`, cloned or behind
   `Arc`).
2. For each member index `i`, in parallel with rayon
   (`par_iter().enumerate()` inside a pool with `threads` threads): create a
   `ChaCha8Rng` from `derive(seed, round, i)`, pick a strategy, call
   `propose`, call `finish` on each result. Collect `Vec<Vec<Scored>>` in
   member order.
3. On the main thread, insert the results in member order, then in the
   order the strategy returned them.
4. Update the counters and return the report.

*(Changed later: the searches for the terms run one round at the same time
as step 2, and the searches for different terms run in parallel. They do
not read the population of the search for the output. Their sum is
inserted after step 3, so the result does not change. A round of a
problem with terms takes about a third less wall-clock time.)*

`derive(seed, round, i)` (`rng.rs`) mixes the three numbers with SplitMix64
into a 64-bit seed. No job reads anything that another job of the same round
writes, and insertion order is fixed, so the result does not depend on the
number of threads. `max_time` makes the number of rounds depend on the
machine; that is the only source of difference, and tests use `max_rounds`.

Test: the same seed with 1 thread and with 4 threads gives the same
population after 5 rounds (compare the model texts). A second test does the
same for a table with searches for terms, for 6 rounds.

## 8. Command line and files

```
autofit fit <table.csv> -o <column>... [options]
    -o, --output <column>       an output column (repeat for several)
        --ignore <column>       a column to leave out (repeat)
    -n, --population <n>        default 200
        --elite <fraction>      default 0.1
        --niche <similarity>    default 0.7
        --crowding <λ>          default 1.0
        --complexity <per-node> default 0.001
        --max-nodes <n>         default 60
        --weight <kind>=<w>     the weight of a strategy, e.g. fit=2 (repeat)
        --seed <n>              default 0
    -j, --threads <n>           default: all cores
        --rounds <n>            stop after n rounds
        --time <duration>       stop after e.g. 30s, 10m, 2h
        --target-loss <loss>    stop when the best loss is below it
        --holdout <fraction>    default 0
        --checkpoint <file>     write the population here (every 10 rounds and at the end)
        --resume <file>         start from a checkpoint
        --top <n>               print the best n models, default 1
autofit eval <model.txt> <table.csv> [-o <column>...]
    Prints each output of the model for each row as CSV. If the table has
    the output columns, also prints the loss of each output.
autofit completions <shell>
```

- At least one of `--rounds`, `--time` and `--target-loss` is required.
- Progress goes to stderr, one line per round (or every second, whichever is
  less frequent). The final models go to stdout in the model text format,
  each with a comment line that has its loss, score and node count.
- With `--holdout`, the search uses the other rows. The final answer is the
  elite member with the lowest score on the holdout rows, and both losses
  are printed. *(Open: confirm with the user that the holdout should choose
  the answer and not only be reported.)*
- Checkpoint file: the options that affect the search as `# key = value`
  comment lines, the round number, then every member in the model text
  format separated by blank lines. `--resume` reads the members, runs them
  through `finish` again and inserts them. Write to a temporary file and
  rename it, so that an interrupted write does not destroy the checkpoint.
- Errors print the `source()` chain to stderr and give a failure exit code.

*(Notes from milestone 4.)*

- The holdout is implemented as written: the answer is the elite member
  with the lowest score on the holdout rows. The open question above is
  still open.
- `--rounds n` with `--resume` runs `n` more rounds.
- The progress line has `kind jobs+inserted` for each strategy.
- minicas 0.5.0 could not parse the integers of large rational
  constants. minicas 0.5.1 fixes this, and the workaround is removed.
- Profile of a long run (1000 rows, one thread): 30% of the time was
  `ExprStats::collect` in `finish`, which only selects the log-scale
  constants. `Evaluation` now keeps a batch of at most 128 rows at equal
  distances for each output, and `finish` collects these statistics on it
  (except for a candidate with a trunk). 10 rounds went from 12.1 s to
  8.1 s. The next costs are the fit itself (about 35%) and the big-integer
  arithmetic of `fold` and `simplify` on fitted constants.

*(Changed later.)* A profile showed 42% of the time in the simplification,
and 26% in the arithmetic of its exact fractions. The simplification before
the fit and the simplification of the identity now get constants of 20
significant bits, which makes them about 40% faster. The simplification
after the fit keeps the exact constants. The sample batch now has 32 rows
instead of 128. Over 6 difficult problems and 16 seeds, the CPU time for one
round fell from 615 ms to 499 ms, and the search recovered 74 of 96 runs
instead of 68. A `simplify_probability` of 0.1 gave 486 ms and 65 runs, so
the default stays 0.25.

*(Early stop of the fit, added later.)* The joint fit made about 26
iterations for each candidate, and 79% of them decreased the loss by less
than 1e-4 of its value. The usual fit now stops at such an iteration. The
fit of the `Fit` strategy keeps the limit 1e-12. Over 6 difficult problems,
16 seeds and 40 rounds, with the limit for the joint fit and the limit for
the fit of one output:

| Joint fit | Fit of one output | CPU for one round | Recovered of 96 |
|---|---|---|---|
| 1e-12 | 1e-12 | 381 ms | 77 |
| 1e-4 | 1e-12 | 286 ms | 82 |
| 1e-4 | 1e-4 (selected) | 219 ms | 76 |
| 1e-3 | 1e-3 | 217 ms | 73 |

With 16 other seeds, 1e-12 and 1e-4 for the fit of one output recovered 76
and 79 of 96.

*(Changed with minicas 0.6.0.)* The joint fit uses `BlockEvaluator`, which
evaluates many rows together. The evaluators live for the whole fit, and
`set_column` replaces the values of the trunk expressions. The CPU time for
one round fell from 218 ms to 190 ms over the 6 difficult problems, and from
233 ms to 189 ms over 3 problems with several outputs. The number of
recovered seeds of each problem did not change.

*(Changed with minicas 0.6.1.)* The cancellation step of the simplification
(`cancel_by_expansion`) took about 40% of its time and changed the
expression in 0.06% of the passes. A simplification of the post-processing
now has this step with a probability of 0.1. The identity never has it,
because two equal candidates must get the same simplification. Over the 6
difficult problems, 16 seeds and 40 rounds:

| Version | Cycles for one round | CPU for one round | Recovered of 96 |
|---|---|---|---|
| minicas 0.6.0 | 0.691 G | 188 ms | 76 |
| minicas 0.6.1, always cancel | 0.621 G | 178 ms | 76 |
| minicas 0.6.1, probability 0.1 (selected) | 0.561 G | 157 ms | 80 |

The first two versions gave the same results. The number of cycles is a
better measure than the CPU time, which changes with the load of the
computer.

*(Added after milestone 7.)*

- After the fit, `finish` tunes the constants of the comparisons with
  `tune_thresholds`, fits again, and keeps the result if the loss is lower.
  The fit alone cannot change these constants. With 4 seconds per run on
  two problems with a condition, 44 of 48 runs recover the formula with
  this step and 36 of 48 without it.
- A short fit that discards bad candidates early is not useful. In 45000
  candidates of real searches, the fit is 37% of the time of `finish`. The
  rest is mostly the simplification and the score. A fit of 5 iterations
  with a cutoff that keeps 98% of the accepted candidates saves 3%.

## 9. The trunk (milestone 6)

- `Candidate.trunk` becomes non-empty. Trunk expressions use only inputs
  (no trunk-to-trunk references). At most `--max-trunk` (default 4).
- Evaluation: evaluate each trunk expression over the rows with a `Program`
  evaluator, and pass the columns to `Table::batch_for` as `extra`. If a
  trunk expression has no real value for some row, the candidate is invalid.
- The per-output strategies work without change on an output expression,
  because the trunk values are ordinary batch columns.
- **Joint fit** (`strategy/trunk.rs` or `evaluate.rs`): the parameters are
  the fittable constants of every trunk expression and every output. For
  one row and output `k`, the derivative of the residual with respect to an
  output constant is `backward.sensitivity(constant)`. For a constant `c` of
  `t_i` it is the sum over the `Var("t{i}")` nodes `v` in output `k` of
  `sensitivity_k(v) * sensitivity_ti(c)`. Scale each output's residuals by
  `1 / sqrt(variance_k)` so the objective is the candidate loss. Implement
  Levenberg-Marquardt over these residuals (normal equations with a damping
  term, dense Cholesky; the parameter count is small). Accept a step only
  if the loss decreases. `finish` uses the joint fit when the trunk is not
  empty, and the per-output fit otherwise.
  Test: `t0 = a * x + b`, `y1 = t0 * t0`, `y2 = 3 * t0`, data generated from
  known `a`, `b`; the fit recovers a loss below `1e-12`.
- Trunk strategies (each move is a kind with its own weight; until the
  split after milestone 7, one `Trunk` kind picked a move at random):
  - **Hoist**: find a subexpression with at least 3 nodes whose
    `StructureKey` occurs in two or more outputs (or twice in one). Move one
    copy to a new trunk entry and replace each occurrence with the trunk
    variable. The copies can have different constants; the joint fit then
    finds shared ones. Wrap each replaced occurrence as `c1 * t + c0` so
    that the outputs can keep different scales.
  - **Inline**: replace every use of a trunk variable with its expression
    and remove the entry.
  - **New**: add a trunk entry that is a random expression, and add
    `c * t` (c = 0) to a random output so that `Dependence` and the fit can
    use it.
  - **Mutate**: apply a random edit to a trunk expression.
  - **Drop unused**: remove trunk entries that no output uses. `finish` does
    this for every candidate too, and renumbers the entries.
- Identity already inlines the trunk (section 4), so nothing changes in the
  population.

*(Notes from milestone 6.)*

- The joint fit is in `joint_fit.rs`. It has no log-scale parameters. It
  accumulates `J^T J` and `J^T r` row by row and does not store `J`. A
  parameter with no effect gets a small term on the diagonal, so the
  damped matrix stays positive definite. If the joint fit finds no real
  value for a row at the start, `finish` discards the candidate.
- Hoist wraps each occurrence as `scale * t + offset` with the least
  squares fit of the values of the occurrence to the values of the trunk
  expression, not with `c1 = 1, c0 = 0`, which the simplification removes.
  An occurrence with the fit `(1, 0)` becomes `t`.
- New adds `t / 1024` (`c = 2^-10`) to the output, not `0 * t`.
- Drop unused is not a move: `finish` removes the unused trunk
  expressions of every candidate, before and after the fit, so a member
  never has one.
- `--max-trunk` (default 4) is `StrategyOptions.max_trunk`; `finish`
  discards a candidate with more trunk expressions.
- Hoist needs two subexpressions with the same structure key. On
  `y1 = (ab + 0.7c)^2`, `y2 = 3(ab + 0.7c) - 1`, the search fits both
  outputs exactly, but the two copies of `ab + 0.7c` get different forms
  (`ab + 7/10 c` and `3ba + k (c - m)`), so the full shared part does not
  become a trunk expression in 60 rounds. Members with a smaller trunk
  (`t0 = 0.7c`) do occur.

*(Added after milestone 7.)* The strategies also change trunk expressions.

- `Fit`, `Thresholds`, `Prune`, `Redundancy`, `Affine`, `Split`,
  `Dependence` and `Snap` change a random `Site` (`strategy/site.rs`): an
  output or a trunk expression, with equal probability. `Mutation` and
  `Crossover` still change an output, and `TrunkMutation` makes the random
  edits of a trunk expression.
- The table has no targets for a trunk expression, so the backward passes
  of the outputs give them. For one row, `G = sum_k g_k r_k / variance_k`
  and `H = sum_k g_k^2 / variance_k`, where `g_k` is the derivative of
  output `k` with respect to the trunk value and `r_k` is its residual. The
  target is `t + G / (H + m)` with the weight `H + m`, where `m` is 0.001
  of the mean of `H`. This is one damped Gauss-Newton step.
- A minicas `Batch` has no weights, so `Batch::resample` draws the rows in
  proportion to the weights. Every minicas function then works on a trunk
  expression without change.
- The targets are exact for an output that is linear in the trunk value,
  and first-order for other outputs. `finish` calculates the true loss, so
  a wrong target costs time but does not give a wrong score.

*(Added after milestone 7.)* `Share` (`strategy/similar.rs`) compares
values, not structures.

- It calculates the values of each output subexpression with at least 3
  nodes over at most 128 rows. Two subexpressions are similar if the square
  of their correlation is at least 0.9999, so one is an offset and a scale
  of the other. The strategy replaces similar subexpressions that do not
  overlap with `scale * t + offset`. `t` is an expression that the trunk
  has, or one of the subexpressions. The choice has a probability in
  proportion to the number of nodes that it saves.
- **Hoist** stays, because it also finds copies with the same structure and
  constants that are not yet equal.
- Measured on three problems with shared parts. From correct models that
  write the shared part in different forms, 12 rounds with `Share` give a
  better score in 20 of 36 runs and a worse score in 5. In searches from
  the seeds there is no detectable effect: 52 of 72 runs recover the
  formula with it and 56 of 72 without it. Batches of 24 to 32 runs gave
  opposite results, so a smaller batch cannot show a difference. The
  thresholds 0.9, 0.99 and 0.9999 gave no clear difference.
- Each kind was turned off in turn (50 runs each on five problems). The
  search is clearly worse without `Split` or `Dependence`. No kind makes
  it clearly better when it is off, so the default weights stay.
- Higher weights for `Split` and `Dependence` do not help. The best of four
  settings (4 and 8) solves 63 of 168 runs on new seeds, and the default
  weights solve 67 of 168.

## 10. Milestones

Each is one or more commits. Do not start a milestone before the previous
one passes its tests.

1. **Table and model files.** (done) `error.rs`, `table.rs`, `csv.rs`,
   `candidate.rs` (with an empty trunk, but the text format reads and writes
   trunk lines), `evaluate.rs`, `autofit eval`.
   Tests: CSV errors name the row and column; category detection; the model
   text round trip; the loss of a known model on a small table.
2. **Objective, identity, population.** (done) `objective.rs`, `identity.rs`,
   `population.rs`, with the tests listed in section 5.
3. **Single-thread search.** (done) `rng.rs`, `mutate.rs`, `strategy/` with `Fit`,
   `Prune`, `Dependence` and `Mutation`, `finish`, `search.rs` without
   rayon, `autofit fit` with `--rounds`.
   Tests: every mutation result type-checks and stays under `max_nodes`
   (1000 random edits from a fixed seed); `finish` discards invalid
   candidates; a search on `y = 3 * x + 2` reaches a loss below `1e-9`; a
   search on `y = x1 * x2 + x3` reaches a loss below `1e-6` within a fixed
   number of rounds.
4. **Threads and long runs.** (done) rayon, the determinism test of section 7,
   `--time`, `--target-loss`, `--weight`, progress lines, `checkpoint.rs`, `--resume`,
   `--holdout`, `--top`. Profile one long run and fix the largest cost.
5. **Remaining strategies.** (done) `Thresholds`, `Redundancy`, `Affine`, `Split`,
   `Snap`, `Crossover`, adaptive weights. One test per strategy on a table
   where that strategy is the obvious fix (for example `Split` on a step
   function, `Snap` on `2.9999 * x`).
6. **Trunk.** Section 9. (done)
7. **Recovery suite.** (done) `crates/core/tests/recovery.rs`: about ten synthetic
   problems with a known formula (polynomial, rational, piecewise, with a
   category, two outputs that share a subexpression, one with 1% noise).
   Each asserts on the loss, not on the expression. Mark the slow ones
   `#[ignore]` and run them in CI with `-- --include-ignored`. Add a
   criterion benchmark of one round on a 1000-row table.
   *(Done: 10 problems; the slow three are `rational`, `square_root` and
   `two_outputs_with_a_shared_subexpression`. All 10 pass in about 8 s on
   18 cores. `cargo bench -p autofit-core --bench round` measures about
   0.1 s per round with all cores.)*
   *(Extended later: 64 problems in `tests/problems/mod.rs`, each with its
   true model or a target for an approximation. 62 have a recovery test.
   The example `recovery_report` gives the recovery rate of each problem.
   Its `gap` column compares the score of the best model with the score of
   the true model. A new problem needs a gap that is not clearly negative.
   With a negative gap the objective prefers a different model, so the
   problem does not test the search.)*
   *(The `Ratio` strategy increased the recovery from 337 to 378 of 416
   runs: 52 problems, 8 seeds, 40 rounds. `rational`, `hypotenuse`,
   `pendulum`, `lorentz_factor`, `sum_of_velocities` and
   `product_with_a_ratio` went from 6 to 48 of 48. Not recovered with a
   useful rate: `three_outputs_with_a_shared_condition`.)*
   *(Forms 2, 3 and 4 of `Ratio` came later. Over 65 problems, 16 seeds
   and 40 rounds, the recovery went from 916 to 957 of 1040 runs with the
   weight 0.5, 965 with 1.0 and 966 with 1.5. The default is 1.0.
   `root_plus_variable`, `sum_of_two_ratios` and `line_plus_two_fractions`
   went from 0 to 16 of 16. `three_slopes` went from 13 to 9.)*

## 11. Rules for whoever implements this

- Follow `CLAUDE.md`. In particular: no `unwrap()` outside tests, an error
  enum per area, every random choice from a seeded generator, and tests of
  the search assert on the loss.
- A minicas function that returns an error for one candidate is not a
  failure of the search. Discard or keep the candidate as section 6 says,
  and count the event in the round report.
- Keep `autofit-core` free of printing, file access (except through
  `io::Read`/`io::Write` arguments) and `clap`.
- When this plan and the minicas API disagree, the API is right. Read the
  docs at <https://docs.rs/minicas-stats/0.6.2/minicas_stats/> or the source
  in `~/projects/minicas`, adjust, and note the change in this file.
- Update this file when a decision changes. Mark a finished milestone with
  "(done)" in its heading line.
