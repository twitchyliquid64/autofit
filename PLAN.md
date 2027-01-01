# autofit design

autofit reads a table of data and searches for
[minicas](https://docs.rs/minicas/0.10.0/minicas/) expressions that calculate
the output columns from the input columns. The search is a long-running,
multi-threaded evolutionary search. It keeps a population of candidates:
the best by score (the elite set) and others that are structurally
different from each other.

This document describes the design as it is now, and lists the open
questions. `EXPERIMENTS.md` has the measurements behind the decisions,
and the ideas that did not help. `CLAUDE.md` has the rules for the code,
the comments and the commits.

Update this file when the design changes. Record each new measurement in
`EXPERIMENTS.md`.

## 1. Principles

- All logic is in `autofit-core`. It does not print, does not read files
  (except through `io::Read` and `io::Write` arguments) and does not use
  `clap`. The library does not loop on time: the command line calls
  `Search::round()` until a limit is reached.
- The population ranks on a **score**: the loss plus a complexity
  penalty. The penalty is behind the `Objective` trait.
- Results are reproducible. The same seed and data give the same result
  for any number of threads (section 7).
- Use minicas from crates.io. Look for an algorithm in minicas before you
  write it. If minicas needs a change, stop and tell the user. When this
  document and the minicas API disagree, the API is right: adjust, and
  update this document.
- A minicas function that returns an error for one candidate is not a
  failure of the search. Discard or keep the candidate as section 6 says,
  and count the event in the round report.

## 2. What minicas gives us

Paths are under `minicas::` (`core`, `rules`, `stats`). `autofit-core`
re-exports `minicas`.

### The expression

- `core::ast::Node`: `Const`, `Var`, `Unary`, `Binary`, `Piecewise`, `Embed`.
  It parses from text (`"2 * x + 1".parse::<Node>()`) and prints with
  `Display`. Constants are exact rationals.
- Operators: `UnaryOp::{Negate, Abs, Sin, Cos}`; `BinaryOp::{Add, Sub, Mul,
  Div, Pow, Root, Min, Max, Rem, Cmp(..), PlusOrMinus}`. The operand of a
  sine or a cosine is in radians. `rem(a, b)` is `a - b * floor(a / b)`. There is **no** `exp` or `log`. autofit never
  generates `PlusOrMinus`, because it has two values.
- `Piecewise`: text form `{a if x < 1; otherwise b}`.
- `Embed`: a table with one expression per variant of an enumeration, text
  form `a[Yes: 2x, No: 1]`. This is how a model uses a category column.
- Navigation: `Node::iter()`, `children()`, `get(path)`, `get_mut(path)`,
  `variables()`, and `core::ast::NodeIndex` for pre-order node ids.
- `rules::simplify` folds constants and applies the rewrite rules.

### Data and evaluation

- `stats::Batch`: the columns, the categories and **one** target vector.
  It rejects NaN, infinity, unequal lengths and duplicate names.
- `stats::BatchTrace::collect(&node, &batch)`: one float evaluation of the
  whole batch, with the residuals.
- `stats::ExprStats::collect`: the statistics for each node. It is stale
  after any change to the expression.
- `stats::Program` and its evaluators: forward and backward passes for one
  row, and `BlockEvaluator` for many rows together.

### Algorithms we call

- `fit_constants` (Levenberg-Marquardt), `log_space_candidates`.
- `tune_thresholds`: moves the constants of comparisons, which have no
  gradient.
- `snap_constants`, `prune`, `redundant_directions`,
  `affine_corrections`, `residual_splits`, `dependences`, `health`.
- `StructureKey` and `StructureSignature`: a hash and a similarity that
  ignore the fitted constants.

A `stats::Proposal` is applied with `proposal.apply(&node)`.
`proposal.gain()` is the predicted or measured decrease of the loss.

minicas does not give us: more than one output, a trunk that the outputs
share, the joint fit of the trunk constants, random mutation and
crossover, the population, the round loop, threads, files and the
command line.

## 3. Crate layout

```
crates/core/src/
  lib.rs          re-exports, crate docs
  error.rs        the error enums (thiserror)
  table.rs        Table, Input, Output, Stem; conversion to Batch; the
                  slot batch; holdout split
  csv.rs          reads a Table from CSV text
  candidate.rs    Model, Candidate, Scored, the text format of a model
  evaluate.rs     Evaluation: per-output batches, samples, loss, validity
  expr.rs         functions on expressions that several modules use
  analysis.rs     the residuals and node statistics that a Scored keeps
  represent.rs    the rows of a table with many rows that the strategies use
  objective.rs    Objective trait, NodeCountPenalty
  identity.rs     CandidateKey, CandidateSignature
  population.rs   Population and the insertion rules
  rng.rs          seed derivation for (seed, round, member)
  mutate.rs       random expressions and random edits
  finish.rs       the common post-processing of a new candidate
  joint_fit.rs    Levenberg-Marquardt over the trunk and output constants
  linalg.rs       the dot product, the Cholesky solvers and the least
                  squares fit of a column to other columns (LinearFit)
  groups.rs       the input columns that act together
  terms.rs        the searches for the terms of an output
  search.rs       SearchOptions, Search, the initial population, rounds
  checkpoint.rs   writes and reads the population
  strategy/
    mod.rs        StrategyKind, the weights, the selection, Context
    site.rs       an output or a trunk expression to change
    sample.rs     the rows and the columns that the regressions use
    regression.rs least squares and greedy term selection
    shape.rs      the shapes that a strategy fits directly to the targets
    scan.rs       the scan of the shapes for the initial population
    power.rs      the power-law shape, with an exponent that is a fraction
    reshape.rs    Linearize and Step
    fit.rs thresholds.rs prune.rs redundancy.rs affine.rs split.rs
    dependence.rs ratio.rs pieces.rs shapes.rs snap.rs mutation.rs
    hinges.rs     a linear function plus a sum of hinges, a shape
    products.rs   a sum of products of different columns, and a ratio
                  of two such sums, two shapes
    waves.rs      a polynomial plus sines of a column, a shape
    remainders.rs a polynomial plus terms of a remainder, a shape
    crossover.rs trunk.rs similar.rs reuse.rs geometry.rs
    slots.rs      adds a slot sum to an output, or a shared slot expression
    slot_products.rs  adds the product of two slot sums to an output
  benches/round.rs                one round on a 1000-row table
  examples/recovery_report.rs     the recovery rate of each problem
  examples/profile.rs             where a search spends its time
  tests/problems/mod.rs           the synthetic problems
  tests/recovery.rs               one recovery test for each problem
crates/autofit/src/
  main.rs         clap definitions, dispatch
  fit.rs eval.rs  the commands
  error.rs        the error type and the source chain
```

## 4. Data model

### Table

- CSV with a header row. The caller names the output columns. Every other
  column is an input (`--ignore` removes a column).
- `--weight-column` names a column with the weight of each row (see
  "Loss and validity"). A weight is a finite number larger than zero. The
  column is not an input. A subsample and each part of a split keep the
  weights of their rows.
- A column name is a letter or `_`, then letters, digits and `_`, and
  minicas must read it as one variable (`true` is not a column name).
- A column where every cell parses as a finite `f64` is real. Any other
  input column is a category column. Its variants are the distinct cell
  texts in order of first appearance. An output column must be real.
- `Input` and `Output` are separate types. A `Table` can have no outputs,
  because `autofit eval` reads tables without the output columns.
  `Search::new` returns an error for a table with no outputs.
- Errors name the row and the column: an output column that is not real,
  an empty cell, a non-finite number, an unknown output name, no rows, no
  inputs, a column name that is not a valid minicas identifier, and a
  column name that is `t` followed by digits (reserved for the trunk).
- `Table::split(holdout_fraction, seed)` gives the holdout rows with a
  deterministic shuffle.
- A table can have slots (`Table::with_slots`, `--slots`). The caller
  names the stems. The slot columns of the stem `r` are the input columns
  `r1`, `r2`, ... up to the first number with no column. Every stem has
  the same number of slots, and its columns are all real or all category
  columns. The type of a category stem has each category of its columns.
  A stem is a valid column name that does not end with a digit and is
  not the name of a column. The slot
  columns stay input columns.
- `Table::slot_batch` has one sample for each slot of each row, with the
  samples of a row adjacent. It has a column for each stem, and each
  input column with the value of the row.

### Candidate and the model text

A `Candidate` has a trunk (`t0`, `t1`, ...) and one expression per output,
in table order. The constructor checks: one expression per output; a trunk
expression uses only input columns; an output uses only input columns and
existing trunk names. A `Model` is the text form without a table.
`Candidate::parse(text, &table)` parses and checks it.

```
t0 = x * y
y1 = 2t0 + 1
y2 = t0 / (z + 3)
```

One line per trunk expression, then one line per output. Lines that start
with `#` are comments. The round trip is exact.

A trunk expression that uses a stem of the table is a slot sum. Its value
for a row is the sum of its values for each slot of the row
(`Evaluation::trunk_values`). It can use the stems and the input columns.
An output cannot use a stem. The model text has no mark for a slot sum:
the table decides.

A trunk expression has a level (`trunk_levels`). It is of the slot level
if it uses a stem, or an earlier trunk expression of the slot level. A
trunk expression of the slot level can use each earlier trunk expression.
There, an earlier expression of the slot level means its value for the
slot, and an earlier expression of the row level has the same value for
each slot of the row. A trunk expression of the row level cannot use a
trunk expression. Several outputs can thus share one function of a slot:

```
t0 = el[H: 310, C: 420, O: 450] * (r - 1.1)
t1 = t0 * ux
t2 = t0 * uy
```

The batch of a trunk expression that uses earlier ones is the slot batch
with one more column for each of them. The new batch shares the
columns of the slot batch (`Batch::with_column`), so no column is
copied. A sample with no value in a used
expression has no value. `Candidate::new` refuses a trunk that is not
valid. A strategy can still make one from a valid candidate (an edit can
remove the last stem of an expression that uses the trunk). The
evaluation then returns `Invalid::TrunkUse` and the candidate is dropped.
`drop_unused_trunk` keeps a trunk expression that a used trunk expression
uses.

```
t0 = el[H: 310, C: 420, O: 450] * (r - 1.1) * ux
f1 = t0 + 12
```

`Candidate::new` and `predict` change each embedding of a model to the
type of its category column, or of its category stem, in the table
(`Model::for_table`). The entries match the categories by name, so a model
is valid for a table with the categories in a different order. A category
of the table that the embedding does not have gets the mean of the entries
of the embedding. An entry for a category that the table does not have is
removed. So a model from a subset of the rows is valid for the full table,
for `eval`, `refine` and `--resume`.

### Loss and validity

- The loss of one output is the mean squared error divided by the
  variance of its targets (1 if the variance is 0). A model that always
  gives the mean has a loss of 1. The loss of a candidate is the sum over
  the outputs. minicas `Loss::SquaredError` is half the squared residual,
  so the loss comes from the residuals and not from `mean_loss`.
- If the table has weights, the mean squared error, the mean and the
  variance are weighted: the loss of one output is
  `sum(w * r^2) / sum(w) / variance`. `Evaluation` keeps the weights with
  a mean of 1 over its rows. The loss on the holdout rows and the loss
  that `eval` prints are weighted also. The joint fit minimizes the
  weighted loss. The strategies and the minicas functions (`fit_constants`
  and the statistics for each node) do not use the weights: a strategy
  proposes an expression from all rows with the same weight, and the
  weighted loss accepts or rejects it. The subsamples of the fit take
  rows at equal distances and not in proportion to the weights. Section 10
  has the open question.
- A candidate is invalid if any output has no real value for some row, or
  the loss is not finite. The population never gets an invalid candidate.
- `Evaluation` builds the batches for each output once. All threads share
  it. It also keeps a sample of 32 rows at equal distances for the node
  statistics, and the subsample of the fit (section 6).

### Objective

`NodeCountPenalty`:
`score = loss * (1 + relative * size) + per_node * size`, with
`size = nodes + per_decade * decades`. The defaults
are `relative` 0.001 (`--relative-complexity`), `per_node` 1e-5
(`--complexity`) and `per_decade` 1 (`--constant-complexity`). `nodes` is the node count of the outputs plus the trunk,
with each trunk expression counted once. An embedding counts as 4 nodes,
and an entry of an embedding with no variable counts as 0, so a table of
constants over a category costs 4 for any number of variants. Each other
count of nodes is the same count (`expr::node_count`): the limit of the
size of an expression (`--max-nodes`), its default from the number of
columns, the limit of a mutation and of a crossover, the cost of a node
in the scan and in `Shapes`, the smallest size for `Reuse` and `Hoist`,
and the `nodes` of a printed model. The default
means "a node must decrease the loss by about 0.1%, and by at least
0.001% of the variance of an output". The value of `relative` comes from
the large tables: with 0.005 or more, the search returns constants for
the `md_all_k16` table, because a first slot sum has tens of nodes and
removes a few percent of the total loss of three outputs. The synthetic
problems recover a little less often than with 0.1 (547 and 564 of 606
runs).

`decades` is the size of the large constants
(`Candidate::large_constant_decades`): each constant with a magnitude
above 10 000 (`LARGE_CONSTANT`) adds the number of factors of 10 between
its magnitude and 10 000. The entries of an embedding count here. A
trunk expression and its uses can hold one scale two times
(`t0 = 100000 * x`, `y = 1/100000 * t0 * z`). The joint fit does not
change such a scale, and the random starts of `Fit` can make it larger.
A run on the molecule tables had 43 constants above 10 000, up to
754 000, in a trunk expression whose uses multiplied it by about 0.005.
With this part, the copy with the smaller constants has the better score,
and `Rescale` makes that copy. The part is not relative to the scale of
the data: a table whose outputs need constants above 10 000 pays for
them, and `--constant-complexity 0` turns the part off.

The relative penalty adapts to the noise. The loss of the best model is
about the variance of the noise. A node that fits the noise decreases
this loss by a small part, and a node of the correct structure decreases
it by a large part, for each amount of noise. A penalty that is the same
for each loss (0.001 before) was too large for noise of 1%: a correct
part with a few more nodes than its approximation did not have the better
score. A smaller penalty of this type was too small for noise of 10%: the
models had 19 to 40 nodes and fitted the noise. The strategies still use
a cost of 1e-3 for each node when they compare the expressions of the
shapes (`strategy/shape.rs`), and the search for a term uses a penalty of
0.002 with no relative part (`terms.rs`). Everything
that compares candidates uses the score.

### Identity

The key and the signature are computed from the outputs **with the trunk
inlined**, so a move of a subexpression into the trunk does not look like
a new structure. The identity never uses the random cancellation step of
the simplification, because two equal candidates must get the same key.

- `CandidateKey`: a hash of the `StructureKey` of each output.
- `CandidateSignature`: the `StructureSignature` of each output. The
  similarity of two candidates is the mean over the outputs.

## 5. Population

Options: `capacity` 200, `elite_fraction` 0.1, `niche_similarity` 0.7,
`crowding` 1.0. The population keeps the similarity of each pair of
members in a matrix, so an insertion computes `n` similarities.

`insert`, for a candidate that is simplified, fitted, valid and scored:

1. **Same structure.** If the key is present, keep the one with the lower
   score.
2. **Room.** If the population is not full, add it.
3. **Full.** Find the most similar member.
   - If the similarity is at least `niche_similarity`, the newcomer
     replaces that neighbour only if its score is lower.
   - Otherwise the newcomer is a new niche. The crowded score of a member
     is `score * (1 + crowding * max similarity to any other member)`. The
     victim is the non-elite member with the worst crowded score. The
     newcomer replaces it if its own crowded score is better.

The elites (the `ceil(elite_fraction * capacity)` members with the lowest
score) are immune in the new-niche case. Inside a niche, only the score
decides.

## 6. Strategies and the post-processing

Each member gets one strategy per round. The strategy returns new
candidates (`Offspring`), or none if it does not apply. Where a minicas
function returns several proposals, the strategy takes up to
`proposals_per_strategy` (3), with a probability in proportion to the
gain.

Many strategies change a random `Site`: an output or a trunk expression,
with equal probability. The table has no targets for a trunk expression,
so the backward passes of the outputs give them: one damped Gauss-Newton
step, with a weight for each row. `Batch::resample` draws the rows in
proportion to the weights, so every minicas function works on a trunk
expression without change. `finish` calculates the true loss, so a wrong
target costs time but does not give a wrong score.

A trunk expression of the slot level is a site too. Its batch is the slot
batch with one column for each earlier trunk expression, so a strategy
can use the stems and the earlier trunk expressions. The target and the
weight are for each slot of each row. The derivative of an output with
respect to the value of a slot has two parts: the derivative through the
sum over the slots, and the derivative through each later trunk
expression that uses the value (the chain rule, `Chain` in `site.rs`).
The target of a slot does not use the changes of the other slots of the
row, so each slot gets the whole error of the row, as in one step of the
fit of an additive model. The batch of the site has one sample for each
row of the table, drawn from the slots in proportion to the weights. A
trunk expression of the row level that a later trunk expression uses
gets its targets through the same chain rule. `Mutation`, `Slots` and
`SharedSlots` also make or change an expression of the slot level.

| Kind | Weight | What it does |
|---|---|---|
| `Fit` | 1 | Returns the member to fit with 200 iterations, and 2 copies with each constant multiplied by a random factor in `[0.5, 2]`, to fit from a different start. |
| `Thresholds` | 1 | `tune_thresholds`, the best proposal. |
| `Prune` | 1 | `prune`, all proposals. A second candidate replaces each embedding of constants, or of embeddings of constants, whose values over the samples differ by at most 10% of their largest magnitude with their mean (`flat_embeddings`). If there are two or more, a third candidate replaces one random embedding of them, because the data can need one. minicas `prune` gives no proposal for an embedding, and the fold removes an embedding only if its entries are equal. A fourth candidate removes each term of a sum whose values have at most 0.001 of the largest magnitude of the sum (`negligible_terms`): the fit makes the coefficient of a term with no use small, such as `1e-7 * t0 * t1`, and does not remove the term. The limits only select what to try, and the score decides. |
| `Redundancy` | 1 | For one redundant direction, replaces the constant with the largest weight with the neutral value of its operator (0 for `+` and `-`, 1 for `*` and for a divisor). |
| `Affine` | 1 | `affine_corrections`. |
| `Split` | 1 | At a node `v` and value `a` from `residual_splits`, replaces `e` with `{e + c1 if v < a; otherwise e + c2}`. |
| `Dependence` | 2 | `dependences` with each column as a regressor, each pair of category columns with the same variants (a shared table `e[a] + e[b]`), and a scale for each variant (`v * e[cat]`). |
| `Ratio` | 1 | `p / (1 + q)` or its square root from a linear regression; such a ratio fitted to the residuals; `l + root(r, 2)`; partial fractions. A forward selection with a beam of 3 picks 2 to 4 terms. It compares the selections of a ratio by the squared error of the ratio, and not by the linear regression, which a divisor near zero can satisfy. The part with roots (`root(x, 2)`, `root(x, 3)`, `root(x * z, 2)` in the terms) is only a shape of the scan and of `Shapes`. A ratio whose divisor leads with a product of two columns and not with 1 (`p / (x * z + q)`, for a divisor with no constant such as `a * d - b * c`) is also only such a shape. |
| `Pieces` | 0.2 | `q + max(d, 0)`, `q + min(d, 0)` or `q + {d if v < a; otherwise 0}`, with short polynomials `q` and `d`. A condition can be on one column, or on the sum, difference or product of two. A limit can have a column `w` as a factor. |
| `Shapes` | 1 | Replaces a part of an output or of a trunk expression with an unknown, finds its values with Newton's method, and fits the shapes of `Ratio`, `Pieces`, the power law, the scaled term `e[c] * g(x)`, the sum of hinges, the sum of products and the ratio of two sums of products to them. Orders the best result of each shape by its score on 25% of the rows that the fits do not use, and does not compare it with the output before the fit of the constants. For a trunk expression, the targets and the weights of the rows are those of the damped Gauss-Newton step (`trunk_targets`). |
| `Linearize` | 0.3 | Replaces a nonlinear operation with a linear function of an operand, if their squared correlation is at least 0.9. |
| `Step` | 0.3 | Replaces nested `min` and `max` with a condition, if it explains at least 90% of their variance. |
| `Snap` | 1 | `snap_constants`. The post-processing fits again, so a snapped constant stays only where the data fits it exactly. |
| `Mutation` | 4 | One random edit (below) of an output. If the candidate has a trunk, half of the uses edit a random trunk expression. The variables of the edit of an expression of the slot level are the stems, the input columns that are not slot columns, and the earlier trunk expressions. The variables of the edit of an expression of the row level are the input columns. An edit of a trunk expression chooses each real subexpression with the same probability. |
| `Crossover` | 1 | Replaces a random subtree with a subtree of the same output of another member. If the candidate has a trunk, half of the uses change a random trunk expression: the subtree comes from a random trunk expression of the other member with the same level. A subtree of an expression of the slot level can use only the trunk expressions before the changed expression. |
| `Hoist` | 0.2 | Moves a subexpression of at least 3 nodes whose structure occurs twice into a new trunk expression. Each occurrence becomes `scale * t + offset`. |
| `Share` | 0.2 | Replaces output subexpressions whose values have a squared correlation of at least 0.9999 with `scale * t + offset`, for one trunk expression `t`. |
| `Reuse` | 0.5 | For several outputs: makes one output a trunk expression, and writes each other output as a short sum, or a ratio of sums, of it and the input columns. |
| `Geometry` | 0.5 | For a table with points (columns such as `x1`, `y1`, `z1`): adds a distance, a norm or a dot product to the trunk, and a power of it to an output. Also a shared power `u = pow(c / t, m)` and `a0 + b * (u^2 + p * u)`, the form of the Lennard-Jones potential. |

| `Rescale` | 0.5 | For a member with a trunk. Changes that keep each value, so the strategy compares them by the score of the objective with the loss of the member, with no evaluation. It goes through the trunk expressions in their order and keeps each change with a better score. (1) Multiplies the trunk expression by a factor and each use by the inverse. The factor goes into the constants of the trunk expression (each term of a sum, one factor of a product, each entry of an embedding, each branch of a piecewise function, each operand of `min` and `max`). The factors are the inverse of a constant factor of a term of the trunk expression and a constant factor of a use (`exact_factors`), which remove one constant also if two uses have different factors, and each power from `10^-8` to `10^8` if the member has a constant above 10 000. (2) Moves the constant terms of the trunk expression to its uses: `t0 = x * z + 50`, `y = t0 - 48` becomes `t0 = x * z`, `y = t0 + 2`. A piecewise trunk expression gives the constant terms of its otherwise value. A constant term `c` of a slot sum adds `slots * c` to a use in an output, because each row has the same number of slots. |
| `Slots` | 4 | For a table with slots: adds a slot sum to an output. Fits each shape `c * f(s) * w` to the residuals by linear least squares. `c` is a constant, an embedding over a category stem, or an embedding over a category column of the row and a category stem. `f(s)` is `a`, `a * s`, `a / s`, `a + b * s`, `a + b / s`, `a / s^2` or `a / s^2 + b / s^6` for a real stem `s`. The last two decrease fast with `s`, for a table with many slots where a slot with a large `s` adds almost nothing. `w` is 1 or a second real stem. Chooses one shape at random, with the weight `gain / (1 - gain + 0.01)`, where `gain` is the part of the squared residuals that the shape removes. A shape with a gain below a quarter of the largest gain, or with more nodes than the limit, has the weight 0. |
| `SharedSlots` | 4 | For a table with slots and two or more outputs: adds one trunk expression `g = c * f(s)` of the forms of `Slots` and, for two or more of at most 4 random outputs, the sum of `g * w`. For each `g` and each assignment of a `w` or of no sum to each output, one least squares fit on at most 1000 rows gives the coefficients of `g` from the residuals of all the outputs, each divided by the variance of its output. The choice has the weight of `Slots`. |
| `SlotProducts` | 2 | For a table with slots: adds `c * ta * tb` to an output, where `ta` and `tb` are two new slot sums with no constant. `ta` is `1`, `s`, `1 / s`, `1 / s^2` or `1 / s^6` for a real stem `s` with no value near zero, times at most two other real stems. `tb` is the same with at most one other stem. `c` is a constant or an embedding over a category column of the row, from a least squares fit to the residuals for each product. The choice of the product is that of `Slots`. The product of two slot sums is a sum over each pair of slots, so it gives a term with the angle between two slots: the sum of `f(r) * ux * ux` times the sum of `g(r) * ux`, plus the products with `uy` and `uz` in the second place, is the sum over the pairs of `f(r_i) * g(r_j) * ux_i * cos(angle)`. The weight is not tuned yet (`--weight slot-products=0` turns the strategy off). |

The weights are in one table, `StrategyKind::default_weight`. A weight of 0
turns a strategy off, and `--weight kind=w` changes one. A member draws its
strategy from its own generator. If the strategy returns nothing, it draws
again from the other strategies. The weights change with small factors
(`STEP_FACTORS`) when the residuals of the member have a step.

### The sum of hinges (`strategy/hinges.rs`)

The shape is `c + w . x + s_1 * max(l_1, 0) + ... + s_K * max(l_K, 0)`,
with `K` from 1 to 3 and each `l_k` a linear function of at most 4
columns. It is only a shape of the scan and of `Shapes`.

- With the active rows of each hinge known (the rows where `l_k > 0`),
  the expression is linear in all its constants. The fit starts from
  random hinges (one column, or the sum or the difference of two columns,
  minus 0 or the value in a random row), and then repeats two steps: find
  the active rows, and solve the linear regression. It stops when the
  active rows do not change, or after 15 steps. Each `K` has 6 starts.
- The shape returns the fit with the smallest `K` whose loss is at most
  1e-8 on a quarter of the rows that the fit does not use. A sum of
  hinges approximates each smooth function, and an approximate shape
  takes places from the exact ones. A target that is linear gives no
  expression.
- If no `K` has such a fit, a second fit has one more value: `max(x_i -
  x_j, 0)` for two random columns. A hinge can then contain a hinge. The
  median of three columns and the largest of three columns need this:
  they are not a sum of hinges of linear functions.
- The expression has no term without an effect, each hinge has 1 as its
  largest coefficient, and a constant that is almost a fraction with a
  small denominator becomes that fraction. `s * max(l, 0)` is equal to
  `s * l + s * max(-l, 0)`, so the expression uses the sign of each hinge
  that gives the linear function with the fewest terms.
- The simplification does not write `a + max(b - a, 0)` as `max(a, b)`,
  so the expression has more nodes than a form with nested `min` and
  `max` (about 6 more for the range of three columns).

### The sum of products (`strategy/products.rs`)

- The shape is a constant plus terms `c * x`, `c * x * z` and
  `c * x * z * w`, where the columns of a term are different. A
  determinant has this shape. It is a shape of the scan and of `Shapes`.
- One linear regression on all such terms gives the constants, with at
  most 512 rows. It uses at most 9 columns (130 terms), and fewer if the
  rows are fewer than 2 for each term. If the table has more columns, the
  columns are a random selection.
- `Regression::pruned` then removes the terms whose removal increases the
  loss by at most a limit. Each step removes the half of these terms with
  the smallest increase, and the steps repeat until no such term is left.
  A step that removes all of them is wrong if the targets have errors,
  because terms that are almost equal each have a small increase. The
  limits are 1e-3 and 1e-6 of the variance of the targets, and each gives
  one expression.
- The shape returns no expression without a product, and no expression
  with more than 10 terms.
- For an output, the columns are the real input columns and the value of
  each trunk expression of the candidate (`Evaluation::batches`), as for
  each shape. A product can thus have a trunk expression as a factor. A
  trunk expression can use only the inputs, so the regression for a trunk
  expression has only the input columns.
- The forward selection of `Ratio` does not find these sums: its terms
  have no product of three columns, and a proposal has at most 4 terms.
- The second shape of the module is a ratio `p / (l + q)` of two such
  sums, with products of at most two columns. `l` is one term with the
  constant 1. The solution of two linear equations and a continued
  fraction have this shape. `y * l = p - y * q` is linear in the
  constants, so one regression for each term `l` gives `p` and `q`, and
  `Regression::pruned` removes the terms with no effect. The shape uses
  at most 6 columns (22 terms) and 192 rows.
- The shape returns the ratio with the smallest sum of its loss and the
  cost of its nodes, and only if the loss is at most 1e-3 of the variance
  of the targets. Without this limit, a ratio with many terms
  approximates each smooth function and takes the place of the
  expressions of the other shapes. A limit of 1e-8 has the same effect on
  exact data, but the shape then returns nothing for data with noise.
- If each target is positive, the shape also fits a ratio to the squares
  of the targets and returns `root(p / (l + q), 2)`.
- `approximate_ratios` returns at most 3 ratios with a loss of at most
  1e-2. Only `Shapes` uses them, and only as below.

### The sum of waves (`strategy/waves.rs`)

The shape is a polynomial of degree 2 plus terms `c * m * sin(w * v + p)`.
`v` is a column, and `m` is 1, a different column, its square or a
product of two different columns. The fit of the constants finds the
frequency `w` only from a start near the solution, so the shape searches
for it:

- For a known `w`, the term is `c1 * m * sin(w * v) + c2 * m * cos(w * v)`,
  which is linear in its constants. For each column `v` and each frequency
  of a list, one regression gives the sum of squares that the wave
  explains. The list has the frequencies with `k / 4` periods in the range
  of the column, up to 8 periods and at most one period for each 6 rows.
- The terms at present (the polynomial and the earlier waves) have an
  orthogonal basis (`Present`), so the regression for a frequency has only
  the terms of the new wave.
- A golden-section search moves `w` between the two adjacent frequencies
  of the list. A second wave comes from the same steps with the first
  wave in the regression. The shape then moves each frequency 3 times
  with the other wave in the regression, because the first frequency has
  an error if the regression does not have the second wave.
- The shape removes the terms that explain little, writes a sine and a
  cosine with the same wave and the same multiplier as one sine with a
  phase, and fits all constants. It returns an expression only if the
  squared error is at most 1e-3 of the variance.

The scan of the initial population fits the shape each time. `Shapes`
fits it with a probability of 0.15 (`WAVES_PROBABILITY`), because a wave
with a long period approximates a smooth part that has no sine.

### The sum with remainders (`strategy/remainders.rs`)

The shape is a polynomial of degree 2 plus terms of `u = rem(v + o, p)`:
`u`, `u^2`, `|u - p / 2|` and `u * w` for a different column `w`. `v` is
a column, `p` is a constant divisor and `o` is an offset. The loss is not
continuous in `p`, so the fit does not find it. The shape finds `p` from
the order of the rows:

- With the correct `p`, two rows with almost the same `rem(v, p)` have
  almost the same target. The shape sorts the rows by `rem(v, p)` and
  takes the differences of the targets of adjacent rows. A regression of
  these differences on the differences of each column removes the linear
  terms, such as `t / 2` in `t / 2 + 2 * rem(t, 3)`. The roughness is the
  sum of the squares of what stays, without the largest one, divided by
  the value of a random order. The largest one is the step where `u`
  returns to 0.
- The list of the divisors has `k / 4` periods in the range of the
  column, from 1.5 to 32 periods and at most one period for each 6 rows.
  If the smallest roughness of the list is more than 0.5, the column has
  no remainder. Most tables stop here, so the shape costs little.
- The roughness has many local minimums near the correct `p`. 4 steps
  look at 33 divisors each, in a distance that becomes smaller. The
  shape does this for the best divisor of the list and for 1/2 and 1/3
  of it, because the targets also repeat after 2 or 3 periods.
- The position of the largest step gives `o`. The shape tries each
  divisor and the simple number near it (a denominator of at most 4),
  each with this offset and with the offset 0. Whole-number columns
  give the same roughness for each divisor of an interval, and the
  simple number is then the correct one.
- One regression for each of these remainders gives the expression. A
  second remainder comes from the same steps on the targets minus the
  regression with the best first remainder. The shape returns an
  expression only if the squared error is at most 1e-3 of the variance,
  and fits all constants. The derivative of `rem(a, p)` for `p` is
  `-floor(a / p)`, so the fit makes `p` exact when each row is in the
  correct period.

The shape also has the terms `rem(v, w)` and `rem(v, w) / w` for two
columns, which need no search. The scan and each call of `Shapes` fit
the shape.

### The values that a part must have (`strategy/shapes.rs`)

`Shapes` replaces a part of an expression with an unknown and solves
`output = target` for the unknown in each row. Three rules make these
values correct enough for a shape that must be exact:

- A row where the derivative of the output with respect to the part has
  a step at the solution has the weight 0. If the output is `min(d, s)`
  and the target is `d`, each `s` that is at least `d` is a solution, and
  Newton's method stops at `s = d`. The row gives only a limit of the
  part. The strategy compares the derivative on the two sides of the
  solution.
- The other constants of the output were fitted with the present part,
  so they have errors if the present part is an approximation. For an
  output, the strategy first puts a polynomial of at most 5 columns (1,
  `x`, `x^2`, `x^3`, `x * z`) in the place of the part, fits all
  constants, and solves for the values of the part again with the new
  constants.
- If no shape is exact after this, the strategy takes the approximate
  ratios of two sums of products, fits all constants of the output with
  each one, and keeps a result only if it is exact. A ratio with the
  correct terms and small errors in its constants becomes exact in this
  fit.

If the strategy replaces a subexpression, the subexpression is with a
probability of 0.9 a large arithmetic subexpression: one with at least 4
nodes and with no limit, absolute value, condition or embedding. The
probability of such a subexpression is in proportion to its number of
nodes. With the relative penalty of the objective, the search
approximates an inner part with a polynomial that becomes larger in each
round, and this selection sends `Shapes` to that polynomial.

An expression with a loss of at most 1e-10 on the test rows is before
each other expression in the order of the proposals. The cost of the
nodes orders only the other expressions. The exact part often has more
nodes than an approximation before the simplification, and the strategy
proposes only the first 3 expressions.

### Random edits (`mutate.rs`)

- The subexpression that an edit changes comes from `focus.rs`
  (`SiteFocus`). By default, half of the choices take a subexpression with
  a probability in proportion to its curvature gain (`curvature_blame` of
  minicas, from the cached node statistics): the predicted decrease
  of the squared error from a change `c * v^2` of its value `v`, after an
  offset and a scale. The other half take each real subexpression with the
  same probability. `Shapes` chooses its part in the same way. The edits
  that need a special kind of node (a variable, an operation) choose
  uniformly.
- A random expression has leaves that are a real input (70%) or a constant
  in `[-2, 2]` (30%). Inner nodes are `+`, `-`, `*`, `/`, `pow` with an
  exponent in `{2, 3, -1}`, a square root, `abs`, `min` and `max`, each
  with the same probability, and `sin` and `cos` with a probability of 0.1
  each (`PERIODIC_PROBABILITY`), and `rem` with a probability of 0.05
  (`REMAINDER_PROBABILITY`). The divisor of a new remainder is a whole
  number from 2 to 12 (75%) or a real input (25%), because the fit does
  not find a divisor. An inserted subtree has a depth of at most 2.
- The edits each have a weight in `Edit::weight`: replace a subtree,
  change an operator, wrap in `abs` or a square, multiply or add a
  variable, change an exponent, wrap in an embedding, add a product of two
  variables, multiply by a linear function, multiply by an embedding of
  constants, wrap in `min` or `max` (`WrapLimit`), and replace `e` with
  `sin(c * e)` or `cos(c * e)` (`WrapPeriodic`). The fit changes the
  factor `c`, which sets the period. The shape of the waves
  (`strategy/waves.rs`) also adds a sine or a cosine. `WrapRemainder`
  replaces `e` with `rem(e, d)`, with a divisor as above. No edit only
  removes nodes: `Prune`, `Redundancy` and the simplification do this.
- A new constant is never 0, and a new factor, dividend or divisor is
  never 1 or -1 (`ConstantRole`), because the simplification removes
  `1 * e + 0`. A constant that `ReplaceSubtree` puts in the place of a
  whole subexpression has only the first rule, because the edit does not
  look at the operation above it. The
  entries of a new embedding are `e + (i+1)/4`, because the fold removes
  an embedding with equal entries.
- An edit never creates `PlusOrMinus` and never changes the selector of an
  `Embed`.
- The node limit `max_nodes` is 60, or 2 times the nodes of a sum with one
  term for each input column if that is more. `NodeGrowth::Slowing` starts
  the limit at 52 (or 1.5 times that sum) and increases it by 1 after 5
  rounds, then after 6 more, and so on.

### Common post-processing (`finish.rs`)

1. Replace each real input column that has one value in all rows with
   that value (`Evaluation::constant_columns`). Such a column has no
   information, and a regression can give it any coefficient. A table
   with slots has such columns: in the local frame of the molecule
   tables, `uz2` is 0 in each row. Fold, then simplify each expression,
   with the probability `simplify_probability` (0.35), and always if a
   column was replaced. The initial candidates always get it.
   This simplification uses constants rounded to 20 significant bits, and
   the cancellation step with the probability 0.1. Discard the candidate on
   an error. Remove the unused trunk expressions and renumber the trunk.
2. Discard the candidate if an expression has more than the node limit, or
   the trunk has more than `max_trunk` (16) expressions. The limit only
   bounds the cost of the joint fit. The penalty for each node, and not
   the limit, keeps the trunk small.
3. Fit the constants. Without a trunk: `fit_constants` for each output,
   Levenberg-Marquardt, 50 iterations (200 for `Fit`), log-scale
   parameters from `log_space_candidates`. With a trunk: the joint fit
   (below). The usual fit stops when an iteration decreases the loss by
   less than 1e-4 of its value. For a table with at least 1000 rows, the
   fit first runs on a subsample of the rows at equal distances (16 rows
   for each real input and each variant, at least 64, and at most a
   quarter of the table), then at most 10 iterations on all rows. If the
   fit returns an error, keep the unfitted expression.

   A large table has at least 32 768 samples. A sample is a row, or a
   slot of a row for a table with slots. For a large table, the stage on
   all rows uses a subsample of 8192 samples in place of all rows. The
   subsample has at least the rows of the subsample of the first stage
   (16 rows for each real input and each variant), so a wide table with
   16 slots gets more than 512 rows: the `md_all_k16` table has the
   width 274 and gets 4384 rows (70 144 samples).
   `Evaluation` has at most 8 such subsamples, at equal distances and
   with no row in common, and the search draws one for each new
   candidate. A new candidate starts from the constants of its parent,
   so the constants of the population get a few iterations on each
   subsample, as in a gradient descent with batches. An exact fit of one
   subsample is not useful, so the longer fit of `Fit` has the usual
   limits on a subsample. `Fit` runs the longer fit on all rows
   (`FitEffort::LongAllRows`) with the probability 0.25 for a table with
   at most 65 536 samples, and with `0.25 * 65 536 / samples` for a
   larger table, so the mean cost of these fits in a round does not
   increase with the table. The loss of a member always uses all rows. A
   table that is not large gets no random number for these choices.
   Each strategy makes its candidates from a part of the rows of a table
   with many rows (`represent.rs`). The rows are a number of rows at
   equal distances, plus rows for the categories. The first number is
   2048 for each variable, where the slot columns of a stem are one
   variable. The statistics below do not show if the rows are
   sufficient for a strategy to find a threshold or the shape of a
   wave, so the first number is from the recovery of the problems
   (`EXPERIMENTS.md`). The number becomes two times larger until the rows
   represent the table, and it is at most 65 536. The rows represent the
   table if the mean, the standard deviation and the correlations of the
   real variables and the outputs are within 0.05 of the values of all
   rows, and the values with 1% of the samples below and above are
   within 0.25 standard deviations. Each category of a category variable
   gets at least 64 samples, or all its samples: rows at equal distances
   have few rows of a category that is not frequent, and no practical
   number of them is sufficient, so rows with that category are added.
   A table with at most the first number of rows gives all rows. The
   statistics do not use the weights. `Evaluation::statistics` is the
   evaluation of these rows, with the variances of all rows, and
   it is the evaluation of the `Context` of the strategies. A member of
   the population keeps the residuals of these rows only
   (`Evaluation::for_statistics`). A job of a strategy holds a copy of
   each column and one value for each node and each row, so the time and
   the memory of a job do not increase in proportion to the rows of the
   table (`EXPERIMENTS.md`). This step then fits and scores each
   candidate as above, and the loss of a member always uses all rows.
   The `Fit` strategy does not use these rows: its fits are the fits of
   this step.
   A table with at least 32 768 rows also has chunks of 8192 rows
   (`Evaluation::chunks`). The joint fit on all rows, the values of the
   trunk expressions and the residuals of a candidate calculate each
   chunk on its own thread. The chunks depend only on the table, and the
   results are joined in the order of the chunks, so the result does not
   depend on the number of threads. The values and the residuals are the
   same as with no chunks. The sums of the joint fit have a different
   order, so its constants can differ in the last digits.
   If a row has no value, the error of its chunk gets the row of the
   table. The evaluation does not calculate all rows in one batch for
   the error, because that holds one value for each node and each row
   (`EXPERIMENTS.md`).
   `StrategyOptions::fit_method` selects the method of each of these
   fits. The default is Levenberg-Marquardt, as above. With
   `FitMethod::GradientDescent`, each fit is the gradient descent of
   `joint_fit.rs` on all constants of the candidate, also for a
   candidate with no trunk. The stages and their rows are the same. The
   usual fit has at most `steps` (8) steps, the stage after the fit on
   the subsample has at most 10 of them, and the longer fit of `Fit`
   has at most `long_steps` (32). The tolerances are the same. This
   method is an experiment (`EXPERIMENTS.md`).
4. Tune the thresholds of the comparisons, fit again, and keep the result
   if the loss is lower. The tuning uses the rows of the last stage of
   the fit of step 3: the subsample of a large table, except for a fit
   on all rows.
5. Simplify again with the probability `simplify_probability`, with exact
   constants. A fitted 0 or 1 can remove a term.
6. For a large table and a full population, score the candidate on the
   subsample of step 3 first. Discard it if that score is above 1.25
   times the largest crowded score of a member at the start of the round
   (`Population::score_limit`): the population accepts no candidate
   above that limit. `Events::screened` counts these candidates. The
   comparison of the losses in step 4 also uses the subsample.
   Evaluate on all rows. Discard the candidate if it is invalid. Score it, compute the
   signature and the `Analysis` (residuals and node statistics), and
   return a `Scored`.

After the fold and after each simplification, each constant whose
numerator and denominator both have more than 64 bits becomes the nearest
float. This keeps the constants and the text of the model short.
Coefficients use `Coefficients::Whole`, so `1/2 * e` stays a factor and is
not written as `e / 2`. The fit of a divisor can diverge.

### The joint fit (`joint_fit.rs`)

The parameters are the fittable constants of every trunk expression and
every output. The derivative of an output with respect to a trunk
constant is the chain rule through the `t{i}` variables. The residuals of
each output are scaled by `1 / sqrt(variance)`, and the squared residual
of a row is multiplied by the weight of the row if the table has weights,
so the objective is the loss of the candidate. Levenberg-Marquardt accumulates `J^T J` and `J^T r`
row by row with `BlockEvaluator`, solves with a Cholesky factorization
that uses the zeros of the matrix (`solve_sparse_cholesky`, below), and
accepts a step only if the loss decreases. A parameter
with no effect gets a small term on the diagonal. There are no log-scale
parameters.

The evaluator of a slot sum runs on the slot batch. The value of a row is
the sum of the values of its samples, and the derivative with respect to
a constant is the sum of the derivatives of its samples. One constant of
a slot sum is one parameter, so the slots cannot get different constants.

A constant of a trunk expression changes each later trunk expression that
uses it. The fit keeps, for each trunk expression, the derivatives of the
value of each row with respect to its own parameters and the parameters
of each expression that it uses. An expression of the slot level that a
later expression uses also keeps the derivatives of each sample. The
evaluator of the later expression gives the derivative with respect to
each use (`BlockEvaluator::with_sensitivities`), and the chain rule gives
the derivatives of the sample.

The fit keeps only the derivatives that are not 0 (`Derivatives`): a
list of the parameter and the derivative for each row or sample. A
sample selects one entry of an embedding, so a row of a model with
embeddings has a derivative for few of the parameters. The memory is in
proportion to the number of these derivatives, and not to the number of
rows times the number of parameters. The gradient of a residual is a
list of the same kind (`Sparse`). If it has a value for at most a quarter
of the parameters, the sums of `J^T J` and `J^T r` go over these
parameters only, so the cost of a row is in proportion to the square of
their number. The two loops give the same sums. `J^T J` has only the
values up to the diagonal. For a table with chunks, the threads
calculate one group of chunks at a time, with one chunk for each thread,
and the sum is in the order of the chunks. The memory has the normal
equations of one group, and the result does not depend on the number of
threads.

Two entries of an embedding over a category of the row, for two
different variants, have no row in common, so their value in `J^T J` is
0. `solve_sparse_cholesky` (`linalg.rs`) uses these zeros. For a matrix
with 64 rows or more, it puts each group of connected parameters
together and the dense parameters last (`sparse_order`): two parameters
are connected if their value in the matrix is not 0, and a parameter
with a value for more than a quarter of the parameters is dense. The
factor of each row then starts at its first value that is not 0
(`envelope_cholesky`), so the cost is the sum of the costs of the groups
plus that of the dense rows, and not the cube of the number of
parameters. A matrix with no zeros has the same cost as before, and a
matrix with fewer than 64 rows has the same solution to the last bit.

The gradient descent (`gradient_fit`) uses the same problem, evaluators
and chunks. A step calculates the loss, `J^T r` and the diagonal of
`J^T J` with one backward pass (`Gradient`), so the cost of a row is in
proportion to the number of its derivatives, and there is no matrix. The
direction of the step is `J^T r` with each value divided by its value on
the diagonal. A learning rate thus has no unit, and the learning rate 1
is exact for a linear constant that shares no row with a different
constant. The step calculates the loss for each learning rate of
`GradientOptions::rates` (1, 1/4, 1/16, 1/64) with one forward pass
each, and uses the one with the lowest loss. The fit stops if no
learning rate decreases the loss. There are no log-scale parameters and
no momentum.

## 7. The search (`search.rs`)

### Initial population

For each output: a constant; `a * x + b` for each real input; the sum of
`a_i * x_i` over all real inputs plus `b`; an embedding of constants for
each category input. A seed candidate uses the same kind of seed for each
output. Then 3 random mutations of random seeds, until the population has
`capacity / 2` members or 10 × capacity attempts are used. The scan of the
shapes (`strategy/scan.rs`) adds at most 6 candidates. It fits each shape
of `Ratio` and `Pieces`, the power law, the sum of hinges and the sum of
products to the targets, and also tries to remove an outer
operation (a power with one of 8 exponents, such as 1/2, 3/2 or -1, or a
product or quotient with a column). It
accepts only a loss of at most 1e-6 on the 25% of the rows that the fit
does not use. For a table with more than 16 384 rows, the scan uses 16 384
rows at equal distances in the table, because its time is in proportion
to the number of rows.

The post-processing of the seeds, of the mutations and of the scanned
candidates runs on the threads of the search. A batch of mutations has
one candidate for each free place up to `capacity / 2`, so the generator
gives the same numbers as with one candidate after the other. The scan
has one unit of work for each shape and each outer operation of an
output. Each unit has its own generator, with a seed from the generator
of the start in the order of the units, and the threads of the search run
the units. The initial population does not depend on the number of
threads.

### The terms of an output

The output is often a sum of terms with different columns, such as
`f(a, b) + g(c, d)`. `Search::new` finds such terms from the data
(`groups.rs`), and a smaller search then finds each term (`terms.rs`).

1. Kernel ridge regression on at most 300 rows estimates the output from
   all the columns. If the leave-one-out loss is more than 0.1, the search
   does not use terms.
2. For each pair of columns, a sum of two functions, each without one of
   the columns, estimates the output. The columns act together if this
   estimate is worse.
3. Columns that act together, directly or through other columns, are in
   one group. If there is one group, the search does not use terms.
4. The part of a group is the output minus the estimates of the other
   groups.
5. The search for each term has a population of at most 100 members, a
   penalty of 0.002 for each node and no trunk. It runs one round in each
   of the first 40 rounds of the main search. After every 5 rounds, the
   main search inserts the sum of the best terms.

This applies to a table with one output, 3 to 8 real inputs, no category
inputs and at least 100 rows. A search from a checkpoint does not use
terms.

### One round

1. Take a snapshot of the population.
2. For each member `i`, in parallel with rayon: create a `ChaCha8Rng` from
   `derive(seed, round, i)` (SplitMix64), select a strategy, propose, and
   `finish` each result. At the same time, each search for a term runs one
   round. These searches do not read the main population.
   A candidate with a fit on all rows of a large table
   (`FitEffort::LongAllRows`) does not get its `finish` in the job. The
   job draws the settings of the `finish`, so the random numbers are the
   same. After the jobs, these candidates run in groups, in the order of
   the jobs. The estimates of the memory of the fits of a group
   (`all_rows_fit_bytes`) have a sum of at most
   `SearchOptions::memory` (`--memory-limit`, default 32 GiB), and a
   group has at least one candidate. The candidates of a group run at
   the same time, and each fit calculates the chunks of the table on the
   threads of the search. The limit does not change the result. It does
   not include the table and the other work of a round. The estimate has
   one value for each sample and each column that an expression uses,
   plus 2 values for each sample, and `J^T J` for the current constants,
   the next constants, the solution and each chunk of a group of chunks.
3. On the main thread, insert the results in member order, then in the
   order the strategy returned them. Then insert the sum of the terms.
4. Return the `RoundReport`: the best loss and score, the population size,
   and for each strategy the jobs, the insertions, the events and the time
   of each step.

`JobAllocation::Elite` (`--elite-jobs N`, `--elite-pressure P`) is an
option for step 2, and it is not the default. The round has the same
number of jobs. Each elite member has `N` jobs. A random selection of the
other members has the other jobs, with replacement and with the weight
`(lowest / score) ^ P`, where `lowest` is the lowest score of these
members. The generator of the selection comes from the seed and the
round. The option lost on the test problems (`EXPERIMENTS.md`, "More
jobs for the elite members"). In one run of the user on a large table it
gave a lower loss in fewer rounds, and the best member changed more
often. Open question: when the option must be the default, for example
for a large table or after rounds with no change of the best score.

No job reads anything that another job of the same round writes, and the
order of insertion is fixed, so the result does not depend on the number
of threads. Two tests check this, one with terms.

## 8. Command line and files

```
autofit fit <table.csv> -o <column>... [options]
    -o, --output <column>       an output column (repeat for several)
        --ignore <column>       a column to leave out (repeat)
        --weight-column <column> the weight of each row in the loss
        --slots <stem,...>      the stems of the slot columns
    -n, --population <n>        default 200
        --elite <fraction>      default 0.1
        --niche <similarity>    default 0.7
        --crowding <λ>          default 1.0
        --complexity <per-node> default 0.00001, a part of the variance
        --relative-complexity <per-node>
                                default 0.1, a part of the loss
        --constant-complexity <nodes>
                                default 1, the nodes that a constant counts
                                as for each factor of 10 above 10000
        --max-nodes <n>         default 60, or more for a wide table
        --max-trunk <n>         default 16
        --elite-jobs <n>        the jobs of each elite member (default: one
                                job for each member)
        --elite-pressure <p>    default 3, with --elite-jobs
        --weight <kind>=<w>     the weight of a strategy (repeat)
        --fit-method <lm|gradient>  default lm
        --gradient-steps <n>    default 8
        --gradient-long-steps <n>  default 32
        --gradient-rates <r,...>  default 1,0.25,0.0625,0.015625
        --seed <n>              default 0
    -j, --threads <n>           default: all cores
        --memory-limit <size>   the memory of the fits on all rows at the
                                same time, e.g. 500M, 32G, none; default 32G
        --rounds <n>            stop after n rounds (n more with --resume)
        --time <duration>       stop after e.g. 30s, 10m, 2h
        --target-loss <loss>    stop when the best loss is below it
        --holdout <fraction>    default 0
        --checkpoint <file>     write the population every 10 rounds and at the end
        --resume <file>         start from a checkpoint
        --top <n>               print the best n models, default 1
autofit eval <model.txt> <table.csv> [-o <column>...] [--slots <stem,...>]
             [-j <threads>]
autofit completions <shell>
```

- At least one of `--rounds`, `--time` and `--target-loss` is required.
  `--time` makes the number of rounds depend on the machine. Tests use
  `--rounds`.
- Progress goes to stderr, one line per round or per second, with
  `kind jobs+inserted` for each strategy. The final models go to stdout in
  the model text format, each with a comment line that has its loss, score
  and node count.
- With `--holdout`, the search uses the other rows. The answer is the
  elite member with the lowest score on the holdout rows, and both losses
  are printed.
- A checkpoint has the options that affect the search as `# key = value`
  comment lines, the round number, then each member in the model text
  format. `--resume` folds the constants of each member and evaluates
  it, and does not run `finish`, so the members do not change. If the
  population then has fewer members than half its capacity, random edits
  of the members fill it to half its capacity, as at the start of a new
  search. A round has one job for each member, so without this step a
  search from one model can only double its population in each round. The file
  is written to a temporary file and renamed. A checkpoint does not have
  the stems, so `--resume` needs the same `--slots`.
- Errors print the `source()` chain to stderr on one line
  (`error: message: cause`) and give a failure exit code.
- `eval` calculates ranges of 8192 rows on the threads of `-j`. It prints
  a warning for an output that has no loss because the model has no real
  value for a row.

### `autofit refine`

```
autofit refine <model.txt> <table.csv> -s <kind>[=<w>]... [options]
    -s, --strategy <kind>[=<w>] a strategy to use (repeat); no other
                                strategy runs
        --rounds <n>            default 20
        --time <duration>       stop after e.g. 30s
        --ignore, --weight-column, --slots, --complexity,
        --relative-complexity, --constant-complexity, --fit-method,
        --gradient-steps, --gradient-long-steps, --gradient-rates,
        --seed, --threads, --top  as for `fit`
    -n, --population <n>        default 50
        --max-nodes <n>         default: the nodes of the model, at least 60
```

The command starts a search from one model (`Checkpoint::of_candidate`,
`Search::resume`), so the model gets no fit and no simplification at the
start. Random edits of the model fill the population to half its
capacity before the first round (see `--resume`). A round has at least one job for each place of the
population (`StrategyOptions::min_jobs`), so a small population gives
several jobs to each member and the first rounds use each thread. The weights of the strategies that are not selected are 0. The
limit of the nodes is constant (`NodeGrowth::Constant`) and not below the
size of the model, and `max_trunk` is not below its trunk, so a change of
a large model is not discarded. The output columns of the table are the
outputs of the model.

## 9. Tests and tools

- Unit tests in each module. Each strategy has a test on a table where it
  is the obvious fix, and a test of the cases where it does not apply.
- `tests/problems/mod.rs` has the synthetic problems, each with its true
  model or a target for an approximation. `tests/recovery.rs` has one test
  for each problem that the search recovers. The slow ones are
  `#[ignore]`; run them with `-- --include-ignored`.
- `ladders()` has families of problems of the same form and an increasing
  size: products of adjacent columns, polynomials with spread roots,
  zigzags and continued fractions.
- A new problem needs a `gap` (from `recovery_report`) that is not clearly
  negative. With a negative gap the objective prefers a different model,
  so the problem does not test the search.
- `examples/recovery_report.rs` gives the recovery rate of each problem,
  and can change the weights, the simplification, the penalty, the rows
  and the first seed. `examples/profile.rs` gives the time of each
  strategy, each step of `finish` and each phase of a round.
- `benches/round.rs` measures one round on a 1000-row table.

## 10. Open questions and next steps

- Confirm with the user that the holdout must select the answer, and not
  only be reported.
- The weights of the rows (`--weight-column`) have an effect on the loss
  and on the joint fit only. The least squares fits of the strategies,
  minicas `fit_constants` and the statistics for each node do not use
  them. Measure on a table with many rows of a small weight and large
  errors if the proposals from the unweighted fits make the search slow.
  Weights in `fit_constants` and in the statistics need a change in
  minicas.
- `Hoist` needs two subexpressions with the same structure key. On
  `y1 = (ab + 0.7c)^2`, `y2 = 3(ab + 0.7c) - 1`, the two copies get
  different forms, so the full shared part does not become a trunk
  expression in 60 rounds.
- Hard problems: `lennard_jones_pair` recovers with 6 of 32 seeds, and
  `three_slopes` with about 70% of seeds. `ratio_with_a_root_in_the_divisor`
  and `two_outputs_with_a_shared_ratio` recover with 2 and 3 of 8 seeds.
- The periodic problems (`periodic()`): 9 of 12 recover with each seed.
  `wave_with_a_decreasing_amplitude` (`cos(2 * x) / (1 + x)`) recovers
  with 6 of 16 seeds: the shape of the waves has no ratio, and the search
  approximates the table with two sines. `product_of_two_waves` and
  `sine_of_a_ratio` recover with 8 and 12 of 16 seeds: the operand of a
  wave of the shape is one column, and a multiplier is not a wave.
- The problems with a remainder (`remainders()`): 16 of 18 recover with
  15 or 16 of 16 seeds. `remainder_of_a_ratio` (`rem(a / (1 + b), 2)`)
  does not recover: the dividend of the shape is one column plus an
  offset. `sawtooth_in_a_ratio` recovers with 12 of 16 seeds.
- A sine with a long period is in the best model of some problems that
  have no sine. It approximates a smooth part, as a polynomial does.
- Most problems recover with each seed in one or two rounds, so they only
  detect a regression. To compare versions of the search, use the problems
  that do not always recover and the ladders: the largest size that
  recovers, and the number of rounds for the sizes below it.
- Slot sums (sections 4 and 6), the next steps:
  - A model for the table of molecular forces can have a very large error
    for a few rows that are outside the range of the rows of the search
    (`EXPERIMENTS.md`). The search has no check for this. `--holdout`
    selects the answer from the elite members by their score on rows
    that the search does not use. This is the only protection. Not
    decided: a check during the search.
  - `Hoist` and `Share` do not move a common factor of two slot sums into
    one shared expression. `SharedSlots` makes a shared expression from
    the start. The gain of a later change is small in the score: an
    entry of an embedding counts as 0 nodes.
  - The target of a slot has the whole error of the row. A target that
    divides the error between the slots of the row gave the same models
    in 10 rounds on the `md_all_k16.small` table (`EXPERIMENTS.md`).
    Not tested: a long run, where more members have a trunk expression
    of the slot level.
  - A weight column for each slot (0 or 1), for a table where the number
    of neighbours changes from row to row. Until then,
    `scripts/md_local.py --small pad` fills the slots that a small
    molecule does not have with the element `X`, the distance 100 and a
    unit vector of 0. A slot sum with no factor `ux`, `uy` or `uz` is not
    0 for such a slot. The forms that decrease with the distance are
    almost 0 there, and an embedding over `el` has an entry for `X`, so
    the padding is sufficient for these tables. The change has a cost:
    each place that adds over the slots must use the weight (the
    evaluation, the joint fit, the targets of a slot, `Slots`,
    `SharedSlots`, `SlotProducts` and `Rescale`).
  - `SlotProducts` gives a term with the angle between two slots as a
    product of two slot sums. Its weight (2) is not tuned, and its gain
    on test rows is not shown (`EXPERIMENTS.md`). A coefficient of a
    product for each `el0` and each `el` has too many constants: test
    rows get a very large error. A function of the distance between two
    slots needs a sum over pairs of slots, which the model text does not
    have.
  - The identity inlines a slot sum into the outputs, as it inlines each
    trunk expression. The key and the signature do not show that the part
    is a sum over the slots.
- The fit of a model with many constants. The fit is Levenberg-Marquardt
  on the normal equations. Done (section 6, the joint fit, and
  `EXPERIMENTS.md`): the fit keeps only the derivatives that are not 0,
  adds a row to `J^T J` over its parameters with a derivative, sums the
  chunks in groups, and solves with a Cholesky factorization that uses
  the zeros of the matrix. With `P` constants, `N` samples and `d`
  constants with a derivative for one row, an iteration now has a time
  in proportion to `N * d^2`, and the memory of the derivatives is in
  proportion to `N * d`. Before, they were `N * d * P` and `N * P`. A fit
  of 3744 constants in embeddings over `el0` and `el` takes 2 s on a
  subsample of 4384 rows, and took 87 s. On the `md_all_k16.small` table,
  the joint fit has 1% of the time of the first 12 rounds, before and
  after. A fit on all rows of 293 604 rows with a shared expression of
  the slot level takes 7 s and adds 0.7 GB for two fits at the same
  time; it took 34 s and added 4 GB. What remains:
  1. A run on the full `md_all_k16` table on a computer with 200
     threads had peaks above 480 GB (`EXPERIMENTS.md`). Three causes
     are removed: the second evaluation of a candidate with no value for
     a row, the statistics of the strategies on all rows (section 6,
     step 3), and several fits on all rows at the same time (section 7,
     the memory limit). Not measured after these changes: a run on the
     full table on that computer. What remains for each thread: a fit on
     a subsample holds about 3 copies of `J^T J`, which is in proportion
     to the square of the number of constants (0.17 GB for 3744
     constants). A matrix that keeps only the values that are not 0
     removes most of that. A minicas `Batch` owns its columns, so
     `Evaluation::batches` copies the table for a candidate with a
     trunk. A batch that borrows the columns needs a change in minicas.
  2. Not planned, because no measurement shows a use: the sum of each
     sample into `J^T J` at the time of its calculation (a
     `BlockEvaluator` runs all rows of its batch, and the lists of the
     derivatives are short), the exact solution of the linear constants
     (the fits of the search stop after 2 iterations in the median, and
     the solution of the equations is 14% of an iteration with 3744
     constants).
  3. A fit of the first order is an option (`--fit-method gradient`,
     section 6). It does not replace Levenberg-Marquardt
     (`EXPERIMENTS.md`): on the k5 table it has 30% of the cost of a
     round and a higher loss at the same cost, and in a run of the user
     on the computer with many threads its loss stayed at 1.90 while
     Levenberg-Marquardt reached 1.61. Not tested: the gradient descent
     as one more fit for a part of the candidates.
