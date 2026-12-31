# autofit

A command-line tool that fits an expression to a table of data. Each row of
the table gives the values of the input variables and the value of the
output. autofit runs an evolutionary search for a
[minicas](https://crates.io/crates/minicas) expression that calculates the
output from the inputs.

## Use

```sh
# Search for a model of the column `y` for 30 seconds, and print the best
# model.
autofit fit data.csv -o y --time 30s

# Two outputs, a limit on the rounds, a checkpoint, and 20% of the rows
# kept out of the search to select the answer.
autofit fit data.csv -o y1 -o y2 --rounds 500 --checkpoint run.txt --holdout 0.2

# Continue from the checkpoint for 200 more rounds.
autofit fit data.csv -o y1 -o y2 --resume run.txt --rounds 200

# Print the value of each output of a model for each row, and the loss if
# the table has the output columns.
autofit eval model.txt data.csv

# The same with 4 threads.
autofit eval model.txt data.csv -j 4

# Improve one model with only the strategies `prune`, `fit` and `rescale`,
# and print the best result.
autofit refine model.txt data.csv -s prune -s fit -s rescale --rounds 20
```

`refine` starts a search from one model. Only the strategies of
`-s`/`--strategy` run (`-s fit=3` gives a strategy the weight 3), and a
new model stays only if its score is better. The output columns are the
outputs of the model. Give the table options of the search that made the
model (`--slots`, `--ignore`, `--weight-column`) and its score options
(`--relative-complexity`, `--complexity`, `--constant-complexity`). The
model is not fitted or simplified at the start: select `fit` for that. A
strategy changes a random expression of the model in each use, so one
round does not try each expression.

### The table

The table is CSV with a header row. A column where every cell is a number
is a real input. Any other input column is a category column, and the
model can use it in an embedding such as `colour[Red: 1, Green: 2x]`.

- A column name is a letter or `_`, then letters, digits and `_`, such
  as `x`, `speed2` or `r_ij`. It must not be `true` or `false`. The names
  `t0`, `t1`, ... are reserved for the trunk expressions of a model.
- A model does not need the categories of the table in the same order,
  and it can come from a table with fewer categories. For a category that
  an embedding does not have, `eval`, `refine` and `--resume` use the mean
  of the entries of the embedding. `eval` prints a warning for each such
  category. A search on a table with fewer categories removes the entries
  of the other categories from the model.
- `-o` names an output column. An output column must be real.
- `--ignore` leaves a column out.
- `--weight-column` names a column with the weight of each row. The loss
  is then the weighted mean of the squared errors, so a row with a small
  weight (for example, a measurement of lower quality) has a small effect
  on the search. A weight is a number larger than zero. Only the ratios
  of the weights have an effect. The column is not an input. `eval`
  accepts the same option and then prints the weighted loss.
- A cell must not be empty, and a number must be finite.

### Slots

Some tables describe a set of similar things in each row, such as the
neighbours of an atom. Each thing has the same columns, with a number at
the end of the name:

```csv
el0,el1,r1,ux1,el2,r2,ux2,el3,r3,ux3,f
C,H,1.09,1.00,H,1.09,-0.25,O,1.41,-0.39,22.3
```

Here `el`, `r` and `ux` are *stems*, and each row has 3 *slots*. Name the
stems with `--slots`:

```sh
autofit fit atoms.csv -o f --slots el,r,ux --time 5m
autofit eval model.txt atoms.csv --slots el,r,ux
```

A trunk expression of the model can then use a stem as a variable. Such a
trunk expression is a *slot sum*: its value for a row is the sum of its
values for each slot of the row.

```
t0 = el[H: 310, C: 420, O: 450] * (r - 1.1) * ux
f = t0 + 12
```

For the row above, `t0` is `310 * (1.09 - 1.1) * 1.00 + 310 * (1.09 - 1.1)
* -0.25 + 450 * (1.41 - 1.1) * -0.39`. One small expression thus applies to
every slot, and the search does not have to find it again for each slot.

A trunk expression that uses a stem can also use the trunk expressions
before it. There, the name of an earlier slot sum means its value for the
slot, not the sum. Several outputs can thus share one function of a slot:

```
t0 = el[H: 310, C: 420, O: 450] * (r - 1.1)
t1 = t0 * ux
t2 = t0 * uy
fx = t1 + 12
fy = t2 - 3
```

`t1` is the sum over the slots of `t0 * ux` and `t2` is the sum of `t0 *
uy`. An output that uses `t0` gets the sum of `t0` over the slots.

- The slot columns of the stem `r` are `r1`, `r2`, ... up to the first
  number with no column. Every stem must have the same number of slots.
- The columns of one stem are all real or all category columns. A
  category stem has each category of its columns.
- A stem follows the rule for a column name. It must not end with a
  digit, and it must not be the name of a column. The stem `r_` has the
  slot columns `r_1`, `r_2`, ...
- The slot columns stay normal input columns, so an output can still use
  `r1`. Only a trunk expression can use a stem.
- A slot sum can also use the columns that are not slot columns, such as
  `el0`.
- A trunk expression that uses no stem and no slot sum cannot use a trunk
  expression.
- Give the same `--slots` to `autofit eval` and to a search that continues
  from a checkpoint.

The loss of an output is the mean squared error divided by the variance of
the output, so a model that always gives the mean has a loss of 1. The
score is the loss plus a penalty for each node: 0.1% of the loss
(`--relative-complexity`) plus 0.00001 (`--complexity`). A node must
decrease the loss by about 0.1% to stay in the model, so the size of the
model adapts to the noise in the data. For a small table with noise, a
larger value such as `--relative-complexity 0.1` gives a smaller model. A constant with a magnitude above
10000 counts as one more node for each factor of 10 above 10000
(`--constant-complexity`, 0 turns this off), so the search prefers the
model with the smaller constants when two models have the same values.
The same
`--seed` and table give the same result for any number of threads.

For a large table, some fits of the constants use all rows, and such a
fit can need some gigabytes. `--memory-limit` (default `32G`, or a size
such as `500M` or `1T`, or `none`) limits the memory of these fits that
run at the same time: the search runs fewer of them at the same time, and
the result does not change. The limit is an estimate. It does not include
the memory of the table and of the other work of the search.

A round has one job for each member of the population. `--elite-jobs N`
gives `N` jobs to each elite member and divides the other jobs between
the other members at random, with more jobs for a member with a low
score (`--elite-pressure`, default 3). This option is an experiment. It
did not help on the small test problems, and it helped in a long run on
a large table.

`--fit-method gradient` fits the constants with a gradient descent in
place of Levenberg-Marquardt. A fit then has a few steps
(`--gradient-steps`, default 8, and `--gradient-long-steps`, default 32,
for the `fit` strategy). Each step uses the learning rate of
`--gradient-rates` (default `1,0.25,0.0625,0.015625`) that gives the
lowest loss. A step has a lower cost than an iteration of
Levenberg-Marquardt for a model with many constants, and it decreases
the loss less. This option is an experiment. `autofit refine` has the
same options.

A model file has one line `name = expression` for each output. Lines
`t0 = ...`, `t1 = ...` before the outputs are trunk expressions that the
outputs share. With `--slots`, a trunk expression that uses a stem is a
slot sum, and it can use the trunk expressions before it.

## How it works

The search keeps a population of candidate models. In each round, each
member gets one strategy, chosen at random with a weight. Some strategies
make random edits or cross two members. Most use the data: they fit the
constants, split an expression where the residual changes sign, make a
part depend on a category, or fit a ratio, a limit or a condition to the
residuals. Every new candidate is simplified, fitted and scored. It joins
the population if it is better than a similar member, or if it is
different from the other members. Outputs can share trunk expressions,
which a joint fit adjusts together with the outputs.

`PLAN.md` describes the design. `EXPERIMENTS.md` has the measurements
behind it, and the ideas that did not help.

## Crate map

| Crate | Role |
|-------|------|
| `autofit-core` (`crates/core`) | The library: the table of data, the fitness of an expression and the evolutionary search. |
| `autofit` (`crates/autofit`) | A small command-line frontend over `autofit-core`. |

## Development

```sh
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

The slow recovery tests need `cargo test --workspace -- --include-ignored`.

To see how often the search recovers each of the synthetic problems in
`crates/core/tests/problems`, run the report. This example uses 8 seeds and
60 rounds, and only the problems with `square` in their name:

```sh
cargo run --release --example recovery_report -- 8 60 square
```

To see where the search spends its time on one problem:

```sh
cargo run --release --example profile -- three_slopes
```

`cargo bench -p autofit-core --bench round` measures one round on a table
of 1000 rows.

`CLAUDE.md` has the conventions for the code and the commits.
