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
```

The table is CSV with a header row. A column where every cell is a number
is a real input. Any other input column is a category column, and the
model can use it in an embedding such as `colour[Red: 1, Green: 2x]`.

The loss of an output is the mean squared error divided by the variance of
the output, so a model that always gives the mean has a loss of 1. The
score is the loss plus a penalty for each node: 10% of the loss
(`--relative-complexity`) plus 0.00001 (`--complexity`). A node must
decrease the loss by about 10% to stay in the model, so the size of the
model adapts to the noise in the data. The same
`--seed` and table give the same result for any number of threads.

A model file has one line `name = expression` for each output. Lines
`t0 = ...`, `t1 = ...` before the outputs are trunk expressions that the
outputs share.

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
