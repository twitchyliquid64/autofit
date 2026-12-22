# autofit

A command-line tool that fits an expression to a table of data. Each row of
the table gives the values of the input variables and the value of the
output. autofit runs an evolutionary search for a
[minicas](https://crates.io/crates/minicas) expression that calculates the
output from the inputs.

The search is not implemented yet. The repository has only the layout of the
workspace.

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

`CLAUDE.md` has the conventions for the code and the commits.
