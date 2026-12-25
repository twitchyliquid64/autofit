# autofit

A command-line tool that fits an expression to a table of data. Each row of
the table gives the values of the input variables and the value of the
output. autofit runs an evolutionary search for a
[minicas](https://crates.io/crates/minicas) expression (a `minicas` AST) that
calculates the output from the inputs.

- `autofit-core` (`crates/core`): the library. It has the table of data, the
  fitness of an expression and the evolutionary search. It has no
  command-line code and it does not print.
- `autofit` (`crates/autofit`): the command-line frontend. It parses the
  arguments, reads the files, calls `autofit-core` and prints the result.

minicas is a dependency from crates.io. Its source is in `~/projects/minicas`
on the development machine. Before you write an algorithm on expressions,
look for it in minicas: `minicas::core` has the AST, evaluation and
rearrangement, `minicas::rules` has simplification, and `minicas::stats` has
the float evaluator, constant fitting and the statistics for each node. If
minicas needs a change, tell the user. Do not copy its code into this
repository, and do not change the dependency to a `path` dependency.

## Documents

- `PLAN.md`: the design of the search as it is now, and the open
  questions. Change it when the design changes.
- `EXPERIMENTS.md`: the measurements behind the design, and the ideas that
  did not help. Add each new result, including a negative one. Read it
  before you try an idea, because many ideas are already tested.
- `README.md`: the use of the command line, for users.

To compare two versions of the search, use the `recovery_report` example
(`KIND=WEIGHT` and other settings need no rebuild) and the `profile`
example. `EXPERIMENTS.md` describes the usual size of a test.

## Comments and documentation

All code comments (`//`), doc comments (`///`, `//!`) and other prose in the
code must be written in simple technical English, in the style of ASD-STE100
(Simplified Technical English).

- Use short, declarative sentences. One idea per sentence. Put the subject
  first and the verb next.
- Use the active voice and the present tense.
- Use the standard technical term (expression, subexpression, constant,
  sample, population, generation, fitness, mutation, crossover, selection).
  Use the same word for the same thing every time. Do not use a word as a
  different part of speech for effect.
- Say directly what the code does and why. Do not make the reader decode the
  sentence.
- Doc comments start with what the item is or does ("Returns ...", "The
  fitness of ..."). List failure cases under an `# Errors` heading.
- A comment must agree with the code. If you change the code, change the
  comment.

The following are not allowed:

- Mannered or literary prose: inverted word order, elliptical sentences with
  no verb, riddles, wordplay, rhetorical questions, metaphors and
  personification ("the population wants", "the expression knows").
- "Neuralese": compressed, idiosyncratic phrasing that only makes sense to
  its writer, private shorthand, or invented names for things that have a
  standard name.
- Filler and narration ("Note that", "Here we", "Now", "Simply").

Example:

```rust
// Bad:  Survival of the fittest, more or less.
// Good: Keep the expressions with the lowest error for the next generation.

// Bad:  Big trees pay rent.
// Good: Add a penalty in proportion to the number of nodes in the expression.
```

## Development conventions and hard rules

- Use **Conventional Commits** for the commit message. Prefer one commit
  per unit of work or large step, not one commit for a whole session.
- Commit and push on `main` (no branches or PRs). Push at the end of a
  session or when asked.
- Before each commit, run `cargo fmt --all`, then
  `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
  then `cargo test --workspace`.
- Justify any `#[allow(...)]` with a comment.
- The search uses random numbers. Every random choice must come from a
  generator with a seed that the caller supplies, so that a run with the
  same seed and the same data gives the same result. Tests use a fixed seed.

### Rust coding standards

#### Functional over imperative

- Iterator chains over manual loops. Use `map`, `filter`, `collect`,
  `try_fold`, `flat_map` instead of `for` with mutable accumulators. Use
  `for` only when side effects dominate or control flow makes a chain
  awkward.
- Combinators on `Option`/`Result`: `map`, `and_then`, `ok_or`,
  `unwrap_or_else`, `map_err`, not a `match` that rebuilds the same enum.
- Immutable by default. Use `mut` only when required. If you build a `Vec`
  with `push`, try `.collect()`.
- No index-based iteration. Use `.iter()`, `.enumerate()`, `.zip()`,
  `.windows()`, `.chunks()` instead of `for i in 0..xs.len()`.

#### Idiomaticity

- Use the cheapest reference that works: `&str` over `&String`, `&[T]` over
  `&Vec<T>`, `&Path` over `&PathBuf`, `impl AsRef<Path>` at boundaries.
- `impl IntoIterator<Item = T>` to consume a sequence; `impl Iterator<Item =
  T>` to return one (avoid allocating).
- Make illegal states unrepresentable. Encode invariants in the type system:
  enums for mutually exclusive states (not bool flags plus `Option`s),
  non-empty collections as `(T, Vec<T>)`, parsed types instead of
  strings that were validated and then passed on. If a function cannot be
  called in some state, that state must not typecheck.
- Newtypes for domain values over bare primitives. Write them by hand. Keep
  the field `pub(crate)` if only the crate may construct a value.
- Implement `Default` only when the default is meaningful.
- For a type with many fields or optional settings, use a builder or an
  options struct with a meaningful `Default`. Do not add `bool` parameters
  to select a behaviour; use an enum.
- Cloning discipline: `.clone()` is fine for `Arc`/`Rc` and small Copy-like
  types. If you clone a `String`/`Vec`/`HashMap` to satisfy the borrow
  checker, restructure or borrow instead.
- Captured-identifier formatting: `format!("{path}")` over
  `format!("{}", path)`.
- `Display` is for users and `Debug` is for developers. Do not use one for
  the other.

#### Error handling

- `autofit-core`: create an enum type for errors, either crate-wide or for
  specific operations where a distinct error makes sense. Do not return
  `Result<_, ()>`.
- `autofit`: print the error and its `source()` chain to stderr, and return
  a failure exit code. An error message for a file names the file, and for a
  table it names the row and the column.
- Use `Option` for simple cases, such as getters where the value does not
  apply to a valid case or variant.
- `unwrap()`/`panic!` only for broken invariants. Use `unwrap()` in tests
  and doc examples only; in production code use
  `expect("why the invariant holds")`. Never use them for recoverable
  conditions.
- Never swallow errors. No `let _ = result;` or `.ok()` discard without a
  comment that justifies it.
- Preserve the source chain. Wrap errors, do not replace them, so they trace
  back through `source()`.
- Validate at the boundary and trust the data inside.

#### Other

- `unsafe` requires a `// SAFETY:` comment that covers every caller
  invariant.
- Testing: test behaviour, not implementation; one concept per test;
  integration tests under `tests/` for cross-crate flows. A test of the
  search must not depend on the exact expression that the search returns.
  Assert on the error of the expression over the data.
- Dependencies: prefer std, then crates already in the workspace, then crates
  listed on <https://blessed.rs>. Pin versions in the workspace
  `Cargo.toml`; crate-level `Cargo.toml` files inherit with
  `workspace = true` and never specify their own version.
