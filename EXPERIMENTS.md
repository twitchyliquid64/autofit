# autofit experiments

This file records the measurements behind the design in `PLAN.md`: the
changes that the search keeps, and the ideas that did not help. Add each
new result here, with the problems, the seeds, the rounds and the numbers.

## How to measure

- `cargo run --release --example recovery_report -- SEEDS ROUNDS [NAME | SETTING...]`
  gives the number of recovered seeds of each problem. A setting changes
  an option with no rebuild: `KIND=WEIGHT`, `simplify=P`, `complexity=P`,
  `rows=N`, `first-seed=N`. `models=failed` prints the best model of each
  run that does not recover.
- `cargo run --release --example profile -- NAME [SEED] [ROUNDS] [THREADS]`
  gives the time of each strategy, each step of the post-processing and
  each phase of a round.
- Keep a comparison to a few minutes. The usual size is the 6 difficult
  problems, 16 seeds, 40 rounds, and one or two versions against the
  baseline. If the gain is not clear at that size, drop the idea.
- A difference of a few runs in a few hundred is noise. Batches of 24 to
  32 runs gave opposite results for the same change. Confirm a small gain
  on new seeds (`first-seed=N`) before you keep it.
- The number of cycles is a better measure of cost than the CPU time,
  which changes with the load of the computer.

## Kept

### Strategies

- **Ratio.** Over 52 problems, 8 seeds and 40 rounds, the recovery went
  from 337 to 378 of 416 runs. `rational`, `hypotenuse`, `pendulum`,
  `lorentz_factor`, `sum_of_velocities` and `product_with_a_ratio` went
  from 6 to 48 of 48. The later forms 2, 3 and 4 (residuals, sum with a
  root, partial fractions), over 65 problems, 16 seeds and 40 rounds:
  916 of 1040 without, 957 with the weight 0.5, 965 with 1.0 (selected),
  966 with 1.5. `root_plus_variable`, `sum_of_two_ratios` and
  `line_plus_two_fractions` went from 0 to 16 of 16; `three_slopes` went
  from 13 to 9.
- **Pieces and Reuse.** The failed runs of `limited_polynomial` had
  smooth polynomials with a loss of about 0.01. The failed runs of
  `three_outputs_with_a_shared_condition` often had one correct output
  that the other outputs did not use. With 40 rounds:

  | Problems | Without | `Pieces` 0.2, `Reuse` 0.5 (selected) | Both 0.5 |
  |---|---|---|---|
  | `limited_polynomial` | 6 of 16 | 16 of 16 | 16 of 16 |
  | `three_outputs_with_a_shared_condition` | 1 of 12 | 15 of 16 | 12 of 12 |
  | `condition_on_a_sum` | 38 of 48 | 40 of 48 | 30 of 48 |
  | 6 new problems | 31 of 72 | 32 of 72 | 30 of 72 |

  A larger weight of `Pieces` decreased the recovery of a condition on a
  sum, because `Pieces` then had only conditions on one column.
- **Conditions on two columns and the scan of the shapes.** With 40
  rounds:

  | Problems | Before | Conditions on two columns | With the scan (selected) |
  |---|---|---|---|
  | 6 problems that guided the work | 42 of 96 | 58 of 96 | 74 of 96 |
  | `condition_on_a_sum`, `quadratic_formula` | 55 of 64 | 61 of 64 | 63 of 64 |
  | 7 new problems | 40 of 84 | 45 of 84 | 47 of 84 |

  With no limit on the loss, the scan put approximations with many nodes
  into the population, and one new problem went from 11 to 5 of 12. The
  limit is 1e-6. Two new problems had 0 of 12 in each version:
  `a / (1 + root(b * c, 2))`, and two outputs that use `a / (b + c)`.
- **A limit with a column factor in Pieces.** `product_with_a_limit` went
  from 6 to 16 of 16 seeds.
- **Ratio in Reuse.** `root_and_ratio_of_a_shared_sum` went from 10 to 15
  of 16 seeds.
- **Shapes.** 40 rounds, 8 seeds, 9 problems with a low recovery, and 3
  problems with 5 columns that no version recovered:

  | Weight | Recovered, 9 problems | Median loss, 3 problems | Cycles |
  |---|---|---|---|
  | 0 | 37 of 72 | 0.024, 0.032, 0.041 | 1858 G |
  | 0.3 (selected) | 50 of 72 | 0.023, 0.024, 0.050 | 1981 G |

  With a weight of 1 the 9 problems recovered 82 of 108, and 65 with a
  weight of 0 and 64 rounds (a similar cost). But the losses of the 3
  problems became worse: 0.031, 0.043, 0.041 against 0.009, 0.017, 0.035.
  A limit that accepted only a large decrease of the loss did not help.
  The strategy does not use `make_subject` of minicas, because Newton's
  method also works for a part below `max`, `abs` or an even power.
- **Linearize and Step.** Many failed runs have a smooth approximation of
  the correct structure: a square with a large offset instead of a linear
  function, or a steep function instead of a condition. One use made 2 of
  10 such results exact. The effect on the recovery is not larger than the
  noise: over 6 difficult problems and 16 seeds, weight 0 gave 77 of 96,
  0.5 gave 75 and 1 gave 73. Over `condition_on_a_sum` and
  `limited_polynomial` and 40 seeds, weight 0 gave 47 of 80 and 0.3 gave
  51. The default is 0.3.
- **Geometry.** The distance alone: `coulomb_pair` from the coordinates
  recovered with each seed, and the loss of `lennard_jones_pair` went
  from 0.28 to 3.6e-3. Norms and dot products: `cosine_of_angle` went from
  0 to 15 of 16. The quadratic of a shared power: the best loss of
  `lennard_jones_pair` went from 3.1e-3 to 1.2e-3. With one common factor
  `b` and the shared table of the radii in `Dependence`, it recovered 6 of
  32 seeds at the default penalty, against none.
- **A scale for each variant in Dependence (minicas 0.7.0).** `coulomb_pair`
  is found in 6 rounds instead of 12.
- **Terms of an output.** 6 seeds, 4 problems with 5 columns and two terms:

  | Version | Rounds | Recovered | Cycles |
  |---|---|---|---|
  | No terms | 40 | 4 of 24 | 778 G |
  | No terms | 80 | 7 of 24 | 1407 G |
  | 25 rounds for each term, sum after every 5 | 60 | 15 of 24 | 1249 G |
  | 25 rounds for each term, one sum | 60 | 12 of 24 | 1565 G |
  | 40 rounds for each term, sum after every 5 (selected) | 60 | 18 of 24 | 1378 G |

  With 3 seeds and 40 rounds, all the problems went from 228 to 232 of
  261, and no problem lost a recovery. The groups take about 0.7 s of CPU
  time for 5 columns and 300 rows.
- **The power-law shape.** In failed runs the search returned a ratio in
  the place of a fractional power, for example `x / (c / x + d)` for
  `x^(12/5)`, with the same loss for each seed. The fit does not change an
  exponent, and no edit makes a root of an existing subexpression. The
  power-law shape estimates the exponent from the targets (a regression of
  `ln |y|` on `ln x`, or a list of fractions for `c0 + c1 * w^p`) and
  writes it as `root(pow(w, p), q)`. It is a shape of the scan and of
  `Shapes`. 16 seeds, 40 rounds:

  | Problem | Before | After |
  |---|---|---|
  | `power_of_two_fifths`, `production_function` | 0, 0 | 16, 16 (round 1) |
  | `power_plus_variable` | 0 | 11 |
  | `ratio_with_a_root_in_the_divisor` | 5 | 12 |
  | 5 approximations, `cosine_of_angle`, `orbital_period` | 102 | 103 |

  Over all problems with 8 seeds: 766 of 864 before, 790 after, with 2%
  more CPU time. `zigzag_of_5_pieces` went from 4 to 2, but on 16 new
  seeds it went from 9 to 11, and four other problems with one less
  recovery had none less on new seeds.
- **A power of a linear function in the power-law shape.** For each
  exponent of the list, a regression of `y^(1/p)` on the columns gives
  `(c0 + c1 * a + ...)^p`. 25 hard problems, 16 seeds, 40 rounds: 173 and
  173 of 400 before, 188 and 191 after (seeds 1 and 101), with the same
  CPU time. `power_of_a_sum` went from 0 to 16 of 16. `exponential` did not
  change: a power of `x + m` does not reach its target.
- **A scaled term, and no comparison before the fit in `Shapes`.** The new
  shape `Scaled` is `e[c] * g(x)`: a table over a category column times a
  term of the real columns (1, `x`, `x^2`, `1 / x`, `x * z`, `x / z` or a
  root). A least-squares fit for each category gives the entries. Before,
  `Shapes` kept a result only if its score before the fit of the constants
  was better than the score of the output. On
  `category_scale_on_a_root` the search finds `e[kind] * root(a, 2) - c *
  b`, where the entries of `e` are wrong because `- c * b` takes the place
  of `a / (b + 1)`. The correct part has a worse score until the fit of
  the constants changes the entries, so the comparison removed it. 25 hard
  problems, 16 seeds, 40 rounds (seeds 1 and 101), and all problems with 8
  seeds:

  | Version | Hard problems | All problems | CPU, all |
  |---|---|---|---|
  | Before | 208, 211 of 400 | 855 of 992 | 1493 s |
  | `Scaled` | 209, 212 | 858 | 1473 s |
  | `Scaled` and no comparison (selected) | 219, 227 | 868 | 1495 s |

  `category_scale_on_a_root` went from 0 and 1 to 3 and 3 of 16,
  `power_plus_variable` from 12 and 10 to 15 and 16, and `root_in_a_ratio`
  from 13 to 16 and 14.
- **Roots in the terms of a ratio.** The terms of `Ratio` are `x`, `x^2`,
  `1 / x`, `x * z` and `x / z`. The new part `Ratio(Roots)` also has
  `root(x, 2)`, `root(x, 3)` and `root(x * z, 2)` of the columns with only
  positive values. 25 hard problems, 16 seeds, 40 rounds (seeds 1 and
  101), and all problems with 8 seeds:

  | Version | Hard problems | All problems | CPU, all |
  |---|---|---|---|
  | No roots | 188, 191 of 400 | 844 of 992 | 1463 s |
  | A: a shape of the scan and of `Shapes` (selected) | 208, 211 | 855 | 1493 s |
  | B: A, and 1 of 11 parts of `Ratio` | 211, 192 | 866 | 1438 s |
  | C: roots in the terms of each part | 188, 196 | 827 | 1734 s |

  With A, `ratio_of_roots` went from 0 and 1 to 15 and 16 of 16, and
  `ratio_with_a_root_in_the_divisor` from 12 to 16 of 16. With C, an
  approximation with a root has a better selection than the exact terms:
  `quadratic_formula` went from 8 to 3 of 8,
  `root_and_ratio_of_a_shared_sum` from 8 to 1 and `root_in_a_ratio` from
  13 to 1 of 16, and five unit tests of `Ratio` and `Reuse` failed. B gave
  no gain on the second seeds.
- **Tune the thresholds after the fit.** With 4 seconds for each run on
  two problems with a condition, 44 of 48 runs recovered the formula with
  this step and 36 of 48 without. `tune_thresholds` of minicas 0.5.4 finds
  a threshold one row from the correct position; `three_slopes` went from
  8 to 16 of 16 seeds (40 rounds).
- **The limit of the trunk (`max_trunk`) in a long run.** At the limit,
  `Hoist` returns nothing, and `Share`, `Reuse` and `Geometry` use only
  the present trunk expressions. A trunk expression leaves the trunk only
  when no output uses it. A temporary example ran each search for 120
  rounds with no stop at the target, and counted the trunk expressions of
  each member after 30, 60 and 120 rounds.
  `lennard_jones_pair`, `pair_forcefield`, `pair_forcefield_of_distance`,
  `two_outputs_with_a_shared_ratio`, `three_outputs_with_a_shared_root`,
  `two_outputs_with_two_shared_parts` and
  `noisy_solution_of_two_equations`, 4 seeds, limits of 4 and 12: each
  run was the same with both limits. No member had 4 trunk expressions,
  and at most 1% of the members had 3. The limit of 4 thus has no effect
  on the problems, which need at most 2 trunk expressions.
  `two_outputs_with_two_shared_parts` and
  `two_outputs_with_a_shared_root_of_a_ratio`, 8 seeds, limits of 1, 2
  and 3: on the first problem, which needs 2 trunk expressions, the
  members with 2 or more trunk expressions after 120 rounds were 6% with
  a limit of 2 and 20% with a limit of 3 (39% with a limit of 4 and 4
  seeds). The recovery was 0, 1 and 1 of 8, and the median loss was
  1.1e-5 to 1.2e-5. On the second problem, which needs 1, the recovery
  was 3, 3 and 4 of 8. A limit equal to the necessary number thus
  decreases the members that have that number, but the test is too small
  to show an effect on the recovery. No problem needs more than 2 trunk
  expressions, so the problems cannot measure a larger limit.
- **A limit of 16 for the trunk, and a problem with 5 shared parts.**
  `ten_outputs_with_five_shared_parts` has 5 trunk expressions, and 2
  outputs use each of them. The search finds each output in the first
  round, so `recovery_report` stops before the outputs share a part. A
  temporary example ran 8 seeds with no stop at the target and compared
  the score of the best model with the score of the true model. The
  runs with a limit of 4 and of 16 are the same for about 20 rounds.

  | Rounds | Limit | Trunk expressions of the best model | Largest trunk in the population | Median gap of the score |
  |---|---|---|---|---|
  | 40 | 4 | 3, 4, 1, 3, 2, 2, 2, 3 | 4 in each run | 0.00027 |
  | 40 | 16 | 3, 4, 1, 3, 2, 2, 2, 3 | 4 to 6 | 0.00027 |
  | 80 | 4 | 4 in 7 runs, 3 in 1 | 4 in each run | 0.00021 |
  | 80 | 16 | 4, 5, 4, 4, 4, 4, 5, 4 | 5 to 7 | 0.00021 |
  | 160 | 4 | 4 in each run | 4 in each run | 0.00021 |
  | 160 | 16 | 5, 5, 4, 4, 6, 4, 6, 6 | 5 to 9 | 0.00015 |

  With a limit of 4, the best model of each run is at the limit after
  160 rounds and its score does not improve after round 80. With a limit
  of 16, 5 of 8 runs have 5 or 6 trunk expressions and the gap continues
  to decrease. No run got the score of the true model, and a best model
  with 6 trunk expressions has one that is not necessary. The time for
  each run did not change (466 s and 450 s for 160 rounds). The default
  of `max_trunk` is 16. The 7 problems of the previous test are the same
  with a limit of 4 and of 12, so they do not change. 160 rounds of this
  problem took 9 minutes for the two limits, so the usual test of it is
  40 rounds.

### Selection and weights

- **The choice of the site of an edit by the curvature gain.** `Mutation`
  and `Shapes` took a uniform random subexpression. `rank_blame` of
  minicas (the gain of an offset and a scale) pointed at the right
  subexpression in a few failed models only, because the fit of the
  constants makes that gain zero where the expression already has an
  offset and a scale. The curvature gain is the extra gain of `c * v^2`.
  The site comes from the gain in half of the choices. 16 difficult
  problems, 16 seeds, 40 rounds:

  | Site | Seeds 1 to 16 | Seeds 101 to 116 | CPU time |
  |---|---|---|---|
  | Uniform | 171 of 256 | 171 of 256 | 900 s, 948 s |
  | Affine gain, share 0.5 | 173 | | 965 s |
  | Curvature gain, share 0.5 (selected) | 182 | 187 | 957 s, 928 s |
  | Curvature gain, share 0.8 | | 186 | 933 s |

  The largest changes: `zigzag_of_5_pieces` 7 to 13 (first seeds),
  `ratio_with_a_root_in_the_divisor` 10 to 15 and `power_plus_variable`
  10 to 13 (new seeds). Over all problems with 8 seeds: 790 of 864 with
  uniform sites, 796 with the curvature gain, and the same CPU time. No
  problem lost more than one seed.

  The prototype calculated the gain with a second backward pass over 128
  rows. minicas 0.8.4 has `curvature_blame`, from the pass of
  `ExprStats::collect`, and autofit now uses the statistics of
  `Analysis::stats`. Same problems and seeds: 185 and 187 of 256 with
  minicas, 182 and 187 with the prototype, and the same CPU time.

- **Select again if a strategy does not apply.** The first version used
  `Mutation`, which was about 29% of the jobs. Over 13 difficult problems
  and 48 seeds:

  | Selection | Recovered of 624 |
  |---|---|
  | `Mutation` if the strategy does not apply | 501 |
  | Select again (selected) | 511 |
  | Select again, weights from the residuals | 512 |
  | Select again, stronger weights from the residuals | 496 |
  | Select again, weights from the last strategy | 506 |
  | Select again, weights from both | 508 |

- **Factors from a step in the residuals.** A trace of the ancestors of
  894 solutions shows that a step in the residuals increases the part of
  `Ratio` and `Affine`, and decreases the part of `Fit`, `Snap` and
  `Prune`. 21% of the ancestors did not improve their parent.
  `three_slopes` with 96 seeds and 100 rounds, and 13 difficult problems
  with 48 seeds and 40 rounds: no factors 65 and 503, half factors
  (selected) 72 and 503, full factors 68 and 507. These differences are
  not larger than the noise.
- **Edit weights.** Over 8 difficult problems and 40 seeds, the weights and
  the new edits recovered 195 of 320 runs, and the first 9 edits with
  equal weights 175.
- **WrapLimit weight 4.** Of 15 changes of the strategy and edit weights
  (13 problems, 16 seeds), the defaults recovered 151 of 208 and the
  changes 142 to 157. Only `WrapLimit` had a clear effect on new seeds:
  over 40 seeds, 1 gave 385 of 520, 2.5 gave 399, 4 gave 408. Over all
  problems and 20 more seeds, 1 gave 1129 of 1260 and 4 gave 1142.
- **Edit weights from the solutions.** The trace of the ancestors gave new
  weights: `ReplaceSubtree` 1.5 (was 3), `HoistDeep` and `Collapse` 0.7
  (1.5), `AddProduct` and `ChangeExponent` 1.5 (1), `AddPolynomial` 1
  (0.5), `WrapPolynomial` 0.8 (0.5). Over 13 difficult problems and 96 new
  seeds: 1016 of 1248 against 980. Over all problems and 16 seeds: 966
  against 953 of 1024. `limited_polynomial` went from 24 to 42 of 96.
- **Node limit.** A start of 32 for each table recovered a sum of 10
  columns with 2 of 8 seeds; the constant limit with 8 of 8. This is why
  the limit starts at 1.5 times a sum of the columns. In runs of 150
  rounds there is no clear difference, but the slow growth saves time:
  over 8 problems and 32 seeds, constant 206 of 256 in 4953 s of CPU time,
  `Slowing` from 52 209 in 4393 s, `Slowing` from 40 210 in 4707 s.
- **More jobs for the elite members.** A round had the same number of
  jobs, but each elite member (the best 10%) had `N` jobs. A random
  selection of the other members had the other jobs, with replacement and
  with the weight `(lowest / score) ^ P`, where `lowest` is the lowest
  score of these members. The reason was a long run on a large table
  where the best score did not change for 5 rounds. The nesting ladder
  and its noisy copies, 16 seeds, 40 rounds: 119 of 144 without, 119 with
  `N` = 2 and `P` = 1, 122 with 3 and 1, 114 with 3 and 0, 120 with 3 and
  3, 113 with 5 and 1. All problems, 8 seeds, 40 rounds: 1484 of 1616
  without, 1464 with 3 and 1, 1460 with 4 and 1, 1459 with 5 and 1, 1477
  with 3 and 3. The largest losses are on problems that need several
  steps through members that are not elite: `cosine_of_angle` from 8 of
  8 to between 3 and 6 in the four versions, `product_of_two_waves` from
  5 to between 1 and 3, `wave_with_a_decreasing_amplitude` from 4 to
  between 1 and 3. On the 14 problems that
  recover with at most 3 of 8 seeds, the median gap of the score did not
  change, except `nesting_of_depth_5` (0.0017 to 0.0004 with 3 and 3, and
  0 to 2 of 8 seeds). Not tested: a search that is stagnant for many
  rounds on a large table. The option stays for that test
  (`--elite-jobs`, `--elite-pressure`), and it is not the default.
  - **A large table of molecular forces (a report from the user,
    2026-12-28).** `--elite-jobs 3` with the default pressure of 3,
    commit `ad8377f`. 215 000 rows, the outputs `f1`, `f2` and `f3`, 5
    slot stems, a population of 500, 200 threads, `--relative-complexity
    0.001`, `--complexity 2e-6`, `--max-nodes 200`, `--max-trunk 9`,
    `--holdout 0.2`, seeds 1 to 3, 20 rounds. The test loss is the
    weighted loss on a different table of 337 000 rows, as a sum over the
    outputs.

    | Seed | Score at round 20, without and with | Rounds of 20 with no better score | Test loss with, 20 rounds | Test loss without, 30 rounds |
    |---|---|---|---|---|
    | 1 | 1.617, 1.681 | 6, 2 | 1.40 | 1.08 |
    | 2 | 1.749, 1.281 | 5, 3 | 1.11 | 1.25 |
    | 3 | 1.839, 1.710 | 7, 1 | 1.41 | 1.60 |

    The rounds with no better score went from 18 to 6 of 60. Seeds 2 and
    3 with the option have a lower test loss after 20 rounds than without
    it after 30 rounds. The holdout loss is within 1.5% of the training
    loss for each seed. The time of a round did not change clearly. The
    run of seed 1 with the option stopped making progress after round 10
    and continued from the checkpoint of round 10, so its row is not a
    clean comparison. The cause was a deadlock in `Analysis::stats`. The
    statistics of a member with a trunk were calculated inside
    `OnceLock::get_or_init`, and for a large table that calculation waits
    for the thread pool. A thread that waits there can start a second job
    for the same elite member, and that job then waits for the same cell.
    The calculation is now outside the cell. One job for each member
    cannot have this deadlock. The effect is opposite to
    the effect on the test problems, which do not have a long search on
    a large table.

### Speed

- **Weight of `Shapes` after the faster fits.** 25 hard problems, 16
  seeds, 40 rounds (seeds 1 and 101), and all problems with 8 seeds:

  | Weight | Hard problems | CPU, hard | All problems | CPU, all |
  |---|---|---|---|---|
  | 0.3 | 221, 221 of 400 | 1278 s, 1377 s | 872 of 992 | 1245 s |
  | 0.6 | 238, 241 | 1386 s, 1337 s | | |
  | 1 (selected) | 254, 241 | 1407 s, 1527 s | 889 | 1369 s |
  | 1.5 | 233, 255 | 1612 s, 1566 s | | |
  | 2 | 255, 246 | 1685 s, 1726 s | | |

  More rounds give about 25 more of 400 for 500 s more CPU time, so the
  gain of weight 1 is not only the additional work. `chain_of_8_products`
  went from 11 and 12 to 9 and 7 of 16, and from 8 to 2 of 8 over all
  problems: it needs the small edits, which get fewer jobs.
- **Faster fits of `Pieces`.** A profile with one thread had `Shapes` at
  17% to 37% of the CPU time with 2% of the jobs, and 85% of that in the
  shapes of `Pieces`. `Regression::reduced` solved the regression without
  each feature at each step. It now takes the decrease of each removal
  from one inverse, `c[j]^2 / inverse[j][j]`, and gives the same
  selections. The scan of the conditions gets the sums for all 15
  positions from one pass over the rows in the order of the value, and the
  fits of a limit use the same sums. Per run of 40 rounds,
  `limit_of_a_root` went from 2305 ms to 1669 ms, `root_plus_ratio` from
  1947 ms to 1624 ms. 25 hard problems, 16 seeds (seeds 1 and 101): 219
  and 227 of 400 in 1507 s and 1647 s before, 221 and 221 in 1278 s and
  1377 s after. All problems with 8 seeds: 868 of 992 in 1495 s before,
  872 in 1245 s after.
- **Node statistics on a sample.** A profile (1000 rows, one thread) had
  30% of the time in `ExprStats::collect`, which only selects the
  log-scale constants. On a sample of 128 rows, 10 rounds went from 12.1 s
  to 8.1 s.
- **Short constants and a sample of 32 rows.** A profile had 42% of the
  time in the simplification and 26% in its exact fractions. With
  constants of 20 bits in the simplification before the fit, and a sample
  of 32 rows, the CPU time for one round over 6 difficult problems and 16
  seeds fell from 615 ms to 499 ms, and the recovery went from 68 to 74 of
  96.
- **Simplify with a probability.** The two simplifications took more than
  half of the time. Over 8 problems and 32 seeds, "always" recovered 170
  of 256 runs in 1613 s with 30 rounds; 0.25 recovered 164 in 1087 s with
  30 rounds and 181 in 1590 s with 45 rounds. 0.1 gave 486 ms per round
  and 65 of 96, against 499 ms and 74 for 0.25. The default is now 0.35.
- **Early stop of the fit.** The joint fit made about 26 iterations for
  each candidate, and 79% decreased the loss by less than 1e-4 of its
  value. 6 difficult problems, 16 seeds, 40 rounds:

  | Joint fit | Fit of one output | CPU for one round | Recovered of 96 |
  |---|---|---|---|
  | 1e-12 | 1e-12 | 381 ms | 77 |
  | 1e-4 | 1e-12 | 286 ms | 82 |
  | 1e-4 | 1e-4 (selected) | 219 ms | 76 |
  | 1e-3 | 1e-3 | 217 ms | 73 |

  With 16 other seeds, 1e-12 and 1e-4 for one output recovered 76 and 79.
- **BlockEvaluator in the joint fit (minicas 0.6.0).** One round fell from
  218 ms to 190 ms over the 6 difficult problems, and from 233 ms to
  189 ms over 3 problems with several outputs. The recovery did not
  change.
- **Cancellation with a probability (minicas 0.6.1).** The cancellation
  step took about 40% of the simplification and changed the expression in
  0.06% of the passes. Over 6 difficult problems, 16 seeds, 40 rounds:
  minicas 0.6.0 0.691 G cycles per round and 76 of 96; always cancel
  0.621 G and 76; probability 0.1 (selected) 0.561 G and 80.
- **minicas 0.8.1.** The simplification is 2.5 to 5 times faster. The
  search gives the same results with 12% to 20% less CPU time.
- **Fit only the fittable constants (minicas 0.8.3).** The backward pass
  does not calculate the derivative of an exponent. Over the recovery set,
  658 of 704 runs against 655, with 15% less CPU time.
- **Subsample of the fit.** On a table of 5000 rows, a subsample of 64
  rows saved about a quarter of the CPU time. On tables of a few hundred
  rows it made `coulomb_of_distance` and `exponential` recover less often
  (23 and 21 of 32 seeds against 30 and 24) and saved little time, so it
  applies only from 1000 rows. With the size from the width of the table,
  on tables of 2000 rows: 328 of 352 runs against 330 without, and 42
  against 39 of 64 on four hard problems, with a quarter less CPU time.
- **Terms at the same time as the jobs.** On the seven problems with
  terms, a round takes 26% to 38% less wall-clock time.

### Problems

- **Problems for comparison.** Over all problems, 8 seeds and 40 rounds,
  77 of 88 problems recovered with each seed, and 53 of them in at most
  two rounds. Three of the four Lennard-Jones problems have a negative gap,
  so they test the objective and not the search. New problems, with 8
  seeds and 40 rounds:

  | Problems | Recovered of 8 | Median rounds |
  |---|---|---|
  | `ratio_with_a_root_in_the_divisor`, `two_outputs_with_a_shared_ratio` | 2, 3 | 40, 40 |
  | `orbital_period` (`a^(3/2)`) | 8 | 5 |
  | `power_of_two_fifths`, `production_function`, `power_plus_variable` | 0, 0, 0 | 40 |
  | `chain_of_K_products`, K = 4, 5, 6, 8 | 8, 8, 7, 5 | 2, 7, 13, 32 |
  | `polynomial_of_degree_N`, N = 5, 6, 7 | 8, 8, 8 | 1, 6, 20 |
  | `zigzag_of_N_pieces`, N = 2, 3, 4, 5 | 8, 8, 8, 4 | 1, 3, 9, 40 |
  | `continued_fraction_of_depth_D`, D = 1, 2, 3 | 8, 7, 0 | 1, 15, 40 |

  Problems that combine shapes, 8 seeds, 40 rounds:

  | Problems | Recovered of 8 |
  |---|---|
  | `power_of_a_sum`, `root_in_a_ratio`, `power_of_a_ratio`, `ratio_of_roots`, `root_of_a_ratio_plus_a_column` | 0, 6, 2, 0, 1 |
  | `root_plus_ratio`, `root_times_ratio`, `limit_of_a_root`, `power_plus_a_hinge` | 0, 2, 6, 4 |
  | `condition_on_a_ratio`, `different_shape_in_each_branch`, `threshold_for_each_category` | 8, 1, 8 |
  | `soft_pair_potential`, `category_scale_on_a_root` | 1, 0 |
  | `three_outputs_with_a_shared_root`, `two_outputs_with_a_shared_nested_ratio` | 7, 1 |

  `different_shape_in_each_branch` (-0.0005) and
  `threshold_for_each_category` (-0.004) have a small negative gap. With
  300 rounds and 6 seeds, `exponential`, `chain_of_8_products` and
  `zigzag_of_5_pieces` recovered with 6, 6 and 5 seeds (they are slow),
  and `lennard_jones_of_distance`, `continued_fraction_of_depth_3` and
  `two_outputs_with_a_shared_ratio` with 0, 1 and 2 (they are hard).

  Problems that are not formulas of physics, and problems with nested
  structure, 8 seeds, 40 rounds (after the selection of the terms of a
  ratio by the error of the ratio):

  | Problems | Recovered of 8 |
  |---|---|
  | `median_of_three`, `range_of_three`, `sum_of_the_two_largest` | 0, 1, 8 |
  | `overlap_of_two_intervals`, `distance_to_an_interval`, `cheapest_of_three_plans` | 0, 6, 8 |
  | `network_with_two_units`, `network_with_three_units`, `network_with_two_layers` | 5, 0, 6 |
  | `operation_for_each_variant`, `shape_for_each_variant`, `shape_and_scale_for_each_variant` | 8, 1, 0 |
  | `interior_angle_of_a_polygon`, `choices_of_three`, `rectangles_in_a_grid`, `mean_after_one_more_value` | 8, 0, 0, 8 |
  | `inverse_of_a_matrix`, `solution_of_two_equations`, `largest_eigenvalue`, `determinant_of_3_columns` | 0, 0, 8, 0 |
  | `posterior_probability`, `score_from_three_counts`, `harmonic_mean_of_three`, `error_of_a_difference`, `mean_with_two_weights` | 7, 8, 8, 8, 8 |
  | `ratio_of_two_limits`, `root_of_a_condition`, `root_of_a_continued_fraction`, `category_scale_on_a_ratio_of_roots` | 1, 6, 8, 0 |
  | `lorentz_factor_of_a_sum_of_velocities`, `condition_with_a_limited_ratio`, `median_of_three_ratios` | 0, 4, 0 |
  | `two_outputs_with_a_shared_root_of_a_ratio`, `two_outputs_with_two_shared_parts` | 0, 0 |
  | `nesting_of_depth_D`, D = 1, 2, 3, 4, 5 | 8, 8, 2, 0, 0 |

  The 41 problems recover 143 of 328 runs. The other problems recover
  909 of 992 in the same run. The nesting ladder puts the formula of the
  step before it inside one more operation of a different kind: a ratio,
  a root, a limit, a category, a condition. The search loses it at the
  limit around the root (depth 3).

  The problems with a column of whole numbers that do not recover have
  a negative gap: `choices_of_three` -0.006 and `rectangles_in_a_grid`
  -0.006. The column has few different values, so a model with fewer
  nodes has a loss near 1e-3, and the objective prefers it. Three more
  problems have a gap near 0: `lorentz_factor_of_a_sum_of_velocities`
  -0.001, `category_scale_on_a_ratio_of_roots` -0.001 and
  `shape_and_scale_for_each_variant` -0.0005. The problems of linear
  algebra have the largest positive gaps (0.3 to 0.6): the best models
  are far from the data.

  Some candidates were rejected:
  - A sum of products of disjoint pairs of columns recovered with each
    seed up to 5 pairs, because the terms of an output separate it.
  - Polynomials with coefficients that decrease, and `3.5 m^(3/4)`, had a
    negative gap.
  - Polynomials with spread roots of degree 8 and 9 recovered 4 and 2 of
    8, but they had a negative gap (-0.017 and -0.008).
  - The first form of the shared ratio (`t0 + b`, `t0 * c`) recovered with
    each seed.

- **Outer powers in the scan.** The scan removed only a square root from
  the targets. It now removes a power with each of the exponents 1/2, 2,
  3/2, 2/3, 1/3, 3, -1 and -1/2, so `y^(2/3)` of `power_of_a_ratio` is a
  plain ratio. All problems, 8 seeds, 40 rounds (seeds 1, 101 and 201):
  877, 866 and 880 of 992 before, 882, 875 and 885 after.
  `power_of_a_ratio` went from 3 to 17 of 24. No other problem changed
  by more than 3 runs. The CPU time is the same (1394 s and 1374 s).

- **The selection of the terms of a ratio by the error of the ratio.**
  The regression `z = p - z * q` of a ratio `p / (1 + q)` has a solution
  with almost no `p` and a `q` near -1, if the terms of `q` can
  approximate a constant. Such a selection explained more of `z` than the
  exact terms, so the forward selection did not find `(1 + root(a, 2)) /
  (1 + c)` in any of 12 draws. The selection now compares the selections
  of a ratio by the squared error of the ratio from `z`
  (`Criterion::RatioError`), and keeps the best selections of each size
  (a beam) in place of one. With this criterion and a beam of 8, the same
  test finds the exact ratio in 3 of 12 draws. A beam of 8 with the old
  criterion finds it in none. All problems, 8 seeds, 40 rounds:

  | Version | Seeds 1, 101, 201 | Sum of 2976 | CPU, seeds 1 to 8 |
  |---|---|---|---|
  | Before | 882, 875, 885 | 2642 | 1374 s |
  | Before, 47 rounds | 887, 879, 891 | 2657 | |
  | Error of the ratio, beam of 1 | 896, 902, 904 | 2702 | 1213 s |
  | Error of the ratio, beam of 3 (selected) | 909, 911, 905 | 2725 | 1336 s |
  | Error of the ratio, beam of 8 | 908, 911, 914 | 2733 | 1608 s |

  The CPU time decreases because more runs stop early. With a beam of 8,
  of 24 runs: `two_outputs_with_a_shared_nested_ratio` +21,
  `root_times_ratio` +13, `chain_of_8_products` +13,
  `category_scale_on_a_root` +11, `harmonic_bond` +7, `power_of_a_ratio`
  +7, and `polynomial_of_degree_7` -4.
  The slow test of `exponential` failed with the seeds 7, 8 and 9: each
  search ends at `p / (x - 3) + q` with the loss 1.6e-3, above the target
  1e-3. The recovery of `exponential` did not decrease (16 of 24 before,
  18 with the beam of 3, and 12 of 16 with 100 rounds), so the slow tests
  now try a fourth seed.

- **A ratio whose divisor leads with a product.** The ratio fit writes
  the divisor as `1 + q`, so it has no form for `a * d - b * c`. The
  regression `z * l = p - z * q` gives `p / (l + q)` for a leading term
  `l`. A quotient term `x / z` already gives a divisor that leads with
  one column, so `l` is a random product of two columns. All 165
  problems, 8 seeds, 40 rounds:

  | Version | Seeds 1, 101, 201 | Sum |
  |---|---|---|
  | Before | 1052, 1055, 1044 of 1304 | 3151 |
  | `l` is a product in half of the fits of a ratio | 1052, 1037 | |
  | `l` is a product in 20% of the fits | 1050, 1052 | |
  | A separate shape of the scan and of `Shapes` (selected) | 1061, 1067, 1064 | 3192 |

  A product in place of 1 solves `inverse_of_a_matrix` but takes fits
  from the other problems. As a separate shape, of 24 runs:
  `inverse_of_a_matrix` 0 to 23, `continued_fraction_of_depth_3` +6,
  `solution_of_two_equations` 0 to 5, and no problem changes by more
  than 4 in the other direction. The CPU time of seeds 201 to 208 is
  2583 s before and 2723 s after.

- **A sum of hinges as a shape.** The targets that are a continuous
  function with linear pieces of several columns did not recover: with
  one `min` or `max` at a time, each intermediate expression is a poor
  fit. The new shape of the scan and of `Shapes` is `c + w . x + sum of
  s_k * max(l_k, 0)` with 1 to 3 hinges. The fit repeats two steps from 6
  random starts: find the rows where each `l_k` is more than 0, then
  solve one linear regression for all the constants. It returns the
  smallest number of hinges with a loss of at most 1e-8 on a quarter of
  the rows. Not each such target is a sum of hinges of linear functions:
  the median of three columns, the largest of three columns and the
  overlap of two intervals need a hinge that contains a hinge. The
  second version makes one more fit if the first finds nothing, with
  `max(x_i - x_j, 0)` of two random columns as one more value. All 165
  problems, 8 seeds, 40 rounds, recovered of 8 for seeds 1 and 101:

  | Problem | Before | Hinges | Hinges, and a hinge as a value (selected) |
  |---|---|---|---|
  | `median_of_three` | 1, 0 | 0, 0 | 8, 8 |
  | `range_of_three` | 3, 0 | 8, 8 | 8, 8 |
  | `overlap_of_two_intervals` | 2, 1 | 7, 7 | 8, 6 |
  | `network_with_two_units` | 3, 5 | 8, 8 | 8, 8 |
  | `network_with_three_units` | 1, 0 | 8, 8 | 8, 8 |
  | `network_with_two_layers` | 4, 3 | 7, 7 | 8, 8 |
  | `zigzag_of_5_pieces` | 8, 6 | 8, 8 | 8, 8 |
  | All problems, of 1304 | 1067, 1063 | 1089, 1096 | 1106, 1106 |
  | The other 154 problems, of 1232 | 1013, 1016 | | 1018, 1020 |

  `distance_to_an_interval`, `sum_of_the_two_largest`,
  `zigzag_of_4_pieces` and `three_slopes` recovered 8 of 8 before and
  after, but in 1 round and not in 4 to 13. `overlap_of_two_intervals`
  and `network_with_two_layers` recover through `Shapes`, which fits the
  hinges to a part of the output. `median_of_three_ratios` stays at 0.
  `ratio_of_two_limits` went from 2 and 3 to 0 and 1, and
  `category_scale_on_a_root` from 6 and 7 to 4 and 7; with 32 seeds from
  201 they have 7 and 20 of 32 before, 10 and 22 after, so this is noise.
  The CPU time of seeds 1 to 8 is 2500 s before and 2460 s after. The
  24 problems that use all 40 rounds in both versions take 12% more time
  (6% with the first version): the shape makes all its fits for a target
  that is not such a function. The expression has more nodes than the
  true model (the gap of `range_of_three` is 0.006 and of
  `median_of_three` 0.016), because the simplification of minicas does
  not write `a + max(b - a, 0)` as `max(a, b)`. The recovery does not
  need it.

- **Remove the strategies and edits with no effect.** The test turned off
  one strategy or one edit of `Mutation` for each run. It used the 58
  problems that recover in some runs or need 4 or more rounds, 8 seeds,
  40 rounds (2 minutes for each run). Sum of seeds 1 and 101, of 928,
  with 687 for the full search:

  | Off | Recovered |
  |---|---|
  | `Shapes`, edit `WrapLimit`, `Geometry` (seed 1 only, of 464, full search 341) | 269, 299, 308 |
  | `Thresholds`, edit `ChangeExponent`, `Prune`, edit `WrapEmbedding`, `Linearize`, edit `MultiplyLinear`, `Fit`, `Split`, edit `ChangeOperator`, `Snap`, `Step`, `Crossover`, edit `WrapNonlinear`, `Ratio`, `Dependence`, edit `CombineVariable`, `Pieces`, `Redundancy`, `Reuse` (seed 1 only) | 327 to 335 |
  | `Mutation`, `Share`, `Hoist` | 664, 665, 671 |
  | edits `ReplaceSubtree`, `AddProduct`, `MultiplyEmbedding`; `Affine` | 676, 678, 680, 681 |
  | edit `WrapPolynomial`, `TrunkMutation`, edits `AddPolynomial`, `Collapse`, `AddEmbedding`, `TrunkNew`, edit `ReplaceVariable` | 682 to 686 |
  | edits `Hoist`, `WrapAffine`, `Inline`, edit `HoistDeep` | 690 to 693 |

  The items of the last 2 rows were then off together, on all 165
  problems, 8 seeds, 40 rounds, seeds 1, 101 and 201: 3192 of 3912 for
  the full search and 3196 without the 8 edits and the 3 strategies. The
  8 edits only: 2129 against 2128 (seeds 1 and 101). The 3 strategies
  only: 2117 against 2128. No problem lost more than 5 of 24 runs. The
  code of the 8 edits (`ReplaceVariable`, `WrapAffine`, `Hoist`,
  `AddPolynomial`, `WrapPolynomial`, `AddEmbedding`, `HoistDeep`,
  `Collapse`) and of the 3 strategies (`Inline`, `TrunkNew`,
  `TrunkMutation`) is deleted. `Mutation` has 10 edits. `Hoist`, `Share`,
  `Reuse` and `Geometry` make each trunk expression, and no strategy
  makes a random one.

  A single seed set separates only a loss of about 15 or more, so the
  items of the second row are not all necessary. They stay until a test
  with more seeds.

- **A sum of products as a shape.** The best models of the 18 problems
  that did not recover with 4 seeds and 40 rounds were of three kinds.
  For 6 problems the objective prefers a shorter model (a negative gap):
  `pair_forcefield` and `pair_forcefield_of_distance` return only the
  Coulomb term, `rectangles_in_a_grid` returns `pow(0.537 * n * m + 1.7,
  2)`. For 7 problems the outer structure is correct and a smooth
  expression is in the place of an inner part: `nesting_of_depth_4` has a
  linear function in the place of `root(a / (1 + b) + c, 2)`. For 3
  problems the model is far from the formula:
  `determinant_of_3_columns` (loss 0.37), `solution_of_two_equations`
  (0.54) and `median_of_three_ratios` (0.1). The determinant is a sum of
  6 products of three columns, and no regression had such terms or more
  than 4 terms. The new shape of the scan and of `Shapes` is one
  regression on 1, each column and each product of two or three
  different columns, and then the removal of the terms with no effect.
  16 seeds, 40 rounds: `determinant_of_3_columns` went from 0 to 16 of
  16, in the first round. The 14 problems that recover in part: 120 of
  224 before, 127 after. All 163 problems, 4 seeds: 550 of 652 before,
  562 after; without the determinant no problem changes by more than 2
  runs. The sum of the median times went from 404 s to 415 s.
  `solution_of_two_equations` did not change (4 of 16).

- **`Shapes` on a trunk expression.** `Shapes` changed only outputs, so
  the shapes that no other strategy has (the sum of hinges, the sum of
  products, the power law, the scaled term) did not apply to a trunk
  expression. `Shapes` now chooses a random output or trunk expression.
  For a trunk expression it uses the first-order targets and the weights
  of `trunk_targets`. 23 problems with a trunk, 16 seeds, 40 rounds: 243
  of 368 before, 246 after. The 5 most difficult of them with seeds from
  17: 35 of 80 before, 33 after. The recovery did not change.
  `two_outputs_with_two_shared_parts` took about 16 s for each run and
  not 10 s in both tests; the other times changed in both directions.
  The change stays so that each strategy that fits the data applies to
  the outputs and to the trunk expressions in the same way.

- **A ratio of two sums of products as a shape.**
  `solution_of_two_equations` is `(e * d - b * f) / (a * d - b * c)`. The
  ratio with a leading product of `Ratio` selects at most 4 terms from a
  long list and found it in 4 of 16 runs. The new shape of the scan and
  of `Shapes` solves `y * l = p - y * q` for each term `l` of 1, the
  columns and the products of two columns, and removes the terms with no
  effect. 16 seeds, 40 rounds:

  | Problem | Before | Each ratio | Only a ratio with a loss of at most 1e-8 (selected) |
  |---|---|---|---|
  | `solution_of_two_equations` | 4 | 16 | 16 |
  | `continued_fraction_of_depth_3` | 1 | 15 | 16 |
  | `posterior_probability` | 10 | 16 | 16 |
  | `different_shape_in_each_branch` | 9 | 4 | 6 |
  | `shape_for_each_variant` | 2 | 0 | 1 |
  | 17 problems with ratios and nesting, total of 272 | 142 | 154 | 161 |

  With no limit on the loss, the ratio approximates each smooth target
  and takes the place of other proposals of `Shapes`. With the limit,
  32 new seeds gave `different_shape_in_each_branch` 13 before and 14
  after, and `shape_for_each_variant` 2 and 2. All 163 problems, 4 seeds,
  seeds from 1 and from 5: 563 and 550 of 652 before, 562 and 560 after.
  Over both, the three problems of the table went from 8 to 24 of 24, and
  the other problems lost 7 runs, each change at most 2 of 4. The times
  of the problems that do not recover did not change.

- **The values of a part in `Shapes`.** The failed runs of
  `nesting_of_depth_4` have each outer operation of the formula, and a
  linear function in the place of `root(a / (1 + b) + c, 2)`:
  `kind[...] * min(d, 0.43 * c + 0.22 * a + 0.57) + a`. A test ran
  `Shapes` on such a member with fitted constants, 100 times on the
  linear function and 300 times on a random part. It found the formula 0
  and 0 times. The causes, in the order in which the test found them:

  1. In the rows where the limit is `d`, the solution for the part is
     `d`, but the part can be each larger value. These rows had a weight
     and made the values wrong by up to 0.04. Now a row with a step of
     the derivative at the solution has the weight 0.
  2. No shape fits `root(a / (1 + b) + c, 2)` exactly. The forward
     selection of `Ratio` did not find its 4 terms. Now the ratio of two
     sums of products also fits the squares of the targets.
  3. `Shapes` ordered the proposals by the loss plus the cost of the
     nodes and proposed the first 3. The exact ratio has about 11 more
     nodes than the linear function before the simplification, so it was
     never proposed. Now an exact expression is first.
  4. The constants of `kind` were fitted with the linear function (0.987
     and not 1), so the values of the part had errors of 1% and no shape
     was exact. Now `Shapes` fits the other constants again with a
     polynomial in the place of the part, and it fits an approximate
     ratio together with all constants and keeps it if the result is
     exact. `Regression::pruned` removed all terms with a small effect in
     one step, which left wrong terms for values with errors; it now
     removes half of them in each step.

  After the 4 changes the test finds the formula 100 of 100 times on the
  linear function and 30 of 300 times on a random part. Without the fit
  of an approximate ratio: 0 of 100. Without the polynomial: 85 of 100
  and 24 of 300.

  The search, 16 seeds, 40 rounds, over `nesting_of_depth_3` to `_5`,
  `root_plus_ratio`, `ratio_of_two_limits`,
  `condition_with_a_limited_ratio`, `root_of_a_ratio_plus_a_column` and
  `different_shape_in_each_branch`, recovered of 128 for seeds from 1 and
  from 17:

  | Version | Seeds from 1 | Seeds from 17 |
  |---|---|---|
  | Before | 32 | 29 |
  | All changes without the polynomial | 36 | 36 |
  | All changes (selected) | 50 | 45 |

  `nesting_of_depth_3` went from 11 and 7 to 16 and 14 of 16,
  `nesting_of_depth_4` from 0 and 0 to 3 and 1, `root_plus_ratio` from 1
  and 1 to 6 and 4, `ratio_of_two_limits` from 3 and 3 to 7 and 6.
  `nesting_of_depth_5` did not change (0 and 1). 24 problems with nested
  structure, 16 seeds: 185 of 384 before, 195 after. All 163 problems, 4
  seeds from 1 and from 5: 562 and 560 of 652 before, 565 and 564 after.
  The times did not change.
- **A larger weight of `Shapes`.** After the changes above, 2 of 5 failed
  runs of `nesting_of_depth_4` end one use of `Shapes` from the formula.
  The 8 problems above, 16 seeds: 50 of 128 with the weight 1, 52 with 2
  and 50 with 4, and the time for each run increases (17 s to 25 s for
  `nesting_of_depth_4`). The weight stays 1.

- **Copies of problems with noise.** 7 problems have a copy with noise of
  1% of the standard deviation of the output (`noisy_*`): the nesting
  ladder to depth 4 and 3 problems that an exact shape recovers. The
  target of a copy is a loss of 3e-4; a model with an approximation in
  the place of an inner part has about 1e-3. 16 seeds, 40 rounds,
  recovered of 16:

  | Problem | No noise | Noise, ratio limit 1e-8 | Noise, ratio limit 1e-3 (selected) |
  |---|---|---|---|
  | `nesting_of_depth_1`, `_2` | 16, 16 | 16, 16 | 16, 16 |
  | `nesting_of_depth_3` | 16 | 9 | 12 |
  | `nesting_of_depth_4` | 3 | 0 | 0 |
  | `continued_fraction_of_depth_3` | 16 | 0 | 0 |
  | `solution_of_two_equations` | 16 | 2 | 16 |
  | `determinant_of_3_columns` | 16 | 16 | 16 |

  The sum of products has no limit of the loss, so the noise does not
  change it. The ratio of two sums of products returned a ratio only with
  a loss of at most 1e-8, which is not possible with noise. With the
  limit 1e-3 the problems that a ratio with no limit made worse do not
  change: `different_shape_in_each_branch` 6 of 16 before and 10 after,
  `shape_for_each_variant` 2 and 3. All 170 problems, 4 seeds: 580 of 680
  with the limit 1e-8, 591 with 1e-3. `Shapes` still takes only a loss of
  at most 1e-10 as exact, so its steps for a nested part do nothing with
  noise.

- **A relative limit for an exact part in `Shapes`, for noise.** `Shapes`
  takes a loss of at most 1e-10 on the test rows as exact. Two versions
  replaced this with a limit relative to the other losses. 14 problems
  (9 nested problems with no noise, the 4 noisy copies of the nesting
  ladder and `noisy_continued_fraction_of_depth_3`), 16 seeds, 40 rounds:

  | Version | Recovered of 224 |
  |---|---|
  | Limit 1e-10 (selected) | 102 |
  | Each expression with at most 0.25 of the loss of the present expression is first | 93 |
  | Only an approximate ratio after the fit of all constants, with at most 0.25 of the smallest other loss, is first | 100 |

  The first version made the problems with no noise worse
  (`root_plus_ratio` 6 to 0 of 16, `nesting_of_depth_4` 3 to 0): an
  approximation with a quarter of the loss then stops the fit of an
  approximate ratio. The second version changed nothing, also on the
  noisy copies (`noisy_nesting_of_depth_3` 12 and 11,
  `noisy_nesting_of_depth_4` 0 and 0). Not used.
- **The failed runs with noise.** With noise of 1%, the true model has a
  loss of 1e-4. The failed runs of `noisy_nesting_of_depth_4` end with
  the same model as with no noise, a linear function in the place of the
  root, with a loss of 1.8e-3. The failed runs of
  `noisy_continued_fraction_of_depth_3` end with a ratio that has a
  linear function in the place of the inner fraction, with a loss of
  7e-4. The true model has the better score in each case, so the search
  does not find it. The difference of the losses is about the cost of 1
  node (1e-3), so a correct part with more nodes than the approximation
  has almost no better score.

- **The penalty for each node, with noise.** The objective was
  `score = loss + 0.001 * nodes`. 14 problems (9 nested problems with no
  noise, the 4 noisy copies of the nesting ladder and
  `noisy_continued_fraction_of_depth_3`), 16 seeds, 40 rounds:

  | Penalty for each node | Recovered of 224 |
  |---|---|
  | 1e-3 | 102 |
  | 3e-4 | 119 |
  | 1e-4 | 136 |
  | 3e-5 | 166 |
  | 1e-5 | 167 |
  | 10% of the loss + 1e-5 (selected) | 181 |
  | 3% of the loss + 1e-5 | 170 |
  | 10% of the loss + 3e-5 | 183 |

  A smaller penalty of the old type fits the noise if the noise is
  large. Tables of 200 rows with noise of 10% of the standard deviation
  of the output, 3 seeds, and the loss of the model against the formula
  with no noise on 2000 new rows:

  | Formula | 1e-3 | 3e-5 | 10% of the loss + 1e-5 |
  |---|---|---|---|
  | `2a + 1` | 5 nodes, 2.4e-4 | 19 to 40 nodes, 1.0e-3 to 2.2e-3 | 5 nodes, 2.4e-4 |
  | `a / (1 + b) + c` | 7 nodes, 6.6e-5 | 19 to 33 nodes, 3.2e-3 to 7.4e-2 | 7 nodes, 6.6e-5 |
  | `min(root(a / (1 + b) + c, 2), d)` | 13 to 17 nodes, 2.6e-4 to 1.3e-3 | 23 to 39 nodes, 9.8e-4 to 1.2 | 15 nodes, 8.0e-4 to 1.3e-3 |

  With noise of 3% on the last formula: 8.8e-6 to 5.1e-3 with 1e-3, and
  8.7e-6 to 9.7e-5 with the selected penalty. The relative penalty has
  the effect of the small penalty for small noise and of the large
  penalty for large noise.

  All 170 problems, 4 seeds from 1 and from 5: 591 and 584 of 680 before,
  624 and 625 after. The time for seeds from 1 was 389 s before and 369 s
  after. No problem went from 4 of 4 to less than 3 of 4 in the two
  batches. Gains with no noise: `rectangles_in_a_grid` 0 and 0 to 4 and
  4, `category_scale_on_a_ratio_of_roots` 0 and 0 to 3 and 3,
  `root_plus_ratio` 2 and 0 to 4 and 4, `exponential` 3 and 0 to 4 and 4.
  A noisy copy has a target of 3 times the loss of the true model, so a
  recovered run can have an approximation of an inner part.

- **A relative cost of the nodes in the comparisons of the strategies.**
  The scan, `Shapes`, `Reuse` and the ratio of two sums of products
  compare expressions by the loss plus 1e-3 for each node. A test used
  the form of the objective, `loss * (1 + r * nodes) + f * nodes`, in
  these comparisons. The 14 nested and noisy problems, 16 seeds, 40
  rounds:

  | Cost in the strategies | Recovered of 224 |
  |---|---|
  | `r` 0, `f` 1e-3 (selected) | 181 |
  | `r` 0.1, `f` 1e-5 | 172 |
  | `r` 0.1, `f` 1e-4 | 181 |
  | `r` 0, `f` 1e-4 | 177 |

  With the smallest cost, `root_plus_ratio` went from 16 to 10 of 16 and
  `condition_with_a_limited_ratio` from 10 to 6: the comparison then
  selects larger expressions of a shape, and each run takes longer. No
  problem with noise changed. The cost stays 1e-3 for each node. These
  comparisons select the proposals of a strategy, and the objective then
  decides which ones stay.

- **`Shapes` on a large subexpression.** With the relative penalty, the
  failed runs of `nesting_of_depth_4` and `_5` have the outer operations
  of the formula and a polynomial of 20 to 40 nodes in the place of the
  inner part, with a loss of about 3e-5. `Shapes` selected its part with
  the same probability for each node. A test gave a subexpression a
  probability in proportion to its number of nodes, for a share of the
  calls. 12 nested problems, 16 seeds, 40 rounds:

  | Selection of the part | Recovered of 192 |
  |---|---|
  | Each node the same (before) | 137 |
  | Share 0.5, each subexpression of 4 nodes or more | 140 |
  | Share 0.5, only arithmetic subexpressions | 144 |
  | Share 0.9, only arithmetic subexpressions (selected) | 152 |

  Seeds from 17: 145 before, 154 selected. `nesting_of_depth_5` went from
  1 and 3 to 4 and 5 of 16, `category_scale_on_a_ratio_of_roots` from 14
  and 10 to 14 and 16. `nesting_of_depth_4` did not change (7 and 7
  before, 7 and 8 after). All 170 problems, 4 seeds from 1 and from 5:
  624 and 625 of 680 before, 625 and 629 after. The times did not change.

- **Why `Shapes` does not replace a large approximation.** A test ran
  `Shapes` 200 times on each of 5 failed models of `nesting_of_depth_4`
  (loss 1e-5 to 9e-5, 30 to 60 nodes). No call gave the formula. In the
  model nearest to the formula, the limit is
  `min(f, 0.674 * d + (-1.19)) + 1.19` and the formula has
  `min(root(a / (1 + b) + c, 2), d)`. The fit moved a scale and an offset
  into the two operands of the limit, so the part `f` is
  `0.674 * root(...) - 1.19`, and no shape fits a root plus a constant.
  With the model written as `0.674 * min((f + 1.19) / 0.674, d)`, 81 of
  597 results are the formula.

  A change made `Shapes` do this: if the part is an operand of a limit
  and the other operand is `s * g + o`, it solves for the part in
  `s * part + o`. On the model above, 41 of 598 results are then the
  formula. The other 4 models did not change: they have the formula in
  other forms (`d + min(f - d, c)`, a maximum of a negative part, the
  scale of `kind` in two places). 12 nested problems, 16 seeds, 40
  rounds, seeds from 1 and from 17: 152 and 154 of 192 before, 149 and
  157 after; `nesting_of_depth_4` 7 and 8 before, 8 and 8 after. Not
  used. Each failed run has a different form of the same formula, so one
  rule for one form has no effect on the count.

- **Sine and cosine (minicas 0.9).** The random edits can add `sin` and
  `cos`: a random operation of `ReplaceSubtree` is one of them with the
  probability `PERIODIC_PROBABILITY`, and the edit `WrapPeriodic`
  replaces `e` with `sin(c * e)` or `cos(c * e)`. No strategy and no
  shape has a sine. The 12 problems of `periodic()` have a formula with
  a sine or a cosine; `sine` was an approximation problem before and now
  has the true model `sin(x)`. 16 seeds, 40 rounds, recovered of 16:

  | Problem | Probability 0.05, weight 0.3 | Probability 0.2, weight 1.5 (selected) |
  |---|---|---|
  | `sine` | 14 | 16 |
  | `wave_with_a_phase` | 11 | 16 |
  | `wave_with_a_short_period` | 16 | 16 |
  | `wave_on_a_line` | 13 | 16 |
  | `sum_of_two_waves` | 0 | 2 |
  | `wave_with_a_decreasing_amplitude` | 4 | 10 |
  | `product_of_two_waves` | 2 | 5 |
  | `range_of_a_projectile` | 2 | 8 |
  | `law_of_cosines` | 0 | 0 |
  | `sine_of_a_ratio` | 6 | 14 |
  | `wave_with_an_amplitude_for_each_category` | 12 | 15 |
  | `rotation_of_a_point` | 0 | 0 |
  | Total of 192 | 80 | 118 |

  The 170 other problems, 4 seeds, 40 rounds, seeds from 1 and from 5:
  625 of 680 with minicas 0.9 and no sine (seeds from 1 only), 627 and
  627 with the small probability, 625 and 622 with the large one. The
  difference is noise, so the large probability has no cost that this
  size shows. The CPU time for all problems went from 1349 s to about
  2300 s, because the periodic problems that do not recover run for all
  40 rounds.

  A run that does not recover has a model with no sine and a loss of
  1e-7 to 1e-4: a polynomial, a ratio or a condition with 30 to 60
  nodes. Two models of `sum_of_two_waves` have one sine, of `2.2 * x`
  and of `2.9 * x`, inside a ratio or a condition. The formula has
  `sin(x)` and `cos(3 * x)`. Each gap is positive (0.0001 to 0.002), so the objective prefers
  the formula and the search does not find it.

  Copies of `wave_with_a_phase` and `range_of_a_projectile` with noise
  of 1% recovered with each seed in 4 rounds, but not with a sine: a
  polynomial or a ratio approximates a smooth function of one or two
  columns to a loss far below the noise. The copies did not test the
  sine, so the list of problems does not have them.

- **The shape of the waves (`strategy/waves.rs`).** A polynomial of
  degree 2 plus at most 2 waves `c * m * sin(w * v + p)`, with the
  frequency from one regression for each frequency of a list (see
  `PLAN.md`). The 12 periodic problems, 16 seeds, 40 rounds, and 18
  difficult problems that have no sine (9 problems that changed the most
  in a run of all problems, and the nesting ladder with its noisy
  copies), 8 seeds from 101, 40 rounds:

  | Version | Periodic, of 192 | Difficult, of 144 | CPU time, difficult |
  |---|---|---|---|
  | No shape of the waves | 118 | 98 | 966 s |
  | In the scan and in each call of `Shapes` | 182 | 87 | 1848 s |
  | The same, with a loss of at most 1e-3 and 4 frequencies for each period (was 8) | 176 | 91 | 1702 s |
  | The same, with the orthogonal basis and 128 rows (was 160) | 176 | 88 | 1318 s |
  | In the scan only | 168 | 98 | 957 s |
  | In the scan and in 25% of the calls of `Shapes` | 177 | 98 | 1030 s |
  | In the scan and in 15% of the calls of `Shapes` (selected) | 170 | 98 | 1054 s |

  With the shape in each call of `Shapes`, the difficult problems lost
  about 10 recoveries in each of 3 versions. Of 13 failed models of 4 of
  these problems, 6 had a sine with a long period, such as
  `sin(0.7 * x)`: an approximation of a smooth part. The same 4 problems
  had 5 failed models without the shape, and 4 of these had a sine from
  the random edits. `product_of_two_waves` needs the shape in `Shapes`:
  4 of 16 with the scan only, 11 to 16 with `Shapes`.

  The first version of the scan solved a complete regression (22 to 34
  terms) for each frequency, and a round took 2 times the CPU time. The
  basis of the terms at present leaves a regression of at most 12 terms
  for each frequency.

  The version with 25%, recovered of 16: `sine`, `wave_with_a_phase`,
  `wave_with_a_short_period`, `wave_on_a_line`, `sum_of_two_waves`,
  `range_of_a_projectile`, `law_of_cosines`,
  `wave_with_an_amplitude_for_each_category` and `rotation_of_a_point`
  16, most in round 1; `sine_of_a_ratio` 14, `product_of_two_waves` 11,
  `wave_with_a_decreasing_amplitude` 8 (10 before the shape: the search
  now approximates this table with two sines).

  With 15%, the 9 problems that recover with each seed do not change.
  The 3 others decrease: `sine_of_a_ratio` 12, `product_of_two_waves` 8,
  `wave_with_a_decreasing_amplitude` 6. The difficult problems and the
  CPU time do not change, and all problems give 629 and 625 of 680 and
  44 and 39 of 48. The user selected 15%.

  All problems with 25%, 4 seeds, 40 rounds, seeds from 1 and from 5. The 170
  problems that have no sine: 625 and 622 of 680 before, 630 and 627
  after. The 12 periodic problems: 28 and 28 of 48 before, 45 and 44
  after. The CPU time for all problems: about 2300 s before, 1711 s and
  1855 s after, because the periodic problems stop in round 1.

- **Remainder (minicas 0.10).** The random edits can add `rem`: a random
  operation is a remainder with the probability 0.05, and the edit
  `WrapRemainder` (weight 0.5) replaces `e` with `rem(e, d)`. The
  divisor is a whole number from 2 to 12 or a column. `remainders()` has
  18 problems with a remainder, and 2 of them have a copy with noise.

  The first 12 problems (one remainder of a column, at the top of the
  expression), 16 seeds, 40 rounds, with the random edits only: 67 of
  192. `sum_of_two_angles_in_one_turn` 16 (a condition has the same
  values), `sawtooth_on_a_line` 13, `cost_with_a_charge_for_each_odd_number`
  10, `sawtooth` 8, the 8 others 0 to 6. Of 125 failed models, 6 had a
  remainder.

- **The shape of the remainders (`strategy/remainders.rs`).** A
  polynomial of degree 2 plus terms of `rem(v + o, p)`, with `p` from
  the roughness of the targets in the order of `rem(v, p)` (see
  `PLAN.md`). The same 12 problems: 192 of 192, each in round 1 or 2,
  from the scan of the initial population.

  The first version of the roughness used the residuals of the
  polynomial and a golden-section search. It did not find `1.37` in
  `3 * rem(a + 0.7, 1.37)` or `2.5` in `pow(rem(a, 2.5) - 1, 2)`: the
  polynomial takes a part of the periodic term, and the roughness has
  many local minimums. The regression of the differences on the
  differences of the columns and the search in 4 steps found both.

  6 more problems have a remainder inside a different operation or two
  remainders. These 6 and the 2 noisy copies, 16 seeds, 40 rounds, with
  the shape in each call of `Shapes` and in 15% of the calls: 88 and 68
  of 128. `sum_of_two_sawtooths` was 2 and 0 of 16, because the
  regression with one remainder has a large error. With the search for a
  second remainder on the targets minus the first regression it is 16.

  All 20 problems, 16 seeds, 40 rounds, and the 18 difficult problems of
  the test of the waves (8 seeds from 101), for the probability of the
  shape in `Shapes`:

  | Version | Remainders, of 320 | Difficult, of 144 | CPU time, difficult |
  |---|---|---|---|
  | No shape | | 101 | 1057 s |
  | 15% | 277 | 99 | 1060 s |
  | 50% | 283 | 93 | 1171 s |
  | 100% | 294 | 96 | 1212 s |
  | 100%, 4 divisors for each period in the list (was 8) (selected) | 293 | 95 | 1086 s |

  The difficult problems gave 93 to 101 with no order, which is noise.
  All problems, 4 seeds, seeds from 1 and from 5: the 170 problems with
  no sine and no remainder 629 and 625 of 680 before, 627 and 626 after;
  the remainders 72 and 75 of 80; the CPU time 1768 s and 1856 s (1648 s
  and 1778 s before, with 20 fewer problems).

  The selected version, recovered of 16: `sawtooth_with_a_limit` 15,
  `sawtooth_in_a_ratio` 12, `noisy_sawtooth_with_a_limit` 10,
  `remainder_of_a_ratio` 0, each other problem 16.

### Code structure

- **One least squares fit (`LinearFit`).** `trunk::affine_fit`,
  `power::line`, `Profile::replacement` and `geometry::quadratic_fit` each
  had their own sums. They now use `linalg::LinearFit`: the sums of the
  values minus their means, then the Cholesky solver. The squared error
  is the sum over the rows and not `syy - scale * svy`. The results are
  equal in exact arithmetic, but the order of the floating-point
  operations changes, so each search takes a different path. All
  problems, 8 seeds, 40 rounds, before and after:

  | Seeds | Before | After |
  |---|---|---|
  | 1 to 8 | 889 of 992 | 877 |
  | 101 to 108 | 870 | 866 |
  | 201 to 208 | 877 | 880 |

  28 problems changed, 17 down and 10 up. The 4 problems with the
  largest change, on new seeds (48 from 301, then 96 from 501 for two of
  them), before and after: `zigzag_of_5_pieces` 38 and 37 of 48,
  `harmonic_bond` 36 and 39 of 48, `soft_pair_potential` 9 and 10 of
  144, `polynomial_of_degree_7` 113 and 118 of 144. The differences are
  noise. The CPU time of the first run is the same (1360 s and 1359 s).

## Molecular forces

The data is ethanol from the sGDML CCSD(T) set (9 atoms, 1000 frames for
the search and 1000 other frames for the test, forces in kcal/mol/Å). The
files are in `data/`, which git ignores. `scripts/md_pairs.py` and
`scripts/md_local.py` write the tables. Each result is one seed. The test
loss is the loss on the test frames, so 1 is the loss of the mean.

- **The force along the direction to a second atom** (`md_pairs.py`). One
  row for each ordered pair of atoms. The inputs are the two elements,
  the distance, and the element and two distances for each of `k` extra
  atoms. A linear model for one pair of atoms explains 50% to 97% of the
  variance from the distance for a bonded pair, and 0% to 30% for a pair
  with no bond. With 3 extra atoms it explains 85% to 97% and 44% to 97% (30 of the 72 pairs measured).
  - One pair (C0 to C1), 3 extra atoms, 1000 rows, 120 s: holdout loss
    0.072 with 17 nodes. The 16 bonded pairs, 2400 rows, 120 s: 0.095
    with 44 nodes.
  - All 72 pairs, 7200 rows, 240 s, default penalty: a constant, for 3, 5
    and 7 extra atoms and for each order of the extra atoms.
  - All pairs, `--relative-complexity 0.02`, 240 s: test loss 0.63 (3
    extra atoms) and 0.53 (5) with the extra atoms in the order of the
    distance in the frame, 0.57 and 0.62 in the order of the mean
    distance. A random order gives a constant.
  - All pairs, `--relative-complexity 0.001`, 960 s: 0.26 (3 extra atoms,
    173 nodes) and 0.24 (5, 244 nodes). With 0.0001 and 5 extra atoms the
    loss is 0.19 on the rows of the search and 0.44 on the test frames.
  - A column with the cosine of the angle at the first atom did not help:
    0.71 and 0.51 against 0.63 and 0.53.
- **The force in a local frame of the atom** (`md_local.py`). One row for
  each atom, 9000 rows. The axes come from the two nearest neighbours.
  The outputs are the three components of the force. The inputs are the
  element of the atom and, for each of `k` neighbours, the element, the
  distance and the unit vector in the axes.
  - Default penalty, 240 s: a constant for 3 and 5 neighbours.
  - `--relative-complexity 0.02`, 5 neighbours, 240 s: test losses 0.24,
    0.38 and 0.29 with 57 nodes. The first output is `a / r1 + b`.
  - The same run for 960 s more: 0.087, 0.135 and 0.124 with 156 nodes.
    The error of a force component is 8.8 kcal/mol/Å (root mean square),
    and the standard deviation of a component is 27.4. The loss on the
    rows of the search did not decrease in the last 20 rounds.
  - For each element of the atom, the test losses are 0.02, 0.13 and 0.23
    for H, 0.23, 0.17 and 0.07 for C, and 0.18, 0.12 and 0.77 for O.
- The local frame is the better table. The default penalty does not
  start on either table, because no small expression decreases the loss
  by 10%. The models repeat one structure for each neighbour.
- **Slot sums** (`--slots el,r,ux,uy,uz`). The table is the local frame
  with 5 neighbours and each unit vector column (`md_local.py
  --all-components`), 9000 rows. Each run has 240 s, 4 threads and
  `--relative-complexity 0.02`. The value is the sum of the three test
  losses.
  - No slots, seeds 0 and 1: 0.86 and 0.96, with 73 and 52 nodes.
  - Slots, seeds 0, 1 and 2: 0.52, 0.71 and 0.51, with 138, 106 and 148
    nodes. The `Slots` strategy chose a shape with a probability in
    proportion to the part of the squared residuals that the shape
    removes.
  - Slots with the weight `gain / (1 - gain + 0.01)` for a shape, seeds
    0, 1 and 2: 0.48, 0.61 and 0.62. The difference from the weight
    before is in the range of the seeds. The weight stays, because the
    strategy then selects a shape with no error in a few uses.
  - A model has slot sums of the form of a bond, for example
    `t1 = (el0[C: el[H: 208, C: 762, O: 674], ...] + el0[C: el[H: -435, C:
    -989, O: -788], ...] / r) * uz`, used in `f3`.
  - The default penalty (0.1) still gives a constant, with 5 and with 8
    neighbours. The loss of a candidate is the sum over the three
    outputs, so a slot sum that removes most of the loss of one output
    removes less than a third of the loss of the candidate, and each
    node costs 10% of the loss.
  - 8 neighbours with 0.02: 1.11 (seed 0), worse than 5 neighbours in the
    same time. A round is slower, and the run had 57 rounds against 72.
- **One expression that several slot sums share** (`SharedSlots`). A
  trunk expression that uses a stem can use the earlier trunk
  expressions, so `t0 = g(el0, el, r)`, `t1 = t0 * uy` and `t2 = t0 * uz`
  give two outputs one function of the element and the distance. The
  table and the settings are those of the slot sums above. Two runs went
  at the same time. The value is the sum of the three test losses.
  - The search before the change, seeds 0 and 1, under the same load: 0.48
    and 0.61 (136 and 121 nodes, 76 and 49 rounds).
  - The new search with the weight 0 for `SharedSlots`: 0.52 and 0.66
    (119 and 112 nodes). The change of the evaluation and of the joint
    fit has no clear cost.
  - `SharedSlots` in half of the uses of `Slots` (a weight near 1), seeds
    0, 1 and 2: 0.74, 0.77 and 0.74 (83, 73 and 81 nodes, 41 to 48
    rounds).
  - The weight 0.3: 0.78 and 0.55 (69 and 106 nodes). The model of seed 1
    has no shared expression.
  - Each model with a shared expression has the form of a bond, `t0 =
    a[el0, el] + b[el0, el] / r`, used as `t0 * uy` and `t0 * uz`. The
    loss decreases faster in the first 20 rounds (0.92 against 1.37 for
    seed 0). Then it stops near 0.68, and the search before the change
    continues to 0.41. The score is equal or better (1.71 to 1.85 against
    1.67 to 2.00), because the model is smaller. The test loss is worse.
  - The default penalty (0.1) still gives a constant. A shared expression
    with an embedding over two elements has about 20 nodes, and no such
    expression removes two thirds of the loss.
  - Result: no gain in 240 s with the strategies that change a site
    unable to change an expression of the slot level. See the next item.
- **Each trunk expression of the slot level is a site.** Each slot gets a
  target from the errors of the outputs (`trunk_targets`), so `Fit`,
  `Dependence`, `Shapes` and the other strategies that change a site
  change a slot sum and a shared expression. Same table and settings,
  seeds 0 and 1, two runs at the same time. The value is the sum of the
  three test losses.

  | Search | Test loss | Score | Nodes | Rounds |
  |---|---|---|---|---|
  | Before the shared expression | 0.48, 0.61 | 1.67, 2.00 | 136, 121 | 76, 49 |
  | Sites, `SharedSlots` weight 0 | 0.54, 0.41 | 1.77, 1.85 | 121, 184 | 66, 51 |
  | Sites, `SharedSlots` weight 1 | 0.41, 0.59 | 1.31, 1.59 | 137, 90 | 34, 34 |

  - With `SharedSlots`, the score is better for both seeds and the test
    loss is equal or better, in half of the rounds. The models have
    shared expressions that the site strategies changed, for example a
    piecewise function of `r` with an embedding over `el0` and `el`, used
    with `ux`, `uy` and `uz`. Seed 0 no longer stops near 0.68. Seed 1
    stops at 0.54 after round 20.
  - The sites alone (weight 0) give no clear change of the test loss.
  - The first version built a slot batch for each trunk expression that
    uses an earlier one, in each evaluation: 29 and 30 rounds, and test
    losses of 0.47 and 0.59. A profile showed the copy of the category
    columns first. One batch for the whole search with a column for each
    trunk expression gives 34 rounds.
  - Result: the weight of `SharedSlots` is 1. Two seeds are few, and the
    gain of the test loss is in the range of the seeds. The gain of the
    score is not.
  - minicas 0.12 has `Batch::with_column`, and a batch shares its columns
    with its copies. The slot batch with the columns of the trunk
    expressions is then not a copy, and the one batch for the whole
    search is not necessary. The same four runs give the same models and
    35 rounds against 34 with `SharedSlots`, 66 and 52 against 66 and 51
    without. The copy of a batch is thus not the cause of the slow
    rounds.
  - A profile of a run with `SharedSlots` after 90 s: the joint fit has
    most of the time. `Problem::trunk_states` is first (about a third of
    the time of the threads that work), then the evaluation of a block,
    `Problem::linearise` and the derivatives of a block. The loop of
    `trunk_states` filled a buffer for each sample and then copied it.
    With the derivatives written directly to their place, the runs have
    36 rounds against 35, so that copy was not the cause. The models with
    `SharedSlots` have 9 and 3 trunk expressions of the slot level, and
    the models without it have 1 and 4. Each one is evaluated and
    differentiated for 45 000 samples in each step of the fit, against
    9000 rows for an output. The number of rounds in a fixed time thus
    decreases with the number of slot expressions in the population.
    Seed 1 gives a different model after the change of the order of the
    additions (test loss 0.49 against 0.59, score 1.58 against 1.59).
- **The fit of a large table on a subsample.** The table of molecular
  forces has 9000 rows and 45 000 samples of the slots. The last stage of
  the fit used all rows. Same table and settings as above, seeds 0 and 1,
  two runs at the same time. `off` and `on` are the weights 0 and 1 of
  `SharedSlots`. The test loss is the sum for the three outputs, and the
  loss is that of the rows of the search.

  | Last stage of the fit | Shared | Rounds | Test loss | Loss | Score | Nodes |
  |---|---|---|---|---|---|---|
  | All rows | off | 66, 52 | 0.54, 0.41 | 0.49, 0.36 | 1.77, 1.85 | 121, 184 |
  | One subsample | off | 89, 100 | 0.50, 0.56 | 0.47, 0.53 | 1.67, 1.74 | 115, 102 |
  | One subsample, `Fit` on all rows with 0.25 | off | 86, 61 | 0.47, 0.53 | 0.42, 0.47 | 1.74, 1.75 | 144, 123 |
  | A random subsample of 5, `Fit` as above | off | 99, 67 | 0.40, 0.66 | 0.37, 0.59 | 1.58, 1.84 | 149, 98 |
  | All rows | on | 36, 36 | 0.41, 0.49 | 0.34, 0.45 | 1.31, 1.58 | 137, 117 |
  | One subsample | on | 49, 47 | 0.61, 0.39 | 0.31, 0.32 | 1.77, 1.68 | 221, 198 |
  | One subsample, `Fit` on all rows with 0.25 | on | 33, 58 | 0.36, 2.93 | 0.31, 0.43 | 1.60, 1.59 | 192, 125 |
  | A random subsample of 5, `Fit` as above | on | 44, 49 | 0.43, 0.54 | 0.37, 0.45 | 1.29, 1.74 | 118, 136 |

  - A subsample has 8192 samples (1638 rows). With one subsample, each
    fit uses the same rows, and the longer fit of `Fit` runs to its
    strict limit on them. With 5 subsamples that have no row in common,
    each new candidate draws one, and the longer fit on a subsample has
    the usual limits.
  - The rounds increase by a quarter to a half in most runs. The number
    of rounds changes much between two seeds.
  - The test loss and the score show no clear difference between the
    four versions. The range between two seeds (0.1 to 0.25) is larger
    than a difference between two versions. Two seeds and 240 s cannot
    decide.
  - The test loss of 2.93 has one cause: one row of 9000 has 85% of the
    squared error of `f2`. The row is an H atom with `r1 = 0.90`, shorter
    than the bonds of the rows of the search, and the model gives -3073
    for a force of -38. This is an error of the model outside its range,
    not an effect of the subsample.
  - Result: the last version stays. It costs less for each round, and no
    measurement shows a loss. The gain is not proved. A test with more
    seeds and a longer time is necessary to rank the versions.
  - One seed (10) for 600 s, `SharedSlots` on, the two versions at the
    same time. All rows: test loss 0.329 (0.067, 0.150 and 0.112 for the
    three outputs), loss 0.241, score 1.354, 216 nodes, 46 rounds. A
    random subsample of 5: test loss 0.321 (0.077, 0.134 and 0.110), loss
    0.274, score 1.407, 194 nodes, 57 rounds. The two versions are equal
    for this seed. The search with the subsamples has a loss of 0.30
    after three quarters of its rounds, and the search on all rows has
    0.90 there and 0.24 at the end. Both test losses are lower than each
    result for 240 s, so the search still makes progress after 4 minutes.
    One seed does not rank the versions.
- **The problem suite after the slot changes.** Every problem, 8 seeds, 60
  rounds. No problem has slots. The commit before the shared expression,
  the commit with the slot sites, and the same code with minicas 0.12
  each recover 1500 of 1616 runs, with the same number of recovered
  seeds, the same rounds, the same loss and the same gap for each
  problem. The sum of the times is 725 s with minicas 0.11 and 691 s
  with minicas 0.12, on a machine with other work.
  The code with the subsamples for a large table gives the same report
  again: no table of the suite is large.
- **The problem suite with minicas 0.14.** Every problem, 8 seeds, 60
  rounds. minicas 0.13 combines the constants of a sum or a product with
  a constant embedding, and minicas 0.14 lets `prune` propose a constant
  for a subexpression whose values differ only by rounding. The commit
  before the two updates (minicas 0.12) recovers 1502 of 1616 runs, and
  the code with minicas 0.14 recovers 1497. Eight problems change:
  `condition_with_a_limited_ratio` 7 to 4, `soft_pair_potential` 5 to 2,
  `nesting_of_depth_4` 6 to 5, `ratio_of_two_limits` 7 to 6,
  `two_outputs_with_a_shared_ratio` 7 to 6,
  `shape_and_scale_for_each_variant` 3 to 5, `polynomial_of_degree_7` 4
  to 5 and `shape_for_each_variant` 3 to 4. The sum of the times is
  628 s and 658 s.
  The seeds 9 to 32 of four of these problems and of
  `noisy_nesting_of_depth_4`, 60 rounds, do not repeat the losses:
  `soft_pair_potential` 9 to 13 of 24, `nesting_of_depth_4` 13 to 15,
  `shape_and_scale_for_each_variant` 12 to 14,
  `condition_with_a_limited_ratio` 19 and 19,
  `noisy_nesting_of_depth_4` 24 and 24, in total 77 and 85 of 120. The
  difference of the suite is noise. The test does not separate the
  effect of minicas 0.13 from the effect of minicas 0.14.
- **The problem suite with minicas 0.15.** Every problem, 8 seeds, 60
  rounds. minicas 0.15 combines the embeddings with the same selector,
  and it keeps a constant with a constant embedding. The code with
  minicas 0.14 recovers 1497 of 1616 runs, and the code with minicas
  0.15 recovers 1496. Three problems change: `soft_pair_potential` 2 to
  5, `shape_for_each_variant` 4 to 1 and `nesting_of_depth_4` 5 to 4.
  The sum of the times is 2120 s and 2111 s, with the two runs on the
  same machine one after the other.
  The seeds 9 to 32 of two of these problems, 60 rounds, do not repeat
  the differences: `shape_for_each_variant` 10 and 10 of 24,
  `soft_pair_potential` 13 to 10. The difference of the suite is noise.
- **Changes for the constants of a large model.** A model of the molecule
  tables from a long run had embeddings with almost equal entries
  (`el3[O: -1.278, H: -1.280, C: -1.276, N: -1.265]`), a term with a
  column that is 0 in each row (`- 1/4 * uz2 * r3`), a constant term in a
  slot sum that the output subtracted again, and, in another run, 43
  constants above 10 000 in a trunk expression that its uses multiplied
  by about 0.005. minicas 0.13 to 0.15 already merges a constant with
  an embedding of constants and moves a common term out of the entries.
  Four changes cover the other cases:
  - The post-processing replaces a real input column that has one value
    with that value.
  - `Prune` also replaces an embedding of constants whose values differ
    by at most 10% with one constant.
  - The objective counts a constant as one more node for each factor of
    10 above 10 000 (`--constant-complexity`).
  - `Rescale` (weight 0.5) moves a power of 10, or a constant term,
    between a trunk expression and its uses.

  Each change has a test on a synthetic model. A short search does not
  show them: on `md_all_k5.small.train.csv`, 60 rounds, seed 0,
  `--relative-complexity 0.02`, the best model has 3 nodes and a loss of
  3.0 before the changes, with them, and with `--constant-complexity 0
  --weight rescale=0`. A test of the effect needs a long run on the
  molecule tables.
  The problem suite, 8 seeds, 60 rounds, does not get worse: 1496 of
  1616 runs before and 1498 after, and the sum of the times is 2111 s
  and 2138 s. 22 problems change by 1 to 4 runs, because the new
  strategy changes the random numbers of each search. The largest are
  `condition_with_a_limited_ratio` 4 to 8, `soft_pair_potential` 5 to 2,
  `shape_for_each_variant` 1 to 3 and `nesting_of_depth_5` 2 to 0. The
  seeds 9 to 32, 60 rounds, with the part for the constants and with
  `decade=0`: `lennard_jones_pair` 7 and 7 of 24, `soft_pair_potential`
  13 and 11, and the 5 problems with `nesting_of_depth` in the name 186
  and 183 of 216 (`nesting_of_depth_5` 5 and 6).
  Not done: an expression in an entry of an embedding
  (`N: el[C: -1.38e-5 * t0 * t1 + 24.1, ...]`) stays. Each node of such
  an entry already counts in the score, and minicas moves a term out
  only if each entry has it.
- **More cases for `Prune` and `Rescale`** (with minicas 0.16). A model
  of a later run on the molecule tables still had embeddings with
  entries that differ by 1% to 6%, terms with a coefficient near 1e-7, a
  constant term in a slot sum, and a scale that a slot sum and several
  uses with different factors shared. The first version of the two
  strategies missed these cases:
  - `Rescale` changed one random trunk expression in a use, so the best
    member got the correct one about one time in 300 rounds. It now goes
    through each trunk expression.
  - `Rescale` moved only a power of 10, and only for a constant above
    10 000. It now also tries the factors that remove one constant
    (`exact_factors`).
  - The constant term of a piecewise trunk expression did not move.
  - `Prune` replaced an embedding only if each entry was a constant, and
    not an embedding of embeddings. It replaced all such embeddings of
    an expression in one candidate, so one embedding that the data needs
    kept the others.
  - No strategy removed a term with very small values. `Prune` now makes
    a candidate without each term below 0.001 of its sum.

  Each case has a test on a synthetic model. The limit of 10% for the
  spread of an embedding did not change: entries that differ by 1% to
  6% are below it. If such an embedding stays, the score keeps it. A
  constant has 3 nodes fewer, and for a model with 500 nodes these allow
  an increase of the loss by about 0.6% only.
  The problem suite, 8 seeds, 60 rounds: 1498 of 1616 runs before and
  1508 after, and the sum of the times is 2138 s and 2097 s. 19 problems
  change by 1 to 5 runs. The largest are `nesting_of_depth_5` 0 to 5,
  `soft_pair_potential` 2 to 6 and `condition_with_a_limited_ratio` 8 to
  6. No other seeds were run, so the difference can be noise.
- **More molecules and two families of methods** (`md_local.py` with
  `MOLECULE,SOURCE=PATH` inputs). The files come from the sGDML site
  (`quantum-machine.org/gdml`), all with forces in kcal/mol/Å and only
  the elements H, C, N and O.
  - Coupled cluster, 1000 frames for the search and 500 to 1000 other
    frames for the test: ethanol (CCSD(T), cc-pVTZ), malonaldehyde and
    benzene (CCSD(T), cc-pVDZ), toluene (CCSD(T)) and aspirin (CCSD). No
    file has N.
  - MD17 (PBE+TS, 100 000 to 990 000 frames): the same five molecules and
    naphthalene, salicylic acid, uracil, paracetamol and azobenzene.
  - MD22 (PBE+MBD, 10 000 to 85 000 frames): the peptide Ac-Ala3-NHMe (42
    atoms), the fatty acid DHA (56), the sugar stachyose (87) and the DNA
    base pairs AT-AT (60) and AT-AT-CG-CG (118).
  - rMD17 on figshare did not download (an empty reply).
  - The tables are in `data/tables/`, with 5 neighbours and each unit
    vector column. `md_all_k5.train.csv` has 215 704 rows: each frame of
    the coupled cluster files for the search (66 000 rows) and 10 000
    rows for each PBE file. `md_all_k5.small.train.csv` has 29 749 rows,
    1500 for each file. `md_all_k5.test.csv` has 336 624 rows: the
    coupled cluster test files and 20 000 rows for each PBE file. No
    frame of a PBE file is in a table for the search and in the test
    table.
  - The columns `mol` and `src` name the molecule and the method. Use
    `--ignore mol --ignore frame --ignore i`. With no `--ignore src`, the
    source is an input.
  - **The best model for ethanol does not apply to another molecule.**
    The model of the 600 s run with subsamples has the test losses 0.08,
    0.13 and 0.11 for ethanol. On the coupled cluster test frames of
    malonaldehyde, benzene, toluene and aspirin, most of its losses are
    between 6 and 120, and the lowest is 0.47.
  - **The difference between the two families, measured.** Each coupled
    cluster frame has the geometry of one MD17 frame, so the two forces
    for the same geometry can be compared (300 frames for each molecule,
    after a rotation of the MD17 frame). The root mean square of the
    difference of a force component, in kcal/mol/Å, and its square as a
    part of the variance of a component:

    | Molecule | Difference | Part of the variance |
    |---|---|---|
    | ethanol | 6.26 | 0.053 |
    | malonaldehyde | 3.86 | 0.016 |
    | benzene | 4.22 | 0.036 |
    | toluene | 4.32 | 0.021 |
    | aspirin (CCSD) | 6.60 | 0.044 |

    A model with no `src` input gives one force for the two families. With
    equal weights its best force is the mean of the two, so its loss on
    each family cannot be below a quarter of this part. The best model for
    ethanol has an error of 8.8, so the difference of the methods is
    smaller than the error of the model, but not much smaller.
  - **The weight column `w`.** 1 for the coupled cluster rows and 0.75
    for the PBE rows. The value is `e^2 / (e^2 + d^2)` with the error of
    the best model `e = 8.8` and the mean difference `d = 5.2`. A lower
    model error gives a lower weight: 0.5 for `e = 5.2`. Each row with N
    and each MD22 molecule is a PBE row, so a small weight for PBE also
    removes these from the loss. Aspirin has the weight 1: no file
    compares CCSD with CCSD(T).
  - A search on the large table with `--weight-column w`, the slots, 4
    threads and `--time 90s` reads the table and runs, but it has 3
    rounds in 215 s and returns two constants and `uy1`. A round on
    215 704 rows is too slow for a short comparison. The small table is
    for the search. No search on the small table is measured yet.
- **The time before the first round.** On the large table of molecular
  forces (215 704 rows, 26 number columns), `--rounds 0` takes 106 s on
  one thread. A profile gives 98% of this time to the scan of the shapes
  for the initial population (`Shape::expressions`). The scan accepts
  only a loss of at most 1e-6, so on forces with noise it returns no
  candidate.
  - With at most 16 384 rows for the scan: 11.4 s for the large table,
    and 9.7 s against 15.9 s for the small table (29 749 rows).
  - The ethanol table (9000 rows) is below the limit. The model after 3
    rounds is the same, and no table of the suite is large.
  - Not done: the scan on several threads. The scan draws its random
    columns from one generator in sequence, so each shape then needs its
    own generator, and the result for each seed changes.
  - `--time` does not include the time before the first round.
- **The time of a round on a large table.** The large table of molecular
  forces, 8 threads, 5 rounds, seed 0, `--relative-complexity 0.02`. A
  round has one job for each member, and one job runs on one thread. The
  sum of the times of the jobs divided by the longest job is the largest
  number of threads that a round can use.

  | Version | 5 rounds | Jobs of a round | Longest job | Sum / longest |
  |---|---|---|---|---|
  | All rows | 163 s | 227 to 278 s | 11 to 14 s | 18 to 20 |
  | `Slots` and the fit of `Shapes` on 16 384 rows | 45 s | 47 to 58 s | 3.3 to 4.1 s | 14 to 16 |
  | Also the other steps of `Shapes` | 36 s | 36 to 40 s | 1.0 to 2.9 s | 13 to 38 |

  - With all rows, `Slots` has 66% of the time of the jobs (11.8 s for a
    job) and `Shapes` has 24% (4.4 s). Both use 98% of it to make the
    candidates. The longest post-processing of one candidate is 0.3 to
    1.4 s. The main thread waits for the jobs for 99.9% of a round, so
    the copy of the population and the insertion are not a cost.
  - A run with 160 threads on another machine had about 25 threads in
    use. This agrees with the first row.
  - The times include 11 s before the first round. In the last version a
    job of `Slots` takes 0.7 s and a job of `Shapes` 0.4 s.
  - The ethanol table (9000 rows) is below the limit, and the model
    after 6 rounds is the same.
  - **The loss, one seed.** The large table, 4 minutes, 3 threads for
    each run, three runs at the same time. The test loss is the weighted
    loss of `f1`, `f2` and `f3` on `md_all_k5.test.csv`.

    | Version | `--relative-complexity` | Rounds | Loss | Test loss | Nodes |
    |---|---|---|---|---|---|
    | All rows | 0.02 (4 threads) | 4 | 3.0006 | 1.000, 1.001, 1.000 | 3 |
    | Limit | 0.02 (4 threads) | 19 | 3.0001 | 1.000, 1.000, 1.000 | 3 |
    | All rows | 0.001 | 4 | 2.514 | 0.991, 0.930, 0.607 | 72 |
    | Limit | 0.001 | 8 | 2.467 | 0.461, 0.993, 1.000 | 39 |
    | Limit | 0.005 | 11 | 2.304 | 0.534, 0.940, 0.835 | 51 |

  - With 0.02, which starts on the ethanol table, the search on the
    merged table returns constants. With 0.005 and 0.001 it starts.
  - The limit gives 2 to 5 times the rounds and no higher loss. One seed
    and 4 minutes do not rank the two versions by the loss. The rounds
    become slower when the models have more nodes: the fit and the loss
    on all rows are then the largest cost.
- **One count of nodes for the score and the limits.** Before, only the
  score counted an embedding as 4 nodes and an entry with no variable as
  0. The limit of the size of an expression and the printed `nodes`
  counted each entry, so an embedding of constants over a category with
  4 variants had 5 nodes for the limit. Each count now uses the count of
  the score. An entry that is an embedding has a variable, so an
  embedding over two category columns with 4 variants each has 20 nodes
  (21 for the limit before). A table with no category column has the same
  search as before.
  - The 10 problems with a category column, 16 seeds, 40 rounds: 160 of
    160 before and 158 of 160 after. The two runs are of
    `category_scale_on_a_ratio_of_roots`.
  - That problem on 144 other seeds (`first-seed=100` and `200`): 138
    before and 137 after. With the first 16 seeds, 154 and 151 of 160.
    The difference is in the range of the seeds.
  - Not measured: the effect on the table of molecular forces.
- **The longest jobs when the models have 58 nodes.** The large table of
  molecular forces, a checkpoint after 17 rounds with
  `--relative-complexity 0.005`, 4 more rounds, 8 threads. The jobs of a
  round take 92 to 133 s together. The longest job takes 5 to 17 s.
  - `Geometry` takes 3.8 s for a job, 3.3 s of it to make the candidates.
    It evaluated the candidate over all rows two times for each of its
    quantities. With one evaluation for each job: 0.9 s for a job, the
    same models, and 376 s of CPU time against 461 s for the 4 rounds.
  - `Fit` runs the longer fit on all rows for a quarter of its jobs
    (`FitEffort::LongAllRows`). One such job takes 7 to 17 s: the joint
    fit, and the same fit again after the thresholds are tuned. Most
    rounds have such a job, and it sets the time of the round when there
    are many threads.
  - The other steps on all rows are the loss of a candidate and the
    values of its trunk expressions (0.1 to 0.4 s for a job) and the
    tuning of the thresholds (0.8 s for a job of `Split`).
- **Chunks of the rows on several threads.** A table with at least
  32 768 rows has chunks of 8192 rows. The joint fit, the values of the
  trunk expressions and the residuals of a candidate calculate the
  chunks in parallel.
  - The same 4 rounds, 8 threads: 58 s against 68 s. The best loss is
    2.124599 in both. The model is the same with 3 threads and with 8.
    The CPU time is 432 s against 376 s, so the chunks cost about 15%
    more work when each thread already has a job.
  - A population of 4 with only `Fit` jobs (`-n 4 --weight fit=1000`),
    60 rounds, 8 threads, so that 4 threads have no job: the rounds take
    21 s against 42 s, with the same loss.
  - The ethanol table (9000 rows) has no chunks, and the model after 6
    rounds is the same.
  - Not measured: a machine with many more threads than 8, which is the
    case that the chunks are for. Not parallel: the tuning of the
    thresholds, which is in minicas.
- **mimalloc as the allocator of `autofit`.** A static musl build on a
  machine with 160 threads had about 96% of its CPU time in the kernel
  and about 550 000 page faults for each second (measured by the user).
  A build of the same source with glibc did not. The search allocates
  vectors with one value for each row (1.7 MB for 215 704 rows), and the
  allocator of musl gets each such vector from the kernel and returns it.
  - macOS, 8 threads, two runs of each version. The large table, 4
    rounds from the checkpoint: 54 and 57 s with the allocator of the
    system, 58 and 61 s with mimalloc. The ethanol table, 12 rounds:
    15.4 and 15.2 s against 14.7 and 14.8 s. The models are the same.
    mimalloc has no clear effect on macOS.
  - Not measured here: the musl build, which is the reason for the
    change. The examples `recovery_report` and `profile` still use the
    allocator of the system.
- **More neighbours and more biomolecules** (`md_all_k16` tables).
  `scripts/md_local.py` now reads four more formats, and
  `scripts/md_fetch.py` downloads the files from Zenodo (8.9 GB).
  `scripts/md_tables.sh` writes the tables.
  - PBE0+MBD, all from the same group and the same settings: QCell
    (record 18385612: 16 000 lipid structures of 125 to 402 atoms,
    sugars, nucleic acids, and 30 000 structures of water with the ions
    Na, K, Mg, Ca and Cl), the GEMS data (record 10720941: 2.7 million
    general protein fragments of 2 to 120 atoms, 5624 fragments of
    crambin of 230 to 321 atoms, and the peptides AcAla15NMe and
    AcAla15LysH+), and the SPICE dipeptides and the DES15k dimers of the
    SO3LR data (record 14779793).
  - revPBE-D3(BJ): the solvated protein fragments (record 2605372, 2.7
    million structures). The general protein fragments of GEMS have
    about the same number of structures and atoms, so the two files
    probably have many geometries in common.
  - The forces of these files are in eV/Å. The tables have kcal/mol/Å.
    The new elements are P, S, F, Cl, Na, K, Mg and Ca.
  - No file with forces from a quantum method for a lipid bilayer was
    found. The lipid structures of QCell are fragments.
  - The tables have 16 neighbours and each unit vector column, 89
    columns. `md_all_k16.train.csv` has 1 174 413 rows,
    `md_all_k16.small.train.csv` has 118 635 and `md_all_k16.test.csv`
    has 1 143 928. The table for the search has 150 000 rows for the
    lipids and the protein fragments, 100 000 for the sugars, the nucleic
    acids, crambin, the dipeptides and the solvated fragments, 50 000 for
    the ions in water and the dimers, 20 000 for each AcAla15 file, and
    the rows of the `md_all_k5` table for the sGDML files.
  - The tables divide the frames, not the rows: each atom of a frame is
    in the same table, and no frame is in a table for the search and in
    the test table (checked). The test frames of a file are between the
    frames for the search, so the test has the same molecules in other
    geometries. A test with molecules that the search did not see is not
    done.
  - A frame with fewer than 17 atoms has padded neighbours (`--small
    pad`: the element `X`, the distance 100, the unit vector 0). 14% of
    the rows of the table for the search have padding: 39 204 rows have
    8 real neighbours, 124 026 have 10 to 15, and 2145 have 2 to 7.
  - The weight column `w`: 1 for coupled cluster, 0.9 for PBE0+MBD and
    0.75 for PBE+TS, PBE+MBD and revPBE-D3(BJ). The value 0.9 is an
    estimate. No file compares PBE0+MBD with coupled cluster.
  - The columns `mol`, `src`, `frame` and `i` are not inputs. Use
    `--ignore mol --ignore src --ignore frame --ignore i`. This replaces
    the note above that lets the source be an input.
  - `md_local.py` calculates each atom of a frame in one step. The same
    arguments give the same bytes as the version before for the sGDML
    files. The three tables take 157 s.
  - A search reads a table with 16 slots and padding: 140 000 rows of
    the new files, `--relative-complexity 0.005`, 8 threads, 3 rounds in
    260 s, with constants as the result. No search on the new tables is
    measured yet.
- **A gradient descent for the fit of the constants
  (`--fit-method gradient`), first test.** The default stays
  Levenberg-Marquardt. With the option, each fit of a candidate is
  `gradient_fit` (`joint_fit.rs`): a step calculates `J^T r` and the
  diagonal of `J^T J`, calculates the loss for each learning rate (1,
  1/4, 1/16, 1/64 of the gradient divided by the diagonal), and uses the
  best one. The usual fit has at most 8 steps and the longer fit of
  `Fit` has at most 32. The rows of each stage are the same as for
  Levenberg-Marquardt.
  - `md_all_k5.small.train.csv`, the three outputs, the weight column,
    `-n 50`, seed 0, 4 threads, 60 rounds, the two runs at the same
    time, one run of each.

    | Method | Instructions | Time | Peak memory | Best loss | Score | Nodes |
    |---|---|---|---|---|---|---|
    | Levenberg-Marquardt | 47.0e12 | 605 s | 0.91 GB | 0.821 | 1.223 | 480 |
    | Gradient descent | 14.3e12 | 261 s | 0.62 GB | 1.384 | 1.846 | 329 |

    The best loss after 10, 20, 30, 40 and 50 rounds: 1.083, 0.992,
    0.992, 0.856, 0.856 with Levenberg-Marquardt, and 1.920, 1.778,
    1.613, 1.518, 1.577 with the gradient descent.
  - The gradient descent uses 30% of the instructions for the same
    number of rounds, and its loss is higher. If each round of
    Levenberg-Marquardt has the same cost, it has 30% of its
    instructions after about 18 rounds, with a loss near 1.0. So at the
    same cost the gradient descent is behind on this table (1.38
    against about 1.0). The models of the gradient descent are also
    smaller, so a part of the lower cost is not from the fit.
  - **Runs on the computer with many threads (a report from the user,
    2026-12-30).** Each pair of runs starts from the same checkpoint,
    with the same build and seed, for 15 more rounds on the small
    table. The number of a round continues from the checkpoint, so the
    second pair ends at round 60. The values are the best loss.

    | Start | Gradient descent | Levenberg-Marquardt |
    |---|---|---|
    | Seed 3, the population of a search on the small table (2.010) | 1.940 (holdout 1.902) | 1.968 (holdout 1.930) |
    | `s4`, the population of a search on the full table | 1.897 (holdout 1.943) | 1.612 after round 59 |

    The gain of 1.5% in the first pair is in the range of the
    difference between two runs that diverge. In the second pair,
    Levenberg-Marquardt decreased the loss in large steps (1.92, 1.86,
    1.76, 1.65, 1.61), and the gradient descent stayed at 1.90 to 1.92
    from round 50. So the non-linear constants are not a problem for
    Levenberg-Marquardt. A probable cause of the difference: a new
    structure needs an almost exact fit to get a score that is better
    with the penalty for its nodes, and a few steps of the gradient
    descent do not give that fit.
  - Result: the gradient descent does not replace Levenberg-Marquardt.
    It has a lower cost for each round and a higher loss, on the k5
    table at the same cost and on the computer with many threads at the
    same number of rounds. The default stays Levenberg-Marquardt, and
    the option stays for tests. Not measured: the time of the fit
    alone, a model with some thousand constants (where an iteration of
    Levenberg-Marquardt costs the most), more steps or other learning
    rates, a step with momentum, and the gradient descent as one more
    fit for a part of the candidates, with Levenberg-Marquardt for the
    other candidates.

## Did not help

- **A trace of the jobs.** For each job of one run of all problems (8
  seeds, 40 rounds, 689 000 jobs), the trace had the strategy, the last 4
  strategies of the ancestors of the member, and whether a new candidate
  had a better score than the member. 32% of the jobs improved their
  member. The rate decreases with the number of earlier jobs for the same
  member: 42% for the first job, 33%, 25%, 21%, and 12% after 8 jobs. A
  second job of the same strategy for the same member improves it much
  less often than the first: `Split` 14% then 1.2%, `Dependence` 44% then
  18%, `Fit` 88% then 29%, `Ratio` 26% then 8.5%, `Mutation` 20% then 12%.
  After `Fit`, `Snap` or `Redundancy` each strategy improves less often
  (0.1 to 0.5 times its usual rate), because the structure is the same
  and had earlier jobs. The few pairs with a higher rate are `Split`
  then `Dependence` (2.1 times), `Split` then `Mutation` (2.3) and
  `Ratio` then `Split` (1.6). The strategy before the last one changes
  the rate by a factor from 0.56 to 1.38, and most of that is the number
  of `Fit`, `Snap`, `Redundancy`, `Thresholds` and `Prune` in the last 4:
  with 0, 1, 2 and 3 of them, `Dependence` improves in 28%, 16%, 11% and
  8% of the jobs and `Mutation` in 14%, 11%, 8% and 6%. This lowers all
  strategies together, so it gives no reason to select a different
  strategy. The three changes below used these numbers. All problems, 8
  seeds, 40 rounds, seeds 1 and 101; without a change 909 and 911 of 992.
- **A lower weight for a strategy that had a job for the same structure.**
  Each member counted its jobs for each strategy. A member with the same
  structure and a better score kept the numbers. Each earlier job
  multiplied the weight of the strategy by a factor. Factor 0.5: 915 and
  908. Factor 0.25: 917 and 905. A different strategy for the same old
  member is not much better than the same strategy again.
- **Fewer jobs for a member with many earlier jobs.** The number of jobs
  of a round did not change, but a member with `t` earlier jobs for its
  structure had jobs in proportion to `(1 + t)^-e`. `e` = 0.3: 907 and
  911. `e` = 0.7: 911 and 910.
- **A history of the last 4 strategies.** The weights from the last
  strategy gave no gain before (see "Select again if a strategy does not
  apply"), and the trace shows no pattern in the older strategies that
  would change the choice, so no version with weights from the history
  ran.
- **Several edits in one `Mutation`.** After each edit, `Mutation` made
  one more edit of the result with a probability, up to 4 edits.
  Probability 0.2: 909 and 908. Probability 0.5: 902 and 906.
- **A better solution for the part in `Shapes`.** A probe ran `Shapes`
  200 times on the member `min(d, c)` of a table of
  `min(root(a / (1 + b) + c, 2), d)`. No job gave the exact expression.
  Three changes together gave it in 20 of 200 jobs. (1) A row where the
  part has no effect on the output (the other operand of the limit is
  active) starts Newton's method from a different value. (2) A row where
  the output stays at the target for a change of the part in one
  direction gives only a bound, so it has the weight 0. (3) An expression
  that is exact on the test rows is before each expression that is not,
  for any number of nodes; before, the cost of the nodes put a smaller
  approximation first in 23 of 23 cases. All 165 problems, 8 seeds, 40
  rounds, seeds 1 and 101: (1) and (2) 2099 against 2107 of 2608; all
  three 2118 against 2128; (3) alone 2123 against 2128.
  `nesting_of_depth_3` did not change (4 and 5 of 16). The members of a
  real search at this point are not one such step from the solution.
- **An edit that copies a subexpression.** A new edit of `Mutation`
  replaced a random subexpression with a copy of a different operation of
  the same output, where neither one contains the other. It is for
  outputs that use one part two times, such as `ratio_of_two_limits`,
  where the best models have an approximation in the second place. All
  165 problems, 8 seeds, 40 rounds, seeds 1 and 101: 2128 before, 2134
  after. `ratio_of_two_limits` did not change, and the largest change of
  one problem was -6 (`category_scale_on_a_root`). Noise.
- **More rounds for the new problems.** 8 seeds, 200 rounds. More rounds
  solve `nesting_of_depth_3` (2 to 8 of 8, median 53 rounds),
  `ratio_of_two_limits` (1 to 6), `network_with_two_units` (7) and
  `network_with_two_layers` (8). They do not solve `nesting_of_depth_4`
  and `nesting_of_depth_5`, `median_of_three`, `range_of_three`,
  `overlap_of_two_intervals`, `network_with_three_units`, the 2 problems
  with shared parts in 2 outputs and `median_of_three_ratios` (0 or 1 of
  8 each).
- **An outer power in `Shapes`.** `Shapes` fitted the shapes to the values
  of the part, and also to these values with one random outer power
  removed (the exponents of the scan). 4 problems with composed shapes,
  32 seeds from 101, 40 rounds, both versions with the outer powers in
  the scan, without and with the outer power in `Shapes`:
  `root_times_ratio` 18 and 10, `root_of_a_ratio_plus_a_column` 12 and 9,
  `root_plus_ratio` 7 and 4, `continued_fraction_of_depth_3` 0 and 1.
  `power_of_a_ratio` had 27 and 29 of 32, so the scan gives its gain. The
  expressions with a power take places among the proposals of the
  strategy, and no other problem needs them.
  The best models of the runs that fail are near approximations with a
  different structure, for example `2 * root(a, 4)` for `1 + root(a, 2)`
  in `root_times_ratio`, and a sum `p * b + q * (c + r * d) * b + 1` for
  the divisor `1 + b / (1 + c / (1 + d))`. In the second case the part
  that must change is not one subexpression, so `Shapes` cannot select
  it.
- **Adaptive strategy weights.** Every 20 rounds the weight became
  `base * (0.1 + insertions per job)`. Over 13 difficult problems and 24
  seeds: 257 of 312 with adaptive weights, 259 with fixed weights. A
  version that counted the improvements of the parent every 5 rounds gave
  253. Removed.
- **Strategy weights from the residuals.** `Split` improves its parent in
  65% of the jobs with a large step in the residuals and in 13% with a
  small step, but weights from these rates did not increase the recovery
  (table above).
- **Strategy weights from the trace of the solutions.** 493 and 486 of
  624, with or without the new edit weights.
- **Higher weights.** `Mutation` 2 (382 of 520) and `Ratio` 1.2 (381 of
  520) had no effect. `Split` and `Dependence` at 4 and 8: the best of
  four settings solved 63 of 168 runs on new seeds, the defaults 67.
- **Turn off one kind.** 50 runs each on five problems. The search is
  clearly worse without `Split` or `Dependence`. No kind makes it clearly
  better when it is off.
- **HoistDeep and Collapse.** With them 80 of 128 runs, without them 83.
  They stay, with a smaller weight.
- **A growing node limit for speed.** Over 8 difficult problems, 16 seeds
  and 40 rounds: constant 80 of 128, `Slowing` from 48 72, `Slowing` from
  32 66. Over 40 seeds, 1 node every 4 rounds from 40 gave 185 of 320, the
  constant limit 195. No test was faster.
- **A bias for stagnation.** When the moving average of the improvement
  was near 0, the test favoured the strategies that make new structures.
  Over 12 difficult problems, 48 seeds and 60 rounds: no bias 493 of 576,
  factor 2 498, factor 4 490, the reverse bias 484, factor 3 with the
  average of the ancestors 502. Noise.
- **Fresh random candidates.** Replace old members of the worst 40% with
  new random candidates. Over 6 difficult problems, 16 seeds and 40
  rounds: 68 of 96 without, 68 with, 72 with 8 rounds of protection. No
  solution had a new candidate as an ancestor. About 70% of the worst 40%
  are at most 1 round old.
- **A short fit that discards bad candidates early.** In 45000 candidates
  the fit was 37% of the time of `finish`. A fit of 5 iterations with a
  cutoff that keeps 98% of the accepted candidates saves 3%.
- **Keep the analysis of a candidate for speed.** A `Scored` keeps its
  residuals and node statistics, so `Split`, `Affine` and `Prune` share
  them. The search is not measurably faster, because the analysis is
  about 5% of the time. It stays, because the step factors use it.
- **Share in searches from the seeds.** From correct models that write the
  shared part in different forms, 12 rounds with `Share` give a better
  score in 20 of 36 runs and a worse score in 5. From the seeds, 52 of 72
  runs recover with it and 56 of 72 without. The thresholds 0.9, 0.99 and
  0.9999 gave no clear difference.
- **Sums of terms that share a column.** In a test outside the library,
  sums of such terms recovered 0 of 12 runs of two problems, and the usual
  search 2 of 12.
- **Ratios with 5 terms.** The selection of `Ratio`, `Pieces`, `Reuse` and
  the scan has at most 4 terms. 25 hard problems, 16 seeds, 40 rounds
  (seeds 1 and 101), and all problems with 8 seeds:

  | Version | Hard problems | All problems | CPU, all |
  |---|---|---|---|
  | 4 terms | 188, 191 of 400 | 844 of 992 | 1463 s |
  | 5 terms everywhere | 195, 202 | 859 | 1589 s |
  | 5 terms, 4 for `l + root(r, 2)` | 181, 185 | 846 | 1560 s |
  | 6 terms everywhere | 200, 202 | | 1667 s |

  With 5 terms everywhere, the unit test of `Ratio` for
  `2x + root(z^2 + 3, 2)` fails: `Ratio` keeps only its first 3 proposals,
  and a sum with 5 terms that absorbs part of the root comes first. With 6
  terms, `lorentz_factor` went from 8 to 0 of 8 and `hill_curve` from 8 to
  2. The version that keeps the test gives no gain, so the limit stays 4.
  `continued_fraction_of_depth_3` did not improve with any version.
- **The term to replace by the curvature gain.** `Ratio`, `Pieces` and
  `Shapes` remove a uniform random term of a sum and fit the residuals. A
  version chose the term by its curvature gain in half of the choices. 25
  hard problems, 16 seeds, 40 rounds: 188 and 191 of 400 before, 195 and
  181 after (seeds 1 and 101). All problems with 8 seeds: 844 and 858 of
  992. The two seed sets of the hard problems disagree, so the change is
  not kept.
- **Breakpoints of `Pieces` from the residuals** were not tried: a
  condition already tries 15 positions on each column and on the sums,
  differences and products of two columns.
- **`Reuse` from a subexpression.** With the probability 0.5, a random
  subexpression of the source output (at least 3 nodes), and not the whole
  output, became the trunk expression, and the source output used the
  trunk in its place. A unit test with `u = a / (b + c) * c + a` and
  `v = pow(a / (b + c), 2) - b` passed only with this change. 25 hard
  problems, 16 seeds (seeds 1 and 101): 219 and 227 of 400 before, 222 and
  225 after; all problems with 8 seeds, 868 and 867 of 992. The 4 problems
  with a shared subexpression, 24 seeds (seeds 201 and 301): 59 and 50 of
  96 before, 52 and 50 after. In the runs that fail on
  `two_outputs_with_a_shared_ratio`, the search does not find `y2 = a + c *
  a / (b + c)` alone, so no output has the shared subexpression.
- **No comparison before the fit in `Reuse`.** `Reuse` keeps the new
  expression of an output only if its score is better than the score of
  the present expression, before the fit of the constants. Without this
  comparison: 25 hard problems, 16 seeds (seeds 1 and 101), 219 and 227
  of 400 before, 218 and 228 after; all problems with 8 seeds, 868 and
  868 of 992. Only the problems with several outputs changed, and by
  less than the noise: `two_outputs_with_a_shared_ratio` 4 and 2 to 3 and
  4 of 16. `Ratio` and `Pieces` make no such comparison, and the
  advantage that `Dependence` uses comes from a fit, so no other strategy
  has the same comparison.
- **A chain of strategies in one job.** After a strategy that changes the
  structure, the job applied 1 or 2 more such strategies to its best
  candidate, and all candidates of each step went to the population. 25
  hard problems, 16 seeds (seeds 1 and 101). The baseline with more
  rounds gives the comparison at the same CPU time:

  | Version | Hard problems | CPU |
  |---|---|---|
  | No chain, 40 rounds | 208, 211 of 400 | 1560 s |
  | No chain, 60 rounds | 232, 238 | 2060 s |
  | No chain, 80 rounds | 258, 254 | 2550 s |
  | Chain of 2 in each such job | 233, 237 | 2310 s |
  | Chain of 3 in each such job | 245, 256 | 3060 s |
  | Chain of 3 with probability 0.3 | 221, 220 | 2050 s |
  | Chain of 3 only while the moving average of the relative improvement is below 1 % | 219, 226 | 2000 s |
  | The same, and probability 0.1 while the search improves | 227, 219 | 2090 s |

  At 40 rounds the chains recover more (for example
  `two_outputs_with_a_shared_ratio` 4 and 2 to 11 and 9), but more rounds
  of the search without chains recover as much for the same CPU time. The
  gain comes from the additional work, not from the chain.
- **Probation after stagnation.** When the best score did not improve by
  1 % for `patience` rounds, a candidate from a strategy that changes the
  structure (`Shapes`, `Ratio`, `Pieces`, `Dependence`, `Split`,
  `Crossover` and the trunk strategies) could replace a non-elite member
  with a score up to `1 + tolerance` times worse. Such a candidate was on
  probation for some rounds: a new niche could not evict it, and at most
  10 % of the population was on probation. 25 hard problems, 16 seeds, 40
  rounds (seeds 1 and 101): 208 and 211 of 400 without, 205 and 204 with
  patience 5, tolerance 0.5 and 5 rounds, 203 and 210 with patience 5,
  tolerance 2 and 8 rounds. The rule was active: with 4 seeds,
  `category_scale_on_a_root` had 88 stagnant rounds of 160 and 196
  candidates on probation, `root_plus_ratio` 75 and 172,
  `two_outputs_with_a_shared_ratio` 35 and 90. The intermediate
  expressions survive, but no strategy makes the second step from them.
- **A nested shape in `Shapes`.** With the probability 0.5, `Shapes` took
  its best new expression (even if worse than the output), put the
  unknown in the place of a random subexpression of the new part, and fit
  the shapes again. Both steps used the same test rows. 25 hard problems,
  16 seeds, 40 rounds: 188 and 191 of 400 before, 182 and 180 after (seeds
  1 and 101). All problems with 8 seeds: 844 and 845 of 992. The nested
  problems did not improve: `ratio_of_roots` 1 and 0 of 32,
  `continued_fraction_of_depth_3` 1 and 1, `root_plus_ratio` 2 and 2. The
  best shape of the first step is often not the correct outer shape, so
  the second step starts from a wrong structure.
- **Coefficient forms.** On `(a + 1) / (b^2 + 1)` and `3 sqrt(x + 2)`, 200
  rounds with 24 seeds recover the formula in about 60% of the runs with
  either coefficient form. `Coefficients::Whole` stays because the fit of
  a divisor can diverge (seen with `x / 2 + 1/4` fitted to `3x + 2`).
- **Rules for the constants and the operands of a random edit.** 3000
  uses of each edit on 4 expressions, with a uniform choice of the
  subexpression, gave many results with no effect: `WrapNonlinear` 36%
  (the absolute value or the square of a constant), `WrapLimit` 16%
  (`min(5/2, -1/4)`, `min(x, x)`), `ChangeExponent` 26% (`pow(x, 1)`),
  and in `ReplaceSubtree` 17% operations on constants only and 10%
  equal operands (`x / x`). A new factor was 1 or -1 in 1 of 8 cases.
  The tested rules: a factor is never 0, 1 or -1; a random operation has
  at most one constant operand; `-`, `/`, `min` and `max` have different
  operands; the wrap edits choose only a subexpression with a variable; a
  new expression in the place of a constant has a variable; an exponent
  of 1 gives the base. 14 problems that the search recovers in part, 16
  seeds, 40 rounds, seeds from 1, 17 and 33: 115, 116 and 119 of 224
  before, 126, 110 and 116 after. Over the 48 seeds,
  `category_scale_on_a_root` went from 28 to 37, `harmonic_bond` from 39
  to 31 and `soft_pair_potential` from 10 to 4. The time did not change.
  Only the rule for a factor stays (`ConstantRole`), because `PLAN.md`
  states it: 120 of 224 with seeds from 1.
- **The cost of a round and of the start on a large table**
  (`md_all_k5.small.train.csv`, 29 749 rows, 148 745 samples, and
  `md_all_k16.small.train.csv`, 118 635 rows, 1.9 million samples). The
  three outputs, the weight column, `-n 50`, seed 0.
  - The subsample for the last stage of the fit already has at least 16
    rows for each unit of the width. The k16 table has the width 274, so
    a subsample has 4384 rows (70 144 samples), not 8192 / 16 = 512 rows.
    No change.
  - The score on a subsample before the score on all rows
    (`Population::score_limit`, margin 1.25), the comparison of the
    tuning on the subsample, and the probability of the longer fit on
    all rows in inverse proportion to the samples above 65 536. k5, 8
    threads, 180 s, the two versions at the same time: 346 rounds
    before and 356 after, the same loss (2.9949) and score, peak memory
    1.01 GB and 0.93 GB. The gain is not clear on this table. The limit
    is the worst crowded score of the population, and few candidates
    are above 1.25 times that. The number of discarded candidates
    (`Events::screened`) is not printed and was not counted. Not
    measured: a table and a population where the joint fit on all rows
    gives the peak of the memory.
  - The post-processing of the initial candidates on several threads
    gives the same population as before for the same seed. It does not
    change the time of the start: k16, 16 threads, round 1 ends after
    125 s before and 123 s after.
  - A profile of the start shows one thread in the scan of the shapes
    (`scan`, `Rows::best_shapes`, `Shape::expressions`) from 6 s to more
    than 80 s. The scan now has one unit of work for each shape and each
    outer operation, each with its own generator, on the threads of the
    search. The seeds of the generators come from the generator of the
    start in the order of the units, so the result does not depend on
    the number of threads. The random numbers of the scan differ from
    those before the change. k16, 16 threads: round 1 ends after 57 s
    (123 s before), and 3 rounds take 99 s (164 s before). Peak memory
    8.0 GB (7.2 GB before).
  - The start still has about 35 s before the first round. Its parts are
    not measured.
  - Both tables stay at a loss of 3.0 for the three outputs in these
    short runs with `-n 50`: no model is better than a constant.
- **Subsamples with more rows of a rare category** (not kept yet, not
  decided). The two subsamples of the fit take rows at equal distances.
  The test version adds rows of each category with few samples: up to
  16 samples in the subsample of the first stage and up to 32 in each
  subsample of the last stage. A category is a variant of a category
  column that is not a slot column, or of a category stem, counted over
  the slots. The new rows have no smaller weight. Against the version
  before, the three outputs, the weight column.
  - k5, `--relative-complexity 0.02`, seeds 0 and 1, 4 threads, 240 s:
    each run returns constants (loss 3.0, 3 nodes, 53 to 64 rounds), as
    in the note above for this table. No information.
  - k5, `--relative-complexity 0.005`, seeds 0 and 1, 4 threads, 300 s.
    Seed 1: the same model in the two versions (loss 1.2174, 93 nodes,
    test losses 0.304, 0.658 and 0.328, 36 rounds). Seed 0: loss 1.989
    and 49 nodes before (44 rounds, test losses 0.513, 0.914, 0.557),
    2.044 and 58 nodes with the new rows (43 rounds, 0.527, 0.923,
    0.624). The table has no rare category, so the subsamples are the
    same, and the difference of seed 0 comes from the limit of the time.
    No information.
  - k16, `--relative-complexity 0.005`, `-n 50`, seed 0, 8 threads,
    600 s, the two versions at the same time: 27 rounds before and 26
    with the new rows, peak memory 6.9 GB and 7.0 GB. Each run returns
    constants (loss 3.0001 and 3.0000, 3 nodes, test losses 1.000 for
    each output). The new rows do not change the time of a round. The
    effect on the models is not known, because the search does not
    leave the constants on this table in 27 rounds.
  - Result: no measurement shows a gain or a loss. A test needs a search
    that makes progress on the k16 table, or a synthetic problem with a
    rare category.
- **Why the search returns constants on the k16 table.** A least-squares
  fit outside autofit, 16 000 rows at equal distances, output `f1`, the
  weights of the table. The number is the part of the squared targets
  that the sum over the slots of `c * g(r) * ux` removes, with its own
  coefficients of `g` for each category of `c`. The slot sums of
  `Slots` share the coefficients of `g` between the categories, so
  their parts are not larger.

  | `g(r)`, `c` | k5 | k16 | k16, slots 1 to 5 | k16, slots 1 and 2 |
  |---|---|---|---|---|
  | `a + b / r`, no category | 0.022 | 0.010 | 0.033 | 0.075 |
  | `a + b / r`, `el` | 0.076 | 0.026 | 0.054 | 0.104 |
  | `a + b / r`, `el0` and `el` | 0.236 | 0.059 | 0.115 | 0.287 |
  | `a + b * r`, `el0` and `el` | 0.083 | 0.047 | 0.070 | 0.255 |
  | `a / r^2 + b / r^6`, `el` | 0.296 | 0.164 | 0.274 | 0.305 |
  | `a / r^2 + b / r^6`, `el0` and `el` | 0.599 | 0.319 | 0.452 | 0.600 |
  | `(a + b * r) * exp(-2 * r)`, `el0` and `el` | 0.488 | 0.198 | 0.263 | 0.420 |

  - The forms of `Slots` (`a`, `a * s`, `a / s`, `a + b * s`,
    `a + b / s`) do not decrease to zero at a large distance. The
    median distance of the slots of k16 goes from 1.1 to 4.2. One such
    function for each slot must also fit the distant atoms, which add
    almost no force, so the best first slot sum removes 6% on k16 and
    24% on k5.
  - A slot sum with an embedding over `el` has about 12 nodes, and one
    over `el0` and `el` has many more. With `--relative-complexity
    0.005`, 12 nodes need a decrease of the total loss by 6%. The best
    slot sum of one output decreases the total loss of the three outputs
    by 2% at most.
  - A padded neighbour has the unit vector 0 and adds nothing to these
    sums. The padding is not the cause.
  - A form that decreases with the distance removes 32% on the 16 slots
    (`a / r^2 + b / r^6` with `el0` and `el`).
  - The search, k16, `-n 50`, seed 0, 8 threads, 300 s, two runs at the
    same time. `--relative-complexity 0.0005`: the loss is 2.80 after
    round 1 and 2.73 after 14 rounds, 34 nodes. So the penalty rejects
    the first slot sums at 0.005. `--relative-complexity 0.005` with
    only the slots 1 to 5 (`--ignore` for the columns of the slots 6 to
    16): constants after 15 rounds. 15 rounds do not decide this case.
  - Not tested: `Slots` with a form that decreases with the distance.
- **`Slots`: forms that decrease fast, and a choice of the shapes with a
  large gain.** k16, `-n 50`, seed 0, a fixed number of rounds, the
  versions at the same time. The cost is the number of instructions
  (`/usr/bin/time -l`), because the computer was on battery.
  - The cause of the second change: only `Slots` and `SharedSlots`
    (`refine -s slots -s shared-slots`) from a model of constants reach
    the loss 2.81 in 2 rounds, and the search with each strategy needs
    14 rounds for 2.73 and inserts almost no slot sum. Its model uses
    the columns `r1` and `el1` of the nearest atom. The table has some
    hundred shapes, each removes a few percent, and the weight was
    almost in proportion to the gain, so the shapes with almost no gain
    got most of the choices. A round of the search also gives `Slots`
    and `SharedSlots` only 1 to 4 of 50 jobs.
  - The change: `a / s^2` and `a / s^2 + b / s^6` as forms, and the
    weight 0 for a shape with a gain below a quarter of the largest
    gain or with more nodes than the limit.
  - Only the slot strategies, from constants, `-n 16`, 4 rounds,
    `--relative-complexity 0.0005`:

    | Version | Loss | Inserted of 12 `Slots` jobs in round 1 | Instructions |
    |---|---|---|---|
    | Before | 2.992 | 5 | 4.85e12 |
    | The two forms | 2.813 | 5 | 5.69e12 |
    | The two forms and the choice | 2.753 | 11 | 5.75e12 |

  - The search with each strategy, 6 rounds: the same best model in the
    three versions (loss 2.7958 and 28 nodes with 0.0005, constants with
    0.005). Instructions with 0.0005: 3.96e12, 4.29e12 and 4.32e12. 6
    rounds with 1 to 4 slot jobs each do not show the change.
  - Result: both changes stay. Not tested: a larger weight of `Slots`
    for a table with slots, and more than 6 rounds of the search.
- **The default of the penalty for each node as a part of the loss:
  0.001, before 0.1.** The value comes from the large tables. The
  synthetic problems are only a check that the search still works.
  - k16: constants with 0.005 and with 0.02. With 0.0005 the search
    starts in round 1. The best first slot sum of the slot strategies
    (loss 2.753, 24 nodes) has a better score than the constants (loss
    3.000, 3 nodes) with 0.002 or less, and a worse score with 0.005.
    k5: constants with 0.02, a start with 0.005 and 0.001.
  - The synthetic problems, 3 seeds, 40 rounds, each problem,
    `relative=P`: 564 of 606 runs with 0.1, 550 with 0.01, 547 with
    0.001. The small penalty loses 3% of the runs.
  - Not tested: the size and the test loss of the models of a long run
    on a large table with 0.001 against 0.0005 and 0.002.
- **The weight of `Slots` and `SharedSlots`, and the subsamples with
  more rows of a rare category.** k16, the default penalty 0.001,
  `-n 50`, seed 0, 12 rounds, 6 threads, the three versions at the same
  time. The test loss is that of `md_all_k16.test.csv`. One seed.

  | Version | Loss | Nodes | Test loss of `f1`, `f2`, `f3` | Instructions | Slot sums inserted |
  |---|---|---|---|---|---|
  | Before (weights 1) | 2.734 | 30 | 0.721, 1.001, 1.000 | 8.3e12 | 4 |
  | Weights 4 (`--weight slots=4 --weight shared-slots=4`) | 2.451 | 40 | 0.528, 0.918, 1.002 | 19.9e12 | 16 |
  | Weights 1, rows of rare categories in the subsamples | 2.641 | 46 | 1.265, 0.917, 1.001 | 8.4e12 | 5 |

  - Weights 4: the loss is 2.451 after 6 rounds, about 10e12
    instructions, and the version before has 2.734 after 12 rounds and
    8.3e12. The test loss agrees with the loss. The 12 rounds cost 2.4
    times the instructions, because a job of the two strategies fits
    each shape. Result: the default weights are 4. One seed and 12
    rounds: confirm on a long run.
  - A check on the small table of the test
    `finds_a_slot_expression_that_two_outputs_share`, seeds 1 to 10, 30
    rounds: 10 of 10 with the weights 1 and 1 (`Slots`, `SharedSlots`),
    10 with 2 and 2, 9 with 4 and 4, 9 with 2 and 4, 8 with 4 and 1.
  - The rows of rare categories: the loss is lower by 0.09, and the
    test loss of `f1` is 1.265, above the loss of a constant. The sum of
    the test losses is 3.18 against 2.72. One seed does not show the
    cause: a model can have a very large error for a few test rows (see
    the fit of a large table on a subsample, above). No gain is shown,
    so the change is dropped. The cost of a round does not change.
- **The joint fit of a model with many constants: only the derivatives
  that are not 0, and a solver that uses the zeros of `J^T J`.**
  - The measurement before the change. `md_all_k16.small.train.csv`,
    the default penalty, `-n 50`, seed 0, 12 rounds, 8 threads, with a
    temporary counter in the fit. 697 joint fits and 1583 fits of a
    model with no trunk, each on the subsample of 4384 rows: the 12
    rounds have no fit on all rows. The joint fits have 222 constants in
    the median, 318 at the 90th percentile and 554 at most, 2 iterations
    in the median and 15 at most. The joint fits take 33 s and the other
    fits 1 s, of 3370 s of CPU time: 1%. The peak of the memory is
    8.0 GB. The largest buffers of one fit have 216 MB, for 330 constants:
    most of it is the derivatives of each sample of a shared expression
    of the slot level (4384 rows times 17 times the constants). `J^T J` has 2.5 MB
    at most. A chunk of a fit on all rows has 8192 rows, so this buffer
    has 1.1 GB for 1000 constants, for each thread and each such
    expression. This is the probable cause of the peaks of 250 GB on a
    computer with many threads.
  - The changes. (1) A list of the parameter and the derivative for
    each row and each sample, in place of one value for each parameter.
    (2) The sums of `J^T J` and `J^T r` for a row go over the parameters
    with a derivative, if they are at most a quarter of the parameters.
    (3) `J^T J` has only the values up to the diagonal, and the chunks
    of a fit on all rows are summed in groups of one chunk for each
    thread. (4) The Cholesky factorization puts each group of connected
    parameters together and does not calculate the values that are 0
    (`solve_sparse_cholesky`). Changes 1 to 3 give the same models to
    the last digit. Change 4 changes the last digits of a model with 64
    constants or more.
  - Three models with embeddings over `el0` and `el` (156 entries
    each), `refine -s fit`, `-n 4`, seed 0, 3 rounds, 8 threads, each
    fourth row of `md_all_k16.train.csv` (293 604 rows). Each fit is on
    a subsample of 4384 rows. A: 3 slot sums with 2 embeddings each, 936
    constants. B: one shared expression of the slot level with 2
    embeddings that 3 slot sums use, 318 constants. C: 12 slot sums with
    2 embeddings each, 3744 constants, on the small table, `-n 2`, 1
    round. The time is that of one fit with the most iterations (7 for
    A, 9 for B, 20 for C).

    | Model | Before | Changes 1 to 3 | Each change | Solution of the equations, before and after change 4 |
    |---|---|---|---|---|
    | A, 940 constants | 0.95 s | 0.85 s | 0.22 s | 0.65 s, 0.012 s |
    | B, 322 constants | 0.40 s | 0.16 s | 0.15 s | 0.03 s, 0.003 s |
    | C, 3744 constants | 87.3 s | | 2.06 s | not measured, 0.28 s |

    The run of model B has a peak of 11.3 GB before and 9.8 GB after,
    and 6.3e11 instructions before and 5.0e11 after. The run of model C
    has 1.95e12 instructions before and 3.05e11 after (276 s and 9 s).
  - The search on the small table as in the first measurement, after
    each change: the same loss (2.4514) and score after 12 rounds, and
    the last digits of the model differ. 1.968e13 instructions against
    1.989e13 before, peak memory 7.9 GB against 8.0 GB. The 697 joint
    fits take 20 s against 33 s, with other programs on the computer
    during the second run.
  - The synthetic problems, 3 seeds, 40 rounds, each problem: 547 of
    606 before and after, with the same loss and the same number of
    rounds for each problem. The models there have fewer than 64
    constants, and `solve_sparse_cholesky` uses `solve_cholesky` for
    them. The cost is larger for these small models, because a list
    costs more than one value for each parameter: `nesting`, 3 seeds,
    40 rounds, 2.544e12 instructions against 2.494e12 before (2%).
  - Result: the changes stay. The remaining steps of the plan (the sum
    for each sample at the time of its calculation, variable
    projection, a fit of the first order) are not done: with these
    numbers the fit is not a limit of time or memory for a model of
    some thousand constants in embeddings over `el0` and `el`. Not
    measured: a fit on all rows of the full table, a long run on a
    computer with many threads, and a model of some thousand constants
    with a dense `J^T J`.
- **The joint fit on all rows of a large table, before and after the
  change above.** Each fourth row of `md_all_k16.train.csv` (293 604
  rows, 36 chunks), `refine -s fit`, seed 0, 1 round, 8 threads, with a
  temporary setting that makes each longer fit of `Fit` a fit on all
  rows. The models are B and A of the note above.

  | Model | Version | One fit on all rows | Iterations | Peak memory | System time |
  |---|---|---|---|---|---|
  | B, 318 constants, `-n 2` | Before | 34.5 s | 30 | 13.7 GB | 100 s |
  | B, 318 constants, `-n 2` | After | 7.2 s | 30 | 10.4 GB | 1 s |
  | A, 940 constants, `-n 4` | After | 34.4 s | 104 | 10.1 GB | 1 s |

  - A run with no fit on all rows has a peak of 9.6 GB to 9.8 GB on this
    table, so the two fits of model B at the same time add 4 GB before
    and 0.7 GB after. The system time before is the time to get and
    return the memory of the derivatives.
  - Model A takes 0.33 s for each iteration on 8 threads. The fit of
    `Fit` on all rows stops when an iteration decreases the loss by
    less than 1e-12 of its value, so it uses 104 of its 200 iterations.
    The loss goes from 3.136 to 2.443.
  - Result: the fit on all rows is not a limit of time or memory at
    this size. The full table has 4 times the rows, and such a fit is
    rare (`0.25 * 65 536 / samples` of the uses of `Fit`). Not measured:
    the full table on a computer with many threads.
  - A model of the search gets some thousand constants only from
    embeddings over a category of the row and a category of the slot:
    an expression has at most the node limit, and an embedding over one
    category has one entry for each variant. `J^T J` of such a model has
    one group for each variant of the category of the row. So a dense
    matrix with some thousand constants is not expected, and the fit of
    the first order has no use now.
- **The memory of a search on the full `md_all_k16` table on a computer
  with 200 threads (2026-12-31).** A run of the user had a peak of
  644 GB during the initial population of a new search (seed 9, 250
  candidates at the same time), and the 8-hour run before it stopped 10
  times at a limit of 480 GB during the rounds. The measurements here
  are on `md_all_k16.small.train.csv` (118 635 rows, a tenth of the full
  table), with a temporary allocator that counts the bytes of each
  thread. The memory after the start of the search is 4.3 GB.
  - The initial population does not fit on all rows: each fit is on a
    subsample. `fit`, `-n 500`, seed 9, 8 threads, no round. For one
    candidate on its thread, the fit has at most 0.015 GB and the tuning
    of the thresholds 0.1 GB (a candidate with a comparison). The
    evaluation on all rows has at most 0.23 GB. The cause: if a chunk
    has a row with no value, the evaluation calculated all rows of the
    table again in one batch, to get the row of the error. That holds
    one value for each node and each row. Many random edits of the seeds
    have a value for each row of the subsamples and no value for some
    row of the table. The full table has 10 times the rows, so about
    2.3 GB for each such candidate on each thread.
  - The change: the error of a chunk gets the row of the table, and the
    evaluation does not calculate the table again
    (`Evaluation::for_each_chunk`). The evaluation of one candidate has
    at most 0.04 GB. The population after the fill and after one round
    is the same (best loss 2.733451). The peak of the fill is 5.2 GB
    (0.9 GB above the start, mostly the residuals of the members). The
    initial population takes 44 s before, and 47 s after with the
    allocator that counts.
  - Not changed: the scan of the shapes after the fill has a peak of
    7.9 GB (3.6 GB above the start) on 8 threads. It uses 16 384 rows of
    each table, so this does not increase with the rows.
  - Not changed, and the probable cause of the peaks in the rounds: a
    job of a strategy that uses the statistics of an expression (`Snap`,
    `Dependence`, `Redundancy`, `Ratio`, `Pieces`) uses all rows.
    `refine` from a model with 12 slot sums and 3744 constants, one
    strategy, `-n 2`, 1 thread: each of these strategies has a peak of
    0.7 GB above the start for one job. For a candidate with a trunk,
    `Evaluation::batches` copies each column of the table for each
    output (a minicas `Batch` owns its columns), and the trace has one
    value for each node and each row. That is about 7 GB for one job on
    the full table, on each thread. The next note has the change.
  - Not changed: a fit holds about 3 copies of `J^T J` (0.17 GB for 3744
    constants, on a subsample or on all rows), and a fit on all rows
    holds one more copy for each chunk of a group. These are in
    proportion to the square of the number of constants and do not
    depend on the rows.
- **The strategies use at most 16 384 rows, and a limit of the memory of
  the fits on all rows (2026-12-31).** The user selected both changes
  after the measurements above.
  - The changes. (1) For a table with more than 16 384 rows, the
    strategies get 16 384 rows at equal distances
    (`Evaluation::statistics`), and a member keeps the residuals of
    these rows only. The tuning of the thresholds in the
    post-processing uses the rows of the last stage of the fit. (2) A
    round runs the fits on all rows after its jobs, in groups within
    `--memory-limit` (default 32 GiB). The result does not depend on
    the limit (a test checks this).
  - One job of a strategy, `refine` from the model with 3744 constants
    on `md_all_k16.small.train.csv`, `-n 2`, 1 thread, 2 rounds, peak
    memory of the program (4.3 GB after the start). `snap`: 5.10 GB
    before, 4.67 GB after, and 72 s against 44 s. `dependence`: 5.08 GB
    and 4.61 GB, 130 s and 122 s. `redundancy`: 5.05 GB and 4.56 GB, 8 s
    and 3 s. The part that remains is mostly the fit of the candidates
    on a subsample. It does not increase with the rows of the table.
  - The search on `md_all_k16.small.train.csv`, `-n 50`, 12 rounds, 8
    threads, change 1 only. Seed 0: best loss 2.483585 before and after,
    1.868e13 instructions before and 1.942e13 after, peak 7.7 GB and
    7.4 GB. Seed 1: best loss 2.843410 before and after, 1.701e13 and
    1.741e13 instructions, peak 7.3 GB and 7.8 GB. The constants of the
    best models differ in the last digits. No difference is shown on
    this table: it has 118 635 rows, and 8 threads hold few jobs at the
    same time. Not measured: the full table on the computer with 200
    threads, where one job had about 7 GB.
  - The memory of one fit on all rows of the small table, with a
    temporary setting that makes each longer fit of `Fit` a fit on all
    rows, against the estimate of `all_rows_fit_bytes`. The evaluator of
    a joint fit copies only the columns that an expression uses and has
    no value for each node, so a fit on all rows is small. A first
    estimate with one value for each node gave 25 GB for the first
    model.

    | Model | Threads | Measured | Estimate |
    |---|---|---|---|
    | 3 slot sums, 936 constants | 8 | 0.30 GB | 0.32 GB |
    | 12 slot sums, 3744 constants | 8 | 1.59 GB | 1.73 GB |
    | 3 slot sums and 3 outputs of 511 nodes | 1 | 0.35 GB | 0.33 GB |
    | No trunk, 3 outputs of 511 nodes | 8 | 0.18 GB | 0.55 GB |

    For the model with 3744 constants, 0.6 GB of the 1.59 GB are the
    copies of `J^T J`: 3 for the fit and one for each of the 8 chunks
    that the 8 threads calculate at the same time. On the full table
    with 143 chunks and 200 threads, this part is 8 GB for 3744
    constants, and it increases with the square of the constants. This
    is the reason for the limit.
  - Result: both changes stay. The default of 32 GiB is not from a
    measurement of a large run.
- **The number of rows of the strategies comes from a check of the rows
  against the table (2026-12-31).** The 16 384 rows of the entry above
  were the number of the scan of the shapes, not a measurement.
  - The check (`represent.rs`). The rows at equal distances start at 512
    for each variable (the slot columns of a stem are one variable) and
    become two times larger until the rows represent the table, up to
    65 536. The statistics are the mean, the standard deviation and the
    correlations of the real variables and the outputs (tolerance 0.05),
    and the values with 1% of the samples below and above (tolerance
    0.25 standard deviations).
  - The differences on the two `md_all_k16` tables, first with each
    category as a quantity with the values 0 and 1. The real quantities
    (`r`, `ux`, `uy`, `uz`, the outputs) agree from a few thousand
    rows. The categories do not: 4 elements of `el0` each have about 1
    row in 8000, so 16 384 rows at equal distances had about 2 rows of
    each. Their standard deviation was wrong by 0.4 at 12 288 and at
    24 576 rows, and by 0.08 at 196 608 rows of the full table. No
    practical number of rows at equal distances is sufficient.
  - The change for the categories: each category gets at least 64
    samples in the rows, or all its samples, from added rows with that
    category. On the two tables these are 650 to 900 rows.
  - The largest differences of the real quantities with these rows, on
    the full table (mean, standard deviation, correlation, tail value):
    3961 rows 0.050, 0.083, 0.045, 0.67; 6968 rows 0.023, 0.052,
    0.033, 0.15; 13 041 rows 0.017, 0.029, 0.019, 0.14; 25 016 rows
    0.005, 0.013, 0.018, 0.07. The small table is similar. Values with
    0.1% of the samples below and above had differences up to 0.5 for
    the outputs at 12 288 rows, from the sampling error of about 12
    rows, so the check uses 1%. Both tables get 12 288 rows at equal
    distances: 12 795 rows for the small table and 13 041 for the full
    table.
  - The cost of the check at the start on the full table: 1.5% more
    instructions for the start and 2 candidates (1.317e12 against
    1.298e12), and the same peak memory.
  - The search on `md_all_k16.small.train.csv`, `-n 50`, 12 rounds, 8
    threads, against the 16 384 rows. Seed 0: best loss 2.519528 with
    31 nodes, against 2.483585 with 40 nodes; 1.618e13 instructions
    against 1.942e13. Seed 1: best loss 2.843410 for both; 1.463e13
    instructions against 1.741e13. Peak memory 7.4 GB and 7.8 GB for
    both. The loss of seed 0 is 1.4% higher, which is small against the
    difference between the seeds, and the search uses 16% fewer
    instructions.
  - Result: the check stays. Not measured: the search on the full
    table, and a table where the check selects more than the first
    numbers of rows.
- **The first number of rows of the strategies: 2048 for each variable,
  not 512 (2026-12-31).** The check of the entry above against the
  version before it (`d0c849f`), on the problems.
  - All problems, 8 seeds, 40 rounds. The default tables have at most
    400 rows, so both versions use all rows: 1464/1616 for both, the
    same for each problem. With `rows=4000`: 1483/1616 before and
    1477/1616 with the check and 512 rows for each variable, with 15%
    fewer instructions. 23 problems changed, 12 up and 11 down.
  - The problems with the largest changes, again with 16 new seeds
    (`first-seed=9`), 24 seeds together, before and with the check.
    `product_of_two_waves` 18 and 8. `nesting_of_depth_5` 11 and 4.
    `nesting_of_depth_4` 13 and 10. `polynomial_of_degree_6` 20 and 16.
    `polynomial_of_degree_7` 16 and 15. `soft_pair_potential` 9 and 11.
    `different_shape_in_each_branch` 21 and 19. `nesting_of_depth_3`
    (16 seeds) 9 and 16. The waves and the deep nesting are worse. The
    other changes are noise.
  - The first number of rows for each variable, `rows=4000`, 24 seeds.
    `nesting_of_depth_5` (5 variables): 4 with 512, 11 with 1024, 2048
    and all rows. `nesting_of_depth_4`: 10, then 13.
    `noisy_nesting_of_depth_4`: 18, then 21. `product_of_two_waves` (2
    variables): 8 with 512 and 1024, 18 with 2048 and all rows. Each
    good result is a run where the strategies have all 4000 rows. All
    rows through the code of the subsample give the results of the
    version before, so the code is correct and the number of rows is
    the cause. These problems also gain from rows before the change:
    `nesting_of_depth_5` 0/8 with 100 rows and 4/8 with 4000,
    `product_of_two_waves` 2/8 with 200 and 6/8 with 4000.
  - The same with `rows=16000`, 16 seeds, by the rows of the
    strategies. `product_of_two_waves`: 7 with 2048 rows, 10 with 4096,
    13 with 8192, 10 with all rows. `nesting_of_depth_5`: 0 with 2560
    and with 5120 rows, 7 with 10 240, 2 with all rows. The results
    have much noise and no clear number above which more rows do not
    help. The smallest numbers are the worst in each test.
  - Conclusion. The mean, the standard deviation, the correlations and
    the tail values agree with the table at a number of rows that is
    too small for the strategies to find a threshold or the shape of a
    wave. The check does not measure that. The first number is now 2048
    for each variable: the 4000 rows of the tests above then give all
    rows, as before the check, and the tables of 16 000 rows give 4096
    and 10 240 rows, which were not worse than all rows. The two
    `md_all_k16` tables keep their rows (6 variables, 12 288 rows at
    equal distances), so the search results of the entry above do not
    change.
  - Not measured: a test that can select the first number for a table
    with many variables, and a check that measures if the rows are
    sufficient for the strategies.
- **`SlotProducts`: the product of two slot sums, for a term with the
  angle between two slots.** `md_all_k16.small.train.csv`, the three
  outputs, the weight column.
  - The estimate outside autofit. Each fourth row, half of them for the
    fit and half for the test, the weights of the table. The two-body
    fit is the sum over the slots of `(a / r^2 + b / r^6) * u`, with `a`
    and `b` for each pair of `el0` and `el` (312 constants). It removes
    0.341, 0.156 and 0.125 of the squared targets of `f1`, `f2` and
    `f3` on the rows of the fit, and 0.214, 0.091 and 0.061 on the test
    rows. The products are the sum over the slots of `g(r) * u * ux`,
    `g(r) * u * uy` and `g(r) * u * uz` times the sum of `h(r) * ux`,
    `h(r) * uy` and `h(r) * uz`, added, for `g` and `h` of `1 / r^2` and
    `1 / r^6`. The number is the part of the residuals of the two-body
    fit that the products remove, on the rows of the fit and on the test
    rows.

    | Coefficients of the 4 products | Constants | `f1` | `f2` | `f3` |
    |---|---|---|---|---|
    | One for each product | 4 | 0.114, 0.065 | 0.010, 0.005 | 0.008, 0.007 |
    | For each `el0` | 48 | 0.222, 0.175 | 0.028, 0.018 | 0.016, 0.016 |
    | For each `el0` and each `el` of the first sum | 624 | 0.412, -0.354 | 0.094, 0.050 | 0.102, 0.090 |

    The products with a coefficient for each `el0` remove 17% of the
    residuals of `f1` on the test rows and almost nothing of `f2` and
    `f3`. With 624 constants, the test rows of `f1` have a larger error
    than with no products: a few rows have a very large error.
  - The model text has the product already: an output can multiply two
    slot sums. So the change is a strategy, not a new level of trunk
    expression. A function of the distance between two slots is not a
    product of two slot sums and is not possible.
  - The search, `-n 50`, 10 rounds, 6 threads, seeds 0, 1 and 2, three
    runs at the same time. The test loss is that of each tenth row of
    `md_all_k16.test.csv`.

    | Version | Loss | Test loss of `f1` | Instructions |
    |---|---|---|---|
    | Weight 0 | 2.451, 2.853, 2.879 | 0.524, 0.848, 0.895 | 1.58e13, 1.58e13, 1.64e13 |
    | Weight 2 | 2.520, 2.843, 2.839 | 0.524, 0.844, 0.843 | 1.58e13, 1.43e13, 1.45e13 |

    No best model has a product. 4 of 126 jobs of the strategy give a
    member of the population. After 10 rounds a model has one or two
    slot sums, and the difference between two seeds is larger than the
    difference between the versions. No information.
  - From a model with a fitted two-body part (3 slot sums with 2
    embeddings over `el0` and `el` each, loss 2.766), `refine`, `-n 8`,
    seed 0, 8 rounds. `-s fit`: loss 2.653, test losses 0.733, 1.228 and
    0.935. `-s fit -s slot-products=4`: loss 2.590, test losses 0.691,
    1.343 and 0.986, and the best model has 2 products. 11 of 43 jobs of
    the strategy give a member of the population. The test loss of `f2`
    is above 1 in both runs: the two-body part of the start has too many
    constants for `f2`.
  - Result: the strategy stays with the weight 2. It decreases the loss
    after the two-body part exists. The gain on the test rows is not
    shown: one seed, and the test loss of `f1` is lower and that of `f2`
    is higher. Tune the weight from a long run on the large table.
- **A target of a slot that shares the error of the row** (not kept).
  The target of a sample of a trunk expression of the slot level gives
  the whole error of the row to each slot. The test version divides the
  error between the slots of the row in proportion to their derivatives
  (the curvature of a sample is the sum of the curvatures of the slots
  of its row). The search as above, weight 0 of `SlotProducts`, seeds 0,
  1 and 2: the same loss and the same test losses as the version before,
  to each digit, in the three runs. In the first 10 rounds, no change
  of a trunk expression of the slot level from such targets gives the
  best model. No information, so the version before stays.
- **`Mutation` and `Crossover` on each trunk expression.** `Mutation`
  edited an output, or a trunk expression of the slot level in half of
  its uses, and `Crossover` changed only an output. Now, for a candidate
  with a trunk, half of the uses of each strategy change a random trunk
  expression of either level. The synthetic problems, 3 seeds, 40
  rounds, each problem: 552 of 606 runs, 547 before. 8 problems recover
  with more seeds (`two_outputs_with_a_shared_ratio` 2 to 3,
  `two_outputs_with_a_shared_root_of_a_ratio` 0 to 1,
  `shape_and_scale_for_each_variant` 1 to 3, `sawtooth_in_a_ratio` 1 to
  3) and 5 with one seed fewer (`nesting_of_depth_3`,
  `rectangles_in_a_grid`, `root_plus_ratio`, `soft_pair_potential`,
  `wave_with_a_decreasing_amplitude`). The difference is in the range
  of the noise for 3 seeds. The slow recovery tests pass (139 of 139).
  - `md_all_k16.small.train.csv`, a small test, seeds 0, 1 and 2. The
    search with `-n 20` and 6 rounds: the same best loss before and
    after for each seed (2.871, 2.846, 2.937). The models have almost no
    trunk after 6 rounds. `refine -s mutation=4 -s crossover=1 -s fit=1`
    from a model with 5 slot sums and 2 products (loss 2.590, score
    3.740), `-n 12`, 6 rounds: the same best model for the seeds 0 and 2
    (scores 3.642 and 3.626), and for seed 1 the score 3.233 before and
    3.667 after. Each trunk expression of these models is of the slot
    level, which `Mutation` edited before, so only `Crossover` changes
    for this table. No gain is shown on this table.
  - Result: the change stays. The user keeps it because each strategy
    then applies to each expression of a candidate. Not tested: a
    smaller part of the uses of `Crossover` for the trunk.
