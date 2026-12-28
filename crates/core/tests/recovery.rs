//! Recovery tests: synthetic tables made from a known formula. Each test
//! runs the search and asserts that the loss of the best model is small.
//! The tests do not check the expression, because many expressions give
//! the same values. The problems are in `problems/mod.rs`.
//!
//! The slow tests are marked `#[ignore]`. Run them with
//! `cargo test --test recovery -- --include-ignored`.
//!
//! The search does not recover each problem, so some problems have no
//! test. The example `recovery_report` runs every problem with several
//! seeds.

mod problems;

use std::collections::HashSet;

use autofit_core::{NodeCountPenalty, StrategyOptions};
use problems::Problem;

/// Asserts that the search with one of the seeds recovers the problem.
fn assert_recovers(name: &str, seeds: &[u64], rounds: u64) {
    let problem = problems::all()
        .into_iter()
        .find(|p| p.name == name)
        .expect("the problem is in the list");
    let failed: Vec<String> = seeds
        .iter()
        .map(|seed| {
            let objective = NodeCountPenalty::default();
            problem.search(*seed, rounds, 0, &StrategyOptions::default(), objective)
        })
        .take_while(|outcome| !problem.is_recovered(outcome))
        .map(|outcome| {
            format!(
                "loss {:e}, score {:e} after {} rounds: {}",
                outcome.loss, outcome.score, outcome.rounds, outcome.model
            )
        })
        .collect();
    assert!(
        failed.len() < seeds.len(),
        "no loss is below {:e}: {failed:?}",
        problem.target
    );
}

/// Makes one test for each problem name.
macro_rules! recovery_tests {
    ($($name:ident)*) => {
        $(
            #[test]
            fn $name() {
                assert_recovers(stringify!($name), &[7], 60);
            }
        )*
    };
}

/// Makes one slow test for each problem name. The search does not recover
/// these problems with each seed, so a test tries four seeds.
macro_rules! slow_recovery_tests {
    ($($name:ident)*) => {
        $(
            #[test]
            #[ignore = "slow"]
            fn $name() {
                assert_recovers(stringify!($name), &[7, 8, 9, 10], 100);
            }
        )*
    };
}

recovery_tests! {
    cheapest_of_three_plans
    median_of_three
    range_of_three
    sum_of_the_two_largest
    distance_to_an_interval
    network_with_two_units
    network_with_three_units
    interior_angle_of_a_polygon
    mean_after_one_more_value
    largest_eigenvalue
    determinant_of_3_columns
    solution_of_two_equations
    continued_fraction_of_depth_3
    score_from_three_counts
    harmonic_mean_of_three
    mean_with_two_weights
    root_of_a_continued_fraction
    nesting_of_depth_1
    nesting_of_depth_2
    linear
    product_plus_variable
    polynomial
    square_of_a_difference
    triple_product
    kinetic_energy
    falling_body
    enzyme_rate
    piecewise
    absolute_value
    larger_of_two
    sum_of_velocities
    product_with_a_ratio
    category_scale
    category_scale_and_offset
    two_categories
    many_variants
    outputs_with_nothing_in_common
    noisy_quadratic
    very_noisy_line
    noisy_step
    constant_output
    columns_with_no_effect
    many_columns
    very_many_columns
    few_rows
    large_values
    small_values
    large_offset
    inputs_far_from_zero
    coulomb_pair
    product_with_a_limit
    gravity_from_coordinates
    kinetic_energy_from_velocity
    speed_from_velocity
    thin_lens
    competitive_inhibition
    doppler
    drag_force
    orbital_period
    power_of_two_fifths
    production_function
    sine
    wave_with_a_phase
    wave_with_a_short_period
    wave_on_a_line
    sum_of_two_waves
    range_of_a_projectile
    law_of_cosines
    rotation_of_a_point
    sawtooth
    sawtooth_with_a_phase
    sawtooth_on_a_line
    triangle_wave
    parabola_in_each_period
    whole_part
    hour_of_the_day
    cost_with_a_charge_for_each_odd_number
    items_left_after_full_boxes
    number_of_full_boxes
    sum_of_two_angles_in_one_turn
    sawtooth_with_an_amplitude_from_a_column
    sum_of_two_sawtooths
    root_of_a_sawtooth_plus_a_column
    noisy_sawtooth_on_a_line
}

slow_recovery_tests! {
    quintic
    rational
    square_root
    hypotenuse
    pendulum
    lorentz_factor
    root_plus_variable
    sum_of_two_ratios
    line_plus_two_fractions
    quadratic_formula
    parallel_resistors
    ideal_gas
    gravity
    hill_curve
    limits
    condition_on_another_column
    band
    condition_on_a_sum
    different_formula_for_each_variant
    two_outputs_with_a_shared_subexpression
    cylinder
    house_price
    curve_for_each_category
    two_category_factors
    full_quadratic
    product_of_polynomials
    three_slopes
    exponential
    logarithm
    bell_curve
    damped_wave
    limited_polynomial
    limited_ratio
    three_pieces
    condition_on_a_product
    three_outputs_with_a_shared_condition
    product_and_square_of_a_shared_limit
    ratio_plus_a_product_with_a_difference
    limit_plus_ratio_of_other_columns
    coulomb_of_distance
    harmonic_bond
    cosine_of_angle
    contribution_with_floor_and_cap
    ratio_with_a_root_in_the_divisor
    power_plus_variable
    overlap_of_two_intervals
    network_with_two_layers
    product_of_two_waves
    sine_of_a_ratio
    wave_with_an_amplitude_for_each_category
    sawtooth_with_a_limit
    sawtooth_in_a_ratio
    sawtooth_with_an_amplitude_for_each_category
}

#[test]
fn each_problem_has_a_different_name() {
    let problems = problems::all();
    let names: HashSet<&str> = problems.iter().map(|p| p.name).collect();
    assert_eq!(names.len(), problems.len());
}

#[test]
fn each_true_model_reaches_the_target() {
    problems::all()
        .iter()
        .filter_map(|p: &Problem| Some((p, p.true_loss_and_score(NodeCountPenalty::default())?)))
        .for_each(|(problem, (loss, _))| {
            assert!(
                loss < problem.target,
                "the true model of `{}` has the loss {loss:e}",
                problem.name
            );
        });
}
