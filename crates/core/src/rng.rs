//! The random number generators of the search.
//!
//! Each job of a round has its own generator. The seed of the generator
//! comes from the seed of the search, the round and the member, so the
//! result of a job does not depend on the order or the thread of the jobs.

use rand::SeedableRng;
use rand::rngs::ChaCha8Rng;

/// The random number generator of the search.
pub type SearchRng = ChaCha8Rng;

/// The round number of the generator that builds the initial population.
/// No round of the search has this number.
const INITIAL_ROUND: u64 = u64::MAX;

/// Returns the next value of the SplitMix64 sequence after `x`. It mixes
/// the bits of `x`, so close inputs give unrelated outputs.
fn split_mix(x: u64) -> u64 {
    let z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The round number of the generator that splits the table into a
/// training table and a holdout table.
const HOLDOUT_ROUND: u64 = u64::MAX - 1;

/// Returns the seed of the generator for one member in one round.
pub fn derive(seed: u64, round: u64, member: u64) -> u64 {
    split_mix(split_mix(split_mix(seed) ^ round) ^ member)
}

/// Returns the generator for one member in one round.
pub(crate) fn member_rng(seed: u64, round: u64, member: usize) -> SearchRng {
    SearchRng::seed_from_u64(derive(seed, round, member as u64))
}

/// The member number of the generator that divides the jobs of a round
/// between the members. No member has this number.
const ALLOCATION_MEMBER: u64 = u64::MAX;

/// Returns the generator that divides the jobs of one round between the
/// members.
pub(crate) fn allocation_rng(seed: u64, round: u64) -> SearchRng {
    SearchRng::seed_from_u64(derive(seed, round, ALLOCATION_MEMBER))
}

/// Returns the generator that builds the initial population.
pub(crate) fn initial_rng(seed: u64) -> SearchRng {
    SearchRng::seed_from_u64(derive(seed, INITIAL_ROUND, 0))
}

/// The round number of the seeds of the searches for the terms.
const TERM_ROUND: u64 = u64::MAX - 2;

/// Returns the seed of the search for one term of an output.
pub(crate) fn term_seed(seed: u64, term: u64) -> u64 {
    derive(seed, TERM_ROUND, term)
}

/// Returns the generator that splits the rows of a table.
pub(crate) fn holdout_rng(seed: u64) -> SearchRng {
    SearchRng::seed_from_u64(derive(seed, HOLDOUT_ROUND, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn different_inputs_give_different_seeds() {
        let seeds = [
            derive(0, 0, 0),
            derive(1, 0, 0),
            derive(0, 1, 0),
            derive(0, 0, 1),
        ];
        seeds.iter().enumerate().for_each(|(i, a)| {
            seeds.iter().skip(i + 1).for_each(|b| assert_ne!(a, b));
        });
    }

    #[test]
    fn same_inputs_give_the_same_seed() {
        assert_eq!(derive(7, 3, 11), derive(7, 3, 11));
    }
}
