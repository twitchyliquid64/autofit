//! The population: the candidates of the search, with the rules that
//! keep the best candidates and candidates of different structures.

use std::collections::HashMap;

use crate::candidate::Scored;
use crate::identity::CandidateKey;

/// The options of a [`Population`].
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationOptions {
    /// The maximum number of members.
    pub capacity: usize,
    /// The fraction of the capacity that is elite. The elites are the
    /// members with the lowest score. A new structure cannot replace an
    /// elite.
    pub elite_fraction: f64,
    /// The similarity at or above which a new candidate is in the niche of
    /// its nearest member. In a niche, only the score decides.
    pub niche_similarity: f64,
    /// The weight of the similarity in the crowded score:
    /// `score * (1 + crowding * maximum similarity to another member)`.
    pub crowding: f64,
}

impl Default for PopulationOptions {
    fn default() -> Self {
        Self {
            capacity: 200,
            elite_fraction: 0.1,
            niche_similarity: 0.7,
            crowding: 1.0,
        }
    }
}

/// The result of [`Population::insert`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Inserted {
    /// The candidate replaced a member with the same structure and a
    /// higher score.
    ReplacedSameStructure,
    /// The population had room, and the candidate is a new member.
    Added,
    /// The candidate replaced its nearest member, which was in the same
    /// niche and had a higher score.
    ReplacedNeighbour,
    /// The candidate is a new niche. It replaced the non-elite member with
    /// the worst crowded score.
    ReplacedCrowded,
    /// The population did not change.
    Rejected,
}

/// The members of the search. Each member has a different structure.
///
/// The population keeps the similarity of each pair of members, so an
/// insertion computes the similarity of the new candidate to each member
/// one time and computes no other similarity.
#[derive(Debug, Clone)]
pub struct Population {
    options: PopulationOptions,
    members: Vec<Scored>,
    /// The slot of the member with each key.
    keys: HashMap<CandidateKey, usize>,
    /// `similarity[i][j]` is the similarity of members `i` and `j`. The
    /// value at `[i][i]` is not used.
    similarity: Vec<Vec<f64>>,
}

impl Population {
    /// Returns an empty population.
    pub fn new(options: PopulationOptions) -> Self {
        Self {
            members: Vec::with_capacity(options.capacity),
            keys: HashMap::with_capacity(options.capacity),
            similarity: Vec::with_capacity(options.capacity),
            options,
        }
    }

    /// Returns the options.
    pub fn options(&self) -> &PopulationOptions {
        &self.options
    }

    /// Returns the members, in the order of their slots.
    pub fn members(&self) -> &[Scored] {
        &self.members
    }

    /// Returns the number of members.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Returns true if the population has no members.
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Returns the member with the lowest score, or `None` if the
    /// population is empty. If two members have the same score, the
    /// member in the lower slot is the result.
    pub fn best(&self) -> Option<&Scored> {
        self.members
            .iter()
            .reduce(|best, m| if m.score < best.score { m } else { best })
    }

    /// Returns the number of elite members:
    /// `ceil(elite_fraction * capacity)`, at most the number of members.
    pub fn elite_count(&self) -> usize {
        let count = (self.options.elite_fraction * self.options.capacity as f64).ceil();
        // The value is not negative and not larger than the capacity, so
        // the conversion does not lose information.
        (count.max(0.0) as usize).min(self.members.len())
    }

    /// Returns true for each slot that holds an elite member. If two
    /// members have the same score, the member in the lower slot comes
    /// first.
    fn elite_slots(&self) -> Vec<bool> {
        let mut order: Vec<usize> = (0..self.members.len()).collect();
        order.sort_by(|&a, &b| {
            self.members[a]
                .score
                .total_cmp(&self.members[b].score)
                .then(a.cmp(&b))
        });
        order.iter().take(self.elite_count()).fold(
            vec![false; self.members.len()],
            |mut elite, &slot| {
                elite[slot] = true;
                elite
            },
        )
    }

    /// Returns the maximum similarity of the member at `slot` to another
    /// member, or 0 if there is no other member.
    fn max_similarity(&self, slot: usize) -> f64 {
        self.similarity[slot]
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != slot)
            .map(|(_, s)| *s)
            .fold(0.0, f64::max)
    }

    /// Returns the crowded score of a member or a candidate.
    fn crowded(&self, score: f64, max_similarity: f64) -> f64 {
        score * (1.0 + self.options.crowding * max_similarity)
    }

    /// Returns a score that each candidate that [`Population::insert`]
    /// accepts is below: the largest crowded score of a member. Returns
    /// `None` if the population has room, because it then accepts each
    /// candidate with a new structure.
    ///
    /// The candidate replaces a member only if its score is below the
    /// score of that member, or if its crowded score is below the crowded
    /// score of that member. The crowded score of a candidate or a member
    /// is not below its score.
    pub fn score_limit(&self) -> Option<f64> {
        (self.members.len() >= self.options.capacity)
            .then(|| {
                (0..self.members.len())
                    .map(|slot| self.crowded(self.members[slot].score, self.max_similarity(slot)))
                    .reduce(f64::max)
            })
            .flatten()
    }

    /// Adds the candidate in a new slot. `similarities` has its
    /// similarity to each member.
    fn push(&mut self, new: Scored, mut similarities: Vec<f64>) {
        let slot = self.members.len();
        self.similarity
            .iter_mut()
            .zip(&similarities)
            .for_each(|(row, s)| row.push(*s));
        similarities.push(1.0);
        self.similarity.push(similarities);
        self.keys.insert(new.signature.key(), slot);
        self.members.push(new);
    }

    /// Puts the candidate in the slot in place of the member there.
    /// `similarities` has its similarity to each member.
    fn replace(&mut self, slot: usize, new: Scored, mut similarities: Vec<f64>) {
        self.keys.remove(&self.members[slot].signature.key());
        self.keys.insert(new.signature.key(), slot);
        self.similarity
            .iter_mut()
            .zip(&similarities)
            .for_each(|(row, s)| row[slot] = *s);
        similarities[slot] = 1.0;
        self.similarity[slot] = similarities;
        self.members[slot] = new;
    }

    /// Inserts a candidate that is simplified, fitted, valid and scored.
    /// Returns what changed.
    ///
    /// 1. If a member has the same structure, the one with the lower
    ///    score stays.
    /// 2. If the population has room, the candidate is a new member.
    /// 3. If the similarity to the nearest member is at least
    ///    `niche_similarity`, the candidate replaces that member if its
    ///    score is lower.
    /// 4. Otherwise the candidate is a new niche. The victim is the
    ///    non-elite member with the worst crowded score. The candidate
    ///    replaces the victim if the crowded score of the candidate,
    ///    against the population without the victim, is lower.
    pub fn insert(&mut self, new: Scored) -> Inserted {
        let similarities = || -> Vec<f64> {
            self.members
                .iter()
                .map(|member| new.signature.similarity(&member.signature))
                .collect()
        };
        if let Some(&slot) = self.keys.get(&new.signature.key()) {
            if new.score < self.members[slot].score {
                let similarities = similarities();
                self.replace(slot, new, similarities);
                return Inserted::ReplacedSameStructure;
            }
            return Inserted::Rejected;
        }
        let similarities = similarities();
        if self.members.len() < self.options.capacity {
            self.push(new, similarities);
            return Inserted::Added;
        }
        // Ties go to the lower slot.
        let nearest = similarities
            .iter()
            .enumerate()
            .reduce(|best, s| if s.1 > best.1 { s } else { best });
        let Some((nearest, &nearest_similarity)) = nearest else {
            return Inserted::Rejected;
        };
        if nearest_similarity >= self.options.niche_similarity {
            if new.score < self.members[nearest].score {
                self.replace(nearest, new, similarities);
                return Inserted::ReplacedNeighbour;
            }
            return Inserted::Rejected;
        }
        let elite = self.elite_slots();
        // The worst crowded score of a non-elite member. Ties go to the
        // lower slot.
        let victim = (0..self.members.len())
            .filter(|&slot| !elite[slot])
            .map(|slot| {
                let crowded = self.crowded(self.members[slot].score, self.max_similarity(slot));
                (slot, crowded)
            })
            .reduce(|worst, c| if c.1 > worst.1 { c } else { worst });
        let Some((victim, victim_crowded)) = victim else {
            return Inserted::Rejected;
        };
        let new_max = similarities
            .iter()
            .enumerate()
            .filter(|(slot, _)| *slot != victim)
            .map(|(_, s)| *s)
            .fold(0.0, f64::max);
        if self.crowded(new.score, new_max) < victim_crowded {
            self.replace(victim, new, similarities);
            Inserted::ReplacedCrowded
        } else {
            Inserted::Rejected
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::candidate::Candidate;
    use crate::csv::{CsvOptions, read_csv};
    use crate::evaluate::Loss;
    use crate::identity::CandidateSignature;
    use crate::table::Table;

    fn table() -> Table {
        let options = CsvOptions {
            outputs: vec!["a".to_string()],
            ..CsvOptions::default()
        };
        read_csv("x,y,z,a\n1,2,3,4\n".as_bytes(), &options).unwrap()
    }

    /// Returns a scored candidate with the expression and the score.
    fn scored(text: &str, score: f64) -> Scored {
        let candidate = Candidate::parse(text, &table()).unwrap();
        Scored {
            signature: CandidateSignature::of(&candidate),
            analysis: Arc::default(),
            candidate,
            loss: Loss {
                outputs: vec![score],
                total: score,
            },
            score,
        }
    }

    fn population(capacity: usize, elite_fraction: f64, niche_similarity: f64) -> Population {
        Population::new(PopulationOptions {
            capacity,
            elite_fraction,
            niche_similarity,
            crowding: 1.0,
        })
    }

    /// Returns the expression of each member, in slot order.
    fn texts(population: &Population) -> Vec<String> {
        population
            .members()
            .iter()
            .map(|m| m.candidate().to_string())
            .collect()
    }

    /// Asserts that the key map and the similarity matrix agree with the
    /// members.
    fn assert_consistent(population: &Population) {
        assert_eq!(population.keys.len(), population.members.len());
        population.members.iter().enumerate().for_each(|(slot, m)| {
            assert_eq!(population.keys.get(&m.signature.key()), Some(&slot));
        });
        assert_eq!(population.similarity.len(), population.members.len());
        population.members.iter().enumerate().for_each(|(i, a)| {
            population.members.iter().enumerate().for_each(|(j, b)| {
                assert_eq!(population.similarity[i].len(), population.members.len());
                if i != j {
                    let expected = a.signature.similarity(&b.signature);
                    assert_eq!(population.similarity[i][j], expected);
                }
            });
        });
    }

    #[test]
    fn same_structure_keeps_the_better() {
        let mut p = population(10, 0.1, 0.7);
        assert_eq!(p.insert(scored("a = 2x", 1.0)), Inserted::Added);
        assert_eq!(p.insert(scored("a = 3x", 2.0)), Inserted::Rejected);
        assert_eq!(
            p.insert(scored("a = 5x", 0.5)),
            Inserted::ReplacedSameStructure
        );
        assert_eq!(texts(&p), vec!["a = 5x\n"]);
        assert_consistent(&p);
    }

    #[test]
    fn fills_to_capacity() {
        let mut p = population(3, 0.1, 0.7);
        ["a = x", "a = y", "a = z"]
            .iter()
            .for_each(|text| assert_eq!(p.insert(scored(text, 1.0)), Inserted::Added));
        assert_eq!(p.len(), 3);
        assert_ne!(p.insert(scored("a = |x|", 1.0)), Inserted::Added);
        assert_eq!(p.len(), 3);
        assert_consistent(&p);
    }

    #[test]
    fn close_neighbour_is_replaced_only_by_a_better_candidate() {
        // `x * y` has the similarity 0.25 to `x + y` and 0 to `|z|`.
        let mut p = population(2, 0.0, 0.2);
        p.insert(scored("a = x + y", 1.0));
        p.insert(scored("a = |z|", 1.0));
        assert_eq!(p.insert(scored("a = x * y", 2.0)), Inserted::Rejected);
        assert_eq!(
            p.insert(scored("a = x * y", 0.5)),
            Inserted::ReplacedNeighbour
        );
        assert_eq!(texts(&p), vec!["a = x * y\n", "a = |z|\n"]);
        assert_consistent(&p);
    }

    #[test]
    fn new_niche_evicts_the_worst_crowded_score() {
        // `x + y` and `x * y` have the similarity 0.25, so their crowded
        // scores are 1.25. `|z|` has the crowded score 1.2. The member in
        // the lower slot of the two worst is the victim.
        let mut p = population(3, 0.0, 0.99);
        p.insert(scored("a = x + y", 1.0));
        p.insert(scored("a = x * y", 1.0));
        p.insert(scored("a = |z|", 1.2));
        assert_eq!(p.insert(scored("a = y", 0.1)), Inserted::ReplacedCrowded);
        assert_eq!(texts(&p), vec!["a = y\n", "a = x * y\n", "a = |z|\n"]);
        assert_consistent(&p);
    }

    #[test]
    fn new_niche_with_a_worse_crowded_score_is_rejected() {
        let mut p = population(2, 0.0, 0.99);
        p.insert(scored("a = x", 1.0));
        p.insert(scored("a = y", 1.0));
        assert_eq!(p.insert(scored("a = z", 5.0)), Inserted::Rejected);
        assert_eq!(texts(&p), vec!["a = x\n", "a = y\n"]);
    }

    #[test]
    fn elite_is_never_evicted_by_a_new_niche() {
        // With 2 elites, `x + y` and `x * y` are immune, although the
        // crowded score of `x * y` (1.375) is the worst.
        let mut p = population(3, 0.5, 0.99);
        p.insert(scored("a = x + y", 1.0));
        p.insert(scored("a = x * y", 1.1));
        p.insert(scored("a = |z|", 1.2));
        assert_eq!(p.insert(scored("a = y", 0.5)), Inserted::ReplacedCrowded);
        assert_eq!(texts(&p), vec!["a = x + y\n", "a = x * y\n", "a = y\n"]);
        assert_consistent(&p);
    }

    #[test]
    fn score_limit_is_above_each_candidate_that_a_full_population_accepts() {
        let mut population = population(2, 0.0, 0.9);
        population.insert(scored("a = x", 1.0));
        assert_eq!(population.score_limit(), None);
        population.insert(scored("a = |z|", 2.0));
        let limit = population.score_limit().unwrap();
        assert!(limit >= 2.0);
        // A candidate with a new structure and a score above the limit.
        let rejected = scored("a = x * y", limit + 0.1);
        assert_eq!(population.insert(rejected), Inserted::Rejected);
    }

    #[test]
    fn best_has_the_lowest_score() {
        let mut p = population(3, 0.0, 0.7);
        p.insert(scored("a = x", 2.0));
        p.insert(scored("a = y", 1.0));
        p.insert(scored("a = z", 3.0));
        assert_eq!(p.best().unwrap().candidate().to_string(), "a = y\n");
    }

    #[test]
    fn key_map_is_consistent_after_every_kind_of_insertion() {
        let mut p = population(3, 0.0, 0.2);
        let inserts = [
            ("a = x + y", 1.0),
            ("a = |z|", 1.0),
            ("a = pow(z, 2)", 1.5),
            ("a = 2x + y", 0.9),
            ("a = x * y", 0.5),
            ("a = y", 0.1),
            ("a = 3y", 0.05),
            ("a = 4y", 0.01),
        ];
        let results: Vec<Inserted> = inserts
            .iter()
            .map(|(text, score)| {
                let result = p.insert(scored(text, *score));
                assert_consistent(&p);
                result
            })
            .collect();
        [
            Inserted::Added,
            Inserted::ReplacedSameStructure,
            Inserted::ReplacedNeighbour,
            Inserted::ReplacedCrowded,
        ]
        .iter()
        .for_each(|kind| assert!(results.contains(kind), "{kind:?} in {results:?}"));
    }
}
