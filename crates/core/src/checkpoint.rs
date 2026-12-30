//! The checkpoint file: the round number and the members of the
//! population, in the text format of a model.
//!
//! The file starts with a header of comment lines `# key = value`. The
//! header has the round number and the options that affect the search.
//! Each member follows, after an empty line, as a comment line with its
//! loss and score, then its model text.

use std::io;

use crate::candidate::Candidate;
use crate::error::ModelError;
use crate::search::Search;
use crate::table::Table;

/// The first line of a checkpoint file.
const TITLE: &str = "# autofit checkpoint";

/// An error from the conversion of text to a [`Checkpoint`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CheckpointError {
    /// The header has no line `# round = N`.
    #[error("the checkpoint has no line `# round = N`")]
    MissingRound,
    /// The round number is not a number.
    #[error("the round `{0}` of the checkpoint is not a number")]
    InvalidRound(String),
    /// The checkpoint has no members.
    #[error("the checkpoint has no members")]
    NoMembers,
    /// A member is not a valid model for the table.
    #[error("member {index} of the checkpoint is not valid")]
    Member {
        /// The position of the member, counted from 1.
        index: usize,
        /// The error of the model.
        #[source]
        source: ModelError,
    },
}

/// The state of a search that a checkpoint file holds: the number of
/// rounds that ran and the candidates of the population.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    round: u64,
    candidates: Vec<Candidate>,
}

/// Returns the value of the header line `# key = value`, or `None` if the
/// line is not a header line with that key.
fn header_value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let (name, value) = line.strip_prefix('#')?.split_once('=')?;
    (name.trim() == key).then(|| value.trim())
}

impl Checkpoint {
    /// Reads a checkpoint for the table.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingRound`] or
    /// [`CheckpointError::InvalidRound`] for a header with no valid round,
    /// [`CheckpointError::Member`] for a member that is not a valid model
    /// for the table, and [`CheckpointError::NoMembers`] if there is no
    /// member.
    pub fn read(text: &str, table: &Table) -> Result<Self, CheckpointError> {
        let blocks: Vec<String> = text
            .split("\n\n")
            .map(str::trim)
            .filter(|block| !block.is_empty())
            .map(str::to_string)
            .collect();
        let is_member = |block: &&String| block.lines().any(|line| !line.starts_with('#'));
        let round = blocks
            .iter()
            .filter(|block| !is_member(block))
            .flat_map(|block| block.lines())
            .find_map(|line| header_value(line, "round"))
            .ok_or(CheckpointError::MissingRound)?;
        let round = round
            .parse::<u64>()
            .map_err(|_| CheckpointError::InvalidRound(round.to_string()))?;
        let candidates = blocks
            .iter()
            .filter(is_member)
            .enumerate()
            .map(|(i, block)| {
                Candidate::parse(block, table).map_err(|source| CheckpointError::Member {
                    index: i + 1,
                    source,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if candidates.is_empty() {
            return Err(CheckpointError::NoMembers);
        }
        Ok(Self { round, candidates })
    }

    /// Returns a checkpoint with one candidate and no rounds, to start a
    /// search from one model.
    pub fn of_candidate(candidate: Candidate) -> Self {
        Self {
            round: 0,
            candidates: vec![candidate],
        }
    }

    /// Returns the number of rounds that ran before the checkpoint.
    pub fn round(&self) -> u64 {
        self.round
    }

    /// Returns the candidates of the population.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
}

/// Writes a checkpoint of the search. `settings` are more `key = value`
/// pairs for the header, for example the options of the objective.
///
/// # Errors
///
/// Returns the error of the writer.
pub fn write_checkpoint(
    out: &mut impl io::Write,
    search: &Search,
    settings: &[(&str, String)],
) -> io::Result<()> {
    let options = search.options();
    let weights: Vec<String> = crate::strategy::StrategyKind::ALL
        .iter()
        .map(|kind| format!("{kind}={}", options.strategy.weights.get(*kind)))
        .collect();
    let header = [
        ("round", search.rounds().to_string()),
        ("seed", options.seed.to_string()),
        ("capacity", options.population.capacity.to_string()),
        ("elite", options.population.elite_fraction.to_string()),
        ("niche", options.population.niche_similarity.to_string()),
        ("crowding", options.population.crowding.to_string()),
        ("max-nodes", options.strategy.node_limit().to_string()),
        ("max-trunk", options.strategy.max_trunk.to_string()),
        ("weights", weights.join(" ")),
    ];
    writeln!(out, "{TITLE}")?;
    header
        .iter()
        .map(|(key, value)| (*key, value))
        .chain(settings.iter().map(|(key, value)| (*key, value)))
        .try_for_each(|(key, value)| writeln!(out, "# {key} = {value}"))?;
    search.population().iter().try_for_each(|member| {
        writeln!(out)?;
        writeln!(
            out,
            "# loss {:e}, score {:e}",
            member.loss().total(),
            member.score()
        )?;
        write!(out, "{}", member.candidate())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{CsvOptions, read_csv};
    use crate::objective::NodeCountPenalty;
    use crate::population::PopulationOptions;
    use crate::search::SearchOptions;

    fn table() -> Table {
        let options = CsvOptions {
            outputs: vec!["y".to_string()],
            ..CsvOptions::default()
        };
        let text: String = std::iter::once("x,y".to_string())
            .chain((0..20).map(|i| {
                let x = f64::from(i) / 3.0;
                format!("{x},{}", x * x + 1.0)
            }))
            .collect::<Vec<_>>()
            .join("\n");
        read_csv(text.as_bytes(), &options).unwrap()
    }

    fn options() -> SearchOptions {
        SearchOptions {
            population: PopulationOptions {
                capacity: 20,
                ..PopulationOptions::default()
            },
            seed: 3,
            ..SearchOptions::default()
        }
    }

    #[test]
    fn checkpoint_round_trip_keeps_the_round_and_the_members() {
        let table = table();
        let objective = || Box::new(NodeCountPenalty::default());
        let mut search = Search::new(&table, objective(), options()).unwrap();
        (0..2).for_each(|_| {
            search.round();
        });
        let mut text = Vec::new();
        write_checkpoint(&mut text, &search, &[("complexity", "0.001".to_string())]).unwrap();
        let text = String::from_utf8(text).unwrap();
        let checkpoint = Checkpoint::read(&text, &table).unwrap();
        assert_eq!(checkpoint.round(), 2);
        assert_eq!(checkpoint.candidates().len(), search.population().len());
        let resumed = Search::resume(&table, objective(), options(), &checkpoint).unwrap();
        assert_eq!(resumed.rounds(), 2);
        assert!(resumed.best().loss().total() <= search.best().loss().total() + 1e-12);
    }

    #[test]
    fn resume_does_not_change_the_members() {
        let table = table();
        let objective = || Box::new(NodeCountPenalty::default());
        let mut search = Search::new(&table, objective(), options()).unwrap();
        (0..2).for_each(|_| {
            search.round();
        });
        let mut text = Vec::new();
        write_checkpoint(&mut text, &search, &[]).unwrap();
        let text = String::from_utf8(text).unwrap();
        let checkpoint = Checkpoint::read(&text, &table).unwrap();
        let resumed = Search::resume(&table, objective(), options(), &checkpoint).unwrap();
        let models = |search: &Search| -> Vec<String> {
            search
                .population()
                .iter()
                .map(|member| member.candidate().to_string())
                .collect()
        };
        assert_eq!(models(&resumed), models(&search));
        resumed
            .population()
            .iter()
            .zip(search.population())
            .for_each(|(resumed, member)| {
                let difference = (resumed.score() - member.score()).abs();
                assert!(
                    difference <= 1e-9 * member.score().abs(),
                    "{}: {} and {}",
                    member.candidate(),
                    resumed.score(),
                    member.score()
                );
            });
    }

    #[test]
    fn resume_from_one_model_fills_the_population_with_edits_of_the_model() {
        let table = table();
        let objective = || Box::new(NodeCountPenalty::default());
        let candidate = Candidate::parse("y = x * x + 1", &table).unwrap();
        let checkpoint = Checkpoint::of_candidate(candidate.clone());
        let models = || -> Vec<String> {
            Search::resume(&table, objective(), options(), &checkpoint)
                .unwrap()
                .population()
                .iter()
                .map(|member| member.candidate().to_string())
                .collect()
        };
        let first = models();
        assert!(first.len() > 1, "{first:?}");
        // The model is a member with no change.
        assert!(first.contains(&candidate.to_string()), "{first:?}");
        // The same seed gives the same members.
        assert_eq!(first, models());
    }

    #[test]
    fn resume_gives_the_same_population_for_any_number_of_threads() {
        let table = table();
        let objective = || Box::new(NodeCountPenalty::default());
        let mut search = Search::new(&table, objective(), options()).unwrap();
        (0..2).for_each(|_| {
            search.round();
        });
        let mut text = Vec::new();
        write_checkpoint(&mut text, &search, &[]).unwrap();
        let text = String::from_utf8(text).unwrap();
        let checkpoint = Checkpoint::read(&text, &table).unwrap();
        let members = |threads| {
            let options = SearchOptions {
                threads,
                ..options()
            };
            Search::resume(&table, objective(), options, &checkpoint)
                .unwrap()
                .population()
                .iter()
                .map(|member| (member.candidate().to_string(), member.score()))
                .collect::<Vec<_>>()
        };
        assert_eq!(members(1), members(4));
    }

    #[test]
    fn missing_round_is_an_error() {
        assert_eq!(
            Checkpoint::read("# autofit checkpoint\n\ny = x\n", &table()),
            Err(CheckpointError::MissingRound)
        );
    }

    #[test]
    fn invalid_member_names_its_position() {
        let text = "# round = 1\n\ny = x\n\ny = w\n";
        assert!(matches!(
            Checkpoint::read(text, &table()),
            Err(CheckpointError::Member { index: 2, .. })
        ));
    }
}
