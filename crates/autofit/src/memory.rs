//! The argument for the memory limit of a search. The `fit` command and
//! the `refine` command share it.

use autofit_core::MemoryLimit;
use clap::Args;

/// The argument for the memory limit of a search.
#[derive(Args)]
pub struct MemoryArgs {
    /// The limit of the memory of the fits on all rows of a large table
    /// that run at the same time, for example `500M`, `32G` or `1T`, or
    /// `none`. The limit does not include the memory of the table. It
    /// does not change the result
    #[arg(long, value_name = "SIZE", default_value = "32G", value_parser = parse_memory_limit)]
    memory_limit: MemoryLimit,
}

impl MemoryArgs {
    /// Returns the memory limit of the search.
    pub fn limit(&self) -> MemoryLimit {
        self.memory_limit
    }
}

/// Parses a memory limit: `none`, or a whole number of bytes with an
/// optional unit `K`, `M`, `G` or `T`. Each unit is 1024 times the unit
/// before it.
fn parse_memory_limit(text: &str) -> Result<MemoryLimit, String> {
    if text.eq_ignore_ascii_case("none") {
        return Ok(MemoryLimit::Unlimited);
    }
    let invalid = || format!("`{text}` is not a size such as `500M`, `32G` or `none`");
    let (digits, shift) = match text.char_indices().last() {
        Some((last, unit)) if unit.is_ascii_alphabetic() => {
            let shift = match unit.to_ascii_uppercase() {
                'K' => 10,
                'M' => 20,
                'G' => 30,
                'T' => 40,
                _ => return Err(invalid()),
            };
            (&text[..last], shift)
        }
        _ => (text, 0),
    };
    digits
        .parse::<u64>()
        .ok()
        .and_then(|count| count.checked_mul(1 << shift))
        .map(MemoryLimit::Bytes)
        .ok_or_else(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_size_with_a_unit() {
        assert_eq!(parse_memory_limit("500"), Ok(MemoryLimit::Bytes(500)));
        assert_eq!(parse_memory_limit("2k"), Ok(MemoryLimit::Bytes(2048)));
        assert_eq!(parse_memory_limit("32G"), Ok(MemoryLimit::Bytes(32 << 30)));
        assert_eq!(parse_memory_limit("1T"), Ok(MemoryLimit::Bytes(1 << 40)));
    }

    #[test]
    fn parses_no_limit() {
        assert_eq!(parse_memory_limit("none"), Ok(MemoryLimit::Unlimited));
    }

    #[test]
    fn a_text_that_is_not_a_size_is_an_error() {
        ["", "G", "1.5G", "12X", "-1G", "99999999999T"]
            .iter()
            .for_each(|text| assert!(parse_memory_limit(text).is_err(), "{text}"));
    }
}
