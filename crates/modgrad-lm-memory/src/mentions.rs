//! Lexical mention extraction for English (v1, ctm-lm.md §12): capitalised
//! words that aren't common sentence starters are names; "my <word>" is a
//! role alias, bound to a name by apposition ("My sister, Aino, …").
//!
//! Good enough for templated text like E8, not for real conversation
//! (pronouns, lower-case names, multi-word names); a learned extractor
//! replaces it behind `Mentions`.

use modgrad_memory::entity::{Mention, Mentions};

/// Capitalised words that start ordinary sentences and questions.
const STARTERS: &[&str] = &[
    "The", "A", "An", "We", "Our", "It", "Its", "There", "Someone", "My", "I", "You", "Your", "He", "She", "They", "His",
    "Her", "Their", "This", "That", "These", "Those", "What", "Which", "Who", "Whom", "Whose", "Where", "When", "Why",
    "How", "On", "In", "At", "Think", "Please", "Can", "Could", "Do", "Does", "Did", "Is", "Are", "Was", "Were", "Rain",
    "Traffic", "Leaves", "Q", "Notes", "Yes", "No", "And", "But", "So", "If", "Then",
];

pub struct LexicalMentions;

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string())
        .filter(|w| !w.is_empty()).collect()
}

fn strip_possessive(w: &str) -> &str { w.strip_suffix("'s").or_else(|| w.strip_suffix('\'')).unwrap_or(w) }

fn is_name(w: &str) -> bool {
    let w = strip_possessive(w);
    w.chars().next().is_some_and(char::is_uppercase) && w.chars().all(char::is_alphabetic) && !STARTERS.contains(&w)
}

impl Mentions for LexicalMentions {
    fn extract(&self, text: &str) -> Vec<Mention> {
        let raw: Vec<&str> = text.split_whitespace().collect();
        let w = words(text);
        let mut out = Vec::new();
        let mut i = 0;
        while i < w.len() {
            if w[i].eq_ignore_ascii_case("my") && i + 1 < w.len() {
                let role = format!("my {}", strip_possessive(&w[i + 1]).to_lowercase());
                // Apposition: "my sister, Aino," binds the role to the name.
                let appositive = raw.get(i + 1).is_some_and(|r| r.ends_with(',')) && w.get(i + 2).is_some_and(|n| is_name(n));
                if appositive {
                    out.push(Mention { surface: role, alias_of: Some(strip_possessive(&w[i + 2]).to_string()) });
                    out.push(Mention { surface: strip_possessive(&w[i + 2]).to_string(), alias_of: None });
                    i += 3;
                } else {
                    out.push(Mention { surface: role, alias_of: None });
                    i += 2;
                }
                continue;
            }
            if is_name(&w[i]) { out.push(Mention { surface: strip_possessive(&w[i]).to_string(), alias_of: None }); }
            i += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surfaces(t: &str) -> Vec<(String, Option<String>)> {
        LexicalMentions.extract(t).into_iter().map(|m| (m.surface, m.alias_of)).collect()
    }

    #[test]
    fn names_aliases_and_starters() {
        assert_eq!(surfaces("Farid's cat is called Tofu."), vec![("Farid".into(), None), ("Tofu".into(), None)]);
        assert_eq!(surfaces("My boss, Aino, came round for dinner."),
            vec![("my boss".into(), Some("Aino".into())), ("Aino".into(), None)]);
        assert_eq!(surfaces("My boss's car is a Dacia."), vec![("my boss".into(), None), ("Dacia".into(), None)]);
        assert_eq!(surfaces("The bus was late again this morning."), vec![]);
        assert_eq!(surfaces("Think of the Tea you see at home. Which city was Tea born in?"),
            vec![("Tea".into(), None), ("Tea".into(), None)]);
    }
}
