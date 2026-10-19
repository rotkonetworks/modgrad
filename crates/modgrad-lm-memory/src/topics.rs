//! Topic keys for English (v1), for [`Topics`]: the content words of what
//! is said (lower-cased, function words dropped, crude suffix stemming so
//! "sketched" / "sketching" / "sketches" meet). Names are not removed here; the
//! agent removes the mentions this extractor calls names (capitalised
//! ones; a role such as "my sketching" keeps its words), so who a turn is
//! about lives in the entity index and what happened lives here.

use modgrad_memory::entity::Mention;
use modgrad_memory::topic::Topics;

/// Function words and conversational filler (English).
const STOP: &[&str] = &[
    "a", "about", "above", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "both", "but", "by", "can", "could", "did", "do", "does", "doing", "done", "down", "during", "each", "even",
    "ever", "for", "from", "get", "got", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "let", "ll", "me", "more", "most", "much", "my",
    "myself", "no", "nor", "not", "now", "of", "off", "oh", "ok", "on", "once", "only", "or", "other", "our", "ours", "out", "over",
    "own", "re", "really", "s", "same", "she", "should", "so", "some", "such", "t", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "us", "ve", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "yeah", "yes", "you",
    "your", "yours", "yourself", "d", "m", "wow", "hey", "hi", "thanks", "thank", "lot", "like", "think", "know", "sure", "great",
    "awesome", "amazing", "glad", "cool", "nice", "good", "totally", "definitely", "anything", "something", "thing", "things",
];

/// Crude English suffix stripping, applied to queries and texts alike.
pub fn stem(w: &str) -> String {
    let n = w.len();
    let cut = |k: usize| w[..n - k].to_string();
    if n > 4 && w.ends_with("ies") { return format!("{}y", &w[..n - 3]); }
    if n > 5 && w.ends_with("ing") { return cut(3); }
    if n > 4 && w.ends_with("ed") { return cut(2); }
    if n > 4 && (w.ends_with("ches") || w.ends_with("shes") || w.ends_with("sses") || w.ends_with("xes")) { return cut(2); }
    if n > 3 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") { return cut(1); }
    w.to_string()
}

/// Content words, stemmed (English v1).
pub struct ContentWords;

impl Topics for ContentWords {
    fn keys(&self, text: &str) -> Vec<String> {
        text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty() && !STOP.contains(w))
            .map(stem).filter(|w| w.len() > 1 || w.chars().all(|c| c.is_ascii_digit())).collect()
    }
    fn is_name(&self, m: &Mention) -> bool { m.surface.chars().next().is_some_and(char::is_uppercase) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_words_meet_across_forms() {
        let k = ContentWords.keys("Theo: I sketched a lighthouse yesterday, and my kids love sketching!");
        assert_eq!(k, ["theo", "sketch", "lighthouse", "yesterday", "kid", "love", "sketch"]);
        assert_eq!(ContentWords.keys("When did Theo sketch a lighthouse?"), ["theo", "sketch", "lighthouse"]);
        assert_eq!(stem("classes"), "class");
        assert_eq!(stem("hobbies"), "hobby");
        assert_eq!(stem("bus"), "bus");
    }
}
