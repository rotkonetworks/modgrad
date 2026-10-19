//! Rule-based resolution of English relative time expressions (v1), for
//! [`TimeResolver`]: "yesterday", "last Friday", "two days ago", "next
//! month", … become absolute dates against the turn's date, at write time.
//! The resolution is as precise as the expression: a day for "yesterday",
//! a week anchored at the date for "last week", a month for "next month", a
//! year for "ten years ago". Vague ones ("a few days ago", "recently", "the
//! other day") are left alone.
//!
//! Known noise: a bare weekday is read as the most recent one before the
//! date unless the sentence talks about the future ("will", "going to",
//! "plan", …); habitual uses ("every Friday") are skipped, others ("on a
//! Friday") may be mis-resolved. A model-based resolver can replace this
//! behind the same trait.

use modgrad_memory::entity::{TimeRef, TimeResolver};

const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const WEEKDAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];

/// Days since 1970-01-01 → (year, month 1–12, day 1–31). Howard Hinnant's
/// `civil_from_days`.
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}

/// (year, month 1–12, day) → days since 1970-01-01 (`days_from_civil`).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Monday = 0 … Sunday = 6 (1970-01-01 was a Thursday).
pub fn weekday(days: i64) -> i64 { (days + 3).rem_euclid(7) }

/// "7 May 2023".
pub fn date_label(days: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{d} {} {y}", MONTHS[m as usize - 1])
}

fn month_label(days: i64, shift: i64) -> String {
    let (y, m, _) = civil_from_days(days);
    let k = y * 12 + (m - 1) + shift;
    format!("{} {}", MONTHS[k.rem_euclid(12) as usize], k.div_euclid(12))
}

fn number(w: &str) -> Option<i64> {
    const N: [&str; 13] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
    match w {
        "a" | "an" => Some(1),
        _ => N.iter().position(|x| *x == w).map(|i| i as i64).or_else(|| w.parse().ok().filter(|n| (1..=100).contains(n))),
    }
}

fn unit(w: &str) -> Option<&'static str> {
    match w {
        "day" | "days" => Some("day"),
        "week" | "weeks" => Some("week"),
        "month" | "months" => Some("month"),
        "year" | "years" => Some("year"),
        _ => None,
    }
}

/// Words (alphanumeric runs) with byte offsets, lower-cased.
fn tokens(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices().chain(std::iter::once((text.len(), ' '))) {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => { out.push((s, i, text[s..i].to_lowercase())); start = None; }
            _ => {}
        }
    }
    out
}

/// Does the sentence around byte `at` talk about the future?
fn future_sentence(text: &str, at: usize) -> bool {
    let s = text[..at].rfind(['.', '!', '?']).map_or(0, |i| i + 1);
    let e = text[at..].find(['.', '!', '?']).map_or(text.len(), |i| at + i);
    let w: Vec<String> = tokens(&text[s..e]).into_iter().map(|t| t.2).collect();
    w.iter().enumerate().any(|(i, x)| matches!(x.as_str(), "will" | "ll" | "gonna" | "plan" | "planning" | "upcoming" | "tomorrow")
        || (x == "going" && w.get(i + 1).is_some_and(|n| n == "to")))
}

/// English relative time expressions by rule (v1).
pub struct RuleTimeResolver;

impl TimeResolver for RuleTimeResolver {
    fn resolve(&self, text: &str, day: u64) -> Vec<TimeRef> {
        let d = day as i64;
        let t = tokens(text);
        let w = |i: usize| t.get(i).map(|x| x.2.as_str()).unwrap_or("");
        // The weekend's Saturday: this week's (Monday-start) for "this".
        let this_sat = d - weekday(d) + 5;
        let mut out = Vec::new();
        let mut i = 0;
        while i < t.len() {
            // (tokens consumed, resolution)
            let hit: Option<(usize, String)> = (|| {
                match (w(i), w(i + 1), w(i + 2), w(i + 3)) {
                    ("the", "day", "before", "yesterday") => return Some((4, date_label(d - 2))),
                    ("the", "day", "after", "tomorrow") => return Some((4, date_label(d + 2))),
                    _ => {}
                }
                match w(i) {
                    "yesterday" => return Some((1, date_label(d - 1))),
                    "tomorrow" => return Some((1, date_label(d + 1))),
                    "today" | "tonight" => return Some((1, date_label(d))),
                    _ => {}
                }
                if w(i) == "last" && w(i + 1) == "night" { return Some((2, date_label(d - 1))); }
                if w(i) == "this" && matches!(w(i + 1), "morning" | "afternoon" | "evening") { return Some((2, date_label(d))); }
                // last / this past / next / this coming / this + unit or weekday.
                let (rel, n) = match (w(i), w(i + 1)) {
                    ("this", "past") => ("last", 2),
                    ("this", "coming") => ("next", 2),
                    ("last", _) => ("last", 1),
                    ("next", _) => ("next", 1),
                    ("this", _) => ("this", 1),
                    _ => ("", 0),
                };
                if n > 0 {
                    let x = w(i + n);
                    let r = match (rel, x) {
                        ("last", "week") => Some(format!("the week before {}", date_label(d))),
                        ("this", "week") => Some(format!("the week of {}", date_label(d))),
                        ("next", "week") => Some(format!("the week after {}", date_label(d))),
                        // The latest Saturday at least two days back.
                        ("last", "weekend") => Some(format!("the weekend of {}", date_label(d - 2 - (weekday(d - 2) - 5).rem_euclid(7)))),
                        ("this", "weekend") => Some(format!("the weekend of {}", date_label(this_sat))),
                        ("next", "weekend") => Some(format!("the weekend of {}", date_label(this_sat + 7))),
                        ("last", "month") => Some(month_label(d, -1)),
                        ("this", "month") => Some(month_label(d, 0)),
                        ("next", "month") => Some(month_label(d, 1)),
                        ("last", "year") => Some(civil_from_days(d).0.saturating_sub(1).to_string()),
                        ("this", "year") => Some(civil_from_days(d).0.to_string()),
                        ("next", "year") => Some((civil_from_days(d).0 + 1).to_string()),
                        (_, x) => WEEKDAYS.iter().position(|wd| *wd == x).map(|k| {
                            let k = k as i64;
                            let target = match rel {
                                "last" => d - 1 - (weekday(d - 1) - k).rem_euclid(7),
                                "next" => d + 1 + (k - weekday(d + 1)).rem_euclid(7),
                                _ => d - weekday(d) + k,
                            };
                            date_label(target)
                        }),
                    };
                    if let Some(r) = r { return Some((n + 1, r)); }
                }
                // N units ago ("a couple of" = 2).
                let (num, used) = if w(i) == "a" && w(i + 1) == "couple" && w(i + 2) == "of" { (Some(2), 3) }
                    else if w(i) == "couple" && w(i + 1) == "of" { (Some(2), 2) }
                    else { (number(w(i)), 1) };
                if let (Some(k), Some(u)) = (num, unit(w(i + used))) && w(i + used + 1) == "ago" {
                    let r = match u {
                        "day" => date_label(d - k),
                        "week" => format!("the week of {}", date_label(d - 7 * k)),
                        "month" => month_label(d, -k),
                        _ => (civil_from_days(d).0 - k).to_string(),
                    };
                    return Some((used + 2, r));
                }
                // A bare weekday: the most recent before the date, or the
                // next after it if the sentence is about the future.
                if let Some(k) = WEEKDAYS.iter().position(|wd| *wd == w(i)) && !matches!(i.checked_sub(1).map(w), Some("every" | "a" | "each")) {
                    let k = k as i64;
                    let target = if future_sentence(text, t[i].0) { d + 1 + (k - weekday(d + 1)).rem_euclid(7) }
                        else { d - 1 - (weekday(d - 1) - k).rem_euclid(7) };
                    return Some((1, date_label(target)));
                }
                None
            })();
            match hit {
                Some((n, resolved)) => {
                    out.push(TimeRef { start: t[i].0, end: t[i + n - 1].1, resolved });
                    i += n;
                }
                None => i += 1,
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_memory::entity::annotate;

    /// 8 May 2023, a Monday.
    const MON: u64 = 19485;

    fn res(text: &str, day: u64) -> Vec<String> { RuleTimeResolver.resolve(text, day).into_iter().map(|r| r.resolved).collect() }

    #[test]
    fn calendar_round_trips() {
        assert_eq!(civil_from_days(19485), (2023, 5, 8));
        assert_eq!(days_from_civil(2023, 5, 8), 19485);
        assert_eq!(weekday(19485), 0);
        assert_eq!(weekday(0), 3);
        for d in [-1000i64, 0, 59, 60, 11016, 19485, 30000] { let (y, m, dd) = civil_from_days(d); assert_eq!(days_from_civil(y, m, dd), d); }
        assert_eq!(date_label(days_from_civil(2024, 2, 29)), "29 February 2024");
    }

    #[test]
    fn days_weeks_months_years() {
        assert_eq!(res("I went to a support group yesterday and it was powerful.", MON), ["7 May 2023"]);
        assert_eq!(res("The day before yesterday, and tomorrow, and tonight.", MON), ["6 May 2023", "9 May 2023", "8 May 2023"]);
        assert_eq!(res("We're thinking about going camping next month.", MON), ["June 2023"]);
        assert_eq!(res("A friend made it ten years ago. Two days ago I left; 3 years ago too.", MON), ["2013", "6 May 2023", "2020"]);
        assert_eq!(res("my school event last week", MON), ["the week before 8 May 2023"]);
        assert_eq!(res("two weeks ago, a couple of days ago, last month, last year", MON), ["the week of 24 April 2023", "6 May 2023", "April 2023", "2022"]);
        assert_eq!(res("a few days ago, recently, the other day", MON), Vec::<String>::new());
        assert_eq!(res("last month", days_from_civil(2023, 1, 15) as u64), ["December 2022"]);
    }

    #[test]
    fn weekdays() {
        // Thursday 25 May 2023.
        let thu = days_from_civil(2023, 5, 25) as u64;
        assert_eq!(res("I ran a charity race last Saturday.", thu), ["20 May 2023"]);
        assert_eq!(res("last Thursday", thu), ["18 May 2023"]);
        assert_eq!(res("next Thursday", thu), ["1 June 2023"]);
        assert_eq!(res("this past Friday", thu), ["19 May 2023"]);
        assert_eq!(res("On Friday we hiked.", thu), ["19 May 2023"]);
        assert_eq!(res("I'll see you Friday!", thu), ["26 May 2023"]);
        assert_eq!(res("Saturdays are for hiking, every Friday too.", thu), Vec::<String>::new());
        assert_eq!(res("last weekend", thu), ["the weekend of 20 May 2023"]);
        assert_eq!(res("this weekend", thu), ["the weekend of 27 May 2023"]);
        // From a Sunday, "last weekend" is the one before.
        assert_eq!(res("last weekend", days_from_civil(2023, 5, 28) as u64), ["the weekend of 20 May 2023"]);
    }

    #[test]
    fn annotated_text_keeps_the_words() {
        let t = "Yesterday I took the kids to the museum!";
        assert_eq!(annotate(t, &RuleTimeResolver.resolve(t, days_from_civil(2023, 7, 6) as u64)), "Yesterday (5 July 2023) I took the kids to the museum!");
    }
}
