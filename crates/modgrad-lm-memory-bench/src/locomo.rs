//! LoCoMo (Maharana et al. 2024): long two-person conversations with
//! annotated evidence turns. Loader, BM25 baseline and LoCoMo's token F1
//! (shared by R1, R2, …). The data file is not distributed here: point the
//! harnesses at locomo10.json.

use std::collections::HashMap;

use serde_json::Value;

/// "1:56 pm on 8 May, 2023" → (days since 1970-01-01, "8 May 2023").
pub fn parse_date(s: &str) -> (u64, String) {
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let date = s.rsplit(" on ").next().unwrap().replace(',', "");
    let p: Vec<&str> = date.split_whitespace().collect();
    let (d, m, y): (i64, i64, i64) = (p[0].parse().unwrap(), MONTHS.iter().position(|x| *x == p[1]).unwrap() as i64 + 1, p[2].parse().unwrap());
    // Days from civil (Howard Hinnant).
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    ((era * 146097 + doe - 719468) as u64, format!("{d} {} {y}", MONTHS[m as usize - 1]))
}

pub fn words(s: &str) -> Vec<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// LoCoMo's answer normalisation, then token F1.
pub fn f1(pred: &str, gold: &str) -> f32 {
    let norm = |s: &str| -> Vec<String> { words(s).into_iter().filter(|w| !matches!(w.as_str(), "a" | "an" | "the" | "and")).collect() };
    let (p, g) = (norm(pred), norm(gold));
    if p.is_empty() || g.is_empty() { return (p == g) as u8 as f32; }
    let mut gc: HashMap<&str, usize> = HashMap::new();
    for w in &g { *gc.entry(w).or_default() += 1; }
    let mut common = 0;
    for w in &p { if let Some(c) = gc.get_mut(w.as_str()) { if *c > 0 { *c -= 1; common += 1; } } }
    if common == 0 { return 0.0; }
    let (pr, rc) = (common as f32 / p.len() as f32, common as f32 / g.len() as f32);
    2.0 * pr * rc / (pr + rc)
}

pub struct Bm25 { docs: Vec<HashMap<String, usize>>, len: Vec<f32>, avg: f32, df: HashMap<String, usize> }
impl Bm25 {
    pub fn new(texts: &[String]) -> Self {
        let docs: Vec<HashMap<String, usize>> = texts.iter().map(|t| { let mut m = HashMap::new(); for w in words(t) { *m.entry(w).or_default() += 1; } m }).collect();
        let len: Vec<f32> = texts.iter().map(|t| words(t).len() as f32).collect();
        let avg = len.iter().sum::<f32>() / len.len() as f32;
        let mut df = HashMap::new();
        for d in &docs { for w in d.keys() { *df.entry(w.clone()).or_default() += 1; } }
        Bm25 { docs, len, avg, df }
    }
    pub fn rank(&self, q: &str) -> Vec<usize> {
        let n = self.docs.len() as f32;
        let qw = words(q);
        let mut s: Vec<(usize, f32)> = self.docs.iter().enumerate().map(|(i, d)| {
            let score = qw.iter().map(|w| {
                let (Some(&tf), Some(&df)) = (d.get(w), self.df.get(w)) else { return 0.0 };
                let idf = ((n - df as f32 + 0.5) / (df as f32 + 0.5) + 1.0).ln();
                let tf = tf as f32;
                idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.len[i] / self.avg))
            }).sum::<f32>();
            (i, score)
        }).collect();
        s.sort_by(|a, b| b.1.total_cmp(&a.1));
        s.into_iter().map(|(i, _)| i).collect()
    }
}


/// One turn: "<speaker>: <text>" (a shared photo appended as
/// "[shares a photo: <caption>]"), its session's date and its session.
#[derive(Debug, Clone)]
pub struct Turn { pub dia_id: String, pub text: String, pub day: u64, pub date: String, pub session: usize }

/// A question with its evidence turns (indices into `Conv::turns`).
#[derive(Debug, Clone)]
pub struct Question { pub text: String, pub answer: String, pub category: u64, pub evidence: Vec<usize> }

#[derive(Debug, Clone)]
pub struct Conv { pub turns: Vec<Turn>, pub questions: Vec<Question> }

/// Every conversation in `path`, keeping questions of `categories` whose
/// evidence resolves to turns (malformed ids like "D8:6; D9:17" are split).
pub fn load(path: &str, categories: &[u64]) -> Vec<Conv> {
    let convs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).expect("read LoCoMo")).expect("parse LoCoMo");
    convs.iter().map(|conv| {
        let c = &conv["conversation"];
        let mut turns = Vec::new();
        for s in 1.. {
            let Some(ts) = c.get(format!("session_{s}")).and_then(Value::as_array) else { break };
            let (day, date) = parse_date(c[format!("session_{s}_date_time")].as_str().unwrap());
            for t in ts {
                let mut text = format!("{}: {}", t["speaker"].as_str().unwrap(), t["text"].as_str().unwrap());
                if let Some(cap) = t.get("blip_caption").and_then(Value::as_str) { text.push_str(&format!(" [shares a photo: {cap}]")); }
                turns.push(Turn { dia_id: t["dia_id"].as_str().unwrap().to_string(), text, day, date: date.clone(), session: s });
            }
        }
        let pos: HashMap<String, usize> = turns.iter().enumerate().map(|(i, t)| (t.dia_id.clone(), i)).collect();
        let questions = conv["qa"].as_array().unwrap().iter().filter_map(|q| {
            let category = q["category"].as_u64()?;
            if !categories.contains(&category) { return None; }
            let evidence: Vec<usize> = q["evidence"].as_array()?.iter().filter_map(Value::as_str)
                .flat_map(|s| s.split([';', ',', ' ']).map(str::trim).filter(|x| !x.is_empty()).map(str::to_string).collect::<Vec<_>>())
                .filter_map(|d| pos.get(&d).copied()).collect();
            if evidence.is_empty() { return None; }
            let answer = match &q["answer"] { Value::String(s) => s.clone(), v => v.to_string() };
            Some(Question { text: q["question"].as_str()?.to_string(), answer, category, evidence })
        }).collect();
        Conv { turns, questions }
    }).collect()
}

/// Reciprocal-rank fusion (k = 60) of several rankings of the same items.
pub fn rrf(rankings: &[&[usize]], n: usize) -> Vec<usize> {
    let mut score = vec![0f64; n];
    for r in rankings { for (rank, &i) in r.iter().enumerate() { score[i] += 1.0 / (60.0 + rank as f64 + 1.0); } }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    idx
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dates_parse_to_day_numbers() {
        assert_eq!(parse_date("1:56 pm on 8 May, 2023"), (19485, "8 May 2023".to_string()));
    }
    #[test]
    fn f1_and_rrf() {
        assert!((f1("the fancy gala in Boston", "Fancy gala") - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(rrf(&[&[2, 0, 1], &[2, 1, 0]], 3)[0], 2);
    }
}
