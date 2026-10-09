//! Measurement (not a pass/fail claim): can pooled SmolLM3-3B hidden states
//! key an EpisodeStore so that a PARAPHRASE recalls the stored episode,
//! across a save/load "restart"? Reports hit rates per layer for exact,
//! paraphrase and unrelated cues.
//!   cargo test --release -p modgrad-mouth --test episodic_paraphrase -- --ignored --nocapture
//!
//! Result 2026-10-10 (one run, 20 facts, so indicative only):
//!   layer  8 raw:      exact hit  0/20 top1 20/20 | paraphrase hit 0/20 top1  7/20
//!   layer  8 centered: exact hit 20/20 top1 20/20 | paraphrase hit 0/20 top1  7/20
//!   layer 16 centered: exact hit 20/20 top1 20/20 | paraphrase hit 1/20 top1  8/20
//!   layer 24 raw:      exact hit 11/20 top1 20/20 | paraphrase hit 0/20 top1 11/20
//!   layer 24 centered: exact hit 20/20 top1 20/20 | paraphrase hit 3/20 top1 12/20
//!   unrelated cues recalled as a hit: 0/5 everywhere; chance top1 = 1/20.
//! Centering (anisotropy) is required for confident exact recall. Mean-pooled
//! states rank paraphrases well above chance but rarely clear the margin:
//! a learned readout above the frozen layers (`refine()`) is the next lever.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_memory::episode::{Affect, Cue, EpisodeStore, Facet, Precision, Recall, StoreConfig};
use modgrad_mouth::facet::LmFacetEncoder;

/// (stored text, paraphrase used as the cue)
const FACTS: &[(&str, &str)] = &[
    ("The red key is hidden under the blue rug in the hallway.", "Where did they hide the red key? Beneath the hallway's blue rug."),
    ("Mika's cat is called Pepper and it hates thunderstorms.", "Pepper, the cat that belongs to Mika, is afraid of storms."),
    ("The server in Bangkok restarts every night at 3 am.", "Each night at three in the morning the Bangkok machine reboots."),
    ("We planted tomatoes on the north side of the garden in May.", "In May the tomatoes went into the garden's northern bed."),
    ("The meeting with the bank was moved to Thursday afternoon.", "Thursday afternoon is the new time for the bank meeting."),
    ("Anna lost her passport at the train station in Vienna.", "At the Vienna railway station, Anna's passport went missing."),
    ("The recipe needs three eggs and a cup of rice flour.", "You need a cup of rice flour plus three eggs for that recipe."),
    ("The bridge over the river closed after the flood last spring.", "Last spring's flood shut down the river bridge."),
    ("Tom fixed the leaking pipe under the kitchen sink.", "The leak below the kitchen sink was repaired by Tom."),
    ("The library opens late on Sundays, at eleven.", "On Sunday the library doesn't open until 11."),
    ("Our flight to Bishkek leaves from gate twelve.", "Gate 12 is where the Bishkek flight departs."),
    ("The old laptop's battery only lasts twenty minutes now.", "These days the old laptop runs about 20 minutes on battery."),
    ("Sara prefers green tea without sugar in the morning.", "In the mornings Sara drinks green tea, unsweetened."),
    ("The dog dug a hole next to the apple tree yesterday.", "Yesterday the dog made a hole beside the apple tree."),
    ("The contract must be signed before the end of the month.", "Signing the contract has to happen by month's end."),
    ("A fox was seen near the school playground at dusk.", "At dusk someone spotted a fox by the school's playground."),
    ("The blue car in the parking lot has a flat tire.", "There's a flat tyre on the blue car in the car park."),
    ("Grandma's soup recipe uses dill and smoked fish.", "Smoked fish and dill go into Grandma's soup."),
    ("The printer on the second floor is out of toner.", "Toner has run out in the second-floor printer."),
    ("Leo started learning the violin when he was seven.", "When he was seven, Leo began violin lessons."),
];

/// Disjoint from FACTS and UNRELATED; only used to estimate the mean state.
const CALIBRATION: &[&str] = &[
    "It rained most of the afternoon, so we stayed inside.",
    "Please remember to bring the documents tomorrow.",
    "She said the train was running about ten minutes late.",
    "The shop on the corner sells fresh bread every morning.",
    "He forgot his umbrella at the office again.",
    "We should call them back after lunch.",
    "The kids played football until it got dark.",
    "Can you send me the address of the new place?",
    "The coffee machine at work makes terrible coffee.",
    "They painted the fence white last weekend.",
    "My phone battery died in the middle of the call.",
    "The museum has a new exhibition about old maps.",
];

const UNRELATED: &[&str] = &[
    "Quantum chromodynamics describes the strong interaction between quarks.",
    "The stock market closed slightly higher on Friday.",
    "Volcanic eruptions can lower global temperatures for a year.",
    "Chess openings are classified by the ECO code system.",
    "Glaciers in the Alps have retreated sharply since 1850.",
];

#[test]
#[ignore = "measurement; needs the SmolLM3-3B HF snapshot (~9 GB RAM for 24 layers)"]
fn paraphrase_recall_across_restart() {
    let Some(snap) = hf_cache_snapshot("HuggingFaceTB/SmolLM3-3B") else { eprintln!("no model"); return };
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = load_hf_llama_family(&snap, 128, Some(24)).unwrap();
    let ids = |s: &str| tok.encode(s).unwrap();
    let dir = std::env::temp_dir().join(format!("episodic_paraphrase_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let calib: Vec<Vec<u32>> = CALIBRATION.iter().map(|s| ids(s)).collect();
    let calib: Vec<&[u32]> = calib.iter().map(|v| v.as_slice()).collect();
    for (layer, centered) in [(8usize, false), (8, true), (16, false), (16, true), (24, false), (24, true)] {
        let enc = LmFacetEncoder::new(&lm, layer, "SmolLM3-3B", Precision::F32, 1 + centered as u32);
        let enc = if centered { enc.calibrated(&calib) } else { enc };
        // `where_` is a fixed context for all episodes (one conversation).
        let ctx = enc.facet(&ids("A conversation between friends."));
        let mut cfg = StoreConfig::new(64, enc.id().clone(), enc.dim(), enc.id().clone(), enc.dim());
        cfg.index_dim = 2048;
        cfg.index_k = 64;
        let mut st = EpisodeStore::new(cfg);
        let stored: Vec<_> = FACTS.iter()
            .map(|(s, _)| st.store(enc.facet(&ids(s)), ctx.clone(), Affect::default()).unwrap())
            .collect();

        // Restart: persist, drop, reload with the encoder lock.
        let path = dir.join(format!("store_l{layer}_{centered}.bin"));
        st.save(&path).unwrap();
        drop(st);
        let st = EpisodeStore::load_expecting(&path, enc.id(), enc.id()).unwrap();

        let cue = |f: Facet| Cue { what: Some(f), ..Default::default() };
        let rate = |use_para: bool| -> (usize, usize) {
            let mut hit = 0;
            let mut top1 = 0;
            for (i, (s, p)) in FACTS.iter().enumerate() {
                let c = cue(enc.facet(&ids(if use_para { p } else { s })));
                if matches!(st.peek(&c).unwrap(), Recall::Hit { id, .. } if id == stored[i]) { hit += 1; }
                if st.nearest(&c, 1).unwrap().first().map(|r| r.0) == Some(stored[i]) { top1 += 1; }
            }
            (hit, top1)
        };
        let (exact_hit, exact_top1) = rate(false);
        let (para_hit, para_top1) = rate(true);
        let false_hits = UNRELATED.iter()
            .filter(|s| matches!(st.peek(&cue(enc.facet(&ids(s)))).unwrap(), Recall::Hit { .. }))
            .count();
        eprintln!(
            "layer {layer:2} centered={centered:5}: exact hit {exact_hit}/20 (top1 {exact_top1}/20) | paraphrase hit {para_hit}/20 \
             (top1 {para_top1}/20) | unrelated recalled as a hit {false_hits}/{} | chance top1 = 1/20",
            UNRELATED.len()
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
