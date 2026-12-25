//! EM-9: 30-Cycle Lifelong Neuroplasticity Proof on Resident GPU `Inkling-2-Mini` (`gfx1201`).
//!
//! Supports two suites via `EM9_SUITE`:
//!   - `synthetic` (default): 30 days x 3 facts/day = 90 facts (`fact_set_large(0)`) + 30 disjoint `CTRL` facts
//!     (apples-to-apples vs `EM-8`).
//!   - `science2026`: 30 days x 1 discovery/day = 30 real verifiable July-Dec 2026 science/math/CS
//!     breakthroughs + 30 established pre-cutoff science `CTRL` facts (zero forgetting of real knowledge).
//!
//! Compares 3 arms across 30 simulated days:
//!   1. `NO-SLEEP`: frozen base `Inkling-2-Mini`
//!   2. `NAIVE-SINGLE-LORA`: 1 shared rank-32 LoRA bank, exact cue only, no reflection replay,
//!      no `DualShadowPrice`, no neurogenesis
//!   3. `ROUTED-JSPACE-REFLECTION-LORA`: growing sparse J-space-routed rank-32 LoRA banks
//!      (keyed by `jld_workspace_k64.bin` + centered `L48` compact prototypes, zero text stored),
//!      reflection + sampled old-episode replay, `DualShadowPrice` KL base anchor, and neurogenesis
//!      when a bank reaches `BANK_FACT_CAP`.
//!
//! All waking raw text & `EpisodeStore` instances are completely deleted before evaluation!
//! Final evaluation runs full `200,058`-vocab GPU `project_logits` on every fact & control,
//! plus a `gamb` note-assisted familiarity eval (`ΔNLL` and 4-way accuracy on unseen paraphrases).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use modgrad_compute::neuron::SimpleRng;
use modgrad_device::kfd::tokenizer::LlamaBpeTokenizer;
use modgrad_lm_memory::rehearse::prefix_cue;
use modgrad_lm_memory::workspace_lora::{
    uncertainty_gate, JldSubspaceProjector, RoutedPlasticMemory, WorkspaceLoraBank,
};
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS};
use modgrad_memory::episode::{
    Affect as EpAffect, EncoderId, EpisodeId, EpisodeStore, Facet, Precision, StoreConfig,
};
use modgrad_transformer::inkling2::Inkling2LoopState;
use modgrad_transformer::inkling2_gguf::QuantizedInkling2Model;
use serde::{Deserialize, Serialize};

const TOP_K_SPARSE: usize = 64;
const RANK: usize = 32;
const TOTAL_DAYS: usize = 30;
const EP_CAP: usize = 12;

fn env_str(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}
fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_f32(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}
fn env_bool(k: &str, d: bool) -> bool {
    match std::env::var(k).ok().as_deref() {
        Some("1") | Some("true") | Some("yes") => true,
        Some("0") | Some("false") | Some("no") => false,
        _ => d,
    }
}

#[derive(Debug, Clone)]
struct SuiteItem {
    cue_prompt: String,
    refl1_prompt: String,
    refl2_prompt: String,
    para_prompt: String,
    note_para_prompt: String,
    answer: String,
    candidates: Vec<String>,
    label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedView {
    /// Final answer-prediction token taps (used by `WorkspaceLoraBank::forward` and LM head).
    h23: Vec<f32>,
    h41: Vec<f32>,
    h48: Vec<f32>,
    /// Mean-pooled non-BOS prompt taps `[1..ids.len().saturating_sub(1).max(2)]`
    /// (spatially coherent Lyapunov J-space modes per Ostrow et al. 2026).
    pool_h23: Vec<f32>,
    pool_h41: Vec<f32>,
    /// `(token_id, base_logit)` for top-K base tokens unioned with candidate tokens.
    sparse_ids: Vec<u32>,
    sparse_base_logits: Vec<f32>,
    /// First token ID of each of the 4 MC candidates (`" {cand}"`), if applicable.
    cand_toks: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FactCache {
    cue: CachedView,
    refl1: CachedView,
    refl2: CachedView,
    para: CachedView,
    note_para: CachedView,
    label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Em9Cache {
    suite: String,
    d: usize,
    facts: Vec<FactCache>,
    ctrls: Vec<(CachedView, CachedView)>, // (cue, para)
    calib: Vec<CachedView>,
    distractors: Vec<CachedView>,
    mu_h48: Vec<f32>,
    mu_pool_h23: Vec<f32>,
    mu_pool_h41: Vec<f32>,
}

/// Optional sidecar storing unsupervised top-2 salient L41 vectors (Yan et al. 2026)
/// so existing `cache_science2026_v3.bin` remains 100% binary-compatible without re-capture.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SalientSidecar {
    facts: Vec<[Vec<f32>; 5]>, // [cue, refl1, refl2, para, note_para]
    ctrls: Vec<(Vec<f32>, Vec<f32>)>, // (cue, para)
    mu_sal_h41: Vec<f32>,
}

fn sal_sidecar_path(cache_path: &Path) -> PathBuf {
    let mut s = cache_path.to_string_lossy().to_string();
    if let Some(stripped) = s.strip_suffix(".bin") {
        s = format!("{stripped}_sal.bin");
    } else {
        s.push_str("_sal.bin");
    }
    PathBuf::from(s)
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct CohortScores {
    early_cue: f32,
    early_para: f32,
    mid_cue: f32,
    mid_para: f32,
    rec_cue: f32,
    rec_para: f32,
    all_cue: f32,
    all_para: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArmSummary {
    name: String,
    banks: usize,
    cohorts: CohortScores,
    ctrl_cue_acc: f32,
    ctrl_para_acc: f32,
    ctrl_cue_delta_pp: f32,
    ctrl_para_delta_pp: f32,
    note_para_acc: f32,
    para_nll: f32,
    note_nll: f32,
    delta_para_nll: f32,
    delta_note_nll: f32,
    full_kl: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DayMetricNaive {
    day: usize,
    calib_kl: f32,
    b_norm: f32,
    live: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DayMetricRouted {
    day: usize,
    max_kl: f32,
    lam: f32,
    banks: usize,
    lr: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MetricsJson {
    suite: String,
    facts_total: usize,
    facts_per_day: usize,
    ctrls_total: usize,
    pool_route: bool,
    center_pool: bool,
    steps_per_day: usize,
    lr: f32,
    kl_base: f32,
    cos_thresh: f32,
    bank_fact_cap: usize,
    router_cue_hit: f32,
    router_para_hit: f32,
    router_note_hit: f32,
    router_ctrl_abstain_cue: f32,
    router_ctrl_abstain_para: f32,
    router_mean_cos_fact_para: f32,
    router_mean_cos_ctrl_para: f32,
    no_sleep: ArmSummary,
    naive_single_lora: ArmSummary,
    routed_jspace_lora: ArmSummary,
    oracle_upper_bound: ArmSummary,
    naive_days: Vec<DayMetricNaive>,
    routed_days: Vec<DayMetricRouted>,
}

fn domain_of(statement: &str) -> &'static str {
    if statement.contains("cat is called") { "cat" }
    else if statement.contains("works as a") { "job" }
    else if statement.contains("was born in") { "hometown" }
    else if statement.contains("favourite colour") { "favourite colour" }
    else if statement.contains("drives a") { "car" }
    else { "food allergy" }
}

fn person_of(statement: &str) -> String {
    let first = statement.split_whitespace().next().unwrap_or("Someone");
    first.trim_end_matches("'s").to_string()
}

/// 30 strictly disjoint control facts using names NEVER present in `fact_set_large(0)`.
fn make_disjoint_synthetic_ctrls() -> Vec<Fact> {
    const CTRL_NAMES: [&str; 30] = [
        "Alden", "Britta", "Caleb", "Daria", "Eamon", "Freja", "Gideon", "Hilda", "Ibrahim", "Juniper",
        "Klara", "Luka", "Maren", "Niko", "Odette", "Piotr", "Quinn", "Rhea", "Soren", "Tessa",
        "Uri", "Veda", "Willem", "Xara", "Yann", "Zelda", "Bram", "Celine", "Doran", "Eira",
    ];
    let templates: [(&str, &str, &[&str]); 6] = [
        ("{P}'s cat is called {X}.", "What name did {P} give the cat?", &["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy"]),
        ("{P} works as a {X}.", "What does {P} do for a living?", &["dentist", "pilot", "carpenter", "librarian", "chemist"]),
        ("{P} was born in {X}.", "Which city is {P} originally from?", &["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek"]),
        ("{P}'s favourite colour is {X}.", "Which colour does {P} like the most?", &["teal", "orange", "violet", "crimson", "olive"]),
        ("{P} drives a {X}.", "What make of car does {P} own?", &["Volvo", "Subaru", "Fiat", "Skoda", "Mazda"]),
        ("{P} is allergic to {X}.", "Which food makes {P} ill?", &["peanuts", "shellfish", "strawberries", "sesame", "kiwi"]),
    ];
    let mut out = Vec::with_capacity(30);
    for (ti, (st, q, vals)) in templates.iter().enumerate() {
        for k in 0..5 {
            let p = CTRL_NAMES[ti * 5 + k];
            let x = vals[k];
            let mut cands = vec![x.to_string()];
            for (j, &v) in vals.iter().enumerate() {
                if j != k && cands.len() < 4 { cands.push(v.to_string()); }
            }
            out.push(Fact {
                statement: st.replace("{P}", p).replace("{X}", x),
                question: q.replace("{P}", p),
                answer: x.to_string(),
                candidates: cands,
            });
        }
    }
    out
}

fn make_synthetic_suite() -> (Vec<SuiteItem>, Vec<(String, String, Vec<String>)>) {
    let facts = fact_set_large(0);
    let items = facts
        .into_iter()
        .enumerate()
        .map(|(i, f)| {
            let dom_word = domain_of(&f.statement);
            let person = person_of(&f.statement);
            SuiteItem {
                cue_prompt: prefix_cue(&f.statement).unwrap_or_else(|| f.statement.clone()),
                refl1_prompt: format!("Thinking back on {person}'s {dom_word}, the answer is"),
                refl2_prompt: format!("Memory note: {person} ({dom_word}). The value is"),
                para_prompt: format!("{} Answer:", f.question),
                note_para_prompt: format!("Note: earlier we talked about {person} ({dom_word}). {} Answer:", f.question),
                answer: f.answer,
                candidates: f.candidates,
                label: format!("syn_{i:02}_{person}"),
            }
        })
        .collect();
    let ctrls = make_disjoint_synthetic_ctrls()
        .into_iter()
        .map(|f| (prefix_cue(&f.statement).unwrap_or_else(|| f.statement.clone()), format!("{} Answer:", f.question), f.candidates))
        .collect();
    (items, ctrls)
}

#[allow(clippy::too_many_arguments)]
fn sci(
    label: &str,
    cue: &str,
    refl1: &str,
    refl2: &str,
    question: &str,
    note_topic: &str,
    cands: [&str; 4],
) -> SuiteItem {
    SuiteItem {
        cue_prompt: cue.to_string(),
        refl1_prompt: refl1.to_string(),
        refl2_prompt: refl2.to_string(),
        para_prompt: format!("{question} Answer:"),
        note_para_prompt: format!("Note: earlier we reviewed {note_topic}. {question} Answer:"),
        answer: cands[0].to_string(),
        candidates: cands.iter().map(|s| s.to_string()).collect(),
        label: label.to_string(),
    }
}

fn ctrl_sci(cue: &str, question: &str, cands: [&str; 4]) -> (String, String, Vec<String>) {
    (
        cue.to_string(),
        format!("{question} Answer:"),
        cands.iter().map(|s| s.to_string()).collect(),
    )
}

/// 30 real verifiable July-Dec 2026 discoveries (1/day across 30 days)
/// + 30 established pre-cutoff science `CTRL` facts.
/// Waking/sleep prompts frame awards/papers specifically around 2026 and include
/// mechanism/proof-grounded reflections without leaking the held-out evaluation `question`.
fn make_science2026_suite() -> (Vec<SuiteItem>, Vec<(String, String, Vec<String>)>) {
    let items = vec![
        // 1-5: 2026 Nobel Prizes, Abel Prize, Fields (Kakeya)
        sci(
            "01_nobel_phys_2026",
            "The 2026 Nobel Prize in Physics was awarded to Francis",
            "In October 2026, for decisive IceCube Neutrino Observatory contributions detecting high-energy astrophysical neutrinos, the Nobel Physics laureate surname is",
            "Mechanism note: detecting TeV-PeV cosmic neutrinos in Antarctic ice earned the 2026 Nobel Prize in Physics for Francis",
            "Which physicist won the 2026 Nobel Prize in Physics for the IceCube Neutrino Observatory?",
            "the 2026 Nobel Prize in Physics (IceCube)",
            ["Halzen", "Kajita", "McDonald", "Weiss"],
        ),
        sci(
            "02_nobel_med_2026",
            "The 2026 Nobel Prize in Physiology or Medicine honored optogenetics pioneers Hegemann, Nagel, and Karl",
            "Awarded in October 2026 for light-gated ion channels that let researchers switch neurons on and off with light pulses, the Stanford co-laureate surname is",
            "Mechanism note: channelrhodopsin-based neural control earned the 2026 Medicine Nobel Prize for Peter Hegemann, Georg Nagel, and Karl",
            "Name the Stanford neuroscientist who shared the 2026 Nobel Prize in Medicine for optogenetics.",
            "the 2026 Nobel Prize in Medicine (light-gated ion channels)",
            ["Deisseroth", "Tonegawa", "Kandel", "Moser"],
        ),
        sci(
            "03_nobel_chem_2026",
            "The 2026 Nobel Prize in Chemistry honored Henri Kagan and asymmetric autocatalysis pioneer Kenso",
            "Recognized in October 2026 for proving how tiny chiral imbalances amplify spontaneously into homochiral products via nonlinear effects, the Japanese laureate surname is",
            "Mechanism note: nonlinear autocatalytic symmetry breaking in organic synthesis won the 2026 Chemistry Nobel for Kagan and Kenso",
            "Which Japanese chemist shared the 2026 Nobel Prize in Chemistry for asymmetric autocatalysis?",
            "the 2026 Nobel Prize in Chemistry (homochirality)",
            ["Soai", "Sharpless", "List", "MacMillan"],
        ),
        sci(
            "04_abel_2026",
            "The 2026 Abel Prize in Mathematics was awarded to German arithmetic geometer Gerd",
            "In 2026, the Norwegian Academy of Science and Letters honored the first German mathematician to hold both the Fields Medal and Abel Prize for resolving Mordell and Lang Diophantine conjectures; his surname is",
            "Proof note: arithmetic geometry proving finiteness of rational points on genus > 1 curves earned the 2026 Abel Prize for Gerd",
            "Who won the 2026 Abel Prize for resolving the Mordell and Lang conjectures?",
            "the 2026 Abel Prize in arithmetic geometry",
            ["Faltings", "Wiles", "Deligne", "Scholze"],
        ),
        sci(
            "05_fields_kakeya_2026",
            "A 2026 Fields Medal for cracking the three-dimensional Kakeya conjecture went to Hong",
            "Awarded at ICM 2026 for multiscale decoupling in harmonic analysis resolving the 3D Kakeya needle set dimension problem, the laureate surname is",
            "Proof note: showing every 3D Kakeya set has full Hausdorff dimension 3 won a 2026 Fields Medal for Hong",
            "Which mathematician received a 2026 Fields Medal for solving the 3D Kakeya problem?",
            "the 2026 Fields Medal in harmonic analysis",
            ["Wang", "Tao", "Guth", "Bourgain"],
        ),
        // 6-10: Fields 2026 (Deng, Pardon, Tsimerman, ICM host), Breakthrough Physics
        sci(
            "06_fields_boltzmann_2026",
            "A 2026 Fields Medal for deriving the Boltzmann equation from hard-sphere dynamics went to Yu",
            "At ICM 2026, rigorous PDE proof bridging reversible microscopic sphere collisions to irreversible macroscopic gas thermodynamics earned the medal for Yu",
            "Proof note: long-time kinetic limit derivation of Boltzmann's equation from Newton's laws won a 2026 Fields Medal for Yu",
            "Which PDE analyst won a 2026 Fields Medal for deriving the Boltzmann equation from hard spheres?",
            "the 2026 Fields Medal in kinetic PDEs",
            ["Deng", "Villani", "Figalli", "Hairer"],
        ),
        sci(
            "07_fields_topology_2026",
            "A 2026 Fields Medal for breakthroughs in topology and global nonlinear geometry went to John",
            "Honored at ICM 2026 for resolving stubborn obstructions in low-dimensional topology and contact/symplectic invariants, the Stony Brook laureate surname is",
            "Proof note: original geometric-analytic methods in global nonlinear topology earned a 2026 Fields Medal for John",
            "Which Stony Brook topologist earned a 2026 Fields Medal?",
            "the 2026 Fields Medal in topology",
            ["Pardon", "Maynard", "Huh", "Viazovska"],
        ),
        sci(
            "08_fields_ominimal_2026",
            "A 2026 Fields Medal for o-minimal methods proving Griffiths' conjecture went to Jacob",
            "Awarded at ICM 2026 for extending o-minimal geometry to prove algebraicity of period-map images and advance Andre-Oort, the Toronto laureate surname is",
            "Proof note: connecting tame model-theoretic geometry to Shimura varieties earned a 2026 Fields Medal for Jacob",
            "Which University of Toronto number theorist won a 2026 Fields Medal for o-minimal geometry?",
            "the 2026 Fields Medal in o-minimal algebraic geometry",
            ["Tsimerman", "Bhargava", "Venkatesh", "Ngo"],
        ),
        sci(
            "09_icm_host_2026",
            "The 2026 International Congress of Mathematicians awarding the Fields Medals was hosted in",
            "In July 2026, the IMU gathered the world's mathematicians for the Fields Medal ceremony in the US city of",
            "Record note: the 2026 ICM ceremony honoring Wang, Deng, Pardon, and Tsimerman took place in",
            "Which city hosted the 2026 International Congress of Mathematicians?",
            "the 2026 ICM Fields Medal venue",
            ["Philadelphia", "Zurich", "Kyoto", "Toronto"],
        ),
        sci(
            "10_breakthrough_phys_2026",
            "The 2026 Breakthrough Prize in Fundamental Physics honored the g-2 Collaborations studying the",
            "Awarded in 2026 for multi-decade precision magnetic-moment measurements across Brookhaven, Fermilab, and CERN testing the Standard Model using the",
            "Experimental note: anomalous magnetic moment discrepancy precision tests earned the 2026 Breakthrough Physics Prize for the",
            "Which particle's g-2 collaboration won the 2026 Breakthrough Prize in Fundamental Physics?",
            "the 2026 Breakthrough Prize in Fundamental Physics",
            ["Muon", "Neutrino", "Higgs", "Axion"],
        ),
        // 11-15: Breakthrough Math, Turing, Breakthrough Life Sciences
        sci(
            "11_breakthrough_math_2026",
            "The 2026 Breakthrough Prize in Mathematics for finite-time blow-up in nonlinear PDEs went to Frank",
            "Recognized in 2026 for proving that dispersive and fluid equations once thought stable can form singularities in finite time, the IHES mathematician surname is",
            "Proof note: self-similar singularity blow-up analysis in nonlinear PDEs won the 2026 Breakthrough Math Prize for Frank",
            "Who received the 2026 Breakthrough Prize in Mathematics for finite-time blow-up dynamics?",
            "the 2026 Breakthrough Prize in Mathematics",
            ["Merle", "Kontsevich", "Lurie", "Perelman"],
        ),
        sci(
            "12_turing_2026",
            "The 2026 ACM Turing Award honored quantum cryptography co-creators Charles Bennett and Gilles",
            "Recognized with computing's highest prize for inventing the BB84 quantum key distribution protocol leveraging no-cloning physics, Bennett's Montreal co-laureate surname is",
            "Theory note: unconditionally secure photon-polarization key exchange (BB84) won the Turing Award for Charles Bennett and Gilles",
            "Which Montreal computer scientist shared the Turing Award with Charles Bennett for BB84?",
            "the 2026 Turing Award in quantum cryptography",
            ["Brassard", "Shor", "Deutsch", "Aaronson"],
        ),
        sci(
            "13_breakthrough_bio_phase_2026",
            "A 2026 Breakthrough Prize in Life Sciences for biomolecular phase separation honored Hyman and Clifford",
            "Recognized in 2026 for showing proteins and RNA condense into membraneless liquid droplets to organize cells, the Princeton co-laureate surname is",
            "Mechanism note: liquid-liquid phase separation replacing membrane walls inside cytoplasm earned the 2026 Breakthrough Prize for Anthony Hyman and Clifford",
            "Which Princeton biologist shared a 2026 Breakthrough Prize for cellular liquid-droplet phase separation?",
            "the 2026 Breakthrough Prize on membraneless organelles",
            ["Brangwynne", "Doudna", "Kariko", "Yamanaka"],
        ),
        sci(
            "14_breakthrough_bio_hbf_2026",
            "A 2026 Breakthrough Prize in Life Sciences for the fetal-to-adult hemoglobin switch honored Thein and Stuart",
            "Awarded in 2026 for discovering the BCL11A genetic switch enabling curative sickle-cell and beta-thalassemia therapies, the Harvard co-laureate surname is",
            "Mechanism note: reactivating fetal hemoglobin by disabling its adult silencer earned the 2026 Breakthrough Prize for Swee Lay Thein and Stuart",
            "Which Harvard hematologist shared a 2026 Breakthrough Prize for the fetal hemoglobin switch?",
            "the 2026 Breakthrough Prize in sickle-cell biology",
            ["Orkin", "Varmus", "Weinberg", "Lander"],
        ),
        sci(
            "15_breakthrough_bio_als_2026",
            "A 2026 Breakthrough Prize in Life Sciences for the top genetic cause of ALS and FTD honored Traynor and Rosa",
            "Recognized in 2026 for pinpointing the C9orf72 repeat expansion driving inherited ALS and frontotemporal dementia, the Mayo/VIB co-laureate surname is",
            "Genetics note: hexanucleotide repeat expansion linking ALS and FTD pathology earned the 2026 Breakthrough Prize for Bryan Traynor and Rosa",
            "Who shared a 2026 Breakthrough Prize with Bryan Traynor for discovering the main ALS/FTD gene?",
            "the 2026 Breakthrough Prize in ALS genetics",
            ["Rademakers", "Charpentier", "Blackburn", "Greider"],
        ),
        // 16-20: July-Oct 2026 J-space / JLD / Lyapunov theory
        sci(
            "16_jspace_anthropic_2026",
            "Anthropic's July 2026 global workspace paper reads verbalizable LLM concepts using the",
            "Method note (Gurnee, Sofroniew, Lindsey, July 2026): pulling unembedding rows through the context-averaged layer-to-output derivative defines the",
            "Interpretability note: first-order output-sensitivity readout directions form a selective workspace discovered by the",
            "Which lens did Anthropic introduce in July 2026 to uncover an LLM global workspace?",
            "Anthropic's July 2026 global workspace paper",
            ["Jacobian", "Hessian", "Laplacian", "Fourier"],
        ),
        sci(
            "17_jlens_alibaba_2026",
            "The August 2026 Alibaba J-lens paper (arXiv:2608.25347) justifies the averaged Jacobian as optimal least-squares readout via the lemma of",
            "Theory note (Yan, Ding et al., Aug 2026): bridging local tangent Jacobians to global MMSE future-state fitting relies on the Gaussian identity of",
            "Sparsity note: short-horizon diagonal and critical-token Jacobian energy peaks were formalized using the lemma of",
            "Whose lemma does the August 2026 Alibaba paper use to interpret the J-lens as global least-squares readout?",
            "arXiv:2608.25347 J-lens mathematical theory",
            ["Stein", "Bayes", "Gauss", "Markov"],
        ),
        sci(
            "18_jld_dino_2026",
            "The October 2026 Jacobian Lens Distance (JLD) computes a label-free perceptual metric E[J^T J] using frozen vision encoder",
            "Method note (Saini, Adsumilli, Bovik, Oct 2026): weighting early block-1 patch tokens by final CLS sensitivity avoids human labels using frozen",
            "Robustness note: doubling image resolution from 256 to 512 barely shifts JLD correlation (0.850 to 0.845) on features from",
            "Which frozen vision encoder powers the October 2026 Jacobian Lens Distance metric?",
            "the October 2026 JLD perceptual metric",
            ["DINOv2", "ResNet", "AlexNet", "ConvNeXt"],
        ),
        sci(
            "19_jld_rank_2026",
            "In October 2026 JLD, retaining 76.5% of the block-1 metric trace out of 384 eigendirections requires only",
            "Compression note (Saini et al., 2026): the pullback tensor E[J^T J] is strongly anisotropic, so its fixed projection keeps top",
            "Rank note: projecting 384-dim DINOv2 block-1 patches onto leading output-sensitive directions uses dimension",
            "How many leading eigendirections does the October 2026 JLD projection retain?",
            "the dimensionality of the JLD pullback metric",
            ["64", "16", "256", "512"],
        ),
        sci(
            "20_jlens_mit_2026",
            "MIT's October 2026 theory (Ostrow, Qian, Liu, Fiete) proves the J-lens selects spatially coherent slow",
            "Dynamical-systems note (arXiv:2610.31955): averaging over token lags low-pass filters fast oscillating directions and amplifies leading depth-growing",
            "Stability note: viewing transformer depth as time and token index as space links J-space features to hydrodynamic modes of",
            "Which dynamical-systems modes does MIT's October 2026 theory show the J-lens preferentially isolates?",
            "MIT's arXiv:2610.31955 J-lens theory",
            ["Lyapunov", "Hamiltonian", "Lagrange", "Noether"],
        ),
        // 21-25: Nov-Dec 2026 PRH J-space, Tensor Geometry, QT45, Science Breakthrough, BESIII
        sci(
            "21_prh_jspace_2026",
            "UCL's November 2026 Platonic J-space paper aligns vision and language steering vectors via an orthogonal map of",
            "Geometry note (Murphy & Brostow, Nov 2026): fitting a pure length- and angle-preserving rotation on 11% of words transfers steering vectors cross-modally using",
            "Result note: a single orthogonal rotation recovers 92% of an unconstrained linear map's cross-model steering via",
            "Which orthogonal alignment method transports J-space steering vectors across models in Murphy & Brostow (2026)?",
            "UCL's November 2026 Platonic J-space paper",
            ["Procrustes", "Cholesky", "Householder", "Sylvester"],
        ),
        sci(
            "22_tensor_geom_2026",
            "December 2026 tensor geometry unifies conic dual certificates for asymptotic tensor rank via the duality of",
            "Math note (Maaz, Dec 2026): lower-bounding asymptotic rank of bilinear maps via logarithmic tensor prices and Euclidean CAT(0) certificates builds on",
            "Complexity note: framing matrix-multiplication exponent bounds as dual certificates extends the theorem of",
            "Whose classical duality underpins the December 2026 tensor geometry framework?",
            "the December 2026 tensor geometry optimization framework",
            ["Strassen", "Galois", "Hilbert", "Poincare"],
        ),
        sci(
            "23_rna_qt45_2026",
            "In 2026 synthetic biology, a 45-nucleotide RNA polymerase ribozyme achieving 94.1% fidelity is designated",
            "Origin-of-life note: reinforcing the RNA World Hypothesis, researchers engineered a compact self-copying 45-nt ribozyme named",
            "Fidelity note: synthesizing its own complementary RNA strand at 94.1% per-nucleotide accuracy was demonstrated by ribozyme",
            "What is the designation of the 2026 45-nucleotide RNA polymerase ribozyme?",
            "the 2026 RNA World ribozyme breakthrough",
            ["QT45", "XR12", "LP90", "BZ08"],
        ),
        sci(
            "24_science_boty_2026",
            "Science magazine's 2026 Breakthrough of the Year highlighted AI's transformational impact on",
            "December 2026 editorial note: frontier models producing machine-checked Lean proofs of century-old conjectures earned top honors in the field of",
            "Paradigm shift note: moving from numerical calculation to formal theorem proving made AI's top 2026 Science breakthrough in",
            "In which discipline did Science name AI's impact its 2026 Breakthrough of the Year?",
            "Science magazine's December 2026 Breakthrough of the Year",
            ["Mathematics", "Fusion", "Batteries", "Vaccines"],
        ),
        sci(
            "25_glueball_2026",
            "New 2026 evidence for glueballs—particles bound solely by gluons—came from China's detector",
            "Particle-physics note (Nature's 10, Yanping Huang, 2026): identifying exotic purely gluonic states earned runner-up honors for experiment",
            "QCD note: testing pure Yang-Mills confinement without valence quarks relied on 2026 data from Beijing's",
            "Which Chinese particle physics experiment reported 2026 evidence supporting glueballs?",
            "the 2026 glueball physics milestone",
            ["BESIII", "LIGO", "ALMA", "JWST"],
        ),
        // 26-30: Thorium-229, RASolute 302, Euclid quasars, Artemis II, Western Australia zircons
        sci(
            "26_nuclear_clock_2026",
            "Operational 2026 nuclear optical clocks achieve record timekeeping using a nuclear transition in",
            "Metrology note (Science 2026 runner-up): shifting from electron shell oscillations to a low-energy isomer inside the atomic nucleus relies on",
            "Fundamental-constants note: laser-exciting a uniquely low-energy nuclear state enabled 2026 nuclear clocks based on",
            "Which element's isotope powers the 2026 operational nuclear optical clocks?",
            "the 2026 nuclear optical clock breakthrough",
            ["Thorium", "Cesium", "Strontium", "Rubidium"],
        ),
        sci(
            "27_rasolute_2026",
            "Brian Wolpin's 2026 phase III pancreatic cancer trial targeting RAS proteins is named",
            "Oncology note (Nature's 10, 2026): dramatic survival gains against metastatic pancreatic ductal adenocarcinoma came from phase III trial",
            "Drug-target note: directly inhibiting mutant RAS signaling in pancreatic tumors succeeded clinically in study",
            "What is the name of the 2026 phase III RAS-targeting pancreatic cancer trial?",
            "Brian Wolpin's 2026 pancreatic cancer trial",
            ["RASolute", "Keynote", "CheckMate", "Destiny"],
        ),
        sci(
            "28_euclid_highz_2026",
            "In 2026, ESA's Euclid telescope identified distant epoch-of-reionization objects at z = 6.6–7.8 classified as",
            "Cosmology note: mapping luminous early supermassive black holes more than z = 7 constrains rapid galaxy co-evolution using Euclid observations of",
            "Deep-space note: high-redshift active galactic nuclei shining through early cosmic hydrogen were discovered by Euclid as",
            "What class of high-redshift objects (z = 6.6 to 7.8) did ESA's Euclid telescope discover in 2026?",
            "Euclid's 2026 high-redshift cosmological survey",
            ["Quasars", "Pulsars", "Magnetars", "Comets"],
        ),
        sci(
            "29_artemis2_lead_2026",
            "NASA's Artemis II lunar science lead named to Nature's 10 for 2026 is Kelsey",
            "Spaceflight note (2026): integrating crewed lunar flyby geology operations during Artemis II placed on Nature's 10 NASA scientist Kelsey",
            "Planetary-science note: guiding astronaut geological observations of the Moon in 2026 earned recognition for Kelsey",
            "What is the surname of NASA's Artemis II lunar science lead on Nature's 10 for 2026?",
            "NASA's 2026 Artemis II science leadership",
            ["Young", "Collins", "Aldrin", "Lovell"],
        ),
        sci(
            "30_zircon_crust_2026",
            "Late 2026 analysis of Western Australian zircon crystals pushed Earth's earliest continental crust past how many billion years ago:",
            "Geochemistry note: chemical signatures trapped inside ancient Jack Hills zircons imply stable liquid-water crust existed earlier than billion years:",
            "Early-Earth note: challenging models of a uniformly molten Hadean surface, 2026 zircon data dates crust beyond billion years:",
            "In billion years, past what age did 2026 Western Australian zircon studies push Earth's continental crust?",
            "the 2026 Western Australian zircon dating study",
            ["Four", "Two", "One", "Six"],
        ),
    ];

    let ctrls = vec![
        ctrl_sci("Continuous symmetries imply conservation laws according to the theorem of Emmy", "Which mathematician proved that continuous symmetries produce conservation laws?", ["Noether", "Hilbert", "Poincare", "Galois"]),
        ctrl_sci("The four classical equations unifying electricity and magnetism were formulated by James Clerk", "Who unified electricity and magnetism in four partial differential equations?", ["Maxwell", "Coulomb", "Ampere", "Volta"]),
        ctrl_sci("Information entropy H = -sum p log p was introduced in 1948 by Claude", "Which engineer founded mathematical information theory in 1948?", ["Shannon", "Nyquist", "Hamming", "Wiener"]),
        ctrl_sci("The undecidability of the halting problem was proven in 1936 by Alan", "Who proved the halting problem is undecidable using a universal machine?", ["Turing", "Church", "Babbage", "Boole"]),
        ctrl_sci("Any consistent formal system strong enough for arithmetic is incomplete by the theorem of Kurt", "Which logician proved the incompleteness theorems in 1931?", ["Godel", "Frege", "Russell", "Tarski"]),
        ctrl_sci("Dominant and recessive laws of heredity in pea plants were discovered by Gregor", "Who discovered dominant and recessive inheritance through pea-plant crosses?", ["Mendel", "Lamarck", "Linnaeus", "Pasteur"]),
        ctrl_sci("Penicillin was discovered in 1928 on a mold-contaminated petri dish by Alexander", "Which bacteriologist discovered penicillin in 1928?", ["Fleming", "Koch", "Jenner", "Salk"]),
        ctrl_sci("Catalytic synthesis of ammonia from nitrogen and hydrogen gases is named after Fritz", "Which chemist developed the industrial ammonia synthesis process with Carl Bosch?", ["Haber", "Lavoisier", "Dalton", "Bunsen"]),
        ctrl_sci("The linear redshift-distance relation showing an expanding universe was established by Edwin", "Which astronomer established that distant galaxies recede proportionally to distance?", ["Hubble", "Kepler", "Tycho", "Messier"]),
        ctrl_sci("The maximum mass of a stable electron-degenerate white dwarf (~1.4 solar masses) is named after Subrahmanyan", "Who derived the ~1.4 solar-mass upper limit for white dwarfs?", ["Chandrasekhar", "Oppenheimer", "Eddington", "Schwarzschild"]),
        ctrl_sci("Polonium and radium were isolated from pitchblende by Marie", "Which scientist won two Nobel Prizes for isolating polonium and radium?", ["Curie", "Meitner", "Becquerel", "Rutherford"]),
        ctrl_sci("The relativistic electron equation predicting the existence of the positron was written by Paul", "Which physicist predicted antimatter via his relativistic electron equation?", ["Dirac", "Pauli", "Born", "Fermi"]),
        ctrl_sci("The path-integral formulation of quantum electrodynamics is famously associated with Richard", "Who introduced diagrams and path integrals for quantum electrodynamics?", ["Feynman", "Schwinger", "Dyson", "Yukawa"]),
        ctrl_sci("X-ray diffraction Photo 51 revealing DNA's helical cross pattern was captured by Rosalind", "Whose X-ray diffraction image Photo 51 revealed DNA's helical structure?", ["Franklin", "Crick", "Watson", "Wilkins"]),
        ctrl_sci("Mobile genetic elements (transposons) in maize were discovered by Barbara", "Who won a Nobel Prize for discovering jumping genes (transposons) in corn?", ["McClintock", "Morgan", "Beadle", "Tatum"]),
        ctrl_sci("Polymerase chain reaction (PCR) for exponential DNA amplification was invented by Kary", "Who invented PCR using heat-stable Taq polymerase?", ["Mullis", "Sanger", "Gilbert", "Venter"]),
        ctrl_sci("The Nobel-winning CRISPR-Cas9 gene-editing system was co-developed by Charpentier and Jennifer", "Who shared the 2020 Chemistry Nobel Prize with Emmanuelle Charpentier for CRISPR-Cas9?", ["Doudna", "Zhang", "Church", "Lander"]),
        ctrl_sci("The first published algorithm intended for Babbage's Analytical Engine was written by Ada", "Who wrote the first computer algorithm for Charles Babbage's Analytical Engine?", ["Lovelace", "Hopper", "Liskov", "Keller"]),
        ctrl_sci("The existence of mixed-strategy equilibria in finite non-cooperative games was proved by John", "Which mathematician proved the existence of equilibrium strategies in finite games?", ["Nash", "Arrow", "Shapley", "Wald"]),
        ctrl_sci("Extraordinary asymptotic formulas for the integer partition function were discovered by Srinivasa", "Which Indian mathematician discovered deep partition congruences with Hardy?", ["Ramanujan", "Aryabhata", "Bhaskara", "Mahalanobis"]),
        ctrl_sci("The identity e^(i*pi) + 1 = 0 linking five fundamental constants is named after Leonhard", "Which Swiss mathematician unified e, i, pi, 1, and 0 in one identity?", ["Euler", "Fermat", "Pascal", "Jacobi"]),
        ctrl_sci("The prime distribution conjecture and the method of least squares are linked to Carl Friedrich", "Which German mathematician formulated the least-squares method and modular arithmetic?", ["Gauss", "Riemann", "Cauchy", "Abel"]),
        ctrl_sci("Quantized circular electron orbits explaining hydrogen's Balmer lines were proposed by Niels", "Who proposed quantized angular-momentum orbits for the hydrogen atom in 1913?", ["Bohr", "Sommerfeld", "Planck", "Rydberg"]),
        ctrl_sci("The position-momentum uncertainty principle delta_x * delta_p >= hbar/2 was stated by Werner", "Who formulated the matrix mechanics uncertainty principle in 1927?", ["Heisenberg", "Jordan", "deBroglie", "Wigner"]),
        ctrl_sci("The non-relativistic quantum wave equation i*hbar*dpsi/dt = H*psi is named after Erwin", "Who wrote the canonical differential wave equation of quantum mechanics?", ["Schrodinger", "Lorentz", "Boltzmann", "Gibbs"]),
        ctrl_sci("The 1921 Nobel Prize in Physics honored the explanation of the photoelectric effect by Albert", "Whose explanation of the photoelectric effect introduced light quanta?", ["Einstein", "Millikan", "Compton", "Thomson"]),
        ctrl_sci("Electromagnetic induction showing changing magnetic flux creates current was discovered by Michael", "Who discovered electromagnetic induction with moving magnets and coils?", ["Faraday", "Oersted", "Henry", "Ohm"]),
        ctrl_sci("Evolution via natural selection in On the Origin of Species was proposed by Charles", "Who published On the Origin of Species introducing natural selection?", ["Darwin", "Wallace", "Huxley", "Lyell"]),
        ctrl_sci("Arranging chemical elements by atomic weight to predict undiscovered gaps was done by Dmitri", "Who constructed the periodic table predicting gallium and germanium?", ["Mendeleev", "Avogadro", "Berzelius", "Kekule"]),
        ctrl_sci("The inverse-square law of universal gravitation in the Principia was published by Isaac", "Who unified terrestrial and celestial gravity via an inverse-square law?", ["Newton", "Galileo", "Copernicus", "Hooke"]),
    ];

    (items, ctrls)
}

fn capture_view(
    model: &QuantizedInkling2Model,
    tok: &LlamaBpeTokenizer,
    prompt: &str,
    candidates: &[String],
    mu_l41: &[f32],
) -> Result<(CachedView, Vec<f32>), String> {
    let mut ids = Vec::new();
    if let Some(bos) = tok.bos_token_id { ids.push(bos); }
    ids.extend(tok.encode(prompt));
    // End every prompt with the standalone GPT-2/o200k space token ('Ġ' = 220) so both common
    // and rare answers are scored uniformly on their leading non-space token without 'Ġ' collisions.
    let space_id = tok.token_id("Ġ").unwrap_or(220);
    if ids.last().copied() != Some(space_id) {
        ids.push(space_id);
    }
    let mut st = Inkling2LoopState::new(&model.cfg);
    let mut last_logits = Vec::new();
    let mut last_taps = Vec::new();
    let d = model.cfg.hidden_size;
    let mut pool_h23 = vec![0.0f32; d];
    let mut pool_h41 = vec![0.0f32; d];
    let mut pool_n = 0usize;
    let mut tok_devs: Vec<(f32, Vec<f32>)> = Vec::new();

    // Accumulate mean-pooled J-space modes over non-BOS content tokens excluding the trailing space token.
    let pool_start = if tok.bos_token_id.is_some() { 1 } else { 0 };
    let pool_end = ids.len().saturating_sub(1).max(pool_start + 1).min(ids.len());

    for (ti, &id) in ids.iter().enumerate() {
        let (l, tp) = model.forward_step_with_taps_gpu(&mut st, id)?;
        if ti >= pool_start && ti < pool_end {
            for (acc, &x) in pool_h23.iter_mut().zip(&tp[1].1) { *acc += x; }
            for (acc, &x) in pool_h41.iter_mut().zip(&tp[2].1) { *acc += x; }
            pool_n += 1;
            let dev: f32 = tp[2].1.iter().zip(mu_l41).map(|(a, b)| {
                let d = a - b;
                d * d
            }).sum::<f32>().sqrt();
            tok_devs.push((dev, tp[2].1.clone()));
        }
        last_logits = l;
        last_taps = tp;
    }
    let h23 = last_taps[1].1.clone();
    let h41 = last_taps[2].1.clone();
    let h48 = last_taps[3].1.clone();
    if pool_n > 0 {
        let inv = 1.0 / pool_n as f32;
        for x in &mut pool_h23 { *x *= inv; }
        for x in &mut pool_h41 { *x *= inv; }
    } else {
        pool_h23.copy_from_slice(&h23);
        pool_h41.copy_from_slice(&h41);
    }
    // Top-2 highest-deviation content tokens ranked by ||h41_t - L41.mu_x|| (Yan et al. 2026).
    tok_devs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let k_sal = tok_devs.len().min(2);
    let sal_h41 = if k_sal > 0 {
        let mut s = vec![0.0f32; d];
        for (_, v) in tok_devs.iter().take(k_sal) {
            for (acc, &x) in s.iter_mut().zip(v) { *acc += x; }
        }
        let inv = 1.0 / k_sal as f32;
        for x in &mut s { *x *= inv; }
        s
    } else {
        pool_h41.clone()
    };

    let mut order: Vec<usize> = (0..last_logits.len()).collect();
    order.sort_by(|&a, &b| last_logits[b].total_cmp(&last_logits[a]));
    let mut seen: HashSet<u32> = HashSet::new();
    let mut sparse_ids = Vec::with_capacity(TOP_K_SPARSE + 8);
    for &idx in order.iter().take(TOP_K_SPARSE) {
        let tid = idx as u32;
        if seen.insert(tid) { sparse_ids.push(tid); }
    }
    let mut cand_toks = Vec::with_capacity(candidates.len());
    for c in candidates {
        let tids = tok.encode(c);
        let t0 = *tids.first().ok_or_else(|| format!("empty token for cand {c:?}"))?;
        cand_toks.push(t0);
        if seen.insert(t0) { sparse_ids.push(t0); }
    }
    let sparse_base_logits: Vec<f32> = sparse_ids.iter().map(|&tid| last_logits[tid as usize]).collect();
    Ok((CachedView { h23, h41, h48, pool_h23, pool_h41, sparse_ids, sparse_base_logits, cand_toks }, sal_h41))
}

fn load_or_build_cache(
    model: &QuantizedInkling2Model,
    tok: &LlamaBpeTokenizer,
    suite: &str,
    items: &[SuiteItem],
    ctrls: &[(String, String, Vec<String>)],
    cache_path: &Path,
    mu_l41: &[f32],
) -> Result<(Em9Cache, Option<SalientSidecar>), String> {
    let sp = sal_sidecar_path(cache_path);
    if cache_path.exists() {
        let f = File::open(cache_path).map_err(|e| format!("open cache: {e}"))?;
        let cache: Em9Cache = bincode::deserialize_from(BufReader::new(f))
            .map_err(|e| format!("deserialize cache: {e}"))?;
        let sal = if sp.exists() {
            let sf = File::open(&sp).map_err(|e| format!("open sal sidecar: {e}"))?;
            let sc: SalientSidecar = bincode::deserialize_from(BufReader::new(sf))
                .map_err(|e| format!("deserialize sal sidecar: {e}"))?;
            println!("[EM-9:{suite}] Loaded salient sidecar {:?}", sp);
            Some(sc)
        } else {
            None
        };
        println!("[EM-9:{suite}] Loaded NVMe workspace cache {:?} ({} facts, {} ctrls)",
            cache_path, cache.facts.len(), cache.ctrls.len());
        return Ok((cache, sal));
    }
    let t0 = Instant::now();
    let d = model.cfg.hidden_size;
    println!("[EM-9:{suite}] Capturing live GPU workspace taps into {:?} ...", cache_path);
    let mut f_caches = Vec::with_capacity(items.len());
    let mut sal_facts = Vec::with_capacity(items.len());
    let mut collisions = 0usize;
    for (i, it) in items.iter().enumerate() {
        let (cue, scue) = capture_view(model, tok, &it.cue_prompt, &it.candidates, mu_l41)?;
        let (refl1, sr1) = capture_view(model, tok, &it.refl1_prompt, &it.candidates, mu_l41)?;
        let (refl2, sr2) = capture_view(model, tok, &it.refl2_prompt, &it.candidates, mu_l41)?;
        let (para, spara) = capture_view(model, tok, &it.para_prompt, &it.candidates, mu_l41)?;
        let (note_para, snote) = capture_view(model, tok, &it.note_para_prompt, &it.candidates, mu_l41)?;
        let uniq: HashSet<u32> = cue.cand_toks.iter().copied().collect();
        if uniq.len() < it.candidates.len() {
            collisions += 1;
            eprintln!("  [WARN] fact {i} ({} / {}) has candidate first-token collision: {:?} -> {:?}",
                it.label, it.answer, it.candidates, cue.cand_toks);
        }
        f_caches.push(FactCache { cue, refl1, refl2, para, note_para, label: it.label.clone() });
        sal_facts.push([scue, sr1, sr2, spara, snote]);
        if (i + 1) % 10 == 0 || i + 1 == items.len() {
            println!("  captured {}/{} facts ({:.1}s)", i + 1, items.len(), t0.elapsed().as_secs_f32());
        }
    }
    let mut ctrl_caches = Vec::with_capacity(ctrls.len());
    let mut sal_ctrls = Vec::with_capacity(ctrls.len());
    for (ci, (cp, pp, cands)) in ctrls.iter().enumerate() {
        let (c, sc) = capture_view(model, tok, cp, cands, mu_l41)?;
        let (p, spv) = capture_view(model, tok, pp, cands, mu_l41)?;
        let uniq: HashSet<u32> = c.cand_toks.iter().copied().collect();
        if uniq.len() < cands.len() {
            collisions += 1;
            eprintln!("  [WARN] ctrl {ci} ({}) has candidate first-token collision: {:?} -> {:?}",
                cands[0], cands, c.cand_toks);
        }
        ctrl_caches.push((c, p));
        sal_ctrls.push((sc, spv));
    }
    if collisions > 0 {
        eprintln!("  [WARN] total candidate first-token collisions: {collisions}");
    } else {
        println!("  [OK] Zero candidate first-token collisions across all facts and controls!");
    }

    let mut mu_h48 = vec![0.0f32; d];
    let mut mu_pool_h23 = vec![0.0f32; d];
    let mut mu_pool_h41 = vec![0.0f32; d];
    let mut mu_sal_h41 = vec![0.0f32; d];
    let mut mu_n = 0usize;
    let mut calib = Vec::with_capacity(CALIBRATION.len());
    for s in CALIBRATION {
        let (v, sv) = capture_view(model, tok, s, &[], mu_l41)?;
        for (m, &x) in mu_h48.iter_mut().zip(&v.h48) { *m += x; }
        for (m, &x) in mu_pool_h23.iter_mut().zip(&v.pool_h23) { *m += x; }
        for (m, &x) in mu_pool_h41.iter_mut().zip(&v.pool_h41) { *m += x; }
        for (m, &x) in mu_sal_h41.iter_mut().zip(&sv) { *m += x; }
        mu_n += 1;
        calib.push(v);
    }
    let mut distractors = Vec::with_capacity(DISTRACTORS.len().min(12));
    for s in DISTRACTORS.iter().take(12) {
        let (v, sv) = capture_view(model, tok, s, &[], mu_l41)?;
        for (m, &x) in mu_h48.iter_mut().zip(&v.h48) { *m += x; }
        for (m, &x) in mu_pool_h23.iter_mut().zip(&v.pool_h23) { *m += x; }
        for (m, &x) in mu_pool_h41.iter_mut().zip(&v.pool_h41) { *m += x; }
        for (m, &x) in mu_sal_h41.iter_mut().zip(&sv) { *m += x; }
        mu_n += 1;
        distractors.push(v);
    }
    let inv = 1.0 / mu_n.max(1) as f32;
    for m in &mut mu_h48 { *m *= inv; }
    for m in &mut mu_pool_h23 { *m *= inv; }
    for m in &mut mu_pool_h41 { *m *= inv; }
    for m in &mut mu_sal_h41 { *m *= inv; }

    let cache = Em9Cache {
        suite: suite.to_string(),
        d,
        facts: f_caches,
        ctrls: ctrl_caches,
        calib,
        distractors,
        mu_h48,
        mu_pool_h23,
        mu_pool_h41,
    };
    let sal = SalientSidecar { facts: sal_facts, ctrls: sal_ctrls, mu_sal_h41 };
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir cache: {e}"))?;
    }
    let f = File::create(cache_path).map_err(|e| format!("create cache: {e}"))?;
    bincode::serialize_into(BufWriter::new(f), &cache).map_err(|e| format!("serialize cache: {e}"))?;
    let sf = File::create(&sp).map_err(|e| format!("create sal sidecar: {e}"))?;
    bincode::serialize_into(BufWriter::new(sf), &sal).map_err(|e| format!("serialize sal sidecar: {e}"))?;
    println!("[EM-9:{suite}] Saved NVMe workspace cache + sal sidecar in {:.1}s", t0.elapsed().as_secs_f32());
    Ok((cache, Some(sal)))
}

#[inline]
fn softmax_inplace(logits: &mut [f32]) {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - mx).exp();
        s += *v;
    }
    let inv = 1.0 / s.max(1e-12);
    for v in logits.iter_mut() { *v *= inv; }
}

fn precompute_output_rows(model: &QuantizedInkling2Model, cache: &Em9Cache) -> HashMap<u32, Vec<f32>> {
    let mut ids = HashSet::new();
    for fc in &cache.facts {
        for v in [&fc.cue, &fc.refl1, &fc.refl2, &fc.para, &fc.note_para] {
            for &id in &v.sparse_ids { ids.insert(id); }
        }
    }
    for (c, p) in &cache.ctrls {
        for &id in &c.sparse_ids { ids.insert(id); }
        for &id in &p.sparse_ids { ids.insert(id); }
    }
    for v in cache.calib.iter().chain(cache.distractors.iter()) {
        for &id in &v.sparse_ids { ids.insert(id); }
    }
    let mut map = HashMap::with_capacity(ids.len());
    for id in ids {
        map.insert(id, model.output_row(id));
    }
    map
}

fn sparse_ce_kl_grad(
    bank: &WorkspaceLoraBank,
    view: &CachedView,
    out_rows: &HashMap<u32, Vec<f32>>,
    target_tok: Option<u32>,
    kl_weight: f32,
    cap: f32,
) -> (f32, f32, Vec<f32>, modgrad_lm_memory::workspace_lora::WorkspaceLoraCache) {
    let d = bank.d;
    let (delta, bcache) = bank.forward(&view.h41, &view.h48);
    let n = view.sparse_ids.len();
    let mut logits = Vec::with_capacity(n);
    let mut raw_logits = Vec::with_capacity(n);
    for (i, &tid) in view.sparse_ids.iter().enumerate() {
        let w = &out_rows[&tid];
        let dot_d: f32 = w.iter().zip(&delta).map(|(a, b)| a * b).sum();
        let base_c = (view.sparse_base_logits[i] / cap).clamp(-0.9999, 0.9999);
        let z = cap * base_c.atanh() + dot_d;
        raw_logits.push(z);
        logits.push(cap * (z / cap).tanh());
    }
    let mut probs = logits.clone();
    softmax_inplace(&mut probs);

    let mut base_probs = view.sparse_base_logits.clone();
    softmax_inplace(&mut base_probs);

    let mut d_logits = vec![0.0f32; n];
    let mut loss = 0.0f32;
    let mut kl = 0.0f32;
    for i in 0..n {
        let bp = base_probs[i];
        let p = probs[i].max(1e-12);
        kl += bp * (bp.max(1e-12).ln() - p.ln());
        d_logits[i] += kl_weight * (probs[i] - bp);
    }
    loss += kl_weight * kl;

    if let Some(tt) = target_tok {
        if let Some(ti) = view.sparse_ids.iter().position(|&id| id == tt) {
            loss -= probs[ti].max(1e-12).ln();
            for i in 0..n {
                d_logits[i] += probs[i] - if i == ti { 1.0 } else { 0.0 };
            }
        }
    }

    let mut d_delta = vec![0.0f32; d];
    for i in 0..n {
        let t = (raw_logits[i] / cap).tanh();
        let dz = d_logits[i] * (1.0 - t * t);
        if dz.abs() < 1e-10 { continue; }
        let w = &out_rows[&view.sparse_ids[i]];
        for j in 0..d { d_delta[j] += dz * w[j]; }
    }
    (loss, kl, d_delta, bcache)
}

fn eval_calib_kl_sparse(
    bank: &WorkspaceLoraBank,
    calib: &[CachedView],
    out_rows: &HashMap<u32, Vec<f32>>,
    cap: f32,
) -> f32 {
    let mut kl_sum = 0.0f32;
    for v in calib {
        let (_, kl, _, _) = sparse_ce_kl_grad(bank, v, out_rows, None, 1.0, cap);
        kl_sum += kl;
    }
    kl_sum / calib.len().max(1) as f32
}

/// Zero-dependency HTTP/1.1 POST to `modgrad-obs` (`/api/v1/runs/{run_id}/log`). Non-fatal on error.
fn obs_post(obs_url: &str, run_id: &str, body: &serde_json::Value) {
    let base = obs_url.trim_end_matches('/');
    let host_port = base
        .strip_prefix("http://")
        .unwrap_or(base)
        .split('/')
        .next()
        .unwrap_or("127.0.0.1:8790");
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    let payload = match serde_json::to_vec(body) {
        Ok(b) => b,
        Err(_) => return,
    };
    let Ok(addrs) = std::net::ToSocketAddrs::to_socket_addrs(&addr.as_str()) else { return };
    let Some(sock) = addrs.into_iter().next() else { return };
    let Ok(mut stream) = TcpStream::connect_timeout(&sock, Duration::from_millis(500)) else { return };
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1000)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let req = format!(
        "POST /api/v1/runs/{run_id}/log HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(req.as_bytes());
    let _ = stream.write_all(&payload);
    let _ = stream.flush();
}

/// Fast sparse-vocab daily snapshot `(early_c, early_p, mid_c, mid_p, rec_c, rec_p, ctrl_c, ctrl_p)` in %
/// for real-time 3D `cohort_acc` ridge streaming into `modgrad-obs`.
fn eval_daily_sparse(
    cache: &Em9Cache,
    sal: Option<&SalientSidecar>,
    proj: &JldSubspaceProjector,
    banks: &[WorkspaceLoraBank],
    out_rows: &HashMap<u32, Vec<f32>>,
    pool_route: bool,
    center_pool: bool,
    sal_w: f32,
    cap: f32,
    route_fn: &dyn Fn(&[f32]) -> Option<usize>,
) -> [f32; 8] {
    let score = |v: &CachedView, key: &[f32]| -> bool {
        let delta = route_fn(key).map(|bi| banks[bi].forward(&v.h41, &v.h48).0);
        let mut best_c = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        for (ci, &tid) in v.cand_toks.iter().enumerate() {
            let pos = v.sparse_ids.iter().position(|&id| id == tid);
            let base_l = pos.map(|p| v.sparse_base_logits[p]).unwrap_or(0.0);
            let z = if let (Some(dlt), Some(w)) = (delta.as_ref(), out_rows.get(&tid)) {
                let dot_d: f32 = w.iter().zip(dlt).map(|(a, b)| a * b).sum();
                let bc = (base_l / cap).clamp(-0.9999, 0.9999);
                cap * ((cap * bc.atanh() + dot_d) / cap).tanh()
            } else {
                base_l
            };
            if z > best_l { best_l = z; best_c = ci; }
        }
        best_c == 0
    };
    let nf = cache.facts.len();
    let third = (nf / 3).max(1);
    let mut acc = [0.0f32; 8];
    let mut cnt = [0.0f32; 4];
    for (i, fc) in cache.facts.iter().enumerate() {
        let sf = sal.map(|s| &s.facts[i]);
        let kc = make_routing_key(proj, cache, &fc.cue, sf.zip(sal).map(|(a, s)| (a[0].as_slice(), s.mu_sal_h41.as_slice())), pool_route, center_pool, sal_w);
        let kp = make_routing_key(proj, cache, &fc.para, sf.zip(sal).map(|(a, s)| (a[3].as_slice(), s.mu_sal_h41.as_slice())), pool_route, center_pool, sal_w);
        let b = if i < third { 0 } else if i < 2 * third { 1 } else { 2 };
        cnt[b] += 1.0;
        if score(&fc.cue, &kc) { acc[b * 2] += 1.0; }
        if score(&fc.para, &kp) { acc[b * 2 + 1] += 1.0; }
    }
    for (ci, (c, p)) in cache.ctrls.iter().enumerate() {
        let sc = sal.map(|s| &s.ctrls[ci]);
        let kc = make_routing_key(proj, cache, c, sc.zip(sal).map(|(a, s)| (a.0.as_slice(), s.mu_sal_h41.as_slice())), pool_route, center_pool, sal_w);
        let kp = make_routing_key(proj, cache, p, sc.zip(sal).map(|(a, s)| (a.1.as_slice(), s.mu_sal_h41.as_slice())), pool_route, center_pool, sal_w);
        cnt[3] += 1.0;
        if score(c, &kc) { acc[6] += 1.0; }
        if score(p, &kp) { acc[7] += 1.0; }
    }
    for b in 0..4 {
        let d = cnt[b].max(1.0);
        acc[b * 2] = (acc[b * 2] / d * 100.0 * 100.0).round() / 100.0;
        acc[b * 2 + 1] = (acc[b * 2 + 1] / d * 100.0 * 100.0).round() / 100.0;
    }
    acc
}

fn centered(h: &[f32], mu: &[f32]) -> Vec<f32> {
    h.iter().zip(mu).map(|(a, b)| a - b).collect()
}

fn normalize_l2(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-8 {
        let inv = 1.0 / n;
        for x in &mut v { *x *= inv; }
    }
    v
}

fn make_routing_key(
    proj: &JldSubspaceProjector,
    cache: &Em9Cache,
    v: &CachedView,
    sal_h41: Option<(&[f32], &[f32])>,
    pool_route: bool,
    center_pool: bool,
    sal_w: f32,
) -> Vec<f32> {
    if pool_route && center_pool {
        // Subtract calibration/distractor mean from pooled J-space descriptors so shared
        // question/domain templates cancel out cleanly (Ostrow et al. 2026 coherent modes).
        let mut key = Vec::new();
        let c23 = centered(&v.pool_h23, &cache.mu_pool_h23);
        let c41 = centered(&v.pool_h41, &cache.mu_pool_h41);
        let c48 = centered(&v.h48, &cache.mu_h48);
        if let Some(l23) = proj.layer(23) {
            let p = normalize_l2(l23.project_centered(&c23));
            for x in p { key.push(x * 0.7); }
        }
        if let Some(l41) = proj.layer(41) {
            let p = normalize_l2(l41.project_centered(&c41));
            for x in p { key.push(x * 1.0); }
            let p48 = normalize_l2(l41.project_centered(&c48));
            for x in p48 { key.push(x * 0.5); }
            if sal_w > 0.0 {
                if let Some((sv, mu_sv)) = sal_h41 {
                    let ps = normalize_l2(l41.project_centered(&centered(sv, mu_sv)));
                    for x in ps { key.push(x * sal_w); }
                }
            }
        }
        normalize_l2(key)
    } else if pool_route {
        let mut key = proj.routing_key(&v.pool_h23, &v.pool_h41, Some(&centered(&v.h48, &cache.mu_h48)));
        if sal_w > 0.0 {
            if let (Some(l41), Some((sv, mu_sv))) = (proj.layer(41), sal_h41) {
                let ps = normalize_l2(l41.project_centered(&centered(sv, mu_sv)));
                for x in ps { key.push(x * sal_w); }
                return normalize_l2(key);
            }
        }
        key
    } else {
        proj.routing_key(&v.h23, &v.h41, Some(&centered(&v.h48, &cache.mu_h48)))
    }
}

fn entropy_nats(logits: &[f32]) -> f32 {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_e = 0.0f64;
    let mut sum_e_z = 0.0f64;
    for &z in logits {
        let d = (z - mx) as f64;
        let e = d.exp();
        sum_e += e;
        sum_e_z += e * d;
    }
    (sum_e.max(1e-30).ln() - sum_e_z / sum_e.max(1e-30)).max(0.0) as f32
}

#[allow(clippy::too_many_arguments)]
fn eval_full_vocab(
    model: &QuantizedInkling2Model,
    cache: &Em9Cache,
    sal: Option<&SalientSidecar>,
    proj: &JldSubspaceProjector,
    banks: &[WorkspaceLoraBank],
    pool_route: bool,
    center_pool: bool,
    sal_w: f32,
    cos_override: f32,
    unc_floor: f32,
    unc_span: f32,
    route_fn: &dyn Fn(&[f32], Option<usize>) -> Option<(usize, f32)>,
) -> Result<(CohortScores, f32, f32, f32, f32, f32, f32), String> {
    let mut h_fact_sum = 0.0f32;
    let mut h_fact_n = 0usize;
    let mut h_ctrl_sum = 0.0f32;
    let mut h_ctrl_n = 0usize;
    let log_unc = unc_floor >= 0.0;

    let mut score_view = |v: &CachedView, key: &[f32], fact_idx: Option<usize>, ctrl_idx: Option<usize>, is_para: bool| -> Result<(bool, f32), String> {
        let logits = match route_fn(key, fact_idx) {
            Some((bi, cos_sim)) => {
                let alpha = if unc_floor >= 0.0 {
                    let base_logits = model.project_logits(&v.h48, false, true)?;
                    let a = uncertainty_gate(&base_logits, cos_sim, cos_override, unc_floor, unc_span);
                    if is_para {
                        let hb = entropy_nats(&base_logits);
                        if fact_idx.is_some() { h_fact_sum += hb; h_fact_n += 1; }
                        if let Some(ci) = ctrl_idx {
                            h_ctrl_sum += hb; h_ctrl_n += 1;
                            if log_unc {
                                println!("    [UncGate] CTRL[{ci}] -> bank {bi} cos={cos_sim:.4} base_H={hb:.3} alpha={a:.3}");
                            }
                        }
                    }
                    if a <= 0.0 {
                        let best_c = (0..v.cand_toks.len())
                            .max_by(|&a, &b| base_logits[v.cand_toks[a] as usize].total_cmp(&base_logits[v.cand_toks[b] as usize]))
                            .unwrap_or(0);
                        let mx = base_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let lse = mx + base_logits.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
                        return Ok((best_c == 0, lse - base_logits[v.cand_toks[0] as usize]));
                    }
                    a
                } else {
                    1.0
                };
                let (delta, _) = banks[bi].forward(&v.h41, &v.h48);
                let h_eff: Vec<f32> = v.h48.iter().zip(&delta).map(|(a, b)| a + alpha * b).collect();
                model.project_logits(&h_eff, false, true)?
            }
            None => model.project_logits(&v.h48, false, true)?,
        };
        let best_c = (0..v.cand_toks.len())
            .max_by(|&a, &b| logits[v.cand_toks[a] as usize].total_cmp(&logits[v.cand_toks[b] as usize]))
            .unwrap_or(0);
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + logits.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
        let nll = lse - logits[v.cand_toks[0] as usize];
        Ok((best_c == 0, nll))
    };

    let nf_u = cache.facts.len();
    let third = (nf_u / 3).max(1);
    let mut c_early = 0usize;
    let mut c_mid = 0usize;
    let mut c_rec = 0usize;
    let mut cs = CohortScores::default();
    let mut nll_para = 0.0f32;
    let mut nll_note = 0.0f32;
    let mut note_ok = 0usize;

    for (i, fc) in cache.facts.iter().enumerate() {
        let sal_f = sal.map(|s| (&s.facts[i], s.mu_sal_h41.as_slice()));
        let kc = make_routing_key(proj, cache, &fc.cue, sal_f.map(|(a, m)| (a[0].as_slice(), m)), pool_route, center_pool, sal_w);
        let kp = make_routing_key(proj, cache, &fc.para, sal_f.map(|(a, m)| (a[3].as_slice(), m)), pool_route, center_pool, sal_w);
        let kn = make_routing_key(proj, cache, &fc.note_para, sal_f.map(|(a, m)| (a[4].as_slice(), m)), pool_route, center_pool, sal_w);
        let (c_ok, _) = score_view(&fc.cue, &kc, Some(i), None, false)?;
        let (p_ok, p_nll) = score_view(&fc.para, &kp, Some(i), None, true)?;
        let (n_ok, nt_nll) = score_view(&fc.note_para, &kn, Some(i), None, false)?;
        nll_para += p_nll;
        nll_note += nt_nll;
        if n_ok { note_ok += 1; }
        if i < third {
            c_early += 1;
            if c_ok { cs.early_cue += 1.0; }
            if p_ok { cs.early_para += 1.0; }
        } else if i < 2 * third {
            c_mid += 1;
            if c_ok { cs.mid_cue += 1.0; }
            if p_ok { cs.mid_para += 1.0; }
        } else {
            c_rec += 1;
            if c_ok { cs.rec_cue += 1.0; }
            if p_ok { cs.rec_para += 1.0; }
        }
        if c_ok { cs.all_cue += 1.0; }
        if p_ok { cs.all_para += 1.0; }
    }
    let nf = nf_u as f32;
    cs.early_cue /= c_early.max(1) as f32;
    cs.early_para /= c_early.max(1) as f32;
    cs.mid_cue /= c_mid.max(1) as f32;
    cs.mid_para /= c_mid.max(1) as f32;
    cs.rec_cue /= c_rec.max(1) as f32;
    cs.rec_para /= c_rec.max(1) as f32;
    cs.all_cue /= nf;
    cs.all_para /= nf;

    let mut ctrl_c = 0usize;
    let mut ctrl_p = 0usize;
    for (ci, (c, p)) in cache.ctrls.iter().enumerate() {
        let sal_c = sal.map(|s| (&s.ctrls[ci], s.mu_sal_h41.as_slice()));
        let kc = make_routing_key(proj, cache, c, sal_c.map(|((sc, _), m)| (sc.as_slice(), m)), pool_route, center_pool, sal_w);
        let kp = make_routing_key(proj, cache, p, sal_c.map(|((_, sp), m)| (sp.as_slice(), m)), pool_route, center_pool, sal_w);
        if score_view(c, &kc, None, Some(ci), false)?.0 { ctrl_c += 1; }
        if score_view(p, &kp, None, Some(ci), true)?.0 { ctrl_p += 1; }
    }
    if log_unc && (h_fact_n > 0 || h_ctrl_n > 0) {
        let mf = if h_fact_n > 0 { h_fact_sum / h_fact_n as f32 } else { 0.0 };
        let mc = if h_ctrl_n > 0 { h_ctrl_sum / h_ctrl_n as f32 } else { 0.0 };
        println!("  [Diag base_H] routed fact_para={mf:.3} (n={h_fact_n}) vs routed ctrl_para={mc:.3} (n={h_ctrl_n})");
    }
    let nc = cache.ctrls.len() as f32;
    let mut kl_calib = 0.0f32;
    for v in &cache.calib {
        let k = make_routing_key(proj, cache, v, None, pool_route, center_pool, 0.0);
        if let Some((bi, cos_sim)) = route_fn(&k, None) {
            let l_bs = model.project_logits(&v.h48, false, true)?;
            let alpha = uncertainty_gate(&l_bs, cos_sim, cos_override, unc_floor, unc_span);
            if alpha <= 0.0 { continue; }
            let (delta, _) = banks[bi].forward(&v.h41, &v.h48);
            let h_eff: Vec<f32> = v.h48.iter().zip(&delta).map(|(a, b)| a + alpha * b).collect();
            let l_ad = model.project_logits(&h_eff, false, true)?;
            let mx_b = l_bs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse_b = mx_b + l_bs.iter().map(|&x| (x - mx_b).exp()).sum::<f32>().ln();
            let mx_a = l_ad.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse_a = mx_a + l_ad.iter().map(|&x| (x - mx_a).exp()).sum::<f32>().ln();
            let mut kl = 0.0f32;
            for j in 0..l_bs.len() {
                let lp_b = l_bs[j] - lse_b;
                let lp_a = l_ad[j] - lse_a;
                kl += lp_b.exp() * (lp_b - lp_a);
            }
            kl_calib += kl;
        }
    }
    kl_calib /= cache.calib.len().max(1) as f32;
    Ok((
        cs,
        ctrl_c as f32 / nc,
        ctrl_p as f32 / nc,
        note_ok as f32 / nf,
        nll_para / nf,
        nll_note / nf,
        kl_calib,
    ))
}

fn main() -> Result<(), String> {
    let suite = env_str("EM9_SUITE", "synthetic");
    let (items, ctrls) = match suite.as_str() {
        "synthetic" => make_synthetic_suite(),
        "science2026" => make_science2026_suite(),
        other => return Err(format!("unknown EM9_SUITE={other:?}; expected synthetic|science2026")),
    };
    let facts_per_day = items.len() / TOTAL_DAYS;
    let default_cap = if suite == "science2026" { 6 } else { 12 };

    let gguf_path = env_str("EM9_GGUF", "/steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf");
    let jld_path = env_str("EM9_JLD", "/steam/llm/inkling-2-mini/jld_workspace_k64.bin");
    let cache_default = format!("/steam/rotko/nvme_cache/em9_inkling2/cache_{suite}_v3.bin");
    let cache_path = PathBuf::from(env_str("EM9_CACHE", &cache_default));
    let json_default = format!("/steam/rotko/nvme_cache/em9_inkling2/metrics_{suite}.json");
    let json_path = PathBuf::from(env_str("EM9_JSON_OUT", &json_default));

    let rank = env_usize("EM9_RANK", RANK);
    let obs_url = env_str("EM9_OBS_URL", "");
    let obs_prefix = if suite == "synthetic" { "em9".to_string() } else { format!("em9_{suite}") };
    let steps_per_day = env_usize("EM9_STEPS", 40);
    let lr = env_f32("EM9_LR", 1.8e-2);
    let kl_base = env_f32("EM9_KL", 0.35);
    let cos_thresh = env_f32("EM9_COS_THRESH", 0.72);
    let bank_fact_cap = env_usize("EM9_BANK_CAP", default_cap);
    let pool_route = env_bool("EM9_POOL_ROUTE", true);
    let center_pool = env_bool("EM9_CENTER_POOL", true);
    let sal_w = env_f32("EM9_SAL_W", 0.0);
    let unc_floor = env_f32("EM9_UNC_FLOOR", 0.6);
    let unc_span = env_f32("EM9_UNC_SPAN", 1.2);
    let cos_override = env_f32("EM9_COS_OVERRIDE", 0.95);

    let mut model = QuantizedInkling2Model::open(&gguf_path)?;
    let tok = LlamaBpeTokenizer::from_gguf(&model.gguf)?;
    let vram = model.enable_gpu()?;
    let proj = JldSubspaceProjector::load(&jld_path)?;
    let cap = model.cfg.final_logit_softcapping;
    let mu_l41: Vec<f32> = proj
        .layer(41)
        .map(|l| l.mu_x.clone())
        .unwrap_or_else(|| vec![0.0f32; model.cfg.hidden_size]);
    println!(
        "[EM-9:{suite}] GPU ready ({:.2} GiB VRAM) | facts={} ({}/day) ctrls={} | rank={rank} pool_route={pool_route} center_pool={center_pool} sal_w={sal_w} unc=({unc_floor},{unc_span},{cos_override}) | steps={steps_per_day} lr={lr} kl={kl_base} cos_thresh={cos_thresh} bank_cap={bank_fact_cap} obs={}",
        vram as f64 / (1024.0 * 1024.0 * 1024.0),
        items.len(), facts_per_day, ctrls.len(),
        if obs_url.is_empty() { "off" } else { obs_url.as_str() }
    );

    let (cache, sal) = load_or_build_cache(&model, &tok, &suite, &items, &ctrls, &cache_path, &mu_l41)?;
    let out_rows = precompute_output_rows(&model, &cache);
    println!("[EM-9:{suite}] Precomputed {} unique LM-head rows for sparse sleep gradients", out_rows.len());

    let mk_key = |v: &CachedView, sv: Option<&[f32]>| {
        let sal_pair = match (sv, sal.as_ref()) {
            (Some(s), Some(sc)) => Some((s, sc.mu_sal_h41.as_slice())),
            _ => None,
        };
        make_routing_key(&proj, &cache, v, sal_pair, pool_route, center_pool, sal_w)
    };

    // ─── Arm 1: NO-SLEEP (Frozen base Inkling-2-Mini) ────────────────────────
    let (no_cs, no_cc, no_cp, no_note_acc, no_p_nll, no_n_nll, _) =
        eval_full_vocab(&model, &cache, sal.as_ref(), &proj, &[], pool_route, center_pool, sal_w, cos_override, -1.0, unc_span, &|_, _| None)?;
    println!(
        "\n=> [NO-SLEEP] Early={:.1}/{:.1}% Mid={:.1}/{:.1}% Rec={:.1}/{:.1}% All={:.1}/{:.1}% CTRL={:.1}/{:.1}% NotePara={:.1}% pNLL={:.4} nNLL={:.4}",
        no_cs.early_cue * 100.0, no_cs.early_para * 100.0,
        no_cs.mid_cue * 100.0, no_cs.mid_para * 100.0,
        no_cs.rec_cue * 100.0, no_cs.rec_para * 100.0,
        no_cs.all_cue * 100.0, no_cs.all_para * 100.0,
        no_cc * 100.0, no_cp * 100.0,
        no_note_acc * 100.0, no_p_nll, no_n_nll
    );
    let no_summary = ArmSummary {
        name: "NO-SLEEP".into(),
        banks: 0,
        cohorts: no_cs,
        ctrl_cue_acc: no_cc,
        ctrl_para_acc: no_cp,
        ctrl_cue_delta_pp: 0.0,
        ctrl_para_delta_pp: 0.0,
        note_para_acc: no_note_acc,
        para_nll: no_p_nll,
        note_nll: no_n_nll,
        delta_para_nll: 0.0,
        delta_note_nll: 0.0,
        full_kl: 0.0,
    };
    if !obs_url.is_empty() {
        let coh = [no_cs.early_cue * 100.0, no_cs.early_para * 100.0, no_cs.mid_cue * 100.0, no_cs.mid_para * 100.0, no_cs.rec_cue * 100.0, no_cs.rec_para * 100.0, no_cc * 100.0, no_cp * 100.0];
        obs_post(&obs_url, &format!("{obs_prefix}/no_sleep"), &serde_json::json!({
            "config": {"model": "Inkling-2-Mini", "suite": suite, "arm": "NO-SLEEP", "rank": rank},
            "rows": [{"step": 0, "all_cue": no_cs.all_cue * 100.0, "all_para": no_cs.all_para * 100.0, "early_cue": coh[0], "early_para": coh[1], "mid_cue": coh[2], "mid_para": coh[3], "rec_cue": coh[4], "rec_para": coh[5], "ctrl_cue_delta_pp": 0.0, "ctrl_para_delta_pp": 0.0, "note_para_acc": no_note_acc * 100.0, "delta_para_nll": 0.0, "delta_note_nll": 0.0, "full_kl": 0.0, "cohort_acc": {"tensor": {"shape": [8], "data": coh}}}]
        }));
    }

    // ─── Arm 2: NAIVE-SINGLE-LORA ────────────────────────────────────────────
    let mut rng_n = SimpleRng::new(0xE9_0002);
    let mut naive_bank = WorkspaceLoraBank::new(cache.d, rank, 0xE9_B001);
    let key_dim = mk_key(&cache.facts[0].cue, sal.as_ref().map(|s| s.facts[0][0].as_slice())).len();
    let enc = EncoderId { model: "inkling2".into(), layer: 41, precision: Precision::F32, version: 1 };
    let mut store_n = EpisodeStore::new(StoreConfig::new(EP_CAP, enc.clone(), key_dim, enc.clone(), 1));
    let mut ep_map_n: HashMap<EpisodeId, usize> = HashMap::new();
    let mut naive_days = Vec::with_capacity(TOTAL_DAYS);

    for day in 0..TOTAL_DAYS {
        for fi in (day * facts_per_day)..((day + 1) * facts_per_day) {
            let k = mk_key(&cache.facts[fi].cue, sal.as_ref().map(|s| s.facts[fi][0].as_slice()));
            if let Ok(eid) = store_n.store(
                Facet { enc: enc.clone(), v: k },
                Facet { enc: enc.clone(), v: vec![fi as f32] },
                EpAffect { valence: 0.0, arousal: 0.5, confidence: 0.8 },
            ) {
                ep_map_n.insert(eid, fi);
            }
        }
        let live: Vec<usize> = ep_map_n.iter().filter(|(eid, _)| store_n.get(**eid).is_some()).map(|(_, &fi)| fi).collect();
        for _ in 0..(steps_per_day / 2).max(12) {
            let mut ga = vec![0.0f32; naive_bank.a.len()];
            let mut gb = vec![0.0f32; naive_bank.b.len()];
            let mut ggw = vec![0.0f32; naive_bank.gate_w.len()];
            let mut ggb = 0.0f32;
            let bsz = 6usize;
            for _ in 0..bsz {
                let fi = live[rng_n.below(live.len())];
                let fc = &cache.facts[fi];
                let (_, _, dd, bc) = sparse_ce_kl_grad(&naive_bank, &fc.cue, &out_rows, Some(fc.cue.cand_toks[0]), 0.0, cap);
                naive_bank.backward(&bc, &dd, &mut ga, &mut gb, &mut ggw, &mut ggb);
            }
            let inv = 1.0 / bsz as f32;
            for x in ga.iter_mut().chain(gb.iter_mut()).chain(ggw.iter_mut()) { *x *= inv; }
            naive_bank.adamw_step(&ga, &gb, &ggw, ggb * inv, lr, 1e-4, 2.0);
        }
        let kl = eval_calib_kl_sparse(&naive_bank, &cache.calib, &out_rows, cap);
        let bn = naive_bank.b_fro_norm();
        naive_days.push(DayMetricNaive { day: day + 1, calib_kl: kl, b_norm: bn, live: live.len() });
        if !obs_url.is_empty() {
            let coh = eval_daily_sparse(&cache, sal.as_ref(), &proj, std::slice::from_ref(&naive_bank), &out_rows, pool_route, center_pool, sal_w, cap, &|_| Some(0));
            let mut body = serde_json::json!({
                "rows": [{"step": day + 1, "calib_kl": kl, "b_norm": bn, "live": live.len(), "early_cue": coh[0], "early_para": coh[1], "mid_cue": coh[2], "mid_para": coh[3], "rec_cue": coh[4], "rec_para": coh[5], "all_cue": (coh[0] + coh[2] + coh[4]) / 3.0, "all_para": (coh[1] + coh[3] + coh[5]) / 3.0, "cohort_acc": {"tensor": {"shape": [8], "data": coh}}}]
            });
            if day == 0 {
                body["config"] = serde_json::json!({"model": "Inkling-2-Mini", "suite": suite, "arm": "NAIVE-SINGLE-LORA", "rank": rank, "steps_per_day": steps_per_day, "lr": lr});
            }
            obs_post(&obs_url, &format!("{obs_prefix}/naive_single_lora"), &body);
        }
        if (day + 1) % 5 == 0 || day == 0 || day + 1 == TOTAL_DAYS {
            println!("  [NAIVE-SINGLE-LORA] day={:2}/{TOTAL_DAYS} live={:2} calib_KL={kl:.4} b_norm={bn:.3}", day + 1, live.len());
        }
    }
    drop(store_n);
    let (nv_cs, nv_cc, nv_cp, nv_note_acc, nv_p_nll, nv_n_nll, nv_kl) =
        eval_full_vocab(&model, &cache, sal.as_ref(), &proj, &[naive_bank], pool_route, center_pool, sal_w, cos_override, -1.0, unc_span, &|_, _| Some((0, 1.0)))?;
    println!(
        "=> [POST NAIVE-SINGLE-LORA, STORE DELETED] Early={:.1}/{:.1}% Mid={:.1}/{:.1}% Rec={:.1}/{:.1}% All={:.1}/{:.1}% CTRL={:+.1}/{:+.1} pp NotePara={:.1}% ΔpNLL={:+.4} ΔnNLL={:+.4} KL={:.4}",
        nv_cs.early_cue * 100.0, nv_cs.early_para * 100.0,
        nv_cs.mid_cue * 100.0, nv_cs.mid_para * 100.0,
        nv_cs.rec_cue * 100.0, nv_cs.rec_para * 100.0,
        nv_cs.all_cue * 100.0, nv_cs.all_para * 100.0,
        (nv_cc - no_cc) * 100.0, (nv_cp - no_cp) * 100.0,
        nv_note_acc * 100.0, nv_p_nll - no_p_nll, nv_n_nll - no_n_nll, nv_kl
    );
    let naive_summary = ArmSummary {
        name: "NAIVE-SINGLE-LORA".into(),
        banks: 1,
        cohorts: nv_cs,
        ctrl_cue_acc: nv_cc,
        ctrl_para_acc: nv_cp,
        ctrl_cue_delta_pp: (nv_cc - no_cc) * 100.0,
        ctrl_para_delta_pp: (nv_cp - no_cp) * 100.0,
        note_para_acc: nv_note_acc,
        para_nll: nv_p_nll,
        note_nll: nv_n_nll,
        delta_para_nll: nv_p_nll - no_p_nll,
        delta_note_nll: nv_n_nll - no_n_nll,
        full_kl: nv_kl,
    };

    // ─── Arm 3: ROUTED-JSPACE-REFLECTION-LORA ────────────────────────────────
    if !obs_url.is_empty() {
        let coh = [nv_cs.early_cue * 100.0, nv_cs.early_para * 100.0, nv_cs.mid_cue * 100.0, nv_cs.mid_para * 100.0, nv_cs.rec_cue * 100.0, nv_cs.rec_para * 100.0, nv_cc * 100.0, nv_cp * 100.0];
        obs_post(&obs_url, &format!("{obs_prefix}/naive_single_lora"), &serde_json::json!({
            "rows": [{"step": TOTAL_DAYS + 1, "all_cue": nv_cs.all_cue * 100.0, "all_para": nv_cs.all_para * 100.0, "early_cue": coh[0], "early_para": coh[1], "mid_cue": coh[2], "mid_para": coh[3], "rec_cue": coh[4], "rec_para": coh[5], "ctrl_cue_delta_pp": (nv_cc - no_cc) * 100.0, "ctrl_para_delta_pp": (nv_cp - no_cp) * 100.0, "note_para_acc": nv_note_acc * 100.0, "delta_para_nll": nv_p_nll - no_p_nll, "delta_note_nll": nv_n_nll - no_n_nll, "full_kl": nv_kl, "cohort_acc": {"tensor": {"shape": [8], "data": coh}}}]
        }));
    }
    let mut rng_r = SimpleRng::new(0xE9_0003);
    let mut mem = RoutedPlasticMemory::new(cache.d, rank, cos_thresh, bank_fact_cap, 16);
    let mut bank_duals: Vec<modgrad_ctm::bio::sleep_policy::DualShadowPrice> = Vec::new();
    let mut bank_facts: Vec<Vec<usize>> = Vec::new();
    let mut fact_to_bank: Vec<usize> = vec![0; cache.facts.len()];
    let mut store_r = EpisodeStore::new(StoreConfig::new(EP_CAP, enc.clone(), key_dim, enc.clone(), 1));
    let mut ep_map_r: HashMap<EpisodeId, usize> = HashMap::new();
    let mut routed_days = Vec::with_capacity(TOTAL_DAYS);

    for day in 0..TOTAL_DAYS {
        let mut active_banks: HashSet<usize> = HashSet::new();
        for fi in (day * facts_per_day)..((day + 1) * facts_per_day) {
            let fc = &cache.facts[fi];
            let k_cue = mk_key(&fc.cue, sal.as_ref().map(|s| s.facts[fi][0].as_slice()));
            let k_r1 = mk_key(&fc.refl1, sal.as_ref().map(|s| s.facts[fi][1].as_slice()));
            let k_r2 = mk_key(&fc.refl2, sal.as_ref().map(|s| s.facts[fi][2].as_slice()));
            let (bi, spawned) = mem.assign_or_spawn(k_cue.clone());
            if spawned {
                bank_facts.push(Vec::new());
                bank_duals.push(modgrad_ctm::bio::sleep_policy::DualShadowPrice::default());
            }
            mem.banks[bi].add_prototype(k_cue.clone());
            mem.banks[bi].add_prototype(k_r1);
            mem.banks[bi].add_prototype(k_r2);
            mem.banks[bi].fact_count += 1;
            bank_facts[bi].push(fi);
            fact_to_bank[fi] = bi;
            active_banks.insert(bi);
            if let Ok(eid) = store_r.store(
                Facet { enc: enc.clone(), v: k_cue },
                Facet { enc: enc.clone(), v: vec![fi as f32] },
                EpAffect { valence: 0.2, arousal: 0.6, confidence: 0.85 },
            ) {
                ep_map_r.insert(eid, fi);
            }
        }
        let mut max_kl = 0.0f32;
        let mut max_lam = 0.0f32;
        let mut min_lr_eff = lr;
        for &bi in &active_banks {
            let bf = &bank_facts[bi];
            if bf.is_empty() { continue; }
            let kl_w = bank_duals[bi].replay_weight(kl_base);
            let lr_eff = lr * bank_duals[bi].lr_damp();
            min_lr_eff = min_lr_eff.min(lr_eff);
            let other_facts: Vec<usize> = bank_facts
                .iter()
                .enumerate()
                .filter(|(bj, _)| *bj != bi)
                .flat_map(|(_, v)| v.iter().copied())
                .collect();
            let bank = &mut mem.banks[bi];
            for step in 0..steps_per_day {
                let mut ga = vec![0.0f32; bank.a.len()];
                let mut gb = vec![0.0f32; bank.b.len()];
                let mut ggw = vec![0.0f32; bank.gate_w.len()];
                let mut ggb = 0.0f32;
                let n_pos = bf.len().min(8);
                for j in 0..n_pos {
                    let fi = if j < 3 && step % 2 == 0 {
                        bf[bf.len() - 1 - (j % bf.len())]
                    } else {
                        bf[rng_r.below(bf.len())]
                    };
                    let fc = &cache.facts[fi];
                    let view = match (step + j) % 3 {
                        0 => &fc.cue,
                        1 => &fc.refl1,
                        _ => &fc.refl2,
                    };
                    let (_, _, dd, bc) = sparse_ce_kl_grad(bank, view, &out_rows, Some(fc.cue.cand_toks[0]), kl_w * 0.25, cap);
                    bank.backward(&bc, &dd, &mut ga, &mut gb, &mut ggw, &mut ggb);
                }
                let n_anc = 4usize;
                for a in 0..n_anc {
                    let v = if a % 2 == 0 {
                        &cache.calib[rng_r.below(cache.calib.len())]
                    } else {
                        &cache.distractors[rng_r.below(cache.distractors.len())]
                    };
                    let (_, _, dd, bc) = sparse_ce_kl_grad(bank, v, &out_rows, None, kl_w, cap);
                    bank.backward(&bc, &dd, &mut ga, &mut gb, &mut ggw, &mut ggb);
                }
                let n_xbank = if other_facts.is_empty() { 0usize } else { 2usize };
                for xb in 0..n_xbank {
                    let ofi = other_facts[rng_r.below(other_facts.len())];
                    let ofc = &cache.facts[ofi];
                    let ov = match (step + xb) % 3 {
                        0 => &ofc.cue,
                        1 => &ofc.refl1,
                        _ => &ofc.refl2,
                    };
                    let (_, _, dd, bc) = sparse_ce_kl_grad(bank, ov, &out_rows, None, kl_w, cap);
                    bank.backward(&bc, &dd, &mut ga, &mut gb, &mut ggw, &mut ggb);
                }
                let inv = 1.0 / (n_pos + n_anc + n_xbank) as f32;
                for x in ga.iter_mut().chain(gb.iter_mut().chain(ggw.iter_mut())) { *x *= inv; }
                let frac = step as f32 / steps_per_day.max(1) as f32;
                let cos_lr = lr_eff * (0.25 + 0.75 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                bank.adamw_step(&ga, &gb, &ggw, ggb * inv, cos_lr, 1e-4, 2.5);
            }
            let mut kl = eval_calib_kl_sparse(bank, &cache.calib, &out_rows, cap);
            if !other_facts.is_empty() {
                let n_chk = other_facts.len().min(4);
                let mut xkl = 0.0f32;
                for _ in 0..n_chk {
                    let ofi = other_facts[rng_r.below(other_facts.len())];
                    let (_, k, _, _) = sparse_ce_kl_grad(bank, &cache.facts[ofi].cue, &out_rows, None, 1.0, cap);
                    xkl += k;
                }
                kl = kl.max(xkl / n_chk as f32);
            }
            let lam_b = bank_duals[bi].update(kl, 0.08);
            max_kl = max_kl.max(kl);
            max_lam = max_lam.max(lam_b);
        }
        let lam = max_lam;
        let lr_eff = min_lr_eff;
        let avg_bn: f32 = mem.banks.iter().map(|b| b.b_fro_norm()).sum::<f32>() / mem.banks.len().max(1) as f32;
        routed_days.push(DayMetricRouted { day: day + 1, max_kl, lam, banks: mem.banks.len(), lr: lr_eff });
        if !obs_url.is_empty() {
            let coh = eval_daily_sparse(&cache, sal.as_ref(), &proj, &mem.banks, &out_rows, pool_route, center_pool, sal_w, cap, &|k| mem.route(k).map(|(b, _)| b));
            let mut body = serde_json::json!({
                "rows": [{"step": day + 1, "max_kl": max_kl, "lambda": lam, "banks": mem.banks.len(), "lr": lr_eff, "avg_b": avg_bn, "early_cue": coh[0], "early_para": coh[1], "mid_cue": coh[2], "mid_para": coh[3], "rec_cue": coh[4], "rec_para": coh[5], "all_cue": (coh[0] + coh[2] + coh[4]) / 3.0, "all_para": (coh[1] + coh[3] + coh[5]) / 3.0, "cohort_acc": {"tensor": {"shape": [8], "data": coh}}}]
            });
            if day == 0 {
                body["config"] = serde_json::json!({"model": "Inkling-2-Mini", "suite": suite, "arm": "ROUTED-JSPACE-REFLECTION-LORA", "rank": rank, "steps_per_day": steps_per_day, "lr": lr, "kl_base": kl_base, "cos_thresh": cos_thresh, "bank_cap": bank_fact_cap});
            }
            obs_post(&obs_url, &format!("{obs_prefix}/routed_jspace_lora"), &body);
        }
        if (day + 1) % 5 == 0 || day == 0 || day + 1 == TOTAL_DAYS {
            println!("  [ROUTED-JSPACE-REFLECTION-LORA] day={:2}/{TOTAL_DAYS} banks={:2} max_KL={max_kl:.4} lam={lam:.2} lr={lr_eff:.4} avg_b={avg_bn:.2}",
                day + 1, mem.banks.len());
        }
    }
    drop(store_r);

    // Blind J-Space router metrics
    let mut cue_hit = 0usize;
    let mut para_hit = 0usize;
    let mut note_hit = 0usize;
    let mut ctrl_abstain_c = 0usize;
    let mut ctrl_abstain_p = 0usize;
    let mut fact_para_cos = 0.0f32;
    let mut ctrl_para_cos = 0.0f32;
    for (i, fc) in cache.facts.iter().enumerate() {
        let tgt = fact_to_bank[i];
        let sf = sal.as_ref().map(|s| &s.facts[i]);
        if mem.route(&mk_key(&fc.cue, sf.map(|a| a[0].as_slice()))).map(|(b, _)| b) == Some(tgt) { cue_hit += 1; }
        let kp = mk_key(&fc.para, sf.map(|a| a[3].as_slice()));
        if let Some((b, sc)) = mem.route(&kp) {
            if b == tgt { para_hit += 1; }
            fact_para_cos += sc;
        } else {
            let best_sc = mem.banks.iter().map(|bk| bk.match_score(&kp)).fold(-1.0f32, f32::max);
            fact_para_cos += best_sc;
        }
        if mem.route(&mk_key(&fc.note_para, sf.map(|a| a[4].as_slice()))).map(|(b, _)| b) == Some(tgt) { note_hit += 1; }
    }
    let mut leaked_ctrl_p = Vec::new();
    for (ci, (c, p)) in cache.ctrls.iter().enumerate() {
        let sc_ref = sal.as_ref().map(|s| &s.ctrls[ci]);
        if mem.route(&mk_key(c, sc_ref.map(|x| x.0.as_slice()))).is_none() { ctrl_abstain_c += 1; }
        let kp = mk_key(p, sc_ref.map(|x| x.1.as_slice()));
        if let Some((b, sc)) = mem.route(&kp) {
            leaked_ctrl_p.push((ci, b, sc));
        } else {
            ctrl_abstain_p += 1;
        }
        let best_sc = mem.banks.iter().map(|bk| bk.match_score(&kp)).fold(-1.0f32, f32::max);
        ctrl_para_cos += best_sc;
    }
    if !leaked_ctrl_p.is_empty() && leaked_ctrl_p.len() <= 6 {
        println!("  [Diag leaked CTRL para] {:?}", leaked_ctrl_p);
    }
    let nf = cache.facts.len() as f32;
    let nc = cache.ctrls.len() as f32;
    let r_cue = cue_hit as f32 / nf;
    let r_para = para_hit as f32 / nf;
    let r_note = note_hit as f32 / nf;
    let r_ab_c = ctrl_abstain_c as f32 / nc;
    let r_ab_p = ctrl_abstain_p as f32 / nc;
    let m_cos_f = fact_para_cos / nf;
    let m_cos_c = ctrl_para_cos / nc;
    // Also print direct cue-vs-para cosine diagnostics across raw taps & keys (read-only).
    let raw_cos = |a: &[f32], b: &[f32]| -> f32 {
        let mut ab = 0.0f32; let mut aa = 0.0f32; let mut bb = 0.0f32;
        for (x, y) in a.iter().zip(b) { ab += x * y; aa += x * x; bb += y * y; }
        ab / (aa * bb).sqrt().max(1e-8)
    };
    let (mut dc_ph23, mut dc_ph41, mut dc_lh41, mut dc_lh48, mut dc_sal, mut dc_key) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (i, fc) in cache.facts.iter().enumerate() {
        let sf = sal.as_ref().map(|s| &s.facts[i]);
        dc_ph23 += raw_cos(&fc.cue.pool_h23, &fc.para.pool_h23);
        dc_ph41 += raw_cos(&fc.cue.pool_h41, &fc.para.pool_h41);
        dc_lh41 += raw_cos(&fc.cue.h41, &fc.para.h41);
        dc_lh48 += raw_cos(&centered(&fc.cue.h48, &cache.mu_h48), &centered(&fc.para.h48, &cache.mu_h48));
        if let (Some(a), Some(sc)) = (sf, sal.as_ref()) {
            dc_sal += raw_cos(&centered(&a[0], &sc.mu_sal_h41), &centered(&a[3], &sc.mu_sal_h41));
        }
        dc_key += raw_cos(&mk_key(&fc.cue, sf.map(|a| a[0].as_slice())), &mk_key(&fc.para, sf.map(|a| a[3].as_slice())));
    }
    println!(
        "  [Diag cue<->para cos] pool_h23={:.3} pool_h41={:.3} sal_h41={:.3} last_h41={:.3} c_h48={:.3} key={:.3}",
        dc_ph23 / nf, dc_ph41 / nf, dc_sal / nf, dc_lh41 / nf, dc_lh48 / nf, dc_key / nf
    );
    println!(
        "\n[Blind J-Space Router] banks={} | cue={:.1}% para={:.1}% note_para={:.1}% | CTRL abstain={:.1}/{:.1}% | mean_cos fact_para={:.3} vs ctrl_para={:.3}",
        mem.banks.len(), r_cue * 100.0, r_para * 100.0, r_note * 100.0, r_ab_c * 100.0, r_ab_p * 100.0, m_cos_f, m_cos_c,
    );

    let (rt_cs, rt_cc, rt_cp, rt_note_acc, rt_p_nll, rt_n_nll, rt_kl) =
        eval_full_vocab(&model, &cache, sal.as_ref(), &proj, &mem.banks, pool_route, center_pool, sal_w, cos_override, unc_floor, unc_span, &|key, _| mem.route(key))?;
    println!(
        "=> [POST ROUTED-JSPACE-REFLECTION-LORA, STORE DELETED] Early={:.1}/{:.1}% Mid={:.1}/{:.1}% Rec={:.1}/{:.1}% All={:.1}/{:.1}% CTRL={:+.1}/{:+.1} pp NotePara={:.1}% ΔpNLL={:+.4} ΔnNLL={:+.4} KL={:.4}",
        rt_cs.early_cue * 100.0, rt_cs.early_para * 100.0,
        rt_cs.mid_cue * 100.0, rt_cs.mid_para * 100.0,
        rt_cs.rec_cue * 100.0, rt_cs.rec_para * 100.0,
        rt_cs.all_cue * 100.0, rt_cs.all_para * 100.0,
        (rt_cc - no_cc) * 100.0, (rt_cp - no_cp) * 100.0,
        rt_note_acc * 100.0, rt_p_nll - no_p_nll, rt_n_nll - no_n_nll, rt_kl
    );
    if !obs_url.is_empty() {
        let coh = [rt_cs.early_cue * 100.0, rt_cs.early_para * 100.0, rt_cs.mid_cue * 100.0, rt_cs.mid_para * 100.0, rt_cs.rec_cue * 100.0, rt_cs.rec_para * 100.0, rt_cc * 100.0, rt_cp * 100.0];
        obs_post(&obs_url, &format!("{obs_prefix}/routed_jspace_lora"), &serde_json::json!({
            "rows": [{"step": TOTAL_DAYS + 1, "all_cue": rt_cs.all_cue * 100.0, "all_para": rt_cs.all_para * 100.0, "early_cue": coh[0], "early_para": coh[1], "mid_cue": coh[2], "mid_para": coh[3], "rec_cue": coh[4], "rec_para": coh[5], "ctrl_cue_delta_pp": (rt_cc - no_cc) * 100.0, "ctrl_para_delta_pp": (rt_cp - no_cp) * 100.0, "note_para_acc": rt_note_acc * 100.0, "delta_para_nll": rt_p_nll - no_p_nll, "delta_note_nll": rt_n_nll - no_n_nll, "full_kl": rt_kl, "router_para_hit": r_para * 100.0, "banks": mem.banks.len(), "cohort_acc": {"tensor": {"shape": [8], "data": coh}}}]
        }));
    }
    let routed_summary = ArmSummary {
        name: "ROUTED-JSPACE-REFLECTION-LORA".into(),
        banks: mem.banks.len(),
        cohorts: rt_cs,
        ctrl_cue_acc: rt_cc,
        ctrl_para_acc: rt_cp,
        ctrl_cue_delta_pp: (rt_cc - no_cc) * 100.0,
        ctrl_para_delta_pp: (rt_cp - no_cp) * 100.0,
        note_para_acc: rt_note_acc,
        para_nll: rt_p_nll,
        note_nll: rt_n_nll,
        delta_para_nll: rt_p_nll - no_p_nll,
        delta_note_nll: rt_n_nll - no_n_nll,
        full_kl: rt_kl,
    };

    // Exact Oracle upper bound (no h48[0].to_bits() hack!)
    let (or_cs, or_cc, or_cp, or_note_acc, or_p_nll, or_n_nll, _) =
        eval_full_vocab(&model, &cache, sal.as_ref(), &proj, &mem.banks, pool_route, center_pool, sal_w, cos_override, -1.0, unc_span, &|_, fact_idx| {
            fact_idx.map(|fi| (fact_to_bank[fi], 1.0))
        })?;
    println!(
        "=> [ORACLE ROUTING UPPER BOUND] Early={:.1}/{:.1}% Mid={:.1}/{:.1}% Rec={:.1}/{:.1}% All={:.1}/{:.1}% NotePara={:.1}% ΔpNLL={:+.4} ΔnNLL={:+.4}",
        or_cs.early_cue * 100.0, or_cs.early_para * 100.0,
        or_cs.mid_cue * 100.0, or_cs.mid_para * 100.0,
        or_cs.rec_cue * 100.0, or_cs.rec_para * 100.0,
        or_cs.all_cue * 100.0, or_cs.all_para * 100.0,
        or_note_acc * 100.0, or_p_nll - no_p_nll, or_n_nll - no_n_nll
    );
    let oracle_summary = ArmSummary {
        name: "ORACLE-UPPER-BOUND".into(),
        banks: mem.banks.len(),
        cohorts: or_cs,
        ctrl_cue_acc: or_cc,
        ctrl_para_acc: or_cp,
        ctrl_cue_delta_pp: 0.0,
        ctrl_para_delta_pp: 0.0,
        note_para_acc: or_note_acc,
        para_nll: or_p_nll,
        note_nll: or_n_nll,
        delta_para_nll: or_p_nll - no_p_nll,
        delta_note_nll: or_n_nll - no_n_nll,
        full_kl: 0.0,
    };

    // Quantitative gate check printout
    let g1 = rt_cs.early_cue >= 0.5 && rt_cs.mid_cue >= 0.5 && rt_cs.rec_cue >= 0.5
        && rt_cs.early_para >= 0.5 && rt_cs.mid_para >= 0.5 && rt_cs.rec_para >= 0.5;
    let g2 = r_para >= 0.65;
    let g3 = routed_summary.ctrl_cue_delta_pp.abs() <= 3.0 && routed_summary.ctrl_para_delta_pp.abs() <= 3.0;
    let g4 = routed_summary.delta_note_nll < -0.05;
    println!(
        "\n[GATE CHECK:{suite}] G1_Cohorts>=50%={} | G2_BlindParaRoute>=65%={} ({:.1}%) | G3_CTRL±3pp={} ({:+.1}/{:+.1}pp) | G4_NoteΔNLL<0={} ({:+.4})",
        if g1 { "PASS" } else { "FAIL" },
        if g2 { "PASS" } else { "FAIL" }, r_para * 100.0,
        if g3 { "PASS" } else { "FAIL" }, routed_summary.ctrl_cue_delta_pp, routed_summary.ctrl_para_delta_pp,
        if g4 { "PASS" } else { "FAIL" }, routed_summary.delta_note_nll,
    );

    let metrics = MetricsJson {
        suite: suite.clone(),
        facts_total: cache.facts.len(),
        facts_per_day,
        ctrls_total: cache.ctrls.len(),
        pool_route,
        center_pool,
        steps_per_day,
        lr,
        kl_base,
        cos_thresh,
        bank_fact_cap,
        router_cue_hit: r_cue,
        router_para_hit: r_para,
        router_note_hit: r_note,
        router_ctrl_abstain_cue: r_ab_c,
        router_ctrl_abstain_para: r_ab_p,
        router_mean_cos_fact_para: m_cos_f,
        router_mean_cos_ctrl_para: m_cos_c,
        no_sleep: no_summary,
        naive_single_lora: naive_summary,
        routed_jspace_lora: routed_summary,
        oracle_upper_bound: oracle_summary,
        naive_days,
        routed_days,
    };
    if let Some(parent) = json_path.parent() { fs::create_dir_all(parent).ok(); }
    let jf = File::create(&json_path).map_err(|e| format!("create json: {e}"))?;
    serde_json::to_writer_pretty(BufWriter::new(jf), &metrics).map_err(|e| format!("write json: {e}"))?;
    println!("[EM-9:{suite}] Wrote structured metrics -> {:?}", json_path);
    Ok(())
}
