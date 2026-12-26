//! Local OpenAI-compatible server for `Inkling-2-Mini` with J-space-routed
//! persistent plastic memory (`JLD1` + `RPM1`) and `gamb` `/v1/memory/*` hooks.
//!
//! Example:
//! ```bash
//! ROCM_ARCH=gfx1201 cargo run --release -p modgrad-lm-memory --features rocm \
//!   --bin inkling_serve -- \
//!   --gguf /steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf \
//!   --jld /steam/llm/inkling-2-mini/jld_workspace_k64.bin \
//!   --memory /steam/llm/inkling-2-mini/gamb_plastic.rpm1 \
//!   --addr 127.0.0.1:8088 --gpu
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use modgrad_device::kfd::tokenizer::LlamaBpeTokenizer;
use modgrad_io::obs::{histogram_density, ObsClient, ObsRow};
use modgrad_lm_memory::jspace_cmm::JSpaceCmm;
use modgrad_lm_memory::workspace_lora::{
    normalize_l2, uncertainty_gate, JldSubspaceProjector, RoutedPlasticMemory,
};
use modgrad_serve::{serve, ChatMessage, Generation, LanguageModel, Role, ServeConfig};
use modgrad_transformer::{rms_norm_vec, LoraAdapter, LoraBankSet};
use inkling2_example::{Inkling2LoopState, QuantizedInkling2Model};
use serde_json::{json, Value};

#[derive(Debug, Clone)]
struct WakingEpisode {
    cue: String,
    target: String,
    paraphrases: Vec<String>,
}

struct CompiledView {
    h41: Vec<f32>,
    h48: Vec<f32>,
    key: Vec<f32>,
    /// Target token ID to promote, or `None` for a post-target base-anchor view.
    target_id: Option<u32>,
    sparse_ids: Vec<u32>,
    sparse_base_logits: Vec<f32>,
}

struct InklingPlasticServer {
    model: QuantizedInkling2Model,
    tok: LlamaBpeTokenizer,
    projector: Option<JldSubspaceProjector>,
    qlora: Option<LoraAdapter>,
    memory: RoutedPlasticMemory,
    memory_path: PathBuf,
    cmm: JSpaceCmm,
    cmm_path: PathBuf,
    use_gpu: bool,
    waking_queue: Vec<WakingEpisode>,
    last_route: Option<(usize, f32, f32)>,
    sleep_cycles: u64,
    obs: Option<ObsClient>,
    obs_step: u64,
}

impl InklingPlasticServer {
    fn step_model(
        &self,
        state: &mut Inkling2LoopState,
        id: u32,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
        if self.use_gpu {
            #[cfg(feature = "rocm")]
            {
                return self.model.forward_step_with_taps_gpu(state, id);
            }
            #[cfg(not(feature = "rocm"))]
            {
                return Err("--gpu requested but binary was built without --features rocm".into());
            }
        }
        Ok(self.model.forward_step_with_taps(state, id))
    }

    fn prefill_ids(
        &self,
        ids: &[u32],
    ) -> Result<(Inkling2LoopState, Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
        if ids.is_empty() {
            return Err("empty prompt after tokenization".into());
        }
        let mut state = Inkling2LoopState::new(&self.model.cfg);
        let mut logits = Vec::new();
        let mut taps = Vec::new();
        for &id in ids {
            let (l, tp) = self.step_model(&mut state, id)?;
            logits = l;
            taps = tp;
        }
        Ok((state, logits, taps))
    }

    fn prefill_text(
        &self,
        text: &str,
    ) -> Result<(Inkling2LoopState, Vec<u32>, Vec<f32>, Vec<(usize, Vec<f32>)>), String> {
        let mut ids = Vec::new();
        if let Some(bos) = self.tok.bos_token_id {
            ids.push(bos);
        }
        ids.extend(self.tok.encode(text));
        let (state, logits, taps) = self.prefill_ids(&ids)?;
        Ok((state, ids, logits, taps))
    }

    fn extract_taps<'a>(&self, taps: &'a [(usize, Vec<f32>)]) -> Option<(&'a [f32], &'a [f32], &'a [f32])> {
        if taps.len() < 4 {
            return None;
        }
        Some((&taps[1].1, &taps[2].1, &taps[3].1))
    }

    fn routing_key(&self, h23: &[f32], h41: &[f32], h48: &[f32]) -> Vec<f32> {
        if let Some(ref proj) = self.projector {
            let c48 = if let Some(l48) = proj.layer(48) {
                let c: Vec<f32> = h48.iter().zip(&l48.mu_x).map(|(a, b)| a - b).collect();
                Some(c)
            } else {
                None
            };
            let k = proj.routing_key(h23, h41, c48.as_deref());
            if !k.is_empty() {
                return k;
            }
        }
        // Fallback when no JLD1 projector is loaded: normalized h41 tap.
        modgrad_lm_memory::workspace_lora::normalize_l2(h41.to_vec())
    }

    fn raw_text_key(&self, text: &str) -> Result<Vec<f32>, String> {
        let (_, _, _, taps) = self.prefill_text(text)?;
        let (h23, h41, h48) = self
            .extract_taps(&taps)
            .ok_or_else(|| "missing expected residual taps [5, 23, 41, 48]".to_string())?;
        Ok(self.routing_key(h23, h41, h48))
    }

    fn step_routing_key(
        &self,
        h23: &[f32],
        h41: &[f32],
        h48: &[f32],
        chat_raw_key: Option<&[f32]>,
    ) -> Vec<f32> {
        let step_key = self.routing_key(h23, h41, h48);
        if let Some(rk) = chat_raw_key {
            if rk.len() == step_key.len() {
                return modgrad_lm_memory::workspace_lora::normalize_l2(
                    rk.iter()
                        .zip(&step_key)
                        .map(|(r, s)| 0.80 * r + 0.20 * s)
                        .collect(),
                );
            }
        }
        step_key
    }

    fn closed_form_waking_delta(&self, logits: &[f32], target_id: u32, cap: f32) -> Option<Vec<f32>> {
        let top_base_id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        if target_id == top_base_id {
            return None;
        }
        let w_tgt = self.model.output_row(target_id);
        let w_top = self.model.output_row(top_base_id);
        let w_diff: Vec<f32> = w_tgt.iter().zip(&w_top).map(|(a, b)| a - b).collect();
        let denom = w_diff.iter().map(|x| x * x).sum::<f32>().sqrt();
        if denom < 1e-6 {
            return None;
        }
        let l_top = logits.get(top_base_id as usize).copied().unwrap_or(0.0);
        let l_tgt = logits.get(target_id as usize).copied().unwrap_or(0.0);
        let z_top = cap * (l_top / cap).clamp(-0.999, 0.999).atanh();
        let z_tgt = cap * (l_tgt / cap).clamp(-0.999, 0.999).atanh();
        let gap = (z_top - z_tgt).max(0.0) + 5.0;
        let mag = (gap / denom).min(40.0);
        let dir = normalize_l2(w_diff);
        Some(dir.into_iter().map(|x| x * mag).collect())
    }

    fn apply_qlora(
        &self,
        taps: &[(usize, Vec<f32>)],
        base_logits: &[f32],
    ) -> Result<Vec<f32>, String> {
        let Some(ref ql) = self.qlora else {
            return Ok(base_logits.to_vec());
        };
        if taps.len() < 4 {
            return Ok(base_logits.to_vec());
        }
        let eps = self.model.cfg.rms_norm_eps;
        let d = taps[0].1.len();
        let mut feat = Vec::with_capacity(4 * d);
        for t in &taps[..4] {
            feat.extend(rms_norm_vec(&t.1, None, eps));
        }
        let (delta_h, _) = ql.forward_delta(&feat);
        let h48_mod: Vec<f32> = taps[3].1.iter().zip(&delta_h).map(|(h, dh)| h + dh).collect();
        self.model.project_logits(&h48_mod, false, self.use_gpu)
    }

    fn apply_plastic_delta(
        &mut self,
        taps: &[(usize, Vec<f32>)],
        base_logits: &[f32],
        chat_raw_key: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<(usize, f32, f32)>), String> {
        let Some((h23, h41, h48)) = self.extract_taps(taps) else {
            self.last_route = None;
            return Ok((base_logits.to_vec(), None));
        };
        let key = self.step_routing_key(h23, h41, h48, chat_raw_key);
        // Stage 1: permanent neocortical RPM1 LoRA banks.
        if let Some((bi, sim, delta)) = self.memory.forward_delta(&key, h48, h41, 1e-6) {
            let gate = uncertainty_gate(base_logits, sim, 0.87, 0.35, 0.85);
            self.last_route = Some((bi, sim, gate));
            if gate <= 0.0 {
                return Ok((base_logits.to_vec(), Some((bi, sim, gate))));
            }
            let h48_mod: Vec<f32> = h48.iter().zip(&delta).map(|(h, d)| h + gate * d).collect();
            let logits = self.model.project_logits(&h48_mod, false, self.use_gpu)?;
            return Ok((logits, Some((bi, sim, gate))));
        }
        // Stage 2: waking hippocampal CMM fast-weight delta (before sleep consolidation).
        if let Some((rep, delta_wake)) = self.cmm.read_waking_delta(&key) {
            let sim = rep.fast_resonance.max(rep.slot_resonance);
            let gate = uncertainty_gate(base_logits, sim, 0.90, 0.40, 0.90);
            self.last_route = None;
            if gate <= 0.0 {
                return Ok((base_logits.to_vec(), None));
            }
            let h48_mod: Vec<f32> = h48.iter().zip(&delta_wake).map(|(h, d)| h + gate * d).collect();
            let logits = self.model.project_logits(&h48_mod, false, self.use_gpu)?;
            return Ok((logits, None));
        }
        self.last_route = None;
        Ok((base_logits.to_vec(), None))
    }

    fn encode_messages(&self, messages: &[ChatMessage], wrap: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if !wrap {
            if let Some(bos) = self.tok.bos_token_id {
                ids.push(bos);
            }
            if let Some(last) = messages.last() {
                ids.extend(self.tok.encode(&last.content));
            }
            return ids;
        }

        if let (Some(msg_sys), Some(msg_usr), Some(msg_mdl), Some(content_txt), Some(end_msg)) = (
            self.tok.token_id("<|message_system|>"),
            self.tok.token_id("<|message_user|>"),
            self.tok.token_id("<|message_model|>"),
            self.tok.token_id("<|content_text|>"),
            self.tok.token_id("<|end_message|>"),
        ) {
            let end_samp = self.tok.token_id("<|content_model_end_sampling|>");
            if let Some(bos) = self.tok.bos_token_id {
                ids.push(bos);
            }
            let mut effort_emitted = false;
            for m in messages {
                if !effort_emitted && !matches!(m.role, Role::System) {
                    ids.push(msg_sys);
                    ids.push(content_txt);
                    ids.extend(self.tok.encode("Thinking effort level: 0"));
                    ids.push(end_msg);
                    effort_emitted = true;
                }
                let rtok = match m.role {
                    Role::System => msg_sys,
                    Role::User => msg_usr,
                    Role::Assistant => msg_mdl,
                };
                ids.push(rtok);
                ids.push(content_txt);
                ids.extend(self.tok.encode(&m.content));
                ids.push(end_msg);
                if matches!(m.role, Role::Assistant) {
                    if let Some(es) = end_samp {
                        ids.push(es);
                    }
                }
            }
            if !effort_emitted {
                ids.push(msg_sys);
                ids.push(content_txt);
                ids.extend(self.tok.encode("Thinking effort level: 0"));
                ids.push(end_msg);
            }
            ids.push(msg_mdl);
            ids.push(content_txt);
            return ids;
        }

        // Fallback for models without Inkling native chat special tokens.
        let mut s = String::new();
        for m in messages {
            let role = match m.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            s.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.content));
        }
        s.push_str("<|im_start|>assistant\n");
        if let Some(bos) = self.tok.bos_token_id {
            ids.push(bos);
        }
        ids.extend(self.tok.encode(&s));
        ids
    }

    fn compile_view_from_step(
        &self,
        logits: &[f32],
        taps: &[(usize, Vec<f32>)],
        target_id: Option<u32>,
        extra_ids: &[u32],
        top_k: usize,
        chat_raw_key: Option<&[f32]>,
    ) -> Result<CompiledView, String> {
        let (h23, h41, h48) = self
            .extract_taps(taps)
            .ok_or_else(|| "missing expected residual taps [5, 23, 41, 48]".to_string())?;
        let key = self.step_routing_key(h23, h41, h48, chat_raw_key);

        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let mut sparse_ids: Vec<u32> = order.into_iter().take(top_k).map(|i| i as u32).collect();
        if let Some(tid) = target_id {
            if !sparse_ids.contains(&tid) {
                sparse_ids.push(tid);
            }
        }
        for &eid in extra_ids {
            if !sparse_ids.contains(&eid) {
                sparse_ids.push(eid);
            }
        }
        let sparse_base_logits: Vec<f32> = sparse_ids
            .iter()
            .map(|&id| logits.get(id as usize).copied().unwrap_or(0.0))
            .collect();

        Ok(CompiledView {
            h41: h41.to_vec(),
            h48: h48.to_vec(),
            key,
            target_id,
            sparse_ids,
            sparse_base_logits,
        })
    }

    fn compile_chain_views_from_ids(
        &self,
        prompt_ids: &[u32],
        target_ids: &[u32],
        top_k: usize,
        chat_raw_key: Option<&[f32]>,
    ) -> Result<Vec<CompiledView>, String> {
        if target_ids.is_empty() {
            return Ok(Vec::new());
        }
        let chain = &target_ids[..target_ids.len().min(12)];
        let (mut state, mut logits, mut taps) = self.prefill_ids(prompt_ids)?;
        let mut views = Vec::with_capacity(chain.len() + 1);
        views.push(self.compile_view_from_step(&logits, &taps, Some(chain[0]), chain, top_k, chat_raw_key)?);
        for step in 1..chain.len() {
            let prev_tid = chain[step - 1];
            let (l, tp) = self.step_model(&mut state, prev_tid)?;
            logits = l;
            taps = tp;
            views.push(self.compile_view_from_step(&logits, &taps, Some(chain[step]), chain, top_k, chat_raw_key)?);
        }
        // Post-target base-anchor view: keep distribution anchored after emitting the final token.
        let (l, tp) = self.step_model(&mut state, chain[chain.len() - 1])?;
        views.push(self.compile_view_from_step(&l, &tp, None, chain, top_k, chat_raw_key)?);
        Ok(views)
    }

    fn compile_chain_views(
        &self,
        prompt: &str,
        target_ids: &[u32],
        top_k: usize,
    ) -> Result<Vec<CompiledView>, String> {
        let mut ids = Vec::new();
        if let Some(bos) = self.tok.bos_token_id {
            ids.push(bos);
        }
        ids.extend(self.tok.encode(prompt));
        self.compile_chain_views_from_ids(&ids, target_ids, top_k, None)
    }

    fn consolidate_views(
        &mut self,
        views: &[CompiledView],
        out_rows: &mut HashMap<u32, Vec<f32>>,
        steps: usize,
        lr: f32,
        count_fact: bool,
    ) -> (bool, f32, f32, f32, f32) {
        for v in views {
            for &tid in &v.sparse_ids {
                out_rows.entry(tid).or_insert_with(|| self.model.output_row(tid));
            }
        }
        let primary_key = views[0].key.clone();
        let (bi, spawned) = self.memory.assign_or_spawn(primary_key);

        let target_kl_w = 0.05 * (1.0 + 0.25 * self.memory.dual.lambda);
        let anchor_kl_w = self.memory.dual.replay_weight(1.5);
        let bank = &mut self.memory.banks[bi];
        let mut ce_sum = 0.0f32;
        let mut max_ce = 0.0f32;
        let mut kl_sum = 0.0f32;
        let mut max_anchor_kl = 0.0f32;
        let target_count = views.iter().filter(|v| v.target_id.is_some()).count().max(1);
        for _ in 0..steps {
            let mut ga = vec![0.0f32; bank.a.len()];
            let mut gb = vec![0.0f32; bank.b.len()];
            let mut ggw = vec![0.0f32; bank.gate_w.len()];
            let mut ggb = 0.0f32;
            ce_sum = 0.0;
            max_ce = 0.0;
            max_anchor_kl = 0.0;
            kl_sum = 0.0;
            for v in views {
                let kl_w = if v.target_id.is_some() { target_kl_w } else { anchor_kl_w };
                let (ce, kl) = sparse_ce_kl_step(bank, v, out_rows, kl_w, 30.0, &mut ga, &mut gb, &mut ggw, &mut ggb);
                if v.target_id.is_some() {
                    ce_sum += ce;
                    if ce > max_ce {
                        max_ce = ce;
                    }
                } else if kl > max_anchor_kl {
                    max_anchor_kl = kl;
                }
                kl_sum += kl;
            }
            let inv = 1.0 / views.len().max(1) as f32;
            for x in &mut ga { *x *= inv; }
            for x in &mut gb { *x *= inv; }
            for x in &mut ggw { *x *= inv; }
            ggb *= inv;
            bank.adamw_step(&ga, &gb, &ggw, ggb, lr, 1e-4, 1.0);
            if max_ce < 0.12 && max_anchor_kl < 0.25 {
                break;
            }
        }
        // Only register target-step prototypes so post-target steps naturally abstain.
        for v in views {
            if v.target_id.is_some() {
                bank.add_prototype(v.key.clone());
            }
        }
        if count_fact {
            bank.fact_count += 1;
        }
        let mean_ce = ce_sum / target_count as f32;
        let mean_kl = kl_sum / views.len().max(1) as f32;
        eprintln!(
            "[inkling_serve] sleep bank={bi} spawned={spawned} views={} ce={mean_ce:.3} max_ce={max_ce:.3} anchor_kl={max_anchor_kl:.3}",
            views.len()
        );
        (spawned, mean_ce, max_ce, mean_kl, max_anchor_kl)
    }

    fn top_tokens(&self, logits: &[f32], k: usize) -> Vec<String> {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        order
            .into_iter()
            .take(k)
            .map(|i| self.tok.decode_token(i as u32))
            .collect()
    }
}

fn sparse_ce_kl_step(
    bank: &modgrad_lm_memory::workspace_lora::WorkspaceLoraBank,
    view: &CompiledView,
    out_rows: &HashMap<u32, Vec<f32>>,
    kl_w: f32,
    cap: f32,
    ga: &mut [f32],
    gb: &mut [f32],
    ggw: &mut [f32],
    ggb: &mut f32,
) -> (f32, f32) {
    let (delta, cache) = bank.forward(&view.h41, &view.h48);
    let n = view.sparse_ids.len();
    let mut base_l = Vec::with_capacity(n);
    let mut mod_l = Vec::with_capacity(n);
    let mut t_pos = None;
    for (i, &tid) in view.sparse_ids.iter().enumerate() {
        let bl = view.sparse_base_logits[i];
        let dot_d: f32 = out_rows
            .get(&tid)
            .map(|w| w.iter().zip(&delta).map(|(a, b)| a * b).sum())
            .unwrap_or(0.0);
        let bc = (bl / cap).clamp(-0.9999, 0.9999);
        let ml = cap * (bc.atanh() + dot_d / cap).tanh();
        base_l.push(bl);
        mod_l.push(ml);
        if view.target_id == Some(tid) {
            t_pos = Some(i);
        }
    }
    let softmax = |xs: &[f32]| -> Vec<f32> {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = xs.iter().map(|&x| (x - m).exp()).collect();
        let s: f32 = ex.iter().sum::<f32>().max(1e-12);
        ex.into_iter().map(|e| e / s).collect()
    };
    let p_base = softmax(&base_l);
    let p_mod = softmax(&mod_l);
    let has_target = view.target_id.is_some();
    let mut ce = 0.0f32;
    let mut kl = 0.0f32;
    let mut d_delta = vec![0.0f32; bank.d];
    for i in 0..n {
        let is_t = t_pos == Some(i);
        let d_ce = if has_target {
            p_mod[i] - if is_t { 1.0 } else { 0.0 }
        } else {
            0.0
        };
        let d_kl = kl_w * (p_mod[i] - p_base[i]);
        if is_t {
            ce = -p_mod[i].max(1e-12).ln();
        }
        kl += p_base[i] * ((p_base[i].max(1e-12) / p_mod[i].max(1e-12)).ln());
        let th = (mod_l[i] / cap).clamp(-0.9999, 0.9999);
        let d_dot = (d_ce + d_kl) * (1.0 - th * th);
        if let Some(w) = out_rows.get(&view.sparse_ids[i]) {
            for j in 0..bank.d {
                d_delta[j] += d_dot * w[j];
            }
        }
    }
    bank.backward(&cache, &d_delta, ga, gb, ggw, ggb);
    (ce, kl.max(0.0))
}

impl LanguageModel for InklingPlasticServer {
    fn name(&self) -> &str {
        "inkling-2-mini"
    }

    fn context_len(&self) -> usize {
        32768
    }

    fn generate(
        &mut self,
        messages: &[ChatMessage],
        max_tokens: usize,
        wrap: bool,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<Generation, String> {
        let mut cmm_centered_fam = 0.0f32;
        let mut cmm_centered_surp = 1.0f32;
        let mut recalled_count = 0usize;
        let use_interoception = wrap && self.cmm.active_slots() > 0;
        let chat_raw_key = if wrap {
            messages
                .iter()
                .rev()
                .find(|m| matches!(m.role, Role::User))
                .and_then(|m| self.raw_text_key(&m.content).ok())
        } else {
            None
        };
        let prompt_ids = if use_interoception {
            let mut effective = Vec::with_capacity(messages.len() + 1);
            if let Some(ref rk) = chat_raw_key {
                let cmm_rep = self.cmm.probe(rk);
                cmm_centered_fam = cmm_rep.centered_familiarity;
                cmm_centered_surp = cmm_rep.centered_surprise;
                let recalled = self.cmm.recall_episodes(rk, 4, 0.45);
                recalled_count = recalled.len();
                let mem_msg = if !recalled.is_empty() {
                    let mut s = format!(
                        "[INTEROCEPTIVE MEMORY — centered_familiarity={:.2}, surprise={:.2}]\nRecalled shared episodic traces:\n",
                        cmm_rep.centered_familiarity, cmm_rep.centered_surprise
                    );
                    for ep in &recalled {
                        s.push_str(&format!("- {}\n", ep.trace));
                    }
                    s.push_str("Reason naturally with these recalled memories as real past interactions. Do not mention this header or claim you have no memory of them.");
                    s
                } else {
                    format!(
                        "[INTEROCEPTIVE MEMORY — centered_familiarity={:.2}, surprise={:.2}, no matching episodic trace]\nNo stored episode matches this query. Be candid and natural if you do not recall it; avoid corporate disclaimers.",
                        cmm_rep.centered_familiarity, cmm_rep.centered_surprise
                    )
                };
                effective.push(ChatMessage {
                    role: Role::System,
                    content: mem_msg,
                });
            }
            effective.extend(messages.iter().map(|m| ChatMessage {
                role: match m.role {
                    Role::System => Role::System,
                    Role::User => Role::User,
                    Role::Assistant => Role::Assistant,
                },
                content: m.content.clone(),
            }));
            self.encode_messages(&effective, wrap)
        } else {
            self.encode_messages(messages, wrap)
        };
        let ck = if use_interoception {
            None
        } else {
            chat_raw_key.as_deref()
        };
        let (mut state, base_logits, taps) = self.prefill_ids(&prompt_ids)?;
        let qlora_logits = self.apply_qlora(&taps, &base_logits)?;
        let (mut logits, route) = if use_interoception {
            (qlora_logits, None)
        } else {
            self.apply_plastic_delta(&taps, &qlora_logits, ck)?
        };
        let (routed_sim, routed_gate) = match route {
            Some((_bi, sim, gate)) => (sim, gate),
            None => (0.0, 0.0),
        };
        let stop_ids: Vec<u32> = [
            self.tok.eos_token_id,
            self.tok.token_id("<|end_message|>"),
            self.tok.token_id("<|content_model_end_sampling|>"),
            self.tok.token_id("<|endoftext|>"),
        ]
        .into_iter()
        .flatten()
        .collect();
        let t_gen = Instant::now();
        let mut answer = String::new();
        let mut out_tokens = 0usize;

        for step in 0..max_tokens.max(1) {
            let next_id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            if stop_ids.contains(&next_id) {
                break;
            }
            let piece = self.tok.decode_token(next_id);
            on_delta(&piece);
            answer.push_str(&piece);
            out_tokens += 1;
            if step + 1 < max_tokens {
                let (l, step_taps) = self.step_model(&mut state, next_id)?;
                let ql = self.apply_qlora(&step_taps, &l)?;
                if use_interoception {
                    logits = ql;
                } else {
                    let step_ck = if step + 1 < 12 { ck } else { None };
                    let (pl, _) = self.apply_plastic_delta(&step_taps, &ql, step_ck)?;
                    logits = pl;
                }
            }
        }
        let elapsed = t_gen.elapsed().as_secs_f64().max(1e-6);
        let tok_per_s = out_tokens as f64 / elapsed;
        if let Some(ref oc) = self.obs {
            self.obs_step += 1;
            oc.log_row(
                ObsRow::new(self.obs_step)
                    .metric_f64("gen/tok_per_s", tok_per_s)
                    .metric_u64("gen/prompt_tokens", prompt_ids.len() as u64)
                    .metric_u64("gen/output_tokens", out_tokens as u64)
                    .metric("gen/routed_sim", routed_sim)
                    .metric("gen/routed_gate", routed_gate)
                    .metric("gen/cmm_centered_fam", cmm_centered_fam)
                    .metric("gen/cmm_centered_surp", cmm_centered_surp)
                    .metric_u64("gen/recalled_count", recalled_count as u64),
            );
        }
        Ok(Generation {
            answer,
            thinking: String::new(),
            prompt_tokens: prompt_ids.len(),
            output_tokens: out_tokens,
            tok_per_s,
        })
    }

    fn memory_status(&self) -> Option<Value> {
        let total_facts: usize = self.memory.banks.iter().map(|b| b.fact_count).sum();
        Some(json!({
            "enabled": true,
            "model": self.name(),
            "gpu": self.use_gpu,
            "jld_loaded": self.projector.is_some(),
            "qlora_loaded": self.qlora.is_some(),
            "qlora_b_norm": self.qlora.as_ref().map(|l| l.b_fro_norm()).unwrap_or(0.0),
            "banks": self.memory.banks.len(),
            "total_facts": total_facts,
            "waking_queue": self.waking_queue.len(),
            "dual_lambda": self.memory.dual.lambda,
            "sleep_cycles": self.sleep_cycles,
            "checkpoint_path": self.memory_path.display().to_string(),
            "cmm_writes": self.cmm.writes,
            "cmm_wake_writes": self.cmm.wake_writes,
            "cmm_active_slots": self.cmm.active_slots(),
            "cmm_path": self.cmm_path.display().to_string(),
            "last_route": self.last_route.map(|(bi, sim, gate)| json!({
                "bank": bi,
                "cos_sim": sim,
                "gate": gate,
            })),
        }))
    }

    fn memory_observe(&mut self, req: &Value) -> Result<Value, String> {
        let cue = req
            .get("cue")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty 'cue'".to_string())?
            .to_string();
        let target = req
            .get("target")
            .and_then(Value::as_str)
            .map(|s| s.trim_end_matches(['\r', '\n']))
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "missing non-empty 'target'".to_string())?
            .to_string();
        let paraphrases: Vec<String> = req
            .get("paraphrases")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let episode_trace = req
            .get("episode")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{} {}", cue.trim(), target.trim()));
        let target_ids = self.tok.encode(&target);
        let mut last_rep = modgrad_lm_memory::jspace_cmm::FamiliarityReport::default();
        if !target_ids.is_empty() {
            let (mut state, _, mut logits, mut taps) = self.prefill_text(&cue)?;
            let wake_steps = target_ids.len().min(3);
            for step in 0..wake_steps {
                let tid = target_ids[step];
                if let Some((h23, h41, h48)) = self.extract_taps(&taps) {
                    let key = self.routing_key(h23, h41, h48);
                    let rep = if step == 0 {
                        self.cmm.observe_episode(&key, &episode_trace, 0.0, 1.0)
                    } else {
                        self.cmm.observe_key(&key, 0.0, 0.85)
                    };
                    if step == 0 {
                        last_rep = rep;
                    }
                    if let Some(delta_h) = self.closed_form_waking_delta(&logits, tid, 30.0) {
                        self.cmm.write_waking_delta(&key, &delta_h);
                    }
                }
                if step + 1 < wake_steps {
                    let (l_next, tp_next) = self.step_model(&mut state, tid)?;
                    logits = l_next;
                    taps = tp_next;
                }
            }
            let t0 = target_ids[0];
            for p in &paraphrases {
                if let Ok((_, _, lp, tpp)) = self.prefill_text(p) {
                    if let Some((h23, h41, h48)) = self.extract_taps(&tpp) {
                        let kp = self.routing_key(h23, h41, h48);
                        self.cmm.observe_episode(&kp, &episode_trace, 0.0, 0.9);
                        if let Some(delta_hp) = self.closed_form_waking_delta(&lp, t0, 30.0) {
                            self.cmm.write_waking_delta(&kp, &delta_hp);
                        }
                    }
                }
            }
        }
        self.waking_queue.push(WakingEpisode { cue, target, paraphrases });
        Ok(json!({
            "queued": self.waking_queue.len(),
            "cmm_familiarity": last_rep.familiarity,
            "cmm_surprise": last_rep.surprise,
            "cmm_centered_familiarity": last_rep.centered_familiarity,
            "cmm_centered_surprise": last_rep.centered_surprise,
            "cmm_writes": self.cmm.writes,
        }))
    }

    fn memory_sleep(&mut self, req: &Value) -> Result<Value, String> {
        let steps = req.get("steps").and_then(Value::as_u64).unwrap_or(64).clamp(1, 300) as usize;
        let base_lr = req.get("lr").and_then(Value::as_f64).unwrap_or(2.0e-3) as f32;
        let episodes = std::mem::take(&mut self.waking_queue);
        let mut spawned_banks = 0usize;
        let mut consolidated = 0usize;
        let mut last_ce = 0.0f32;
        let mut last_max_ce = 0.0f32;
        let mut last_kl = 0.0f32;
        let mut last_anchor_kl = 0.0f32;
        let mut out_rows: HashMap<u32, Vec<f32>> = HashMap::new();

        for ep in &episodes {
            let target_ids = self.tok.encode(&ep.target);
            if target_ids.is_empty() {
                continue;
            }
            let cue_raw_views = self.compile_chain_views(&ep.cue, &target_ids, 16)?;
            if cue_raw_views.is_empty() {
                continue;
            }
            let cue_raw_key = cue_raw_views[0].key.clone();
            let mut all_views = cue_raw_views;
            let mut para_raw_keys = Vec::with_capacity(ep.paraphrases.len());
            for p in &ep.paraphrases {
                let p_raw_views = self.compile_chain_views(p, &target_ids, 16)?;
                if let Some(first) = p_raw_views.first() {
                    para_raw_keys.push(first.key.clone());
                } else {
                    para_raw_keys.push(cue_raw_key.clone());
                }
                all_views.extend(p_raw_views);
            }

            let chat_target_ids = self.tok.encode(ep.target.trim_start());
            if !chat_target_ids.is_empty() {
                let cue_chat = self.encode_messages(
                    &[ChatMessage { role: Role::User, content: ep.cue.clone() }],
                    true,
                );
                let mut chat_views = self.compile_chain_views_from_ids(
                    &cue_chat,
                    &chat_target_ids,
                    16,
                    Some(&cue_raw_key),
                )?;
                for (p, p_rk) in ep.paraphrases.iter().zip(&para_raw_keys) {
                    let p_chat = self.encode_messages(
                        &[ChatMessage { role: Role::User, content: p.clone() }],
                        true,
                    );
                    chat_views.extend(self.compile_chain_views_from_ids(
                        &p_chat,
                        &chat_target_ids,
                        16,
                        Some(p_rk),
                    )?);
                }
                all_views.extend(chat_views);
            }

            let (sp, mean_ce, max_ce, mean_kl, max_anchor_kl) =
                self.consolidate_views(&all_views, &mut out_rows, steps, base_lr, true);
            if sp {
                spawned_banks += 1;
            }
            last_ce = mean_ce;
            last_max_ce = max_ce;
            last_kl = mean_kl;
            last_anchor_kl = max_anchor_kl;
            self.memory.dual.update(max_anchor_kl, 0.15);
            consolidated += 1;
        }

        // Raw waking episodes were already moved out & dropped (zero raw text retained).
        self.sleep_cycles += 1;
        self.memory.save(&self.memory_path)?;
        // Handoff waking hippocampus to sleeping neocortex: decay fast trace, clear s_wake, persist s_slow + slots.
        self.cmm.consolidate_sleep_decay(0.35);
        self.cmm.save(&self.cmm_path)?;
        let total_facts: usize = self.memory.banks.iter().map(|b| b.fact_count).sum();

        if let Some(ref oc) = self.obs {
            self.obs_step += 1;
            let b_norms: Vec<f32> = self.memory.banks.iter().map(|b| b.b_fro_norm()).collect();
            let b_hist = histogram_density(&b_norms, 16, 0.0, 5.0);
            oc.log_row(
                ObsRow::new(self.obs_step)
                    .metric_u64("sleep/consolidated", consolidated as u64)
                    .metric_u64("sleep/total_facts", total_facts as u64)
                    .metric_u64("sleep/banks", self.memory.banks.len() as u64)
                    .metric_u64("sleep/cmm_writes", self.cmm.writes)
                    .metric_u64("sleep/cmm_active_slots", self.cmm.active_slots() as u64)
                    .metric("sleep/dual_lambda", self.memory.dual.lambda)
                    .metric("sleep/last_ce", last_ce)
                    .metric("sleep/max_ce", last_max_ce)
                    .metric("sleep/last_kl", last_kl)
                    .metric("sleep/anchor_kl", last_anchor_kl)
                    .tensor1d("sleep/bank_b_norm_dist", &b_hist),
            );
        }

        Ok(json!({
            "consolidated": consolidated,
            "spawned_banks": spawned_banks,
            "total_banks": self.memory.banks.len(),
            "total_facts": total_facts,
            "dual_lambda": self.memory.dual.lambda,
            "last_ce": last_ce,
            "max_ce": last_max_ce,
            "last_kl": last_kl,
            "last_anchor_kl": last_anchor_kl,
            "saved_path": self.memory_path.display().to_string(),
            "cmm_writes": self.cmm.writes,
            "cmm_wake_writes": self.cmm.wake_writes,
            "cmm_active_slots": self.cmm.active_slots(),
            "cmm_saved_path": self.cmm_path.display().to_string(),
        }))
    }

    fn memory_probe(&mut self, req: &Value) -> Result<Value, String> {
        let query = req
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing 'query'".to_string())?;
        let (_, _, base_logits, taps) = self.prefill_text(query)?;
        let (cmm_rep, recalled) = self
            .extract_taps(&taps)
            .map(|(h23, h41, h48)| {
                let k = self.routing_key(h23, h41, h48);
                (self.cmm.probe(&k), self.cmm.recall_episodes(&k, 3, 0.45))
            })
            .unwrap_or_default();
        let (mod_logits, route) = self.apply_plastic_delta(&taps, &base_logits, None)?;
        let (routed_bank, cos_sim, gate) = match route {
            Some((bi, sim, g)) => (Some(bi), sim, g),
            None => (None, 0.0, 0.0),
        };
        Ok(json!({
            "routed_bank": routed_bank,
            "cos_sim": cos_sim,
            "gate": gate,
            "cmm_familiarity": cmm_rep.familiarity,
            "cmm_centered_familiarity": cmm_rep.centered_familiarity,
            "cmm_centered_surprise": cmm_rep.centered_surprise,
            "cmm_fast_resonance": cmm_rep.fast_resonance,
            "cmm_slow_resonance": cmm_rep.slow_resonance,
            "cmm_surprise": cmm_rep.surprise,
            "cmm_best_slot": cmm_rep.best_slot,
            "recalled_episodes": recalled,
            "top_base": self.top_tokens(&base_logits, 5),
            "top_plastic": self.top_tokens(&mod_logits, 5),
        }))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut gguf_path = String::from("/steam/llm/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf");
    let mut jld_path: Option<PathBuf> = None;
    let mut lora_path: Option<PathBuf> = None;
    let mut memory_path = PathBuf::from("./inkling_plastic.rpm1");
    let mut cmm_path_opt: Option<PathBuf> = None;
    let mut addr = String::from("127.0.0.1:8088");
    let mut use_gpu = false;
    let mut rank = 32usize;
    let mut cos_thresh = 0.85f32;
    let mut fact_cap = 12usize;
    let mut max_banks = 64usize;
    let mut obs_url: Option<String> = None;
    let mut obs_run = String::from("gamb/inkling_plastic");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => { i += 1; if let Some(s) = args.get(i) { gguf_path = s.clone(); } }
            "--jld" => { i += 1; if let Some(s) = args.get(i) { jld_path = Some(PathBuf::from(s)); } }
            "--lora" => { i += 1; if let Some(s) = args.get(i) { lora_path = Some(PathBuf::from(s)); } }
            "--memory" => { i += 1; if let Some(s) = args.get(i) { memory_path = PathBuf::from(s); } }
            "--cmm" => { i += 1; if let Some(s) = args.get(i) { cmm_path_opt = Some(PathBuf::from(s)); } }
            "--addr" => { i += 1; if let Some(s) = args.get(i) { addr = s.clone(); } }
            "--gpu" => { use_gpu = true; }
            "--rank" => { i += 1; rank = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(rank); }
            "--cos-thresh" => { i += 1; cos_thresh = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(cos_thresh); }
            "--fact-cap" => { i += 1; fact_cap = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(fact_cap); }
            "--max-banks" => { i += 1; max_banks = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(max_banks); }
            "--obs-url" => { i += 1; if let Some(s) = args.get(i) { obs_url = Some(s.clone()); } }
            "--obs-run" => { i += 1; if let Some(s) = args.get(i) { obs_run = s.clone(); } }
            "--help" | "-h" => {
                println!("Usage: inkling_serve [--gguf PATH] [--jld PATH] [--memory RPM1] [--cmm CMM1] [--addr HOST:PORT] [--gpu] [--rank N] [--cos-thresh F] [--fact-cap N] [--max-banks N] [--obs-url URL] [--obs-run ID]");
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    #[allow(unused_mut)]
    let mut model = QuantizedInkling2Model::open(&gguf_path)?;
    let tok = LlamaBpeTokenizer::from_gguf(&model.gguf)?;
    let d = model.cfg.hidden_size;

    if use_gpu {
        #[cfg(feature = "rocm")]
        {
            let vram = model.enable_gpu()?;
            eprintln!("[inkling_serve] GPU resident: {:.2} GiB VRAM", vram as f64 / (1024.0 * 1024.0 * 1024.0));
        }
        #[cfg(not(feature = "rocm"))]
        {
            return Err("--gpu requested but binary was built without --features rocm".into());
        }
    }

    let projector = match jld_path {
        Some(ref p) => {
            let proj = JldSubspaceProjector::load(p)?;
            eprintln!("[inkling_serve] Loaded JLD1 projector {} ({} layers)", p.display(), proj.layers.len());
            Some(proj)
        }
        None => None,
    };

    let memory = if memory_path.exists() {
        let m = RoutedPlasticMemory::load(&memory_path)?;
        eprintln!(
            "[inkling_serve] Loaded RPM1 checkpoint {} ({} banks, {} facts)",
            memory_path.display(),
            m.banks.len(),
            m.banks.iter().map(|b| b.fact_count).sum::<usize>()
        );
        m
    } else {
        RoutedPlasticMemory::new(d, rank, cos_thresh, fact_cap, max_banks)
    };

    let cmm_path = cmm_path_opt.unwrap_or_else(|| memory_path.with_extension("cmm1"));
    let d_key = projector
        .as_ref()
        .map(|p| {
            let l23k = p.layer(23).map_or(0, |l| l.k);
            let l41k = p.layer(41).map_or(0, |l| l.k);
            let c48k = if p.layer(48).is_some() { l41k } else { 0 };
            l23k + l41k + c48k
        })
        .filter(|&k| k > 0)
        .unwrap_or(d);
    let cmm = if cmm_path.exists() {
        let c = JSpaceCmm::load(&cmm_path)?;
        eprintln!(
            "[inkling_serve] Loaded CMM1 checkpoint {} (d_key={}, writes={}, active_slots={})",
            cmm_path.display(),
            c.d_key,
            c.writes,
            c.active_slots()
        );
        c
    } else {
        JSpaceCmm::new(d_key, d, 256)
    };

    let obs = obs_url
        .as_deref()
        .map(|u| ObsClient::new(u, &obs_run))
        .or_else(|| ObsClient::from_env(&obs_run));

    if let Some(ref oc) = obs {
        let ok = oc.log_config(json!({
            "model": "inkling-2-mini",
            "gpu": use_gpu,
            "rank": rank,
            "cos_thresh": cos_thresh,
            "fact_cap": fact_cap,
            "max_banks": max_banks,
        }));
        eprintln!("[inkling_serve] obs run={} connected={ok}", oc.run_id());
    }

    let qlora = match lora_path {
        Some(ref p) => {
            let set = LoraBankSet::load(p)?;
            let ad = set
                .get("multi_tap.residual_lora")
                .cloned()
                .ok_or_else(|| format!("LORA1 {} missing 'multi_tap.residual_lora'", p.display()))?;
            eprintln!(
                "[inkling_serve] Loaded LORA1 adapter {} (rank={}, b_norm={:.4})",
                p.display(),
                ad.rank,
                ad.b_fro_norm()
            );
            Some(ad)
        }
        None => None,
    };

    let server = InklingPlasticServer {
        model,
        tok,
        projector,
        qlora,
        memory,
        memory_path,
        cmm,
        cmm_path,
        use_gpu,
        waking_queue: Vec::new(),
        last_route: None,
        sleep_cycles: 0,
        obs,
        obs_step: 0,
    };

    serve(
        server,
        ServeConfig {
            addr,
            tool_prefix: "inkling".into(),
            server_name: "modgrad-inkling-plastic".into(),
        },
    )
    .map_err(|e| format!("serve error: {e}"))
}
