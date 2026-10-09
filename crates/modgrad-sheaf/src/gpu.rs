//! ROCm training path for the maze Sheaf-ADMM model (`--features rocm`).
//!
//! Two levels, both validated against the CPU references:
//!
//! - [`GpuCore`] — the ADMM core only (fused sweep kernels,
//!   `modgrad-device/kernels/sheaf.hip`), plugged into
//!   `traced::value_and_grad_fused` so the encoder/decoder stay on the CPU
//!   tape. Checked against `fused::admm_forward/backward`.
//! - [`GpuTrainer`] — the whole training step device-resident: encoder and
//!   decoder as hipBLAS GEMMs + small kernels, the core kernels in between,
//!   hand-written backward. Only the parameters go up and the gradients come
//!   down each step (~0.7 MB each way); the optimizer stays on the host
//!   (the ROCm AdamW kernel has a known registration bug). Checked against
//!   the tape's `train::train_step`.
//!
//! The kernels are compiled for the trained architecture (d_v=10, d_e=5,
//! rank 4, 8 directions) and sized for one workgroup per maze with the whole
//! sweep state in LDS — the in-distribution 19×19 graph (81 agents, 272
//! edges) fits; much larger graphs do not, and evaluation of those stays on
//! the CPU forward.

use modgrad_autograd::Tensor;
use modgrad_device::backend::sheaf_hip as sh;
use modgrad_device::backend::{BackendError, HipBuffer};

use crate::config::SheafConfig;
use crate::fused::{CoreParams, EncBatch, FusedGrads, FusedTopo};
use crate::traced::AdmmCore;

fn dev(n: usize) -> Result<HipBuffer, BackendError> {
    sh::alloc(n)
}
fn up(b: &HipBuffer, v: &[f32]) -> Result<(), BackendError> {
    b.copy_from_host(v)
}
fn down(b: &HipBuffer, n: usize) -> Result<Vec<f32>, BackendError> {
    let mut v = vec![0.0f32; n];
    b.copy_to_host(&mut v)?;
    Ok(v)
}
fn fp(b: &HipBuffer) -> *mut f32 {
    b.device_ptr() as *mut f32
}
fn up_ptr(b: &HipBuffer) -> *const u32 {
    b.device_ptr() as *const u32
}

/// A grow-only device buffer.
struct Buf {
    b: Option<HipBuffer>,
    cap: usize,
}
impl Buf {
    fn new() -> Self {
        Buf { b: None, cap: 0 }
    }
    fn ensure(&mut self, n: usize) -> Result<*mut f32, BackendError> {
        if self.cap < n || self.b.is_none() {
            self.b = Some(dev(n)?);
            self.cap = n.max(1);
        }
        Ok(fp(self.b.as_ref().unwrap()))
    }
    fn get(&self) -> &HipBuffer {
        self.b.as_ref().expect("buffer not allocated")
    }
}

fn check_arch(cfg: &SheafConfig) -> Result<(), BackendError> {
    if cfg.d_v != sh::CORE_DV
        || cfg.d_e != sh::CORE_DE
        || cfg.lora_rank != sh::CORE_RANK
        || cfg.num_directions != sh::CORE_NDIR
        || cfg.cg_iters > sh::CORE_MAXC
    {
        return Err(BackendError::Runtime(format!(
            "sheaf GPU kernels are built for d_v={} d_e={} r={} dirs={} cg<={}; config differs",
            sh::CORE_DV,
            sh::CORE_DE,
            sh::CORE_RANK,
            sh::CORE_NDIR,
            sh::CORE_MAXC
        )));
    }
    Ok(())
}

/// Device topology + core-state buffers shared by [`GpuCore`] and [`GpuTrainer`].
struct CoreDev {
    n_agents: usize,
    n_edges: usize,
    _topo: [HipBuffer; 6],
    eu: *const u32,
    ev: *const u32,
    esu: *const u32,
    esv: *const u32,
    inc_ptr: *const u32,
    inc: *const u32,
    zs: Buf,
    ys: Buf,
    xw: Buf,
    gxw: Buf,
    hist: Buf,
    g_rm: Buf,
    g_rho: Buf,
}

impl CoreDev {
    fn new(topo: &FusedTopo, cfg: &SheafConfig) -> Result<Self, BackendError> {
        check_arch(cfg)?;
        if !sh::kernels_present() {
            return Err(BackendError::Runtime("sheaf code object not built".into()));
        }
        sh::kernels()?;
        let n_agents = topo.n_agents;
        let n_edges = topo.n_edges();
        let shb = sh::core_shared_bytes(n_agents, n_edges, true);
        if shb > sh::MAX_SHARED_BYTES {
            return Err(BackendError::Runtime(format!(
                "graph too large for the fused GPU core: {n_agents} agents / {n_edges} edges need {shb} B LDS > {}",
                sh::MAX_SHARED_BYTES
            )));
        }
        let t = [
            sh::upload_u32(&topo.u)?,
            sh::upload_u32(&topo.v)?,
            sh::upload_u32(&topo.su)?,
            sh::upload_u32(&topo.sv)?,
            sh::upload_u32(&topo.inc_ptr)?,
            sh::upload_u32(&topo.inc)?,
        ];
        Ok(CoreDev {
            n_agents,
            n_edges,
            eu: up_ptr(&t[0]),
            ev: up_ptr(&t[1]),
            esu: up_ptr(&t[2]),
            esv: up_ptr(&t[3]),
            inc_ptr: up_ptr(&t[4]),
            inc: up_ptr(&t[5]),
            _topo: t,
            zs: Buf::new(),
            ys: Buf::new(),
            xw: Buf::new(),
            gxw: Buf::new(),
            hist: Buf::new(),
            g_rm: Buf::new(),
            g_rho: Buf::new(),
        })
    }

    /// Kernel argument block with the core-state pointers sized for this call.
    #[allow(clippy::too_many_arguments)]
    fn args(
        &mut self,
        p: &CoreParams,
        batch: usize,
        k_iters: usize,
        window: usize,
        enc: [*const f32; 8],
        genc: [*mut f32; 7],
    ) -> Result<sh::CoreArgs, BackendError> {
        let nv = self.n_agents * p.d_v;
        let zs = self.zs.ensure(batch * (k_iters + 1) * nv)?;
        let ys = self.ys.ensure(batch * (k_iters + 1) * nv)?;
        let xw = self.xw.ensure(batch * window * nv)?;
        let gxw = self.gxw.ensure(batch * window * nv)?;
        let hist = self.hist.ensure(batch * (3 * p.cg_iters + 1) * nv)?;
        let g_rm = self.g_rm.ensure(batch * p.n_dir * p.d_e * p.d_v)?;
        let g_rho = self.g_rho.ensure(batch)?;
        Ok(sh::CoreArgs {
            h: enc[0],
            qd: enc[1],
            q: enc[2],
            l1: enc[3],
            up: enc[4],
            la: enc[5],
            lb: enc[6],
            rm: enc[7],
            eu: self.eu,
            ev: self.ev,
            esu: self.esu,
            esv: self.esv,
            inc_ptr: self.inc_ptr,
            inc: self.inc,
            zs,
            ys,
            xw,
            gxw,
            g_h: genc[0],
            g_qd: genc[1],
            g_q: genc[2],
            g_l1: genc[3],
            g_up: genc[4],
            g_la: genc[5],
            g_lb: genc[6],
            g_rm,
            g_rho,
            hist,
            n_agents: self.n_agents as i32,
            n_edges: self.n_edges as i32,
            k_iters: k_iters as i32,
            window: window as i32,
            cg_iters: p.cg_iters as i32,
            rho: p.rho,
            gamma: p.gamma,
            scale: p.scale,
            eps: p.eps,
        })
    }

    /// Sum the per-maze restriction-map grad partials on the host.
    fn g_rm_sum(&self, p: &CoreParams, batch: usize) -> Result<Vec<f32>, BackendError> {
        let rmn = p.n_dir * p.d_e * p.d_v;
        let part = down(self.g_rm.get(), batch * rmn)?;
        let mut out = vec![0.0f32; rmn];
        for b in 0..batch {
            for i in 0..rmn {
                out[i] += part[b * rmn + i];
            }
        }
        Ok(out)
    }

    /// Sum the per-maze `d loss / d rho` partials on the host (f64 accumulate).
    fn g_rho_sum(&self, batch: usize) -> Result<f32, BackendError> {
        let part = down(self.g_rho.get(), batch)?;
        Ok(part.iter().map(|&x| x as f64).sum::<f64>() as f32)
    }
}

// ───────────────────────────── GpuCore ─────────────────────────────

/// The ADMM core on ROCm; encoder/decoder stay on the CPU tape.
pub struct GpuCore {
    d: CoreDev,
    enc: [Buf; 8],
    genc: [Buf; 7],
    last: (usize, usize, usize), // (batch, k, window) of the pending forward
}

impl GpuCore {
    pub fn new(topo: &FusedTopo, cfg: &SheafConfig, _batch_hint: usize) -> Result<Self, BackendError> {
        Ok(GpuCore {
            d: CoreDev::new(topo, cfg)?,
            enc: std::array::from_fn(|_| Buf::new()),
            genc: std::array::from_fn(|_| Buf::new()),
            last: (0, 0, 0),
        })
    }

    fn enc_ptrs(&mut self, enc: &EncBatch, rm: &[f32]) -> Result<[*const f32; 8], BackendError> {
        let parts: [&[f32]; 8] = [&enc.h, &enc.qd, &enc.q, &enc.l1, &enc.up, &enc.la, &enc.lb, rm];
        let mut out = [std::ptr::null(); 8];
        for (i, v) in parts.iter().enumerate() {
            let ptr = self.enc[i].ensure(v.len())?;
            up(self.enc[i].get(), v)?;
            out[i] = ptr;
        }
        Ok(out)
    }

    fn genc_ptrs(&mut self, enc: &EncBatch, zero: bool) -> Result<[*mut f32; 7], BackendError> {
        let lens = [enc.h.len(), enc.qd.len(), enc.q.len(), enc.l1.len(), enc.up.len(), enc.la.len(), enc.lb.len()];
        let mut out = [std::ptr::null_mut(); 7];
        for (i, &n) in lens.iter().enumerate() {
            out[i] = self.genc[i].ensure(n)?;
            if zero {
                unsafe { sh::zero(out[i], n)? };
            }
        }
        Ok(out)
    }

    pub fn try_forward(
        &mut self,
        p: &CoreParams,
        rm: &[f32],
        enc: &EncBatch,
        batch: usize,
        k_iters: usize,
        window: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let ep = self.enc_ptrs(enc, rm)?;
        let gp = self.genc_ptrs(enc, false)?;
        let a = self.d.args(p, batch, k_iters, window, ep, gp)?;
        unsafe { sh::core_fwd(&a, batch)? };
        self.last = (batch, k_iters, window);
        down(self.d.xw.get(), batch * window * self.d.n_agents * p.d_v)
    }

    pub fn try_backward(&mut self, p: &CoreParams, enc: &EncBatch, gxw: &[f32]) -> Result<FusedGrads, BackendError> {
        let (batch, k_iters, window) = self.last;
        let ep: [*const f32; 8] = std::array::from_fn(|i| fp(self.enc[i].get()) as *const f32);
        let gp = self.genc_ptrs(enc, true)?;
        let a = self.d.args(p, batch, k_iters, window, ep, gp)?;
        up(self.d.gxw.get(), gxw)?;
        unsafe { sh::core_bwd(&a, batch)? };
        let lens = [enc.h.len(), enc.qd.len(), enc.q.len(), enc.l1.len(), enc.up.len(), enc.la.len(), enc.lb.len()];
        let mut g: Vec<Vec<f32>> = Vec::with_capacity(7);
        for (i, &n) in lens.iter().enumerate() {
            g.push(down(self.genc[i].get(), n)?);
        }
        let rm = self.d.g_rm_sum(p, batch)?;
        let rho = self.d.g_rho_sum(batch)?;
        let mut it = g.into_iter();
        let mut nx = || it.next().unwrap();
        Ok(FusedGrads {
            enc: EncBatch { h: nx(), qd: nx(), q: nx(), l1: nx(), up: nx(), la: nx(), lb: nx() },
            rm,
            rho,
        })
    }
}

impl AdmmCore for GpuCore {
    type Saved = ();
    fn forward(
        &mut self,
        p: &CoreParams,
        rm: &[f32],
        enc: &EncBatch,
        batch: usize,
        k_iters: usize,
        window: usize,
    ) -> ((), Vec<f32>) {
        ((), self.try_forward(p, rm, enc, batch, k_iters, window).expect("GpuCore forward"))
    }
    fn backward(&mut self, p: &CoreParams, _rm: &[f32], enc: &EncBatch, _saved: (), gxw: &[f32], _batch: usize) -> FusedGrads {
        self.try_backward(p, enc, gxw).expect("GpuCore backward")
    }
}

// ───────────────────────────── GpuTrainer ─────────────────────────────

/// Indices of the flat params (`traced::param_tensors` order).
mod pi {
    pub const ENC_IN_SCALE: usize = 0;
    pub const ENC_W1: usize = 1;
    pub const ENC_B1: usize = 2;
    pub const COMM_W: usize = 3;
    pub const COMM_B: usize = 4;
    pub const COMM_LN_S: usize = 5;
    pub const COMM_LN_B: usize = 6;
    pub const QD_W: usize = 7;
    pub const QD_B: usize = 8;
    pub const Q_W: usize = 9;
    pub const Q_B: usize = 10;
    pub const L1_W: usize = 11;
    pub const L1_B: usize = 12;
    pub const UP_W: usize = 13;
    pub const UP_B: usize = 14;
    pub const LORA_LN_S: usize = 15;
    pub const LORA_LN_B: usize = 16;
    pub const LA_W: usize = 17;
    pub const LA_B: usize = 18;
    pub const LB_W: usize = 19;
    pub const LB_B: usize = 20;
    pub const DEC_IN_SCALE: usize = 21;
    pub const DEC_W1: usize = 22;
    pub const DEC_B1: usize = 23;
    pub const DEC_W2: usize = 24;
    pub const DEC_B2: usize = 25;
    pub const RM0: usize = 26;
    pub const RHO: usize = 34;
    pub const N: usize = 35;
}

/// The whole maze training step on ROCm (see module docs).
pub struct GpuTrainer {
    cfg: SheafConfig,
    d: CoreDev,
    blas: sh::Blas,
    /// Flat params on device, one buffer each (`param_tensors` order) + grads.
    params: Vec<HipBuffer>,
    grads: Vec<HipBuffer>,
    plens: Vec<usize>,
    // activations / scratch, grown on demand
    bufs: std::collections::HashMap<&'static str, Buf>,
}

impl GpuTrainer {
    pub fn new(topo: &FusedTopo, cfg: &SheafConfig, params: &[Tensor]) -> Result<Self, BackendError> {
        assert_eq!(params.len(), pi::N, "param count");
        debug_assert_eq!((pi::RM0, pi::RHO, pi::N), (crate::traced::RM_PARAM0, crate::traced::RHO_PARAM, crate::traced::N_PARAMS));
        let d = CoreDev::new(topo, cfg)?;
        let plens: Vec<usize> = params.iter().map(|t| t.data.len()).collect();
        let mut pb = Vec::new();
        let mut gb = Vec::new();
        for &n in &plens {
            pb.push(dev(n)?);
            gb.push(dev(n)?);
        }
        Ok(GpuTrainer {
            cfg: cfg.clone(),
            d,
            blas: sh::Blas::new()?,
            params: pb,
            grads: gb,
            plens,
            bufs: Default::default(),
        })
    }

    fn buf(&mut self, name: &'static str, n: usize) -> Result<*mut f32, BackendError> {
        self.bufs.entry(name).or_insert_with(Buf::new).ensure(n)
    }
    fn p(&self, i: usize) -> *const f32 {
        fp(&self.params[i]) as *const f32
    }
    fn g(&self, i: usize) -> *mut f32 {
        fp(&self.grads[i])
    }

    /// One training step: returns `(mean loss, grads)` in `param_tensors`
    /// order (including the learnable `rho_raw`) — the same contract as
    /// `train::train_step`. The ADMM penalty is read from `params[RHO]`.
    ///
    /// `patches` maze-major `[B·N, patch_len]`; `targets` maze-major
    /// `[B·N·ps·ps]` class indices.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        params: &[Tensor],
        patches: &[f32],
        targets: &[usize],
        batch: usize,
        k_iters: usize,
        loss_window: usize,
    ) -> Result<(f32, Vec<Tensor>), BackendError> {
        assert_eq!(params.len(), pi::N, "param count");
        let cfg = self.cfg.clone();
        let (dv, plen, eh, dh) = (cfg.d_v, cfg.patch_len(), cfg.enc_hidden, cfg.dec_hidden);
        let (ps, nc) = (cfg.patch, cfg.num_classes);
        let n = self.d.n_agents;
        let rows = batch * n;
        let w = loss_window.max(1).min(k_iters);
        let lw = cfg.num_directions * cfg.d_e * cfg.lora_rank; // 160
        let lbw = cfg.num_directions * cfg.d_v * cfg.lora_rank; // 320
        let p = CoreParams::new(&cfg, crate::traced::rho_from_params(params, &cfg));
        let s = self as *mut Self;
        // SAFETY (for the raw re-borrows below): `buf()` only touches
        // `self.bufs`, never `params`/`grads`/`d`/`blas`.
        let bf = |name: &'static str, len: usize| -> Result<*mut f32, BackendError> { unsafe { (*s).buf(name, len) } };

        // MG_PROFILE=1: per-phase wall time (forces a device sync at each mark).
        let prof = std::env::var("MG_PROFILE").as_deref() == Ok("1");
        let t0 = std::time::Instant::now();
        let mut last = 0.0f64;
        let mut mark = |what: &str| {
            if prof {
                let _ = sh::sync();
                let now = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!("  [gpu] {what:<16} {:7.2} ms", now - last);
                last = now;
            }
        };
        // ── upload params, zero grads ──
        for (i, t) in params.iter().enumerate() {
            up(&self.params[i], &t.data)?;
            unsafe { sh::zero(self.g(i), self.plens[i])? };
        }
        let patch = bf("patch", rows * plen)?;
        up(self.bufs["patch"].get(), patches)?;

        mark("upload");
        unsafe {
            let blas = &self.blas;
            // ── encoder forward ──
            let xn = bf("e_xn", rows * plen)?;
            let rinv = bf("e_rinv", rows)?;
            sh::rmsnorm_fwd(patch, self.p(pi::ENC_IN_SCALE), xn, rinv, rows, plen, cfg.rms_eps)?;
            let pre1 = bf("e_pre1", rows * eh)?;
            blas.sgemm(false, false, rows, eh, plen, 1.0, xn, self.p(pi::ENC_W1), 0.0, pre1)?;
            sh::bias_add(pre1, self.p(pi::ENC_B1), rows, eh)?;
            let hid = bf("e_hid", rows * eh)?;
            sh::act_fwd(pre1, hid, rows * eh, sh::Act::Gelu, 0.0)?;
            // heads reading hid
            let comm = bf("e_comm", rows * dv)?;
            blas.sgemm(false, false, rows, dv, eh, 1.0, hid, self.p(pi::COMM_W), 0.0, comm)?;
            sh::bias_add(comm, self.p(pi::COMM_B), rows, dv)?;
            let h = bf("e_h", rows * dv)?;
            let (c_mu, c_rs) = (bf("e_cmu", rows)?, bf("e_crs", rows)?);
            sh::layernorm_fwd(comm, self.p(pi::COMM_LN_S), self.p(pi::COMM_LN_B), h, c_mu, c_rs, rows, dv, cfg.ln_eps)?;
            let head = |wi: usize, bi: usize, pre: &'static str, out: &'static str, act: Option<sh::Act>, add: f32| -> Result<(*mut f32, *mut f32), BackendError> {
                let pr = bf(pre, rows * dv)?;
                blas.sgemm(false, false, rows, dv, eh, 1.0, hid, (*s).p(wi), 0.0, pr)?;
                sh::bias_add(pr, (*s).p(bi), rows, dv)?;
                let o = match act {
                    Some(a) => {
                        let o = bf(out, rows * dv)?;
                        sh::act_fwd(pr, o, rows * dv, a, add)?;
                        o
                    }
                    None => pr,
                };
                Ok((pr, o))
            };
            let (qd_pre, qd) = head(pi::QD_W, pi::QD_B, "e_qdpre", "e_qd", Some(sh::Act::SoftplusAdd), cfg.q_epsilon)?;
            let (_q_pre, q) = head(pi::Q_W, pi::Q_B, "e_q", "e_q", None, 0.0)?;
            let (l1_pre, l1) = head(pi::L1_W, pi::L1_B, "e_l1pre", "e_l1", Some(sh::Act::Softplus), 0.0)?;
            let (up_pre, upv) = head(pi::UP_W, pi::UP_B, "e_uppre", "e_up", Some(sh::Act::Softplus), 0.0)?;
            let lx = bf("e_lx", rows * eh)?;
            let (l_mu, l_rs) = (bf("e_lmu", rows)?, bf("e_lrs", rows)?);
            sh::layernorm_fwd(hid, self.p(pi::LORA_LN_S), self.p(pi::LORA_LN_B), lx, l_mu, l_rs, rows, eh, cfg.ln_eps)?;
            let la = bf("e_la", rows * lw)?;
            blas.sgemm(false, false, rows, lw, eh, 1.0, lx, self.p(pi::LA_W), 0.0, la)?;
            sh::bias_add(la, self.p(pi::LA_B), rows, lw)?;
            let lb = bf("e_lb", rows * lbw)?;
            blas.sgemm(false, false, rows, lbw, eh, 1.0, lx, self.p(pi::LB_W), 0.0, lb)?;
            sh::bias_add(lb, self.p(pi::LB_B), rows, lbw)?;
            // restriction maps: params RM0..RM0+8 are contiguous [d_e,d_v] each
            let rmn = cfg.num_directions * cfg.d_e * cfg.d_v;
            let rm = bf("rm", rmn)?;
            {
                let mut flat = Vec::with_capacity(rmn);
                for k in 0..cfg.num_directions {
                    flat.extend_from_slice(&params[pi::RM0 + k].data);
                }
                up(self.bufs["rm"].get(), &flat)?;
            }

            mark("encoder fwd");
            // ── core forward ──
            let gh = bf("g_h", rows * dv)?;
            let gqd = bf("g_qd", rows * dv)?;
            let gq = bf("g_q", rows * dv)?;
            let gl1 = bf("g_l1", rows * dv)?;
            let gup = bf("g_up", rows * dv)?;
            let gla = bf("g_la", rows * lw)?;
            let glb = bf("g_lb", rows * lbw)?;
            let a = (*s).d.args(
                &p,
                batch,
                k_iters,
                w,
                [h, qd, q, l1, upv, la, lb, rm].map(|x| x as *const f32),
                [gh, gqd, gq, gl1, gup, gla, glb],
            )?;
            sh::core_fwd(&a, batch)?;

            mark("core fwd");
            // ── decoder forward (rows ordered (maze, window, agent)) ──
            let drows = batch * w * n;
            let din = plen + dv;
            let cat = bf("d_cat", drows * din)?;
            sh::dec_cat(patch, a.xw, cat, batch, w, n, plen, dv)?;
            let dhn = bf("d_hn", drows * din)?;
            let drinv = bf("d_rinv", drows)?;
            sh::rmsnorm_fwd(cat, self.p(pi::DEC_IN_SCALE), dhn, drinv, drows, din, cfg.rms_eps)?;
            let dpre = bf("d_pre", drows * dh)?;
            blas.sgemm(false, false, drows, dh, din, 1.0, dhn, self.p(pi::DEC_W1), 0.0, dpre)?;
            sh::bias_add(dpre, self.p(pi::DEC_B1), drows, dh)?;
            let dhid = bf("d_hid", drows * dh)?;
            sh::act_fwd(dpre, dhid, drows * dh, sh::Act::Gelu, 0.0)?;
            let logits = bf("d_logits", drows * plen)?;
            blas.sgemm(false, false, drows, plen, dh, 1.0, dhid, self.p(pi::DEC_W2), 0.0, logits)?;
            sh::bias_add(logits, self.p(pi::DEC_B2), drows, plen)?;
            // targets per decoder row (maze, window, agent, cell)
            let cells = ps * ps;
            let crow = drows * cells;
            let mut tg: Vec<u32> = Vec::with_capacity(crow);
            for m in 0..batch {
                for _ in 0..w {
                    for a_ in 0..n {
                        let base = (m * n + a_) * cells;
                        tg.extend(targets[base..base + cells].iter().map(|&t| t as u32));
                    }
                }
            }
            let tgb = sh::upload_u32(&tg)?;
            let glog = bf("d_glog", drows * plen)?;
            let lrows = bf("d_lrows", crow)?;
            // loss = (1/W)·mean over (maze,agent,cell) rows, per window → 1/crow overall
            sh::softmax_ce(logits, tgb.device_ptr() as *const i32, glog, lrows, crow, nc, 1.0 / crow as f32)?;

            mark("decoder fwd+CE");
            // ── decoder backward ──
            blas.sgemm(true, false, dh, plen, drows, 1.0, dhid, glog, 0.0, self.g(pi::DEC_W2))?;
            sh::colsum(glog, self.g(pi::DEC_B2), drows, plen, false)?;
            let gdh = bf("d_ghid", drows * dh)?;
            blas.sgemm(false, true, drows, dh, plen, 1.0, glog, self.p(pi::DEC_W2), 0.0, gdh)?;
            sh::act_bwd(dpre, gdh, gdh, drows * dh, sh::Act::Gelu)?;
            blas.sgemm(true, false, din, dh, drows, 1.0, dhn, gdh, 0.0, self.g(pi::DEC_W1))?;
            sh::colsum(gdh, self.g(pi::DEC_B1), drows, dh, false)?;
            let ghn = bf("d_ghn", drows * din)?;
            blas.sgemm(false, true, drows, din, dh, 1.0, gdh, self.p(pi::DEC_W1), 0.0, ghn)?;
            let gcat = bf("d_gcat", drows * din)?;
            let gsrows = bf("d_gsrows", drows * din)?;
            sh::rmsnorm_bwd(cat, self.p(pi::DEC_IN_SCALE), drinv, ghn, gcat, gsrows, drows, din)?;
            sh::colsum(gsrows, self.g(pi::DEC_IN_SCALE), drows, din, false)?;
            sh::dec_cat_grad_x(gcat, a.gxw as *mut f32, drows, plen, dv)?;

            mark("decoder bwd");
            // ── core backward ──
            for (ptr, len) in [(gqd, rows * dv), (gq, rows * dv), (gl1, rows * dv), (gup, rows * dv), (gla, rows * lw), (glb, rows * lbw)] {
                sh::zero(ptr, len)?;
            }
            sh::core_bwd(&a, batch)?;

            mark("core bwd");
            // ── encoder backward ──
            let ghid = bf("e_ghid", rows * eh)?;
            let tmp = bf("e_tmp", rows * eh.max(lbw))?;
            // h = LN(comm): gcomm → W/b grads, ghid = gcomm·Wcᵀ (first write)
            let gcomm = bf("e_gcomm", rows * dv)?;
            let gsr = bf("e_gsr", rows * eh)?;
            sh::layernorm_bwd(comm, self.p(pi::COMM_LN_S), c_mu, c_rs, gh, gcomm, gsr, rows, dv, false)?;
            sh::colsum(gsr, self.g(pi::COMM_LN_S), rows, dv, false)?;
            sh::colsum(gh, self.g(pi::COMM_LN_B), rows, dv, false)?;
            blas.sgemm(true, false, eh, dv, rows, 1.0, hid, gcomm, 0.0, self.g(pi::COMM_W))?;
            sh::colsum(gcomm, self.g(pi::COMM_B), rows, dv, false)?;
            blas.sgemm(false, true, rows, eh, dv, 1.0, gcomm, self.p(pi::COMM_W), 0.0, ghid)?;
            // objective heads
            for (gout, pre, act, wi, bi) in [
                (gqd, qd_pre, Some(sh::Act::Softplus), pi::QD_W, pi::QD_B),
                (gq, std::ptr::null_mut(), None, pi::Q_W, pi::Q_B),
                (gl1, l1_pre, Some(sh::Act::Softplus), pi::L1_W, pi::L1_B),
                (gup, up_pre, Some(sh::Act::Softplus), pi::UP_W, pi::UP_B),
            ] {
                let gpre = match act {
                    Some(a_) => {
                        sh::act_bwd(pre, gout, gout, rows * dv, a_)?;
                        gout
                    }
                    None => gout,
                };
                blas.sgemm(true, false, eh, dv, rows, 1.0, hid, gpre, 0.0, (*s).g(wi))?;
                sh::colsum(gpre, (*s).g(bi), rows, dv, false)?;
                blas.sgemm(false, true, rows, eh, dv, 1.0, gpre, (*s).p(wi), 1.0, ghid)?;
            }
            // LoRA A/B (read lx = LN(hid))
            let glx = bf("e_glx", rows * eh)?;
            blas.sgemm(true, false, eh, lw, rows, 1.0, lx, gla, 0.0, self.g(pi::LA_W))?;
            sh::colsum(gla, self.g(pi::LA_B), rows, lw, false)?;
            blas.sgemm(false, true, rows, eh, lw, 1.0, gla, self.p(pi::LA_W), 0.0, glx)?;
            blas.sgemm(true, false, eh, lbw, rows, 1.0, lx, glb, 0.0, self.g(pi::LB_W))?;
            sh::colsum(glb, self.g(pi::LB_B), rows, lbw, false)?;
            blas.sgemm(false, true, rows, eh, lbw, 1.0, glb, self.p(pi::LB_W), 1.0, glx)?;
            sh::layernorm_bwd(hid, self.p(pi::LORA_LN_S), l_mu, l_rs, glx, ghid, gsr, rows, eh, true)?;
            sh::colsum(gsr, self.g(pi::LORA_LN_S), rows, eh, false)?;
            sh::colsum(glx, self.g(pi::LORA_LN_B), rows, eh, false)?;
            // hid = gelu(pre1), pre1 = xn·W1 + b1, xn = rmsnorm(patch)
            sh::act_bwd(pre1, ghid, ghid, rows * eh, sh::Act::Gelu)?;
            blas.sgemm(true, false, plen, eh, rows, 1.0, xn, ghid, 0.0, self.g(pi::ENC_W1))?;
            sh::colsum(ghid, self.g(pi::ENC_B1), rows, eh, false)?;
            let gxn = bf("e_gxn", rows * plen)?;
            blas.sgemm(false, true, rows, plen, eh, 1.0, ghid, self.p(pi::ENC_W1), 0.0, gxn)?;
            sh::rmsnorm_bwd(patch, self.p(pi::ENC_IN_SCALE), rinv, gxn, std::ptr::null_mut(), tmp, rows, plen)?;
            sh::colsum(tmp, self.g(pi::ENC_IN_SCALE), rows, plen, false)?;
        }

        mark("encoder bwd");
        // ── download ──
        let loss_rows = down(self.bufs["d_lrows"].get(), batch * w * n * ps * ps)?;
        let loss = (loss_rows.iter().map(|&x| x as f64).sum::<f64>() / loss_rows.len() as f64) as f32;
        let mut grads = Vec::with_capacity(pi::N);
        for (i, t) in params.iter().enumerate() {
            let g = down(&self.grads[i], self.plens[i])?;
            grads.push(Tensor { data: g, rows: t.rows, cols: t.cols });
        }
        let grm = self.d.g_rm_sum(&p, batch)?;
        let blk = cfg.d_e * cfg.d_v;
        for k in 0..cfg.num_directions {
            grads[pi::RM0 + k].data.copy_from_slice(&grm[k * blk..(k + 1) * blk]);
        }
        // d/d rho_raw = (Σ_mazes d/d rho) · sigmoid(rho_raw + invsp(rho_init))
        grads[pi::RHO].data[0] = self.d.g_rho_sum(batch)? * crate::traced::rho_raw_chain(params, &cfg);
        mark("download");
        Ok((loss, grads))
    }
}
