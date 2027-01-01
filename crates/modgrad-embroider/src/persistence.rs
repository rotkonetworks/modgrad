//! EM-01: persistence-based region/feature survival.
//!
//! 0-dim sublevel-set persistence of the edge-strength field `s`
//! (EmbroiderAnything §3.1) on the 4-connected pixel grid graph.
//! Pixels are activated in increasing `s` (ties by scan order, so the
//! result is deterministic); when an activated pixel joins an active
//! component, any younger component (born from a higher minimum) dies
//! at that saddle. Its persistence is `saddle - min`. The elder
//! component (deeper minimum; scan order breaks ties) survives, so a
//! thin high-contrast feature survives on persistence alone,
//! regardless of area. The global-minimum basin never dies.
//!
//! Panics on zero dimensions, a length mismatch, or non-finite `s`.

/// One persistence basin. `label` is the representative pixel index:
/// the first pixel of the basin's minimum plateau in scan order.
/// `min` is the basin's minimum `s`, `pers` its persistence
/// (`f64::INFINITY` only for the global-minimum basin), and `area`
/// the number of pixels in the basin when it died (for the final
/// survivor: when the field was fully activated).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Basin {
    pub label: usize,
    pub min: f64,
    pub pers: f64,
    pub area: usize,
}

fn check(s: &[f64], w: usize, h: usize) {
    assert!(w > 0 && h > 0, "persistence: dimensions must be non-zero");
    assert_eq!(s.len(), w * h, "persistence: s.len() must equal w * h");
    assert!(
        s.iter().all(|v| v.is_finite()),
        "persistence: s must be finite"
    );
}

fn neighbours(idx: usize, w: usize, h: usize) -> [Option<usize>; 4] {
    let (x, y) = (idx % w, idx / w);
    [
        if x > 0 { Some(idx - 1) } else { None },
        if x + 1 < w { Some(idx + 1) } else { None },
        if y > 0 { Some(idx - w) } else { None },
        if y + 1 < h { Some(idx + w) } else { None },
    ]
}

/// Per-basin record produced by the union-find sweep. `parent` is the
/// birth-pixel (label) of the elder basin this one died into, or
/// `None` for the global-minimum basin. `min` is the basin's minimum
/// `s`; `death_saddle` is the saddle value at death (the `s` of the
/// pixel whose activation merged it); `size` is the basin's pixel
/// count when it died.
#[derive(Clone)]
struct Alive {
    rep: usize, // birth pixel = basin label
    min: f64,
    size: usize,
}

struct Dead {
    label: usize,
    min: f64,
    pers: f64,
    area: usize,
    into: usize, // elder basin label it merged into
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

struct Result {
    basins: Vec<Basin>, // every basin, by birth (increasing s, scan tie-break)
    parents: Vec<Option<usize>>, // per basin index: elder basin index
}

fn compute(s: &[f64], w: usize, h: usize) -> Result {
    check(s, w, h);
    let n = w * h;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| s[a].total_cmp(&s[b]).then(a.cmp(&b)));

    // A component root is the birth pixel of the component's elder basin.
    let mut parent: Vec<usize> = (0..n).collect();
    let mut alive: Vec<Option<Alive>> = std::iter::repeat_with(|| None).take(n).collect(); // keyed by root (birth pixel)
    let mut active = vec![false; n];
    let mut dead: Vec<Dead> = Vec::new();

    for &idx in &order {
        active[idx] = true;
        parent[idx] = idx;
        alive[idx] = Some(Alive { rep: idx, min: s[idx], size: 1 });
        let mut root = idx;
        for n in neighbours(idx, w, h).into_iter().flatten() {
            if !active[n] {
                continue;
            }
            let r = find(&mut parent, n);
            if r == root {
                continue;
            }
            // Merge components r and root at saddle s[idx]: the
            // component born from the higher minimum dies.
            let (a_min, a_rep) = {
                let c = alive[root].as_ref().unwrap();
                (c.min, c.rep)
            };
            let (b_min, b_rep) = {
                let c = alive[r].as_ref().unwrap();
                (c.min, c.rep)
            };
            let (dying, elder) = if b_min < a_min || (b_min == a_min && b_rep < a_rep) {
                (root, r) // r is elder
            } else {
                (r, root) // root is elder
            };
            let d = alive[dying].take().unwrap();
            let e = alive[elder].as_mut().unwrap();
            e.size += d.size;
            dead.push(Dead {
                label: d.rep,
                min: d.min,
                pers: s[idx] - d.min,
                area: d.size,
                into: e.rep,
            });
            parent[dying] = elder;
            root = elder;
        }
    }

    let mut basins = Vec::with_capacity(dead.len() + 1);
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(dead.len() + 1);
    // Birth order = activation order restricted to pixels with no
    // active neighbour at activation. Recompute via order: a pixel is
    // a birth iff every neighbour was inactive when it was activated.
    let mut seen = vec![false; n];
    let mut roots: Vec<usize> = Vec::new();
    for &idx in &order {
        if neighbours(idx, w, h)
            .into_iter()
            .flatten()
            .all(|n| !seen[n])
        {
            roots.push(idx);
        }
        seen[idx] = true;
    }
    let index_of = |label: usize, roots: &[usize]| -> usize {
        roots.iter().position(|&r| r == label).unwrap()
    };
    // The sole survivor is the root whose alive entry remains.
    let survivor = roots
        .iter()
        .find(|&&r| alive[r].is_some())
        .copied()
        .expect("at least one basin survives");
    let surv = alive[survivor].as_ref().unwrap();
    for &r in &roots {
        if r == survivor {
            basins.push(Basin {
                label: r,
                min: surv.min,
                pers: f64::INFINITY,
                area: surv.size,
            });
            parents.push(None);
        } else {
            let d = dead.iter().find(|d| d.label == r).unwrap();
            basins.push(Basin {
                label: d.label,
                min: d.min,
                pers: d.pers,
                area: d.area,
            });
            parents.push(Some(index_of(d.into, &roots)));
        }
    }
    debug_assert_eq!(basins.len(), parents.len());
    Result { basins, parents }
}

/// All persistence basins of `s`, in activation order (increasing
/// `s`, ties by scan order). The last basin is the global-minimum
/// basin (`pers = f64::INFINITY`, `area = w*h`).
pub fn persistence_basins(s: &[f64], w: usize, h: usize) -> Vec<Basin> {
    compute(s, w, h).basins
}

/// Merge `labels` (dense `u32`, e.g. from
/// [`crate::watershed::watershed`]) by persistence: every basin with
/// `pers < tau_p` merges into the elder basin across its lowest
/// saddle, chained transitively to a survivor with `pers >= tau_p`
/// or the global-minimum basin. `labels` is relabelled densely
/// from `0`, in scan order of first occurrence. Returns the new
/// region count. `tau_p <= 0` (or NaN) keeps every region.

/// Every watershed region is seeded at a basin minimum, so the
/// basin whose representative pixel lies in a region maps that
/// region to the basin. A region containing no representative
/// pixel is kept as its own region (identity preserved).
pub fn merge_by_persistence(
    labels: &mut [u32],
    s: &[f64],
    w: usize,
    h: usize,
    tau_p: f64,
) -> usize {
    let res = compute(s, w, h);
    assert_eq!(
        labels.len(),
        w * h,
        "persistence: labels.len() must equal w * h"
    );
    if !(tau_p > 0.0) {
        return dense_compact(labels);
    }
    let n = res.basins.len();
    // Pixel -> basin index, via each basin's representative pixel.
    let mut pixel_to_basin = vec![usize::MAX; w * h];
    for (bi, b) in res.basins.iter().enumerate() {
        pixel_to_basin[b.label] = bi;
    }
    // Input label -> its basin (first representative pixel wins).
    let mut label_to_basin: Vec<Option<usize>> = Vec::new();
    for (i, &l) in labels.iter().enumerate() {
        let l = l as usize;
        if label_to_basin.len() <= l {
            label_to_basin.resize(l + 1, None);
        }
        if label_to_basin[l].is_none() {
            if pixel_to_basin[i] != usize::MAX {
                label_to_basin[l] = Some(pixel_to_basin[i]);
            }
        }
    }
    // Resolve each basin up the parent chain to a pers >= tau_p
    // survivor (the global-minimum basin always qualifies).
    let mut resolve = vec![usize::MAX; n];
    for bi in 0..n {
        let mut cur = bi;
        while res.basins[cur].pers < tau_p {
            cur = res.parents[cur].expect("finite pers has a parent");
        }
        resolve[bi] = cur;
    }
    // New dense label per surviving basin, assigned by first
    // occurrence of any region that resolves to it.
    let mut survivor_id: Vec<Option<u32>> = vec![None; n];
    let mut next = 0u32;
    for (i, &l) in labels.iter().enumerate() {
        let _ = i;
        let Some(bi) = label_to_basin.get(l as usize).copied().flatten() else {
            continue;
        };
        let surv = resolve[bi];
        if survivor_id[surv].is_none() {
            survivor_id[surv] = Some(next);
            next += 1;
        }
    }
    for l in labels.iter_mut() {
        if let Some(Some(bi)) = label_to_basin.get(*l as usize) {
            *l = survivor_id[resolve[*bi]].unwrap();
        }
    }
    dense_compact(labels)
}

/// Relabels `labels` densely from `0` in first-occurrence order.
fn dense_compact(labels: &mut [u32]) -> usize {
    let mut mapping: Vec<(u32, u32)> = Vec::new();
    for l in labels.iter_mut() {
        if let Some(&(_, new)) = mapping.iter().find(|(old, _)| *old == *l) {
            *l = new;
        } else {
            mapping.push((*l, mapping.len() as u32));
            *l = mapping.len() as u32 - 1;
        }
    }
    mapping.len()
}
