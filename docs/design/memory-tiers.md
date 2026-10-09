# Memory tiers

Every memory in the system, one row each. A store not in this table must not exist.

| Tier | Timescale | Holds | Write rule | Reset | Type | Status |
|---|---|---|---|---|---|---|
| Activations | Tick | current neural state | recurrence | every Sample | CTM state | exists |
| Fast weights | Sample | associations formed while thinking | gated delta rule (Gated DeltaNet form) | every Sample | `GatedDeltaMemory` | exists |
| Transsaccadic | Tick → Sample | ≈4 abstract object slots bridging glimpses | integrate on each read; maskable | every Sample | `TranssaccadicMemory: WorkingMemory` | spec ([perception.md](perception.md)) |
| Working memory | Sample | M_L learned tokens (what is held in mind) | memory-update block over [sink; B; STM] every k ticks | `Reset::{Learned, Seeded}` | CMM bank `: WorkingMemory` | in progress (`feat/cmm`) |
| Episodic | Sample → years | bound facets: what/where/when/feeling/outcome | one-shot, no gradient; evict by strength | never (persisted, versioned) | `EpisodeStore` | being rebuilt |
| Reflexes | Sample → years | trigger → logit nudges (hard constraints) | one-shot conditioning; extinction in sleep | never | `Reflex` (CRI) | exists |
| Cerebellar readout | Sleep | calibration above the bus layers | `refine()`, accepted only after a held-out check | never | `Refine` | spec |
| Weights | Sleep / training | skills | local rules online (PC-ALM, three-factor), replay in sleep | never | — | partial |

**Invariants**
- Each tier has exactly one implementation. `HippocampalCAM`, `ReplayBuffer` and the per-episode `kv_buffer` are removed or folded into a row above.
- Links between tiers are explicit functions, never shared mutable state: `EpisodeStore::recall → WorkingMemory::Reset::Seeded`; final working memory → `Episode.facet`; transsaccadic slots → working memory at episode end.
- Keys written by any long-lived tier carry an `EncoderId`; mismatched keys are refused, never matched.
