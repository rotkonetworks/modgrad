//! OpenRouter-style PropAMM compute aggregator + DeFi liquidity pool (`RouterPool`).
//!
//! - LPs deposit UM and earn routing spreads (`spread_bps`) + ZODA fraud-slash recoveries (80%).
//! - Providers quote dynamic utilization curves (`base_price_um * (1 + slope * util)`) and post
//!   slashable bonds (`>= MIN_PROVIDER_BOND_UM`).
//! - Buyers hit one shielded/pooled balance and get automatic best-price routing for a minimum
//!   ZODA-verified quality tier (`bf16 >= fp8 >= q4`).
//! - Exact accounting conservation holds across every operation:
//!   `pool_cash_um == lp_equity_um + sum(buyers) + sum(providers_owed) + sum(auditor_bounties)`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::crypto::{hex_encode, Hash32, PayWordChannel, SplitMix64};
use crate::speed::{SpeedTier, VerifiedSpeedAttestation};
use crate::zoda::{PrecisionTier, ZodaAuditReport};

/// Minimum slashable provider bond (`1,000 UM` in micro-UM).
pub const MIN_PROVIDER_BOND_UM: u64 = 1_000_000_000;
/// Default LP routing spread (`1.5%`, vs OpenRouter's centralized 5%).
pub const DEFAULT_SPREAD_BPS: u64 = 150;
/// Fraction of slashed bond awarded to the ZODA auditor (20%; remaining 80% goes to LPs).
pub const DEFAULT_AUDITOR_BOUNTY_BPS: u64 = 2_000;

/// Dynamic PropAMM quote curve for a compute provider.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PropAmmQuote {
    /// Base price in micro-UM per credit unit (e.g. 1,000 AI tokens).
    pub base_price_um: u64,
    /// Surge slope in bps added linearly at 100% utilization (e.g. `10_000` = 2× at full load).
    pub slope_bps: u64,
    /// Nominal capacity in concurrent credit units / TPS slots.
    pub capacity_tps: u64,
    /// Current active/recent load slots.
    pub active_inflight: u64,
}

impl PropAmmQuote {
    pub fn utilization_bps(&self) -> u64 {
        if self.capacity_tps == 0 {
            return 10_000;
        }
        ((self.active_inflight as u128 * 10_000) / self.capacity_tps as u128).min(10_000) as u64
    }

    pub fn effective_price_um(&self) -> u64 {
        let util = self.utilization_bps() as u128;
        let mult_bps = 10_000u128 + (self.slope_bps as u128 * util) / 10_000u128;
        ((self.base_price_um as u128 * mult_bps) / 10_000u128) as u64
    }
}

/// Registered compute provider node inside the PropAMM router.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderNode {
    pub provider_id: String,
    pub model_name: String,
    pub model_id: Hash32,
    pub quality_tier: PrecisionTier,
    pub endpoint: Option<String>,
    pub bond_um: u64,
    pub quote: PropAmmQuote,
    pub ewma_ttft_ms: f64,
    pub verified_tok_per_s: f64,
    pub verified_speed_tier: Option<SpeedTier>,
    pub sla_target_ttft_ms: f64,
    pub sla_target_tps: f64,
    pub sla_penalty_bps: u64,
    pub served_requests: u64,
    pub served_units: u64,
    pub earned_um: u64,
    pub zoda_audits_passed: u64,
    pub slashed: bool,
    /// Actual precision executed in local simulation mode (lets demos test cheating providers).
    pub simulate_actual_precision: PrecisionTier,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteReceipt {
    pub provider_id: String,
    pub model_name: String,
    pub quality_tier: PrecisionTier,
    pub verified_speed_tier: Option<SpeedTier>,
    pub sla_met: bool,
    pub sla_discount_um: u64,
    pub units: u64,
    pub provider_cost_um: u64,
    pub spread_um: u64,
    pub buyer_total_um: u64,
    pub payword_units: u64,
    pub payword_hex: String,
    pub channel_id_hex: String,
    pub zoda_root_hex: String,
    pub zoda_k: usize,
    pub zoda_n: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlashReceipt {
    pub provider_id: String,
    pub auditor_id: String,
    pub slashed_um: u64,
    pub auditor_bounty_um: u64,
    pub pool_recovery_um: u64,
    pub measured_rel_l2: f32,
    pub max_allowed_eps: f32,
}

/// DeFi Compute Router Pool aggregating LP liquidity, buyer balances, PayWord channels,
/// PropAMM quotes, and ZODA fraud-slash settlement.
#[derive(Clone, Debug)]
pub struct RouterPool {
    pub spread_bps: u64,
    pub auditor_bounty_bps: u64,
    pub pool_cash_um: u64,
    pub total_lp_shares: u128,
    pub lp_shares: BTreeMap<String, u128>,
    pub lp_equity_um: u64,
    pub buyer_balances_um: BTreeMap<String, u64>,
    pub provider_owed_um: BTreeMap<String, u64>,
    pub auditor_bounties_um: BTreeMap<String, u64>,
    pub providers: BTreeMap<String, ProviderNode>,
    pub channels: BTreeMap<String, PayWordChannel>,
    pub total_routed_requests: u64,
    pub total_spread_earned_um: u64,
    pub total_slashed_um: u64,
    rng: SplitMix64,
}

impl RouterPool {
    pub fn new(spread_bps: u64) -> Self {
        Self {
            spread_bps: spread_bps.min(2_500),
            auditor_bounty_bps: DEFAULT_AUDITOR_BOUNTY_BPS,
            pool_cash_um: 0,
            total_lp_shares: 0,
            lp_shares: BTreeMap::new(),
            lp_equity_um: 0,
            buyer_balances_um: BTreeMap::new(),
            provider_owed_um: BTreeMap::new(),
            auditor_bounties_um: BTreeMap::new(),
            providers: BTreeMap::new(),
            channels: BTreeMap::new(),
            total_routed_requests: 0,
            total_spread_earned_um: 0,
            total_slashed_um: 0,
            rng: SplitMix64(0xF109_20D4_B33F_2026),
        }
    }

    /// Deposit UM as an LP and mint vault shares (ERC-4626 floor rounding).
    pub fn deposit_lp(&mut self, lp_id: &str, amount_um: u64) -> Result<u128, String> {
        if amount_um == 0 {
            return Err("deposit amount must be > 0".into());
        }
        let shares = if self.total_lp_shares == 0 || self.lp_equity_um == 0 {
            amount_um as u128
        } else {
            (amount_um as u128)
                .checked_mul(self.total_lp_shares)
                .ok_or_else(|| "share math overflow".to_string())?
                / (self.lp_equity_um as u128)
        };
        if shares == 0 {
            return Err("deposit too small to mint shares".into());
        }
        self.pool_cash_um = self
            .pool_cash_um
            .checked_add(amount_um)
            .ok_or_else(|| "pool cash overflow".to_string())?;
        self.lp_equity_um = self
            .lp_equity_um
            .checked_add(amount_um)
            .ok_or_else(|| "lp equity overflow".to_string())?;
        self.total_lp_shares = self
            .total_lp_shares
            .checked_add(shares)
            .ok_or_else(|| "total shares overflow".to_string())?;
        *self.lp_shares.entry(lp_id.to_string()).or_insert(0) += shares;
        Ok(shares)
    }

    /// Burn LP shares and withdraw proportional UM equity (including spreads + slash recoveries).
    pub fn withdraw_lp(&mut self, lp_id: &str, shares: u128) -> Result<u64, String> {
        if shares == 0 {
            return Err("withdraw shares must be > 0".into());
        }
        let held = self.lp_shares.get(lp_id).copied().unwrap_or(0);
        if shares > held {
            return Err(format!("insufficient LP shares: have {held}, want {shares}"));
        }
        let out_um = (shares
            .checked_mul(self.lp_equity_um as u128)
            .ok_or_else(|| "withdraw math overflow".to_string())?
            / self.total_lp_shares) as u64;
        if out_um > self.pool_cash_um || out_um > self.lp_equity_um {
            return Err("pool liquidity insufficient".into());
        }
        *self.lp_shares.get_mut(lp_id).unwrap() -= shares;
        self.total_lp_shares -= shares;
        self.lp_equity_um -= out_um;
        self.pool_cash_um -= out_um;
        Ok(out_um)
    }

    pub fn share_price(&self) -> f64 {
        if self.total_lp_shares == 0 {
            1.0
        } else {
            self.lp_equity_um as f64 / self.total_lp_shares as f64
        }
    }

    pub fn deposit_buyer(&mut self, buyer_id: &str, amount_um: u64) -> Result<(), String> {
        if amount_um == 0 {
            return Err("buyer deposit must be > 0".into());
        }
        self.pool_cash_um = self
            .pool_cash_um
            .checked_add(amount_um)
            .ok_or_else(|| "pool cash overflow".to_string())?;
        *self.buyer_balances_um.entry(buyer_id.to_string()).or_insert(0) += amount_um;
        Ok(())
    }

    /// Register a bonded compute provider and open a pooled PayWord channel for it.
    pub fn register_provider(
        &mut self,
        node: ProviderNode,
        channel_credits: u64,
    ) -> Result<(), String> {
        if node.bond_um < MIN_PROVIDER_BOND_UM {
            return Err(format!(
                "provider bond {} < minimum {MIN_PROVIDER_BOND_UM}",
                node.bond_um
            ));
        }
        if channel_credits == 0 {
            return Err("channel_credits must be > 0".into());
        }
        let seed = self.rng.next_hash32();
        let ch = PayWordChannel::open(
            &node.provider_id,
            channel_credits,
            node.quote.base_price_um,
            seed,
        );
        let id = node.provider_id.clone();
        self.channels.insert(id.clone(), ch);
        self.providers.insert(id, node);
        Ok(())
    }

    /// Select the cheapest active non-slashed provider meeting `model_name`, `min_tier`,
    /// and optional `min_speed`. Tie-breaks by lower EWMA TTFT latency.
    pub fn select_best_provider_with_speed(
        &self,
        model_name: &str,
        min_tier: PrecisionTier,
        min_speed: Option<SpeedTier>,
    ) -> Result<String, String> {
        let want_model = model_name.trim().to_ascii_lowercase();
        let mut best: Option<(&ProviderNode, u64)> = None;
        for p in self.providers.values() {
            if p.slashed {
                continue;
            }
            if !want_model.is_empty() && p.model_name.to_ascii_lowercase() != want_model {
                continue;
            }
            if p.quality_tier.rank() < min_tier.rank() {
                continue;
            }
            if let Some(req_speed) = min_speed {
                let got_rank = p.verified_speed_tier.map(|t| t.rank()).unwrap_or(0);
                if got_rank < req_speed.rank() {
                    continue;
                }
            }
            let price = p.quote.effective_price_um();
            match best {
                None => best = Some((p, price)),
                Some((bp, bprice)) => {
                    if price < bprice || (price == bprice && p.ewma_ttft_ms < bp.ewma_ttft_ms) {
                        best = Some((p, price));
                    }
                }
            }
        }
        best.map(|(p, _)| p.provider_id.clone()).ok_or_else(|| {
            format!(
                "no eligible provider for `{model_name}` tier>={} speed>={}",
                min_tier.as_str(),
                min_speed.map(|s| s.as_str()).unwrap_or("any")
            )
        })
    }

    /// Select the cheapest active non-slashed provider meeting `model_name` and `min_tier`.
    /// Tie-breaks by lower EWMA TTFT latency.
    pub fn select_best_provider(
        &self,
        model_name: &str,
        min_tier: PrecisionTier,
    ) -> Result<String, String> {
        self.select_best_provider_with_speed(model_name, min_tier, None)
    }

    /// Record a verified Simplex-slot + ZODA speed attestation.
    /// Grants the verified `SpeedTier` badge on pass, or slashes the provider bond on ZODA failure.
    pub fn record_speed_attestation(
        &mut self,
        att: &VerifiedSpeedAttestation,
        auditor_id: &str,
        slash_bps: u64,
    ) -> Result<Option<SlashReceipt>, String> {
        if att.valid {
            let p = self
                .providers
                .get_mut(&att.provider_id)
                .ok_or_else(|| format!("unknown provider `{}`", att.provider_id))?;
            p.verified_tok_per_s = att.proven_tok_per_s;
            p.verified_speed_tier = att.speed_tier;
            p.zoda_audits_passed += 1;
            Ok(None)
        } else {
            let slash = self.apply_zoda_slash(
                &att.provider_id,
                auditor_id,
                &att.zoda_audit,
                slash_bps,
            )?;
            Ok(Some(slash))
        }
    }

    /// Route an inference request via PropAMM with optional `min_speed` filtering and
    /// automatic SLA penalty discount if observed TTFT or tok/s misses the provider's SLA.
    #[allow(clippy::too_many_arguments)]
    pub fn route_and_settle_with_sla(
        &mut self,
        buyer_id: &str,
        model_name: &str,
        min_tier: PrecisionTier,
        min_speed: Option<SpeedTier>,
        units: u64,
        zoda_root: &Hash32,
        zoda_k: usize,
        zoda_n: usize,
        observed_ttft_ms: Option<f64>,
        observed_tok_per_s: Option<f64>,
    ) -> Result<RouteReceipt, String> {
        if units == 0 {
            return Err("units must be > 0".into());
        }
        let provider_id = self.select_best_provider_with_speed(model_name, min_tier, min_speed)?;
        let (unit_price, qtier, mname, vspeed, sla_ttft, sla_tps, sla_pen_bps) = {
            let p = &self.providers[&provider_id];
            (
                p.quote.effective_price_um(),
                p.quality_tier,
                p.model_name.clone(),
                p.verified_speed_tier,
                p.sla_target_ttft_ms,
                p.sla_target_tps,
                p.sla_penalty_bps.min(10_000),
            )
        };
        let gross_cost = unit_price
            .checked_mul(units)
            .ok_or_else(|| "provider cost overflow".to_string())?;
        let missed_ttft = observed_ttft_ms.is_some_and(|t| sla_ttft > 0.0 && t > sla_ttft);
        let missed_tps = observed_tok_per_s.is_some_and(|s| sla_tps > 0.0 && s < sla_tps);
        let sla_met = !missed_ttft && !missed_tps;
        let sla_discount = if sla_met {
            0
        } else {
            ((gross_cost as u128 * sla_pen_bps as u128) / 10_000u128) as u64
        };
        let provider_cost = gross_cost - sla_discount;
        let spread = ((provider_cost as u128 * self.spread_bps as u128) / 10_000u128) as u64;
        let buyer_total = provider_cost
            .checked_add(spread)
            .ok_or_else(|| "buyer total overflow".to_string())?;

        let buyer_bal = self.buyer_balances_um.get(buyer_id).copied().unwrap_or(0);
        if buyer_bal < buyer_total {
            return Err(format!(
                "insufficient buyer balance: have {buyer_bal} um, need {buyer_total} um"
            ));
        }

        // Advance pooled PayWord channel.
        let ch = self
            .channels
            .get_mut(&provider_id)
            .ok_or_else(|| "missing PayWord channel for provider".to_string())?;
        let (pw_units, pw_preimage) = ch.mint_payment(units)?;
        let ch_hex = ch.channel_id_hex();

        // Exact balance-preserving transfers.
        *self.buyer_balances_um.get_mut(buyer_id).unwrap() -= buyer_total;
        *self
            .provider_owed_um
            .entry(provider_id.clone())
            .or_insert(0) += provider_cost;
        self.lp_equity_um = self
            .lp_equity_um
            .checked_add(spread)
            .ok_or_else(|| "lp equity overflow".to_string())?;
        self.total_spread_earned_um += spread;
        self.total_routed_requests += 1;

        let p = self.providers.get_mut(&provider_id).unwrap();
        p.served_requests += 1;
        p.served_units += units;
        p.earned_um += provider_cost;
        if let Some(ttft) = observed_ttft_ms {
            p.ewma_ttft_ms = p.ewma_ttft_ms * 0.8 + ttft * 0.2;
        }
        p.quote.active_inflight = (p.quote.active_inflight + units).min(p.quote.capacity_tps);

        Ok(RouteReceipt {
            provider_id,
            model_name: mname,
            quality_tier: qtier,
            verified_speed_tier: vspeed,
            sla_met,
            sla_discount_um: sla_discount,
            units,
            provider_cost_um: provider_cost,
            spread_um: spread,
            buyer_total_um: buyer_total,
            payword_units: pw_units,
            payword_hex: hex_encode(&pw_preimage),
            channel_id_hex: ch_hex,
            zoda_root_hex: hex_encode(zoda_root),
            zoda_k,
            zoda_n,
        })
    }

    /// Route an inference request via PropAMM, advance the provider's pooled PayWord channel,
    /// charge buyer `provider_cost + spread`, credit LPs the spread, and return a receipt.
    pub fn route_and_settle_unit(
        &mut self,
        buyer_id: &str,
        model_name: &str,
        min_tier: PrecisionTier,
        units: u64,
        zoda_root: &Hash32,
        zoda_k: usize,
        zoda_n: usize,
    ) -> Result<RouteReceipt, String> {
        self.route_and_settle_with_sla(
            buyer_id,
            model_name,
            min_tier,
            None,
            units,
            zoda_root,
            zoda_k,
            zoda_n,
            None,
            None,
        )
    }

    /// Record a passing ZODA audit on a provider.
    pub fn record_zoda_pass(&mut self, provider_id: &str) {
        if let Some(p) = self.providers.get_mut(provider_id) {
            p.zoda_audits_passed += 1;
        }
    }

    /// Slash a provider whose ZODA 1-layer MLP spot check failed.
    /// Brings `slashed_um` from the provider's external escrowed bond into `pool_cash_um`,
    /// awards `auditor_bounty_bps` (20%) to the auditor, and sends the rest (80%) to LP equity!
    pub fn apply_zoda_slash(
        &mut self,
        provider_id: &str,
        auditor_id: &str,
        report: &ZodaAuditReport,
        slash_bps: u64,
    ) -> Result<SlashReceipt, String> {
        if report.passed {
            return Err("cannot slash a provider whose ZODA audit passed".into());
        }
        let p = self
            .providers
            .get_mut(provider_id)
            .ok_or_else(|| format!("unknown provider `{provider_id}`"))?;
        if p.slashed {
            return Err(format!("provider `{provider_id}` already slashed"));
        }
        let clamped = slash_bps.min(10_000);
        let slashed_um = ((p.bond_um as u128 * clamped as u128) / 10_000u128) as u64;
        p.bond_um -= slashed_um;
        p.slashed = true;

        let bounty = ((slashed_um as u128 * self.auditor_bounty_bps as u128) / 10_000u128) as u64;
        let recovery = slashed_um - bounty;

        self.pool_cash_um = self
            .pool_cash_um
            .checked_add(slashed_um)
            .ok_or_else(|| "pool cash overflow on slash".to_string())?;
        *self
            .auditor_bounties_um
            .entry(auditor_id.to_string())
            .or_insert(0) += bounty;
        self.lp_equity_um = self
            .lp_equity_um
            .checked_add(recovery)
            .ok_or_else(|| "lp equity overflow on slash".to_string())?;
        self.total_slashed_um += slashed_um;

        Ok(SlashReceipt {
            provider_id: provider_id.to_string(),
            auditor_id: auditor_id.to_string(),
            slashed_um,
            auditor_bounty_um: bounty,
            pool_recovery_um: recovery,
            measured_rel_l2: report.rel_l2_drift,
            max_allowed_eps: report.max_allowed_eps,
        })
    }

    /// Exact accounting conservation check:
    /// `pool_cash_um == lp_equity_um + sum(buyers) + sum(providers_owed) + sum(auditor_bounties)`.
    pub fn check_invariants(&self) -> Result<(), String> {
        let buyers: u128 = self.buyer_balances_um.values().map(|&v| v as u128).sum();
        let provs: u128 = self.provider_owed_um.values().map(|&v| v as u128).sum();
        let auds: u128 = self.auditor_bounties_um.values().map(|&v| v as u128).sum();
        let rhs = self.lp_equity_um as u128 + buyers + provs + auds;
        if self.pool_cash_um as u128 != rhs {
            return Err(format!(
                "conservation broken: pool_cash_um={} != liabilities={rhs} (lp={}, buyers={buyers}, provs={provs}, auds={auds})",
                self.pool_cash_um, self.lp_equity_um
            ));
        }
        Ok(())
    }
}
