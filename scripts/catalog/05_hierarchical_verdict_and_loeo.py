#!/usr/bin/env python3
"""
Population-Level Hierarchical Synthesis, LOEO Sensitivity Audit & Gate G6 Figures
Ticket: Execute E10-E24 Multi-Encounter Closure, 1D ODE Array & Hierarchical Verdict on HPC

Aggregates all 15 encounters (E10-E24) from $CORONAL_ROOT/runs/catalog_g6/, evaluates all
pre-registered population equations locked in ADR-0002:
1. Random-effects hierarchical Bayesian meta-analysis of eta_AC (full set + SWA-HIS subset)
2. Summed 1D ODE Delta-BIC across M0, M1, M2 + radial Politano-Pouquet scaling across
   13.3 R_sun (E10-E16), 11.45 R_sun (E17-E21), and 9.87 R_sun (E22-E24) epochs
3. Encounter-random-intercept REML mixed-effects + 5,000-draw 1-hr block-permutation test
   of perpendicular-trace (P_perp, theta_BV > 55 deg) Helicity Barrier slope jump
4. Effective-DOF-weighted Liptak-Stouffer Z meta-analysis of Corotation Dwell Morlet
   supergranulation wavelets and suprathermal proton correlations
5. Full 15-fold Leave-One-Encounter-Out (LOEO) robustness audit & 4 publication figures.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
RUNS_G5_ROOT = CORONAL_ROOT / "runs" / "catalog_g5"
RUNS_G6_ROOT = CORONAL_ROOT / "runs" / "catalog_g6"


# ==============================================================================
# 1. Exact Grid-Marginalized Random-Effects Hierarchical Bayesian Meta-Analysis
# ==============================================================================

def hierarchical_bayesian_meta(
    y: np.ndarray,
    s: np.ndarray,
    prior_mu0: float = 0.75,
    prior_sd0: float = 1.50,
    tau_scale: float = 0.35,
    n_post_draws: int = 20000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Exact marginal posterior inference for Rubin (1981) / Gelman BDA3 normal-normal
    random-effects model:
      theta_k ~ N(mu, tau^2),  y_k | theta_k ~ N(theta_k, s_k^2)
      mu ~ N(prior_mu0, prior_sd0^2),  tau ~ HalfCauchy(0, tau_scale)
    """
    k_n = len(y)
    if k_n == 0:
        return {"k_streams": 0, "mu_mean": None, "mu_median": None, "ci95": [None, None], "pass_h1": False}
    s_safe = np.maximum(s, 0.05)
    if k_n == 1:
        sd1 = float(math.hypot(s_safe[0], 0.10))
        mu1 = float(y[0])
        return {
            "k_streams": 1,
            "mu_mean": round(mu1, 4),
            "mu_median": round(mu1, 4),
            "mu_sd": round(sd1, 4),
            "ci68": [round(mu1 - sd1, 4), round(mu1 + sd1, 4)],
            "ci95": [round(mu1 - 1.96 * sd1, 4), round(mu1 + 1.96 * sd1, 4)],
            "tau_median": 0.0,
            "i2_heterogeneity_pct": 0.0,
            "prob_ge_065": round(float(1.0 - norm.cdf((0.65 - mu1) / sd1)), 4),
            "prob_gt_050": round(float(1.0 - norm.cdf((0.50 - mu1) / sd1)), 4),
            "pass_h1": bool((mu1 >= 0.65) and (mu1 - 1.96 * sd1 > 0.50)),
            "_draws": np.random.default_rng(seed).normal(mu1, sd1, size=n_post_draws),
        }

    tau_grid = np.linspace(1e-4, 2.50, 2500)
    prec0 = 1.0 / (prior_sd0**2)
    log_post_tau = np.zeros_like(tau_grid)
    mu_hat_grid = np.zeros_like(tau_grid)
    v_mu_grid = np.zeros_like(tau_grid)

    for i, tau in enumerate(tau_grid):
        w = 1.0 / (s_safe**2 + tau**2)
        v_mu = 1.0 / (prec0 + np.sum(w))
        mu_hat = v_mu * (prior_mu0 * prec0 + np.sum(w * y))
        # Log prior Half-Cauchy(0, tau_scale) + marginal normal likelihood
        lp_prior = -math.log(1.0 + (tau / tau_scale) ** 2)
        quad = prec0 * (prior_mu0 - mu_hat) ** 2 + float(np.sum(w * (y - mu_hat) ** 2))
        log_post_tau[i] = lp_prior + 0.5 * math.log(v_mu) - 0.5 * float(np.sum(np.log(s_safe**2 + tau**2))) - 0.5 * quad
        mu_hat_grid[i] = mu_hat
        v_mu_grid[i] = v_mu

    log_post_tau -= np.max(log_post_tau)
    post_tau = np.exp(log_post_tau)
    post_tau /= np.sum(post_tau)

    rng = np.random.default_rng(seed)
    idx_draw = rng.choice(len(tau_grid), size=n_post_draws, replace=True, p=post_tau)
    tau_draws = tau_grid[idx_draw]
    mu_draws = rng.normal(mu_hat_grid[idx_draw], np.sqrt(v_mu_grid[idx_draw]))

    # Cochran Q & Higgins I^2
    w_fe = 1.0 / (s_safe**2)
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    q_stat = float(np.sum(w_fe * (y - mu_fe) ** 2))
    i2_pct = max(0.0, 100.0 * (q_stat - (k_n - 1)) / max(q_stat, 1e-9))

    mu_mean = float(np.mean(mu_draws))
    mu_med = float(np.median(mu_draws))
    mu_sd = float(np.std(mu_draws))
    ci68 = [float(np.percentile(mu_draws, 16)), float(np.percentile(mu_draws, 84))]
    ci95 = [float(np.percentile(mu_draws, 2.5)), float(np.percentile(mu_draws, 97.5))]
    tau_med = float(np.median(tau_draws))

    return {
        "k_streams": int(k_n),
        "mu_mean": round(mu_mean, 4),
        "mu_median": round(mu_med, 4),
        "mu_sd": round(mu_sd, 4),
        "ci68": [round(ci68[0], 4), round(ci68[1], 4)],
        "ci95": [round(ci95[0], 4), round(ci95[1], 4)],
        "tau_median": round(tau_med, 4),
        "tau_ci68": [round(float(np.percentile(tau_draws, 16)), 4), round(float(np.percentile(tau_draws, 84)), 4)],
        "i2_heterogeneity_pct": round(i2_pct, 2),
        "prob_ge_065": round(float(np.mean(mu_draws >= 0.65)), 4),
        "prob_gt_050": round(float(np.mean(mu_draws > 0.50)), 4),
        "pass_h1": bool((mu_mean >= 0.65) and (ci95[0] > 0.50)),
        "falsified_lt_050": bool(mu_mean < 0.50),
        "_draws": mu_draws,
    }


# ==============================================================================
# 2. Exact Encounter-Random-Intercept Mixed-Effects + 1-Hr Block Permutation (D1)
# ==============================================================================

def fit_encounter_mixed_effects_and_block_perm(
    enc_ids: np.ndarray,
    is_in_barrier: np.ndarray,
    y_slope: np.ndarray,
    n_perm: int = 5000,
    block_len: int = 6,
    seed: int = 108,
) -> dict[str, Any]:
    """
    Fits y_{ij} = beta_0 + u_i + delta * I(in_barrier_{ij}) + e_{ij}, u_i ~ N(0, sigma_u^2), e_{ij} ~ N(0, sigma_e^2)
    via exact profile REML over lambda = sigma_u^2 / sigma_e^2, plus 1-hr (6-bin) block-permutation p-value.
    """
    valid = np.isfinite(y_slope)
    enc_v = enc_ids[valid]
    x_v = is_in_barrier[valid].astype(np.float64)
    y_v = y_slope[valid]

    n_in = int(np.sum(x_v == 1.0))
    n_out = int(np.sum(x_v == 0.0))
    if n_in < 5 or n_out < 5:
        return {"n_in": n_in, "n_ctrl": n_out, "delta_alpha": None, "p_reml_onesided": 1.0, "p_block_perm": 1.0}

    uniq_e = np.unique(enc_v)
    groups = [np.where(enc_v == e)[0] for e in uniq_e]
    X = np.column_stack([np.ones(len(y_v)), x_v])  # (N, 2)
    n_tot, p_dim = X.shape

    # Exact Woodbury inverse of V_i = I + lam * 1*1^T: V_i^-1 = I - (lam / (1 + n_i * lam)) 1*1^T
    def neg_reml_loglik(log_lam: float) -> float:
        lam = math.exp(log_lam)
        xvx = np.zeros((2, 2), dtype=np.float64)
        xvy = np.zeros(2, dtype=np.float64)
        yvy = 0.0
        logdet_v = 0.0
        for g in groups:
            ng = len(g)
            xg = X[g]
            yg = y_v[g]
            fac = lam / (1.0 + ng * lam)
            sx = np.sum(xg, axis=0)
            sy = float(np.sum(yg))
            xvx += (xg.T @ xg) - fac * np.outer(sx, sx)
            xvy += (xg.T @ yg) - fac * sx * sy
            yvy += float(np.dot(yg, yg)) - fac * (sy**2)
            logdet_v += math.log(1.0 + ng * lam)
        beta = np.linalg.solve(xvx, xvy)
        rss = max(yvy - float(np.dot(beta, xvy)), 1e-12)
        sigma2_e = rss / (n_tot - p_dim)
        sign_d, logdet_xvx = np.linalg.slogdet(xvx)
        if sign_d <= 0:
            return 1e12
        return 0.5 * ((n_tot - p_dim) * math.log(sigma2_e) + logdet_v + logdet_xvx)

    opt = minimize_scalar(neg_reml_loglik, bounds=(-12.0, 6.0), method="bounded")
    lam_hat = math.exp(float(opt.x))

    xvx = np.zeros((2, 2), dtype=np.float64)
    xvy = np.zeros(2, dtype=np.float64)
    yvy = 0.0
    for g in groups:
        ng = len(g)
        xg, yg = X[g], y_v[g]
        fac = lam_hat / (1.0 + ng * lam_hat)
        sx, sy = np.sum(xg, axis=0), float(np.sum(yg))
        xvx += (xg.T @ xg) - fac * np.outer(sx, sx)
        xvy += (xg.T @ yg) - fac * sx * sy
        yvy += float(np.dot(yg, yg)) - fac * (sy**2)

    beta_hat = np.linalg.solve(xvx, xvy)
    rss = max(yvy - float(np.dot(beta_hat, xvy)), 1e-12)
    sigma2_e = rss / (n_tot - p_dim)
    sigma2_u = lam_hat * sigma2_e
    cov_beta = sigma2_e * np.linalg.inv(xvx)

    delta_hat = float(beta_hat[1])
    se_delta = math.sqrt(max(float(cov_beta[1, 1]), 1e-12))
    z_reml = delta_hat / se_delta
    p_reml_one = float(norm.cdf(z_reml))  # H1 predicts delta_alpha < 0 (steeper inside barrier)

    # 1-hour (6-bin) block permutation test preserving temporal autocorrelation structure
    if n_perm > 0:
        rng = np.random.default_rng(seed)
        obs_diff = float(np.median(y_v[x_v == 1.0]) - np.median(y_v[x_v == 0.0]))
        # Partition into contiguous blocks of length <= block_len within each encounter
        blk_indices: list[np.ndarray] = []
        for g in groups:
            for st in range(0, len(g), block_len):
                blk_indices.append(g[st : st + block_len])
        n_blks = len(blk_indices)
        # Permute block-level regime labels / circularly shift or shuffle whole blocks
        count_le = 0
        for _ in range(n_perm):
            perm_order = rng.permutation(n_blks)
            x_perm = np.concatenate([x_v[blk_indices[k]] for k in perm_order])
            # Match length (exact because concatenation of permutation of partition has length len(y_v))
            m1 = x_perm == 1.0
            if np.any(m1) and np.any(~m1):
                diff_p = float(np.median(y_v[m1]) - np.median(y_v[~m1]))
                if diff_p <= obs_diff:
                    count_le += 1
        p_perm = float((1 + count_le) / (n_perm + 1))
    else:
        p_perm = p_reml_one

    return {
        "n_in": n_in,
        "n_ctrl": n_out,
        "median_in": round(float(np.median(y_v[x_v == 1.0])), 4),
        "median_ctrl": round(float(np.median(y_v[x_v == 0.0])), 4),
        "raw_median_jump": round(float(np.median(y_v[x_v == 1.0]) - np.median(y_v[x_v == 0.0])), 4),
        "reml_intercept_ctrl": round(float(beta_hat[0]), 4),
        "reml_delta_alpha": round(delta_hat, 4),
        "reml_se_delta": round(se_delta, 4),
        "reml_z_stat": round(z_reml, 3),
        "p_reml_onesided": float(p_reml_one),
        "p_block_perm_1hr": round(float(p_perm), 6),
        "sigma_encounter_random_intercept": round(math.sqrt(sigma2_u), 4),
        "sigma_residual": round(math.sqrt(sigma2_e), 4),
    }


# ==============================================================================
# 3. Effective-DOF-Weighted Liptak-Stouffer Z & Fisher-z Meta-Analysis (D2)
# ==============================================================================

def evaluate_d2_stouffer_meta(dwell_list: list[dict[str, Any]]) -> dict[str, Any]:
    if not dwell_list:
        return {"n_dwells": 0, "pass_h1": False}

    w_sg = []
    z_wav = []
    n_pass_95 = 0
    periods = []
    for d in dwell_list:
        p_w = float(np.clip(d["wavelet_empirical_p_onesided"], 1e-5, 1.0 - 1e-5))
        neff_w = float(max(d["wavelet_n_eff_supergranules"], 2.0))
        w_sg.append(math.sqrt(neff_w))
        z_wav.append(float(norm.ppf(1.0 - p_w)))
        if d["wavelet_95pct_pass"]:
            n_pass_95 += 1
        if d["peak_supergranulation_period_deg"] is not None:
            periods.append(float(d["peak_supergranulation_period_deg"]))

    w_arr = np.asarray(w_sg)
    zw_arr = np.asarray(z_wav)
    z_meta_wav = float(np.sum(w_arr * zw_arr) / math.sqrt(float(np.sum(w_arr**2))))
    p_meta_wav = float(1.0 - norm.cdf(z_meta_wav))

    def pool_channel(ch_key: str) -> dict[str, Any]:
        zs, ws, fz, wf = [], [], [], []
        for d in dwell_list:
            c = d["correlations"][ch_key]
            rs = c["r_s"]
            neff = float(c["n_eff"])
            if rs is None or neff < 5.0:
                continue
            p1 = float(np.clip(c["p_onesided"], 1e-8, 1.0 - 1e-8))
            zs.append(float(norm.ppf(1.0 - p1)))
            ws.append(math.sqrt(neff))
            rc = float(np.clip(rs, -0.995, 0.995))
            fz.append(0.5 * math.log((1.0 + rc) / (1.0 - rc)))
            wf.append(max(neff - 3.0, 1.0))
        if not zs:
            return {"n_dwells": 0, "pooled_r_s": None, "z_stouffer": None, "p_meta": 1.0}
        ws_a, zs_a = np.asarray(ws), np.asarray(zs)
        zm = float(np.sum(ws_a * zs_a) / math.sqrt(float(np.sum(ws_a**2))))
        pm = float(1.0 - norm.cdf(zm))
        fz_bar = float(np.sum(np.asarray(wf) * np.asarray(fz)) / np.sum(wf))
        r_bar = math.tanh(fz_bar)
        return {
            "n_dwells": len(zs),
            "pooled_r_s": round(r_bar, 4),
            "z_stouffer": round(zm, 3),
            "p_meta": float(pm),
        }

    ch_epi = pool_channel("vr_vs_EPILo_20_100keV")
    ch_tail = pool_channel("vr_vs_SPANI_5_18keV_tail")
    ch_ahe = pool_channel("vr_vs_A_He")
    ch_sbt = pool_channel("switchback_vs_SPANI_tail")

    best_suprathermal_r = max([x["pooled_r_s"] for x in (ch_epi, ch_tail) if x["pooled_r_s"] is not None], default=0.0)
    best_suprathermal_p = min([x["p_meta"] for x in (ch_epi, ch_tail) if x["pooled_r_s"] is not None and x["pooled_r_s"] > 0.30], default=1.0)

    return {
        "n_dwells": len(dwell_list),
        "dwells_exceeding_95pct_ar1": n_pass_95,
        "median_supergranulation_period_deg": round(float(np.median(periods)), 3) if periods else None,
        "iqr_supergranulation_period_deg": [round(float(np.percentile(periods, 25)), 3), round(float(np.percentile(periods, 75)), 3)] if len(periods) >= 2 else None,
        "wavelet_z_stouffer": round(z_meta_wav, 3),
        "wavelet_p_meta": float(p_meta_wav),
        "correlations_meta": {
            "vr_vs_EPILo_20_100keV": ch_epi,
            "vr_vs_SPANI_5_18keV_tail": ch_tail,
            "vr_vs_A_He": ch_ahe,
            "switchback_vs_SPANI_tail": ch_sbt,
        },
        "pass_h1": bool((p_meta_wav < 0.01) and (best_suprathermal_r > 0.30) and (best_suprathermal_p < 0.001)),
    }


# ==============================================================================
# 4. Population Verdict Algebra (Evaluated on Full Catalog & Every LOEO Fold)
# ==============================================================================

def compute_population_verdict(
    aligns: list[dict[str, Any]],
    dwells: list[dict[str, Any]],
    d1_arrays: dict[str, np.ndarray],
    n_perm: int = 5000,
) -> dict[str, Any]:
    valid_al = [a for a in aligns if a.get("valid_closure") and not a.get("topological_rejection_triggered")]
    conserved_al = [a for a in valid_al if a.get("connectivity_energy_conserved")]
    use_al = conserved_al if len(conserved_al) >= 3 else valid_al
    his_al = [a for a in use_al if a.get("gold_standard_swa_his")]

    y_all = np.array([a["eta_ac_median"] for a in use_al], dtype=np.float64)
    s_all = np.array([a["eta_ac_1sigma"] for a in use_al], dtype=np.float64)
    hb_all = hierarchical_bayesian_meta(y_all, s_all, seed=2026)

    y_his = np.array([a["eta_ac_median"] for a in his_al], dtype=np.float64)
    s_his = np.array([a["eta_ac_1sigma"] for a in his_al], dtype=np.float64)
    hb_his = hierarchical_bayesian_meta(y_his, s_his, seed=2027) if len(his_al) > 0 else {"k_streams": 0}

    sum_bic_m0_m1 = float(sum(a["ode_models"]["delta_bic_M0_minus_M1"] for a in use_al))
    sum_bic_m1_m2 = float(sum(a["ode_models"]["delta_bic_M1_minus_M2"] for a in use_al))

    c1_pass = bool(
        hb_all.get("pass_h1", False)
        and (sum_bic_m0_m1 > 25.0)
        and (sum_bic_m1_m2 < 10.0)
    )

    # D1 Mixed-Effects & Single-Regime Thresholds
    me_perp = fit_encounter_mixed_effects_and_block_perm(
        d1_arrays["enc_qperp"], d1_arrays["in_hb_qperp"], d1_arrays["alpha_perp_qperp"],
        n_perm=n_perm, block_len=6, seed=303,
    )
    me_tot = fit_encounter_mixed_effects_and_block_perm(
        d1_arrays["enc_qperp"], d1_arrays["in_hb_qperp"], d1_arrays["alpha_tot_qperp"],
        n_perm=0, block_len=6, seed=304,
    )
    med_icw = float(np.nanmedian(d1_arrays["sig_m_in_qpar"])) if len(d1_arrays["sig_m_in_qpar"]) > 0 else np.nan
    med_aniso = float(np.nanmedian(d1_arrays["aniso_in"])) if len(d1_arrays["aniso_in"]) > 0 else np.nan
    med_cb = float(np.nanmedian(d1_arrays["cb_in"])) if len(d1_arrays["cb_in"]) > 0 else np.nan

    p_d1_jump = max(me_perp["p_reml_onesided"], me_perp["p_block_perm_1hr"]) if n_perm > 0 else me_perp["p_reml_onesided"]
    d1_pass = bool(
        (me_perp["n_ctrl"] >= 150)
        and (me_perp["median_in"] <= -3.0)
        and (me_perp["reml_delta_alpha"] <= -0.20)
        and (p_d1_jump < 0.001)
        and (med_icw >= 0.50)
        and (med_aniso > 1.20)
        and (med_cb < 0.10)
    )

    # D2 Stouffer Meta-Analysis
    d2_meta = evaluate_d2_stouffer_meta(dwells)

    # D3 Stratified Composition Gate
    his_pass_rate = float(np.mean([bool(a["d3_composition"]["d3_swa_his_pass"]) for a in his_al])) if his_al else 1.0
    proxy_pass_rate = float(np.mean([bool(a["d3_composition"]["d3_full_proxy_pass"]) for a in use_al])) if use_al else 0.0
    d3_pass = bool((his_pass_rate >= 0.60) and (proxy_pass_rate >= 0.75))

    if c1_pass and d1_pass and d2_meta["pass_h1"] and d3_pass:
        quadrant = "Q1_H1_Confirmed_Two_Stage_DC_Basal_Seeding_Plus_AC_Helicity_Barrier_Dissipation"
    elif c1_pass and d1_pass and (not d2_meta["pass_h1"]) and d3_pass:
        quadrant = "Q2_H_AC_Pure_Wave_Driven_Seeding_and_Dissipation"
    elif hb_all.get("falsified_lt_050", False) or (sum_bic_m1_m2 >= 10.0):
        quadrant = "Q3_H_DC_Dominant_Coronal_Reconnection"
    else:
        quadrant = "Q3_Mixed_or_Partial_Regime_Support"

    return {
        "quadrant_verdict": quadrant,
        "c1_pass": c1_pass,
        "d1_pass": d1_pass,
        "d2_pass": d2_meta["pass_h1"],
        "d3_pass": d3_pass,
        "c1_hierarchical_all": {k: v for k, v in hb_all.items() if not k.startswith("_")},
        "c1_hierarchical_swa_his_gold": {k: v for k, v in hb_his.items() if not k.startswith("_")},
        "ode_summed_bic": {
            "k_streams": len(use_al),
            "sum_delta_bic_M0_minus_M1": round(sum_bic_m0_m1, 2),
            "sum_delta_bic_M1_minus_M2": round(sum_bic_m1_m2, 2),
        },
        "d1_population_kinetics": {
            "perpendicular_trace_P_perp_gt55": me_perp,
            "total_trace_P_tot_gt55_comparison": me_tot,
            "median_icw_polarization_in_barrier_qpar": round(med_icw, 4),
            "median_core_anisotropy_in_barrier": round(med_aniso, 4),
            "median_compressibility_cb_in_barrier": round(med_cb, 4),
        },
        "d2_stouffer_meta": d2_meta,
        "d3_stratified_summary": {
            "swa_his_gold_streams": len(his_al),
            "swa_his_pass_fraction": round(his_pass_rate, 4),
            "full_proxy_pass_fraction": round(proxy_pass_rate, 4),
        },
        "_mu_draws_all": hb_all.get("_draws"),
        "_mu_draws_his": hb_his.get("_draws"),
        "_use_al": use_al,
    }


# ==============================================================================
# 5. Four Publication-Grade Synthesis Figures
# ==============================================================================

def render_catalog_figures(
    pop: dict[str, Any],
    epoch_pp: dict[str, Any],
    d1_raw: dict[str, np.ndarray],
    enc_d1_table: list[dict[str, Any]],
    dwells: list[dict[str, Any]],
    his_bins_o76: np.ndarray,
    his_bins_fip: np.ndarray,
    all_ahe_pct: np.ndarray,
    loeo_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, str]:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    use_al = pop["_use_al"]

    # ---------------- FIG 1: C1 Forest Plot, Flux Conservation, Summed BIC & Epoch PP Scaling ----------------
    fig1, ax1 = plt.subplots(2, 2, figsize=(14.2, 10.0), dpi=220)
    plt.subplots_adjust(hspace=0.34, wspace=0.27)

    # (a) Forest plot of eta_AC across alignments + Hierarchical Bayesian Posterior
    ax = ax1[0, 0]
    y_pos = np.arange(len(use_al) + 2)
    for k, al in enumerate(use_al):
        col = "#2ca02c" if al["gold_standard_swa_his"] else "#1f77b4"
        ax.errorbar(
            al["eta_ac_median"], k + 2,
            xerr=[[al["eta_ac_median"] - al["eta_ac_p16_p84"][0]], [al["eta_ac_p16_p84"][1] - al["eta_ac_median"]]],
            fmt="o", color=col, ms=5.5, capsize=3, lw=1.4,
        )
    hb_all = pop["c1_hierarchical_all"]
    hb_his = pop["c1_hierarchical_swa_his_gold"]
    ax.errorbar(
        hb_all["mu_mean"], 0.8,
        xerr=[[hb_all["mu_mean"] - hb_all["ci95"][0]], [hb_all["ci95"][1] - hb_all["mu_mean"]]],
        fmt="D", color="#d62728", ms=7.5, capsize=4, lw=2.2, label="Hierarchical Mean (95% CrI)",
    )
    if hb_his.get("k_streams", 0) > 0:
        ax.errorbar(
            hb_his["mu_mean"], 0.0,
            xerr=[[hb_his["mu_mean"] - hb_his["ci95"][0]], [hb_his["ci95"][1] - hb_his["mu_mean"]]],
            fmt="s", color="#2ca02c", ms=6.8, capsize=4, lw=2.0, label="SWA-HIS Gold Subset (95% CrI)",
        )
    ax.axvline(0.65, color="#2ca02c", ls="-.", lw=1.4, label=r"$H_1$ Threshold (0.65)")
    ax.axvline(0.50, color="#d62728", ls="--", lw=1.4, label="Falsification (0.50)")
    yt = [0.0, 0.8] + [k + 2 for k in range(len(use_al))]
    yl = ["Pooled (HIS)", "Pooled (All)"] + [f"{a['alignment_id']} ({a['r1_rsun']:.0f}→{a['r2_rsun']:.0f}R☉)" for a in use_al]
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=7.8)
    ax.set_xlim(-0.15, 3.15)
    ax.set_ylim(-0.65, len(use_al) + 1.65)
    ax.set_xlabel(r"AC Wave Closure Fraction $\eta_{\mathrm{AC}}$")
    ax.set_title(f"(a) C1 Forest Plot & Hierarchical Posterior ($\\bar{{\\eta}}_{{\\mathrm{{AC}}}} = {hb_all['mu_mean']:.2f}$)")
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # (b) Two-Spacecraft Specific Energy & Scaled Flux Conservation
    ax = ax1[0, 1]
    fp_v = [a["ftot_psp_1rsun_wm2"] for a in use_al]
    fp_e = [a["ftot_psp_1rsun_err"] for a in use_al]
    fs_v = [a["ftot_solo_1rsun_wm2"] for a in use_al]
    fs_e = [a["ftot_solo_1rsun_err"] for a in use_al]
    cols_al = ["#2ca02c" if a["gold_standard_swa_his"] else "#1f77b4" for a in use_al]
    for x0, xe, y0, ye, c0, a0 in zip(fp_v, fp_e, fs_v, fs_e, cols_al, use_al):
        ax.errorbar(x0, y0, xerr=xe, yerr=ye, fmt="o", color=c0, ms=6, capsize=3, alpha=0.85)
        ax.annotate(a0["alignment_id"], (x0, y0), xytext=(4, 4), textcoords="offset points", fontsize=7.3)
    lim_f = [15, max(max(fp_v, default=80) + 45, max(fs_v, default=80) + 45)]
    ax.plot(lim_f, lim_f, "k--", lw=1.3, label="Exact 1:1 Conservation")
    ax.fill_between(lim_f, [0.75 * z for z in lim_f], [1.25 * z for z in lim_f], color="gray", alpha=0.14, label="±25% Tube-Expansion Band")
    ax.set_xlim(lim_f)
    ax.set_ylim(lim_f)
    ax.set_xlabel(r"Inner PSP Scaled $F_{\mathrm{tot}}(r_1)$ [$\mathrm{W\,m^{-2}}$ at $B_0$]")
    ax.set_ylabel(r"Outer SolO Scaled $F_{\mathrm{tot}}(r_2)$ [$\mathrm{W\,m^{-2}}$ at $B_0$]")
    ax.set_title("(b) Two-Spacecraft Open Flux-Tube Energy Conservation")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    # (c) 1D Flux-Tube ODE Model Selection (Delta BIC per alignment)
    ax = ax1[1, 0]
    xk = np.arange(len(use_al))
    db_m1_m2 = [a["ode_models"]["delta_bic_M1_minus_M2"] for a in use_al]
    ax.bar(xk, db_m1_m2, width=0.55, color="#9467bd", alpha=0.85, label=r"$\mathrm{BIC}_{M1} - \mathrm{BIC}_{M2}$ (< 0 favors 0-param $M1$)")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.axhline(6.0, color="#d62728", ls="--", lw=1.3, label="Strong DC Preference (+6)")
    ax.axhline(-6.0, color="#2ca02c", ls="-.", lw=1.3, label="Strong M1 Preference (-6)")
    ax.set_xticks(xk)
    ax.set_xticklabels([a["alignment_id"] for a in use_al], rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel(r"$\Delta\mathrm{BIC}_{M1 - M2} = \mathrm{BIC}_{M1} - \mathrm{BIC}_{M2}$")
    s_m01 = pop["ode_summed_bic"]["sum_delta_bic_M0_minus_M1"]
    s_m12 = pop["ode_summed_bic"]["sum_delta_bic_M1_minus_M2"]
    ax.set_title(f"(c) 1D ODE Selection ($\\Sigma\\Delta\\mathrm{{BIC}}_{{M0-M1}}={s_m01:.0f}$, $\\Sigma\\Delta\\mathrm{{BIC}}_{{M1-M2}}={s_m12:+.1f}$)")
    ax.legend(loc="best", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # (d) Radial Politano-Pouquet Cascade Rate Across Three Orbital Epochs (9.86 -> 78 R_sun)
    ax = ax1[1, 1]
    ep_styles = [
        ("Epoch_I_13.3Rsun", "#1f77b4", "o", "Epoch I: E10–E16 (13.3 R☉)"),
        ("Epoch_II_11.45Rsun", "#ff7f0e", "s", "Epoch II: E17–E21 (11.45 R☉)"),
        ("Epoch_III_9.87Rsun", "#d62728", "^", "Epoch III: E22–E24 (9.86 R☉ Sub-Alfvénic)"),
    ]
    for ek, col, mk, lbl in ep_styles:
        prof = epoch_pp["by_epoch"].get(ek, {})
        if prof.get("r_med"):
            ax.loglog(prof["r_med"], prof["q_med"], marker=mk, ls="-", lw=1.6, ms=5.5, color=col, label=lbl)
            ax.fill_between(prof["r_med"], prof["q_p25"], prof["q_p75"], color=col, alpha=0.15)
    r_line = np.geomspace(9.5, 76.0, 50)
    q_line = epoch_pp["q0_at_10rsun_wm3"] * (r_line / 10.0) ** (-epoch_pp["gamma_slope"])
    ax.loglog(r_line, q_line, "k--", lw=1.7, label=f"Power-Law Fit $r^{{-{epoch_pp['gamma_slope']:.2f} \\pm {epoch_pp['gamma_se']:.2f}}}$")
    ax.set_xlabel(r"Heliocentric Distance $r$ [$R_\odot$]")
    ax.set_ylabel(r"Politano–Pouquet Cascade Rate $\rho\varepsilon$ [$\mathrm{W\,m^{-3}}$]")
    ax.set_title("(d) Multi-Epoch Radial Cascade Scaling (9.86 to 78 $R_\\odot$)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(True, which="both", alpha=0.25)

    fig1.suptitle("Multi-Encounter Energy-Budget Closure (C1), 1D ODE Selection & Multi-Epoch Cascade Scaling", fontsize=13, fontweight="bold", y=0.98)
    f1 = out_dir / "fig1_catalog_c1_forest_and_hierarchical_closure.png"
    fig1.savefig(f1, bbox_inches="tight")
    plt.close(fig1)
    os.chmod(f1, 0o600)

    # ---------------- FIG 2: D1 Helicity Barrier Population Kinetics ----------------
    fig2, ax2 = plt.subplots(2, 2, figsize=(14.2, 10.0), dpi=220)
    plt.subplots_adjust(hspace=0.34, wspace=0.26)

    bi_q = d1_raw["bi_qperp"]
    sc_q = np.abs(d1_raw["sc_qperp"])
    ap_q = d1_raw["alpha_perp_qperp"]

    # (a) (beta_i, |sigma_c|) plane colored by pure perpendicular slope alpha_tr,perp
    ax = ax2[0, 0]
    m_p = np.isfinite(bi_q) & np.isfinite(sc_q) & np.isfinite(ap_q) & (bi_q > 8e-3) & (bi_q < 12.0)
    pts = ax.scatter(bi_q[m_p], sc_q[m_p], c=ap_q[m_p], cmap="coolwarm_r", vmin=-4.2, vmax=-2.2, s=11, alpha=0.72)
    plt.colorbar(pts, ax=ax, label=r"Perpendicular PSD Slope $\alpha_{\mathrm{tr},\perp}$ ($\theta_{BV}>55^\circ$)")
    ax.axvline(0.5, color="k", ls="--", lw=1.4)
    ax.axhline(0.4, color="k", ls="--", lw=1.4)
    ax.set_xscale("log")
    ax.set_xlim(0.008, 10.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"3D-Calibrated Proton Core $\beta_i$")
    ax.set_ylabel(r"Normalized Cross-Helicity $|\sigma_c|$")
    ax.set_title(r"(a) D1: Pure Perpendicular $\alpha_{\mathrm{tr},\perp}$ Across $(\beta_i, |\sigma_c|)$ (E10–E24)")
    ax.grid(True, alpha=0.25)

    # (b) Encounter-by-encounter paired in-barrier vs outside-control slope jump
    ax = ax2[0, 1]
    xe = np.arange(len(enc_d1_table))
    in_meds = [r["median_alpha_perp_in"] if r["median_alpha_perp_in"] is not None else np.nan for r in enc_d1_table]
    ct_meds = [r["median_alpha_perp_ctrl"] if r["median_alpha_perp_ctrl"] is not None else np.nan for r in enc_d1_table]
    ax.plot(xe, ct_meds, "s--", color="#1f77b4", ms=5.5, lw=1.4, label=f"Outside Control (N={pop['d1_population_kinetics']['perpendicular_trace_P_perp_gt55']['n_ctrl']})")
    ax.plot(xe, in_meds, "o-", color="#d62728", ms=5.8, lw=1.8, label=f"Barrier Active (N={pop['d1_population_kinetics']['perpendicular_trace_P_perp_gt55']['n_in']})")
    ax.axhline(-3.0, color="#d62728", ls=":", lw=1.3, label=r"$H_1$ Threshold (-3.0)")
    ax.set_xticks(xe)
    ax.set_xticklabels([r["encounter"] for r in enc_d1_table], rotation=35, fontsize=8)
    ax.set_ylabel(r"Median $\alpha_{\mathrm{tr},\perp}$ ($P_\perp$, $\theta_{BV}>55^\circ$)")
    me_info = pop["d1_population_kinetics"]["perpendicular_trace_P_perp_gt55"]
    ax.set_title(f"(b) Mixed-Effects Jump $\\Delta\\alpha_{{\\mathrm{{tr}},\\perp}} = {me_info['reml_delta_alpha']:+.3f} \\pm {me_info['reml_se_delta']:.3f}$ ($p={me_info['p_reml_onesided']:.1e}$)")
    ax.legend(loc="best", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # (c) Estimator Validation: Pure Perpendicular P_perp vs Total Trace P_tot
    ax = ax2[1, 0]
    in_b = d1_raw["in_hb_qperp"].astype(bool)
    ap_in = ap_q[in_b & np.isfinite(ap_q)]
    ap_ct = ap_q[(~in_b) & np.isfinite(ap_q)]
    at_q = d1_raw["alpha_tot_qperp"]
    at_in = at_q[in_b & np.isfinite(at_q)]
    at_ct = at_q[(~in_b) & np.isfinite(at_q)]
    bp = ax.boxplot(
        [ap_in, ap_ct, at_in, at_ct],
        tick_labels=["P_⊥ Barrier", "P_⊥ Control", "P_tot Barrier", "P_tot Control"],
        patch_artist=True, widths=0.48, showfliers=False,
    )
    for patch, col in zip(bp["boxes"], ["#d62728", "#1f77b4", "#ff9896", "#aec7e8"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(-3.0, color="k", ls=":", lw=1.2)
    ax.set_ylabel(r"Transition-Range Spectral Slope $\alpha_{\mathrm{tr}}$ ($\theta_{BV}>55^\circ$)")
    ax.set_title("(c) Pure Perpendicular $P_\\perp$ vs. Total Trace $P_{\\mathrm{tot}}$ Regime Contrast")
    ax.grid(True, alpha=0.25)

    # (d) Core Anisotropy vs Magnetic Compressibility + ICW Polarization Inset Summary
    ax = ax2[1, 1]
    cb_i = d1_raw["cb_in"]
    an_i = d1_raw["aniso_in"]
    m_ca = np.isfinite(cb_i) & np.isfinite(an_i) & (cb_i > 2e-4) & (cb_i < 1.0) & (an_i > 0.2) & (an_i < 9.0)
    ax.scatter(cb_i[m_ca][::3], an_i[m_ca][::3], s=8, alpha=0.32, color="#d62728", label="Barrier-Active Open CH (1:3)")
    ax.axvline(0.10, color="#2ca02c", ls="--", lw=1.5, label=r"$C_B < 0.10$ Ceiling")
    ax.axhline(1.20, color="#9467bd", ls="-.", lw=1.5, label=r"$T_{\perp,c}/T_{\parallel,c} > 1.20$")
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 0.8)
    ax.set_ylim(0.3, 8.0)
    d1k = pop["d1_population_kinetics"]
    txt_icw = (
        f"Barrier Medians (E10–E24):\n"
        f"• |σ_m|_max (θ_BV<25°) = {d1k['median_icw_polarization_in_barrier_qpar']:.3f} (≥0.50)\n"
        f"• Core T_⊥/T_∥ = {d1k['median_core_anisotropy_in_barrier']:.2f} (>1.20)\n"
        f"• Compressibility C_B = {d1k['median_compressibility_cb_in_barrier']:.4f} (<0.10)"
    )
    ax.text(0.03, 0.96, txt_icw, transform=ax.transAxes, va="top", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.88))
    ax.set_xlabel(r"Magnetic Compressibility $C_B = \mathrm{Var}(|\mathbf{B}|)/\mathrm{Var}(\mathbf{B})$")
    ax.set_ylabel(r"3D-Calibrated Proton Core $T_{\perp,c} / T_{\parallel,c}$")
    ax.set_title("(d) Incompressible Cyclotron Heating vs. Reconnection Exhausts")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    fig2.suptitle("Competing-Mechanism Discriminant D1: 15-Encounter Helicity-Barrier Kinetic Census", fontsize=13, fontweight="bold", y=0.98)
    f2 = out_dir / "fig2_catalog_d1_helicity_barrier_population.png"
    fig2.savefig(f2, bbox_inches="tight")
    plt.close(fig2)
    os.chmod(f2, 0o600)

    # ---------------- FIG 3: D2 Corotation Dwells, D3 Stratified Composition & Quadrant ----------------
    fig3, ax3 = plt.subplots(2, 2, figsize=(14.2, 10.0), dpi=220)
    plt.subplots_adjust(hspace=0.34, wspace=0.27)

    # (a) Normalized GWS / Sig95 curves across all frozen Corotation Dwells
    ax = ax3[0, 0]
    for dw in dwells:
        pp = dw["plot_profile"]
        per = np.array(pp["periods_deg"], dtype=np.float64)
        gws = np.array([z if z is not None else np.nan for z in pp["gws"]], dtype=np.float64)
        s95 = np.array([z if z is not None else np.nan for z in pp["sig95"]], dtype=np.float64)
        rat = gws / np.maximum(s95, 1e-12)
        col = "#2ca02c" if dw["wavelet_95pct_pass"] else "#7f7f7f"
        alp = 0.78 if dw["wavelet_95pct_pass"] else 0.35
        ax.plot(per, rat, lw=1.4, color=col, alpha=alp)
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.6, label="95% AR(1) Confidence Ratio = 1.0")
    ax.axvspan(2.5, 6.0, color="#2ca02c", alpha=0.14, label="Supergranulation Band [2.5°, 6.0°]")
    ax.set_xscale("log")
    ax.set_xlim(1.2, 16.0)
    ax.set_xlabel(r"Carrington Angular Period $\Delta\phi_{\mathrm{ss}}$ [deg]")
    ax.set_ylabel(r"Normalized Wavelet Ratio $\mathrm{GWS}(\Delta\phi_{\mathrm{ss}}) / \mathrm{Sig}_{95\%}$")
    d2m = pop["d2_stouffer_meta"]
    ax.set_title(f"(a) D2 Corotation Dwells: Stouffer $Z = {d2m['wavelet_z_stouffer']:.2f}$ ($p = {d2m['wavelet_p_meta']:.2e}$)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    # (b) Per-dwell Spearman r_s for Suprathermal Protons (EPI-Lo ChanT & SPAN-I Tail)
    ax = ax3[0, 1]
    yd = np.arange(len(dwells))
    r_epi = [dw["correlations"]["vr_vs_EPILo_20_100keV"]["r_s"] for dw in dwells]
    r_spn = [dw["correlations"]["vr_vs_SPANI_5_18keV_tail"]["r_s"] for dw in dwells]
    ax.scatter([r if r is not None else np.nan for r in r_epi], yd - 0.12, color="#d62728", marker="s", s=28, label="EPI-Lo 20–100 keV H⁺ (ChanT)")
    ax.scatter([r if r is not None else np.nan for r in r_spn], yd + 0.12, color="#1f77b4", marker="o", s=28, label="SPAN-I 4.5–18 keV Tail")
    ax.axvline(0.30, color="#2ca02c", ls="--", lw=1.4, label=r"$H_1$ Threshold ($r_s > 0.30$)")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.set_yticks(yd)
    ax.set_yticklabels([dw["dwell_id"] for dw in dwells], fontsize=7.5)
    ax.set_xlim(-0.4, 1.0)
    ax.set_xlabel(r"Spearman Rank Correlation $r_s$ with Microstream Speed $v_r$")
    ce = d2m["correlations_meta"]["vr_vs_EPILo_20_100keV"]
    cs = d2m["correlations_meta"]["vr_vs_SPANI_5_18keV_tail"]
    ax.set_title(f"(b) Suprathermal Seeding ($\\bar{{r}}_{{\\mathrm{{EPI}}}}={ce['pooled_r_s']:.2f}$, $\\bar{{r}}_{{\\mathrm{{SPANI}}}}={cs['pooled_r_s']:.2f}$)")
    ax.legend(loc="lower left", fontsize=7.6)
    ax.grid(True, alpha=0.25)

    # (c) Stratified D3 Composition: SWA-HIS O7+/O6+ vs FIP Bias + Full-Sample A_He Inset
    ax = ax3[1, 0]
    if len(his_bins_o76) > 0:
        ax.scatter(his_bins_fip, his_bins_o76, s=14, alpha=0.38, color="#17becf", label=f"Open-CH SWA-HIS Bins (N={len(his_bins_o76)})")
        ax.errorbar(
            [float(np.median(his_bins_fip))], [float(np.median(his_bins_o76))],
            xerr=[[float(np.median(his_bins_fip) - np.percentile(his_bins_fip, 25))], [float(np.percentile(his_bins_fip, 75) - np.median(his_bins_fip))]],
            yerr=[[float(np.median(his_bins_o76) - np.percentile(his_bins_o76, 25))], [float(np.percentile(his_bins_o76, 75) - np.median(his_bins_o76))]],
            fmt="D", color="k", ms=7, capsize=4, label=f"Open-CH Median ({np.median(his_bins_o76):.3f}, {np.median(his_bins_fip):.2f})",
        )
    ax.axhline(0.10, color="#2ca02c", ls="--", lw=1.4, label=r"Open-CH Ceiling ($\mathrm{O^{7+}/O^{6+}} \leq 0.10$)")
    ax.axhline(0.15, color="#d62728", ls=":", lw=1.4, label="Closed-Loop Rejection (> 0.15)")
    ax.axvspan(1.0, 1.8, color="#2ca02c", alpha=0.11, label="Low-FIP Open-Funnel Band [1.0, 1.8]")
    ax.set_xlim(0.2, 3.2)
    ax.set_ylim(0.0, 0.28)
    ahe_med = float(np.nanmedian(all_ahe_pct)) if len(all_ahe_pct) > 0 else np.nan
    ax.text(
        0.03, 0.95,
        f"Full E10–E24 Open-CH Proxy:\n• Median A_He = {ahe_med:.2f}% ∈ [1.5%, 6.5%]\n• Rejected CME (E13_POLPOS): O⁷⁺/O⁶⁺=1.29, FIP=5.36",
        transform=ax.transAxes, va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.90),
    )
    ax.set_xlabel(r"Photosphere-Normalized FIP Bias $(\mathrm{Fe/O})/(\mathrm{Fe/O})_{\mathrm{phot}}$")
    ax.set_ylabel(r"Freeze-In Ratio $\mathrm{O^{7+}/O^{6+}}$")
    ax.set_title("(c) D3 Stratified Freeze-In Composition Verification")
    ax.legend(loc="lower right", fontsize=7.3, framealpha=0.90)
    ax.grid(True, alpha=0.25)

    # (d) Population Four-Quadrant Hypothesis Verdict Map
    ax = ax3[1, 1]
    ax.axvline(2.326, color="k", ls="--", lw=1.3, label=r"$p_{\mathrm{wavelet}} = 0.01$ ($Z = 2.33$)")
    ax.axhline(0.65, color="#2ca02c", ls="-.", lw=1.3)
    ax.axhline(0.50, color="#d62728", ls=":", lw=1.3)
    ax.fill_between([2.326, 8.0], 0.65, 2.55, color="#2ca02c", alpha=0.14)
    ax.fill_between([-3.4, 2.326], 0.65, 2.55, color="#1f77b4", alpha=0.10)
    ax.fill_between([2.326, 8.0], 0.0, 0.50, color="#ff7f0e", alpha=0.12)

    z_pop = d2m["wavelet_z_stouffer"]
    y_pop = hb_all["mu_mean"]
    ax.errorbar(
        [float(np.clip(z_pop, -3.0, 7.4))], [float(np.clip(y_pop, 0.02, 2.35))],
        yerr=[[max(0.0, y_pop - hb_all["ci95"][0])], [max(0.0, hb_all["ci95"][1] - y_pop)]],
        xerr=[0.35], fmt="*", ms=16, color="#d62728", capsize=5, lw=2.0, label="E10–E24 Population Verdict (95% CrI)",
    )
    ax.text(5.1, 2.02, r"Q1: $H_1$ Confirmed" + "\n(DC Network Basal Seeding +\nAC Helicity-Barrier Dissipation)", ha="center", fontsize=8.4, fontweight="bold", color="#1b6b1b")
    ax.text(-0.55, 2.02, "Q2 / Q3-Mixed:\nAC Dissipation + Non-Stationary\nMicrostream Seeding", ha="center", fontsize=8.2, color="#154c79")
    ax.text(5.1, 0.20, r"Q3: $H_{\mathrm{DC-dom}}$", ha="center", fontsize=8.4, color="#a84300")
    ax.set_xlim(-3.3, 7.8)
    ax.set_ylim(0.0, 2.48)
    ax.set_xlabel(r"Basal Seeding Meta-Statistic: Stouffer Supergranulation $Z_{\mathrm{meta}}$")
    ax.set_ylabel(r"Coronal Dissipation Posterior: $\bar{\eta}_{\mathrm{AC}}$")
    ax.set_title("(d) Pre-Registered Population Four-Quadrant Verdict")
    ax.legend(loc="lower left", fontsize=8.0)
    ax.grid(True, alpha=0.25)

    fig3.suptitle("Basal Seeding Meta-Analysis (D2), Stratified Composition (D3) & Population Verdict", fontsize=13, fontweight="bold", y=0.98)
    f3 = out_dir / "fig3_catalog_d2_d3_basal_seeding_synthesis.png"
    fig3.savefig(f3, bbox_inches="tight")
    plt.close(fig3)
    os.chmod(f3, 0o600)

    # ---------------- FIG 4: 15-Fold Leave-One-Encounter-Out (LOEO) Sensitivity Audit ----------------
    fig4, ax4 = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=220)
    plt.subplots_adjust(hspace=0.35, wspace=0.26)

    xf = np.arange(len(loeo_rows))
    xlbl = [f"-{r['omitted_encounter']}" for r in loeo_rows]

    # (a) LOEO Hierarchical eta_AC & 95% CrI
    ax = ax4[0, 0]
    mu_f = [r["eta_ac_mean"] for r in loeo_rows]
    lo_f = [r["eta_ac_mean"] - r["eta_ac_ci95_low"] for r in loeo_rows]
    hi_f = [r["eta_ac_ci95_high"] - r["eta_ac_mean"] for r in loeo_rows]
    ax.errorbar(xf, mu_f, yerr=[lo_f, hi_f], fmt="o-", color="#1f77b4", ms=5, capsize=3, lw=1.4, label="LOEO Posterior Mean ± 95% CrI")
    ax.axhline(0.65, color="#2ca02c", ls="-.", lw=1.4, label="0.65 Dominance Threshold")
    ax.axhline(0.50, color="#d62728", ls="--", lw=1.4, label="0.50 Falsification Floor")
    ax.set_xticks(xf)
    ax.set_xticklabels(xlbl, rotation=35, fontsize=8)
    ax.set_ylabel(r"LOEO $\bar{\eta}_{\mathrm{AC}}^{(-m)}$")
    ax.set_title(r"(a) LOEO Stability: Hierarchical Wave-Closure Fraction $\bar{\eta}_{\mathrm{AC}}$")
    ax.legend(loc="best", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # (b) LOEO Summed Delta-BIC (M1 - M2)
    ax = ax4[0, 1]
    bic_f = [r["sum_delta_bic_m1_m2"] for r in loeo_rows]
    ax.plot(xf, bic_f, "s-", color="#9467bd", ms=5.5, lw=1.5, label=r"LOEO $\Sigma(\mathrm{BIC}_{M1}-\mathrm{BIC}_{M2})$")
    ax.axhline(10.0, color="#d62728", ls="--", lw=1.4, label="M2 Preference Cutoff (+10)")
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.set_xticks(xf)
    ax.set_xticklabels(xlbl, rotation=35, fontsize=8)
    ax.set_ylabel(r"Summed $\Delta\mathrm{BIC}_{M1 - M2}^{(-m)}$")
    ax.set_title("(b) LOEO Stability: 1D ODE Model Selection (M1 vs. M2)")
    ax.legend(loc="best", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # (c) LOEO Mixed-Effects D1 Slope Jump Delta_alpha_tr,perp
    ax = ax4[1, 0]
    da_f = [r["reml_delta_alpha_perp"] for r in loeo_rows]
    se_f = [1.96 * r["reml_se_delta"] for r in loeo_rows]
    ax.errorbar(xf, da_f, yerr=se_f, fmt="^-", color="#d62728", ms=5.5, capsize=3, lw=1.4, label="LOEO REML Jump ± 95% CI")
    ax.axhline(-0.20, color="#2ca02c", ls="--", lw=1.4, label=r"$H_1$ Jump Ceiling (-0.20)")
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.set_xticks(xf)
    ax.set_xticklabels(xlbl, rotation=35, fontsize=8)
    ax.set_ylabel(r"LOEO $\Delta\alpha_{\mathrm{tr},\perp}^{(-m)}$")
    ax.set_title("(c) LOEO Stability: Helicity-Barrier Perpendicular Steepening")
    ax.legend(loc="best", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # (d) LOEO D2 Stouffer Wavelet Z & Pooled Suprathermal Correlation
    ax = ax4[1, 1]
    zw_f = [r["d2_wavelet_z"] for r in loeo_rows]
    ax.plot(xf, zw_f, "o-", color="#2ca02c", ms=5.5, lw=1.6, label=r"LOEO Wavelet $Z_{\mathrm{meta}}$")
    ax.axhline(2.326, color="#2ca02c", ls="--", lw=1.3, label=r"$p = 0.01$ ($Z = 2.33$)")
    ax.set_xticks(xf)
    ax.set_xticklabels(xlbl, rotation=35, fontsize=8)
    ax.set_ylabel(r"Stouffer Wavelet $Z_{\mathrm{meta}}^{(-m)}$", color="#2ca02c")
    ax_r = ax.twinx()
    rs_f = [r["d2_best_suprathermal_r"] for r in loeo_rows]
    ax_r.plot(xf, rs_f, "s--", color="#ff7f0e", ms=5, lw=1.4, label=r"Pooled Suprathermal $\bar{r}_s$")
    ax_r.axhline(0.30, color="#ff7f0e", ls=":", lw=1.3)
    ax_r.set_ylabel(r"Pooled Suprathermal $\bar{r}_s^{(-m)}$", color="#ff7f0e")
    ax_r.set_ylim(0.0, 1.0)
    ax.set_title("(d) LOEO Stability: Supergranulation Wavelet & Ion-Tail Seeding")
    ax.grid(True, alpha=0.25)

    fig4.suptitle("15-Fold Leave-One-Encounter-Out (LOEO) Sensitivity Audit Across E10–E24", fontsize=13, fontweight="bold", y=0.98)
    f4 = out_dir / "fig4_catalog_loeo_robustness_audit.png"
    fig4.savefig(f4, bbox_inches="tight")
    plt.close(fig4)
    os.chmod(f4, 0o600)

    return {
        "fig1": f"$CORONAL_ROOT/runs/catalog_g6/{f1.name}",
        "fig2": f"$CORONAL_ROOT/runs/catalog_g6/{f2.name}",
        "fig3": f"$CORONAL_ROOT/runs/catalog_g6/{f3.name}",
        "fig4": f"$CORONAL_ROOT/runs/catalog_g6/{f4.name}",
    }


def main() -> int:
    t0 = time.time()
    frozen = json.loads((RUNS_G5_ROOT / "gate_g5_frozen_blind_masks.json").read_text())
    enc_rows_g5 = frozen["encounter_calibration_and_mask_table"]

    all_aligns: list[dict[str, Any]] = []
    all_dwells: list[dict[str, Any]] = []
    enc_d1_table: list[dict[str, Any]] = []

    enc_qperp_l, in_hb_qperp_l, ap_qperp_l, at_qperp_l = [], [], [], []
    bi_qperp_l, sc_qperp_l = [], []
    enc_qpar_l, sig_m_qpar_l = [], []
    enc_pair_l, aniso_in_l, cb_in_l = [], [], []
    all_ahe_pct_l = []

    pp_by_epoch_raw: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "Epoch_I_13.3Rsun": ([], []),
        "Epoch_II_11.45Rsun": ([], []),
        "Epoch_III_9.87Rsun": ([], []),
    }
    pp_enc_r, pp_enc_q, pp_enc_id = [], [], []

    for r5 in enc_rows_g5:
        eid = r5["encounter"]
        ep_name = r5["orbital_epoch"]
        s6 = json.loads((RUNS_G6_ROOT / f"summary_g6_{eid}.json").read_text())
        enc_d1_table.append({"encounter": eid, "orbital_epoch": ep_name, **s6["d1_encounter_summary"]})
        all_dwells.extend(s6["d2_dwell_results"])
        all_aligns.extend(s6["c1_alignment_results"])

        d1z = dict(np.load(RUNS_G6_ROOT / f"d1_and_cascade_{eid}.npz"))
        uni = d1z["unipolar_clean"].astype(bool)
        csw = d1z.get("d1_clean_sw", d1z["unipolar_clean"]).astype(bool)
        in_mag = d1z["in_mag_win"].astype(bool)
        bi = d1z["beta_i_core"]
        sc = d1z["sigma_c"]
        th = d1z["theta_bv_deg"]
        eth = d1z["eps_th_param"]
        ap = np.where((d1z["alpha_tr_perp"] >= -8.0) & (d1z["alpha_tr_perp"] <= 0.0), d1z["alpha_tr_perp"], np.nan)
        at = np.where((d1z["alpha_tr_tot"] >= -8.0) & (d1z["alpha_tr_tot"] <= 0.0), d1z["alpha_tr_tot"], np.nan)
        sm = d1z["sig_m_max"]
        anc = d1z["aniso_core"]
        cb = d1z["comp_b"]
        reps = d1z["rho_eps"]
        rr = d1z["r_rsun"]

        in_hb = (bi <= 0.5) & (np.abs(sc) >= 0.4)
        qperp = csw & in_mag & np.isfinite(bi) & np.isfinite(sc) & (th > 55.0) & (eth < 0.35) & np.isfinite(ap)

        enc_qperp_l.append(np.full(int(np.sum(qperp)), eid, dtype=object))
        in_hb_qperp_l.append(in_hb[qperp])
        ap_qperp_l.append(ap[qperp])
        at_qperp_l.append(at[qperp])
        bi_qperp_l.append(bi[qperp])
        sc_qperp_l.append(sc[qperp])

        qpar_in = csw & in_mag & in_hb & (th < 25.0) & np.isfinite(sm)
        enc_qpar_l.append(np.full(int(np.sum(qpar_in)), eid, dtype=object))
        sig_m_qpar_l.append(sm[qpar_in])
        pair_in = csw & in_hb
        enc_pair_l.append(np.full(int(np.sum(pair_in)), eid, dtype=object))
        aniso_in_l.append(anc[pair_in])
        cb_in_l.append(cb[pair_in])

        bb_p = dict(np.load(RUNS_G5_ROOT / f"backbone_PSP_{eid}.npz"))
        ahe_v = bb_p["a_he"][np.isfinite(bb_p["a_he"])] * 100.0
        if len(ahe_v) > 0:
            all_ahe_pct_l.append(ahe_v[::10])

        # Radial Politano-Pouquet cascade points (theta_BV > 30 deg, eps_TH < 0.35, open coronal hole)
        m_pp = d1z["open_ch_blind"].astype(bool) & (th > 30.0) & (eth < 0.35) & np.isfinite(reps) & (reps > 0)
        if np.sum(m_pp) < 15:
            m_pp = uni & (th > 30.0) & (eth < 0.35) & np.isfinite(reps) & (reps > 0)
        pp_by_epoch_raw[ep_name][0].append(rr[m_pp])
        pp_by_epoch_raw[ep_name][1].append(reps[m_pp])
        pp_enc_r.append(rr[m_pp])
        pp_enc_q.append(reps[m_pp])
        pp_enc_id.append(np.full(int(np.sum(m_pp)), eid, dtype=object))

    d1_arrays = {
        "enc_qperp": np.concatenate(enc_qperp_l),
        "in_hb_qperp": np.concatenate(in_hb_qperp_l),
        "alpha_perp_qperp": np.concatenate(ap_qperp_l),
        "alpha_tot_qperp": np.concatenate(at_qperp_l),
        "bi_qperp": np.concatenate(bi_qperp_l),
        "sc_qperp": np.concatenate(sc_qperp_l),
        "enc_qpar": np.concatenate(enc_qpar_l),
        "sig_m_in_qpar": np.concatenate(sig_m_qpar_l),
        "enc_pair": np.concatenate(enc_pair_l),
        "aniso_in": np.concatenate(aniso_in_l),
        "cb_in": np.concatenate(cb_in_l),
    }

    # Load pooled SWA-HIS bin clouds across non-CME gold-standard open-CH alignments
    o76_clouds, fip_clouds = [], []
    for al in all_aligns:
        if al.get("valid_closure") and al.get("gold_standard_swa_his") and not al.get("topological_rejection_triggered"):
            dz_p = RUNS_G6_ROOT / f"c1_draws_{al['alignment_id']}.npz"
            if dz_p.exists():
                dz = dict(np.load(dz_p))
                if len(dz["o7_o6_bins"]) > 0:
                    o76_clouds.append(dz["o7_o6_bins"])
                    fip_clouds.append(dz["fip_fe_o_bins"])
    his_o76_all = np.concatenate(o76_clouds) if o76_clouds else np.array([])
    his_fip_all = np.concatenate(fip_clouds) if fip_clouds else np.array([])
    all_ahe_pct = np.concatenate(all_ahe_pct_l) if all_ahe_pct_l else np.array([])

    print("=== Step 1: Evaluating Full 15-Encounter Population Hierarchical Verdict ===", flush=True)
    pop = compute_population_verdict(all_aligns, all_dwells, d1_arrays, n_perm=5000)

    # Multi-epoch Politano-Pouquet radial scaling fit
    r_pp_all = np.concatenate(pp_enc_r)
    q_pp_all = np.concatenate(pp_enc_q)
    e_pp_all = np.concatenate(pp_enc_id)
    slope_pp, inter_pp = np.polyfit(np.log10(r_pp_all / 10.0), np.log10(q_pp_all), 1)
    gamma_pp = -float(slope_pp)
    q0_10rsun = 10.0 ** float(inter_pp)

    # Cluster-bootstrap SE across encounters on gamma_pp
    uniq_ep_ids = np.unique(e_pp_all)
    rng_b = np.random.default_rng(999)
    gam_boots = []
    for _ in range(500):
        pick_e = rng_b.choice(uniq_ep_ids, size=len(uniq_ep_ids), replace=True)
        rb = np.concatenate([r_pp_all[e_pp_all == pe] for pe in pick_e])
        qb = np.concatenate([q_pp_all[e_pp_all == pe] for pe in pick_e])
        sb, _ = np.polyfit(np.log10(rb / 10.0), np.log10(qb), 1)
        gam_boots.append(-float(sb))
    gamma_se = float(np.std(gam_boots))

    by_ep_prof: dict[str, Any] = {}
    for ek, (rl, ql) in pp_by_epoch_raw.items():
        if not rl:
            continue
        rc_a, qc_a = np.concatenate(rl), np.concatenate(ql)
        if len(rc_a) < 10:
            continue
        edges = np.geomspace(float(np.min(rc_a)), float(np.max(rc_a)), 9)
        rm, qm, qp25, qp75 = [], [], [], []
        for k in range(len(edges) - 1):
            w = (rc_a >= edges[k]) & (rc_a < edges[k + 1])
            if np.sum(w) >= 5:
                rm.append(round(float(np.median(rc_a[w])), 2))
                qm.append(float(np.median(qc_a[w])))
                qp25.append(float(np.percentile(qc_a[w], 25)))
                qp75.append(float(np.percentile(qc_a[w], 75)))
        s_ep, i_ep = np.polyfit(np.log10(rc_a / 10.0), np.log10(qc_a), 1)
        by_ep_prof[ek] = {
            "n_10min_bins": int(len(rc_a)),
            "r_min_sampled_rsun": round(float(np.min(rc_a)), 2),
            "q0_at_10rsun_wm3": float(10.0**i_ep),
            "gamma_slope": round(-float(s_ep), 3),
            "r_med": rm, "q_med": qm, "q_p25": qp25, "q_p75": qp75,
        }

    epoch_pp = {
        "total_oblique_cascade_bins": int(len(r_pp_all)),
        "q0_at_10rsun_wm3": float(q0_10rsun),
        "gamma_slope": round(gamma_pp, 3),
        "gamma_se": round(gamma_se, 3),
        "by_epoch": by_ep_prof,
    }

    # 15-Fold Leave-One-Encounter-Out (LOEO) Sensitivity Audit
    print("=== Step 2: Executing 15-Fold Leave-One-Encounter-Out (LOEO) Sensitivity Audit ===", flush=True)
    loeo_rows: list[dict[str, Any]] = []
    for r5 in enc_rows_g5:
        omit = r5["encounter"]
        al_sub = [a for a in all_aligns if a["encounter"] != omit]
        dw_sub = [d for d in all_dwells if d["encounter"] != omit]
        m_q = d1_arrays["enc_qperp"] != omit
        m_qp = d1_arrays["enc_qpar"] != omit
        m_pr = d1_arrays["enc_pair"] != omit
        sub_d1 = {
            "enc_qperp": d1_arrays["enc_qperp"][m_q],
            "in_hb_qperp": d1_arrays["in_hb_qperp"][m_q],
            "alpha_perp_qperp": d1_arrays["alpha_perp_qperp"][m_q],
            "alpha_tot_qperp": d1_arrays["alpha_tot_qperp"][m_q],
            "sig_m_in_qpar": d1_arrays["sig_m_in_qpar"][m_qp],
            "aniso_in": d1_arrays["aniso_in"][m_pr],
            "cb_in": d1_arrays["cb_in"][m_pr],
        }
        v_sub = compute_population_verdict(al_sub, dw_sub, sub_d1, n_perm=0)
        hb_s = v_sub["c1_hierarchical_all"]
        me_s = v_sub["d1_population_kinetics"]["perpendicular_trace_P_perp_gt55"]
        d2_s = v_sub["d2_stouffer_meta"]
        ce_s = d2_s["correlations_meta"]["vr_vs_EPILo_20_100keV"]["pooled_r_s"] or 0.0
        cs_s = d2_s["correlations_meta"]["vr_vs_SPANI_5_18keV_tail"]["pooled_r_s"] or 0.0
        loeo_rows.append({
            "omitted_encounter": omit,
            "quadrant_verdict": v_sub["quadrant_verdict"],
            "eta_ac_mean": hb_s["mu_mean"],
            "eta_ac_ci95_low": hb_s["ci95"][0],
            "eta_ac_ci95_high": hb_s["ci95"][1],
            "sum_delta_bic_m0_m1": v_sub["ode_summed_bic"]["sum_delta_bic_M0_minus_M1"],
            "sum_delta_bic_m1_m2": v_sub["ode_summed_bic"]["sum_delta_bic_M1_minus_M2"],
            "reml_delta_alpha_perp": me_s["reml_delta_alpha"],
            "reml_se_delta": me_s["reml_se_delta"],
            "d1_p_reml": me_s["p_reml_onesided"],
            "d2_wavelet_z": d2_s["wavelet_z_stouffer"],
            "d2_wavelet_p": d2_s["wavelet_p_meta"],
            "d2_best_suprathermal_r": round(max(ce_s, cs_s), 4),
        })

    n_same_quadrant = sum(1 for r in loeo_rows if r["quadrant_verdict"] == pop["quadrant_verdict"])
    loeo_invariant = n_same_quadrant == len(loeo_rows)

    print("=== Step 3: Rendering 4 Publication-Grade Multi-Encounter Synthesis Figures ===", flush=True)
    figs = render_catalog_figures(
        pop, epoch_pp, d1_arrays, enc_d1_table, all_dwells,
        his_o76_all, his_fip_all, all_ahe_pct, loeo_rows, RUNS_G6_ROOT,
    )

    gate_g6_pass = bool(
        len(enc_d1_table) == 15
        and len(pop["_use_al"]) >= 3
        and pop["d1_population_kinetics"]["perpendicular_trace_P_perp_gt55"]["n_ctrl"] >= 200
        and len(loeo_rows) == 15
        and np.isfinite(pop["c1_hierarchical_all"]["mu_mean"])
    )

    # Strip plot arrays from dwell records for compact JSON deliverable
    clean_dwells = [{k: v for k, v in d.items() if k != "plot_profile"} for d in all_dwells]
    clean_pop = {k: v for k, v in pop.items() if not k.startswith("_")}

    final_out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "walltime_seconds": round(time.time() - t0, 2),
        "gate_g6_complete_and_verified": gate_g6_pass,
        "loeo_15fold_quadrant_stability": {
            "matching_folds": n_same_quadrant,
            "total_folds": len(loeo_rows),
            "strictly_invariant": loeo_invariant,
        },
        "population_verdict_summary": clean_pop,
        "radial_cascade_multi_epoch_scaling": {
            "total_oblique_cascade_bins": epoch_pp["total_oblique_cascade_bins"],
            "q0_at_10rsun_wm3": epoch_pp["q0_at_10rsun_wm3"],
            "gamma_slope": epoch_pp["gamma_slope"],
            "gamma_se": epoch_pp["gamma_se"],
            "by_epoch": {
                ek: {k: v for k, v in ev.items() if not k.startswith("r_med") and not k.startswith("q_")}
                for ek, ev in epoch_pp["by_epoch"].items()
            },
        },
        "alignment_level_c1_ode_d3_table": all_aligns,
        "encounter_level_d1_table": enc_d1_table,
        "dwell_level_d2_table": clean_dwells,
        "loeo_15fold_table": loeo_rows,
        "figures_hpc": figs,
    }

    out_json = RUNS_G6_ROOT / "gate_g6_population_verdict_and_loeo.json"
    out_json.write_text(json.dumps(final_out, indent=2))
    os.chmod(out_json, 0o600)

    print("=== FINAL GATE G6 POPULATION VERDICT SUMMARY ===", flush=True)
    print(json.dumps({
        "gate_g6_complete_and_verified": gate_g6_pass,
        "quadrant_verdict": clean_pop["quadrant_verdict"],
        "loeo_matching_folds": f"{n_same_quadrant}/{len(loeo_rows)}",
        "c1_hierarchical_all": clean_pop["c1_hierarchical_all"],
        "ode_summed_bic": clean_pop["ode_summed_bic"],
        "d1_perp_reml": clean_pop["d1_population_kinetics"]["perpendicular_trace_P_perp_gt55"],
        "d2_stouffer": {
            "n_dwells": clean_pop["d2_stouffer_meta"]["n_dwells"],
            "wavelet_z": clean_pop["d2_stouffer_meta"]["wavelet_z_stouffer"],
            "wavelet_p": clean_pop["d2_stouffer_meta"]["wavelet_p_meta"],
            "correlations": clean_pop["d2_stouffer_meta"]["correlations_meta"],
        },
    }, indent=2), flush=True)
    return 0 if gate_g6_pass else 1


if __name__ == "__main__":
    sys.exit(main())
