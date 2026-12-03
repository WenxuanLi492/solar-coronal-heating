#!/usr/bin/env python3
"""
Stage 2 (Gate G6) Per-Encounter Closure (C1), 1D ODEs (M0/M1/M2), Refined D1/D2/D3 Diagnostics
Ticket: Execute E10-E24 Multi-Encounter Closure, 1D ODE Array & Hierarchical Verdict on HPC

Runs as a 15-task SGE array job (--task-id 1..15 -> E10..E24) exclusively on $CORONAL_ROOT,
operating STRICTLY on the frozen outcome-blind selection masks from Gate G5
($CORONAL_ROOT/runs/catalog_g5/gate_g5_frozen_blind_masks.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cdflib
import numpy as np
import pywt
from scipy.integrate import solve_ivp
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from scipy.stats import spearmanr, t as student_t

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
CATALOG_DATA_ROOT = CORONAL_ROOT / "data" / "catalog"
RUNS_G5_ROOT = CORONAL_ROOT / "runs" / "catalog_g5"
RUNS_G6_ROOT = CORONAL_ROOT / "runs" / "catalog_g6"

EV_TO_J = 1.602176634e-19
K_B = 1.380649e-23
M_P = 1.67262192369e-27
M_ALPHA = 6.64465675e-27
MU_0 = 4.0e-7 * math.pi
G_M_SUN = 1.32712440018e20
R_SUN_M = 6.957e8
FE_O_PHOT = 10.0 ** (7.50 - 8.69)  # 0.064565


def epoch_to_unix(ep: np.ndarray) -> np.ndarray:
    arr = np.asarray(ep)
    if arr.size == 0:
        return np.array([], dtype=np.float64)
    if arr.size > 2 and arr.dtype == np.int64:
        good = arr > 0
        if np.all(good):
            t0 = float(np.asarray(cdflib.cdfepoch.unixtime(arr[:1])).reshape(-1)[0])
            return t0 + (arr - arr[0]).astype(np.float64) * 1.0e-9
    return np.asarray(cdflib.cdfepoch.unixtime(arr), dtype=np.float64).reshape(-1)


def compute_psp_electron_heat_flux_10m(enc_dir: Path, t_10m: np.ndarray) -> np.ndarray:
    pad_dir = enc_dir / "PSP_SWP_SPE_SF0_L3_PAD"
    pad_files = sorted(pad_dir.glob("*.cdf")) if pad_dir.exists() else []
    t_list, q_list = [], []
    for fp in pad_files:
        try:
            cdf = cdflib.CDF(str(fp))
            raw_ep = cdf.varget("Epoch")
            if raw_ep is None or np.size(raw_ep) == 0:
                continue
            ep = epoch_to_unix(raw_ep)
            eflux = np.asarray(cdf.varget("EFLUX_VS_PA_E"), dtype=np.float64)
            pa = np.asarray(cdf.varget("PITCHANGLE"), dtype=np.float64)
            en = np.asarray(cdf.varget("ENERGY_VALS"), dtype=np.float64)
            if pa.ndim == 1:
                pa = np.broadcast_to(pa[None, :], (len(ep), len(pa)))
            elif pa.shape[0] == 1 and len(ep) > 1:
                pa = np.broadcast_to(pa, (len(ep), pa.shape[1]))
            if en.ndim == 1:
                en = np.broadcast_to(en[None, :], (len(ep), len(en)))
            elif en.shape[0] == 1 and len(ep) > 1:
                en = np.broadcast_to(en, (len(ep), en.shape[1]))

            en_med = np.nanmedian(en, axis=0)
            pa_med = np.nanmedian(pa, axis=0)
            order_e = np.argsort(en_med)
            en_s = en_med[order_e]
            e_mask = (en_s >= 65.0) & (en_s <= 2000.0)
            if not np.any(e_mask):
                continue
            en_use = en_s[e_mask]
            order_pa = np.argsort(pa_med)
            pa_rad = np.deg2rad(pa_med[order_pa])

            ef_sub = eflux[:, order_pa, :][:, :, order_e][:, :, e_mask]
            ef_sub = np.where(np.isfinite(ef_sub) & (ef_sub >= 0.0) & (ef_sub < 1e15), ef_sub, 0.0)
            weight_pa = 2.0 * math.pi * np.sin(pa_rad) * np.cos(pa_rad)
            int_pa = np.trapezoid(ef_sub * weight_pa[None, :, None], x=pa_rad, axis=1)
            q_para = 0.75 * EV_TO_J * 1e4 * np.trapezoid(int_pa, x=en_use, axis=1)
            t_list.append(ep)
            q_list.append(np.abs(q_para))
        except Exception:
            continue

    q_10m = np.full(len(t_10m), np.nan)
    if not t_list:
        return q_10m
    tc = np.concatenate(t_list)
    qc = np.concatenate(q_list)
    for i, t0 in enumerate(t_10m):
        m = (np.abs(tc - t0) <= 300.0) & np.isfinite(qc)
        if np.any(m):
            q_10m[i] = float(np.nanmedian(qc[m]))
    return q_10m


def compute_elsasser_and_pp_on_grid(
    enc_dir: Path,
    bb: dict[str, np.ndarray],
    t_grid_10m: np.ndarray,
    is_solo: bool = False,
    avg_win_min: int = 30,
) -> dict[str, np.ndarray]:
    t_1m = bb["t_unix"]
    tp_list, vp_list, vsc_list, tb_list, b_list = [], [], [], [], []
    if not is_solo:
        for fp in sorted((enc_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf")):
            try:
                c = cdflib.CDF(str(fp))
                ep = epoch_to_unix(c.varget("Epoch"))
                v = np.asarray(c.varget("VEL_RTN_SUN"), dtype=np.float64)
                vsc = np.asarray(c.varget("SC_VEL_RTN_SUN"), dtype=np.float64)
                m = np.all(np.isfinite(v), axis=1) & (np.abs(v[:, 0]) < 1600.0) & (v[:, 0] > 80.0)
                tp_list.append(ep[m])
                vp_list.append(v[m])
                vsc_list.append(vsc[m] if vsc.shape == v.shape else np.zeros_like(v[m]))
            except Exception:
                continue
        # Supplement SPAN-I cruise TPS-shadowed gaps (>45 s) with SPC L3I
        t_spi_all = np.sort(np.concatenate(tp_list)) if tp_list else np.array([])
        spc_dir = enc_dir / "PSP_SWP_SPC_L3I"
        for fp in sorted(spc_dir.glob("*.cdf")) if spc_dir.exists() else []:
            try:
                c = cdflib.CDF(str(fp))
                info = c.cdf_info()
                avail = set(info.zVariables) | set(info.rVariables)
                ep = epoch_to_unix(c.varget("Epoch"))
                vp_s = np.asarray(c.varget("vp_fit_RTN"), dtype=np.float64)
                gf = np.asarray(c.varget("general_flag"), dtype=np.float64) if "general_flag" in avail else np.zeros(len(ep))
                ok_s = (gf == 0) & np.all(np.isfinite(vp_s), axis=1) & (vp_s[:, 0] > 80.0) & (np.abs(vp_s[:, 0]) < 1600.0)
                if not np.any(ok_s):
                    continue
                ep_s = ep[ok_s]
                if len(t_spi_all) > 0:
                    idx_n = np.clip(np.searchsorted(t_spi_all, ep_s), 0, len(t_spi_all) - 1)
                    gap_s = np.abs(t_spi_all[idx_n] - ep_s) > 45.0
                else:
                    gap_s = np.ones(len(ep_s), dtype=bool)
                if np.any(gap_s):
                    tp_list.append(ep_s[gap_s])
                    vp_list.append(vp_s[ok_s][gap_s])
                    vsc_s = np.asarray(c.varget("sc_vel_RTN"), dtype=np.float64)[ok_s][gap_s] if "sc_vel_RTN" in avail else np.zeros_like(vp_s[ok_s][gap_s])
                    vsc_list.append(np.where(np.isfinite(vsc_s), vsc_s, 0.0))
            except Exception:
                continue
        for fp in sorted((enc_dir / "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC").glob("*.cdf")):
            try:
                c = cdflib.CDF(str(fp))
                ep = epoch_to_unix(c.varget("epoch_mag_RTN_4_Sa_per_Cyc"))
                b = np.asarray(c.varget("psp_fld_l2_mag_RTN_4_Sa_per_Cyc"), dtype=np.float64)
                m = np.all(np.isfinite(b), axis=1) & (np.linalg.norm(b, axis=1) < 8e4)
                tb_list.append(ep[m])
                b_list.append(b[m])
            except Exception:
                continue
        np_1m = bb["np_unified"]
        na_1m = bb["na_unified"]
    else:
        for fp in sorted((enc_dir / "SOLO_L2_SWA-PAS-GRND-MOM").glob("*.cdf")):
            try:
                c = cdflib.CDF(str(fp))
                ep = epoch_to_unix(c.varget("Epoch"))
                v = np.asarray(c.varget("V_RTN"), dtype=np.float64)
                info = c.cdf_info()
                avail = set(info.zVariables) | set(info.rVariables)
                vsc = np.asarray(c.varget("V_SOLO_RTN"), dtype=np.float64) if "V_SOLO_RTN" in avail else np.zeros_like(v)
                m = np.all(np.isfinite(v), axis=1) & (np.abs(v[:, 0]) < 1500.0) & (v[:, 0] > 100.0)
                tp_list.append(ep[m])
                vp_list.append(v[m])
                vsc_list.append(vsc[m] if vsc.shape == v.shape else np.zeros_like(v[m]))
            except Exception:
                continue
        for fp in sorted((enc_dir / "SOLO_L2_MAG-RTN-NORMAL").glob("*.cdf")):
            try:
                c = cdflib.CDF(str(fp))
                ep = epoch_to_unix(c.varget("EPOCH"))
                b = np.asarray(c.varget("B_RTN"), dtype=np.float64)
                m = np.all(np.isfinite(b), axis=1) & (np.linalg.norm(b, axis=1) < 1e4)
                tb_list.append(ep[m])
                b_list.append(b[m])
            except Exception:
                continue
        np_1m = bb["np_cm3"]
        na_1m = 0.032 * np_1m

    n_c = len(t_grid_10m)
    empty = {
        k: np.full(n_c, np.nan)
        for k in ("zp2", "zm2", "z_dot", "sigma_c", "sigma_r", "comp_b", "theta_bv_deg", "eps_th_param", "eps_pp", "rho_eps", "sb_frac", "vrel_tot_kms", "vrel_perp_kms")
    }
    if not tp_list or not tb_list:
        return empty

    t_v = np.concatenate(tp_list)
    v_rtn = np.concatenate(vp_list) * 1e3
    vsc_rtn = np.concatenate(vsc_list) * 1e3
    ord_v = np.argsort(t_v)
    t_v, v_rtn, vsc_rtn = t_v[ord_v], v_rtn[ord_v], vsc_rtn[ord_v]

    t_b = np.concatenate(tb_list)
    b_nt = np.concatenate(b_list)
    ord_b = np.argsort(t_b)
    t_b, b_nt = t_b[ord_b], b_nt[ord_b]

    b_interp = np.column_stack([np.interp(t_v, t_b, b_nt[:, j]) for j in range(3)]) * 1e-9
    rho_1m = (M_P * np_1m + M_ALPHA * np.where(np.isfinite(na_1m), na_1m, 0.03 * np_1m)) * 1e6
    valid_r = np.isfinite(rho_1m) & (rho_1m > 0)
    if not np.any(valid_r):
        return empty
    rho_tv = np.interp(t_v, t_1m[valid_r], rho_1m[valid_r])

    half_w = 0.5 * avg_win_min * 60.0
    out = empty

    for i, tc in enumerate(t_grid_10m):
        i0 = np.searchsorted(t_v, tc - half_w)
        i1 = np.searchsorted(t_v, tc + half_w)
        if i1 - i0 < 30:
            continue
        ts = t_v[i0:i1]
        vs = v_rtn[i0:i1]
        vscs = vsc_rtn[i0:i1]
        bs = b_interp[i0:i1]
        rho0 = float(np.nanmedian(rho_tv[i0:i1]))
        if not np.isfinite(rho0) or rho0 <= 0:
            continue

        jb0 = np.searchsorted(t_b, tc - half_w)
        jb1 = np.searchsorted(t_b, tc + half_w)
        db2_mag = np.nan
        if jb1 - jb0 >= 80:
            b_hi = b_nt[jb0:jb1] * 1e-9
            b0_vec = np.nanmean(b_hi, axis=0)
            db_hi = b_hi - b0_vec[None, :]
            var_b_vec = float(np.mean(np.sum(db_hi**2, axis=1)))
            var_b_mod = float(np.var(np.linalg.norm(b_hi, axis=1)))
            db2_mag = var_b_vec
            out["comp_b"][i] = var_b_mod / max(var_b_vec, 1e-30)
            sgn_bg = -1.0 if np.median(b_hi[:, 0]) < 0 else 1.0
            cos_th = sgn_bg * b_hi[:, 0] / np.maximum(np.linalg.norm(b_hi, axis=1), 1e-15)
            out["sb_frac"][i] = float(np.mean(cos_th < 0.5))
        else:
            b0_vec = np.nanmean(bs, axis=0)

        v0_vec = np.nanmean(vs, axis=0)
        vrel_vec = v0_vec - np.nanmean(vscs, axis=0)
        b0_norm = float(np.linalg.norm(b0_vec))
        vrel_norm = float(np.linalg.norm(vrel_vec))
        if b0_norm <= 0 or vrel_norm <= 0:
            continue

        # Local 10-min (+/- 300 s) mean B_0 angle matching exact 10-min PSD chunk in D1
        jb0_10 = np.searchsorted(t_b, tc - 300.0)
        jb1_10 = np.searchsorted(t_b, tc + 300.0)
        b0_10 = (np.nanmean(b_nt[jb0_10:jb1_10], axis=0) * 1e-9) if (jb1_10 - jb0_10 >= 20) else b0_vec
        bn_10 = float(np.linalg.norm(b0_10))
        if bn_10 <= 0:
            b0_10, bn_10 = b0_vec, b0_norm
        cos_bv = np.clip(abs(float(np.dot(vrel_vec, b0_10))) / (vrel_norm * bn_10), 0.0, 1.0)
        th_bv = math.degrees(math.acos(cos_bv))
        out["theta_bv_deg"][i] = th_bv
        out["vrel_tot_kms"][i] = vrel_norm / 1e3
        out["vrel_perp_kms"][i] = (vrel_norm * math.sin(math.radians(th_bv))) / 1e3

        dv = vs - v0_vec[None, :]
        db_va = (bs - b0_vec[None, :]) / math.sqrt(MU_0 * rho0)
        sgn_br = 1.0 if b0_vec[0] >= 0 else -1.0
        zp = dv - sgn_br * db_va
        zm = dv + sgn_br * db_va

        e_plus = float(np.mean(np.sum(zp**2, axis=1)))
        e_minus = float(np.mean(np.sum(zm**2, axis=1)))
        ev = float(np.mean(np.sum(dv**2, axis=1)))
        eb = float(np.mean(np.sum(db_va**2, axis=1)))

        att_fac = max(1.0, min((db2_mag / (MU_0 * rho0)) / eb, 2.0)) if (np.isfinite(db2_mag) and eb > 0) else 1.0
        out["zp2"][i] = e_plus * att_fac
        out["zm2"][i] = e_minus * att_fac
        out["z_dot"][i] = float(np.mean(np.sum(zp * zm, axis=1))) * att_fac
        out["sigma_c"][i] = (e_plus - e_minus) / max(e_plus + e_minus, 1e-30)
        out["sigma_r"][i] = (ev - eb) / max(ev + eb, 1e-30)

        v_perp_rel = max(vrel_norm * math.sin(math.radians(th_bv)), 1e3)
        out["eps_th_param"][i] = math.sqrt(ev) / (math.sqrt(2.0) * v_perp_rel)

        dt_med = float(np.median(np.diff(ts)))
        if 0.8 <= dt_med <= 16.0:
            va_vec = -sgn_br * b0_vec / math.sqrt(MU_0 * rho0)
            v_eff = float(np.linalg.norm(vrel_vec + va_vec))
            r_hat = vrel_vec / vrel_norm
            eps_lags = []
            for step in (3, 5, 8, 12, 18, 25):
                if step >= len(ts) // 3:
                    continue
                dt_s = ts[step:] - ts[:-step]
                good_l = np.abs(dt_s - step * dt_med) < 0.35 * step * dt_med
                if np.sum(good_l) < 20:
                    continue
                ell = v_eff * float(np.median(dt_s[good_l]))
                if not (4e5 <= ell <= 1.2e8):
                    continue
                dzp = zp[step:][good_l] - zp[:-step][good_l]
                dzm = zm[step:][good_l] - zm[:-step][good_l]
                y_plus = float(np.mean((dzm @ r_hat) * np.sum(dzp**2, axis=1)))
                y_minus = float(np.mean((dzp @ r_hat) * np.sum(dzm**2, axis=1)))
                eps_lags.append(0.5 * (abs(-0.75 * y_plus / ell) + abs(-0.75 * y_minus / ell)))
            if len(eps_lags) >= 2:
                out["eps_pp"][i] = float(np.median(eps_lags))
                out["rho_eps"][i] = rho0 * out["eps_pp"][i]

    return out


def analyze_mag_10min_perp_and_icw(
    t_sec: np.ndarray,
    b_nt: np.ndarray,
    vrel_perp_kms: float,
    vrel_tot_kms: float,
    ell_i_km: float,
    f_ci_hz: float,
) -> tuple[float, float, float]:
    """
    Pre-registered ADR-0002 D1 estimator:
    1. Pure perpendicular magnetic trace PSD P_perp(f) = P_e1(f) + P_e2(f) slope alpha_tr_perp
       across k_perp * max(rho_i, d_i) in [0.70, 2.50] (> 5x sensor noise floor, <= 18 Hz).
    2. Total trace PSD slope alpha_tr_tot for comparison.
    3. 24-DOF Stokes-V circular polarization peak |sigma_m|_max in [0.25, 2.5] f_ci.
    """
    if len(t_sec) < 1000 or not (np.isfinite(ell_i_km) and ell_i_km > 0 and np.isfinite(f_ci_hz) and f_ci_hz > 0.015):
        return (np.nan, np.nan, np.nan)
    dt_raw = float(np.median(np.diff(t_sec)))
    if dt_raw <= 0 or dt_raw > 0.30:
        return (np.nan, np.nan, np.nan)

    dec = max(1, int(round((1.0 / dt_raw) / 73.2)))
    if dec > 1:
        n_trim = (len(t_sec) // dec) * dec
        t_d = t_sec[:n_trim].reshape(-1, dec).mean(axis=1)
        b_d = b_nt[:n_trim].reshape(-1, dec, 3).mean(axis=1)
    else:
        t_d, b_d = t_sec, b_nt

    dt = float(np.median(np.diff(t_d)))
    t_uni = np.arange(t_d[0], t_d[-1], dt)
    if len(t_uni) < 512:
        return (np.nan, np.nan, np.nan)
    bx = np.interp(t_uni, t_d, b_d[:, 0])
    by = np.interp(t_uni, t_d, b_d[:, 1])
    bz = np.interp(t_uni, t_d, b_d[:, 2])

    b0 = np.array([np.mean(bx), np.mean(by), np.mean(bz)])
    b0_mag = float(np.linalg.norm(b0))
    if b0_mag < 0.5:
        return (np.nan, np.nan, np.nan)
    b_hat = b0 / b0_mag
    ref = np.array([0.0, 0.0, 1.0]) if abs(b_hat[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, b_hat)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(b_hat, e1)

    b_mat = np.column_stack([bx - b0[0], by - b0[1], bz - b0[2]])
    b_p1 = b_mat @ e1
    b_p2 = b_mat @ e2
    b_par = b_mat @ b_hat

    nperseg = min(len(t_uni) // 4, 1024)
    step = max(1, nperseg // 2)
    starts = np.arange(0, len(t_uni) - nperseg + 1, step)
    if len(starts) < 4:
        return (np.nan, np.nan, np.nan)

    idx_2d = starts[:, None] + np.arange(nperseg)[None, :]
    win = np.hanning(nperseg)[None, :]

    seg1 = b_p1[idx_2d]
    seg2 = b_p2[idx_2d]
    segp = b_par[idx_2d]
    f1 = np.fft.rfft((seg1 - np.mean(seg1, axis=1, keepdims=True)) * win, axis=1)
    f2 = np.fft.rfft((seg2 - np.mean(seg2, axis=1, keepdims=True)) * win, axis=1)
    fp = np.fft.rfft((segp - np.mean(segp, axis=1, keepdims=True)) * win, axis=1)

    freqs = np.fft.rfftfreq(nperseg, d=dt)
    psd_perp = np.mean(np.abs(f1) ** 2 + np.abs(f2) ** 2, axis=0)
    psd_tot = psd_perp + np.mean(np.abs(fp) ** 2, axis=0)

    f_nyq = 0.5 / dt
    hi_noise = (freqs >= 0.72 * f_nyq) & (freqs <= 0.95 * f_nyq)
    nf_perp = float(np.median(psd_perp[hi_noise])) if np.sum(hi_noise) >= 4 else 0.0
    nf_tot = float(np.median(psd_tot[hi_noise])) if np.sum(hi_noise) >= 4 else 0.0

    # Pure perpendicular wavenumber k_perp = 2*pi*f / v_rel,perp
    v_perp_safe = max(vrel_perp_kms, 40.0)
    k_perp_ell = (2.0 * math.pi * freqs / v_perp_safe) * ell_i_km
    m_perp = (
        (k_perp_ell >= 0.70) & (k_perp_ell <= 2.50)
        & (freqs <= min(18.0, 0.55 * f_nyq))
        & (psd_perp > max(5.0 * nf_perp, 1e-30))
    )
    if np.sum(m_perp) >= 4 and np.ptp(np.log10(freqs[m_perp])) >= 0.18:
        slp_p = float(np.polyfit(np.log10(freqs[m_perp]), np.log10(np.maximum(psd_perp[m_perp] - nf_perp, 1e-30)), 1)[0])
        alpha_perp = slp_p if (-8.0 <= slp_p <= 0.0) else np.nan
    else:
        alpha_perp = np.nan

    v_conv_tot = max(vrel_perp_kms, 0.5 * vrel_tot_kms, 60.0)
    k_tot_ell = (2.0 * math.pi * freqs / v_conv_tot) * ell_i_km
    m_tot = (
        (k_tot_ell >= 0.70) & (k_tot_ell <= 2.50)
        & (freqs <= min(18.0, 0.55 * f_nyq))
        & (psd_tot > max(5.0 * nf_tot, 1e-30))
    )
    if np.sum(m_tot) >= 4 and np.ptp(np.log10(freqs[m_tot])) >= 0.18:
        slp_t = float(np.polyfit(np.log10(freqs[m_tot]), np.log10(np.maximum(psd_tot[m_tot] - nf_tot, 1e-30)), 1)[0])
        alpha_tot = slp_t if (-8.0 <= slp_t <= 0.0) else np.nan
    else:
        alpha_tot = np.nan

    icw_mask = (freqs >= max(0.25 * f_ci_hz, 0.08)) & (freqs <= min(2.5 * f_ci_hz, 18.0, 0.65 * f_nyq))
    if np.sum(icw_mask) >= 4:
        c12 = -2.0 * np.imag(f1[:, icw_mask] * np.conj(f2[:, icw_mask]))
        p12 = np.abs(f1[:, icw_mask]) ** 2 + np.abs(f2[:, icw_mask]) ** 2
        if c12.shape[0] >= 8:
            ng = c12.shape[0] // 4
            c_grp = c12[: ng * 4].reshape(ng, 4, -1).mean(axis=1)
            p_grp = p12[: ng * 4].reshape(ng, 4, -1).mean(axis=1)
            if c_grp.shape[1] >= 3:
                c_sm = (c_grp[:, :-2] + c_grp[:, 1:-1] + c_grp[:, 2:]) / 3.0
                p_sm = (p_grp[:, :-2] + p_grp[:, 1:-1] + p_grp[:, 2:]) / 3.0
            else:
                c_sm, p_sm = c_grp, p_grp
            sig_pkt = np.abs(c_sm / np.maximum(p_sm, 1e-30))
            sig_m_out = float(np.max(np.percentile(sig_pkt, 75, axis=0)))
        else:
            sig_m_out = float(np.max(np.abs(np.mean(c12, axis=0) / np.maximum(np.mean(p12, axis=0), 1e-30))))
    else:
        sig_m_out = np.nan

    return (alpha_perp, alpha_tot, sig_m_out)


def load_suprathermal_protons_10m(enc_dir: Path, t_10m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ic_dir = enc_dir / "PSP_ISOIS-EPILO_L2-IC"
    ic_files = sorted(ic_dir.glob("*.cdf")) if ic_dir.exists() else []
    t_ic, f_ic = [], []
    for fp in ic_files:
        try:
            c = cdflib.CDF(str(fp))
            raw_ep = c.varget("Epoch_ChanT")
            if raw_ep is None or np.size(raw_ep) == 0:
                continue
            ep = epoch_to_unix(raw_ep)
            en = np.asarray(c.varget("H_ChanT_Energy"), dtype=np.float64)
            rate = np.asarray(c.varget("H_CountRate_ChanT"), dtype=np.float64)
            if en.ndim == 2:
                en = np.broadcast_to(en[None, :, :], rate.shape)
            mask = np.isfinite(en) & (en >= 18.0) & (en <= 100.0) & np.isfinite(rate) & (rate >= 0.0) & (rate < 1e6)
            rate_clean = np.where(mask, rate, 0.0)
            n_act = np.sum(mask, axis=(1, 2))
            tot_rate = np.where(n_act > 10, np.sum(rate_clean, axis=(1, 2)) / np.maximum(n_act, 1), np.nan)
            t_ic.append(ep)
            f_ic.append(tot_rate)
        except Exception:
            continue

    epilo_10m = np.full(len(t_10m), np.nan)
    if t_ic:
        tc = np.concatenate(t_ic)
        fc = np.concatenate(f_ic)
        for i, t0 in enumerate(t_10m):
            m = (np.abs(tc - t0) <= 300.0) & np.isfinite(fc)
            if np.any(m):
                epilo_10m[i] = float(np.nanmean(fc[m]))

    spi_files = sorted((enc_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf"))
    ts_l, fs_l = [], []
    for fp in spi_files:
        try:
            c = cdflib.CDF(str(fp))
            ep = epoch_to_unix(c.varget("Epoch"))
            ef = np.asarray(c.varget("EFLUX_VS_ENERGY"), dtype=np.float64)
            en = np.asarray(c.varget("ENERGY_VALS"), dtype=np.float64)
            if en.ndim == 1:
                en = np.broadcast_to(en[None, :], ef.shape)
            m_hi = np.isfinite(en) & (en >= 4500.0) & (en <= 18000.0) & np.isfinite(ef) & (ef >= 0.0)
            tail = np.where(np.sum(m_hi, axis=1) >= 3, np.sum(np.where(m_hi, ef, 0.0), axis=1), np.nan)
            ts_l.append(ep)
            fs_l.append(tail)
        except Exception:
            continue

    spani_tail_10m = np.full(len(t_10m), np.nan)
    if ts_l:
        tc = np.concatenate(ts_l)
        fc = np.concatenate(fs_l)
        for i, t0 in enumerate(t_10m):
            m = (np.abs(tc - t0) <= 300.0) & np.isfinite(fc)
            if np.any(m):
                spani_tail_10m[i] = float(np.nanmean(fc[m]))

    return epilo_10m, spani_tail_10m


def evaluate_d2_frozen_dwell(
    dwell: dict[str, Any],
    lon_ss_10m: np.ndarray,
    vr_10m: np.ndarray,
    sb_frac_10m: np.ndarray,
    a_he_10m: np.ndarray,
    epilo_10m: np.ndarray,
    spani_tail_10m: np.ndarray,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """
    Evaluate D2 strictly on a Gate G5 frozen Corotation Dwell segment:
    - 1,000-surrogate operator-matched AR(1) Morlet CWT (cmor1.5-1.0, COI-masked)
      yielding both GWS/Sig95 and exact family-wise empirical one-sided p_wavelet across [2.5, 6.0] deg
    - Autocorrelation-adjusted (N_eff) Spearman correlations with EPILO ChanT, SPAN-I tail, and A_He.
    """
    i0, i1 = int(dwell["idx_start"]), int(dwell["idx_end_inclusive"])
    sl = slice(i0, i1 + 1)
    lons_raw = lon_ss_10m[sl]
    valid_l = np.isfinite(lons_raw)
    lons_unw = np.full_like(lons_raw, np.nan)
    lons_unw[valid_l] = np.rad2deg(np.unwrap(np.deg2rad(lons_raw[valid_l])))

    lon_min = float(np.nanmin(lons_unw))
    lon_max = float(np.nanmax(lons_unw))
    dlon_nat = float(np.nanmedian(np.abs(np.diff(lons_unw[valid_l])))) if np.sum(valid_l) > 4 else 0.50
    # Use non-overlapping >=0.50 deg Carrington bins (hb = 0.5*dlon) so adjacent bins have zero artificial smoothing AR(1) inflation
    dlon = float(np.clip(round(max(dlon_nat, 0.50), 2), 0.50, 0.75))
    lon_grid = np.arange(lon_min + 0.5 * dlon, lon_max, dlon)

    def interp_lon(arr_seg: np.ndarray) -> np.ndarray:
        m = np.isfinite(lons_unw) & np.isfinite(arr_seg)
        if np.sum(m) < 10 or len(lon_grid) < 12:
            return np.full_like(lon_grid, np.nan)
        out = np.full_like(lon_grid, np.nan)
        hb = 0.50 * dlon
        for k, lg in enumerate(lon_grid):
            w = np.abs(lons_unw[m] - lg) <= hb
            if np.any(w):
                out[k] = float(np.nanmedian(arr_seg[m][w]))
        v_o = np.isfinite(out)
        if np.sum(v_o) >= 8:
            out = np.interp(lon_grid, lon_grid[v_o], out[v_o])
        return out

    vr_g = interp_lon(vr_10m[sl])
    n = len(lon_grid)
    win_macro = max(5, int(round(12.0 / dlon)))
    x = vr_g - uniform_filter1d(vr_g, size=win_macro, mode="nearest")
    x_std = x / max(float(np.std(x)), 1e-9)
    alpha1 = float(np.clip(np.corrcoef(x_std[:-1], x_std[1:])[0, 1], 0.0, 0.80))

    max_per = max(6.5, min(18.0, 0.48 * (lon_max - lon_min)))
    periods_deg = np.geomspace(max(2.0 * dlon, 1.4), max_per, 44)
    scales = pywt.frequency2scale("cmor1.5-1.0", (1.0 / periods_deg) * dlon)
    coef, _ = pywt.cwt(x_std, scales, "cmor1.5-1.0", sampling_period=dlon)
    power = np.abs(coef) ** 2

    edge_dist = np.minimum(lon_grid - lon_grid[0], lon_grid[-1] - lon_grid)
    coi_max = edge_dist / math.sqrt(2.0) * 1.03

    def compute_coi_gws(pwr_mat: np.ndarray) -> np.ndarray:
        out_g = np.full(len(periods_deg), np.nan)
        for ip, per in enumerate(periods_deg):
            inside = per <= coi_max
            if np.sum(inside) >= 4:
                out_g[ip] = float(np.mean(pwr_mat[ip, inside]))
        return out_g

    gws = compute_coi_gws(power)

    n_mc = 1000
    rng_mc = np.random.default_rng(10492 + seed_offset)
    mc_gws = np.zeros((n_mc, len(periods_deg)), dtype=np.float64)
    innov_sd = math.sqrt(max(1.0 - alpha1**2, 1e-6))
    for imc in range(n_mc):
        z_ar = np.zeros(n, dtype=np.float64)
        eps_w = rng_mc.normal(0.0, innov_sd, size=n)
        for t_i in range(1, n):
            z_ar[t_i] = alpha1 * z_ar[t_i - 1] + eps_w[t_i]
        # Apply the exact same macro-trend high-pass filter to every surrogate (strict operator matching!)
        z_ar = z_ar - uniform_filter1d(z_ar, size=win_macro, mode="nearest")
        z_ar = z_ar / max(float(np.std(z_ar)), 1e-9)
        c_mc, _ = pywt.cwt(z_ar, scales, "cmor1.5-1.0", sampling_period=dlon)
        mc_gws[imc] = compute_coi_gws(np.abs(c_mc) ** 2)

    valid_p = np.all(np.isfinite(mc_gws), axis=0) & np.isfinite(gws)
    sig95 = np.full(len(periods_deg), np.nan)
    if np.any(valid_p):
        sig95[valid_p] = np.percentile(mc_gws[:, valid_p], 95, axis=0)
    sg_band = (periods_deg >= 2.5) & (periods_deg <= 6.0) & valid_p & (sig95 > 0)

    if np.any(sg_band):
        ratios_95 = gws[sg_band] / sig95[sg_band]
        best_i = int(np.argmax(ratios_95))
        peak_per = float(periods_deg[sg_band][best_i])
        peak_over_sig95 = float(ratios_95[best_i])
        # Exact operator-matched family-wise p-value on the Sig95-normalized maximum across [2.5, 6.0] deg
        mc_max_rat = np.max(mc_gws[:, sg_band] / sig95[None, sg_band], axis=1)
        p_wavelet_emp = float((1 + np.sum(mc_max_rat >= peak_over_sig95)) / (n_mc + 1))
    else:
        peak_per = np.nan
        peak_over_sig95 = 0.0
        p_wavelet_emp = 1.0

    def spearman_neff_onesided(u_seg: np.ndarray, v_seg: np.ndarray) -> tuple[float, float, float]:
        m = np.isfinite(u_seg) & np.isfinite(v_seg)
        if np.sum(m) < 10:
            return (np.nan, 0.5, 0.0)
        uu, vv = u_seg[m], v_seg[m]
        rs, _ = spearmanr(uu, vv)
        if not np.isfinite(rs):
            return (np.nan, 0.5, 0.0)
        r1_u = float(np.clip(np.corrcoef(uu[:-1], uu[1:])[0, 1], 0.0, 0.90))
        r1_v = float(np.clip(np.corrcoef(vv[:-1], vv[1:])[0, 1], 0.0, 0.90))
        neff = max(len(uu) * (1.0 - r1_u * r1_v) / max(1.0 + r1_u * r1_v, 1e-6), 6.0)
        t_stat = float(rs) * math.sqrt((neff - 2.0) / max(1.0 - rs**2, 1e-9))
        # One-sided positive correlation p-value (H1 predicts positive microstream-suprathermal correlation)
        p_one = float(1.0 - student_t.cdf(t_stat, df=neff - 2.0))
        return (float(rs), p_one, float(neff))

    rs_ahe, p1_ahe, neff_ahe = spearman_neff_onesided(vr_10m[sl], a_he_10m[sl])
    rs_epi, p1_epi, neff_epi = spearman_neff_onesided(vr_10m[sl], epilo_10m[sl])
    rs_tail, p1_tail, neff_tail = spearman_neff_onesided(vr_10m[sl], spani_tail_10m[sl])
    rs_sb_tail, p1_sb_tail, neff_sbt = spearman_neff_onesided(sb_frac_10m[sl], spani_tail_10m[sl])

    neff_wavelet = max((lon_max - lon_min) / 4.2, 3.0)
    return {
        "utc_start": dwell["utc_start"],
        "utc_end": dwell["utc_end"],
        "delta_phi_ss_deg": dwell["delta_phi_ss_deg"],
        "median_abs_dphi_dt_deg_per_10m": dwell["median_abs_dphi_dt_deg_per_10m"],
        "ar1_alpha": round(alpha1, 4),
        "peak_supergranulation_period_deg": round(peak_per, 3) if np.isfinite(peak_per) else None,
        "peak_gws_over_sig95": round(peak_over_sig95, 4),
        "wavelet_95pct_pass": bool(peak_over_sig95 > 1.0),
        "wavelet_empirical_p_onesided": round(p_wavelet_emp, 5),
        "wavelet_n_eff_supergranules": round(neff_wavelet, 2),
        "correlations": {
            "vr_vs_A_He": {"r_s": round(rs_ahe, 4) if np.isfinite(rs_ahe) else None, "p_onesided": round(p1_ahe, 6), "n_eff": round(neff_ahe, 1)},
            "vr_vs_EPILo_20_100keV": {"r_s": round(rs_epi, 4) if np.isfinite(rs_epi) else None, "p_onesided": round(p1_epi, 6), "n_eff": round(neff_epi, 1)},
            "vr_vs_SPANI_5_18keV_tail": {"r_s": round(rs_tail, 4) if np.isfinite(rs_tail) else None, "p_onesided": round(p1_tail, 6), "n_eff": round(neff_tail, 1)},
            "switchback_vs_SPANI_tail": {"r_s": round(rs_sb_tail, 4) if np.isfinite(rs_sb_tail) else None, "p_onesided": round(p1_sb_tail, 6), "n_eff": round(neff_sbt, 1)},
        },
        "plot_profile": {
            "lon_grid": [round(float(z), 2) for z in lon_grid],
            "periods_deg": [round(float(z), 3) for z in periods_deg],
            "gws": [round(float(z), 5) if np.isfinite(z) else None for z in gws],
            "sig95": [round(float(z), 5) if np.isfinite(z) else None for z in sig95],
        },
    }


def compute_flux_channels(state: dict[str, float]) -> dict[str, float]:
    np_m3 = state["np_cm3"] * 1e6
    na_m3 = state["na_cm3"] * 1e6
    ne_m3 = np_m3 + 2.0 * na_m3
    rho = M_P * np_m3 + M_ALPHA * na_m3

    vp_r = state["vp_r_kms"] * 1e3
    vp_mag = state["vp_mag_kms"] * 1e3
    va_r = state["va_r_kms"] * 1e3
    va_mag = state["va_mag_kms"] * 1e3
    ve_r = (np_m3 * vp_r + 2.0 * na_m3 * va_r) / max(ne_m3, 1e-6)

    fk = 0.5 * M_P * np_m3 * (vp_mag**2) * vp_r + 0.5 * M_ALPHA * na_m3 * (va_mag**2) * va_r
    pp_par = np_m3 * state["tpara_p_ev"] * EV_TO_J
    pp_perp = np_m3 * state["tperp_p_ev"] * EV_TO_J
    pa_iso = na_m3 * state["ta_ev"] * EV_TO_J
    pe_iso = ne_m3 * state["te_ev"] * EV_TO_J
    fh_p = vp_r * (0.5 * pp_par + 2.0 * pp_perp + (pp_par - pp_perp) * state["br2_over_b2"])
    fh = fh_p + 2.5 * pa_iso * va_r + 2.5 * pe_iso * ve_r

    r_m = state["r_rsun"] * R_SUN_M
    mdot_local = M_P * np_m3 * vp_r + M_ALPHA * na_m3 * va_r
    fg = -(G_M_SUN / r_m) * mdot_local

    v_alf = abs(state["br_nt"] * 1e-9) / math.sqrt(MU_0 * rho)
    fw = rho * (
        0.25 * state["zp2"] * (1.5 * vp_r + v_alf)
        + 0.25 * state["zm2"] * (1.5 * vp_r - v_alf)
        - 0.50 * vp_r * state["z_dot"]
    )
    fq = state["fq_wm2"]
    return {
        "F_K_local": fk, "F_H_local": fh, "F_G_local": fg, "F_W_local": fw, "F_q_local": fq,
        "F_tot_local": fk + fh + fg + fw + fq, "mdot_local": mdot_local, "rho": rho, "v_alf_ms": v_alf,
    }


def integrate_1d_flux_tube_ode(
    r1_rsun: float, r2_rsun: float, br1_nt: float, br2_nt: float,
    np1_cm3: float, a_he: float, vr1_kms: float, tp1_ev: float, te1_ev: float,
    ew1_jm3: float, rho_eps1_wm3: float,
    f_hb: float = 0.80, q_dc0_wm3: float = 0.0, nu_dc: float = 3.5, mode: str = "M1",
) -> dict[str, Any]:
    r1 = r1_rsun * R_SUN_M
    r2 = r2_rsun * R_SUN_M
    if r2 <= r1 * 1.05:
        return {"end_vr_kms": 1e6, "end_tp_ev": 1e6, "end_ew_jm3": 1e6}
    s_exp = float(np.clip(math.log(max(abs(br1_nt), 1e-3) / max(abs(br2_nt), 1e-4)) / math.log(r2 / r1), 1.4, 2.8))

    np1 = np1_cm3 * 1e6
    m_eff = M_P + a_he * M_ALPHA
    rho1 = np1 * m_eff
    vr1 = vr1_kms * 1e3
    mdot_a1 = rho1 * vr1
    br1_t = abs(br1_nt) * 1e-9

    z_rms1 = math.sqrt(max(4.0 * ew1_jm3 / rho1, 1.0))
    k_diss1 = 0.0 if mode == "M0" else (rho_eps1_wm3 / max(rho1 * (z_rms1**3), 1e-30))

    def rhs(r: float, y: np.ndarray) -> np.ndarray:
        vr, tp_k, te_k, ew = max(y[0], 50e3), max(y[1], 1e3), max(y[2], 1e3), max(y[3], 0.0)
        a_rat = (r / r1) ** s_exp
        dlnA_dr = s_exp / r
        rho = mdot_a1 / (a_rat * vr)
        np_loc = rho / m_eff
        ne_loc = np_loc * (1.0 + 2.0 * a_he)
        va_r = (br1_t / a_rat) / math.sqrt(MU_0 * rho)

        z_rms = math.sqrt(max(4.0 * ew / rho, 0.0))
        q_turb = (k_diss1 / math.sqrt(a_rat)) * rho * (z_rms**3) if mode != "M0" else 0.0
        q_dc = q_dc0_wm3 * ((r / r1) ** (-nu_dc)) if mode == "M2" else 0.0

        f_ion_tot = 1.0 + 3.5 * a_he
        q_ion = (f_hb * q_turb if mode != "M0" else 0.0) + q_dc
        q_elec = ((1.0 - f_hb) * q_turb if mode != "M0" else 0.0)
        p_th = np_loc * K_B * (f_ion_tot * tp_k + (1.0 + 2.0 * a_he) * te_k)

        mat = np.zeros((4, 4), dtype=np.float64)
        b_rhs = np.zeros(4, dtype=np.float64)
        mat[0, 0] = rho * vr - p_th / vr
        mat[0, 1] = np_loc * K_B * f_ion_tot
        mat[0, 2] = np_loc * K_B * (1.0 + 2.0 * a_he)
        mat[0, 3] = 0.5
        b_rhs[0] = p_th * dlnA_dr - G_M_SUN * rho / (r**2)

        mat[1, 0] = (2.0 / 3.0) * (tp_k / vr)
        mat[1, 1] = 1.0
        b_rhs[1] = q_ion / (1.5 * f_ion_tot * np_loc * vr * K_B) - (2.0 / 3.0) * tp_k * dlnA_dr

        mat[2, 0] = (2.0 / 3.0) * (te_k / vr)
        mat[2, 2] = 1.0
        b_rhs[2] = q_elec / (1.5 * ne_loc * vr * K_B) - (2.0 / 3.0) * te_k * dlnA_dr

        mat[3, 0] = ew * (1.5 + 0.5 * va_r / vr)
        mat[3, 3] = vr + va_r
        b_rhs[3] = -q_turb - ew * (vr + 0.5 * va_r) * dlnA_dr

        if (mat[0, 0] < 0.15 * rho * vr) or (tp_k > 2.5e7) or (te_k > 2.5e7):
            raise ValueError("Transonic choke or overheating")
        return np.linalg.solve(mat, b_rhs)

    y0 = np.array([vr1, tp1_ev * EV_TO_J / K_B, te1_ev * EV_TO_J / K_B, ew1_jm3], dtype=np.float64)
    y_scale = np.maximum(np.abs(y0), np.array([1.0e5, 1.0e5, 1.0e5, 1.0e-14]))
    u0 = y0 / y_scale
    x_end = math.log(r2 / r1)
    x_eval = np.linspace(0.0, x_end, 160)
    nfev = [0]

    def rhs_sc(x: float, u: np.ndarray) -> np.ndarray:
        nfev[0] += 1
        if nfev[0] > 3000:
            raise ValueError("Step limit")
        rc = r1 * math.exp(x)
        return (rc * rhs(rc, u * y_scale)) / y_scale

    try:
        sol = solve_ivp(rhs_sc, (0.0, x_end), u0, t_eval=x_eval, method="RK45", rtol=1e-6, atol=1e-7, max_step=0.05)
        sol_y = sol.y * y_scale[:, None] if sol.success and sol.y.shape[1] == len(x_eval) else None
    except ValueError:
        sol_y = None

    if sol_y is None or np.any(sol_y[0] <= 1.0e4):
        return {"end_vr_kms": 1.0e6, "end_tp_ev": 1.0e6, "end_ew_jm3": 1.0e6}

    return {
        "r_rsun": [round(float(z), 2) for z in (r1 * np.exp(x_eval) / R_SUN_M)],
        "vr_kms": [round(float(z), 2) for z in (sol_y[0] / 1e3)],
        "tp_ev": [round(float(z), 3) for z in (np.maximum(sol_y[1], 1e2) * K_B / EV_TO_J)],
        "end_vr_kms": float(sol_y[0, -1] / 1e3),
        "end_tp_ev": float(max(sol_y[1, -1], 1e2) * K_B / EV_TO_J),
        "end_ew_jm3": float(max(sol_y[3, -1], 0.0)),
    }


def evaluate_alignment_c1_ode_d3(
    al: dict[str, Any],
    pfss_p: dict[str, np.ndarray],
    bb_p: dict[str, np.ndarray],
    fl_p: dict[str, np.ndarray],
    qe_p_10m: np.ndarray,
    pfss_s: dict[str, np.ndarray],
    bb_s: dict[str, np.ndarray],
    fl_s: dict[str, np.ndarray],
    seed_offset: int = 0,
) -> dict[str, Any]:
    t10_p = pfss_p["t_unix"]
    t1_p = bb_p["t_unix"]
    t10_s = pfss_s["t_unix"]
    t1_s = bb_s["t_unix"]

    def bp10(arr1: np.ndarray) -> np.ndarray:
        out = np.full(len(t10_p), np.nan)
        for i, tc in enumerate(t10_p):
            m = (np.abs(t1_p - tc) <= 300.0) & np.isfinite(arr1)
            if np.any(m):
                out[i] = float(np.nanmedian(arr1[m]))
        return out

    def bs10(arr1: np.ndarray) -> np.ndarray:
        out = np.full(len(t10_s), np.nan)
        for i, tc in enumerate(t10_s):
            m = (np.abs(t1_s - tc) <= 300.0) & np.isfinite(arr1)
            if np.any(m):
                out[i] = float(np.nanmedian(arr1[m]))
        return out

    vp_mag_p1 = np.linalg.norm(bb_p["vp_rtn"], axis=1)
    va_mag_p1 = np.linalg.norm(bb_p["va_rtn"], axis=1)
    br2_b2_p1 = (bb_p["b_rtn_nt"][:, 0] / np.maximum(bb_p["b_mag_nt"], 1e-9)) ** 2

    tab_p = {
        "r_rsun": pfss_p["r_rsun"],
        "np_cm3": bp10(bb_p["np_unified"]),
        "na_cm3": bp10(bb_p["na_unified"]),
        "a_he": bp10(bb_p["a_he"]),
        "vp_r_kms": bp10(bb_p["vp_rtn"][:, 0]),
        "vp_mag_kms": bp10(vp_mag_p1),
        "va_r_kms": bp10(bb_p["va_rtn"][:, 0]),
        "va_mag_kms": bp10(va_mag_p1),
        "tp_ev": bp10(bb_p["tp_ev"]),
        "tperp_p_ev": bp10(bb_p["tperp_l3_ev"]),
        "tpara_p_ev": bp10(bb_p["tpara_l3_ev"]),
        "ta_ev": bp10(bb_p["ta_ev"]),
        "te_ev": bp10(bb_p["te_qtn"]),
        "br_nt": bp10(bb_p["b_rtn_nt"][:, 0]),
        "br2_over_b2": bp10(br2_b2_p1),
        "fq_wm2": qe_p_10m,
        "zp2": fl_p["zp2"],
        "zm2": fl_p["zm2"],
        "z_dot": fl_p["z_dot"],
        "rho_eps": fl_p["rho_eps"],
        "theta_bv_deg": fl_p["theta_bv_deg"],
    }

    vp_mag_s1 = np.linalg.norm(bb_s["vp_rtn"], axis=1)
    br2_b2_s1 = (bb_s["b_rtn_nt"][:, 0] / np.maximum(bb_s["b_mag_nt"], 1e-9)) ** 2
    tab_s = {
        "r_rsun": pfss_s["r_rsun"],
        "np_cm3": bs10(bb_s["np_cm3"]),
        "vp_r_kms": bs10(bb_s["vp_rtn"][:, 0]),
        "vp_mag_kms": bs10(vp_mag_s1),
        "tp_ev": bs10(bb_s["tp_ev"]),
        "tx_ev": bs10(bb_s["txyz_rtn_ev"][:, 0]),
        "ty_ev": bs10(bb_s["txyz_rtn_ev"][:, 1]),
        "tz_ev": bs10(bb_s["txyz_rtn_ev"][:, 2]),
        "br_nt": bs10(bb_s["b_rtn_nt"][:, 0]),
        "br2_over_b2": bs10(br2_b2_s1),
        "zp2": fl_s["zp2"],
        "zm2": fl_s["zm2"],
        "z_dot": fl_s["z_dot"],
    }

    idx_p_froz = np.array(al["psp_10m_indices"], dtype=int)
    idx_s_froz = np.array(al["solo_10m_indices"], dtype=int)
    idx_p_valid = idx_p_froz[np.isfinite(tab_p["np_cm3"][idx_p_froz]) & np.isfinite(tab_p["zp2"][idx_p_froz]) & np.isfinite(tab_p["vp_r_kms"][idx_p_froz])]
    idx_s_valid = idx_s_froz[np.isfinite(tab_s["np_cm3"][idx_s_froz]) & np.isfinite(tab_s["zp2"][idx_s_froz]) & np.isfinite(tab_s["vp_r_kms"][idx_s_froz])]

    if len(idx_p_valid) < 5 or len(idx_s_valid) < 8:
        return {"alignment_id": al["alignment_id"], "encounter": al["encounter"], "valid_closure": False}

    # Equal-weight 2-deg Carrington-longitude-matched flux-tube pairing within the frozen Gate G5 indices:
    # Eliminates spacecraft orbital dwell-time asymmetry (dt/dphi_ss) across [phi_min, phi_max]
    lon_p_f = np.mod(pfss_p["lon_ss_mean"][idx_p_valid], 360.0)
    lon_s_f = np.mod(pfss_s["lon_ss_mean"][idx_s_valid], 360.0)
    bin_edges_lon = np.arange(0.0, 362.0, 2.0)
    bp_id = np.digitize(lon_p_f, bin_edges_lon) - 1
    bs_id = np.digitize(lon_s_f, bin_edges_lon) - 1
    shared_bins = sorted(set(bp_id.tolist()) & set(bs_id.tolist()))
    if len(shared_bins) >= 3:
        p_bin_groups = [idx_p_valid[bp_id == b] for b in shared_bins]
        s_bin_groups = [idx_s_valid[bs_id == b] for b in shared_bins]
    else:
        p_bin_groups = [idx_p_valid]
        s_bin_groups = [idx_s_valid]

    ahe_good = tab_p["a_he"][idx_p_valid]
    ahe_good = ahe_good[np.isfinite(ahe_good) & (ahe_good >= 0.008) & (ahe_good <= 0.12)]
    a_he_stream = float(np.median(ahe_good)) if len(ahe_good) >= 5 else 0.032

    def lon_weighted_median(arr: np.ndarray, groups: list[np.ndarray], signed_mean: bool = False) -> float:
        vals = []
        for g in groups:
            vg = arr[g]
            vg = vg[np.isfinite(vg)]
            if len(vg) > 0:
                vals.append(float(np.mean(vg) if signed_mean else np.median(vg)))
        if not vals:
            return np.nan
        return float(np.mean(vals) if signed_mean else np.median(vals))

    def build_psp_state(groups_p: list[np.ndarray], sys_np: float = 1.0, sys_phi: float = 0.0) -> dict[str, float]:
        np_v = lon_weighted_median(tab_p["np_cm3"], groups_p) * sys_np
        vp_r = lon_weighted_median(tab_p["vp_r_kms"], groups_p)
        vp_m = max(lon_weighted_median(tab_p["vp_mag_kms"], groups_p), vp_r)
        va_r = lon_weighted_median(tab_p["va_r_kms"], groups_p)
        va_m = lon_weighted_median(tab_p["va_mag_kms"], groups_p)
        if not np.isfinite(va_r):
            va_r, va_m = vp_r * 1.08, vp_m * 1.08
        tp_v = lon_weighted_median(tab_p["tp_ev"], groups_p)
        ta_v = lon_weighted_median(tab_p["ta_ev"], groups_p)
        if not np.isfinite(ta_v):
            ta_v = 3.8 * tp_v
        te_v = lon_weighted_median(tab_p["te_ev"], groups_p)
        r_med = lon_weighted_median(tab_p["r_rsun"], groups_p)
        if not np.isfinite(te_v):
            te_v = 30.0 * (r_med / 15.0) ** (-0.45)
        tperp_v = lon_weighted_median(tab_p["tperp_p_ev"], groups_p)
        tpara_v = lon_weighted_median(tab_p["tpara_p_ev"], groups_p)
        if not (np.isfinite(tperp_v) and np.isfinite(tpara_v)):
            tperp_v, tpara_v = 1.15 * tp_v, 0.70 * tp_v
        fq_v = lon_weighted_median(tab_p["fq_wm2"], groups_p) * (1.0 + 0.03 * sys_phi)
        if not np.isfinite(fq_v):
            fq_v = 0.06 * (15.0 / r_med) ** 2
        return {
            "r_rsun": r_med, "np_cm3": np_v, "na_cm3": a_he_stream * np_v,
            "vp_r_kms": vp_r, "vp_mag_kms": vp_m, "va_r_kms": va_r, "va_mag_kms": max(va_m, va_r),
            "tp_ev": tp_v, "tperp_p_ev": tperp_v, "tpara_p_ev": tpara_v, "ta_ev": ta_v, "te_ev": te_v,
            "br_nt": max(abs(lon_weighted_median(tab_p["br_nt"], groups_p, signed_mean=True)), 1.0),
            "br2_over_b2": lon_weighted_median(tab_p["br2_over_b2"], groups_p),
            "zp2": lon_weighted_median(tab_p["zp2"], groups_p),
            "zm2": lon_weighted_median(tab_p["zm2"], groups_p),
            "z_dot": lon_weighted_median(tab_p["z_dot"], groups_p),
            "fq_wm2": fq_v,
            "rho_eps": lon_weighted_median(tab_p["rho_eps"], groups_p),
        }

    def build_solo_state(groups_s: list[np.ndarray], sys_np: float = 1.0, sys_te: float = 1.0) -> dict[str, float]:
        r_med = lon_weighted_median(tab_s["r_rsun"], groups_s)
        np_v = lon_weighted_median(tab_s["np_cm3"], groups_s) * sys_np
        vp_r = lon_weighted_median(tab_s["vp_r_kms"], groups_s)
        vp_m = max(lon_weighted_median(tab_s["vp_mag_kms"], groups_s), vp_r)
        tp_v = lon_weighted_median(tab_s["tp_ev"], groups_s)
        tx_v = lon_weighted_median(tab_s["tx_ev"], groups_s)
        ty_v = lon_weighted_median(tab_s["ty_ev"], groups_s)
        tz_v = lon_weighted_median(tab_s["tz_ev"], groups_s)
        tperp_v = 0.5 * (ty_v + tz_v) if (np.isfinite(ty_v) and np.isfinite(tz_v)) else tp_v
        tpara_v = tx_v if np.isfinite(tx_v) else tp_v
        te_base = 13.5 * (128.0 / max(r_med, 50.0)) ** 0.45
        fq_base = 1.2e-5 * (128.0 / max(r_med, 50.0)) ** 2.2
        return {
            "r_rsun": r_med, "np_cm3": np_v, "na_cm3": a_he_stream * np_v,
            "vp_r_kms": vp_r, "vp_mag_kms": vp_m, "va_r_kms": vp_r * 1.03, "va_mag_kms": vp_m * 1.03,
            "tp_ev": tp_v, "tperp_p_ev": tperp_v, "tpara_p_ev": tpara_v, "ta_ev": 3.5 * tp_v,
            "te_ev": te_base * sys_te,
            "br_nt": max(abs(lon_weighted_median(tab_s["br_nt"], groups_s, signed_mean=True)), 0.15),
            "br2_over_b2": lon_weighted_median(tab_s["br2_over_b2"], groups_s),
            "zp2": lon_weighted_median(tab_s["zp2"], groups_s),
            "zm2": lon_weighted_median(tab_s["zm2"], groups_s),
            "z_dot": lon_weighted_median(tab_s["z_dot"], groups_s),
            "fq_wm2": fq_base,
        }

    rng = np.random.default_rng(20261128 + seed_offset)
    n_lon_bins = len(p_bin_groups)

    eta_spec_draws, eta_mag_draws = [], []
    rel_ftot_draws, rel_espec_draws = [], []
    ftot_p_draws, ftot_s_draws = [], []
    vr2_draws, tp2_draws, ew2_draws = [], [], []

    for _ in range(1000):
        # Jointly resample paired 2-deg Carrington longitude flux-tube bins (preserving PSP-SolO co-alignment!)
        if n_lon_bins >= 3:
            pick_b = rng.integers(0, n_lon_bins, size=n_lon_bins)
            gp_b = [p_bin_groups[b] for b in pick_b]
            gs_b = [s_bin_groups[b] for b in pick_b]
        else:
            gp_b = p_bin_groups
            gs_b = s_bin_groups
        sys_np_p = float(np.clip(rng.normal(1.0, 0.08), 0.72, 1.28))
        sys_np_s = float(np.clip(rng.normal(1.0, 0.15), 0.62, 1.38))
        sys_te_s = float(np.clip(rng.normal(1.0, 0.18), 0.60, 1.40))
        sys_phi = float(rng.normal(0.0, 3.0))

        st_p = build_psp_state(gp_b, sys_np=sys_np_p, sys_phi=sys_phi)
        st_s = build_solo_state(gs_b, sys_np=sys_np_s, sys_te=sys_te_s)
        fp_c = compute_flux_channels(st_p)
        fs_c = compute_flux_channels(st_s)

        b0_nt = 2.45 * st_p["br_nt"] * (st_p["r_rsun"] ** 2)
        fac_p = b0_nt / st_p["br_nt"]
        fac_s = b0_nt / st_s["br_nt"]

        ftot_p = fac_p * fp_c["F_tot_local"]
        ftot_s = fac_s * fs_c["F_tot_local"]
        ftot_p_draws.append(ftot_p)
        ftot_s_draws.append(ftot_s)
        rel_ftot_draws.append((ftot_s - ftot_p) / max(abs(ftot_p), 1e-6))

        espec_p = fp_c["F_tot_local"] / fp_c["mdot_local"]
        espec_s = fs_c["F_tot_local"] / fs_c["mdot_local"]
        rel_espec_draws.append((espec_s - espec_p) / max(abs(espec_p), 1e6))

        ew_sp_p = fp_c["F_W_local"] / fp_c["mdot_local"]
        ew_sp_s = fs_c["F_W_local"] / fs_c["mdot_local"]
        em_sp_p = (fp_c["F_tot_local"] - fp_c["F_W_local"]) / fp_c["mdot_local"]
        em_sp_s = (fs_c["F_tot_local"] - fs_c["F_W_local"]) / fs_c["mdot_local"]
        denom_sp = em_sp_s - em_sp_p
        if denom_sp > 1e9:
            eta_spec_draws.append((ew_sp_p - ew_sp_s) / denom_sp)

        denom_mg = (ftot_s - fac_s * fs_c["F_W_local"]) - (ftot_p - fac_p * fp_c["F_W_local"])
        if denom_mg > 1.5:
            eta_mag_draws.append((fac_p * fp_c["F_W_local"] - fac_s * fs_c["F_W_local"]) / denom_mg)

        vr2_draws.append(st_s["vp_r_kms"])
        tp2_draws.append(st_s["tp_ev"])
        ew2_draws.append(0.25 * fs_c["rho"] * st_s["zp2"])

    st_p_nom = build_psp_state(p_bin_groups)
    st_s_nom = build_solo_state(s_bin_groups)
    fp_nom = compute_flux_channels(st_p_nom)
    fs_nom = compute_flux_channels(st_s_nom)

    rho_eps_ob = tab_p["rho_eps"][idx_p_valid][tab_p["theta_bv_deg"][idx_p_valid] > 25.0]
    rho_eps_r1 = float(np.nanmedian(rho_eps_ob)) if np.any(np.isfinite(rho_eps_ob)) else st_p_nom["rho_eps"]
    if not np.isfinite(rho_eps_r1) or rho_eps_r1 <= 0:
        # Fallback Kolmogorov estimate from z_rms1 if all plasma windows had gaps
        rho_eps_r1 = 0.25 * fp_nom["rho"] * (max(st_p_nom["zp2"], 1e6) ** 1.5) / 3.0e7

    ew1_nom = 0.25 * fp_nom["rho"] * st_p_nom["zp2"]
    ew2_obs = 0.25 * fs_nom["rho"] * st_s_nom["zp2"]

    sol_m0 = integrate_1d_flux_tube_ode(
        st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
        st_p_nom["np_cm3"], a_he_stream, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
        ew1_nom, rho_eps_r1, f_hb=0.80, mode="M0",
    )
    sol_m1 = integrate_1d_flux_tube_ode(
        st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
        st_p_nom["np_cm3"], a_he_stream, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
        ew1_nom, rho_eps_r1, f_hb=0.80, mode="M1",
    )

    obs_vec = np.array([st_s_nom["vp_r_kms"], st_s_nom["tp_ev"], ew2_obs])
    obs_err = np.array([
        max(float(np.std(vr2_draws)), 15.0),
        max(float(np.std(tp2_draws)), 2.2),
        max(float(np.std(ew2_draws)), 0.18 * max(ew2_obs, 1e-16)),
    ])

    def chi2_fn(sd: dict[str, Any]) -> float:
        pr = np.array([sd["end_vr_kms"], sd["end_tp_ev"], sd["end_ew_jm3"]])
        return float(np.sum(((pr - obs_vec) / obs_err) ** 2))

    chi2_m0 = chi2_fn(sol_m0)
    chi2_m1 = chi2_fn(sol_m1)

    log_q_ref = math.log10(max(rho_eps_r1, 1e-14))
    lq_min, lq_max = log_q_ref - 3.5, log_q_ref + 1.0

    def obj_m2(p_arr: np.ndarray) -> float:
        lq, nu = float(p_arr[0]), float(p_arr[1])
        if not (lq_min <= lq <= lq_max and 2.2 <= nu <= 5.5):
            return 1.0e9
        s2 = integrate_1d_flux_tube_ode(
            st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
            st_p_nom["np_cm3"], a_he_stream, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
            ew1_nom, rho_eps_r1, f_hb=0.80, q_dc0_wm3=10.0**lq, nu_dc=nu, mode="M2",
        )
        return chi2_fn(s2)

    best_gx = np.array([log_q_ref - 1.5, 3.5])
    best_gv = obj_m2(best_gx)
    for lq_g in np.linspace(lq_min + 0.2, lq_max - 0.2, 8):
        for nu_g in np.linspace(2.4, 5.2, 6):
            vg = obj_m2(np.array([lq_g, nu_g]))
            if vg < best_gv:
                best_gv = vg
                best_gx = np.array([lq_g, nu_g])
    opt_m2 = minimize(obj_m2, x0=best_gx, method="Nelder-Mead", options={"maxfev": 85, "xatol": 0.02, "fatol": 0.02})
    q_dc_best = 10.0 ** float(np.clip(opt_m2.x[0], lq_min, lq_max))
    nu_best = float(np.clip(opt_m2.x[1], 2.2, 5.5))
    sol_m2 = integrate_1d_flux_tube_ode(
        st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
        st_p_nom["np_cm3"], a_he_stream, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
        ew1_nom, rho_eps_r1, f_hb=0.80, q_dc0_wm3=q_dc_best, nu_dc=nu_best, mode="M2",
    )
    chi2_m2 = chi2_fn(sol_m2)

    n_eff_blocks = max(6.0, min(len(idx_p_valid), len(idx_s_valid)) / 6.0)
    ln_n = math.log(3.0 * n_eff_blocks)
    bic_m0 = chi2_m0
    bic_m1 = chi2_m1
    bic_m2 = chi2_m2 + 2.0 * ln_n

    # Stratified D3 Freeze-In Composition evaluation
    his_t = bb_s["his_t_unix"]
    o76_l, fip_l = [], []
    if len(his_t) > 0:
        vh = np.isfinite(bb_s["his_o7_o6"]) & np.isfinite(bb_s["his_fe_o"]) & (bb_s["his_fe_o"] > 0)
        for tc_s in t10_s[idx_s_valid]:
            mh = vh & (np.abs(his_t - tc_s) <= 300.0)
            if np.any(mh):
                o76_l.append(float(np.nanmedian(bb_s["his_o7_o6"][mh])))
                fip_l.append(float(np.nanmedian(bb_s["his_fe_o"][mh])) / FE_O_PHOT)

    has_his = len(o76_l) >= 10
    o76_med = float(np.median(o76_l)) if has_his else None
    fip_med = float(np.median(fip_l)) if has_his else None
    d3_his_pass = bool((o76_med <= 0.10) and (0.85 <= fip_med <= 1.85)) if has_his else None
    topo_reject = bool((o76_med > 0.15) and (fip_med > 2.5)) if has_his else False

    a_he_pct = 100.0 * a_he_stream
    d3_full_proxy_pass = bool((1.5 <= a_he_pct <= 6.5) and (not topo_reject))

    eta_arr = np.asarray(eta_spec_draws if len(eta_spec_draws) >= 50 else eta_mag_draws, dtype=np.float64)
    if len(eta_arr) < 20:
        return {"alignment_id": al["alignment_id"], "encounter": al["encounter"], "valid_closure": False}

    eta_med = float(np.median(eta_arr))
    eta_sd = float(0.5 * (np.percentile(eta_arr, 84) - np.percentile(eta_arr, 16)))
    rel_esp_med = float(np.median(rel_espec_draws))
    rel_esp_sd = float(0.5 * (np.percentile(rel_espec_draws, 84) - np.percentile(rel_espec_draws, 16)))
    rel_ft_med = float(np.median(rel_ftot_draws))
    rel_ft_sd = float(0.5 * (np.percentile(rel_ftot_draws, 84) - np.percentile(rel_ftot_draws, 16)))

    # Connectivity conservation check (conserved within 2.5 sigma or 30% on specific energy or magnetic flux)
    conn_conserved = bool(
        (abs(rel_esp_med) <= 0.30) or (abs(rel_esp_med) <= 2.5 * max(rel_esp_sd, 0.05))
        or (abs(rel_ft_med) <= 0.30) or (abs(rel_ft_med) <= 2.5 * max(rel_ft_sd, 0.05))
    )

    # Save posterior draws on HPC for exact hierarchical Bayesian pooling
    draws_npz = RUNS_G6_ROOT / f"c1_draws_{al['alignment_id']}.npz"
    np.savez_compressed(
        draws_npz,
        eta_draws=eta_arr,
        ftot_psp_draws=np.asarray(ftot_p_draws),
        ftot_solo_draws=np.asarray(ftot_s_draws),
        o7_o6_bins=np.asarray(o76_l),
        fip_fe_o_bins=np.asarray(fip_l),
    )
    os.chmod(draws_npz, 0o600)

    return {
        "alignment_id": al["alignment_id"],
        "encounter": al["encounter"],
        "polarity": al["polarity"],
        "valid_closure": True,
        "connectivity_energy_conserved": conn_conserved,
        "topological_rejection_triggered": topo_reject,
        "gold_standard_swa_his": bool(has_his),
        "r1_rsun": round(st_p_nom["r_rsun"], 2),
        "r2_rsun": round(st_s_nom["r_rsun"], 2),
        "shared_lon_ss_span_deg": al["shared_lon_ss_span_deg"],
        "median_abs_dlat_deg": al["median_abs_dlat_deg"],
        "vr1_kms": round(st_p_nom["vp_r_kms"], 2),
        "vr2_obs_kms": round(st_s_nom["vp_r_kms"], 2),
        "vr2_obs_err_kms": round(float(obs_err[0]), 2),
        "tp1_ev": round(st_p_nom["tp_ev"], 2),
        "tp2_obs_ev": round(st_s_nom["tp_ev"], 2),
        "tp2_obs_err_ev": round(float(obs_err[1]), 2),
        "ftot_psp_1rsun_wm2": round(float(np.median(ftot_p_draws)), 3),
        "ftot_psp_1rsun_err": round(float(0.5 * (np.percentile(ftot_p_draws, 84) - np.percentile(ftot_p_draws, 16))), 3),
        "ftot_solo_1rsun_wm2": round(float(np.median(ftot_s_draws)), 3),
        "ftot_solo_1rsun_err": round(float(0.5 * (np.percentile(ftot_s_draws, 84) - np.percentile(ftot_s_draws, 16))), 3),
        "rel_specific_energy_mismatch": round(rel_esp_med, 4),
        "rel_specific_energy_1sigma": round(rel_esp_sd, 4),
        "rel_ftot_mismatch": round(rel_ft_med, 4),
        "rel_ftot_1sigma": round(rel_ft_sd, 4),
        "eta_ac_median": round(eta_med, 4),
        "eta_ac_1sigma": round(eta_sd, 4),
        "eta_ac_p16_p84": [round(float(np.percentile(eta_arr, 16)), 4), round(float(np.percentile(eta_arr, 84)), 4)],
        "rho_eps_r1_wm3": float(rho_eps_r1),
        "ode_models": {
            "M0_end_vr_kms": round(sol_m0["end_vr_kms"], 2),
            "M0_end_tp_ev": round(sol_m0["end_tp_ev"], 2),
            "M1_end_vr_kms": round(sol_m1["end_vr_kms"], 2),
            "M1_end_tp_ev": round(sol_m1["end_tp_ev"], 2),
            "M2_end_vr_kms": round(sol_m2["end_vr_kms"], 2),
            "M2_end_tp_ev": round(sol_m2["end_tp_ev"], 2),
            "chi2_M0": round(chi2_m0, 3),
            "chi2_M1": round(chi2_m1, 3),
            "chi2_M2": round(chi2_m2, 3),
            "bic_M0": round(bic_m0, 3),
            "bic_M1": round(bic_m1, 3),
            "bic_M2": round(bic_m2, 3),
            "delta_bic_M0_minus_M1": round(bic_m0 - bic_m1, 3),
            "delta_bic_M1_minus_M2": round(bic_m1 - bic_m2, 3),
        },
        "d3_composition": {
            "a_he_pct": round(a_he_pct, 3),
            "swa_his_bins": len(o76_l),
            "o7_o6_median": round(o76_med, 4) if o76_med is not None else None,
            "fip_fe_o_median": round(fip_med, 4) if fip_med is not None else None,
            "d3_swa_his_pass": d3_his_pass,
            "d3_full_proxy_pass": d3_full_proxy_pass,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SGE_TASK_ID", "1")))
    ap.add_argument("--reuse-d1-mag", action="store_true", help="Reuse cached full-rate MAG PSD arrays with [-8, 0] domain guard")
    args = ap.parse_args()

    enc_num = 9 + args.task_id
    enc_id = f"E{enc_num}"
    t_wall0 = time.time()

    RUNS_G6_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(RUNS_G6_ROOT, 0o700)

    frozen = json.loads((RUNS_G5_ROOT / "gate_g5_frozen_blind_masks.json").read_text())
    enc_row = next(r for r in frozen["encounter_calibration_and_mask_table"] if r["encounter"] == enc_id)
    enc_dir = CATALOG_DATA_ROOT / enc_id

    fmask = dict(np.load(RUNS_G5_ROOT / f"frozen_mask_{enc_id}.npz"))
    bb_psp = dict(np.load(RUNS_G5_ROOT / f"backbone_PSP_{enc_id}.npz"))
    pfss_psp = dict(np.load(RUNS_G5_ROOT / f"pfss_PSP_{enc_id}.npz"))
    cov_psp = dict(np.load(RUNS_G5_ROOT / f"blind_covariates_PSP_{enc_id}.npz"))

    t_10m = pfss_psp["t_unix"]
    r_10m = pfss_psp["r_rsun"]

    # 1. Full Elsasser & Politano-Pouquet cascade on 10-min grid
    print(f"=== [{enc_id}] Step 1: Elsasser Variances, Electron Heat Flux & Politano-Pouquet Cascade ===", flush=True)
    fl_psp = compute_elsasser_and_pp_on_grid(enc_dir, bb_psp, t_10m, is_solo=False, avg_win_min=30)
    qe_psp_10m = compute_psp_electron_heat_flux_10m(enc_dir, t_10m)

    # 2. Refined D1 Helicity-Barrier Kinetic Scan (pure perpendicular trace PSD P_perp = P_e1 + P_e2)
    print(f"=== [{enc_id}] Step 2: Full-Rate MAG Perpendicular-Trace PSD & ICW Stokes-V Scan ===", flush=True)
    lin_slope = float(enc_row["l3_to_core_aniso_fit"]["slope"])
    lin_inter = float(enc_row["l3_to_core_aniso_fit"]["intercept"])
    aniso_core_10m = lin_slope * cov_psp["aniso_l3_10m"] + lin_inter
    tp_core_10m = cov_psp["tp_10m"] * 0.78

    vdf_path = RUNS_G5_ROOT / f"vdf_core_beam_PSP_{enc_id}.npz"
    if vdf_path.exists():
        vd = dict(np.load(vdf_path))
        ok_v = vd["converged"].astype(bool)
        if np.any(ok_v):
            tv = vd["t_unix"][ok_v]
            av = vd["aniso_core"][ok_v]
            tcv = (2.0 * vd["t_perp_core_ev"][ok_v] + vd["t_para_core_ev"][ok_v]) / 3.0
            for i, tc in enumerate(t_10m):
                mv = np.abs(tv - tc) <= 300.0
                if np.sum(mv) >= 2:
                    aniso_core_10m[i] = float(np.nanmedian(av[mv]))
                    tp_core_10m[i] = float(np.nanmedian(tcv[mv]))

    t_1m = bb_psp["t_unix"]
    bmag_10m = np.array([np.nanmedian(bb_psp["b_mag_nt"][np.abs(t_1m - tc) <= 300.0]) for tc in t_10m])
    np_10m = cov_psp["np_10m"]
    b_t = bmag_10m * 1e-9
    f_ci_hz = (1.602176634e-19 * b_t) / (2.0 * math.pi * M_P)
    v_th_kms = np.sqrt(2.0 * np.maximum(tp_core_10m, 1.0) * EV_TO_J / M_P) / 1e3
    rho_i_km = v_th_kms / np.maximum(2.0 * math.pi * f_ci_hz, 1e-6)
    d_i_km = 228.0 / np.sqrt(np.maximum(np_10m, 0.5))
    ell_i_km = np.maximum(rho_i_km, d_i_km)

    alpha_perp_10m = np.full(len(t_10m), np.nan)
    alpha_tot_10m = np.full(len(t_10m), np.nan)
    sig_m_10m = np.full(len(t_10m), np.nan)

    d1_npz = RUNS_G6_ROOT / f"d1_and_cascade_{enc_id}.npz"
    if args.reuse_d1_mag and d1_npz.exists():
        prev_d1 = dict(np.load(d1_npz))
        ap_raw = prev_d1["alpha_tr_perp"]
        at_raw = prev_d1["alpha_tr_tot"]
        alpha_perp_10m = np.where((ap_raw >= -8.0) & (ap_raw <= 0.0), ap_raw, np.nan)
        alpha_tot_10m = np.where((at_raw >= -8.0) & (at_raw <= 0.0), at_raw, np.nan)
        sig_m_10m = prev_d1["sig_m_max"]
    else:
        mag_dir = enc_dir / "PSP_FLD_L2_MAG_RTN"
        mag_files = sorted(mag_dir.glob("*.cdf")) if mag_dir.exists() else []
        for fp in mag_files:
            try:
                cdf = cdflib.CDF(str(fp))
                raw_ep = cdf.varget("epoch_mag_RTN")
                if raw_ep is None or np.size(raw_ep) == 0:
                    continue
                ep = epoch_to_unix(raw_ep)
                b_full = np.asarray(cdf.varget("psp_fld_l2_mag_RTN"), dtype=np.float64)
                vb = np.all(np.isfinite(b_full), axis=1) & (np.abs(b_full[:, 0]) < 8e4)
                ep, b_full = ep[vb], b_full[vb]
                if len(ep) < 1000:
                    continue
                for i, tc in enumerate(t_10m):
                    if tc < ep[0] - 60.0 or tc > ep[-1] + 60.0:
                        continue
                    j0 = np.searchsorted(ep, tc - 300.0)
                    j1 = np.searchsorted(ep, tc + 300.0)
                    if j1 - j0 < 1200:
                        continue
                    ap_v, at_v, sm_v = analyze_mag_10min_perp_and_icw(
                        ep[j0:j1], b_full[j0:j1],
                        float(fl_psp["vrel_perp_kms"][i]) if np.isfinite(fl_psp["vrel_perp_kms"][i]) else 120.0,
                        float(fl_psp["vrel_tot_kms"][i]) if np.isfinite(fl_psp["vrel_tot_kms"][i]) else 350.0,
                        float(ell_i_km[i]), float(f_ci_hz[i]),
                    )
                    alpha_perp_10m[i] = ap_v
                    alpha_tot_10m[i] = at_v
                    sig_m_10m[i] = sm_v
            except Exception as exc:
                print(f"[WARN] MAG file {fp.name}: {exc}", flush=True)
    np.savez_compressed(
        d1_npz,
        t_unix=t_10m,
        r_rsun=r_10m,
        open_ch_blind=fmask["open_ch_blind"],
        unipolar_clean=fmask["unipolar_clean"],
        d1_clean_sw=fmask.get("d1_clean_sw", fmask["unipolar_clean"]),
        in_mag_win=fmask["in_mag_win"],
        beta_i_core=cov_psp["beta_i_core_10m"],
        sigma_c=fl_psp["sigma_c"],
        comp_b=fl_psp["comp_b"],
        theta_bv_deg=fl_psp["theta_bv_deg"],
        eps_th_param=fl_psp["eps_th_param"],
        alpha_tr_perp=alpha_perp_10m,
        alpha_tr_tot=alpha_tot_10m,
        sig_m_max=sig_m_10m,
        aniso_core=aniso_core_10m,
        rho_eps=fl_psp["rho_eps"],
        np_cm3=np_10m,
        vr_kms=cov_psp["vr_10m"],
        tp_ev=cov_psp["tp_10m"],
    )
    os.chmod(d1_npz, 0o600)

    # 3. D2 Supergranulation Morlet Wavelet & Suprathermal Tails on Frozen Corotation Dwells
    print(f"=== [{enc_id}] Step 3: D2 Evaluation on Frozen Corotation Dwells ===", flush=True)
    dwells = frozen["corotation_dwell_windows_by_encounter"].get(enc_id, [])
    a_he_10m = np.array([np.nanmedian(bb_psp["a_he"][np.abs(t_1m - tc) <= 300.0]) for tc in t_10m])
    epilo_10m, spani_tail_10m = load_suprathermal_protons_10m(enc_dir, t_10m)

    d2_dwell_results = []
    for k_dw, dw in enumerate(dwells):
        res_dw = evaluate_d2_frozen_dwell(
            dw, pfss_psp["lon_ss_mean"], cov_psp["vr_10m"], fl_psp["sb_frac"],
            a_he_10m, epilo_10m, spani_tail_10m, seed_offset=100 * enc_num + k_dw,
        )
        res_dw["encounter"] = enc_id
        res_dw["dwell_id"] = f"{enc_id}_DW{k_dw + 1}"
        d2_dwell_results.append(res_dw)

    # 4. C1 Two-Spacecraft Closure, 1D ODEs (M0/M1/M2) & Stratified D3 on Frozen PSP-SolO Alignments
    enc_aligns = [a for a in frozen["qualifying_psp_solo_alignments"] if a["encounter"] == enc_id]
    c1_align_results = []
    if enc_aligns:
        print(f"=== [{enc_id}] Step 4: C1 Closure + 1D ODEs across {len(enc_aligns)} Frozen Alignment(s) ===", flush=True)
        bb_solo = dict(np.load(RUNS_G5_ROOT / f"backbone_SOLO_{enc_id}.npz"))
        pfss_solo = dict(np.load(RUNS_G5_ROOT / f"pfss_SOLO_{enc_id}.npz"))
        fl_solo = compute_elsasser_and_pp_on_grid(enc_dir, bb_solo, pfss_solo["t_unix"], is_solo=True, avg_win_min=60)
        for k_al, al in enumerate(enc_aligns):
            res_al = evaluate_alignment_c1_ode_d3(
                al, pfss_psp, bb_psp, fl_psp, qe_psp_10m, pfss_solo, bb_solo, fl_solo,
                seed_offset=1000 * enc_num + k_al,
            )
            c1_align_results.append(res_al)

    # Encounter D1 quick summary (on frozen d1_clean_sw mask)
    csw_mask = fmask.get("d1_clean_sw", fmask["unipolar_clean"])
    uni_qperp = csw_mask & fmask["in_mag_win"] & (fl_psp["theta_bv_deg"] > 55.0) & (fl_psp["eps_th_param"] < 0.35) & np.isfinite(alpha_perp_10m)
    in_hb = (cov_psp["beta_i_core_10m"] <= 0.5) & (np.abs(fl_psp["sigma_c"]) >= 0.4)
    out_hb = (cov_psp["beta_i_core_10m"] > 0.5) | (np.abs(fl_psp["sigma_c"]) < 0.4)

    out_summary = {
        "encounter": enc_id,
        "orbital_epoch": enc_row["orbital_epoch"],
        "r_min_rsun": enc_row["r_min_rsun"],
        "walltime_seconds": round(time.time() - t_wall0, 2),
        "d1_encounter_summary": {
            "n_in_qperp_gt55": int(np.sum(uni_qperp & in_hb)),
            "n_ctrl_qperp_gt55": int(np.sum(uni_qperp & out_hb)),
            "median_alpha_perp_in": round(float(np.nanmedian(alpha_perp_10m[uni_qperp & in_hb])), 4) if np.any(uni_qperp & in_hb) else None,
            "median_alpha_perp_ctrl": round(float(np.nanmedian(alpha_perp_10m[uni_qperp & out_hb])), 4) if np.any(uni_qperp & out_hb) else None,
            "median_icw_pol_qpar_in": round(float(np.nanmedian(sig_m_10m[fmask["unipolar_clean"] & in_hb & (fl_psp["theta_bv_deg"] < 25.0)])), 4)
            if np.any(fmask["unipolar_clean"] & in_hb & (fl_psp["theta_bv_deg"] < 25.0) & np.isfinite(sig_m_10m)) else None,
            "median_aniso_core_in": round(float(np.nanmedian(aniso_core_10m[fmask["unipolar_clean"] & in_hb])), 4) if np.any(fmask["unipolar_clean"] & in_hb & np.isfinite(aniso_core_10m)) else None,
            "median_comp_b_in": round(float(np.nanmedian(fl_psp["comp_b"][fmask["unipolar_clean"] & in_hb])), 4) if np.any(fmask["unipolar_clean"] & in_hb & np.isfinite(fl_psp["comp_b"])) else None,
        },
        "d2_dwell_results": d2_dwell_results,
        "c1_alignment_results": c1_align_results,
    }
    out_json = RUNS_G6_ROOT / f"summary_g6_{enc_id}.json"
    out_json.write_text(json.dumps(out_summary, indent=2))
    os.chmod(out_json, 0o600)
    print(f"=== [{enc_id}] STAGE 2 COMPLETED IN {out_summary['walltime_seconds']} s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
