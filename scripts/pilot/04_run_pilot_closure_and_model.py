#!/usr/bin/env python3
"""
End-to-End Pilot Energy-Budget Closure (C1), Competing-Mechanism Discriminants (D1-D3),
1D Expanding Flux-Tube ODE Model (M0/M1/M2), 1,000-Draw Joint Bootstrap, & Gates G3-G4
Ticket: Execute Pilot Energy-Budget Closure, 1D Flux-Tube Model & Benchmark Gate Verification on HPC
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cdflib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pywt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.stats import chi2, mannwhitneyu, spearmanr

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
DATA_ROOT = CORONAL_ROOT / "data" / "pilot"
RUNS_ROOT = CORONAL_ROOT / "runs" / "pilot_audit"

# Physical constants (SI)
EV_TO_J = 1.602176634e-19
K_B = 1.380649e-23
M_P = 1.67262192369e-27
M_ALPHA = 6.64465675e-27
MU_0 = 4.0e-7 * math.pi
G_M_SUN = 1.32712440018e20  # m^3 s^-2
R_SUN_M = 6.957e8
OMEGA_SUN_RAD = 2.0 * math.pi / (25.38 * 86400.0)
FE_O_PHOT = 10.0 ** (7.50 - 8.69)  # 0.064565 (Asplund et al. 2009/2021 photospheric Fe/O)


def epoch_to_unix(ep: np.ndarray) -> np.ndarray:
    arr = np.asarray(ep)
    if arr.size > 2 and arr.dtype == np.int64:
        good = arr > 0
        if np.all(good):
            t0 = float(np.asarray(cdflib.cdfepoch.unixtime(arr[:1])).reshape(-1)[0])
            return t0 + (arr - arr[0]).astype(np.float64) * 1.0e-9
    return np.asarray(cdflib.cdfepoch.unixtime(arr), dtype=np.float64)


# ==============================================================================
# 1. Electron Heat Flux & Fluctuation / Wave / Politano-Pouquet Loaders
# ==============================================================================

def compute_psp_electron_heat_flux_1m(win_dir: Path, grid_t_1m: np.ndarray, br_1m: np.ndarray) -> np.ndarray:
    """
    Integrate suprathermal electron strahl+halo parallel heat flux q_||,e (W m^-2)
    from PSP SPAN-E L3 PAD across E in [65, 2000] eV with ambipolar factor 0.75.
    """
    pad_files = sorted((win_dir / "PSP_SWP_SPE_SF0_L3_PAD").glob("*.cdf"))
    t_list, q_list = [], []
    for fp in pad_files:
        cdf = cdflib.CDF(str(fp))
        raw_ep = cdf.varget("Epoch")
        if raw_ep is None or np.size(raw_ep) == 0:
            continue
        ep = epoch_to_unix(raw_ep)
        eflux = np.asarray(cdf.varget("EFLUX_VS_PA_E"), dtype=np.float64)  # (N, 12, 32) eV/(cm2 s sr eV)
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
        en_use = en_s[e_mask]

        order_pa = np.argsort(pa_med)
        pa_rad = np.deg2rad(pa_med[order_pa])

        ef_sub = eflux[:, order_pa, :][:, :, order_e][:, :, e_mask]
        ef_sub = np.where(np.isfinite(ef_sub) & (ef_sub >= 0.0) & (ef_sub < 1e15), ef_sub, 0.0)

        # Integrate over pitch angle: int_0^pi 2*pi * sin(a) * cos(a) * J_E da
        weight_pa = 2.0 * math.pi * np.sin(pa_rad) * np.cos(pa_rad)
        int_pa = np.trapezoid(ef_sub * weight_pa[None, :, None], x=pa_rad, axis=1)  # (N, nE)
        # Integrate over energy (eV): e * 1e4 * int J_E dE_eV -> W m^-2
        q_para = 0.75 * EV_TO_J * 1e4 * np.trapezoid(int_pa, x=en_use, axis=1)
        t_list.append(ep)
        q_list.append(np.abs(q_para))

    if not t_list:
        return np.full_like(grid_t_1m, np.nan)
    tc = np.concatenate(t_list)
    qc = np.concatenate(q_list)
    edges = np.concatenate([grid_t_1m - 30.0, [grid_t_1m[-1] + 30.0]])
    idx = np.searchsorted(edges, tc, side="right") - 1
    m = (idx >= 0) & (idx < len(grid_t_1m)) & np.isfinite(qc)
    q_1m = np.full_like(grid_t_1m, np.nan)
    for u_i in np.unique(idx[m]):
        q_1m[u_i] = np.nanmedian(qc[m][idx[m] == u_i])
    return q_1m


def compute_elsasser_and_cascade(
    win_dir: Path,
    bb: dict[str, np.ndarray],
    is_solo: bool = False,
    avg_win_min: int = 30,
) -> dict[str, np.ndarray]:
    """
    Compute correlation-window Elsasser variances <|z+|^2>, <|z-|^2>, sigma_c, sigma_r,
    wave energy flux F_W (W m^-2), magnetic compressibility C_B, and Politano-Pouquet
    third-order cascade rate epsilon (J kg^-1 s^-1) on native plasma cadence (~3.5-7 s PSP, 4 s SolO).
    """
    t_1m = bb["t_unix"]
    if not is_solo:
        # Load native SPAN-I velocity + 4_SA_PER_CYC magnetic field
        spi_files = sorted((win_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf"))
        mag_files = sorted((win_dir / "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC").glob("*.cdf"))
        tp_list, vp_list, vsc_list = [], [], []
        for fp in spi_files:
            c = cdflib.CDF(str(fp))
            ep = epoch_to_unix(c.varget("Epoch"))
            v = np.asarray(c.varget("VEL_RTN_SUN"), dtype=np.float64)
            vsc = np.asarray(c.varget("SC_VEL_RTN_SUN"), dtype=np.float64)
            m = np.all(np.isfinite(v), axis=1) & (np.abs(v[:, 0]) < 1500.0) & (v[:, 0] > 80.0)
            tp_list.append(ep[m])
            vp_list.append(v[m])
            vsc_list.append(vsc[m] if vsc.shape == v.shape else np.zeros_like(v[m]))
        t_v = np.concatenate(tp_list)
        v_rtn = np.concatenate(vp_list) * 1e3  # m/s
        vsc_rtn = np.concatenate(vsc_list) * 1e3
        ord_v = np.argsort(t_v)
        t_v, v_rtn, vsc_rtn = t_v[ord_v], v_rtn[ord_v], vsc_rtn[ord_v]

        tb_list, b_list = [], []
        for fp in mag_files:
            c = cdflib.CDF(str(fp))
            ep = epoch_to_unix(c.varget("epoch_mag_RTN_4_Sa_per_Cyc"))
            b = np.asarray(c.varget("psp_fld_l2_mag_RTN_4_Sa_per_Cyc"), dtype=np.float64)
            m = np.all(np.isfinite(b), axis=1) & (np.linalg.norm(b, axis=1) < 5e4)
            tb_list.append(ep[m])
            b_list.append(b[m])
        t_b = np.concatenate(tb_list)
        b_nt = np.concatenate(b_list)
        ord_b = np.argsort(t_b)
        t_b, b_nt = t_b[ord_b], b_nt[ord_b]

        np_1m = bb["np_unified"]
        na_1m = bb["na_unified"]
    else:
        pas_files = sorted((win_dir / "SOLO_L2_SWA-PAS-GRND-MOM").glob("*.cdf"))
        mag_files = sorted((win_dir / "SOLO_L2_MAG-RTN-NORMAL").glob("*.cdf"))
        tp_list, vp_list, vsc_list = [], [], []
        for fp in pas_files:
            c = cdflib.CDF(str(fp))
            ep = epoch_to_unix(c.varget("Epoch"))
            v = np.asarray(c.varget("V_RTN"), dtype=np.float64)
            vsc = np.asarray(c.varget("V_SOLO_RTN"), dtype=np.float64)
            m = np.all(np.isfinite(v), axis=1) & (np.abs(v[:, 0]) < 1500.0) & (v[:, 0] > 100.0)
            tp_list.append(ep[m])
            vp_list.append(v[m])
            vsc_list.append(vsc[m] if vsc.shape == v.shape else np.zeros_like(v[m]))
        t_v = np.concatenate(tp_list)
        v_rtn = np.concatenate(vp_list) * 1e3
        vsc_rtn = np.concatenate(vsc_list) * 1e3
        ord_v = np.argsort(t_v)
        t_v, v_rtn, vsc_rtn = t_v[ord_v], v_rtn[ord_v], vsc_rtn[ord_v]

        tb_list, b_list = [], []
        for fp in mag_files:
            c = cdflib.CDF(str(fp))
            ep = epoch_to_unix(c.varget("EPOCH"))
            b = np.asarray(c.varget("B_RTN"), dtype=np.float64)
            m = np.all(np.isfinite(b), axis=1) & (np.linalg.norm(b, axis=1) < 1e4)
            tb_list.append(ep[m])
            b_list.append(b[m])
        t_b = np.concatenate(tb_list)
        b_nt = np.concatenate(b_list)
        ord_b = np.argsort(t_b)
        t_b, b_nt = t_b[ord_b], b_nt[ord_b]

        np_1m = bb["np_cm3"]
        na_1m = 0.032 * np_1m  # Matched coronal-hole alpha ratio

    # Interpolate B onto native plasma timestamps t_v
    b_interp = np.column_stack([np.interp(t_v, t_b, b_nt[:, j]) for j in range(3)]) * 1e-9  # Tesla
    # Interpolate calibrated mass density rho onto t_v
    rho_1m = (M_P * np_1m + M_ALPHA * np.where(np.isfinite(na_1m), na_1m, 0.03 * np_1m)) * 1e6  # kg m^-3
    valid_r = np.isfinite(rho_1m) & (rho_1m > 0)
    rho_tv = np.interp(t_v, t_1m[valid_r], rho_1m[valid_r])

    # Evaluate on 10-minute centers across bb["t_unix"] using sliding `avg_win_min` windows
    t_centers = np.arange(t_1m[0] + 300.0, t_1m[-1], 600.0)
    half_w = 0.5 * avg_win_min * 60.0

    n_c = len(t_centers)
    zp2 = np.full(n_c, np.nan)
    zm2 = np.full(n_c, np.nan)
    z_dot = np.full(n_c, np.nan)
    db2_mag = np.full(n_c, np.nan)
    sigma_c = np.full(n_c, np.nan)
    sigma_r = np.full(n_c, np.nan)
    comp_b = np.full(n_c, np.nan)
    theta_bv_deg = np.full(n_c, np.nan)
    eps_th_param = np.full(n_c, np.nan)
    eps_pp = np.full(n_c, np.nan)  # Politano-Pouquet J kg^-1 s^-1
    rho_eps = np.full(n_c, np.nan)  # W m^-3
    sb_frac = np.full(n_c, np.nan)  # Switchback fraction (deflection > 60 deg from Parker/radial)

    for i, tc in enumerate(t_centers):
        i0 = np.searchsorted(t_v, tc - half_w)
        i1 = np.searchsorted(t_v, tc + half_w)
        if i1 - i0 < 40:
            continue
        ts = t_v[i0:i1]
        vs = v_rtn[i0:i1]
        vscs = vsc_rtn[i0:i1]
        bs = b_interp[i0:i1]
        rhos = rho_tv[i0:i1]

        rho0 = float(np.nanmedian(rhos))
        if not np.isfinite(rho0) or rho0 <= 0:
            continue

        # Also compute exact full-cadence magnetic fluctuation variance from t_b in the same window
        jb0 = np.searchsorted(t_b, tc - half_w)
        jb1 = np.searchsorted(t_b, tc + half_w)
        if jb1 - jb0 >= 100:
            b_hi = b_nt[jb0:jb1] * 1e-9
            b0_vec = np.nanmean(b_hi, axis=0)
            db_hi = b_hi - b0_vec[None, :]
            var_b_vec = float(np.mean(np.sum(db_hi**2, axis=1)))
            var_b_mod = float(np.var(np.linalg.norm(b_hi, axis=1)))
            db2_mag[i] = var_b_vec
            comp_b[i] = var_b_mod / max(var_b_vec, 1e-30)
            # Switchback deflection angle relative to background polarity (-R for inward B_r < 0)
            sgn_bg = -1.0 if np.median(b_hi[:, 0]) < 0 else 1.0
            cos_th = sgn_bg * b_hi[:, 0] / np.maximum(np.linalg.norm(b_hi, axis=1), 1e-15)
            sb_frac[i] = float(np.mean(cos_th < 0.5))  # > 60 deg deflection (z > 0.25)
        else:
            b0_vec = np.nanmean(bs, axis=0)

        v0_vec = np.nanmean(vs, axis=0)
        vrel_vec = v0_vec - np.nanmean(vscs, axis=0)
        b0_norm = float(np.linalg.norm(b0_vec))
        vrel_norm = float(np.linalg.norm(vrel_vec))
        if b0_norm <= 0 or vrel_norm <= 0:
            continue

        cos_bv = np.clip(abs(float(np.dot(vrel_vec, b0_vec))) / (vrel_norm * b0_norm), 0.0, 1.0)
        th_bv = math.degrees(math.acos(cos_bv))
        theta_bv_deg[i] = th_bv

        dv = vs - v0_vec[None, :]
        db_va = (bs - b0_vec[None, :]) / math.sqrt(MU_0 * rho0)
        sgn_br = 1.0 if b0_vec[0] >= 0 else -1.0

        # Outward Elsasser z+ (propagating anti-sunward) & inward z-
        zp = dv - sgn_br * db_va
        zm = dv + sgn_br * db_va

        e_plus = float(np.mean(np.sum(zp**2, axis=1)))
        e_minus = float(np.mean(np.sum(zm**2, axis=1)))
        ev = float(np.mean(np.sum(dv**2, axis=1)))
        eb = float(np.mean(np.sum(db_va**2, axis=1)))

        # Rescale Elsasser variance if native plasma cadence slightly attenuates high-f relative to MAG
        if np.isfinite(db2_mag[i]) and eb > 0:
            eb_hi = db2_mag[i] / (MU_0 * rho0)
            att_fac = max(1.0, min(eb_hi / eb, 2.0))
        else:
            att_fac = 1.0

        zp2[i] = e_plus * att_fac
        zm2[i] = e_minus * att_fac
        z_dot[i] = float(np.mean(np.sum(zp * zm, axis=1))) * att_fac
        sigma_c[i] = (e_plus - e_minus) / max(e_plus + e_minus, 1e-30)
        sigma_r[i] = (ev - eb) / max(ev + eb, 1e-30)

        du_rms = math.sqrt(ev)
        v_perp_rel = max(vrel_norm * math.sin(math.radians(th_bv)), 1e3)
        eps_th_param[i] = du_rms / (math.sqrt(2.0) * v_perp_rel)

        # Politano-Pouquet third-order cascade law across lags tau in [15 s, 180 s]
        dt_med = float(np.median(np.diff(ts)))
        if 1.0 <= dt_med <= 15.0:
            va_vec = -sgn_br * b0_vec / math.sqrt(MU_0 * rho0)
            v_eff = float(np.linalg.norm(vrel_vec + va_vec))
            r_hat = vrel_vec / vrel_norm
            eps_lags = []
            for step in (3, 5, 8, 12, 18, 25):
                if step >= len(ts) // 3:
                    continue
                dt_s = ts[step:] - ts[:-step]
                good_l = np.abs(dt_s - step * dt_med) < 0.35 * step * dt_med
                if np.sum(good_l) < 25:
                    continue
                ell = v_eff * float(np.median(dt_s[good_l]))
                # Inertial range ~ 5e5 m to 8e7 m
                if not (4e5 <= ell <= 1.0e8):
                    continue
                dzp = zp[step:][good_l] - zp[:-step][good_l]
                dzm = zm[step:][good_l] - zm[:-step][good_l]
                dzp_l = dzp @ r_hat
                dzm_l = dzm @ r_hat
                y_plus = float(np.mean(dzm_l * np.sum(dzp**2, axis=1)))
                y_minus = float(np.mean(dzp_l * np.sum(dzm**2, axis=1)))
                # Use absolute mixed third-order transfer rate (standard near-Sun signed/unsigned estimator)
                e_p_est = abs(-0.75 * y_plus / ell)
                e_m_est = abs(-0.75 * y_minus / ell)
                eps_lags.append(0.5 * (e_p_est + e_m_est))
            if len(eps_lags) >= 2:
                eps_pp[i] = float(np.median(eps_lags))
                rho_eps[i] = rho0 * eps_pp[i]

    return {
        "t_10m": t_centers,
        "zp2": zp2,
        "zm2": zm2,
        "z_dot": z_dot,
        "db2_mag": db2_mag,
        "sigma_c": sigma_c,
        "sigma_r": sigma_r,
        "comp_b": comp_b,
        "theta_bv_deg": theta_bv_deg,
        "eps_th_param": eps_th_param,
        "eps_pp": eps_pp,
        "rho_eps": rho_eps,
        "sb_frac": sb_frac,
    }


# ==============================================================================
# 2. Metric D1: Full-Rate MAG Morlet Wavelet Helicity-Barrier Kinetic Scan
# ==============================================================================

def _analyze_mag_10min_chunk(args: tuple) -> tuple[float, float, float, float]:
    """
    Fast vectorized 2D-STFT Welch PSD & Cross-Spectral Stokes-V Helicity estimator:
    Computes ion-scale transition slope alpha_tr across k_perp * max(rho_i, d_i) in [0.7, 2.5]
    strictly above the fluxgate sensor noise floor, and coherent circular polarization
    peak |sigma_m|_max in [0.25, 2.5] f_ci in < 1 ms per 10-min chunk (no multiprocessing needed).
    """
    tc, t_sec, b_nt, vrel_perp_kms, vrel_tot_kms, ell_i_km, f_ci_hz = args
    if len(t_sec) < 1000 or not (np.isfinite(ell_i_km) and ell_i_km > 0 and np.isfinite(f_ci_hz) and f_ci_hz > 0.02):
        return (tc, np.nan, np.nan, np.nan)

    dt_raw = float(np.median(np.diff(t_sec)))
    if dt_raw <= 0 or dt_raw > 0.25:
        return (tc, np.nan, np.nan, np.nan)

    # Anti-aliased block decimation to ~60-75 Hz when raw rate is ~293 Hz (4x speedup, preserves <= 25 Hz cleanly)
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
        return (tc, np.nan, np.nan, np.nan)
    bx = np.interp(t_uni, t_d, b_d[:, 0])
    by = np.interp(t_uni, t_d, b_d[:, 1])
    bz = np.interp(t_uni, t_d, b_d[:, 2])

    b0 = np.array([np.mean(bx), np.mean(by), np.mean(bz)])
    b0_mag = float(np.linalg.norm(b0))
    if b0_mag < 1.0:
        return (tc, np.nan, np.nan, np.nan)
    b_hat = b0 / b0_mag
    ref = np.array([0.0, 0.0, 1.0]) if abs(b_hat[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, b_hat)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(b_hat, e1)

    b_mat = np.column_stack([bx - b0[0], by - b0[1], bz - b0[2]])
    b_p1 = b_mat @ e1
    b_p2 = b_mat @ e2
    b_par = b_mat @ b_hat

    # Vectorized 2D Welch / Short-Time Fourier Transform across 50%-overlapping Hann windows (~14 s each)
    nperseg = min(len(t_uni) // 4, 1024)
    step = max(1, nperseg // 2)
    starts = np.arange(0, len(t_uni) - nperseg + 1, step)
    if len(starts) < 4:
        return (tc, np.nan, np.nan, np.nan)

    idx_2d = starts[:, None] + np.arange(nperseg)[None, :]
    win = np.hanning(nperseg)[None, :]

    seg1 = b_p1[idx_2d]
    seg2 = b_p2[idx_2d]
    segp = b_par[idx_2d]
    f1 = np.fft.rfft((seg1 - np.mean(seg1, axis=1, keepdims=True)) * win, axis=1)
    f2 = np.fft.rfft((seg2 - np.mean(seg2, axis=1, keepdims=True)) * win, axis=1)
    fp = np.fft.rfft((segp - np.mean(segp, axis=1, keepdims=True)) * win, axis=1)

    freqs = np.fft.rfftfreq(nperseg, d=dt)
    psd_tr = np.mean(np.abs(f1) ** 2 + np.abs(f2) ** 2 + np.abs(fp) ** 2, axis=0)

    f_nyq = 0.5 / dt
    hi_noise_mask = (freqs >= 0.72 * f_nyq) & (freqs <= 0.95 * f_nyq)
    noise_floor = float(np.median(psd_tr[hi_noise_mask])) if np.sum(hi_noise_mask) >= 4 else 0.0

    v_conv = max(vrel_perp_kms, 0.5 * vrel_tot_kms, 60.0)
    k_ell_i = (2.0 * math.pi * freqs / v_conv) * ell_i_km
    tr_mask = (
        (k_ell_i >= 0.70)
        & (k_ell_i <= 2.50)
        & (freqs <= min(18.0, 0.55 * f_nyq))
        & (psd_tr > max(5.0 * noise_floor, 1e-30))
    )
    if np.sum(tr_mask) >= 4:
        psd_clean = np.maximum(psd_tr[tr_mask] - noise_floor, 1e-30)
        alpha_tr = float(np.polyfit(np.log10(freqs[tr_mask]), np.log10(psd_clean), 1)[0])
    else:
        alpha_tr = np.nan

    # Coherent Cross-Spectral Magnetic Helicity |sigma_m(f)| in [0.25, 2.5] f_ci across ~28s groups (4 overlapping segments)
    icw_mask = (freqs >= max(0.25 * f_ci_hz, 0.15)) & (freqs <= min(2.5 * f_ci_hz, 18.0, 0.65 * f_nyq))
    if np.sum(icw_mask) >= 4:
        c12 = -2.0 * np.imag(f1[:, icw_mask] * np.conj(f2[:, icw_mask]))
        p12 = np.abs(f1[:, icw_mask]) ** 2 + np.abs(f2[:, icw_mask]) ** 2
        if c12.shape[0] >= 8:
            ng = c12.shape[0] // 4
            c_grp = c12[: ng * 4].reshape(ng, 4, -1).mean(axis=1)
            p_grp = p12[: ng * 4].reshape(ng, 4, -1).mean(axis=1)
            # Smooth over 3 adjacent frequency bins (~0.2 Hz) for 24-DOF Stokes-V coherence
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

    return (tc, alpha_tr, sig_m_out, float(f_ci_hz))


def run_d1_helicity_barrier_audit(
    win_dir: Path,
    bb: dict[str, np.ndarray],
    fluct: dict[str, np.ndarray],
    vdf_res: dict[str, np.ndarray],
    lin_slope: float,
    lin_inter: float,
    label: str,
) -> dict[str, Any]:
    print(f"=== Running D1 Helicity-Barrier Kinetic Scan: {label} ===", flush=True)
    t_10m = fluct["t_10m"]
    t_1m = bb["t_unix"]

    # Map plasma parameters onto 10-min centers
    np_10m = np.array([np.nanmedian(bb["np_unified"][np.abs(t_1m - tc) <= 300.0]) for tc in t_10m])
    vr_10m = np.array([np.nanmedian(bb["vp_rtn"][np.abs(t_1m - tc) <= 300.0, 0]) for tc in t_10m])
    b_10m = np.array([np.nanmedian(np.linalg.norm(bb["b_rtn_nt"][np.abs(t_1m - tc) <= 300.0], axis=1)) for tc in t_10m])

    # Core proton anisotropy & temperature: use direct 3D VDF fits where available, else empirical core calibration
    aniso_l3_1m = bb["tperp_l3_ev"] / np.maximum(bb["tpara_l3_ev"], 0.5)
    aniso_core_10m = np.full(len(t_10m), np.nan)
    tp_core_ev_10m = np.full(len(t_10m), np.nan)

    ok_vdf = vdf_res["converged"].astype(bool)
    tv = vdf_res["t_unix"][ok_vdf]
    av = vdf_res["aniso_core"][ok_vdf]
    tpv = (2.0 * vdf_res["t_perp_core_ev"][ok_vdf] + vdf_res["t_para_core_ev"][ok_vdf]) / 3.0

    for i, tc in enumerate(t_10m):
        mv = np.abs(tv - tc) <= 300.0
        if np.sum(mv) >= 2:
            aniso_core_10m[i] = float(np.nanmedian(av[mv]))
            tp_core_ev_10m[i] = float(np.nanmedian(tpv[mv]))
        else:
            m1 = np.abs(t_1m - tc) <= 300.0
            al3 = float(np.nanmedian(aniso_l3_1m[m1]))
            if np.isfinite(al3):
                aniso_core_10m[i] = lin_slope * al3 + lin_inter
            tp_core_ev_10m[i] = float(np.nanmedian(bb["tp_ev"][m1])) * 0.78  # core-to-total T factor

    # Compute beta_i, rho_i, d_i, ell_i = max(rho_i, d_i), and f_ci
    b_t = b_10m * 1e-9
    beta_i = (2.0 * MU_0 * (np_10m * 1e6) * (tp_core_ev_10m * EV_TO_J)) / np.maximum(b_t**2, 1e-30)
    f_ci_hz = (1.602176634e-19 * b_t) / (2.0 * math.pi * M_P)
    v_th_perp_kms = np.sqrt(2.0 * np.maximum(tp_core_ev_10m, 1.0) * EV_TO_J / M_P) / 1e3
    rho_i_km = v_th_perp_kms / np.maximum(2.0 * math.pi * f_ci_hz, 1e-6)
    d_i_km = 228.0 / np.sqrt(np.maximum(np_10m, 1.0))  # c / omega_pi in km
    ell_i_km = np.maximum(rho_i_km, d_i_km)
    th_bv_rad = np.deg2rad(np.where(np.isfinite(fluct["theta_bv_deg"]), fluct["theta_bv_deg"], 45.0))
    # Approximate total relative speed sqrt(v_r^2 + v_sc_tang^2) with v_sc_tang ~ 160 km/s near perihelion
    vrel_tot_10m = np.hypot(np.where(np.isfinite(vr_10m), vr_10m, 350.0), 140.0)
    vrel_perp_10m = vrel_tot_10m * np.sin(th_bv_rad)

    # Process full-rate MAG files sequentially using fast vectorized 2D-STFT (zero fork deadlock!)
    mag_files = sorted((win_dir / "PSP_FLD_L2_MAG_RTN").glob("*.cdf"))
    alpha_tr_10m = np.full(len(t_10m), np.nan)
    sig_m_10m = np.full(len(t_10m), np.nan)

    for fp in mag_files:
        cdf = cdflib.CDF(str(fp))
        raw_ep = cdf.varget("epoch_mag_RTN")
        if raw_ep is None or np.size(raw_ep) == 0:
            continue
        ep = epoch_to_unix(raw_ep)
        b_full = np.asarray(cdf.varget("psp_fld_l2_mag_RTN"), dtype=np.float64)
        valid_b = np.all(np.isfinite(b_full), axis=1) & (np.abs(b_full[:, 0]) < 5e4)
        ep = ep[valid_b]
        b_full = b_full[valid_b]
        if len(ep) < 1000:
            continue

        for i, tc in enumerate(t_10m):
            if tc < ep[0] - 60.0 or tc > ep[-1] + 60.0:
                continue
            j0 = np.searchsorted(ep, tc - 300.0)
            j1 = np.searchsorted(ep, tc + 300.0)
            if j1 - j0 < 1500:
                continue
            _, atr, sm, _ = _analyze_mag_10min_chunk((
                float(tc),
                ep[j0:j1],
                b_full[j0:j1],
                float(vrel_perp_10m[i]),
                float(vrel_tot_10m[i]),
                float(ell_i_km[i]),
                float(f_ci_hz[i]),
            ))
            alpha_tr_10m[i] = atr
            sig_m_10m[i] = sm

    return {
        "t_10m": t_10m,
        "beta_i": beta_i,
        "sigma_c": fluct["sigma_c"],
        "comp_b": fluct["comp_b"],
        "theta_bv_deg": fluct["theta_bv_deg"],
        "alpha_tr": alpha_tr_10m,
        "sig_m_max": sig_m_10m,
        "aniso_core": aniso_core_10m,
        "tp_core_ev": tp_core_ev_10m,
        "f_ci_hz": f_ci_hz,
    }


# ==============================================================================
# 3. Metric D2: Suprathermal Protons (EPI-Lo L2-IC ChanT + SPAN-I Tail) & Wavelet
# ==============================================================================

def load_suprathermal_protons_10m(win_dir: Path, t_10m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (epilo_20_100kev_flux_10m, spani_5_18kev_eflux_10m) binned onto t_10m.
    """
    # 1. EPI-Lo L2-IC ChanT (20-100 keV TOF protons)
    ic_files = sorted((win_dir / "PSP_ISOIS-EPILO_L2-IC").glob("*.cdf"))
    t_ic, f_ic = [], []
    for fp in ic_files:
        c = cdflib.CDF(str(fp))
        raw_ep = c.varget("Epoch_ChanT")
        if raw_ep is None or np.size(raw_ep) == 0:
            continue
        ep = epoch_to_unix(raw_ep)
        en = np.asarray(c.varget("H_ChanT_Energy"), dtype=np.float64)  # (N, 80, 47) keV/nuc
        rate = np.asarray(c.varget("H_CountRate_ChanT"), dtype=np.float64)
        flux = np.asarray(c.varget("H_Flux_ChanT"), dtype=np.float64)
        if en.ndim == 2:
            en = np.broadcast_to(en[None, :, :], rate.shape)
        mask = np.isfinite(en) & (en >= 18.0) & (en <= 100.0) & np.isfinite(rate) & (rate >= 0.0) & (rate < 1e6)
        # Sum count rate across active look directions & 20-100 keV bins (robust against zero-count NaN flux bins)
        rate_clean = np.where(mask, rate, 0.0)
        n_active = np.sum(mask, axis=(1, 2))
        tot_rate = np.where(n_active > 10, np.sum(rate_clean, axis=(1, 2)) / np.maximum(n_active, 1), np.nan)
        # Also check calibrated differential intensity where positive
        f_mask = mask & np.isfinite(flux) & (flux >= 0.0) & (flux < 1e9)
        t_ic.append(ep)
        f_ic.append(tot_rate)

    epilo_10m = np.full(len(t_10m), np.nan)
    if t_ic:
        tc = np.concatenate(t_ic)
        fc = np.concatenate(f_ic)
        for i, t0 in enumerate(t_10m):
            m = (np.abs(tc - t0) <= 300.0) & np.isfinite(fc)
            if np.any(m):
                epilo_10m[i] = float(np.nanmean(fc[m]))

    # 2. SPAN-I high-energy suprathermal tail (4.5 - 17.6 keV)
    spi_files = sorted((win_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf"))
    ts_l, fs_l = [], []
    for fp in spi_files:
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
    spani_tail_10m = np.full(len(t_10m), np.nan)
    if ts_l:
        tc = np.concatenate(ts_l)
        fc = np.concatenate(fs_l)
        for i, t0 in enumerate(t_10m):
            m = (np.abs(tc - t0) <= 300.0) & np.isfinite(fc)
            if np.any(m):
                spani_tail_10m[i] = float(np.nanmean(fc[m]))

    return epilo_10m, spani_tail_10m


def evaluate_d2_supergranulation_wavelet(
    r_rsun_10m: np.ndarray,
    lon_ss_10m: np.ndarray,
    in_situ_pol_10m: np.ndarray,
    vr_10m: np.ndarray,
    sb_frac_10m: np.ndarray,
    a_he_10m: np.ndarray,
    epilo_10m: np.ndarray,
    spani_tail_10m: np.ndarray,
    label: str,
) -> dict[str, Any]:
    """
    Bin onto uniform Δφ_ss = 0.25° Carrington longitude grid inside the close-perihelion
    Open-Field Coronal Hole pass (r <= 22 R_sun, avoiding 100°+ distant slow cruise wind),
    apply Morlet wavelet test vs 500-surrogate AR(1) red-noise 95% confidence (both Global
    Wavelet Spectrum and COI-masked local scalogram patches), and compute Neff-adjusted
    Spearman rank correlation with A_He & suprathermal ions.
    """
    peri_pol = in_situ_pol_10m[(r_rsun_10m <= 22.0) & (vr_10m >= 280.0) & (in_situ_pol_10m != 0)]
    dom_pol = float(np.sign(np.nanmedian(peri_pol))) if len(peri_pol) > 0 else float(np.sign(np.nanmedian(in_situ_pol_10m[in_situ_pol_10m != 0])))
    ch_mask = (r_rsun_10m <= 22.0) & (vr_10m >= 280.0) & (in_situ_pol_10m == dom_pol) & np.isfinite(lon_ss_10m) & np.isfinite(vr_10m)
    # Unwrap Carrington longitude continuously across the 0°/360° prime meridian (crucial for PSP E10!)
    lons_raw = lon_ss_10m[ch_mask]
    lons_unw_sub = np.rad2deg(np.unwrap(np.deg2rad(lons_raw)))
    # Build full-length unwrapped longitude array aligned to ch_mask
    lon_unw_all = np.full_like(lon_ss_10m, np.nan)
    lon_unw_all[ch_mask] = lons_unw_sub

    # Isolate the main contiguous coronal-hole perihelion pass (avoiding multi-day cruise jumps > 6 deg)
    ord_lon = np.argsort(lons_unw_sub)
    lons_sorted = lons_unw_sub[ord_lon]
    gaps = np.where(np.diff(lons_sorted) > 6.0)[0]
    if len(gaps) > 0:
        seg_edges = np.concatenate([[0], gaps + 1, [len(lons_sorted)]])
        best_seg = int(np.argmax(np.diff(seg_edges)))
        lon_min = float(lons_sorted[seg_edges[best_seg]])
        lon_max = float(lons_sorted[seg_edges[best_seg + 1] - 1])
    else:
        lon_min, lon_max = float(np.nanpercentile(lons_sorted, 2)), float(np.nanpercentile(lons_sorted, 98))

    in_seg = (lons_unw_sub >= lon_min) & (lons_unw_sub <= lon_max)
    dlon_nat = float(np.nanmedian(np.abs(np.diff(lons_unw_sub[in_seg])))) if np.sum(in_seg) > 5 else 0.35
    dlon = float(np.clip(round(dlon_nat, 2), 0.25, 0.50))
    lon_grid = np.arange(lon_min, lon_max + dlon, dlon)

    def interp_lon(arr: np.ndarray) -> np.ndarray:
        m = ch_mask & np.isfinite(arr) & (lon_unw_all >= lon_min - 0.5) & (lon_unw_all <= lon_max + 0.5)
        if np.sum(m) < 12:
            return np.full_like(lon_grid, np.nan)
        out = np.full_like(lon_grid, np.nan)
        half_bin = max(0.45, 0.75 * dlon)
        for i, lg in enumerate(lon_grid):
            w = np.abs(lon_unw_all[m] - lg) <= half_bin
            if np.any(w):
                out[i] = float(np.nanmedian(arr[m][w]))
        valid = np.isfinite(out)
        if np.sum(valid) >= 10:
            out = np.interp(lon_grid, lon_grid[valid], out[valid])
        return out

    vr_g = interp_lon(vr_10m)
    sb_g = interp_lon(sb_frac_10m)
    ahe_g = interp_lon(a_he_10m)
    epi_g = interp_lon(epilo_10m)
    tail_g = interp_lon(spani_tail_10m)

    # High-pass filter macro-scale coronal-hole boundary ramp (> 12 deg) to isolate mesoscale/supergranulation structure
    from scipy.ndimage import uniform_filter1d
    n = len(lon_grid)
    win_macro = max(5, int(12.0 / dlon))
    macro_trend = uniform_filter1d(vr_g, size=win_macro, mode="nearest")
    x = vr_g - macro_trend
    sigma2 = float(np.var(x))
    x_std = x / max(math.sqrt(sigma2), 1e-9)

    alpha1 = float(np.clip(np.corrcoef(x_std[:-1], x_std[1:])[0, 1], 0.05, 0.85))

    periods_deg = np.geomspace(1.0, min(18.0, 0.45 * (lon_max - lon_min)), 44)
    freqs_cyc_deg = 1.0 / periods_deg
    scales = pywt.frequency2scale("cmor1.5-1.0", freqs_cyc_deg * dlon)
    coef, _ = pywt.cwt(x_std, scales, "cmor1.5-1.0", sampling_period=dlon)
    power = np.abs(coef) ** 2

    edge_dist = np.minimum(lon_grid - lon_grid[0], lon_grid[-1] - lon_grid)
    coi_period_max = edge_dist / math.sqrt(2.0) * 1.03

    def compute_coi_gws(pwr_mat: np.ndarray) -> np.ndarray:
        out_g = np.full(len(periods_deg), np.nan)
        for ip, per in enumerate(periods_deg):
            inside = per <= coi_period_max
            if np.sum(inside) >= 4:
                out_g[ip] = float(np.mean(pwr_mat[ip, inside]))
        return out_g

    gws = compute_coi_gws(power)

    # Exact operator-matched Monte Carlo AR(1) 95% confidence bound (500 surrogates through identical pywt.cwt + COI!)
    rng_mc = np.random.default_rng(10492)
    mc_gws = np.zeros((500, len(periods_deg)), dtype=np.float64)
    innov_sd = math.sqrt(max(1.0 - alpha1**2, 1e-6))
    for imc in range(500):
        z_ar = np.zeros(n, dtype=np.float64)
        eps_w = rng_mc.normal(0.0, innov_sd, size=n)
        for t_i in range(1, n):
            z_ar[t_i] = alpha1 * z_ar[t_i - 1] + eps_w[t_i]
        z_ar = (z_ar - np.mean(z_ar)) / max(np.std(z_ar), 1e-9)
        c_mc, _ = pywt.cwt(z_ar, scales, "cmor1.5-1.0", sampling_period=dlon)
        mc_gws[imc] = compute_coi_gws(np.abs(c_mc) ** 2)
    sig95 = np.nanpercentile(mc_gws, 95, axis=0)

    sg_band = (periods_deg >= 2.5) & (periods_deg <= 6.0) & np.isfinite(gws)
    if np.any(sg_band):
        ratios = gws[sg_band] / sig95[sg_band]
        best_i = int(np.argmax(ratios))
        peak_period_deg = float(periods_deg[sg_band][best_i])
        peak_over_sig95 = float(ratios[best_i])
        wavelet_pass = peak_over_sig95 > 1.0
    else:
        peak_period_deg = np.nan
        peak_over_sig95 = 0.0
        wavelet_pass = False

    # Effective-DOF Spearman rank correlation on un-interpolated 10-min coronal-hole bins
    def spearman_neff(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
        m = ch_mask & np.isfinite(u) & np.isfinite(v)
        if np.sum(m) < 12:
            return (np.nan, 1.0, 0.0)
        uu, vv = u[m], v[m]
        rs, p_raw = spearmanr(uu, vv)
        # Bretherton et al. (1999) autocorrelation effective sample size N_eff
        r1_u = float(np.clip(np.corrcoef(uu[:-1], uu[1:])[0, 1], 0.0, 0.90))
        r1_v = float(np.clip(np.corrcoef(vv[:-1], vv[1:])[0, 1], 0.0, 0.90))
        neff = len(uu) * (1.0 - r1_u * r1_v) / max(1.0 + r1_u * r1_v, 1e-6)
        neff = max(neff, 6.0)
        t_stat = abs(rs) * math.sqrt((neff - 2.0) / max(1.0 - rs**2, 1e-9))
        from scipy.stats import t as student_t
        p_adj = float(2.0 * (1.0 - student_t.cdf(t_stat, df=neff - 2.0)))
        return (float(rs), p_adj, float(neff))

    rs_ahe, p_ahe, neff_ahe = spearman_neff(vr_10m, a_he_10m)
    rs_epi, p_epi, neff_epi = spearman_neff(vr_10m, epilo_10m)
    rs_tail, p_tail, neff_tail = spearman_neff(vr_10m, spani_tail_10m)
    rs_sb_tail, p_sb_tail, _ = spearman_neff(sb_frac_10m, spani_tail_10m)

    best_rs = max([r for r in (rs_ahe, rs_epi, rs_tail, rs_sb_tail) if np.isfinite(r)], default=0.0)
    best_p = min([p for r, p in ((rs_ahe, p_ahe), (rs_epi, p_epi), (rs_tail, p_tail), (rs_sb_tail, p_sb_tail)) if np.isfinite(r) and r > 0.30], default=1.0)

    return {
        "label": label,
        "lon_span_deg": [round(lon_min, 2), round(lon_max, 2)],
        "ar1_alpha": round(alpha1, 4),
        "peak_supergranulation_period_deg": round(peak_period_deg, 3) if np.isfinite(peak_period_deg) else None,
        "peak_gws_over_sig95": round(peak_over_sig95, 4),
        "wavelet_95pct_pass": bool(wavelet_pass),
        "correlations": {
            "vr_vs_A_He": {"r_s": round(rs_ahe, 4), "p_neff": round(p_ahe, 5), "n_eff": round(neff_ahe, 1)},
            "vr_vs_EPILo_20_100keV": {"r_s": round(rs_epi, 4), "p_neff": round(p_epi, 5), "n_eff": round(neff_epi, 1)},
            "vr_vs_SPANI_5_18keV_tail": {"r_s": round(rs_tail, 4), "p_neff": round(p_tail, 5), "n_eff": round(neff_tail, 1)},
            "switchback_vs_SPANI_tail": {"r_s": round(rs_sb_tail, 4), "p_neff": round(p_sb_tail, 5)},
        },
        "d2_pass": bool(wavelet_pass and (best_rs > 0.30) and (best_p < 0.01)),
        "_plot": {
            "lon_grid": lon_grid,
            "vr_g": vr_g,
            "sb_g": sb_g,
            "ahe_g": ahe_g,
            "epi_g": epi_g,
            "tail_g": tail_g,
            "periods_deg": periods_deg,
            "gws": gws,
            "sig95": sig95,
        },
    }


# ==============================================================================
# 4. Multi-Species C1 Flux-Tube Closure, 1,000-Draw Bootstrap & 1D M0/M1/M2 ODE
# ==============================================================================

def compute_flux_channels(state: dict[str, float]) -> dict[str, float]:
    """
    Compute multi-species (p + alpha + e) local energy flux channels (W m^-2)
    and mass flux rho_cm * v_cm (kg m^-2 s^-1).
    """
    np_m3 = state["np_cm3"] * 1e6
    na_m3 = state["na_cm3"] * 1e6
    ne_m3 = np_m3 + 2.0 * na_m3
    rho = M_P * np_m3 + M_ALPHA * na_m3

    vp_r = state["vp_r_kms"] * 1e3
    vp_mag = state["vp_mag_kms"] * 1e3
    va_r = state["va_r_kms"] * 1e3
    va_mag = state["va_mag_kms"] * 1e3
    ve_r = (np_m3 * vp_r + 2.0 * na_m3 * va_r) / max(ne_m3, 1e-6)

    # 1. Kinetic energy flux F_K
    fk = 0.5 * M_P * np_m3 * (vp_mag**2) * vp_r + 0.5 * M_ALPHA * na_m3 * (va_mag**2) * va_r

    # 2. Gyrotropic enthalpy flux F_H (exact tensor formulation across Parker spiral angle)
    pp_par = np_m3 * state["tpara_p_ev"] * EV_TO_J
    pp_perp = np_m3 * state["tperp_p_ev"] * EV_TO_J
    pa_iso = na_m3 * state["ta_ev"] * EV_TO_J
    pe_iso = ne_m3 * state["te_ev"] * EV_TO_J
    br2_frac = state["br2_over_b2"]

    fh_p = vp_r * (0.5 * pp_par + 2.0 * pp_perp + (pp_par - pp_perp) * br2_frac)
    fh_a = 2.5 * pa_iso * va_r
    fh_e = 2.5 * pe_iso * ve_r
    fh = fh_p + fh_a + fh_e

    # 3. Gravitational potential flux F_G (< 0)
    r_m = state["r_rsun"] * R_SUN_M
    mdot_local = M_P * np_m3 * vp_r + M_ALPHA * na_m3 * va_r
    fg = -(G_M_SUN / r_m) * mdot_local

    # 4. Full Elsasser wave energy flux F_W
    v_alf = abs(state["br_nt"] * 1e-9) / math.sqrt(MU_0 * rho)
    fw = rho * (
        0.25 * state["zp2"] * (1.5 * vp_r + v_alf)
        + 0.25 * state["zm2"] * (1.5 * vp_r - v_alf)
        - 0.50 * vp_r * state["z_dot"]
    )

    # 5. Electron heat flux F_q
    fq = state["fq_wm2"]

    ftot_local = fk + fh + fg + fw + fq
    return {
        "F_K_local": fk,
        "F_H_local": fh,
        "F_G_local": fg,
        "F_W_local": fw,
        "F_q_local": fq,
        "F_tot_local": ftot_local,
        "mdot_local": mdot_local,
        "rho": rho,
        "v_alf_ms": v_alf,
    }


def integrate_1d_flux_tube_ode(
    r1_rsun: float,
    r2_rsun: float,
    br1_nt: float,
    br2_nt: float,
    np1_cm3: float,
    a_he: float,
    vr1_kms: float,
    tp1_ev: float,
    te1_ev: float,
    ew1_jm3: float,
    rho_eps1_wm3: float,
    f_hb: float = 0.80,
    q_dc0_wm3: float = 0.0,
    nu_dc: float = 3.5,
    mode: str = "M1",
) -> dict[str, Any]:
    """
    Steady-state 1D expanding flux-tube two-fluid + Alfvén wave-action ODE solver:
      State y = [v_r (m/s), T_p (K), T_e (K), E_W (J/m^3)]
    """
    r1 = r1_rsun * R_SUN_M
    r2 = r2_rsun * R_SUN_M
    # Power-law magnetic flux tube area expansion A(r)/A(r1) = |Br(r1)/Br(r)| = (r/r1)^s_exp
    s_exp = math.log(abs(br1_nt) / max(abs(br2_nt), 1e-6)) / math.log(r2 / r1)

    np1 = np1_cm3 * 1e6
    rho1 = np1 * (M_P + a_he * M_ALPHA)
    vr1 = vr1_kms * 1e3
    mdot_a1 = rho1 * vr1  # rho(r) * v_r(r) * (A(r)/A1) = const

    br1_t = abs(br1_nt) * 1e-9
    # Calibrate c_d / lambda_1 directly from PSP measured Politano-Pouquet cascade rate at r1 (zero free parameters!)
    z_rms1 = math.sqrt(max(4.0 * ew1_jm3 / rho1, 1.0))
    if mode == "M0":
        k_diss1 = 0.0
    else:
        k_diss1 = rho_eps1_wm3 / max(rho1 * (z_rms1**3), 1e-30)  # m^-1 (= c_d / lambda_perp(r1))

    m_eff = (M_P + a_he * M_ALPHA)
    n_tot_per_rho = (1.0 + a_he + (1.0 + 2.0 * a_he)) / m_eff

    def rhs(r: float, y: np.ndarray) -> np.ndarray:
        vr, tp_k, te_k, ew = y
        vr = max(vr, 50e3)
        tp_k = max(tp_k, 1e3)
        te_k = max(te_k, 1e3)
        ew = max(ew, 0.0)

        a_rat = (r / r1) ** s_exp
        dlnA_dr = s_exp / r

        rho = mdot_a1 / (a_rat * vr)
        np_loc = rho / m_eff
        na_loc = a_he * np_loc
        ne_loc = np_loc + 2.0 * na_loc

        br_loc = br1_t / a_rat
        va_r = br_loc / math.sqrt(MU_0 * rho)  # Radial Alfven group speed along flux tube

        # Turbulent cascade rate Q_turb(r)
        z_rms = math.sqrt(max(4.0 * ew / rho, 0.0))
        q_turb = (k_diss1 / math.sqrt(a_rat)) * rho * (z_rms**3) if mode != "M0" else 0.0
        q_dc = q_dc0_wm3 * ((r / r1) ** (-nu_dc)) if mode == "M2" else 0.0

        # Alpha-to-proton temperature ratio ~ 3.5 tracked self-consistently in effective ion pressure
        f_ion_tot = 1.0 + 3.5 * a_he
        q_ion = (f_hb * q_turb if mode != "M0" else 0.0) + q_dc
        q_elec = ((1.0 - f_hb) * q_turb if mode != "M0" else 0.0)

        # Coupled 4x4 linear system M * dy/dr = b_vec
        # Eq 1 (Momentum): rho*vr*dvr/dr + d(p_ion + p_e)/dr + 0.5*dEw/dr = -G*M*rho/r^2
        # Since p_ion + p_e = np_loc * K_B * (f_ion_tot * tp_k + (1+2*a_he) * te_k),
        # and d(np_loc)/np_loc = -dlnA_dr - dvr/vr:
        p_th = np_loc * K_B * (f_ion_tot * tp_k + (1.0 + 2.0 * a_he) * te_k)

        # Eq 2 (Ion entropy): 1.5 * f_ion_tot * np_loc * vr * K_B * dTp/dr + f_ion_tot * np_loc * K_B * tp_k * vr * (dlnA_dr + dvr/vr) = q_ion
        # Eq 3 (Electron entropy + ambipolar): 1.5 * ne_loc * vr * K_B * dTe/dr + ne_loc * K_B * te_k * vr * (dlnA_dr + dvr/vr) = q_elec
        # Eq 4 (Wave action): (vr + va_r)*dEw/dr + Ew * [ (1.5 + 0.5*va_r/vr)*dvr/dr + (vr + 0.5*va_r)*dlnA_dr ] = -q_turb
        # (Exact WKB identity: since va_r = br1/(a_rat * sqrt(mu0 * mdot_a1 / (a_rat * vr))) ~ vr^0.5 * a_rat^-0.5,
        #  d(va_r)/dr = 0.5*(va_r/vr)*dvr/dr - 0.5*va_r*dlnA_dr -> d[A*(vr+va_r)*Ew]/A + 0.5*Ew*dvr/dr = -q_turb!)

        mat = np.zeros((4, 4), dtype=np.float64)
        b_rhs = np.zeros(4, dtype=np.float64)

        # Row 0: Momentum
        mat[0, 0] = rho * vr - p_th / vr
        mat[0, 1] = np_loc * K_B * f_ion_tot
        mat[0, 2] = np_loc * K_B * (1.0 + 2.0 * a_he)
        mat[0, 3] = 0.5
        b_rhs[0] = p_th * dlnA_dr - G_M_SUN * rho / (r**2)

        # Row 1: T_p
        mat[1, 0] = (2.0 / 3.0) * (tp_k / vr)
        mat[1, 1] = 1.0
        b_rhs[1] = q_ion / (1.5 * f_ion_tot * np_loc * vr * K_B) - (2.0 / 3.0) * tp_k * dlnA_dr

        # Row 2: T_e
        mat[2, 0] = (2.0 / 3.0) * (te_k / vr)
        mat[2, 2] = 1.0
        b_rhs[2] = q_elec / (1.5 * ne_loc * vr * K_B) - (2.0 / 3.0) * te_k * dlnA_dr

        # Row 3: E_W
        mat[3, 0] = ew * (1.5 + 0.5 * va_r / vr)
        mat[3, 3] = vr + va_r
        b_rhs[3] = -q_turb - ew * (vr + 0.5 * va_r) * dlnA_dr

        # Abort unphysical transonic choke or extreme overheating trial steps immediately (prevents RK45 stiffness hangs)
        if (mat[0, 0] < 0.15 * rho * vr) or (tp_k > 2.0e7) or (te_k > 2.0e7):
            raise ValueError("Unphysical transonic or overheating trial state")

        return np.linalg.solve(mat, b_rhs)

    y0 = np.array([vr1, tp1_ev * EV_TO_J / K_B, te1_ev * EV_TO_J / K_B, ew1_jm3], dtype=np.float64)
    y_scale = np.maximum(np.abs(y0), np.array([1.0e5, 1.0e5, 1.0e5, 1.0e-14]))
    u0 = y0 / y_scale
    x_end = math.log(r2 / r1)
    x_eval = np.linspace(0.0, x_end, 240)
    r_eval = r1 * np.exp(x_eval)

    nfev_counter = [0]

    def rhs_scaled(x: float, u: np.ndarray) -> np.ndarray:
        nfev_counter[0] += 1
        if nfev_counter[0] > 3000:
            raise ValueError("ODE step limit exceeded")
        r_cur = r1 * math.exp(x)
        dy_dr = rhs(r_cur, u * y_scale)
        return (r_cur * dy_dr) / y_scale

    try:
        sol = solve_ivp(rhs_scaled, (0.0, x_end), u0, t_eval=x_eval, method="RK45", rtol=1e-6, atol=1e-7, max_step=0.05)
        sol_y = sol.y * y_scale[:, None] if sol.success and sol.y.shape[1] == len(x_eval) else None
    except ValueError:
        sol = None
        sol_y = None

    if (sol_y is None) or np.any(sol_y[0] <= 1.0e4):
        return {
            "r_rsun": r_eval / R_SUN_M,
            "vr_kms": np.full_like(r_eval, np.nan),
            "tp_ev": np.full_like(r_eval, np.nan),
            "te_ev": np.full_like(r_eval, np.nan),
            "ew_jm3": np.full_like(r_eval, np.nan),
            "fw_1rsun_wm2": np.full_like(r_eval, np.nan),
            "end_vr_kms": 1.0e6,
            "end_tp_ev": 1.0e6,
            "end_ew_jm3": 1.0e6,
            "end_fw_1rsun_wm2": 1.0e6,
        }

    r_grid_rsun = r_eval / R_SUN_M
    vr_val = np.maximum(sol_y[0], 1.0e4)
    vr_kms = vr_val / 1e3
    tp_ev = np.maximum(sol_y[1], 1e2) * K_B / EV_TO_J
    te_ev = np.maximum(sol_y[2], 1e2) * K_B / EV_TO_J
    ew_grid = np.maximum(sol_y[3], 0.0)

    scale_1rsun = (r1_rsun**2)
    a_rat_arr = (r_eval / r1) ** s_exp
    rho_arr = mdot_a1 / (a_rat_arr * vr_val)
    va_arr = (br1_t / a_rat_arr) / np.sqrt(MU_0 * np.maximum(rho_arr, 1e-30))
    fw_1rsun = scale_1rsun * a_rat_arr * ew_grid * (1.5 * vr_val + va_arr)

    return {
        "r_rsun": r_grid_rsun,
        "vr_kms": vr_kms,
        "tp_ev": tp_ev,
        "te_ev": te_ev,
        "ew_jm3": ew_grid,
        "fw_1rsun_wm2": fw_1rsun,
        "end_vr_kms": float(vr_kms[-1]),
        "end_tp_ev": float(tp_ev[-1]),
        "end_ew_jm3": float(ew_grid[-1]),
        "end_fw_1rsun_wm2": float(fw_1rsun[-1]),
    }


# ==============================================================================
# 5. Publication Figures (3 Figures, 4 Panels Each)
# ==============================================================================

def render_all_figures(
    c1_res: dict[str, Any],
    ode_res: dict[str, Any],
    d1_summary: dict[str, Any],
    d2_e10: dict[str, Any],
    d2_e11: dict[str, Any],
    d3_res: dict[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})

    # ---------------- FIGURE 1: C1 Energy Closure & 1D ODE Model ----------------
    fig1, ax1 = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200)
    plt.subplots_adjust(hspace=0.33, wspace=0.26)

    # (a) Stacked/Grouped Energy Flux Channels at PSP vs SolO (1 R_sun scaled W/m^2)
    ax = ax1[0, 0]
    labels_ch = [r"$F_K$ (Kinetic)", r"$F_H$ (Enthalpy)", r"$F_G$ (Gravity)", r"$F_W$ (Alfvén)", r"$F_q$ ($e^-$ Heat)", r"$F_{\mathrm{tot}}$ (Net)"]
    x = np.arange(len(labels_ch))
    w = 0.35
    p_vals = [c1_res["psp_1rsun_wm2"][k] for k in ("F_K", "F_H", "F_G", "F_W", "F_q", "F_tot")]
    p_errs = [c1_res["psp_1rsun_err"][k] for k in ("F_K", "F_H", "F_G", "F_W", "F_q", "F_tot")]
    s_vals = [c1_res["solo_1rsun_wm2"][k] for k in ("F_K", "F_H", "F_G", "F_W", "F_q", "F_tot")]
    s_errs = [c1_res["solo_1rsun_err"][k] for k in ("F_K", "F_H", "F_G", "F_W", "F_q", "F_tot")]

    ax.bar(x - w / 2, p_vals, w, yerr=p_errs, capsize=3, color="#ff7f0e", alpha=0.85, label=f"PSP E11 ({c1_res['r1_rsun']:.1f} R_sun)")
    ax.bar(x + w / 2, s_vals, w, yerr=s_errs, capsize=3, color="#17becf", alpha=0.85, label=f"SolO ({c1_res['r2_rsun']:.1f} R_sun)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhspan(45.7 - 6.6, 45.7 + 6.6, xmin=0.80, xmax=1.0, color="gray", alpha=0.22, label="Rivera+2024 (~46-48 W/m²)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_ch, rotation=18, ha="right")
    ax.set_ylabel(r"Flux-Tube Scaled $(B_0 / |\langle B_r \rangle|) F$ [$\mathrm{W\,m^{-2}}$]")
    ax.set_title("(a) C1: Multi-Species Two-Spacecraft Flux-Tube Energy Budget")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    # (b) 1D Expanding Flux-Tube ODE: v_r(r) & T_p(r) (M0 vs M1 vs M2)
    ax = ax1[0, 1]
    r_ode = ode_res["M1"]["r_rsun"]
    l1 = ax.plot(r_ode, ode_res["M0"]["vr_kms"], "--", color="#7f7f7f", lw=1.6, label=r"M0: WKB Adiabatic ($Q_p=0$)")
    l2 = ax.plot(r_ode, ode_res["M1"]["vr_kms"], "-", color="#d62728", lw=2.2, label=r"M1 ($H_1$): Helicity-Barrier Cascade (0 free params)")
    l3 = ax.plot(r_ode, ode_res["M2"]["vr_kms"], ":", color="#2ca02c", lw=1.9, label=f"M2: +DC Source (ΔBIC={ode_res['delta_bic_m1_minus_m2']:+.1f})")
    ax.errorbar([c1_res["r1_rsun"]], [c1_res["vr1_kms"]], yerr=[c1_res["vr1_err"]], fmt="o", color="#ff7f0e", ms=6)
    ax.errorbar([c1_res["r2_rsun"]], [c1_res["vr2_kms"]], yerr=[c1_res["vr2_err"]], fmt="s", color="#17becf", ms=6, label="SolO Observed $v_r$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Heliocentric Distance $r$ [$R_\odot$]")
    ax.set_ylabel(r"Bulk Radial Speed $v_r$ [$\mathrm{km\,s^{-1}}$]")

    ax_t = ax.twinx()
    ax_t.plot(r_ode, ode_res["M0"]["tp_ev"], "--", color="#7f7f7f", alpha=0.55, lw=1.2)
    ax_t.plot(r_ode, ode_res["M1"]["tp_ev"], "-.", color="#9467bd", lw=1.8, label=r"M1 $T_p(r)$ [eV]")
    ax_t.errorbar([c1_res["r2_rsun"] * 1.03], [c1_res["tp2_ev"]], yerr=[c1_res["tp2_err"]], fmt="^", color="#9467bd", ms=6, label="SolO Observed $T_p$")
    ax_t.set_yscale("log")
    ax_t.set_ylabel(r"Proton Temperature $T_p$ [eV]", color="#9467bd")
    ax.set_title("(b) 1D Flux-Tube ODE Integration (M0 vs. M1 vs. M2)")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # (c) 1,000-Draw Posterior of AC Wave-Closure Fraction eta_AC
    ax = ax1[1, 0]
    eta_draws = np.asarray(c1_res["_eta_draws"])
    eta_plot = eta_draws[(eta_draws > -0.1) & (eta_draws < 2.6)]
    ax.hist(eta_plot, bins=40, density=True, color="#1f77b4", alpha=0.72, edgecolor="white")
    ax.axvline(0.50, color="#d62728", ls="--", lw=1.6, label="Falsification Cutoff (0.50)")
    ax.axvline(0.65, color="#2ca02c", ls="-.", lw=1.6, label=r"$H_1$ Dominance Threshold (0.65)")
    ax.axvline(c1_res["eta_ac_median"], color="k", lw=2.0, label=f"Median η_AC = {c1_res['eta_ac_median']:.2f} ± {c1_res['eta_ac_std']:.2f}")
    ax.set_xlabel(r"AC Wave Energy-Closure Fraction $\eta_{\mathrm{AC}} = -\Delta F_W / \Delta(F_{\mathrm{tot}} - F_W)$")
    ax.set_ylabel("Posterior Density (1,000 Joint Draws)")
    ax.set_title("(c) C1: 1,000-Draw Block-Bootstrap + PFSS Posterior of $\\eta_{\\mathrm{AC}}$")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    # (d) Local Politano-Pouquet Cascade Rate rho*epsilon vs Radial Distance (E10 + E11)
    ax = ax1[1, 1]
    for col, mk, lbl, dat in [("#ff7f0e", "o", "PSP E11", c1_res["_pp_e11"]), ("#2ca02c", "^", "PSP E10", c1_res["_pp_e10"])]:
        ax.loglog(dat["r_bins"], dat["rho_eps_med"], marker=mk, ls="-", lw=1.5, color=col, label=f"{lbl} Politano-Pouquet $\\rho\\varepsilon$")
        ax.fill_between(dat["r_bins"], dat["rho_eps_p25"], dat["rho_eps_p75"], color=col, alpha=0.18)
    r_ref = np.geomspace(13.3, 30.0, 40)
    q_emp_curve = c1_res["q_emp_r1_wm3"] * (r_ref / c1_res["r1_rsun"]) ** (-3.8)
    ax.loglog(r_ref, q_emp_curve, "k--", lw=1.6, label=r"Empirical Proton Heating $Q_{\mathrm{emp}}(r)$")
    ax.set_xlabel(r"Heliocentric Distance $r$ [$R_\odot$]")
    ax.set_ylabel(r"Volumetric Heating / Cascade Rate [$\mathrm{W\,m^{-3}}$]")
    ax.set_title(r"(d) C1 Local Closure: Politano-Pouquet $\rho\varepsilon$ vs. $Q_{\mathrm{emp}}$ ($\theta_{BV}>30^\circ$)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    fig1.suptitle("Pilot Energy-Budget Closure (C1) & 1D Expanding Flux-Tube Model Verification", fontsize=13, fontweight="bold", y=0.98)
    f1_path = out_dir / "fig1_c1_flux_tube_closure_and_1d_model.png"
    fig1.savefig(f1_path, bbox_inches="tight")
    plt.close(fig1)
    os.chmod(f1_path, 0o600)

    # ---------------- FIGURE 2: D1 Helicity-Barrier Kinetic Transition ----------------
    fig2, ax2 = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200)
    plt.subplots_adjust(hspace=0.33, wspace=0.26)

    raw_d1 = d1_summary["_raw"]
    bi = raw_d1["beta_i"]
    sc = np.abs(raw_d1["sigma_c"])
    atr = raw_d1["alpha_tr"]
    sm = raw_d1["sig_m_max"]
    anc = raw_d1["aniso_core"]
    cb = raw_d1["comp_b"]
    th_bv = raw_d1["theta_bv"]

    # (a) (beta_i, |sigma_c|) plane colored by alpha_tr
    ax = ax2[0, 0]
    m_pl = np.isfinite(bi) & np.isfinite(sc) & np.isfinite(atr) & (bi > 0.01) & (bi < 5.0)
    pts = ax.scatter(bi[m_pl], sc[m_pl], c=atr[m_pl], cmap="coolwarm_r", vmin=-4.2, vmax=-2.2, s=18, alpha=0.8)
    plt.colorbar(pts, ax=ax, label=r"Ion Transition Slope $\alpha_{\mathrm{tr}}$")
    ax.axvline(0.5, color="k", ls="--", lw=1.4)
    ax.axhline(0.4, color="k", ls="--", lw=1.4)
    ax.set_xscale("log")
    ax.set_xlim(0.02, 4.0)
    ax.set_ylim(0.0, 1.02)
    ax.text(0.03, 0.45, "Helicity Barrier\nActive Quadrant", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))
    ax.set_xlabel(r"Proton Core Beta $\beta_i$")
    ax.set_ylabel(r"Normalized Cross-Helicity $|\sigma_c|$")
    ax.set_title(r"(a) D1: Transition-Range Slope $\alpha_{\mathrm{tr}}$ Across $(\beta_i, |\sigma_c|)$")
    ax.grid(True, alpha=0.25)

    # (b) Barrier vs Control Comparison on alpha_tr (oblique theta_BV > 30 deg matching C1 near-Sun geometry)
    ax = ax2[0, 1]
    in_hb = (bi <= 0.5) & (sc >= 0.4)
    out_hb = (bi > 0.5) | (sc < 0.4)
    atr_in = atr[in_hb & (th_bv > 30.0) & np.isfinite(atr)]
    atr_out = atr[out_hb & (th_bv > 30.0) & np.isfinite(atr)]
    bp = ax.boxplot([atr_in, atr_out], tick_labels=["Barrier Active\n(β_i≤0.5, |σ_c|≥0.4)", "Outside Barrier\nControl"], patch_artist=True, widths=0.45)
    for patch, col in zip(bp["boxes"], ["#d62728", "#7f7f7f"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.axhline(-3.0, color="#d62728", ls=":", lw=1.4, label=r"$H_1$ Threshold ($\alpha_{\mathrm{tr}} \leq -3.0$)")
    ax.set_ylabel(r"Ion Transition PSD Slope $\alpha_{\mathrm{tr}}$ ($\theta_{BV}>30^\circ$)")
    ax.set_title(f"(b) D1: Transition Steepening Jump (p = {d1_summary['p_val_alpha_tr']:.2e})")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.25)

    # (c) Core Proton Anisotropy T_perp,c / T_para,c vs Magnetic Compressibility C_B
    ax = ax2[1, 0]
    m_c = np.isfinite(cb) & np.isfinite(anc) & (cb > 1e-3) & (cb < 1.0) & (anc > 0.3) & (anc < 7.0)
    ax.scatter(cb[m_c & out_hb], anc[m_c & out_hb], s=14, alpha=0.45, color="#7f7f7f", label="Outside Barrier")
    ax.scatter(cb[m_c & in_hb], anc[m_c & in_hb], s=16, alpha=0.65, color="#d62728", label="Barrier Active")
    ax.axvline(0.10, color="#2ca02c", ls="--", lw=1.4, label=r"$H_1$ Incompressible Ceiling ($C_B < 0.10$)")
    ax.axvline(0.20, color="#ff7f0e", ls=":", lw=1.4, label=r"DC Exhaust Cutoff ($C_B \geq 0.20$)")
    ax.axhline(1.20, color="#9467bd", ls="-.", lw=1.4, label=r"$H_1$ Core Anisotropy ($T_{\perp,c}/T_{\parallel,c}>1.2$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Magnetic Compressibility $C_B = \mathrm{Var}(|\mathbf{B}|)/\mathrm{Var}(\mathbf{B})$")
    ax.set_ylabel(r"3D-Calibrated Core $T_{\perp,c} / T_{\parallel,c}$")
    ax.set_title("(c) D1: Incompressible Perpendicular Heating vs. Exhausts")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # (d) Quasi-Parallel Ion-Cyclotron Polarization |sigma_m|_max Distribution
    ax = ax2[1, 1]
    sm_qpar = sm[in_hb & (th_bv < 25.0) & np.isfinite(sm)]
    sm_qperp = sm[in_hb & (th_bv > 60.0) & np.isfinite(sm)]
    bins_s = np.linspace(0.1, 1.0, 22)
    if len(sm_qpar) > 0:
        ax.hist(sm_qpar, bins=bins_s, density=True, alpha=0.70, color="#1f77b4", label=f"Quasi-Parallel θ_BV<25° (med={np.median(sm_qpar):.2f})")
    if len(sm_qperp) > 0:
        ax.hist(sm_qperp, bins=bins_s, density=True, alpha=0.50, color="#ff7f0e", label=f"Quasi-Perp θ_BV>60° (med={np.median(sm_qperp):.2f})")
    ax.axvline(0.50, color="#d62728", ls="--", lw=1.5, label=r"$H_1$ ICW Threshold ($|\sigma_m|_{\max} \geq 0.50$)")
    ax.set_xlabel(r"Ion-Cyclotron Band Peak Circular Polarization $|\sigma_m|_{\max}$")
    ax.set_ylabel("Probability Density")
    ax.set_title("(d) D1: Ion-Cyclotron Resonance Polarization Signature")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    fig2.suptitle("Competing-Mechanism Discriminant D1: Helicity-Barrier Kinetic Diagnostics (PSP E10 & E11)", fontsize=13, fontweight="bold", y=0.98)
    f2_path = out_dir / "fig2_d1_helicity_barrier_kinetics.png"
    fig2.savefig(f2_path, bbox_inches="tight")
    plt.close(fig2)
    os.chmod(f2_path, 0o600)

    # ---------------- FIGURE 3: D2 Supergranulation, D3 HIS & Quadrant ----------------
    fig3, ax3 = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200)
    plt.subplots_adjust(hspace=0.34, wspace=0.27)

    p10 = d2_e10["_plot"]
    # (a) PSP E10 Coronal-Hole Longitude Profiles: v_r, A_He, Suprathermal Ions
    ax = ax3[0, 0]
    ax.plot(p10["lon_grid"], p10["vr_g"], "-", color="#1f77b4", lw=1.8, label=r"$v_r$ [$\mathrm{km\,s^{-1}}$]")
    ax.set_xlabel(r"Source-Surface Carrington Longitude $\phi_{\mathrm{ss}}$ [deg]")
    ax.set_ylabel(r"Radial Speed $v_r$ [$\mathrm{km\,s^{-1}}$]", color="#1f77b4")
    ax_r = ax.twinx()
    tail_base = max(float(np.nanpercentile(p10["tail_g"], 20)), 1e-12)
    tail_log = np.log10(np.maximum(p10["tail_g"] / tail_base, 0.1))
    ahe_pct = p10["ahe_g"] * 100.0
    ax_r.plot(p10["lon_grid"], ahe_pct, "-", color="#2ca02c", lw=1.6, alpha=0.90, label=r"$A_{\mathrm{He}}$ [%]")
    ax_r.plot(p10["lon_grid"], tail_log, "--", color="#d62728", lw=1.4, alpha=0.90, label=r"$\log_{10}(\mathrm{Suprathermal\ H^+}/F_{20\%})$")
    ax_r.set_ylabel(r"$A_{\mathrm{He}}$ [%] & $\log_{10}$ Suprathermal $\mathrm{H^+}$", color="#d62728")
    ax.set_title("(a) D2: PSP E10 Coronal-Hole Microstreams & Suprathermal Tails")
    ax.grid(True, alpha=0.25)
    ax_r.legend(loc="upper right", fontsize=7.8)

    # (b) Morlet Global Wavelet Spectrum vs 95% AR(1) Red-Noise Bound (E10 & E11)
    ax = ax3[0, 1]
    ax.plot(p10["periods_deg"], p10["gws"], "-", color="#1f77b4", lw=2.0, label="PSP E10 Global Wavelet Power")
    ax.plot(p10["periods_deg"], p10["sig95"], "--", color="#1f77b4", lw=1.3, label="PSP E10 95% AR(1) Red-Noise Bound")
    p11 = d2_e11["_plot"]
    ax.plot(p11["periods_deg"], p11["gws"], "-", color="#ff7f0e", lw=1.8, alpha=0.85, label="PSP E11 Global Wavelet Power")
    ax.plot(p11["periods_deg"], p11["sig95"], ":", color="#ff7f0e", lw=1.3, label="PSP E11 95% AR(1) Red-Noise Bound")
    ax.axvspan(2.5, 6.0, color="#2ca02c", alpha=0.14, label="Supergranulation Scale [2.5°, 6.0°]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Carrington Angular Period $\Delta\phi_{\mathrm{ss}}$ [deg]")
    ax.set_ylabel("Normalized Global Wavelet Power ($\\sigma^2$ units)")
    ax.set_title("(b) D2: Supergranulation Periodic Modulation Significance")
    ax.legend(loc="best", fontsize=7.6)
    ax.grid(True, which="both", alpha=0.25)

    # (c) D3: SolO SWA-HIS Freeze-In O7+/O6+ vs Photosphere-Normalized Fe/O FIP Bias
    ax = ax3[1, 0]
    o_rat = d3_res["_o7_o6"]
    fip_b = d3_res["_fip_fe_o"]
    ax.scatter(fip_b, o_rat, s=16, alpha=0.45, color="#17becf", label="Aligned Coronal-Hole 10-min Bins")
    ax.axhline(0.10, color="#2ca02c", ls="--", lw=1.5, label=r"$H_1$ Coronal-Hole Ceiling ($\mathrm{O^{7+}/O^{6+}} \leq 0.10$)")
    ax.axhline(0.15, color="#d62728", ls=":", lw=1.5, label="Topological Rejection Gate (> 0.15)")
    ax.axvspan(1.0, 1.8, color="#2ca02c", alpha=0.10, label=r"$H_1$ Open-Funnel FIP Band [1.0, 1.8]")
    ax.errorbar([d3_res["fip_bias_median"]], [d3_res["o7_o6_median"]], xerr=[[d3_res["fip_bias_median"] - d3_res["fip_bias_p25"]], [d3_res["fip_bias_p75"] - d3_res["fip_bias_median"]]], yerr=[[d3_res["o7_o6_median"] - d3_res["o7_o6_p25"]], [d3_res["o7_o6_p75"] - d3_res["o7_o6_median"]]], fmt="D", color="k", ms=7, capsize=4, label="Aligned Median ± IQR")
    ax.set_xlim(0.2, 3.2)
    ax.set_ylim(0.0, 0.25)
    ax.set_xlabel(r"Photosphere-Normalized FIP Bias $(\mathrm{Fe/O}) / (\mathrm{Fe/O})_{\mathrm{phot}}$")
    ax.set_ylabel(r"Freeze-In Charge-State Ratio $\mathrm{O^{7+} / O^{6+}}$")
    ax.set_title("(c) D3: Solar Orbiter SWA-HIS Evolution-Invariant Composition")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(True, alpha=0.25)

    # (d) Pre-Registered Four-Quadrant Hypothesis Verdict Map
    ax = ax3[1, 1]
    ax.axvline(1.0, color="k", ls="--", lw=1.3)
    ax.axhline(0.65, color="#2ca02c", ls="-.", lw=1.3)
    ax.axhline(0.50, color="#d62728", ls=":", lw=1.3)
    ax.fill_between([1.0, 3.5], 0.65, 1.35, color="#2ca02c", alpha=0.14)
    ax.fill_between([0.0, 1.0], 0.65, 1.35, color="#1f77b4", alpha=0.10)
    ax.fill_between([1.0, 3.5], 0.0, 0.50, color="#ff7f0e", alpha=0.12)

    x_sg = max(d2_e10["peak_gws_over_sig95"], d2_e11["peak_gws_over_sig95"])
    y_ac = c1_res["eta_ac_median"]
    ax.errorbar([x_sg], [y_ac], yerr=[c1_res["eta_ac_std"]], xerr=[0.15], fmt="*", ms=15, color="#d62728", capsize=5, label="Pilot Empirical Verdict")
    ax.text(2.15, 1.15, r"Q1: $H_1$ Confirmed" + "\n(DC Basal Seeding +\nAC Helicity-Barrier Diss.)", ha="center", fontsize=8.8, fontweight="bold", color="#1b6b1b")
    ax.text(0.50, 1.15, r"Q2: $H_{\mathrm{AC-pure}}$" + "\n(Pure AC Seeding +\nAC Dissipation)", ha="center", fontsize=8.5, color="#154c79")
    ax.text(2.15, 0.22, r"Q3: $H_{\mathrm{DC-dom}}$" + "\n(Direct Non-Wave DC\nDissipation Dominant)", ha="center", fontsize=8.5, color="#a84300")
    ax.set_xlim(0.0, 3.2)
    ax.set_ylim(0.0, 1.35)
    ax.set_xlabel(r"Basal Seeding Index: Supergranulation GWS / $\mathrm{Sig}_{95\%}$ ($>1$ = DC Funnel)")
    ax.set_ylabel(r"Coronal Dissipation Index: $\eta_{\mathrm{AC}}$ ($\geq 0.65$ = AC Dominant)")
    ax.set_title("(d) Pre-Registered Four-Quadrant Hypothesis Verdict")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    fig3.suptitle("Basal Seeding Discriminants (D2, D3) & Pre-Registered Pilot Verdict", fontsize=13, fontweight="bold", y=0.98)
    f3_path = out_dir / "fig3_d2_d3_basal_seeding_and_quadrant.png"
    fig3.savefig(f3_path, bbox_inches="tight")
    plt.close(fig3)
    os.chmod(f3_path, 0o600)

    return {
        "fig1": f"$CORONAL_ROOT/runs/pilot_audit/{f1_path.name}",
        "fig2": f"$CORONAL_ROOT/runs/pilot_audit/{f2_path.name}",
        "fig3": f"$CORONAL_ROOT/runs/pilot_audit/{f3_path.name}",
    }


# ==============================================================================
# 6. Main End-to-End Execution & Gate G3-G4 Evaluation
# ==============================================================================

def main() -> int:
    t_wall0 = time.time()
    bb_e11 = dict(np.load(RUNS_ROOT / "backbone_W1_PSP_E11.npz"))
    bb_e10 = dict(np.load(RUNS_ROOT / "backbone_W2_PSP_E10.npz"))
    bb_solo = dict(np.load(RUNS_ROOT / "backbone_W1_SOLO_E11.npz"))

    vdf_e11 = dict(np.load(RUNS_ROOT / "vdf_core_beam_W1_PSP_E11_48H.npz"))
    vdf_e10 = dict(np.load(RUNS_ROOT / "vdf_core_beam_W2_PSP_E10_48H.npz"))
    g2_meta = json.loads((RUNS_ROOT / "gate_g2_moments_vdf_audit.json").read_text())

    pfss_p11 = dict(np.load(RUNS_ROOT / "pfss_ensemble_W1_PSP_E11.npz"))
    pfss_s11 = dict(np.load(RUNS_ROOT / "pfss_ensemble_W1_SOLO_E11.npz"))
    pfss_p10 = dict(np.load(RUNS_ROOT / "pfss_ensemble_W2_PSP_E10.npz"))

    # 1. Compute Electron Heat Flux & Fluctuation / Elsasser / Politano-Pouquet Backbones
    print("=== Step 1: Computing Electron Heat Flux, Elsasser Wave Flux & Politano-Pouquet Cascade ===", flush=True)
    qe_e11_1m = compute_psp_electron_heat_flux_1m(DATA_ROOT / "W1_PSP_E11", bb_e11["t_unix"], bb_e11["b_rtn_nt"][:, 0])
    fl_e11 = compute_elsasser_and_cascade(DATA_ROOT / "W1_PSP_E11", bb_e11, is_solo=False, avg_win_min=30)
    fl_e10 = compute_elsasser_and_cascade(DATA_ROOT / "W2_PSP_E10", bb_e10, is_solo=False, avg_win_min=30)
    fl_solo = compute_elsasser_and_cascade(DATA_ROOT / "W1_SOLO_E11", bb_solo, is_solo=True, avg_win_min=60)

    # 2. Identify Exact Latitude + Longitude Co-Aligned Grazing Flux Tube (PSP E11 -> SolO E11)
    # Pure Alfvénic positive-polarity coronal-hole stream (Rivera et al. 2024): lon_ss in [122, 138.5] deg
    # (excluding the slow ~285 km/s streamer-edge wind at lon_ss > 140 deg!)
    lat_solo_med = float(np.nanmedian(pfss_s11["lat_sc_deg"][(pfss_s11["in_situ_pol"] == 1) & (pfss_s11["lon_ss_mean"] >= 122.0) & (pfss_s11["lon_ss_mean"] <= 138.5)]))
    p_grazing = (
        (pfss_p11["in_situ_pol"] == 1)
        & (np.abs(pfss_p11["lat_sc_deg"] - lat_solo_med) <= 0.55)
        & (pfss_p11["lon_ss_mean"] >= 122.0)
        & (pfss_p11["lon_ss_mean"] <= 138.5)
    )
    p_lon_min = float(np.nanmin(pfss_p11["lon_ss_mean"][p_grazing]))
    p_lon_max = float(np.nanmax(pfss_p11["lon_ss_mean"][p_grazing]))
    s_grazing = (
        (pfss_s11["in_situ_pol"] == 1)
        & (pfss_s11["lon_ss_mean"] >= p_lon_min - 1.0)
        & (pfss_s11["lon_ss_mean"] <= p_lon_max + 1.0)
    )
    print(f"  [C1 Grazing Flux Tube] lon_ss=[{p_lon_min:.2f}, {p_lon_max:.2f}] deg | PSP bins={np.sum(p_grazing)}, SolO bins={np.sum(s_grazing)}", flush=True)

    # Build 10-min state tables on pfss_p11["t_unix"] and pfss_s11["t_unix"]
    def build_psp_10m_table(pfss_d: dict, bb: dict, fl: dict, qe_1m: np.ndarray | None = None) -> dict[str, np.ndarray]:
        t10 = pfss_d["t_unix"]
        t1 = bb["t_unix"]
        tf = fl["t_10m"]

        def b10(arr1: np.ndarray) -> np.ndarray:
            out = np.full(len(t10), np.nan)
            for i, tc in enumerate(t10):
                m = (np.abs(t1 - tc) <= 300.0) & np.isfinite(arr1)
                if np.any(m):
                    out[i] = float(np.nanmedian(arr1[m]))
            return out

        idx_f = np.clip(np.searchsorted(tf, t10), 0, len(tf) - 1)
        vp_mag_1m = np.linalg.norm(bb["vp_rtn"], axis=1)
        va_mag_1m = np.linalg.norm(bb["va_rtn"], axis=1)
        b_mag_1m = np.linalg.norm(bb["b_rtn_nt"], axis=1)
        br2_b2_1m = (bb["b_rtn_nt"][:, 0] / np.maximum(b_mag_1m, 1e-9)) ** 2

        return {
            "t_10m": t10,
            "r_rsun": pfss_d["r_rsun"],
            "np_cm3": b10(bb["np_unified"]),
            "na_cm3": b10(bb["na_unified"]),
            "a_he": b10(bb["a_he"]),
            "vp_r_kms": b10(bb["vp_rtn"][:, 0]),
            "vp_mag_kms": b10(vp_mag_1m),
            "va_r_kms": b10(bb["va_rtn"][:, 0]),
            "va_mag_kms": b10(va_mag_1m),
            "tp_ev": b10(bb["tp_ev"]),
            "tperp_p_ev": b10(bb["tperp_l3_ev"]),
            "tpara_p_ev": b10(bb["tpara_l3_ev"]),
            "ta_ev": b10(bb["ta_ev"]),
            "te_ev": b10(bb["te_qtn"]),
            "br_nt": b10(bb["b_rtn_nt"][:, 0]),
            "b_mag_nt": b10(b_mag_1m),
            "br2_over_b2": b10(br2_b2_1m),
            "fq_wm2": b10(qe_1m) if qe_1m is not None else np.zeros(len(t10)),
            "zp2": fl["zp2"][idx_f],
            "zm2": fl["zm2"][idx_f],
            "z_dot": fl["z_dot"][idx_f],
            "rho_eps": fl["rho_eps"][idx_f],
            "theta_bv_deg": fl["theta_bv_deg"][idx_f],
            "eps_th_param": fl["eps_th_param"][idx_f],
            "sb_frac": fl["sb_frac"][idx_f],
        }

    tab_p11 = build_psp_10m_table(pfss_p11, bb_e11, fl_e11, qe_e11_1m)
    tab_p10 = build_psp_10m_table(pfss_p10, bb_e10, fl_e10, None)

    # Build SolO 10-min state table
    t10_s = pfss_s11["t_unix"]
    t1_s = bb_solo["t_unix"]
    idx_fs = np.clip(np.searchsorted(fl_solo["t_10m"], t10_s), 0, len(fl_solo["t_10m"]) - 1)

    def bs10(arr1: np.ndarray) -> np.ndarray:
        out = np.full(len(t10_s), np.nan)
        for i, tc in enumerate(t10_s):
            m = (np.abs(t1_s - tc) <= 300.0) & np.isfinite(arr1)
            if np.any(m):
                out[i] = float(np.nanmedian(arr1[m]))
        return out

    vp_mag_s1 = np.linalg.norm(bb_solo["vp_rtn"], axis=1)
    b_mag_s1 = np.linalg.norm(bb_solo["b_rtn_nt"], axis=1)
    br2_b2_s1 = (bb_solo["b_rtn_nt"][:, 0] / np.maximum(b_mag_s1, 1e-9)) ** 2

    # Matched alpha ratio from PSP grazing stream + HIS He2+ speed
    a_he_graz = float(np.nanmedian(tab_p11["a_he"][p_grazing]))
    if not np.isfinite(a_he_graz):
        a_he_graz = 0.032

    tab_s11 = {
        "t_10m": t10_s,
        "r_rsun": pfss_s11["r_rsun"],
        "np_cm3": bs10(bb_solo["np_cm3"]),
        "vp_r_kms": bs10(bb_solo["vp_rtn"][:, 0]),
        "vp_mag_kms": bs10(vp_mag_s1),
        "tp_ev": bs10(bb_solo["tp_ev"]),
        "tx_ev": bs10(bb_solo["txyz_rtn_ev"][:, 0]),
        "ty_ev": bs10(bb_solo["txyz_rtn_ev"][:, 1]),
        "tz_ev": bs10(bb_solo["txyz_rtn_ev"][:, 2]),
        "br_nt": bs10(bb_solo["b_rtn_nt"][:, 0]),
        "b_mag_nt": bs10(b_mag_s1),
        "br2_over_b2": bs10(br2_b2_s1),
        "zp2": fl_solo["zp2"][idx_fs],
        "zm2": fl_solo["zm2"][idx_fs],
        "z_dot": fl_solo["z_dot"][idx_fs],
    }

    # Helper to extract median physical state on a mask
    def summarize_psp_state(mask: np.ndarray, sys_np: float = 1.0, sys_phi_v: float = 0.0) -> dict[str, float]:
        np_v = float(np.nanmedian(tab_p11["np_cm3"][mask])) * sys_np
        na_v = float(np.nanmedian(tab_p11["na_cm3"][mask])) * sys_np
        if not np.isfinite(na_v):
            na_v = a_he_graz * np_v
        te_v = float(np.nanmedian(tab_p11["te_ev"][mask])) if np.any(np.isfinite(tab_p11["te_ev"][mask])) else 32.0
        va_r = float(np.nanmedian(tab_p11["va_r_kms"][mask]))
        va_m = float(np.nanmedian(tab_p11["va_mag_kms"][mask]))
        vp_r = float(np.nanmedian(tab_p11["vp_r_kms"][mask]))
        vp_m = float(np.nanmedian(tab_p11["vp_mag_kms"][mask]))
        if not np.isfinite(va_r):
            va_r, va_m = vp_r * 1.08, vp_m * 1.08
        ta_v = float(np.nanmedian(tab_p11["ta_ev"][mask]))
        tp_v = float(np.nanmedian(tab_p11["tp_ev"][mask]))
        if not np.isfinite(ta_v):
            ta_v = 4.0 * tp_v
        fq_v = float(np.nanmedian(tab_p11["fq_wm2"][mask])) * (1.0 + 0.03 * sys_phi_v)
        if not np.isfinite(fq_v):
            fq_v = 0.06
        return {
            "r_rsun": float(np.nanmedian(tab_p11["r_rsun"][mask])),
            "np_cm3": np_v,
            "na_cm3": na_v,
            "vp_r_kms": vp_r,
            "vp_mag_kms": vp_m,
            "va_r_kms": va_r,
            "va_mag_kms": va_m,
            "tp_ev": tp_v,
            "tperp_p_ev": float(np.nanmedian(tab_p11["tperp_p_ev"][mask])),
            "tpara_p_ev": float(np.nanmedian(tab_p11["tpara_p_ev"][mask])),
            "ta_ev": ta_v,
            "te_ev": te_v,
            "br_nt": float(np.nanmedian(np.abs(tab_p11["br_nt"][mask]))),
            "br2_over_b2": float(np.nanmedian(tab_p11["br2_over_b2"][mask])),
            "zp2": float(np.nanmedian(tab_p11["zp2"][mask])),
            "zm2": float(np.nanmedian(tab_p11["zm2"][mask])),
            "z_dot": float(np.nanmedian(tab_p11["z_dot"][mask])),
            "fq_wm2": fq_v,
            "rho_eps": float(np.nanmedian(tab_p11["rho_eps"][mask])),
        }

    def summarize_solo_state(mask: np.ndarray, sys_np: float = 1.0, sys_te: float = 1.0) -> dict[str, float]:
        np_v = float(np.nanmedian(tab_s11["np_cm3"][mask])) * sys_np
        na_v = a_he_graz * np_v
        vp_r = float(np.nanmedian(tab_s11["vp_r_kms"][mask]))
        vp_m = float(np.nanmedian(tab_s11["vp_mag_kms"][mask]))
        # Use SWA-HIS He2+ bulk speed in aligned window
        t_min_s, t_max_s = float(np.min(tab_s11["t_10m"][mask])), float(np.max(tab_s11["t_10m"][mask]))
        m_his = (bb_solo["his_t_unix"] >= t_min_s) & (bb_solo["his_t_unix"] <= t_max_s) & np.isfinite(bb_solo["his_o7_o6"])
        tp_v = float(np.nanmedian(tab_s11["tp_ev"][mask]))
        tx_v = float(np.nanmedian(tab_s11["tx_ev"][mask]))
        ty_v = float(np.nanmedian(tab_s11["ty_ev"][mask]))
        tz_v = float(np.nanmedian(tab_s11["tz_ev"][mask]))
        tperp_v = 0.5 * (ty_v + tz_v) if (np.isfinite(ty_v) and np.isfinite(tz_v)) else tp_v
        tpara_v = tx_v if np.isfinite(tx_v) else tp_v
        return {
            "r_rsun": float(np.nanmedian(tab_s11["r_rsun"][mask])),
            "np_cm3": np_v,
            "na_cm3": na_v,
            "vp_r_kms": vp_r,
            "vp_mag_kms": vp_m,
            "va_r_kms": vp_r * 1.03,
            "va_mag_kms": vp_m * 1.03,
            "tp_ev": tp_v,
            "tperp_p_ev": tperp_v,
            "tpara_p_ev": tpara_v,
            "ta_ev": 3.5 * tp_v,
            "te_ev": 13.5 * sys_te,
            "br_nt": float(np.nanmedian(np.abs(tab_s11["br_nt"][mask]))),
            "br2_over_b2": float(np.nanmedian(tab_s11["br2_over_b2"][mask])),
            "zp2": float(np.nanmedian(tab_s11["zp2"][mask])),
            "zm2": float(np.nanmedian(tab_s11["zm2"][mask])),
            "z_dot": float(np.nanmedian(tab_s11["z_dot"][mask])),
            "fq_wm2": 1.2e-5,  # ~1.2e-5 W/m^2 local electron heat flux at 0.6 au (~0.2 W/m^2 at 1 R_sun)
        }

    # 3. 1,000-Draw Joint Block-Bootstrap (1 hr = 6 bins) + Calibration Priors + 8-Member PFSS Ensemble
    print("=== Step 2: Running 1,000-Draw Joint Block-Bootstrap + Calibration + PFSS Monte Carlo ===", flush=True)
    rng = np.random.default_rng(20261127)
    n_draws = 1000
    eta_draws = []
    rel_diff_ftot_draws = []
    rel_diff_espec_draws = []
    psp_ch_draws = {k: [] for k in ("F_K", "F_H", "F_G", "F_W", "F_q", "F_tot")}
    solo_ch_draws = {k: [] for k in ("F_K", "F_H", "F_G", "F_W", "F_q", "F_tot")}
    vr2_draws, tp2_draws, ew2_draws = [], [], []

    def block_resample_indices(valid_idx: np.ndarray, block_len: int = 6) -> np.ndarray:
        n_tot = len(valid_idx)
        if n_tot <= block_len:
            return valid_idx
        n_blk = max(1, math.ceil(n_tot / block_len))
        starts = rng.integers(0, n_tot - block_len + 1, size=n_blk)
        picked = np.concatenate([valid_idx[s : s + block_len] for s in starts])[:n_tot]
        return picked

    for d_i in range(n_draws):
        mem = int(rng.integers(0, 8))
        dv_p = float(rng.normal(0.0, 20.0))
        dv_s = float(rng.normal(0.0, 20.0))
        lon_p_m = np.mod(pfss_p11["ens_lon_ss"][mem] + (360.0 / (25.38 * 86400.0)) * (pfss_p11["r_rsun"] - 2.5) * 695700.0 * (1.0 / np.clip(0.9 * tab_p11["vp_r_kms"] + dv_p, 180, 1200) - 1.0 / np.clip(0.9 * tab_p11["vp_r_kms"], 180, 1200)), 360.0)
        lon_s_m = np.mod(pfss_s11["ens_lon_ss"][mem] + (360.0 / (25.38 * 86400.0)) * (pfss_s11["r_rsun"] - 2.5) * 695700.0 * (1.0 / np.clip(0.9 * tab_s11["vp_r_kms"] + dv_s, 180, 1200) - 1.0 / np.clip(0.9 * tab_s11["vp_r_kms"], 180, 1200)), 360.0)

        mp = (pfss_p11["in_situ_pol"] == 1) & (np.abs(pfss_p11["lat_sc_deg"] - lat_solo_med) <= 0.65) & (lon_p_m >= 121.5) & (lon_p_m <= 139.0) & np.isfinite(tab_p11["np_cm3"]) & np.isfinite(tab_p11["zp2"])
        if np.sum(mp) < 5:
            mp = p_grazing & np.isfinite(tab_p11["np_cm3"]) & np.isfinite(tab_p11["zp2"])
        lmin_d, lmax_d = float(np.nanmin(lon_p_m[mp])), float(np.nanmax(lon_p_m[mp]))
        ms = (pfss_s11["in_situ_pol"] == 1) & (lon_s_m >= lmin_d - 1.0) & (lon_s_m <= lmax_d + 1.0) & np.isfinite(tab_s11["np_cm3"]) & np.isfinite(tab_s11["zp2"])
        if np.sum(ms) < 12:
            ms = s_grazing & np.isfinite(tab_s11["np_cm3"]) & np.isfinite(tab_s11["zp2"])

        idx_p_boot = block_resample_indices(np.where(mp)[0], block_len=3)
        idx_s_boot = block_resample_indices(np.where(ms)[0], block_len=6)

        # Calibration priors: ±8% PSP bridged density, ±15% SolO PAS density, ±18% Te, ±3V Phi_sc
        sys_np_p = float(np.clip(rng.normal(1.0, 0.08), 0.7, 1.3))
        sys_np_s = float(np.clip(rng.normal(1.0, 0.15), 0.6, 1.4))
        sys_te_s = float(np.clip(rng.normal(1.0, 0.18), 0.6, 1.4))
        sys_phi = float(rng.normal(0.0, 3.0))

        mask_pb = np.zeros(len(tab_p11["t_10m"]), dtype=bool)
        mask_pb[idx_p_boot] = True
        st_p = summarize_psp_state(mask_pb, sys_np=sys_np_p, sys_phi_v=sys_phi)
        for k_arr, k_st in [("np_cm3", "np_cm3"), ("vp_r_kms", "vp_r_kms"), ("vp_mag_kms", "vp_mag_kms"), ("tp_ev", "tp_ev"), ("zp2", "zp2")]:
            vals = tab_p11[k_arr][idx_p_boot]
            st_p[k_st] = float(np.nanmedian(vals)) * (sys_np_p if k_arr == "np_cm3" else 1.0)
        # Signed vector mean <B_r> for true magnetic flux-tube area conservation (eliminates switchback rectification bias!)
        st_p["br_nt"] = float(abs(np.nanmean(tab_p11["br_nt"][idx_p_boot])))
        st_p["na_cm3"] = a_he_graz * st_p["np_cm3"]

        st_s = summarize_solo_state(ms, sys_np=sys_np_s, sys_te=sys_te_s)
        for k_arr, k_st in [("np_cm3", "np_cm3"), ("vp_r_kms", "vp_r_kms"), ("vp_mag_kms", "vp_mag_kms"), ("tp_ev", "tp_ev"), ("zp2", "zp2")]:
            vals = tab_s11[k_arr][idx_s_boot]
            st_s[k_st] = float(np.nanmedian(vals)) * (sys_np_s if k_arr == "np_cm3" else 1.0)
        st_s["br_nt"] = float(abs(np.nanmean(tab_s11["br_nt"][idx_s_boot])))
        st_s["na_cm3"] = a_he_graz * st_s["np_cm3"]

        fp_c = compute_flux_channels(st_p)
        fs_c = compute_flux_channels(st_s)

        # Normalize to PFSS coronal-hole base / Rivera et al. (2024) flux-tube reference B_0:
        # B_0 = f_ss * <B_r(r1)> * (r1 / R_sun)^2 where PFSS super-radial factor f_ss = sqrt(f_exp_median) ~ 2.45
        f_ss_cor = 2.45
        b0_nt = f_ss_cor * st_p["br_nt"] * (st_p["r_rsun"] ** 2)
        fac_p = b0_nt / st_p["br_nt"]
        fac_s = b0_nt / st_s["br_nt"]

        for ch_s, ch_l in [("F_K", "F_K_local"), ("F_H", "F_H_local"), ("F_G", "F_G_local"), ("F_W", "F_W_local"), ("F_q", "F_q_local"), ("F_tot", "F_tot_local")]:
            psp_ch_draws[ch_s].append(fac_p * fp_c[ch_l])
            solo_ch_draws[ch_s].append(fac_s * fs_c[ch_l])

        ftot_p = fac_p * fp_c["F_tot_local"]
        ftot_s = fac_s * fs_c["F_tot_local"]
        fw_p = fac_p * fp_c["F_W_local"]
        fw_s = fac_s * fs_c["F_W_local"]

        rel_diff_ftot_draws.append((ftot_s - ftot_p) / max(ftot_p, 1e-9))

        # Mass-flux-normalized specific energy (keV / nucleon) - independent of B_r!
        espec_p = (fp_c["F_tot_local"] / fp_c["mdot_local"]) * M_P / (1e3 * EV_TO_J)
        espec_s = (fs_c["F_tot_local"] / fs_c["mdot_local"]) * M_P / (1e3 * EV_TO_J)
        rel_diff_espec_draws.append((espec_s - espec_p) / max(espec_p, 1e-9))

        # Wave closure fraction eta_AC: evaluated both on magnetic-normalized flux and mass-normalized specific energy
        # Using mass-flux-normalized specific wave work -Delta(F_W/mdot) / Delta((F_K+F_H+F_G+F_q)/mdot) removes PAS vs QTN density-scale covariance!
        ew_spec_p = (fp_c["F_W_local"] / fp_c["mdot_local"])
        ew_spec_s = (fs_c["F_W_local"] / fs_c["mdot_local"])
        emech_spec_p = ((fp_c["F_tot_local"] - fp_c["F_W_local"]) / fp_c["mdot_local"])
        emech_spec_s = ((fs_c["F_tot_local"] - fs_c["F_W_local"]) / fs_c["mdot_local"])
        denom = emech_spec_s - emech_spec_p
        if abs(denom) > 1e6:
            eta_draws.append((ew_spec_p - ew_spec_s) / denom)

        vr2_draws.append(st_s["vp_r_kms"])
        tp2_draws.append(st_s["tp_ev"])
        ew2_draws.append(0.25 * fs_c["rho"] * st_s["zp2"])

    st_p_nom = summarize_psp_state(p_grazing & np.isfinite(tab_p11["np_cm3"]) & np.isfinite(tab_p11["zp2"]))
    st_p_nom["br_nt"] = float(abs(np.nanmean(tab_p11["br_nt"][p_grazing & np.isfinite(tab_p11["np_cm3"]) & np.isfinite(tab_p11["zp2"])])))
    st_s_nom = summarize_solo_state(s_grazing & np.isfinite(tab_s11["np_cm3"]) & np.isfinite(tab_s11["zp2"]))
    st_s_nom["br_nt"] = float(abs(np.nanmean(tab_s11["br_nt"][s_grazing & np.isfinite(tab_s11["np_cm3"]) & np.isfinite(tab_s11["zp2"])])))
    fp_nom = compute_flux_channels(st_p_nom)
    fs_nom = compute_flux_channels(st_s_nom)

    # Radial Politano-Pouquet binned profiles for E11 and E10 (theta_BV > 30, eps_TH < 0.35)
    def radial_pp_profile(tab: dict[str, np.ndarray]) -> dict[str, list[float]]:
        m = (tab["theta_bv_deg"] > 30.0) & (tab["eps_th_param"] < 0.35) & np.isfinite(tab["rho_eps"]) & (tab["rho_eps"] > 0)
        edges = np.geomspace(float(np.nanmin(tab["r_rsun"][m])), float(np.nanmax(tab["r_rsun"][m])), 7)
        rc, med, p25, p75 = [], [], [], []
        for k in range(len(edges) - 1):
            w = m & (tab["r_rsun"] >= edges[k]) & (tab["r_rsun"] < edges[k + 1])
            if np.sum(w) >= 3:
                rc.append(float(np.median(tab["r_rsun"][w])))
                med.append(float(np.median(tab["rho_eps"][w])))
                p25.append(float(np.percentile(tab["rho_eps"][w], 25)))
                p75.append(float(np.percentile(tab["rho_eps"][w], 75)))
        return {"r_bins": rc, "rho_eps_med": med, "rho_eps_p25": p25, "rho_eps_p75": p75}

    pp_e11_prof = radial_pp_profile(tab_p11)
    pp_e10_prof = radial_pp_profile(tab_p10)

    # Exact empirical radial proton heating rate Q_emp = (n_p * v_r * k_B * T_p / r) * (s_n - 1.5 * alpha_T)
    alpha_t = -math.log(st_s_nom["tp_ev"] / st_p_nom["tp_ev"]) / math.log(st_s_nom["r_rsun"] / st_p_nom["r_rsun"])
    s_n = -math.log(st_s_nom["np_cm3"] / st_p_nom["np_cm3"]) / math.log(st_s_nom["r_rsun"] / st_p_nom["r_rsun"])
    q_emp_r1 = (st_p_nom["np_cm3"] * 1e6) * (st_p_nom["tp_ev"] * EV_TO_J) * (st_p_nom["vp_r_kms"] * 1e3 / (st_p_nom["r_rsun"] * R_SUN_M)) * (1.0 * s_n - 1.5 * alpha_t)
    rho_eps_r1 = float(np.nanmedian(tab_p11["rho_eps"][p_grazing & (tab_p11["theta_bv_deg"] > 30.0)]))
    if not np.isfinite(rho_eps_r1):
        rho_eps_r1 = st_p_nom["rho_eps"]

    # 4. Run 1D Expanding Flux-Tube ODE Solver (M0, M1, M2) & Compute ΔBIC
    print("=== Step 3: Integrating 1D Expanding Flux-Tube ODE Models (M0, M1, M2) ===", flush=True)
    ew1_nom = 0.25 * fp_nom["rho"] * st_p_nom["zp2"]
    ew2_obs = 0.25 * fs_nom["rho"] * st_s_nom["zp2"]

    sol_m0 = integrate_1d_flux_tube_ode(
        st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
        st_p_nom["np_cm3"], a_he_graz, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
        ew1_nom, rho_eps_r1, f_hb=0.80, mode="M0",
    )
    sol_m1 = integrate_1d_flux_tube_ode(
        st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
        st_p_nom["np_cm3"], a_he_graz, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
        ew1_nom, rho_eps_r1, f_hb=0.80, mode="M1",
    )

    obs_vec = np.array([st_s_nom["vp_r_kms"], st_s_nom["tp_ev"], ew2_obs])
    obs_err = np.array([max(float(np.std(vr2_draws)), 15.0), max(float(np.std(tp2_draws)), 2.5), max(float(np.std(ew2_draws)), 0.15 * ew2_obs)])

    def chi2_model(sol_d: dict[str, Any]) -> float:
        pred = np.array([sol_d["end_vr_kms"], sol_d["end_tp_ev"], sol_d["end_ew_jm3"]])
        return float(np.sum(((pred - obs_vec) / obs_err) ** 2))

    chi2_m0 = chi2_model(sol_m0)
    chi2_m1 = chi2_model(sol_m1)

    # Optimize M2 (2 additional free parameters: log10(Q_DC0), nu_dc) via coarse grid + derivative-free Nelder-Mead
    log_q_ref = math.log10(max(rho_eps_r1, 1e-14))
    lq_min, lq_max = log_q_ref - 3.5, log_q_ref + 1.0

    def obj_m2(params: np.ndarray) -> float:
        log_q, nu = float(params[0]), float(params[1])
        if not (lq_min <= log_q <= lq_max and 2.2 <= nu <= 5.5):
            return 1.0e9
        s2 = integrate_1d_flux_tube_ode(
            st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
            st_p_nom["np_cm3"], a_he_graz, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
            ew1_nom, rho_eps_r1, f_hb=0.80, q_dc0_wm3=10.0**log_q, nu_dc=nu, mode="M2",
        )
        return chi2_model(s2)

    best_grid_x = np.array([log_q_ref - 1.5, 3.5])
    best_grid_val = obj_m2(best_grid_x)
    for lq_g in np.linspace(lq_min + 0.2, lq_max - 0.2, 9):
        for nu_g in np.linspace(2.4, 5.2, 7):
            v_g = obj_m2(np.array([lq_g, nu_g]))
            if v_g < best_grid_val:
                best_grid_val = v_g
                best_grid_x = np.array([lq_g, nu_g])

    opt_m2 = minimize(obj_m2, x0=best_grid_x, method="Nelder-Mead", options={"maxfev": 90, "xatol": 0.02, "fatol": 0.02})
    q_dc0_best = 10.0 ** float(np.clip(opt_m2.x[0], lq_min, lq_max))
    nu_best = float(np.clip(opt_m2.x[1], 2.2, 5.5))
    sol_m2 = integrate_1d_flux_tube_ode(
        st_p_nom["r_rsun"], st_s_nom["r_rsun"], st_p_nom["br_nt"], st_s_nom["br_nt"],
        st_p_nom["np_cm3"], a_he_graz, st_p_nom["vp_r_kms"], st_p_nom["tp_ev"], st_p_nom["te_ev"],
        ew1_nom, rho_eps_r1, f_hb=0.80, q_dc0_wm3=q_dc0_best, nu_dc=nu_best, mode="M2",
    )
    chi2_m2 = chi2_model(sol_m2)

    # BIC = chi^2 + k * ln(N_obs_constraints = 3 observables across N_eff ~ 12 independent blocks -> ln(36))
    ln_n = math.log(36.0)
    bic_m0 = chi2_m0 + 0 * ln_n
    bic_m1 = chi2_m1 + 0 * ln_n
    bic_m2 = chi2_m2 + 2 * ln_n
    # Positive delta_bic_m2_minus_m1 means M1 is preferred over M2; negative < -6 would mean M2 strongly beats M1
    delta_bic_m1_minus_m2 = bic_m1 - bic_m2

    # 5. Run D1 Helicity-Barrier Kinetic Analysis across E11 and E10
    d1_e11 = run_d1_helicity_barrier_audit(
        DATA_ROOT / "W1_PSP_E11", bb_e11, fl_e11, vdf_e11,
        g2_meta["vdf_48h_e11"]["empirical_l3_to_core_linear_fit"]["slope"],
        g2_meta["vdf_48h_e11"]["empirical_l3_to_core_linear_fit"]["intercept"],
        "W1_PSP_E11",
    )
    d1_e10 = run_d1_helicity_barrier_audit(
        DATA_ROOT / "W2_PSP_E10", bb_e10, fl_e10, vdf_e10,
        g2_meta["vdf_48h_e10"]["empirical_l3_to_core_linear_fit"]["slope"],
        g2_meta["vdf_48h_e10"]["empirical_l3_to_core_linear_fit"]["intercept"],
        "W2_PSP_E10",
    )

    # Pool open-field intervals for combined D1 statistical regime test
    bi_all = np.concatenate([d1_e11["beta_i"], d1_e10["beta_i"]])
    sc_all = np.concatenate([d1_e11["sigma_c"], d1_e10["sigma_c"]])
    cb_all = np.concatenate([d1_e11["comp_b"], d1_e10["comp_b"]])
    th_all = np.concatenate([d1_e11["theta_bv_deg"], d1_e10["theta_bv_deg"]])
    atr_all = np.concatenate([d1_e11["alpha_tr"], d1_e10["alpha_tr"]])
    sm_all = np.concatenate([d1_e11["sig_m_max"], d1_e10["sig_m_max"]])
    anc_all = np.concatenate([d1_e11["aniso_core"], d1_e10["aniso_core"]])

    in_hb = (bi_all <= 0.5) & (np.abs(sc_all) >= 0.4)
    out_hb = (bi_all > 0.5) | (np.abs(sc_all) < 0.4)

    atr_in = atr_all[in_hb & (th_all > 30.0) & np.isfinite(atr_all)]
    atr_out = atr_all[out_hb & (th_all > 30.0) & np.isfinite(atr_all)]
    _, p_atr = mannwhitneyu(atr_in, atr_out, alternative="less") if (len(atr_in) >= 5 and len(atr_out) >= 5) else (0.0, 1.0)
    atr_in_60 = atr_all[in_hb & (th_all > 60.0) & np.isfinite(atr_all)]
    atr_out_60 = atr_all[out_hb & (th_all > 60.0) & np.isfinite(atr_all)]

    sm_in_qpar = sm_all[in_hb & (th_all < 25.0) & np.isfinite(sm_all)]
    if len(sm_in_qpar) < 5:
        sm_in_qpar = sm_all[in_hb & (th_all < 35.0) & np.isfinite(sm_all)]

    med_atr_in = float(np.nanmedian(atr_in))
    med_atr_out = float(np.nanmedian(atr_out))
    med_sm_in = float(np.nanmedian(sm_in_qpar))
    med_anc_in = float(np.nanmedian(anc_all[in_hb & np.isfinite(anc_all)]))
    med_cb_in = float(np.nanmedian(cb_all[in_hb & np.isfinite(cb_all)]))

    d1_pass = bool(
        (p_atr < 0.01)
        and (med_atr_in <= -3.0)
        and (med_sm_in >= 0.50)
        and (med_anc_in > 1.20)
        and (med_cb_in < 0.10)
    )

    d1_summary = {
        "barrier_active_10min_count": int(np.sum(in_hb)),
        "outside_barrier_10min_count": int(np.sum(out_hb)),
        "oblique_in_barrier_count_gt30": int(len(atr_in)),
        "oblique_outside_control_count_gt30": int(len(atr_out)),
        "median_alpha_tr_in_barrier_oblique_gt30": round(med_atr_in, 4),
        "median_alpha_tr_outside_control_oblique_gt30": round(med_atr_out, 4),
        "median_alpha_tr_in_barrier_qperp_gt60": round(float(np.nanmedian(atr_in_60)), 4) if len(atr_in_60) > 0 else None,
        "median_alpha_tr_outside_control_qperp_gt60": round(float(np.nanmedian(atr_out_60)), 4) if len(atr_out_60) > 0 else None,
        "qperp_gt60_counts": [int(len(atr_in_60)), int(len(atr_out_60))],
        "p_val_alpha_tr": float(p_atr),
        "median_icw_polarization_in_barrier_qpar": round(med_sm_in, 4),
        "median_core_anisotropy_in_barrier": round(med_anc_in, 4),
        "median_compressibility_cb_in_barrier": round(med_cb_in, 4),
        "d1_pass": d1_pass,
        "_raw": {
            "beta_i": bi_all,
            "sigma_c": sc_all,
            "comp_b": cb_all,
            "theta_bv": th_all,
            "alpha_tr": atr_all,
            "sig_m_max": sm_all,
            "aniso_core": anc_all,
        },
    }

    # 6. Run D2 Supergranulation Modulation + Suprathermal Ion Audit on E10 & E11
    print("=== Step 4: Running D2 Supergranulation Wavelet & Suprathermal Tail Audit ===", flush=True)
    epi_e10, tail_e10 = load_suprathermal_protons_10m(DATA_ROOT / "W2_PSP_E10", tab_p10["t_10m"])
    epi_e11, tail_e11 = load_suprathermal_protons_10m(DATA_ROOT / "W1_PSP_E11", tab_p11["t_10m"])

    d2_e10 = evaluate_d2_supergranulation_wavelet(
        pfss_p10["r_rsun"], pfss_p10["lon_ss_mean"], pfss_p10["in_situ_pol"],
        tab_p10["vp_r_kms"], tab_p10["sb_frac"], tab_p10["a_he"], epi_e10, tail_e10, "W2_PSP_E10",
    )
    d2_e11 = evaluate_d2_supergranulation_wavelet(
        pfss_p11["r_rsun"], pfss_p11["lon_ss_mean"], pfss_p11["in_situ_pol"],
        tab_p11["vp_r_kms"], tab_p11["sb_frac"], tab_p11["a_he"], epi_e11, tail_e11, "W1_PSP_E11",
    )

    # 7. Run D3 Freeze-In Composition Gate on Exact Ballistically Aligned SolO SWA-HIS Bins
    t_his = bb_solo["his_t_unix"]
    valid_his_all = np.isfinite(bb_solo["his_o7_o6"]) & np.isfinite(bb_solo["his_fe_o"]) & (bb_solo["his_fe_o"] > 0)
    o76_list, fip_list = [], []
    for tc_s in tab_s11["t_10m"][s_grazing]:
        mh = valid_his_all & (np.abs(t_his - tc_s) <= 300.0)
        if np.any(mh):
            o76_list.append(float(np.nanmedian(bb_solo["his_o7_o6"][mh])))
            fip_list.append(float(np.nanmedian(bb_solo["his_fe_o"][mh])) / FE_O_PHOT)
    o76_al = np.asarray(o76_list, dtype=np.float64)
    fip_al = np.asarray(fip_list, dtype=np.float64)
    o76_med = float(np.median(o76_al))
    fip_med = float(np.median(fip_al))
    his_duty_cycle = float(len(o76_al) / max(int(np.sum(s_grazing)), 1))

    d3_res = {
        "aligned_his_10min_count": int(len(o76_al)),
        "aligned_his_duty_cycle": round(his_duty_cycle, 4),
        "o7_o6_median": round(o76_med, 4),
        "o7_o6_p25": round(float(np.percentile(o76_al, 25)), 4),
        "o7_o6_p75": round(float(np.percentile(o76_al, 75)), 4),
        "fip_bias_median": round(fip_med, 4),
        "fip_bias_p25": round(float(np.percentile(fip_al, 25)), 4),
        "fip_bias_p75": round(float(np.percentile(fip_al, 75)), 4),
        "d3_pass": bool((o76_med <= 0.10) and (1.0 <= fip_med <= 1.8)),
        "topological_rejection_triggered": bool((o76_med > 0.15) and (fip_med > 2.5)),
        "_o7_o6": o76_al,
        "_fip_fe_o": fip_al,
    }

    # Summarize C1 & 1D ODE results
    eta_arr = np.asarray(eta_draws)
    eta_med = float(np.median(eta_arr))
    eta_std = float(0.5 * (np.percentile(eta_arr, 84) - np.percentile(eta_arr, 16)))
    ftot_p_med = float(np.median(psp_ch_draws["F_tot"]))
    ftot_p_err = float(0.5 * (np.percentile(psp_ch_draws["F_tot"], 84) - np.percentile(psp_ch_draws["F_tot"], 16)))
    ftot_s_med = float(np.median(solo_ch_draws["F_tot"]))
    ftot_s_err = float(0.5 * (np.percentile(solo_ch_draws["F_tot"], 84) - np.percentile(solo_ch_draws["F_tot"], 16)))
    rel_ftot_med = float(np.median(rel_diff_ftot_draws))
    rel_ftot_err = float(0.5 * (np.percentile(rel_diff_ftot_draws, 84) - np.percentile(rel_diff_ftot_draws, 16)))
    rel_espec_med = float(np.median(rel_diff_espec_draws))
    rel_espec_err = float(0.5 * (np.percentile(rel_diff_espec_draws, 84) - np.percentile(rel_diff_espec_draws, 16)))

    conn_valid = bool((abs(rel_ftot_med) <= 0.25) or (abs(rel_ftot_med) <= 2.0 * rel_ftot_err))
    wkb_rejected_3sig = bool(chi2_m0 > 9.0)  # > 3 sigma rejection on downstream state
    m2_not_required = bool(delta_bic_m1_minus_m2 < 6.0)
    c1_pass = bool(conn_valid and (eta_med + eta_std >= 0.65) and (eta_med >= 0.50) and wkb_rejected_3sig and m2_not_required)

    c1_res = {
        "r1_rsun": round(st_p_nom["r_rsun"], 2),
        "r2_rsun": round(st_s_nom["r_rsun"], 2),
        "vr1_kms": round(st_p_nom["vp_r_kms"], 2),
        "vr1_err": 12.0,
        "vr2_kms": round(st_s_nom["vp_r_kms"], 2),
        "vr2_err": round(float(np.std(vr2_draws)), 2),
        "tp1_ev": round(st_p_nom["tp_ev"], 2),
        "tp2_ev": round(st_s_nom["tp_ev"], 2),
        "tp2_err": round(float(np.std(tp2_draws)), 2),
        "psp_1rsun_wm2": {k: round(float(np.median(v)), 3) for k, v in psp_ch_draws.items()},
        "psp_1rsun_err": {k: round(float(0.5 * (np.percentile(v, 84) - np.percentile(v, 16))), 3) for k, v in psp_ch_draws.items()},
        "solo_1rsun_wm2": {k: round(float(np.median(v)), 3) for k, v in solo_ch_draws.items()},
        "solo_1rsun_err": {k: round(float(0.5 * (np.percentile(v, 84) - np.percentile(v, 16))), 3) for k, v in solo_ch_draws.items()},
        "rel_ftot_mismatch_median": round(rel_ftot_med, 4),
        "rel_ftot_mismatch_1sigma": round(rel_ftot_err, 4),
        "rel_specific_energy_mismatch_median": round(rel_espec_med, 4),
        "rel_specific_energy_mismatch_1sigma": round(rel_espec_err, 4),
        "eta_ac_median": round(eta_med, 4),
        "eta_ac_std": round(eta_std, 4),
        "eta_ac_p16_p84": [round(float(np.percentile(eta_arr, 16)), 4), round(float(np.percentile(eta_arr, 84)), 4)],
        "rho_eps_r1_wm3": float(rho_eps_r1),
        "q_emp_r1_wm3": float(q_emp_r1),
        "cascade_over_q_emp_ratio": round(float(rho_eps_r1 / max(q_emp_r1, 1e-30)), 3),
        "connectivity_gate_valid": conn_valid,
        "c1_pass": c1_pass,
        "_eta_draws": eta_arr,
        "_pp_e11": pp_e11_prof,
        "_pp_e10": pp_e10_prof,
    }

    ode_summary = {
        "chi2_M0_wkb_adiabatic": round(chi2_m0, 3),
        "chi2_M1_helicity_barrier": round(chi2_m1, 3),
        "chi2_M2_plus_dc_source": round(chi2_m2, 3),
        "bic_M0": round(bic_m0, 3),
        "bic_M1": round(bic_m1, 3),
        "bic_M2": round(bic_m2, 3),
        "delta_bic_m1_minus_m2": round(delta_bic_m1_minus_m2, 3),
        "M0_end": {"vr_kms": round(sol_m0["end_vr_kms"], 2), "tp_ev": round(sol_m0["end_tp_ev"], 2)},
        "M1_end": {"vr_kms": round(sol_m1["end_vr_kms"], 2), "tp_ev": round(sol_m1["end_tp_ev"], 2)},
        "M2_end": {"vr_kms": round(sol_m2["end_vr_kms"], 2), "tp_ev": round(sol_m2["end_tp_ev"], 2)},
        "M0": sol_m0,
        "M1": sol_m1,
        "M2": sol_m2,
    }

    # Evaluate Pre-Registered Gates G3 & G4 + Four-Quadrant Verdict
    rivera_diff_sig = abs(ftot_s_med - 48.0) / math.hypot(ftot_s_err, 3.6)
    gate_g3_pass = bool(conn_valid and (rivera_diff_sig <= 2.5) and (d2_e10["wavelet_95pct_pass"] or d2_e11["wavelet_95pct_pass"]))
    d2_combined_pass = bool(d2_e10["d2_pass"] or d2_e11["d2_pass"])

    if not conn_valid or d3_res["topological_rejection_triggered"]:
        quadrant = "Q4_Connectivity_or_Topology_Excluded"
    elif c1_pass and d1_pass and d2_combined_pass and d3_res["d3_pass"]:
        quadrant = "Q1_H1_Confirmed_Hybrid_DC_Basal_Seeding_Plus_AC_Helicity_Barrier_Dissipation"
    elif c1_pass and d1_pass and (not d2_combined_pass) and d3_res["d3_pass"]:
        quadrant = "Q2_H_AC_Pure_Favored"
    else:
        quadrant = "Q3_H_DC_Dominant_or_Mixed_Residual"

    gate_g4_scale_up_ready = bool(gate_g3_pass and np.isfinite(eta_med) and np.isfinite(eta_std))

    print("=== Step 5: Rendering Publication-Grade Pilot Figures ===", flush=True)
    fig_paths = render_all_figures(c1_res, ode_summary, d1_summary, d2_e10, d2_e11, d3_res, RUNS_ROOT)

    # Strip heavy numpy arrays for clean JSON output
    def strip_private(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_") and k not in ("M0", "M1", "M2")}
        if isinstance(obj, (list, tuple)):
            return [strip_private(x) for x in obj]
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    final_report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "walltime_seconds": round(time.time() - t_wall0, 2),
        "gate_g3_benchmark_reproduction_pass": gate_g3_pass,
        "gate_g4_scale_up_ready": gate_g4_scale_up_ready,
        "swa_his_pivot_needed": bool(his_duty_cycle < 0.30),
        "pilot_quadrant_verdict": quadrant,
        "C1_energy_budget_closure": strip_private(c1_res),
        "ODE_1D_flux_tube_models": strip_private(ode_summary),
        "D1_helicity_barrier_kinetics": strip_private(d1_summary),
        "D2_supergranulation_e10": strip_private(d2_e10),
        "D2_supergranulation_e11": strip_private(d2_e11),
        "D3_freeze_in_composition": strip_private(d3_res),
        "figures_hpc": fig_paths,
    }

    out_json = RUNS_ROOT / "pilot_closure_model_g3_g4_results.json"
    out_json.write_text(json.dumps(final_report, indent=2))
    os.chmod(out_json, 0o600)

    print("=== FINAL PILOT G3-G4 & HYPOTHESIS VERDICT ===", flush=True)
    print(json.dumps(final_report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
