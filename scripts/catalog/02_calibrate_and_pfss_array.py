#!/usr/bin/env python3
"""
Per-Encounter Calibration, 48h 3D Core-Beam VDF Fit & 8-Member PFSS Ensemble (SGE Array 1..15)
Ticket: Ingest E10-E24 Multi-Encounter Catalog, Calibrate Backbones & Freeze Blind Masks on HPC

Runs as 15-task SGE array job (--task-id 1..15 -> E10..E24) exclusively on $CORONAL_ROOT.
Strictly computes ONLY calibration backbones, 3D VDF core-beam parameters, 8-member PFSS
connectivity ensembles, and outcome-blind regime covariates (beta_i, sigma_c, theta_BV,
dphi_ss/dt) — zero hypothesis test statistics (alpha_tr, sig_m, eta_AC, ODEs, GWS, r_s)
are computed prior to freezing Gate G5 blind masks.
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

import astropy.units as u
import cdflib
import numpy as np
import sunkit_magex.pfss as pfss
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
CATALOG_DATA_ROOT = CORONAL_ROOT / "data" / "catalog"
RUNS_G5_ROOT = CORONAL_ROOT / "runs" / "catalog_g5"

EV_TO_J = 1.602176634e-19
M_P = 1.67262192369e-27
M_ALPHA = 6.64465675e-27
MU_0 = 4.0e-7 * math.pi
R_SUN_KM = 695700.0
OMEGA_CARR_DEG_PER_SEC = 360.0 / (25.38 * 86400.0)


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


def load_concat_cdf(files: list[Path], var_names: list[str], epoch_var: str = "Epoch") -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {epoch_var: []}
    for v in var_names:
        out[v] = []
    for fp in sorted(files):
        try:
            cdf = cdflib.CDF(str(fp))
            info = cdf.cdf_info()
            avail = set(info.zVariables) | set(info.rVariables)
            if epoch_var not in avail:
                continue
            raw_ep = cdf.varget(epoch_var)
            if raw_ep is None or np.size(raw_ep) == 0:
                continue
            ep = epoch_to_unix(raw_ep)
            n_rec = len(ep)
            if n_rec == 0:
                continue
            out[epoch_var].append(ep)
            for v in var_names:
                if v in avail:
                    raw_v = cdf.varget(v)
                    if raw_v is None or np.size(raw_v) == 0:
                        out[v].append(np.full((n_rec,), np.nan, dtype=np.float64))
                        continue
                    arr = np.asarray(raw_v, dtype=np.float64)
                    if arr.ndim == 0:
                        arr = np.full((n_rec,), float(arr), dtype=np.float64)
                    elif arr.shape[0] != n_rec:
                        if arr.shape[0] == 1:
                            arr = np.repeat(arr, n_rec, axis=0)
                        else:
                            arr = np.repeat(arr[np.newaxis, ...], n_rec, axis=0)
                    out[v].append(arr)
                else:
                    out[v].append(np.full((n_rec,), np.nan, dtype=np.float64))
        except Exception as exc:
            print(f"[WARN] Skipping {fp.name}: {exc}", flush=True)
    if not out[epoch_var]:
        return {}
    # Filter mismatched trailing dimensions if one corrupt file lacked a 2D var
    ref_shapes = {}
    for v in var_names:
        shapes = [a.shape[1:] for a in out[v] if a.ndim > 1]
        ref_shapes[v] = shapes[0] if shapes else ()
    for v in var_names:
        if ref_shapes[v]:
            fixed = []
            for a in out[v]:
                if a.shape[1:] != ref_shapes[v]:
                    fixed.append(np.full((a.shape[0],) + ref_shapes[v], np.nan, dtype=np.float64))
                else:
                    fixed.append(a)
            out[v] = fixed
    merged = {k: np.concatenate(v, axis=0) for k, v in out.items()}
    order = np.argsort(merged[epoch_var])
    return {k: val[order] for k, val in merged.items()}


def reconstruct_sym_tensor(t6: np.ndarray, temp_scalar: np.ndarray) -> np.ndarray:
    valid = np.isfinite(temp_scalar) & (temp_scalar > 0) & (temp_scalar < 1e4) & np.all(np.isfinite(t6), axis=1)
    sample = np.where(valid)[0][:500]
    if len(sample) == 0:
        err_diag_first, err_ut_order = 0.0, 1.0
    else:
        err_diag_first = float(np.nanmedian(np.abs((t6[sample, 0] + t6[sample, 1] + t6[sample, 2]) / 3.0 - temp_scalar[sample])))
        err_ut_order = float(np.nanmedian(np.abs((t6[sample, 0] + t6[sample, 3] + t6[sample, 5]) / 3.0 - temp_scalar[sample])))
    n = t6.shape[0]
    mat = np.full((n, 3, 3), np.nan, dtype=np.float64)
    if err_diag_first <= err_ut_order:
        mat[:, 0, 0], mat[:, 1, 1], mat[:, 2, 2] = t6[:, 0], t6[:, 1], t6[:, 2]
        mat[:, 0, 1] = mat[:, 1, 0] = t6[:, 3]
        mat[:, 0, 2] = mat[:, 2, 0] = t6[:, 4]
        mat[:, 1, 2] = mat[:, 2, 1] = t6[:, 5]
    else:
        mat[:, 0, 0], mat[:, 1, 1], mat[:, 2, 2] = t6[:, 0], t6[:, 3], t6[:, 5]
        mat[:, 0, 1] = mat[:, 1, 0] = t6[:, 1]
        mat[:, 0, 2] = mat[:, 2, 0] = t6[:, 2]
        mat[:, 1, 2] = mat[:, 2, 1] = t6[:, 4]
    return mat


def bin_median_1min(t_unix: np.ndarray, val: np.ndarray, grid_edges: np.ndarray) -> np.ndarray:
    nb = len(grid_edges) - 1
    out = np.full((nb,) + val.shape[1:], np.nan, dtype=np.float64)
    if val.size == 0 or len(t_unix) == 0:
        return out
    valid = np.isfinite(t_unix) & (np.isfinite(val) if val.ndim == 1 else np.all(np.isfinite(val), axis=-1))
    if not np.any(valid):
        return out
    t_v = t_unix[valid]
    v_v = val[valid]
    idx = np.searchsorted(grid_edges, t_v, side="right") - 1
    in_range = (idx >= 0) & (idx < nb)
    idx = idx[in_range]
    v_v = v_v[in_range]
    if len(idx) == 0:
        return out
    order = np.argsort(idx)
    idx_s = idx[order]
    v_s = v_v[order]
    uniq, starts, counts = np.unique(idx_s, return_index=True, return_counts=True)
    for u_i, st, cnt in zip(uniq, starts, counts):
        out[u_i] = np.nanmedian(v_s[st : st + cnt], axis=0)
    return out


def compute_psp_strahl_and_bidir(enc_dir: Path, grid_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns 1-min (a_strahl, pol_strahl, bidir_ratio_min) across [120, 450] eV from PSP SPAN-E PAD.
    bidir_ratio_min = min(J_para, J_anti) / J_perp catches counterstreaming ICME electron beams.
    """
    nb = len(grid_edges) - 1
    pad_dir = enc_dir / "PSP_SWP_SPE_SF0_L3_PAD"
    pad_files = sorted(pad_dir.glob("*.cdf")) if pad_dir.exists() else []
    ep_all, a_all, bi_all = [], [], []
    for fp in pad_files:
        try:
            cdf = cdflib.CDF(str(fp))
            ep = epoch_to_unix(cdf.varget("Epoch"))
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
            e_mask = (en_med >= 120.0) & (en_med <= 450.0)
            if not np.any(e_mask):
                continue
            ef_sub = np.where(np.isfinite(eflux[:, :, e_mask]) & (eflux[:, :, e_mask] > 0), eflux[:, :, e_mask], np.nan)
            j_pa = np.nanmean(ef_sub, axis=2)

            pa_med = np.nanmedian(pa, axis=0)
            para_b = pa_med <= 45.0
            anti_b = pa_med >= 135.0
            perp_b = (pa_med >= 70.0) & (pa_med <= 110.0)
            j_para = np.nanmean(j_pa[:, para_b], axis=1)
            j_anti = np.nanmean(j_pa[:, anti_b], axis=1)
            j_perp = np.nanmean(j_pa[:, perp_b], axis=1) if np.any(perp_b) else 0.5 * (j_para + j_anti)

            denom = j_para + j_anti
            a_str = np.where(denom > 0, (j_para - j_anti) / denom, np.nan)
            bi_rat = np.where(j_perp > 0, np.minimum(j_para, j_anti) / j_perp, np.nan)
            m = np.isfinite(ep) & np.isfinite(a_str)
            ep_all.append(ep[m])
            a_all.append(a_str[m])
            bi_all.append(bi_rat[m])
        except Exception as exc:
            print(f"[WARN] SPAN-E PAD {fp.name}: {exc}", flush=True)

    if not ep_all:
        nan_arr = np.full(nb, np.nan)
        return nan_arr, np.zeros(nb), nan_arr

    t_c = np.concatenate(ep_all)
    a_1m = bin_median_1min(t_c, np.concatenate(a_all), grid_edges)
    bi_1m = bin_median_1min(t_c, np.concatenate(bi_all), grid_edges)

    a_fill = np.where(np.isfinite(a_1m), a_1m, 0.0)
    a_sm = median_filter(a_fill, size=15)
    pol_str = np.where(np.isfinite(a_1m) & (np.abs(a_sm) >= 0.12), np.sign(a_sm), 0.0)
    return a_1m, pol_str, bi_1m


def compute_solo_strahl_polarity(enc_dir: Path, grid_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract SolO SWA-EAS suprathermal electron strahl anisotropy [100, 400] eV if available."""
    nb = len(grid_edges) - 1
    eas_dir = enc_dir / "SOLO_L2_SWA-EAS-PAD-PSD"
    files = sorted(eas_dir.glob("*.cdf")) if eas_dir.exists() else []
    ep_l, a_l = [], []
    for fp in files:
        try:
            cdf = cdflib.CDF(str(fp))
            info = cdf.cdf_info()
            avail = list(info.zVariables) + list(info.rVariables)
            ep_v = next((v for v in ("EPOCH", "Epoch") if v in avail), None)
            dat_v = next((v for v in avail if "DATA" in v.upper() or "PSD" in v.upper()), None)
            en_v = next((v for v in avail if "ENERGY" in v.upper()), None)
            pa_v = next((v for v in avail if "PA" in v.upper() or "PITCH" in v.upper()), None)
            if not (ep_v and dat_v and en_v and pa_v):
                continue
            ep = epoch_to_unix(cdf.varget(ep_v))
            dat = np.asarray(cdf.varget(dat_v), dtype=np.float64)
            en = np.asarray(cdf.varget(en_v), dtype=np.float64)
            pa = np.asarray(cdf.varget(pa_v), dtype=np.float64)
            if dat.ndim != 3:
                continue
            en_1d = np.nanmedian(en, axis=0) if en.ndim == 2 else en.reshape(-1)
            pa_1d = np.nanmedian(pa, axis=0) if pa.ndim == 2 else pa.reshape(-1)
            # Determine which axis of dat is pitch-angle vs energy
            if dat.shape[1] == len(pa_1d) and dat.shape[2] == len(en_1d):
                psd_pe = dat
            elif dat.shape[2] == len(pa_1d) and dat.shape[1] == len(en_1d):
                psd_pe = np.swapaxes(dat, 1, 2)
            else:
                continue
            em = (en_1d >= 90.0) & (en_1d <= 450.0)
            if not np.any(em):
                continue
            sub = np.where(np.isfinite(psd_pe[:, :, em]) & (psd_pe[:, :, em] > 0) & (psd_pe[:, :, em] < 1e10), psd_pe[:, :, em], np.nan)
            jpa = np.nanmean(sub, axis=2)
            j_par = np.nanmean(jpa[:, pa_1d <= 45.0], axis=1)
            j_ant = np.nanmean(jpa[:, pa_1d >= 135.0], axis=1)
            den = j_par + j_ant
            astr = np.where(den > 0, (j_par - j_ant) / den, np.nan)
            m = np.isfinite(ep) & np.isfinite(astr)
            ep_l.append(ep[m])
            a_l.append(astr[m])
        except Exception:
            continue
    if not ep_l:
        return np.full(nb, np.nan), np.zeros(nb)
    a_1m = bin_median_1min(np.concatenate(ep_l), np.concatenate(a_l), grid_edges)
    a_sm = median_filter(np.where(np.isfinite(a_1m), a_1m, 0.0), size=15)
    pol = np.where(np.isfinite(a_1m) & (np.abs(a_sm) >= 0.10), np.sign(a_sm), 0.0)
    return a_1m, pol


def calibrate_psp_encounter(enc_dir: Path, enc_id: str, t0_unix: float, t1_unix: float) -> dict[str, Any]:
    grid_edges = np.arange(t0_unix, t1_unix + 60.0, 60.0)
    grid_centers = 0.5 * (grid_edges[:-1] + grid_edges[1:])

    # 1. QTN electron density & core Te
    qtn_t, qtn_ne, qtn_te = [], [], []
    spdf_dir = enc_dir / "SPDF_SQTN_RFS_V1V2"
    for fp in sorted(spdf_dir.glob("*.cdf")) if spdf_dir.exists() else []:
        d = load_concat_cdf([fp], ["electron_density", "electron_core_temperature"])
        if d:
            ne = d["electron_density"]
            te = d["electron_core_temperature"]
            m = np.isfinite(ne) & (ne > 0.5) & (ne < 1e6)
            qtn_t.append(d["Epoch"][m])
            qtn_ne.append(ne[m])
            qtn_te.append(np.where(np.isfinite(te) & (te > 0.5) & (te < 500.0), te, np.nan)[m])

    lfr_files = []
    for sub in ("PSP_FLD_L3_RFS_LFR_QTN", "SPDF_RFS_LFR_QTN"):
        if (enc_dir / sub).exists():
            lfr_files.extend(list((enc_dir / sub).glob("*.cdf")))
    seen_fn = set()
    for fp in sorted(lfr_files):
        if fp.name in seen_fn:
            continue
        seen_fn.add(fp.name)
        d = load_concat_cdf([fp], ["N_elec"])
        if d:
            ne = d["N_elec"]
            m = np.isfinite(ne) & (ne > 0.5) & (ne < 1e6)
            qtn_t.append(d["Epoch"][m])
            qtn_ne.append(ne[m])
            qtn_te.append(np.full(int(np.sum(m)), np.nan))

    if qtn_t:
        ne_1m = bin_median_1min(np.concatenate(qtn_t), np.concatenate(qtn_ne), grid_edges)
        te_1m = bin_median_1min(np.concatenate(qtn_t), np.concatenate(qtn_te), grid_edges)
    else:
        ne_1m = np.full_like(grid_centers, np.nan)
        te_1m = np.full_like(grid_centers, np.nan)

    # 2. SPAN-I L3 proton & alpha moments
    spi_p = load_concat_cdf(
        sorted((enc_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf")) if (enc_dir / "PSP_SWP_SPI_SF00_L3_MOM").exists() else [],
        ["DENS", "VEL_RTN_SUN", "VEL_INST", "TEMP", "T_TENSOR_INST", "EFLUX_VS_PHI", "PHI_VALS", "MAGF_INST", "SUN_DIST"],
    )
    spi_a = load_concat_cdf(
        sorted((enc_dir / "PSP_SWP_SPI_SF0A_L3_MOM").glob("*.cdf")) if (enc_dir / "PSP_SWP_SPI_SF0A_L3_MOM").exists() else [],
        ["DENS", "VEL_RTN_SUN", "TEMP"],
    )

    phi_med = np.nanmedian(spi_p["PHI_VALS"], axis=0)
    idx_tps = int(np.nanargmax(np.abs(phi_med - 90.0)))
    dphi = float(np.nanmedian(np.abs(np.diff(phi_med))))
    phi_wall = float(phi_med[idx_tps] + 0.5 * dphi * (1.0 if phi_med[idx_tps] > np.nanmean(phi_med) else -1.0))

    eflux_phi = np.where(np.isfinite(spi_p["EFLUX_VS_PHI"]) & (spi_p["EFLUX_VS_PHI"] > 0), spi_p["EFLUX_VS_PHI"], 0.0)
    phi_sum = np.sum(eflux_phi, axis=1)
    peak_idx = np.argmax(eflux_phi, axis=1)
    phi_peak = np.take_along_axis(spi_p["PHI_VALS"], peak_idx[:, None], axis=1)[:, 0]
    tps_margin = np.abs(phi_wall - phi_peak)
    tps_edge_frac = eflux_phi[:, idx_tps] / np.maximum(phi_sum, 1e-30)

    dens_raw = spi_p["DENS"]
    vel_rtn = spi_p["VEL_RTN_SUN"]
    temp_raw = spi_p["TEMP"]
    valid_basic = (
        np.isfinite(dens_raw) & (dens_raw > 0.2) & (dens_raw < 1e6)
        & np.all(np.isfinite(vel_rtn), axis=1) & (np.abs(vel_rtn[:, 0]) < 1600.0)
        & np.isfinite(temp_raw) & (temp_raw > 0.3) & (temp_raw < 3000.0)
    )
    unclipped = valid_basic & (tps_margin >= 15.0) & (tps_edge_frac < 0.20)

    t_mat = reconstruct_sym_tensor(spi_p["T_TENSOR_INST"], temp_raw)
    b_inst = spi_p["MAGF_INST"]
    b_hat = b_inst / np.maximum(np.linalg.norm(b_inst, axis=1, keepdims=True), 1e-12)
    t_para_l3 = np.einsum("ni,nij,nj->n", b_hat, t_mat, b_hat)
    t_perp_l3 = 0.5 * (t_mat[:, 0, 0] + t_mat[:, 1, 1] + t_mat[:, 2, 2] - t_para_l3)

    np_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped], dens_raw[unclipped], grid_edges)
    vp_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped], vel_rtn[unclipped], grid_edges)
    tp_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped], temp_raw[unclipped], grid_edges)
    tperp_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped], t_perp_l3[unclipped], grid_edges)
    tpara_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped], t_para_l3[unclipped], grid_edges)
    r_km_1m = bin_median_1min(spi_p["Epoch"][valid_basic], spi_p["SUN_DIST"][valid_basic], grid_edges)

    if spi_a:
        va_m = (
            np.isfinite(spi_a["DENS"]) & (spi_a["DENS"] > 0.005) & (spi_a["DENS"] < 1e5)
            & np.all(np.isfinite(spi_a["VEL_RTN_SUN"]), axis=1) & (np.abs(spi_a["VEL_RTN_SUN"][:, 0]) < 1900.0)
            & np.isfinite(spi_a["TEMP"]) & (spi_a["TEMP"] > 0.5) & (spi_a["TEMP"] < 8000.0)
        )
        na_raw_1m = bin_median_1min(spi_a["Epoch"][va_m], spi_a["DENS"][va_m], grid_edges)
        va_rtn_1m = bin_median_1min(spi_a["Epoch"][va_m], spi_a["VEL_RTN_SUN"][va_m], grid_edges)
        ta_1m = bin_median_1min(spi_a["Epoch"][va_m], spi_a["TEMP"][va_m], grid_edges)
    else:
        na_raw_1m = np.full_like(grid_centers, np.nan)
        va_rtn_1m = np.full((len(grid_centers), 3), np.nan)
        ta_1m = np.full_like(grid_centers, np.nan)

    a_he_1m = np.clip(na_raw_1m / np.maximum(np_spi_1m, 1e-6), 0.003, 0.18)
    med_ahe = float(np.nanmedian(a_he_1m)) if np.any(np.isfinite(a_he_1m)) else 0.03
    a_he_fill = np.where(np.isfinite(a_he_1m), a_he_1m, med_ahe)
    np_qtn_1m = ne_1m / (1.0 + 2.0 * a_he_fill)

    # 3. SPC L3I
    spc_files = sorted((enc_dir / "PSP_SWP_SPC_L3I").glob("*.cdf")) if (enc_dir / "PSP_SWP_SPC_L3I").exists() else []
    if spc_files:
        spc = load_concat_cdf(spc_files, ["general_flag", "DQF", "np_fit", "wp_fit", "vp_fit_RTN"])
        if spc:
            gf, dqf = spc["general_flag"], spc["DQF"]
            spc_good = (gf == 0) if np.any(np.isfinite(gf)) else ((dqf[:, 0] == 0) if dqf.ndim == 2 else (dqf == 0))
            m_spc = (
                spc_good
                & np.isfinite(spc["np_fit"]) & (spc["np_fit"] > 0.2) & (spc["np_fit"] < 1e6)
                & np.all(np.isfinite(spc["vp_fit_RTN"]), axis=1) & (np.abs(spc["vp_fit_RTN"][:, 0]) < 1600.0)
                & np.isfinite(spc["wp_fit"]) & (spc["wp_fit"] > 3.0) & (spc["wp_fit"] < 600.0)
            )
            np_spc_1m = bin_median_1min(spc["Epoch"][m_spc], spc["np_fit"][m_spc], grid_edges)
            vp_spc_1m = bin_median_1min(spc["Epoch"][m_spc], spc["vp_fit_RTN"][m_spc], grid_edges)
            tp_spc_1m = 0.5 * M_P * (bin_median_1min(spc["Epoch"][m_spc], spc["wp_fit"][m_spc], grid_edges) * 1e3) ** 2 / EV_TO_J
        else:
            np_spc_1m = np.full_like(grid_centers, np.nan)
            vp_spc_1m = np.full((len(grid_centers), 3), np.nan)
            tp_spc_1m = np.full_like(grid_centers, np.nan)
    else:
        np_spc_1m = np.full_like(grid_centers, np.nan)
        vp_spc_1m = np.full((len(grid_centers), 3), np.nan)
        tp_spc_1m = np.full_like(grid_centers, np.nan)

    # 4. Cross-calibrate against QTN
    ov_spi_qtn = np.isfinite(np_qtn_1m) & np.isfinite(np_spi_1m)
    qtn_fallback = False
    if int(np.sum(ov_spi_qtn)) >= 15:
        scale_spi = float(np.nanmedian(np_qtn_1m[ov_spi_qtn] / np_spi_1m[ov_spi_qtn]))
    else:
        scale_spi = 0.85
        qtn_fallback = True

    ov_spc_qtn = np.isfinite(np_qtn_1m) & np.isfinite(np_spc_1m)
    if int(np.sum(ov_spc_qtn)) >= 15:
        scale_spc = float(np.nanmedian(np_qtn_1m[ov_spc_qtn] / np_spc_1m[ov_spc_qtn]))
    else:
        ov_spc_spi = np.isfinite(np_spi_1m) & np.isfinite(np_spc_1m)
        scale_spc = float(np.nanmedian((scale_spi * np_spi_1m[ov_spc_spi]) / np_spc_1m[ov_spc_spi])) if int(np.sum(ov_spc_spi)) >= 15 else 1.0

    np_spi_cal = scale_spi * np_spi_1m
    np_spc_cal = scale_spc * np_spc_1m

    rel_err_spi_qtn = float(np.nanmedian(np.abs(np_spi_cal[ov_spi_qtn] - np_qtn_1m[ov_spi_qtn]) / np_qtn_1m[ov_spi_qtn])) if np.any(ov_spi_qtn) else np.nan
    rel_err_spc_qtn = float(np.nanmedian(np.abs(np_spc_cal[ov_spc_qtn] - np_qtn_1m[ov_spc_qtn]) / np_qtn_1m[ov_spc_qtn])) if np.any(ov_spc_qtn) else np.nan

    np_unified = np.full_like(grid_centers, np.nan)
    tier = np.zeros(len(grid_centers), dtype=np.int32)
    for t_code, arr_n in [(3, np_spi_cal), (2, np_spc_cal), (1, np_qtn_1m)]:
        m_t = np.isfinite(arr_n)
        np_unified[m_t] = arr_n[m_t]
        tier[m_t] = t_code

    vp_unified = np.where(np.isfinite(vp_spi_1m), vp_spi_1m, vp_spc_1m)
    tp_unified = np.where(np.isfinite(tp_spi_1m), tp_spi_1m, tp_spc_1m)
    na_unified = a_he_fill * np_unified

    # 5. 1-min Magnetic Field Backbone (both vector B_RTN and true scalar ||B||)
    mag4 = load_concat_cdf(
        sorted((enc_dir / "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC").glob("*.cdf")),
        ["psp_fld_l2_mag_RTN_4_Sa_per_Cyc"],
        epoch_var="epoch_mag_RTN_4_Sa_per_Cyc",
    )
    b4 = mag4["psp_fld_l2_mag_RTN_4_Sa_per_Cyc"]
    b4_norm = np.linalg.norm(b4, axis=1)
    m_b = np.all(np.isfinite(b4), axis=1) & (b4_norm < 8e4)
    b_rtn_1m = bin_median_1min(mag4["epoch_mag_RTN_4_Sa_per_Cyc"][m_b], b4[m_b], grid_edges)
    b_mag_1m = bin_median_1min(mag4["epoch_mag_RTN_4_Sa_per_Cyc"][m_b], b4_norm[m_b], grid_edges)

    # 6. Strahl polarity & counterstreaming ICME flag
    a_strahl_1m, pol_strahl_1m, bidir_min_1m = compute_psp_strahl_and_bidir(enc_dir, grid_edges)

    out_npz = RUNS_G5_ROOT / f"backbone_PSP_{enc_id}.npz"
    np.savez_compressed(
        out_npz,
        t_unix=grid_centers,
        r_km=r_km_1m,
        np_unified=np_unified,
        np_tier=tier,
        np_qtn=np_qtn_1m,
        np_spc_cal=np_spc_cal,
        np_spi_cal=np_spi_cal,
        na_unified=na_unified,
        a_he=a_he_1m,
        te_qtn=te_1m,
        vp_rtn=vp_unified,
        va_rtn=va_rtn_1m,
        tp_ev=tp_unified,
        tperp_l3_ev=tperp_spi_1m,
        tpara_l3_ev=tpara_spi_1m,
        ta_ev=ta_1m,
        b_rtn_nt=b_rtn_1m,
        b_mag_nt=b_mag_1m,
        a_strahl=a_strahl_1m,
        pol_strahl=pol_strahl_1m,
        bidir_strahl_ratio=bidir_min_1m,
    )
    os.chmod(out_npz, 0o600)

    return {
        "encounter": enc_id,
        "total_minutes": int(len(grid_centers)),
        "valid_backbone_fraction": round(float(np.mean(tier > 0)), 4),
        "tier_counts": {
            "tier1_QTN": int(np.sum(tier == 1)),
            "tier2_SPC_cal": int(np.sum(tier == 2)),
            "tier3_SPI_unclipped_cal": int(np.sum(tier == 3)),
            "masked": int(np.sum(tier == 0)),
        },
        "qtn_fallback_used": qtn_fallback,
        "scale_spi_to_qtn": round(scale_spi, 4),
        "scale_spc_to_qtn": round(scale_spc, 4),
        "overlap_minutes_spi_qtn": int(np.sum(ov_spi_qtn)),
        "overlap_minutes_spc_qtn": int(np.sum(ov_spc_qtn)),
        "median_rel_err_spi_vs_qtn": round(rel_err_spi_qtn, 4) if np.isfinite(rel_err_spi_qtn) else None,
        "median_rel_err_spc_vs_qtn": round(rel_err_spc_qtn, 4) if np.isfinite(rel_err_spc_qtn) else None,
        "backbone_file": f"$CORONAL_ROOT/runs/catalog_g5/{out_npz.name}",
    }


def calibrate_solo_encounter(enc_dir: Path, enc_id: str, t0_unix: float, t1_unix: float) -> dict[str, Any] | None:
    pas_dir = enc_dir / "SOLO_L2_SWA-PAS-GRND-MOM"
    mag_dir = enc_dir / "SOLO_L2_MAG-RTN-NORMAL"
    if not (pas_dir.exists() and mag_dir.exists()):
        return None
    pas_files = sorted(pas_dir.glob("*.cdf"))
    mag_files = sorted(mag_dir.glob("*.cdf"))
    if not pas_files or not mag_files:
        return None

    grid_edges = np.arange(t0_unix, t1_unix + 60.0, 60.0)
    grid_centers = 0.5 * (grid_edges[:-1] + grid_edges[1:])

    pas = load_concat_cdf(pas_files, ["N", "V_RTN", "T", "TxTyTz_RTN", "quality_factor"])
    if pas:
        m_p = (
            np.isfinite(pas["N"]) & (pas["N"] > 0.05) & (pas["N"] < 1e4)
            & np.all(np.isfinite(pas["V_RTN"]), axis=1) & (np.abs(pas["V_RTN"][:, 0]) < 1500.0)
            & np.isfinite(pas["T"]) & (pas["T"] > 0.3) & (pas["T"] < 800.0)
        )
        np_1m = bin_median_1min(pas["Epoch"][m_p], pas["N"][m_p], grid_edges)
        vp_1m = bin_median_1min(pas["Epoch"][m_p], pas["V_RTN"][m_p], grid_edges)
        tp_1m = bin_median_1min(pas["Epoch"][m_p], pas["T"][m_p], grid_edges)
        txyz_1m = bin_median_1min(pas["Epoch"][m_p], pas["TxTyTz_RTN"][m_p], grid_edges)
    else:
        np_1m = np.full_like(grid_centers, np.nan)
        vp_1m = np.full((len(grid_centers), 3), np.nan)
        tp_1m = np.full_like(grid_centers, np.nan)
        txyz_1m = np.full((len(grid_centers), 3), np.nan)

    mag = load_concat_cdf(mag_files, ["B_RTN"], epoch_var="EPOCH")
    if mag:
        bn = np.linalg.norm(mag["B_RTN"], axis=1)
        m_b = np.all(np.isfinite(mag["B_RTN"]), axis=1) & (bn < 1e4)
        b_1m = bin_median_1min(mag["EPOCH"][m_b], mag["B_RTN"][m_b], grid_edges)
        bmag_1m = bin_median_1min(mag["EPOCH"][m_b], bn[m_b], grid_edges)
    else:
        b_1m = np.full((len(grid_centers), 3), np.nan)
        bmag_1m = np.full_like(grid_centers, np.nan)

    a_str_s, pol_str_s = compute_solo_strahl_polarity(enc_dir, grid_edges)

    his_dir = enc_dir / "SOLO_L3_SWA-HIS-COMP-10MIN"
    his_files = sorted(his_dir.glob("*.cdf")) if his_dir.exists() else []
    if his_files:
        his = load_concat_cdf(
            his_files,
            ["O7_O6_RATIO", "O7_O6_RATIO_ERR", "C6_C5_RATIO", "FE_O_ABUN", "FE_O_ABUN_ERR", "HE2_SPEED"],
            epoch_var="EPOCH",
        )
        m_his = np.isfinite(his.get("O7_O6_RATIO", np.array([]))) & (his.get("O7_O6_RATIO", np.array([])) > 0.0) & (his.get("O7_O6_RATIO", np.array([])) < 5.0) if his else np.array([], dtype=bool)
        his_t = his["EPOCH"][m_his] if np.any(m_his) else np.array([], dtype=np.float64)
        his_o76 = his["O7_O6_RATIO"][m_his] if np.any(m_his) else np.array([], dtype=np.float64)
        his_o76_e = his["O7_O6_RATIO_ERR"][m_his] if np.any(m_his) else np.array([], dtype=np.float64)
        his_c65 = his["C6_C5_RATIO"][m_his] if np.any(m_his) else np.array([], dtype=np.float64)
        his_feo = his["FE_O_ABUN"][m_his] if np.any(m_his) else np.array([], dtype=np.float64)
        his_feo_e = his["FE_O_ABUN_ERR"][m_his] if np.any(m_his) else np.array([], dtype=np.float64)
    else:
        his_t = his_o76 = his_o76_e = his_c65 = his_feo = his_feo_e = np.array([], dtype=np.float64)

    out_npz = RUNS_G5_ROOT / f"backbone_SOLO_{enc_id}.npz"
    np.savez_compressed(
        out_npz,
        t_unix=grid_centers,
        np_cm3=np_1m,
        vp_rtn=vp_1m,
        tp_ev=tp_1m,
        txyz_rtn_ev=txyz_1m,
        b_rtn_nt=b_1m,
        b_mag_nt=bmag_1m,
        a_strahl=a_str_s,
        pol_strahl=pol_str_s,
        his_t_unix=his_t,
        his_o7_o6=his_o76,
        his_o7_o6_err=his_o76_e,
        his_c6_c5=his_c65,
        his_fe_o=his_feo,
        his_fe_o_err=his_feo_e,
    )
    os.chmod(out_npz, 0o600)

    return {
        "encounter": enc_id,
        "total_minutes": int(len(grid_centers)),
        "valid_pas_fraction": round(float(np.mean(np.isfinite(np_1m))), 4),
        "valid_mag_fraction": round(float(np.mean(np.all(np.isfinite(b_1m), axis=1))), 4),
        "valid_eas_strahl_fraction": round(float(np.mean(np.isfinite(a_str_s))), 4),
        "valid_his_10min_records": int(len(his_t)),
        "backbone_file": f"$CORONAL_ROOT/runs/catalog_g5/{out_npz.name}",
    }


def _fit_single_3d_vdf(args: tuple) -> tuple[float, float, float, float, float, float, float, bool]:
    t_u, ef_bar, en_grid, th_grid, ph_grid, phi_tps_anode, b_inst, n_l3, temp_l3, sign_convention = args
    b_mag_nt = float(np.linalg.norm(b_inst))
    if not np.isfinite(b_mag_nt) or b_mag_nt < 1.0:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    valid_geom = (
        np.isfinite(ef_bar) & np.isfinite(en_grid) & (en_grid > 140.0)
        & np.isfinite(th_grid) & np.isfinite(ph_grid) & (np.abs(ph_grid - phi_tps_anode) > 2.0)
    )
    if np.sum(valid_geom & (ef_bar > 0)) < 15:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    pk_idx = int(np.argmax(np.where(valid_geom, ef_bar, -1.0)))
    e_pk = float(en_grid[pk_idx])
    th_pk = float(th_grid[pk_idx])
    ph_pk = float(ph_grid[pk_idx])

    p_shell = (
        valid_geom
        & (en_grid >= 0.45 * e_pk) & (en_grid <= 1.75 * e_pk)
        & (np.abs(th_grid - th_pk) <= 42.0) & (np.abs(ph_grid - ph_pk) <= 42.0)
    )
    if np.sum(p_shell & (ef_bar > 0)) < 12:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    ef = np.maximum(ef_bar[p_shell], 0.0)
    en = en_grid[p_shell]
    th = np.deg2rad(th_grid[p_shell])
    ph = np.deg2rad(ph_grid[p_shell])

    speed = np.sqrt(2.0 * en * EV_TO_J / M_P)
    v_vec = sign_convention * np.column_stack([
        speed * np.cos(th) * np.cos(ph),
        speed * np.cos(th) * np.sin(ph),
        speed * np.sin(th),
    ])

    scale_ef = float(np.max(ef))
    if scale_ef <= 0:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)
    core_top = ef >= 0.25 * scale_ef
    if np.sum(core_top) >= 3:
        w_c = ef[core_top] ** 2
        vc0_ms = np.sum(v_vec[core_top] * w_c[:, None], axis=0) / np.sum(w_c)
    else:
        vc0_ms = v_vec[np.argmax(ef)]

    b_hat = b_inst / b_mag_nt
    if float(np.dot(b_hat, vc0_ms)) < 0.0:
        b_hat = -b_hat

    va_kms = (b_mag_nt * 1e-9) / math.sqrt(MU_0 * max(n_l3, 10.0) * 1e6 * M_P) / 1e3
    prefac = (2.0 * (en * EV_TO_J) ** 2) / (M_P**2 * 1e4)
    t_init = float(np.clip(temp_l3 if np.isfinite(temp_l3) else 40.0, 5.0, 300.0))
    f_pk_est = scale_ef / max(prefac[np.argmax(ef)], 1e-30)

    p0 = np.array([
        math.log(max(f_pk_est, 1e-25)),
        0.0, 0.0, 0.0,
        1.25 * t_init, 0.80 * t_init,
        0.10, min(max(0.90 * va_kms, 35.0), 260.0),
        1.40 * t_init, 1.00 * t_init,
    ], dtype=np.float64)
    lb = np.array([p0[0] - 8.0, -85.0, -85.0, -85.0, 1.5, 1.5, 0.0, 5.0, 2.0, 2.0])
    ub = np.array([p0[0] + 8.0, +85.0, +85.0, +85.0, 650.0, 650.0, 0.80, 420.0, 800.0, 800.0])
    p0 = np.clip(p0, lb + 1e-4, ub - 1e-4)

    def model_je(p: np.ndarray) -> np.ndarray:
        log_ac, dvx, dvy, dvz, t_perp_c, t_para_c, f_bm, vd_kms, t_perp_b, t_para_b = p
        ac = math.exp(log_ac)
        vc = vc0_ms + np.array([dvx, dvy, dvz]) * 1e3
        dv = v_vec - vc[None, :]
        vp = dv @ b_hat
        vperp_sq = np.maximum(np.sum(dv**2, axis=1) - vp**2, 0.0)
        vd = vd_kms * 1e3
        f_c = ac * np.exp(-(vp**2) / (2.0 * t_para_c * EV_TO_J / M_P) - vperp_sq / (2.0 * t_perp_c * EV_TO_J / M_P))
        f_b = (ac * f_bm) * np.exp(-((vp - vd) ** 2) / (2.0 * t_para_b * EV_TO_J / M_P) - vperp_sq / (2.0 * t_perp_b * EV_TO_J / M_P))
        return prefac * (f_c + f_b)

    try:
        res = least_squares(lambda p: (model_je(p) - ef) / scale_ef, p0, bounds=(lb, ub), method="trf", max_nfev=160)
        p = res.x
        _, _, _, _, t_perp_c, t_para_c, f_bm, vd_kms, t_perp_b, t_para_b = p
        j_mod = model_je(p)
        core_3d = ef >= 0.10 * scale_ef
        resid_3d = float(np.sum(np.abs(j_mod[core_3d] - ef[core_3d])) / np.maximum(np.sum(ef[core_3d]), 1e-30))
        nb_over_nc = float(f_bm * (t_perp_b * math.sqrt(t_para_b)) / (t_perp_c * math.sqrt(t_para_c)))
        vd_over_va = float(abs(vd_kms) / max(va_kms, 1.0))
        ok = bool(res.success and np.isfinite(resid_3d) and (resid_3d < 0.20))
        return (t_u, float(t_perp_c), float(t_para_c), float(t_perp_c / t_para_c), nb_over_nc, vd_over_va, resid_3d, ok)
    except Exception:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)


def run_48h_vdf_calibration(enc_dir: Path, enc_id: str, stride: int = 24) -> dict[str, Any]:
    vdf_dir = enc_dir / "PSP_SWP_SPI_SF00_L2_8DX32EX8A"
    l3_dir = enc_dir / "PSP_SWP_SPI_SF00_L3_MOM"
    vdf_files = sorted(vdf_dir.glob("*.cdf")) if vdf_dir.exists() else []
    if not vdf_files:
        return {"encounter": enc_id, "total_unclipped_vdfs_fitted": 0, "convergence_rate": 0.0, "empirical_l3_to_core_linear_fit": {"slope": 1.55, "intercept": 0.90}}

    l3 = load_concat_cdf(sorted(l3_dir.glob("*.cdf")), ["DENS", "VEL_INST", "TEMP", "T_TENSOR_INST", "MAGF_INST", "EFLUX_VS_PHI", "PHI_VALS"])
    phi_med = np.nanmedian(l3["PHI_VALS"], axis=0)
    idx_tps = int(np.nanargmax(np.abs(phi_med - 90.0)))
    dphi = float(np.nanmedian(np.abs(np.diff(phi_med))))
    phi_wall = float(phi_med[idx_tps] + 0.5 * dphi * (1.0 if phi_med[idx_tps] > np.nanmean(phi_med) else -1.0))
    phi_tps_anode = float(phi_med[idx_tps])

    t_mat = reconstruct_sym_tensor(l3["T_TENSOR_INST"], l3["TEMP"])
    b_hat = l3["MAGF_INST"] / np.maximum(np.linalg.norm(l3["MAGF_INST"], axis=1, keepdims=True), 1e-12)
    t_para_l3 = np.einsum("ni,nij,nj->n", b_hat, t_mat, b_hat)
    t_perp_l3 = 0.5 * (t_mat[:, 0, 0] + t_mat[:, 1, 1] + t_mat[:, 2, 2] - t_para_l3)
    aniso_l3_all = np.where((t_para_l3 > 0.5) & (t_perp_l3 > 0.5), t_perp_l3 / t_para_l3, np.nan)

    tasks = []
    sign_convention = None

    for fp in vdf_files:
        try:
            cdf = cdflib.CDF(str(fp))
            raw_ep = cdf.varget("Epoch")
            if raw_ep is None or np.size(raw_ep) == 0:
                continue
            ep = epoch_to_unix(raw_ep)
            n_rec = len(ep)
            eflux = np.asarray(cdf.varget("EFLUX"), dtype=np.float64)
            energy = np.asarray(cdf.varget("ENERGY"), dtype=np.float64)
            theta = np.asarray(cdf.varget("THETA"), dtype=np.float64)
            phi = np.asarray(cdf.varget("PHI"), dtype=np.float64)
            for name_a, arr_a in [("e", energy), ("t", theta), ("p", phi)]:
                if arr_a.ndim == 1:
                    arr_b = np.broadcast_to(arr_a[None, :], (n_rec, len(arr_a)))
                elif arr_a.shape[0] == 1 and n_rec > 1:
                    arr_b = np.broadcast_to(arr_a, (n_rec, arr_a.shape[1]))
                else:
                    arr_b = arr_a
                if name_a == "e":
                    energy = arr_b
                elif name_a == "t":
                    theta = arr_b
                else:
                    phi = arr_b

            idx_l3 = np.clip(np.searchsorted(l3["Epoch"], ep), 0, len(l3["Epoch"]) - 1)
            dt_s = np.abs(l3["Epoch"][idx_l3] - ep)

            if sign_convention is None:
                for k in range(0, len(ep), 10):
                    j = idx_l3[k]
                    if dt_s[k] < 2.5 and np.all(np.isfinite(l3["VEL_INST"][j])) and np.nanmax(eflux[k]) > 1e5:
                        pk = int(np.nanargmax(eflux[k]))
                        spd = math.sqrt(2.0 * energy[k, pk] * EV_TO_J / M_P) / 1e3
                        th_r, ph_r = math.radians(theta[k, pk]), math.radians(phi[k, pk])
                        u_p = np.array([spd * math.cos(th_r) * math.cos(ph_r), spd * math.cos(th_r) * math.sin(ph_r), spd * math.sin(th_r)])
                        sign_convention = 1.0 if np.linalg.norm(u_p - l3["VEL_INST"][j]) < np.linalg.norm(-u_p - l3["VEL_INST"][j]) else -1.0
                        break
                if sign_convention is None:
                    sign_convention = 1.0

            block_size = 16
            for k in range(0, len(ep), stride):
                k_end = min(k + block_size, len(ep))
                ef_list, b_list, d_vals, t_vals, t_list = [], [], [], [], []
                ref_b_hat = None
                ref_en, ref_th, ref_ph = None, None, None
                for m in range(k, k_end):
                    if dt_s[m] > 4.0:
                        continue
                    j = idx_l3[m]
                    b_vec = l3["MAGF_INST"][j]
                    b_n = float(np.linalg.norm(b_vec))
                    if not np.isfinite(b_n) or b_n < 1.0:
                        continue
                    bh = b_vec / b_n
                    if ref_b_hat is None:
                        ref_b_hat = bh
                        ref_en, ref_th, ref_ph = energy[m], theta[m], phi[m]
                    else:
                        if abs(float(np.dot(bh, ref_b_hat))) < math.cos(math.radians(18.0)):
                            continue
                        if np.nanmax(np.abs(energy[m] - ref_en)) > 2.0:
                            continue
                    ef_phi = np.where(np.isfinite(l3["EFLUX_VS_PHI"][j]) & (l3["EFLUX_VS_PHI"][j] > 0), l3["EFLUX_VS_PHI"][j], 0.0)
                    s_phi = float(np.sum(ef_phi))
                    if s_phi <= 0:
                        continue
                    pk_phi = float(l3["PHI_VALS"][j, int(np.argmax(ef_phi))])
                    if abs(phi_wall - pk_phi) < 15.0 or (ef_phi[idx_tps] / s_phi) >= 0.20:
                        continue
                    if not (np.isfinite(l3["DENS"][j]) and l3["DENS"][j] > 1.0):
                        continue
                    ef_list.append(np.where(np.isfinite(eflux[m]) & (eflux[m] > 0.0), eflux[m], 0.0))
                    b_list.append(b_vec)
                    d_vals.append(float(l3["DENS"][j]))
                    t_vals.append(float(l3["TEMP"][j]))
                    t_list.append(float(ep[m]))
                if len(ef_list) >= 4:
                    tasks.append((
                        float(np.mean(t_list)),
                        np.mean(np.stack(ef_list, axis=0), axis=0),
                        ref_en, ref_th, ref_ph, phi_tps_anode,
                        np.mean(np.stack(b_list, axis=0), axis=0),
                        float(np.median(d_vals)),
                        float(np.median(t_vals)),
                        sign_convention,
                    ))
        except Exception as exc:
            print(f"[WARN] VDF file {fp.name}: {exc}", flush=True)

    # Sequential inside each SGE array task (15 tasks run in parallel across SGE nodes -> zero fork contention!)
    print(f"  [{enc_id}] Fitting {len(tasks)} co-added 3D VDFs...", flush=True)
    fit_rows = [_fit_single_3d_vdf(t_arg) for t_arg in tasks]

    if not fit_rows:
        return {"encounter": enc_id, "total_unclipped_vdfs_fitted": 0, "convergence_rate": 0.0, "empirical_l3_to_core_linear_fit": {"slope": 1.55, "intercept": 0.90}}

    arr_t = np.array([r[0] for r in fit_rows])
    arr_tperp = np.array([r[1] for r in fit_rows])
    arr_tpara = np.array([r[2] for r in fit_rows])
    arr_aniso_c = np.array([r[3] for r in fit_rows])
    arr_nb_nc = np.array([r[4] for r in fit_rows])
    arr_vd_va = np.array([r[5] for r in fit_rows])
    arr_resid = np.array([r[6] for r in fit_rows])
    arr_ok = np.array([r[7] for r in fit_rows], dtype=bool)

    idx_m = np.clip(np.searchsorted(l3["Epoch"], arr_t), 0, len(l3["Epoch"]) - 1)
    arr_aniso_l3 = aniso_l3_all[idx_m]

    conv_rate = float(np.mean(arr_ok))
    valid_cmp = arr_ok & np.isfinite(arr_aniso_c) & np.isfinite(arr_aniso_l3) & (arr_aniso_l3 > 0.15) & (arr_aniso_l3 < 8.0) & (arr_aniso_c < 12.0)
    if int(np.sum(valid_cmp)) >= 20:
        slope, intercept = np.polyfit(arr_aniso_l3[valid_cmp], arr_aniso_c[valid_cmp], 1)
        slope = float(np.clip(slope, 0.5, 3.0))
        intercept = float(np.clip(intercept, -0.5, 2.5))
    else:
        slope, intercept = 1.55, 0.90

    out_npz = RUNS_G5_ROOT / f"vdf_core_beam_PSP_{enc_id}.npz"
    np.savez_compressed(
        out_npz,
        t_unix=arr_t,
        t_perp_core_ev=arr_tperp,
        t_para_core_ev=arr_tpara,
        aniso_core=arr_aniso_c,
        aniso_l3=arr_aniso_l3,
        nb_over_nc=arr_nb_nc,
        vd_over_va=arr_vd_va,
        flux_residual=arr_resid,
        converged=arr_ok,
    )
    os.chmod(out_npz, 0o600)

    return {
        "encounter": enc_id,
        "total_unclipped_vdfs_fitted": int(len(arr_ok)),
        "converged_lt20pct_resid_count": int(np.sum(arr_ok)),
        "convergence_rate": round(conv_rate, 4),
        "median_core_flux_residual": round(float(np.nanmedian(arr_resid[np.isfinite(arr_resid)])), 4) if np.any(np.isfinite(arr_resid)) else None,
        "median_aniso_core": round(float(np.nanmedian(arr_aniso_c[arr_ok])), 4) if np.any(arr_ok) else None,
        "median_aniso_l3": round(float(np.nanmedian(arr_aniso_l3[valid_cmp])), 4) if np.any(valid_cmp) else None,
        "median_beam_density_fraction_nb_nc": round(float(np.nanmedian(arr_nb_nc[arr_ok])), 4) if np.any(arr_ok) else None,
        "empirical_l3_to_core_linear_fit": {"slope": round(slope, 4), "intercept": round(intercept, 4)},
        "vdf_file": f"$CORONAL_ROOT/runs/catalog_g5/{out_npz.name}",
    }


def build_cea_synoptic_map(source: str, cr: int, fallback_date: str) -> sunpy.map.GenericMap:
    syn_dir = CATALOG_DATA_ROOT / "SYNOPTIC_MAG"
    if source == "GONG":
        candidates = sorted((syn_dir / "gong").glob(f"*c{cr}*.fits*"))
        if not candidates:
            raise FileNotFoundError(f"Missing GONG synoptic map for CR {cr}")
        with fits.open(candidates[0]) as hdul:
            img_hdu = next(h for h in hdul if h.data is not None and np.ndim(h.data) == 2)
            data = np.asarray(img_hdu.data, dtype=np.float64)
            hdr = dict(img_hdu.header)
            if "DATE-OBS" not in hdr and len(hdul) > 0:
                hdr.update(dict(hdul[0].header))
        data = np.where(np.isfinite(data), data, 0.0)
        data = data - np.mean(data)
        date_obs = str(hdr.get("DATE-OBS", fallback_date[:10])).split("T")[0] + "T00:00:00"
    elif source == "HMI":
        candidates = sorted((syn_dir / "hmi").glob(f"*_CR{cr}.fits"))
        if not candidates:
            raise FileNotFoundError(f"Missing HMI synoptic map for CR {cr}")
        with fits.open(candidates[0]) as hdul:
            img_hdu = next(h for h in hdul if h.data is not None and np.ndim(h.data) == 2)
            raw = np.asarray(img_hdu.data, dtype=np.float64)
        raw = np.where(np.isfinite(raw), raw, 0.0)
        raw_inc = raw[:, ::-1]  # JSOC CDELT1 = -0.1 deg -> flip to increasing Carrington longitude
        data = raw_inc.reshape(180, raw_inc.shape[0] // 180, 360, raw_inc.shape[1] // 360).mean(axis=(1, 3))
        data = data - np.mean(data)
        date_obs = fallback_date[:10] + "T00:00:00"
    else:
        raise ValueError(source)

    nlat, nlon = data.shape
    header = {
        "SIMPLE": True, "BITPIX": -64, "NAXIS": 2, "NAXIS1": nlon, "NAXIS2": nlat,
        "CTYPE1": "CRLN-CEA", "CTYPE2": "CRLT-CEA",
        "CRPIX1": (nlon + 1.0) / 2.0, "CRPIX2": (nlat + 1.0) / 2.0,
        "CRVAL1": 180.0, "CRVAL2": 0.0,
        "CDELT1": 360.0 / nlon, "CDELT2": (2.0 / nlat) * (180.0 / math.pi),
        "CUNIT1": "deg", "CUNIT2": "deg", "PV2_1": 1.0, "BUNIT": "G",
        "DATE-OBS": date_obs, "OBSGEO-L": 0.0, "OBSGEO-B": 0.0, "OBSGEO-H": 1.496e11,
    }
    return sunpy.map.Map(data, header)


def trace_pfss_8member(
    pfss_outputs: list[tuple[str, float, Any]],
    t_10m: np.ndarray,
    r_rsun: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    vr_10m: np.ndarray,
    br_lowpass_10m: np.ndarray,
    pol_strahl_10m: np.ndarray | None,
    out_npz: Path,
) -> dict[str, Any]:
    n_pts = len(t_10m)
    ens_lon_ss = np.full((8, n_pts), np.nan)
    ens_lon_foot = np.full((8, n_pts), np.nan)
    ens_lat_foot = np.full((8, n_pts), np.nan)
    ens_pol = np.full((8, n_pts), np.nan)
    ens_exp_fac = np.full((8, n_pts), np.nan)

    vr_fill = np.where(np.isfinite(vr_10m) & (vr_10m > 120.0), vr_10m, float(np.nanmedian(vr_10m)) if np.any(np.isfinite(vr_10m)) else 380.0)
    in_situ_pol = np.where(np.isfinite(br_lowpass_10m) & (np.abs(br_lowpass_10m) > 0.05), np.sign(br_lowpass_10m), 0.0)

    members_meta = []
    for m_idx, (src, rss, out) in enumerate(pfss_outputs):
        tracer = pfss.tracing.PerformanceTracer(max_steps=4000, step_size=0.02)
        v_eff = np.clip(0.90 * vr_fill, 180.0, 1200.0)
        dt_sec = np.maximum(r_rsun - rss, 0.0) * R_SUN_KM / v_eff
        lon_ss = np.mod(lon_deg + OMEGA_CARR_DEG_PER_SEC * dt_sec, 360.0)
        lat_ss = np.clip(lat_deg, -75.0, 75.0)
        valid_c = np.isfinite(lon_ss) & np.isfinite(lat_ss)
        idx_v = np.where(valid_c)[0]

        seeds = SkyCoord(lon=lon_ss[idx_v] * u.deg, lat=lat_ss[idx_v] * u.deg, radius=(rss * 0.999) * u.R_sun, frame=out.coordinate_frame)
        flines = tracer.trace(seeds, out)

        pol_arr = np.zeros(len(idx_v), dtype=np.float64)
        lon_ft = np.full(len(idx_v), np.nan)
        lat_ft = np.full(len(idx_v), np.nan)
        ef_arr = np.full(len(idx_v), np.nan)

        for k, fl in enumerate(flines):
            try:
                pol_arr[k] = float(fl.polarity)
                if fl.polarity != 0 and len(fl.coords) > 0:
                    sp = fl.solar_footpoint
                    lon_ft[k] = float(sp.lon.to_value(u.deg))
                    lat_ft[k] = float(sp.lat.to_value(u.deg))
                    ef_val = getattr(fl, "expansion_factor", None)
                    if ef_val is not None and np.isfinite(ef_val):
                        ef_arr[k] = float(ef_val)
            except Exception:
                continue

        ens_lon_ss[m_idx, idx_v] = lon_ss[idx_v]
        ens_lon_foot[m_idx, idx_v] = lon_ft
        ens_lat_foot[m_idx, idx_v] = lat_ft
        ens_pol[m_idx, idx_v] = pol_arr
        ens_exp_fac[m_idx, idx_v] = ef_arr

        cmp_m = (in_situ_pol != 0) & (ens_pol[m_idx] != 0) & np.isfinite(ens_pol[m_idx])
        match_rate = float(np.mean(ens_pol[m_idx, cmp_m] == in_situ_pol[cmp_m])) if np.any(cmp_m) else 0.0
        members_meta.append({
            "member_id": m_idx, "source": src, "rss_rsun": rss,
            "open_trace_fraction": round(float(np.mean(ens_pol[m_idx, valid_c] != 0)), 4),
            "polarity_match_rate": round(match_rate, 4),
        })

    sin_m = np.nanmean(np.sin(np.deg2rad(ens_lon_ss)), axis=0)
    cos_m = np.nanmean(np.cos(np.deg2rad(ens_lon_ss)), axis=0)
    r_bar = np.clip(np.hypot(sin_m, cos_m), 1e-9, 1.0)
    lon_ss_mean = np.mod(np.rad2deg(np.arctan2(sin_m, cos_m)), 360.0)
    lon_ss_std = np.rad2deg(np.sqrt(-2.0 * np.log(r_bar)))

    n_pfss_match = np.sum((ens_pol == in_situ_pol[None, :]) & (in_situ_pol[None, :] != 0), axis=0).astype(np.int32)
    n_pfss_open = np.sum(np.isfinite(ens_pol) & (ens_pol != 0), axis=0).astype(np.int32)

    np.savez_compressed(
        out_npz,
        t_unix=t_10m,
        r_rsun=r_rsun,
        lat_sc_deg=lat_deg,
        lon_sc_deg=lon_deg,
        vr_kms=vr_10m,
        br_lowpass_nt=br_lowpass_10m,
        in_situ_pol=in_situ_pol,
        pol_strahl=pol_strahl_10m if pol_strahl_10m is not None else np.zeros_like(in_situ_pol),
        n_pfss_pol_match=n_pfss_match,
        n_pfss_open=n_pfss_open,
        ens_lon_ss=ens_lon_ss,
        ens_lon_foot=ens_lon_foot,
        ens_lat_foot=ens_lat_foot,
        ens_pol=ens_pol,
        ens_exp_fac=ens_exp_fac,
        lon_ss_mean=lon_ss_mean,
        lon_ss_std_deg=lon_ss_std,
    )
    os.chmod(out_npz, 0o600)
    return {
        "median_lon_ss_std_deg": round(float(np.nanmedian(lon_ss_std[np.isfinite(lon_ss_std)])), 3),
        "bins_ge5of8_pol_match": int(np.sum(n_pfss_match >= 5)),
        "members": members_meta,
        "pfss_file": f"$CORONAL_ROOT/runs/catalog_g5/{out_npz.name}",
    }


def compute_blind_regime_covariates_10m(
    enc_dir: Path,
    bb_psp: dict[str, np.ndarray],
    vdf_meta: dict[str, Any],
    vdf_npz_path: Path,
    t_10m: np.ndarray,
    r_rsun_10m: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Compute ONLY outcome-blind selection & regime covariates on the 10-min ephemeris grid:
      sigma_c, theta_bv_deg, eps_th_param, beta_i_core, beta_total, tp_over_texp, bidir_strahl.
    Strictly NO D1/D2/C1 test statistics are computed here!
    """
    t_1m = bb_psp["t_unix"]

    def b10(arr1: np.ndarray) -> np.ndarray:
        edges = np.concatenate([t_10m - 300.0, [t_10m[-1] + 300.0]])
        return bin_median_1min(t_1m, arr1, edges)

    np_10m = b10(bb_psp["np_unified"])
    na_10m = b10(bb_psp["na_unified"])
    te_10m = b10(bb_psp["te_qtn"])
    tp_10m = b10(bb_psp["tp_ev"])
    ta_10m = b10(bb_psp["ta_ev"])
    vr_10m = b10(bb_psp["vp_rtn"][:, 0])
    bmag_10m = b10(bb_psp["b_mag_nt"])
    tperp_l3_10m = b10(bb_psp["tperp_l3_ev"])
    tpara_l3_10m = b10(bb_psp["tpara_l3_ev"])
    bidir_10m = b10(bb_psp["bidir_strahl_ratio"])

    # Core temperature calibration from 48h 3D VDF fits
    tp_core_10m = tp_10m * 0.78
    if vdf_npz_path.exists():
        vd = dict(np.load(vdf_npz_path))
        ok = vd["converged"].astype(bool)
        if np.any(ok):
            tv = vd["t_unix"][ok]
            tcv = (2.0 * vd["t_perp_core_ev"][ok] + vd["t_para_core_ev"][ok]) / 3.0
            for i, tc in enumerate(t_10m):
                mv = np.abs(tv - tc) <= 300.0
                if np.sum(mv) >= 2:
                    tp_core_10m[i] = float(np.nanmedian(tcv[mv]))

    b_t = bmag_10m * 1e-9
    p_mag = np.maximum(b_t**2, 1e-30) / (2.0 * MU_0)
    beta_i_core = (np_10m * 1e6 * tp_core_10m * EV_TO_J) / p_mag

    te_fill = np.where(np.isfinite(te_10m), te_10m, 25.0 * (np.maximum(r_rsun_10m, 9.0) / 20.0) ** (-0.5))
    ta_fill = np.where(np.isfinite(ta_10m), ta_10m, 3.5 * tp_10m)
    na_fill = np.where(np.isfinite(na_10m), na_10m, 0.03 * np_10m)
    ne_10m = np_10m + 2.0 * na_fill
    p_tot = ((np_10m * tp_10m + na_fill * ta_fill + ne_10m * te_fill) * 1e6) * EV_TO_J
    beta_total = p_tot / p_mag

    # Expected radial/speed proton temperature T_exp(r, v_r) for ICME cold-ejecta check
    # Lopez (1987) / Elliott (2012) at 1 AU scaled inward as (r / 215 R_sun)^-0.75
    t_1au_k = np.where(
        vr_10m < 500.0,
        np.maximum(0.031 * vr_10m - 5.1, 1.5) ** 2 * 1e3,
        np.maximum(0.51 * vr_10m - 142.0, 20.0) * 1e3,
    )
    t_exp_ev = (t_1au_k * 1.380649e-23 / EV_TO_J) * (np.maximum(r_rsun_10m, 9.0) / 215.0) ** (-0.75)
    tp_over_texp = tp_10m / np.maximum(t_exp_ev, 0.5)

    # Compute correlation-window sigma_c & 10-min local theta_bv_deg from native L3 plasma (SPAN-I + SPC cruise fallback) + 4_SA_PER_CYC
    spi = load_concat_cdf(
        sorted((enc_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf")),
        ["VEL_RTN_SUN", "SC_VEL_RTN_SUN"],
    )
    mag4 = load_concat_cdf(
        sorted((enc_dir / "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC").glob("*.cdf")),
        ["psp_fld_l2_mag_RTN_4_Sa_per_Cyc"],
        epoch_var="epoch_mag_RTN_4_Sa_per_Cyc",
    )
    m_v = np.all(np.isfinite(spi["VEL_RTN_SUN"]), axis=1) & (np.abs(spi["VEL_RTN_SUN"][:, 0]) < 1600.0) & (spi["VEL_RTN_SUN"][:, 0] > 80.0)
    t_v_list = [spi["Epoch"][m_v]]
    v_rtn_list = [spi["VEL_RTN_SUN"][m_v] * 1e3]
    vsc_raw = spi["SC_VEL_RTN_SUN"]
    vsc_list = [(vsc_raw[m_v] if vsc_raw.shape == spi["VEL_RTN_SUN"].shape else np.zeros_like(spi["VEL_RTN_SUN"][m_v])) * 1e3]

    # Supplement SPAN-I gaps (> 45 s, e.g. sunward TPS shadowing on 35-78 R_sun cruise leg) with SPC L3I
    spc_files = sorted((enc_dir / "PSP_SWP_SPC_L3I").glob("*.cdf")) if (enc_dir / "PSP_SWP_SPC_L3I").exists() else []
    if spc_files:
        spc = load_concat_cdf(spc_files, ["general_flag", "DQF", "vp_fit_RTN", "sc_vel_RTN"])
        if spc:
            gf, dqf = spc["general_flag"], spc["DQF"]
            spc_ok = (gf == 0) if np.any(np.isfinite(gf)) else ((dqf[:, 0] == 0) if dqf.ndim == 2 else (dqf == 0))
            ms = spc_ok & np.all(np.isfinite(spc["vp_fit_RTN"]), axis=1) & (spc["vp_fit_RTN"][:, 0] > 80.0) & (np.abs(spc["vp_fit_RTN"][:, 0]) < 1600.0)
            if np.any(ms):
                ts_cand = spc["Epoch"][ms]
                if len(t_v_list[0]) > 0:
                    idx_near = np.clip(np.searchsorted(t_v_list[0], ts_cand), 0, len(t_v_list[0]) - 1)
                    gap_m = np.abs(t_v_list[0][idx_near] - ts_cand) > 45.0
                else:
                    gap_m = np.ones(len(ts_cand), dtype=bool)
                if np.any(gap_m):
                    t_v_list.append(ts_cand[gap_m])
                    v_rtn_list.append(spc["vp_fit_RTN"][ms][gap_m] * 1e3)
                    scv_s = spc["sc_vel_RTN"]
                    vsc_s = scv_s[ms][gap_m] * 1e3 if scv_s.shape == spc["vp_fit_RTN"].shape else np.zeros_like(spc["vp_fit_RTN"][ms][gap_m])
                    vsc_list.append(np.where(np.isfinite(vsc_s), vsc_s, 0.0))

    t_v = np.concatenate(t_v_list)
    v_rtn = np.concatenate(v_rtn_list)
    vsc_rtn = np.concatenate(vsc_list)
    ord_tv = np.argsort(t_v)
    t_v, v_rtn, vsc_rtn = t_v[ord_tv], v_rtn[ord_tv], vsc_rtn[ord_tv]

    b4 = mag4["psp_fld_l2_mag_RTN_4_Sa_per_Cyc"]
    m_b = np.all(np.isfinite(b4), axis=1) & (np.linalg.norm(b4, axis=1) < 8e4)
    t_b = mag4["epoch_mag_RTN_4_Sa_per_Cyc"][m_b]
    b_nt = b4[m_b]

    b_interp = np.column_stack([np.interp(t_v, t_b, b_nt[:, j]) for j in range(3)]) * 1e-9
    rho_1m = (M_P * bb_psp["np_unified"] + M_ALPHA * np.where(np.isfinite(bb_psp["na_unified"]), bb_psp["na_unified"], 0.03 * bb_psp["np_unified"])) * 1e6
    vr_ok = np.isfinite(rho_1m) & (rho_1m > 0)
    rho_tv = np.interp(t_v, t_1m[vr_ok], rho_1m[vr_ok]) if np.any(vr_ok) else np.full(len(t_v), np.nan)

    sigma_c = np.full(len(t_10m), np.nan)
    theta_bv_deg = np.full(len(t_10m), np.nan)
    eps_th = np.full(len(t_10m), np.nan)
    half_w = 900.0  # 30-min correlation window for Elsasser sigma_c

    for i, tc in enumerate(t_10m):
        i0 = np.searchsorted(t_v, tc - half_w)
        i1 = np.searchsorted(t_v, tc + half_w)
        if i1 - i0 < 20:
            continue
        vs = v_rtn[i0:i1]
        vscs = vsc_rtn[i0:i1]
        bs = b_interp[i0:i1]
        rho0 = float(np.nanmedian(rho_tv[i0:i1]))
        if not np.isfinite(rho0) or rho0 <= 0:
            continue
        b0 = np.nanmean(bs, axis=0)
        v0 = np.nanmean(vs, axis=0)
        vrel = v0 - np.nanmean(vscs, axis=0)
        bn = float(np.linalg.norm(b0))
        vn = float(np.linalg.norm(vrel))
        if bn <= 0 or vn <= 0:
            continue

        # Local 10-min (+/- 300 s) mean B_0 angle matching exact 10-min PSD chunk in D1
        jb0_10 = np.searchsorted(t_b, tc - 300.0)
        jb1_10 = np.searchsorted(t_b, tc + 300.0)
        b0_10 = (np.nanmean(b_nt[jb0_10:jb1_10], axis=0) * 1e-9) if (jb1_10 - jb0_10 >= 20) else b0
        bn_10 = float(np.linalg.norm(b0_10))
        if bn_10 <= 0:
            b0_10, bn_10 = b0, bn
        cos_bv = np.clip(abs(float(np.dot(vrel, b0_10))) / (vn * bn_10), 0.0, 1.0)
        th_deg = math.degrees(math.acos(cos_bv))
        theta_bv_deg[i] = th_deg

        dv = vs - v0[None, :]
        db_va = (bs - b0[None, :]) / math.sqrt(MU_0 * rho0)
        sgn_br = 1.0 if b0[0] >= 0 else -1.0
        zp = dv - sgn_br * db_va
        zm = dv + sgn_br * db_va
        ep_w = float(np.mean(np.sum(zp**2, axis=1)))
        em_w = float(np.mean(np.sum(zm**2, axis=1)))
        sigma_c[i] = (ep_w - em_w) / max(ep_w + em_w, 1e-30)
        ev = float(np.mean(np.sum(dv**2, axis=1)))
        v_perp_rel = max(vn * math.sin(math.radians(th_deg)), 1e3)
        eps_th[i] = math.sqrt(ev) / (math.sqrt(2.0) * v_perp_rel)

    return {
        "np_10m": np_10m,
        "vr_10m": vr_10m,
        "tp_10m": tp_10m,
        "beta_i_core_10m": beta_i_core,
        "beta_total_10m": beta_total,
        "tp_over_texp_10m": tp_over_texp,
        "bidir_strahl_10m": bidir_10m,
        "sigma_c_10m": sigma_c,
        "theta_bv_deg_10m": theta_bv_deg,
        "eps_th_10m": eps_th,
        "aniso_l3_10m": tperp_l3_10m / np.maximum(tpara_l3_10m, 0.5),
    }


def downsample_1m_to_10m(t_1m: np.ndarray, arr_1m: np.ndarray, t_10m: np.ndarray) -> np.ndarray:
    edges = np.concatenate([t_10m - 300.0, [t_10m[-1] + 300.0]])
    return bin_median_1min(t_1m, arr_1m, edges)


def lowpass_45m(br_1m: np.ndarray) -> np.ndarray:
    med = float(np.nanmedian(br_1m)) if np.any(np.isfinite(br_1m)) else 0.0
    filled = np.where(np.isfinite(br_1m), br_1m, med)
    sm = median_filter(filled, size=45)
    return np.where(np.isfinite(br_1m), sm, np.nan)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SGE_TASK_ID", "1")))
    ap.add_argument("--covariates-only", action="store_true", help="Refresh 10-min blind covariates reusing cached backbones/VDFs/PFSS")
    args = ap.parse_args()

    enc_num = 9 + args.task_id
    enc_id = f"E{enc_num}"
    t_wall0 = time.time()

    RUNS_G5_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(RUNS_G5_ROOT, 0o700)

    enc_table = json.loads((CATALOG_DATA_ROOT / "encounters_e10_e24_ephemeris_meta.json").read_text())
    enc_meta = next(x for x in enc_table if x["encounter"] == enc_id)
    enc_dir = CATALOG_DATA_ROOT / enc_id
    eph = dict(np.load(enc_dir / f"ephemeris_{enc_id}.npz"))

    if args.covariates_only and (RUNS_G5_ROOT / f"backbone_PSP_{enc_id}.npz").exists() and (RUNS_G5_ROOT / f"summary_g5_{enc_id}.json").exists():
        bb_psp = dict(np.load(RUNS_G5_ROOT / f"backbone_PSP_{enc_id}.npz"))
        prev_sum = json.loads((RUNS_G5_ROOT / f"summary_g5_{enc_id}.json").read_text())
        cov = compute_blind_regime_covariates_10m(
            enc_dir, bb_psp, prev_sum["vdf_48h"],
            RUNS_G5_ROOT / f"vdf_core_beam_PSP_{enc_id}.npz",
            eph["psp_t_unix"], eph["psp_r_rsun"],
        )
        cov_npz = RUNS_G5_ROOT / f"blind_covariates_PSP_{enc_id}.npz"
        np.savez_compressed(cov_npz, t_unix=eph["psp_t_unix"], r_rsun=eph["psp_r_rsun"], **cov)
        os.chmod(cov_npz, 0o600)
        print(f"=== [{enc_id}] Refreshed blind covariates in {time.time() - t_wall0:.2f} s ===", flush=True)
        return 0

    print(f"=== [{enc_id}] Step 1: Three-Tier PSP Plasma & MAG Backbone Calibration ===", flush=True)
    psp_cal = calibrate_psp_encounter(enc_dir, enc_id, float(eph["psp_t_unix"][0]) - 30.0, float(eph["psp_t_unix"][-1]) + 30.0)
    bb_psp = dict(np.load(RUNS_G5_ROOT / f"backbone_PSP_{enc_id}.npz"))

    solo_cal = None
    bb_solo = None
    if enc_meta["solo_alignment_candidate"]:
        print(f"=== [{enc_id}] Step 2: Solar Orbiter Backbone Calibration ===", flush=True)
        solo_cal = calibrate_solo_encounter(enc_dir, enc_id, float(eph["solo_t_unix"][0]) - 30.0, float(eph["solo_t_unix"][-1]) + 30.0)
        if solo_cal is not None:
            bb_solo = dict(np.load(RUNS_G5_ROOT / f"backbone_SOLO_{enc_id}.npz"))

    print(f"=== [{enc_id}] Step 3: Perihelion 3D Detector-Grid Core+Beam VDF Fit ===", flush=True)
    vdf_meta = run_48h_vdf_calibration(enc_dir, enc_id, stride=16)

    print(f"=== [{enc_id}] Step 4: 8-Member Ballistic-PFSS Ensemble (CR {enc_meta['carrington_rotation']}) ===", flush=True)
    cr = int(enc_meta["carrington_rotation"])
    pfss_outputs = []
    for src in ("HMI", "GONG"):
        smap = build_cea_synoptic_map(src, cr, enc_meta["perihelion_utc"])
        for rss in (1.8, 2.0, 2.5, 3.0):
            inp = pfss.Input(smap, 60, rss)
            pfss_outputs.append((src, rss, pfss.pfss(inp)))

    br_lp_psp = lowpass_45m(bb_psp["b_rtn_nt"][:, 0])
    vr_psp_10m = downsample_1m_to_10m(bb_psp["t_unix"], bb_psp["vp_rtn"][:, 0], eph["psp_t_unix"])
    br_psp_10m = downsample_1m_to_10m(bb_psp["t_unix"], br_lp_psp, eph["psp_t_unix"])
    st_psp_10m = np.sign(downsample_1m_to_10m(bb_psp["t_unix"], bb_psp["pol_strahl"], eph["psp_t_unix"]))

    pfss_psp_meta = trace_pfss_8member(
        pfss_outputs,
        eph["psp_t_unix"], eph["psp_r_rsun"], eph["psp_lat_deg"], eph["psp_lon_deg"],
        vr_psp_10m, br_psp_10m, st_psp_10m,
        RUNS_G5_ROOT / f"pfss_PSP_{enc_id}.npz",
    )

    pfss_solo_meta = None
    if bb_solo is not None:
        br_lp_solo = lowpass_45m(bb_solo["b_rtn_nt"][:, 0])
        vr_solo_10m = downsample_1m_to_10m(bb_solo["t_unix"], bb_solo["vp_rtn"][:, 0], eph["solo_t_unix"])
        br_solo_10m = downsample_1m_to_10m(bb_solo["t_unix"], br_lp_solo, eph["solo_t_unix"])
        st_solo_10m = np.sign(downsample_1m_to_10m(bb_solo["t_unix"], bb_solo["pol_strahl"], eph["solo_t_unix"]))
        pfss_solo_meta = trace_pfss_8member(
            pfss_outputs,
            eph["solo_t_unix"], eph["solo_r_rsun"], eph["solo_lat_deg"], eph["solo_lon_deg"],
            vr_solo_10m, br_solo_10m, st_solo_10m,
            RUNS_G5_ROOT / f"pfss_SOLO_{enc_id}.npz",
        )

    print(f"=== [{enc_id}] Step 5: Outcome-Blind 10-Min Regime Covariates ===", flush=True)
    cov = compute_blind_regime_covariates_10m(
        enc_dir, bb_psp, vdf_meta,
        RUNS_G5_ROOT / f"vdf_core_beam_PSP_{enc_id}.npz",
        eph["psp_t_unix"], eph["psp_r_rsun"],
    )
    cov_npz = RUNS_G5_ROOT / f"blind_covariates_PSP_{enc_id}.npz"
    np.savez_compressed(cov_npz, t_unix=eph["psp_t_unix"], r_rsun=eph["psp_r_rsun"], **cov)
    os.chmod(cov_npz, 0o600)

    out_summary = {
        "encounter": enc_id,
        "orbital_epoch": enc_meta["orbital_epoch"],
        "perihelion_utc": enc_meta["perihelion_utc"],
        "r_min_rsun": enc_meta["r_min_rsun"],
        "r_max_window_rsun": enc_meta["r_max_window_rsun"],
        "carrington_rotation": cr,
        "walltime_seconds": round(time.time() - t_wall0, 2),
        "psp_calibration": psp_cal,
        "solo_calibration": solo_cal,
        "vdf_48h": vdf_meta,
        "pfss_psp": pfss_psp_meta,
        "pfss_solo": pfss_solo_meta,
    }
    out_json = RUNS_G5_ROOT / f"summary_g5_{enc_id}.json"
    out_json.write_text(json.dumps(out_summary, indent=2))
    os.chmod(out_json, 0o600)
    print(f"=== [{enc_id}] COMPLETED IN {out_summary['walltime_seconds']} s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
