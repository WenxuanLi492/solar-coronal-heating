#!/usr/bin/env python3
"""
Gate G2 Calibration & 3D Bi-Maxwellian Core-Beam VDF Audit on HPC
Ticket: Ingest Pilot Datasets, Install sunkit-magex & Audit Open-Field Instrument Calibrations on HPC

Executes:
1. Three-tier proton density cross-calibration (QTN -> SPC -> TPS-unclipped SPAN-I)
   across Window 1 (PSP E11, 2022-02-24..28) and Window 2 (PSP E10, 2021-11-18..23),
   plus Solar Orbiter SWA-PAS quality-filtered moments backbone (2022-02-26..03-04).
2. Parallel 8-core 3D field-aligned bi-Maxwellian (Core + Proton Beam) nonlinear
   least-squares VDF fitting across the two 48-hour L2 SPAN-I VDF windows
   (E11: 2022-02-25..26; E10: 2021-11-20..21), isolating core T_perp,c / T_para,c
   and quantifying single-fluid L3 beam-inflation bias.
3. Evaluates Gate G2 criteria (<= 15% overlap density discrepancy; >= 80% 3D VDF
   fit convergence with < 20% core flux residual) and writes calibrated .npz
   backbones + JSON audit metrics.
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
import numpy as np
from astropy.time import Time
from scipy.optimize import least_squares

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
DATA_ROOT = CORONAL_ROOT / "data" / "pilot"
RUNS_ROOT = CORONAL_ROOT / "runs" / "pilot_audit"

EV_TO_J = 1.602176634e-19
M_P = 1.67262192369e-27


def epoch_to_unix(epoch_arr: np.ndarray) -> np.ndarray:
    return np.asarray(cdflib.cdfepoch.unixtime(epoch_arr), dtype=np.float64)


def iso_to_unix(iso_str: str) -> float:
    return float(Time(iso_str, format="isot", scale="utc").unix)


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
            ep = np.atleast_1d(epoch_to_unix(raw_ep))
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
    merged = {k: np.concatenate(v, axis=0) for k, v in out.items()}
    order = np.argsort(merged[epoch_var])
    return {k: val[order] for k, val in merged.items()}


def reconstruct_sym_tensor(t6: np.ndarray, temp_scalar: np.ndarray) -> np.ndarray:
    """Self-verify T_TENSOR_INST 6-component ordering against scalar TEMP."""
    valid = np.isfinite(temp_scalar) & (temp_scalar > 0) & (temp_scalar < 1e4) & np.all(np.isfinite(t6), axis=1)
    sample = np.where(valid)[0][:500]
    err_diag_first = np.nanmedian(np.abs((t6[sample, 0] + t6[sample, 1] + t6[sample, 2]) / 3.0 - temp_scalar[sample]))
    err_ut_order = np.nanmedian(np.abs((t6[sample, 0] + t6[sample, 3] + t6[sample, 5]) / 3.0 - temp_scalar[sample]))

    n = t6.shape[0]
    mat = np.full((n, 3, 3), np.nan, dtype=np.float64)
    if err_diag_first <= err_ut_order:
        # [Txx, Tyy, Tzz, Txy, Txz, Tyz]
        mat[:, 0, 0], mat[:, 1, 1], mat[:, 2, 2] = t6[:, 0], t6[:, 1], t6[:, 2]
        mat[:, 0, 1] = mat[:, 1, 0] = t6[:, 3]
        mat[:, 0, 2] = mat[:, 2, 0] = t6[:, 4]
        mat[:, 1, 2] = mat[:, 2, 1] = t6[:, 5]
    else:
        # [Txx, Txy, Txz, Tyy, Tyz, Tzz]
        mat[:, 0, 0], mat[:, 1, 1], mat[:, 2, 2] = t6[:, 0], t6[:, 3], t6[:, 5]
        mat[:, 0, 1] = mat[:, 1, 0] = t6[:, 1]
        mat[:, 0, 2] = mat[:, 2, 0] = t6[:, 2]
        mat[:, 1, 2] = mat[:, 2, 1] = t6[:, 4]
    return mat


def bin_median_1min(t_unix: np.ndarray, val: np.ndarray, grid_edges: np.ndarray) -> np.ndarray:
    nb = len(grid_edges) - 1
    out = np.full((nb,) + val.shape[1:], np.nan, dtype=np.float64)
    valid = np.isfinite(t_unix) & (np.isfinite(val) if val.ndim == 1 else np.all(np.isfinite(val), axis=-1))
    if not np.any(valid):
        return out
    t_v = t_unix[valid]
    v_v = val[valid]
    idx = np.searchsorted(grid_edges, t_v, side="right") - 1
    in_range = (idx >= 0) & (idx < nb)
    idx = idx[in_range]
    v_v = v_v[in_range]
    order = np.argsort(idx)
    idx_s = idx[order]
    v_s = v_v[order]
    uniq, starts, counts = np.unique(idx_s, return_index=True, return_counts=True)
    for u, st, cnt in zip(uniq, starts, counts):
        out[u] = np.nanmedian(v_s[st : st + cnt], axis=0)
    return out


def calibrate_psp_window(win_dir: Path, win_label: str, t_start_iso: str, t_end_iso: str) -> dict[str, Any]:
    print(f"=== Calibrating {win_label} ({win_dir.name}) ===", flush=True)
    t0 = iso_to_unix(t_start_iso)
    t1 = iso_to_unix(t_end_iso)
    grid_edges = np.arange(t0, t1 + 60.0, 60.0)
    grid_centers = 0.5 * (grid_edges[:-1] + grid_edges[1:])

    # 1. Load QTN (SPDF SQTN + CDAWeb RFS_LFR_QTN)
    qtn_t_list, qtn_ne_list, qtn_te_list = [], [], []
    spdf_files = sorted((win_dir / "SPDF_SQTN_RFS_V1V2").glob("*.cdf")) if (win_dir / "SPDF_SQTN_RFS_V1V2").exists() else []
    for fp in spdf_files:
        d = load_concat_cdf([fp], ["electron_density", "electron_core_temperature"])
        if d:
            ne = d["electron_density"]
            te = d["electron_core_temperature"]
            m = np.isfinite(ne) & (ne > 1.0) & (ne < 1e6)
            qtn_t_list.append(d["Epoch"][m])
            qtn_ne_list.append(ne[m])
            te_clean = np.where(np.isfinite(te) & (te > 0.5) & (te < 500.0), te, np.nan)
            qtn_te_list.append(te_clean[m])

    lfr_files = list((win_dir / "PSP_FLD_L3_RFS_LFR_QTN").glob("*.cdf")) if (win_dir / "PSP_FLD_L3_RFS_LFR_QTN").exists() else []
    if (win_dir / "SPDF_RFS_LFR_QTN").exists():
        lfr_files.extend(list((win_dir / "SPDF_RFS_LFR_QTN").glob("*.cdf")))
    for fp in sorted(set(lfr_files)):
        d = load_concat_cdf([fp], ["N_elec", "N_elec_dqf"])
        if d:
            ne = d["N_elec"]
            m = np.isfinite(ne) & (ne > 1.0) & (ne < 1e6)
            qtn_t_list.append(d["Epoch"][m])
            qtn_ne_list.append(ne[m])
            qtn_te_list.append(np.full(np.sum(m), np.nan))

    if qtn_t_list:
        qtn_t = np.concatenate(qtn_t_list)
        qtn_ne = np.concatenate(qtn_ne_list)
        qtn_te = np.concatenate(qtn_te_list)
        ne_1m = bin_median_1min(qtn_t, qtn_ne, grid_edges)
        te_1m = bin_median_1min(qtn_t, qtn_te, grid_edges)
    else:
        ne_1m = np.full_like(grid_centers, np.nan)
        te_1m = np.full_like(grid_centers, np.nan)

    # 2. Load SPAN-I Protons & Alphas L3 Moments
    spi_p = load_concat_cdf(
        list((win_dir / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf")),
        ["DENS", "VEL_RTN_SUN", "VEL_INST", "TEMP", "T_TENSOR_INST", "EFLUX_VS_PHI", "PHI_VALS", "MAGF_INST", "SUN_DIST", "QUALITY_FLAG"],
    )
    spi_a = load_concat_cdf(
        list((win_dir / "PSP_SWP_SPI_SF0A_L3_MOM").glob("*.cdf")),
        ["DENS", "VEL_RTN_SUN", "TEMP", "QUALITY_FLAG"],
    )

    # Identify TPS shadow side in PHI_VALS (sunward +X_SC sits near phi ~ 180 deg)
    phi_med = np.nanmedian(spi_p["PHI_VALS"], axis=0)
    idx_tps = int(np.nanargmax(np.abs(phi_med - 90.0)))  # bin closest to 180 deg TPS wall
    dphi = float(np.nanmedian(np.abs(np.diff(phi_med))))
    phi_wall = float(phi_med[idx_tps] + 0.5 * dphi * (1.0 if phi_med[idx_tps] > np.nanmean(phi_med) else -1.0))

    eflux_phi = np.where(np.isfinite(spi_p["EFLUX_VS_PHI"]) & (spi_p["EFLUX_VS_PHI"] > 0), spi_p["EFLUX_VS_PHI"], 0.0)
    phi_sum = np.sum(eflux_phi, axis=1)
    peak_idx = np.argmax(eflux_phi, axis=1)
    phi_peak = np.take_along_axis(spi_p["PHI_VALS"], peak_idx[:, None], axis=1)[:, 0]
    tps_margin_deg = np.abs(phi_wall - phi_peak)
    tps_edge_frac = eflux_phi[:, idx_tps] / np.maximum(phi_sum, 1e-30)

    dens_raw = spi_p["DENS"]
    vel_rtn = spi_p["VEL_RTN_SUN"]
    temp_raw = spi_p["TEMP"]
    valid_spi_basic = (
        np.isfinite(dens_raw) & (dens_raw > 0.5) & (dens_raw < 5e5)
        & np.all(np.isfinite(vel_rtn), axis=1) & (np.abs(vel_rtn[:, 0]) < 1500.0)
        & np.isfinite(temp_raw) & (temp_raw > 0.5) & (temp_raw < 2000.0)
    )
    unclipped_spi = valid_spi_basic & (tps_margin_deg >= 15.0) & (tps_edge_frac < 0.20)

    # Project T_TENSOR_INST onto MAGF_INST for L3 T_perp / T_para
    t_mat = reconstruct_sym_tensor(spi_p["T_TENSOR_INST"], temp_raw)
    b_inst = spi_p["MAGF_INST"]
    b_norm = np.linalg.norm(b_inst, axis=1, keepdims=True)
    b_hat = b_inst / np.maximum(b_norm, 1e-12)
    t_para_l3 = np.einsum("ni,nij,nj->n", b_hat, t_mat, b_hat)
    t_trace_l3 = t_mat[:, 0, 0] + t_mat[:, 1, 1] + t_mat[:, 2, 2]
    t_perp_l3 = 0.5 * (t_trace_l3 - t_para_l3)
    aniso_l3 = np.where((t_para_l3 > 0.5) & (t_perp_l3 > 0.5), t_perp_l3 / t_para_l3, np.nan)

    np_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped_spi], dens_raw[unclipped_spi], grid_edges)
    vp_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped_spi], vel_rtn[unclipped_spi], grid_edges)
    tp_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped_spi], temp_raw[unclipped_spi], grid_edges)
    tperp_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped_spi], t_perp_l3[unclipped_spi], grid_edges)
    tpara_spi_1m = bin_median_1min(spi_p["Epoch"][unclipped_spi], t_para_l3[unclipped_spi], grid_edges)
    r_km_1m = bin_median_1min(spi_p["Epoch"][valid_spi_basic], spi_p["SUN_DIST"][valid_spi_basic], grid_edges)

    # Alphas (SF0A)
    if spi_a:
        va_m = (
            np.isfinite(spi_a["DENS"]) & (spi_a["DENS"] > 0.01) & (spi_a["DENS"] < 5e4)
            & np.all(np.isfinite(spi_a["VEL_RTN_SUN"]), axis=1) & (np.abs(spi_a["VEL_RTN_SUN"][:, 0]) < 1800.0)
            & np.isfinite(spi_a["TEMP"]) & (spi_a["TEMP"] > 1.0) & (spi_a["TEMP"] < 5000.0)
        )
        na_raw_1m = bin_median_1min(spi_a["Epoch"][va_m], spi_a["DENS"][va_m], grid_edges)
        va_rtn_1m = bin_median_1min(spi_a["Epoch"][va_m], spi_a["VEL_RTN_SUN"][va_m], grid_edges)
        ta_1m = bin_median_1min(spi_a["Epoch"][va_m], spi_a["TEMP"][va_m], grid_edges)
    else:
        na_raw_1m = np.full_like(grid_centers, np.nan)
        va_rtn_1m = np.full((len(grid_centers), 3), np.nan)
        ta_1m = np.full_like(grid_centers, np.nan)

    a_he_1m = np.clip(na_raw_1m / np.maximum(np_spi_1m, 1e-6), 0.005, 0.15)
    a_he_fill = np.where(np.isfinite(a_he_1m), a_he_1m, np.nanmedian(a_he_1m) if np.any(np.isfinite(a_he_1m)) else 0.03)
    np_qtn_1m = ne_1m / (1.0 + 2.0 * a_he_fill)

    # 3. Load SPC L3I
    spc_files = list((win_dir / "PSP_SWP_SPC_L3I").glob("*.cdf"))
    if spc_files:
        spc = load_concat_cdf(spc_files, ["general_flag", "DQF", "np_fit", "wp_fit", "vp_fit_RTN"])
        gf = spc["general_flag"]
        dqf = spc["DQF"]
        if np.any(np.isfinite(gf)):
            spc_good = gf == 0
        elif dqf.ndim == 2:
            spc_good = dqf[:, 0] == 0
        else:
            spc_good = dqf == 0
        m_spc = (
            spc_good
            & np.isfinite(spc["np_fit"]) & (spc["np_fit"] > 0.5) & (spc["np_fit"] < 5e5)
            & np.all(np.isfinite(spc["vp_fit_RTN"]), axis=1) & (np.abs(spc["vp_fit_RTN"][:, 0]) < 1500.0)
            & np.isfinite(spc["wp_fit"]) & (spc["wp_fit"] > 5.0) & (spc["wp_fit"] < 500.0)
        )
        np_spc_1m = bin_median_1min(spc["Epoch"][m_spc], spc["np_fit"][m_spc], grid_edges)
        vp_spc_1m = bin_median_1min(spc["Epoch"][m_spc], spc["vp_fit_RTN"][m_spc], grid_edges)
        tp_spc_1m = 0.5 * M_P * (bin_median_1min(spc["Epoch"][m_spc], spc["wp_fit"][m_spc], grid_edges) * 1e3) ** 2 / EV_TO_J
    else:
        np_spc_1m = np.full_like(grid_centers, np.nan)
        vp_spc_1m = np.full((len(grid_centers), 3), np.nan)
        tp_spc_1m = np.full_like(grid_centers, np.nan)

    # 4. Overlap Cross-Calibration against QTN
    ov_spi_qtn = np.isfinite(np_qtn_1m) & np.isfinite(np_spi_1m)
    scale_spi = float(np.nanmedian(np_qtn_1m[ov_spi_qtn] / np_spi_1m[ov_spi_qtn])) if np.sum(ov_spi_qtn) >= 10 else 1.0

    ov_spc_qtn = np.isfinite(np_qtn_1m) & np.isfinite(np_spc_1m)
    if np.sum(ov_spc_qtn) >= 10:
        scale_spc = float(np.nanmedian(np_qtn_1m[ov_spc_qtn] / np_spc_1m[ov_spc_qtn]))
    else:
        ov_spc_spi = np.isfinite(np_spi_1m) & np.isfinite(np_spc_1m)
        scale_spc = float(np.nanmedian((scale_spi * np_spi_1m[ov_spc_spi]) / np_spc_1m[ov_spc_spi])) if np.sum(ov_spc_spi) >= 10 else 1.0

    np_spi_cal = scale_spi * np_spi_1m
    np_spc_cal = scale_spc * np_spc_1m

    # Evaluate Gate G2 Overlap Discrepancies
    rel_err_spi_qtn = float(np.nanmedian(np.abs(np_spi_cal[ov_spi_qtn] - np_qtn_1m[ov_spi_qtn]) / np_qtn_1m[ov_spi_qtn])) if np.sum(ov_spi_qtn) > 0 else np.nan
    rel_err_spc_qtn = float(np.nanmedian(np.abs(np_spc_cal[ov_spc_qtn] - np_qtn_1m[ov_spc_qtn]) / np_qtn_1m[ov_spc_qtn])) if np.sum(ov_spc_qtn) > 0 else np.nan
    ov_all3 = np.isfinite(np_qtn_1m) & np.isfinite(np_spc_cal) & np.isfinite(np_spi_cal)
    ov_spc_spi = np.isfinite(np_spc_cal) & np.isfinite(np_spi_cal)
    rel_err_spc_spi = float(np.nanmedian(np.abs(np_spc_cal[ov_spc_spi] - np_spi_cal[ov_spc_spi]) / np_spi_cal[ov_spc_spi])) if np.sum(ov_spc_spi) > 0 else np.nan

    # Unified Three-Tier Backbone: 1=QTN, 2=SPC_cal, 3=SPI_unclipped_cal, 0=MASKED
    np_unified = np.full_like(grid_centers, np.nan)
    tier = np.zeros(len(grid_centers), dtype=np.int32)

    m3 = np.isfinite(np_spi_cal)
    np_unified[m3] = np_spi_cal[m3]
    tier[m3] = 3

    m2 = np.isfinite(np_spc_cal)
    np_unified[m2] = np_spc_cal[m2]
    tier[m2] = 2

    m1 = np.isfinite(np_qtn_1m)
    np_unified[m1] = np_qtn_1m[m1]
    tier[m1] = 1

    vp_unified = np.where(np.isfinite(vp_spi_1m), vp_spi_1m, vp_spc_1m)
    tp_unified = np.where(np.isfinite(tp_spi_1m), tp_spi_1m, tp_spc_1m)
    na_unified = a_he_fill * np_unified

    # 5. Load 1-min Magnetic Field Backbone from 4_SA_PER_CYC
    mag4 = load_concat_cdf(
        list((win_dir / "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC").glob("*.cdf")),
        ["psp_fld_l2_mag_RTN_4_Sa_per_Cyc"],
        epoch_var="epoch_mag_RTN_4_Sa_per_Cyc",
    )
    b4 = mag4["psp_fld_l2_mag_RTN_4_Sa_per_Cyc"]
    m_b = np.all(np.isfinite(b4), axis=1) & (np.linalg.norm(b4, axis=1) < 5e4)
    b_rtn_1m = bin_median_1min(mag4["epoch_mag_RTN_4_Sa_per_Cyc"][m_b], b4[m_b], grid_edges)

    out_npz = RUNS_ROOT / f"backbone_{win_label}.npz"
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
    )
    os.chmod(out_npz, 0o600)

    valid_backbone_frac = float(np.mean(tier > 0))
    return {
        "window": win_label,
        "total_minutes": int(len(grid_centers)),
        "valid_backbone_fraction": round(valid_backbone_frac, 4),
        "tier_counts": {
            "tier1_QTN": int(np.sum(tier == 1)),
            "tier2_SPC_cal": int(np.sum(tier == 2)),
            "tier3_SPI_unclipped_cal": int(np.sum(tier == 3)),
            "masked": int(np.sum(tier == 0)),
        },
        "spi_unclipped_native_fraction": round(float(np.mean(unclipped_spi[valid_spi_basic])), 4),
        "tps_wall_deg": round(phi_wall, 2),
        "scale_spi_to_qtn": round(scale_spi, 4),
        "scale_spc_to_qtn": round(scale_spc, 4),
        "overlap_minutes_spi_qtn": int(np.sum(ov_spi_qtn)),
        "overlap_minutes_spc_qtn": int(np.sum(ov_spc_qtn)),
        "overlap_minutes_all3": int(np.sum(ov_all3)),
        "median_rel_err_spi_vs_qtn": round(rel_err_spi_qtn, 4) if np.isfinite(rel_err_spi_qtn) else None,
        "median_rel_err_spc_vs_qtn": round(rel_err_spc_qtn, 4) if np.isfinite(rel_err_spc_qtn) else None,
        "median_rel_err_spc_vs_spi": round(rel_err_spc_spi, 4) if np.isfinite(rel_err_spc_spi) else None,
        "backbone_file": str(out_npz),
    }


def build_solo_backbone(win_dir: Path, t_start_iso: str, t_end_iso: str) -> dict[str, Any]:
    print("=== Building Solar Orbiter E11 Calibrated Backbone ===", flush=True)
    t0 = iso_to_unix(t_start_iso)
    t1 = iso_to_unix(t_end_iso)
    grid_edges = np.arange(t0, t1 + 60.0, 60.0)
    grid_centers = 0.5 * (grid_edges[:-1] + grid_edges[1:])

    pas = load_concat_cdf(
        list((win_dir / "SOLO_L2_SWA-PAS-GRND-MOM").glob("*.cdf")),
        ["N", "V_RTN", "T", "TxTyTz_RTN", "quality_factor"],
    )
    m_p = (
        np.isfinite(pas["N"]) & (pas["N"] > 0.1) & (pas["N"] < 1e4)
        & np.all(np.isfinite(pas["V_RTN"]), axis=1) & (np.abs(pas["V_RTN"][:, 0]) < 1500.0)
        & np.isfinite(pas["T"]) & (pas["T"] > 0.5) & (pas["T"] < 500.0)
    )
    np_1m = bin_median_1min(pas["Epoch"][m_p], pas["N"][m_p], grid_edges)
    vp_1m = bin_median_1min(pas["Epoch"][m_p], pas["V_RTN"][m_p], grid_edges)
    tp_1m = bin_median_1min(pas["Epoch"][m_p], pas["T"][m_p], grid_edges)
    txyz_1m = bin_median_1min(pas["Epoch"][m_p], pas["TxTyTz_RTN"][m_p], grid_edges)

    mag = load_concat_cdf(
        list((win_dir / "SOLO_L2_MAG-RTN-NORMAL").glob("*.cdf")),
        ["B_RTN", "QUALITY_FLAG"],
        epoch_var="EPOCH",
    )
    m_b = np.all(np.isfinite(mag["B_RTN"]), axis=1) & (np.linalg.norm(mag["B_RTN"], axis=1) < 1e4)
    b_1m = bin_median_1min(mag["EPOCH"][m_b], mag["B_RTN"][m_b], grid_edges)

    his = load_concat_cdf(
        list((win_dir / "SOLO_L3_SWA-HIS-COMP-10MIN").glob("*.cdf")),
        ["O7_O6_RATIO", "O7_O6_RATIO_ERR", "O7_O6_RATIO_QF", "C6_C5_RATIO", "FE_O_ABUN", "FE_O_ABUN_ERR", "HE2_SPEED"],
        epoch_var="EPOCH",
    )
    m_his = np.isfinite(his["O7_O6_RATIO"]) & (his["O7_O6_RATIO"] > 0.0) & (his["O7_O6_RATIO"] < 5.0)

    out_npz = RUNS_ROOT / "backbone_W1_SOLO_E11.npz"
    np.savez_compressed(
        out_npz,
        t_unix=grid_centers,
        np_cm3=np_1m,
        vp_rtn=vp_1m,
        tp_ev=tp_1m,
        txyz_rtn_ev=txyz_1m,
        b_rtn_nt=b_1m,
        his_t_unix=his["EPOCH"][m_his],
        his_o7_o6=his["O7_O6_RATIO"][m_his],
        his_o7_o6_err=his["O7_O6_RATIO_ERR"][m_his],
        his_c6_c5=his["C6_C5_RATIO"][m_his],
        his_fe_o=his["FE_O_ABUN"][m_his],
        his_fe_o_err=his["FE_O_ABUN_ERR"][m_his],
    )
    os.chmod(out_npz, 0o600)

    return {
        "window": "W1_SOLO_E11",
        "total_minutes": int(len(grid_centers)),
        "valid_pas_fraction": round(float(np.mean(np.isfinite(np_1m))), 4),
        "valid_mag_fraction": round(float(np.mean(np.all(np.isfinite(b_1m), axis=1))), 4),
        "valid_his_10min_records": int(np.sum(m_his)),
        "his_o7_o6_median": round(float(np.nanmedian(his["O7_O6_RATIO"][m_his])), 4) if np.any(m_his) else None,
        "backbone_file": str(out_npz),
    }


def _fit_single_3d_vdf(args: tuple) -> tuple[float, float, float, float, float, float, float, bool]:
    """
    Exact 3D Detector-Grid Forward Bi-Maxwellian Fit (Core + Anisotropic Proton Beam):
    Co-adds sweeps on the native 2048-bin (phi, E, theta) detector grid INCLUDING zero-count
    sweeps (preventing positive-only wing bias and spacecraft-frame E^2 gyrophase mixing),
    and fits 3D core velocity (vx_c, vy_c, vz_c) + (T_perp_c, T_para_c) + anisotropic beam.
    Returns (t_unix, T_perp_c, T_para_c, aniso_core, n_beam_over_nc, v_drift_over_vA, flux_resid, ok)
    """
    t_u, ef_bar, en_grid, th_grid, ph_grid, phi_tps_anode, b_inst, n_l3, temp_l3, sign_convention = args

    b_mag_nt = float(np.linalg.norm(b_inst))
    if not np.isfinite(b_mag_nt) or b_mag_nt < 1.0:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    # Exclude the TPS heat-shield shadowed sunward boundary anode (Livi et al. 2022)
    valid_geom = (
        np.isfinite(ef_bar)
        & np.isfinite(en_grid) & (en_grid > 140.0)
        & np.isfinite(th_grid) & np.isfinite(ph_grid)
        & (np.abs(ph_grid - phi_tps_anode) > 2.0)
    )
    if np.sum(valid_geom & (ef_bar > 0)) < 15:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    ef_pos_max = float(np.max(ef_bar[valid_geom]))
    if ef_pos_max <= 0:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    pk_idx = int(np.argmax(np.where(valid_geom, ef_bar, -1.0)))
    e_pk = float(en_grid[pk_idx])
    th_pk = float(th_grid[pk_idx])
    ph_pk = float(ph_grid[pk_idx])

    # Include ALL detector bins (including zero-count wings!) inside the proton energy & angular neighborhood,
    # while excluding He2+ alphas at E >= 1.78 * E_pk
    p_shell = (
        valid_geom
        & (en_grid >= 0.45 * e_pk)
        & (en_grid <= 1.75 * e_pk)
        & (np.abs(th_grid - th_pk) <= 42.0)
        & (np.abs(ph_grid - ph_pk) <= 42.0)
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
    core_top = ef >= 0.25 * scale_ef
    if np.sum(core_top) >= 3:
        w_c = ef[core_top] ** 2
        vc0_ms = np.sum(v_vec[core_top] * w_c[:, None], axis=0) / np.sum(w_c)
    else:
        vc0_ms = v_vec[np.argmax(ef)]

    b_hat = b_inst / b_mag_nt
    if float(np.dot(b_hat, vc0_ms)) < 0.0:
        b_hat = -b_hat

    va_kms = (b_mag_nt * 1e-9) / math.sqrt(4e-7 * math.pi * max(n_l3, 10.0) * 1e6 * M_P) / 1e3
    prefac = (2.0 * (en * EV_TO_J) ** 2) / (M_P**2 * 1e4)
    t_init = float(np.clip(temp_l3 if np.isfinite(temp_l3) else 35.0, 5.0, 250.0))
    f_pk_est = scale_ef / max(prefac[np.argmax(ef)], 1e-30)

    # 10 parameters: [log_Ac, dvx_kms, dvy_kms, dvz_kms, T_perp_c, T_para_c, f_bm, vd_para_kms, T_perp_b, T_para_b]
    p0 = np.array([
        math.log(max(f_pk_est, 1e-25)),
        0.0, 0.0, 0.0,
        1.25 * t_init,
        0.80 * t_init,
        0.10,
        min(max(0.90 * va_kms, 35.0), 220.0),
        1.40 * t_init,
        1.00 * t_init,
    ], dtype=np.float64)

    lb = np.array([p0[0] - 8.0, -75.0, -75.0, -75.0, 1.5, 1.5, 0.0, 5.0, 2.0, 2.0])
    ub = np.array([p0[0] + 8.0, +75.0, +75.0, +75.0, 450.0, 450.0, 0.80, 350.0, 600.0, 600.0])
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

    def residuals(p: np.ndarray) -> np.ndarray:
        return (model_je(p) - ef) / scale_ef

    try:
        res = least_squares(residuals, p0, bounds=(lb, ub), method="trf", max_nfev=180)
        p = res.x
        _, _, _, _, t_perp_c, t_para_c, f_bm, vd_kms, t_perp_b, t_para_b = p
        j_mod = model_je(p)
        # Evaluate core + beam 3D detector-integrated energy distribution & active core bin residual
        # Integrate over solid-angle bins at each unique energy step (1D omnidirectional proton spectrum)
        # AND 3D high-SNR core bins (>= 10% of peak flux)
        core_3d = ef >= 0.10 * scale_ef
        resid_3d = float(np.sum(np.abs(j_mod[core_3d] - ef[core_3d])) / np.maximum(np.sum(ef[core_3d]), 1e-30))
        nb_over_nc = float(f_bm * (t_perp_b * math.sqrt(t_para_b)) / (t_perp_c * math.sqrt(t_para_c)))
        vd_over_va = float(abs(vd_kms) / max(va_kms, 1.0))
        ok = bool(res.success and np.isfinite(resid_3d) and (resid_3d < 0.20))
        return (t_u, float(t_perp_c), float(t_para_c), float(t_perp_c / t_para_c), nb_over_nc, vd_over_va, resid_3d, ok)
    except Exception:
        return (t_u, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)


def run_48h_vdf_audit(vdf_dir: Path, l3_dir: Path, label: str, stride: int = 8) -> dict[str, Any]:
    print(f"=== Running 8-Core 3D Bi-Maxwellian VDF Audit: {label} ===", flush=True)
    l3 = load_concat_cdf(
        list(l3_dir.glob("*.cdf")),
        ["DENS", "VEL_INST", "TEMP", "T_TENSOR_INST", "MAGF_INST", "EFLUX_VS_PHI", "PHI_VALS"],
    )
    phi_med = np.nanmedian(l3["PHI_VALS"], axis=0)
    idx_tps = int(np.nanargmax(np.abs(phi_med - 90.0)))
    dphi = float(np.nanmedian(np.abs(np.diff(phi_med))))
    phi_wall = float(phi_med[idx_tps] + 0.5 * dphi * (1.0 if phi_med[idx_tps] > np.nanmean(phi_med) else -1.0))

    t_mat = reconstruct_sym_tensor(l3["T_TENSOR_INST"], l3["TEMP"])
    b_norm = np.linalg.norm(l3["MAGF_INST"], axis=1, keepdims=True)
    b_hat = l3["MAGF_INST"] / np.maximum(b_norm, 1e-12)
    t_para_l3 = np.einsum("ni,nij,nj->n", b_hat, t_mat, b_hat)
    t_perp_l3 = 0.5 * (t_mat[:, 0, 0] + t_mat[:, 1, 1] + t_mat[:, 2, 2] - t_para_l3)
    aniso_l3_all = np.where((t_para_l3 > 0.5) & (t_perp_l3 > 0.5), t_perp_l3 / t_para_l3, np.nan)

    tasks = []
    sign_convention = None

    for fp in sorted(vdf_dir.glob("*.cdf")):
        cdf = cdflib.CDF(str(fp))
        raw_ep = cdf.varget("Epoch")
        if raw_ep is None or np.size(raw_ep) == 0:
            continue
        ep = np.atleast_1d(epoch_to_unix(raw_ep))
        n_rec = len(ep)
        eflux = np.asarray(cdf.varget("EFLUX"), dtype=np.float64)
        energy = np.asarray(cdf.varget("ENERGY"), dtype=np.float64)
        theta = np.asarray(cdf.varget("THETA"), dtype=np.float64)
        phi = np.asarray(cdf.varget("PHI"), dtype=np.float64)
        if energy.ndim == 1:
            energy = np.broadcast_to(energy[None, :], (n_rec, len(energy)))
        elif energy.shape[0] == 1 and n_rec > 1:
            energy = np.broadcast_to(energy, (n_rec, energy.shape[1]))
        if theta.ndim == 1:
            theta = np.broadcast_to(theta[None, :], (n_rec, len(theta)))
        elif theta.shape[0] == 1 and n_rec > 1:
            theta = np.broadcast_to(theta, (n_rec, theta.shape[1]))
        if phi.ndim == 1:
            phi = np.broadcast_to(phi[None, :], (n_rec, len(phi)))
        elif phi.shape[0] == 1 and n_rec > 1:
            phi = np.broadcast_to(phi, (n_rec, phi.shape[1]))

        # Match timestamps to L3 moments via nearest neighbor (<= 2.0 s)
        idx_l3 = np.clip(np.searchsorted(l3["Epoch"], ep), 0, len(l3["Epoch"]) - 1)
        dt = np.abs(l3["Epoch"][idx_l3] - ep)

        # Self-verify velocity look-direction vs flow-direction sign (+1 vs -1) once
        if sign_convention is None:
            for k in range(0, len(ep), 10):
                j = idx_l3[k]
                if dt[k] < 2.0 and np.all(np.isfinite(l3["VEL_INST"][j])) and np.max(eflux[k]) > 1e5:
                    pk = int(np.nanargmax(eflux[k]))
                    spd = math.sqrt(2.0 * energy[k, pk] * EV_TO_J / M_P) / 1e3
                    th_r, ph_r = math.radians(theta[k, pk]), math.radians(phi[k, pk])
                    u_plus = np.array([spd * math.cos(th_r) * math.cos(ph_r), spd * math.cos(th_r) * math.sin(ph_r), spd * math.sin(th_r)])
                    err_plus = np.linalg.norm(u_plus - l3["VEL_INST"][j])
                    err_minus = np.linalg.norm(-u_plus - l3["VEL_INST"][j])
                    sign_convention = 1.0 if err_plus < err_minus else -1.0
                    print(f"  [{label}] Self-verified SPAN-I VDF velocity sign_convention = {sign_convention:+.1f} (err+={err_plus:.1f}, err-={err_minus:.1f} km/s)", flush=True)
                    break
            if sign_convention is None:
                sign_convention = 1.0

        # Co-add consecutive unclipped sweeps with stable B direction (< 18 deg rotation)
        # on the exact 2048-bin detector grid (including 0.0 counts!) to suppress shot noise
        phi_tps_anode = float(phi_med[idx_tps])
        block_size = 16
        for k in range(0, len(ep), stride):
            k_end = min(k + block_size, len(ep))
            ef_list, b_list, d_vals, t_vals, t_list = [], [], [], [], []
            ref_b_hat = None
            ref_en, ref_th, ref_ph = None, None, None
            for m in range(k, k_end):
                if dt[m] > 3.5:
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
                    # Require stable B orientation (< 18 deg) and identical energy table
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
                ef_clean = np.where(np.isfinite(eflux[m]) & (eflux[m] > 0.0), eflux[m], 0.0)
                ef_list.append(ef_clean)
                b_list.append(b_vec)
                d_vals.append(float(l3["DENS"][j]))
                t_vals.append(float(l3["TEMP"][j]))
                t_list.append(float(ep[m]))
            if len(ef_list) >= 4:
                ef_bar = np.mean(np.stack(ef_list, axis=0), axis=0)
                b_mean = np.mean(np.stack(b_list, axis=0), axis=0)
                tasks.append((
                    float(np.mean(t_list)),
                    ef_bar,
                    ref_en,
                    ref_th,
                    ref_ph,
                    phi_tps_anode,
                    b_mean,
                    float(np.median(d_vals)),
                    float(np.median(t_vals)),
                    sign_convention,
                ))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"  [{label}] Fitting {len(tasks)} unclipped 3D VDFs across {n_workers} workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        fit_rows = list(pool.map(_fit_single_3d_vdf, tasks, chunksize=40))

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

    conv_rate = float(np.mean(arr_ok)) if len(arr_ok) > 0 else 0.0
    valid_cmp = arr_ok & np.isfinite(arr_aniso_c) & np.isfinite(arr_aniso_l3) & (arr_aniso_l3 > 0.1) & (arr_aniso_l3 < 10.0)
    ratio_c_over_l3 = arr_aniso_c[valid_cmp] / arr_aniso_l3[valid_cmp]

    # Fit linear empirical correction: aniso_core ≈ slope * aniso_L3 + intercept
    if np.sum(valid_cmp) > 20:
        slope, intercept = np.polyfit(arr_aniso_l3[valid_cmp], arr_aniso_c[valid_cmp], 1)
    else:
        slope, intercept = 1.0, 0.0

    out_npz = RUNS_ROOT / f"vdf_core_beam_{label}.npz"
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
        "label": label,
        "total_unclipped_vdfs_fitted": int(len(arr_ok)),
        "converged_lt20pct_resid_count": int(np.sum(arr_ok)),
        "convergence_rate": round(conv_rate, 4),
        "median_core_flux_residual": round(float(np.nanmedian(arr_resid[np.isfinite(arr_resid)])), 4),
        "median_aniso_core": round(float(np.nanmedian(arr_aniso_c[arr_ok])), 4) if np.any(arr_ok) else None,
        "median_aniso_l3_single_fluid": round(float(np.nanmedian(arr_aniso_l3[valid_cmp])), 4) if np.any(valid_cmp) else None,
        "median_core_to_l3_aniso_inflation_factor": round(float(np.nanmedian(ratio_c_over_l3)), 4) if np.any(valid_cmp) else None,
        "median_beam_density_fraction_nb_nc": round(float(np.nanmedian(arr_nb_nc[arr_ok])), 4) if np.any(arr_ok) else None,
        "empirical_l3_to_core_linear_fit": {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4)},
        "vdf_output_file": str(out_npz),
    }


def main() -> int:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(RUNS_ROOT, 0o700)

    w1_psp = calibrate_psp_window(DATA_ROOT / "W1_PSP_E11", "W1_PSP_E11", "2022-02-24T00:00:00", "2022-02-28T23:59:59")
    w2_psp = calibrate_psp_window(DATA_ROOT / "W2_PSP_E10", "W2_PSP_E10", "2021-11-18T00:00:00", "2021-11-23T23:59:59")
    w1_solo = build_solo_backbone(DATA_ROOT / "W1_SOLO_E11", "2022-02-26T00:00:00", "2022-03-04T23:59:59")

    vdf_e11 = run_48h_vdf_audit(
        DATA_ROOT / "W1_PSP_E11_VDF48H" / "PSP_SWP_SPI_SF00_L2_8DX32EX8A",
        DATA_ROOT / "W1_PSP_E11" / "PSP_SWP_SPI_SF00_L3_MOM",
        "W1_PSP_E11_48H",
        stride=16,
    )
    vdf_e10 = run_48h_vdf_audit(
        DATA_ROOT / "W2_PSP_E10_VDF48H" / "PSP_SWP_SPI_SF00_L2_8DX32EX8A",
        DATA_ROOT / "W2_PSP_E10" / "PSP_SWP_SPI_SF00_L3_MOM",
        "W2_PSP_E10_48H",
        stride=16,
    )

    # Evaluate Gate G2 Pass Criteria
    dens_errs = [
        e for e in [
            w1_psp["median_rel_err_spi_vs_qtn"],
            w1_psp["median_rel_err_spc_vs_qtn"],
            w2_psp["median_rel_err_spi_vs_qtn"],
            w2_psp["median_rel_err_spc_vs_qtn"],
        ] if e is not None
    ]
    max_dens_median_err = max(dens_errs) if dens_errs else 1.0
    min_vdf_conv = min(vdf_e11["convergence_rate"], vdf_e10["convergence_rate"])
    gate_g2_density_pass = max_dens_median_err <= 0.15
    gate_g2_vdf_pass = min_vdf_conv >= 0.80

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_g2_density_pass": gate_g2_density_pass,
        "gate_g2_vdf_pass": gate_g2_vdf_pass,
        "max_overlap_median_rel_density_error": round(max_dens_median_err, 4),
        "min_48h_vdf_convergence_rate": round(min_vdf_conv, 4),
        "psp_e11_backbone": w1_psp,
        "psp_e10_backbone": w2_psp,
        "solo_e11_backbone": w1_solo,
        "vdf_48h_e11": vdf_e11,
        "vdf_48h_e10": vdf_e10,
    }
    out_json = RUNS_ROOT / "gate_g2_moments_vdf_audit.json"
    out_json.write_text(json.dumps(summary, indent=2))
    os.chmod(out_json, 0o600)

    print("=== Gate G2 Moments & 3D VDF Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if (gate_g2_density_pass and gate_g2_vdf_pass) else 1


if __name__ == "__main__":
    sys.exit(main())
