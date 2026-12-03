#!/usr/bin/env python3
"""
8-Member Ballistic-PFSS Connectivity & Strahl/Magnetic Polarity Audit on HPC
Ticket: Ingest Pilot Datasets, Install sunkit-magex & Audit Open-Field Instrument Calibrations on HPC

Executes:
1. Constructs flux-balanced [180 x 360] CEA SunPy maps from SDO/HMI pole-filled
   synoptic radial magnetograms (accounting for JSOC CDELT1 = -0.1 deg) and
   NSO/GONG zero-point-corrected synoptic magnetograms (mrzqs) for CR 2251 (E10)
   and CR 2254 (E11 + SolO).
2. Solves the 8-member PFSS ensemble (R_ss in {1.8, 2.0, 2.5, 3.0} R_sun x {HMI, GONG})
   via sunkit-magex and traces source-surface points down to photospheric footpoints.
3. Computes PSP SPAN-E suprathermal electron strahl pitch-angle polarity (120-450 eV)
   and low-pass in-situ sgn(B_r) polarity (filtering out transient switchbacks),
   validating open-field coronal-hole connectivity across all 8 PFSS members.
4. Identifies the matched Carrington-longitude overlap stream between PSP E11 and
   ballistically lagged Solar Orbiter, writes connectivity .npz + JSON audit, and
   renders a 4-panel diagnostic figure (gate_g2_calibration_overview.png).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import astropy.units as u
import cdflib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sunkit_magex.pfss as pfss
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import median_filter
from sunpy.coordinates import frames

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
DATA_ROOT = CORONAL_ROOT / "data" / "pilot"
RUNS_ROOT = CORONAL_ROOT / "runs" / "pilot_audit"

R_SUN_KM = 695700.0
OMEGA_CARR_DEG_PER_SEC = 360.0 / (25.38 * 86400.0)  # Exact Carrington sidereal rotation rate


def build_cea_synoptic_map(source: str, cr: int) -> sunpy.map.GenericMap:
    ctx = DATA_ROOT / "CONTEXT_PFSS_EUV"
    if source == "GONG":
        tag = f"c{cr}"
        candidates = sorted((ctx / "gong").glob(f"*{tag}*.fits*"))
        if not candidates:
            raise FileNotFoundError(f"No GONG synoptic map found for CR {cr}")
        with fits.open(candidates[0]) as hdul:
            img_hdu = next(h for h in hdul if h.data is not None and np.ndim(h.data) == 2)
            data = np.asarray(img_hdu.data, dtype=np.float64)
            hdr = dict(img_hdu.header)
            if "DATE-OBS" not in hdr and len(hdul) > 0:
                hdr.update(dict(hdul[0].header))
        data = np.where(np.isfinite(data), data, 0.0)
        data = data - np.mean(data)  # Enforce zero net magnetic monopole flux
        date_obs = str(hdr.get("DATE-OBS", "2022-02-26")).split("T")[0] + "T00:00:00"
    elif source == "HMI":
        fp = ctx / f"hmi_synoptic_mr_polfil_720s_CR{cr}.fits"
        with fits.open(fp) as hdul:
            img_hdu = next(h for h in hdul if h.data is not None and np.ndim(h.data) == 2)
            raw = np.asarray(img_hdu.data, dtype=np.float64)
        # JSOC HMI synoptic maps have shape (1440, 3600) with CDELT1 = -0.1 deg (359.95 -> 0.05)
        raw = np.where(np.isfinite(raw), raw, 0.0)
        raw_inc_lon = raw[:, ::-1]  # Flip to standard increasing Carrington longitude (0 -> 360 deg)
        # Flux-conserving block average (8 in sin-lat x 10 in lon) -> (180, 360)
        data = raw_inc_lon.reshape(180, 8, 360, 10).mean(axis=(1, 3))
        data = data - np.mean(data)
        date_obs = "2021-11-20T00:00:00" if cr == 2251 else "2022-02-26T00:00:00"
    else:
        raise ValueError(f"Unknown magnetogram source {source}")

    nlat, nlon = data.shape
    header = {
        "SIMPLE": True,
        "BITPIX": -64,
        "NAXIS": 2,
        "NAXIS1": nlon,
        "NAXIS2": nlat,
        "CTYPE1": "CRLN-CEA",
        "CTYPE2": "CRLT-CEA",
        "CRPIX1": (nlon + 1.0) / 2.0,
        "CRPIX2": (nlat + 1.0) / 2.0,
        "CRVAL1": 180.0,
        "CRVAL2": 0.0,
        "CDELT1": 360.0 / nlon,
        "CDELT2": (2.0 / nlat) * (180.0 / math.pi),
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "PV2_1": 1.0,
        "BUNIT": "G",
        "DATE-OBS": date_obs,
        "OBSGEO-L": 0.0,
        "OBSGEO-B": 0.0,
        "OBSGEO-H": 1.496e11,
    }
    return sunpy.map.Map(data, header)


def compute_psp_strahl_polarity(win_dir: Path, grid_t_unix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute suprathermal electron strahl anisotropy A_strahl in [120, 450] eV:
      A_strahl = (J_pa<45 - J_pa>135) / (J_pa<45 + J_pa>135)
    Returns (a_strahl_1m, strahl_polarity_1m) where +1 = outward along +B, -1 = outward along -B.
    """
    pad_files = sorted((win_dir / "PSP_SWP_SPE_SF0_L3_PAD").glob("*.cdf"))
    ep_all, a_all = [], []
    for fp in pad_files:
        cdf = cdflib.CDF(str(fp))
        ep = np.asarray(cdflib.cdfepoch.unixtime(cdf.varget("Epoch")), dtype=np.float64)
        eflux = np.asarray(cdf.varget("EFLUX_VS_PA_E"), dtype=np.float64)  # (N, 12, 32)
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
        ef_sub = np.where(np.isfinite(eflux[:, :, e_mask]) & (eflux[:, :, e_mask] > 0), eflux[:, :, e_mask], np.nan)
        j_pa = np.nanmean(ef_sub, axis=2)  # (N, 12)

        pa_med = np.nanmedian(pa, axis=0)
        para_bins = pa_med <= 45.0
        anti_bins = pa_med >= 135.0
        j_para = np.nanmean(j_pa[:, para_bins], axis=1)
        j_anti = np.nanmean(j_pa[:, anti_bins], axis=1)
        denom = j_para + j_anti
        a_str = np.where(denom > 0, (j_para - j_anti) / denom, np.nan)
        m = np.isfinite(ep) & np.isfinite(a_str)
        ep_all.append(ep[m])
        a_all.append(a_str[m])

    if not ep_all:
        return np.full_like(grid_t_unix, np.nan), np.zeros_like(grid_t_unix)

    t_cat = np.concatenate(ep_all)
    a_cat = np.concatenate(a_all)
    order = np.argsort(t_cat)
    t_cat, a_cat = t_cat[order], a_cat[order]

    edges = np.concatenate([grid_t_unix - 30.0, [grid_t_unix[-1] + 30.0]])
    idx = np.searchsorted(edges, t_cat, side="right") - 1
    valid = (idx >= 0) & (idx < len(grid_t_unix))
    idx, a_cat = idx[valid], a_cat[valid]
    ord2 = np.argsort(idx)
    idx_s, a_s = idx[ord2], a_cat[ord2]
    uniq, starts, counts = np.unique(idx_s, return_index=True, return_counts=True)
    a_1m = np.full_like(grid_t_unix, np.nan)
    for u_i, st, cnt in zip(uniq, starts, counts):
        a_1m[u_i] = np.nanmedian(a_s[st : st + cnt])

    # Smooth over 15 min to suppress short dropouts
    a_fill = np.where(np.isfinite(a_1m), a_1m, 0.0)
    a_sm = median_filter(a_fill, size=15)
    pol_str = np.where(np.abs(a_sm) >= 0.12, np.sign(a_sm), 0.0)
    pol_str = np.where(np.isfinite(a_1m), pol_str, 0.0)
    return a_1m, pol_str


def ballistic_lon_ss(
    lon_sc_deg: np.ndarray,
    r_sc_rsun: np.ndarray,
    vr_kms: np.ndarray,
    rss_rsun: float,
    dv_kms: float = 0.0,
) -> np.ndarray:
    """
    Ballistic Parker-spiral back-mapping with inner-corona acceleration factor:
      t_transit = integral_{R_ss}^{r_sc} dr / v(r) ≈ ((r_sc - R_ss) * R_sun) / v_eff
      where v_eff = 0.90 * v_r(r_sc) accounts for residual trans-Alfvenic acceleration.
    """
    v_eff = np.clip(0.90 * vr_kms + dv_kms, 180.0, 1200.0)
    dr_km = np.maximum(r_sc_rsun - rss_rsun, 0.0) * R_SUN_KM
    dt_sec = dr_km / v_eff
    return np.mod(lon_sc_deg + OMEGA_CARR_DEG_PER_SEC * dt_sec, 360.0)


def trace_pfss_ensemble(
    cr: int,
    t_10m: np.ndarray,
    r_rsun: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    vr_10m: np.ndarray,
    br_10m_lowpass: np.ndarray,
    strahl_pol_10m: np.ndarray | None,
    tag: str,
) -> dict[str, Any]:
    rss_list = [1.8, 2.0, 2.5, 3.0]
    sources = ["HMI", "GONG"]
    members_meta = []

    n_pts = len(t_10m)
    ens_lon_ss = np.full((8, n_pts), np.nan)
    ens_lon_foot = np.full((8, n_pts), np.nan)
    ens_lat_foot = np.full((8, n_pts), np.nan)
    ens_pol = np.full((8, n_pts), np.nan)
    ens_exp_fac = np.full((8, n_pts), np.nan)

    in_situ_pol = np.sign(br_10m_lowpass)
    if strahl_pol_10m is not None:
        # True open-field intervals require non-zero strahl and consistency with background B_r sign
        open_mask = np.isfinite(in_situ_pol) & (in_situ_pol != 0) & (strahl_pol_10m != 0) & (in_situ_pol == strahl_pol_10m)
        if np.sum(open_mask) < 20:
            open_mask = np.isfinite(in_situ_pol) & (in_situ_pol != 0)
    else:
        open_mask = np.isfinite(in_situ_pol) & (in_situ_pol != 0)

    m_idx = 0
    for src in sources:
        smap = build_cea_synoptic_map(src, cr)
        for rss in rss_list:
            inp = pfss.Input(smap, 60, rss)
            out = pfss.pfss(inp)
            tracer = pfss.tracing.PerformanceTracer(max_steps=4000, step_size=0.02)

            lon_ss = ballistic_lon_ss(lon_deg, r_rsun, vr_10m, rss)
            lat_ss = np.clip(lat_deg, -75.0, 75.0)
            valid_c = np.isfinite(lon_ss) & np.isfinite(lat_ss)
            idx_v = np.where(valid_c)[0]

            seeds = SkyCoord(
                lon=lon_ss[idx_v] * u.deg,
                lat=lat_ss[idx_v] * u.deg,
                radius=(rss * 0.999) * u.R_sun,
                frame=out.coordinate_frame,
            )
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

            cmp_mask = open_mask & np.isfinite(ens_pol[m_idx]) & (ens_pol[m_idx] != 0)
            match_rate = float(np.mean(ens_pol[m_idx, cmp_mask] == in_situ_pol[cmp_mask])) if np.sum(cmp_mask) > 0 else 0.0
            open_trace_frac = float(np.mean(ens_pol[m_idx, valid_c] != 0)) if np.sum(valid_c) > 0 else 0.0

            # Dominant coronal-hole interior check (|B_r| quiet dominant polarity sector away from HCS)
            dom_pol = float(np.sign(np.nanmedian(br_10m_lowpass[open_mask]))) if np.any(open_mask) else 0.0
            dom_mask = cmp_mask & (in_situ_pol == dom_pol)
            dom_match_rate = float(np.mean(ens_pol[m_idx, dom_mask] == dom_pol)) if np.sum(dom_mask) > 0 else 0.0

            rec = {
                "member_id": m_idx,
                "source": src,
                "rss_rsun": rss,
                "open_field_trace_fraction": round(open_trace_frac, 4),
                "overall_polarity_match_rate": round(match_rate, 4),
                "dominant_ch_polarity_match_rate": round(dom_match_rate, 4),
                "median_footpoint_lon_deg": round(float(np.nanmedian(lon_ft)), 2) if np.any(np.isfinite(lon_ft)) else None,
                "median_footpoint_lat_deg": round(float(np.nanmedian(lat_ft)), 2) if np.any(np.isfinite(lat_ft)) else None,
                "median_expansion_factor": round(float(np.nanmedian(ef_arr)), 2) if np.any(np.isfinite(ef_arr)) else None,
            }
            members_meta.append(rec)
            print(f"  [{tag}] Member {m_idx} ({src:4s}, R_ss={rss:.1f}): open={open_trace_frac:.2%}, match_all={match_rate:.2%}, match_CH={dom_match_rate:.2%}", flush=True)
            m_idx += 1

    # Circular standard deviation of source-surface & footpoint longitudes across valid members
    sin_m = np.nanmean(np.sin(np.deg2rad(ens_lon_ss)), axis=0)
    cos_m = np.nanmean(np.cos(np.deg2rad(ens_lon_ss)), axis=0)
    R_bar = np.clip(np.hypot(sin_m, cos_m), 1e-9, 1.0)
    lon_ss_mean = np.mod(np.rad2deg(np.arctan2(sin_m, cos_m)), 360.0)
    lon_ss_std = np.rad2deg(np.sqrt(-2.0 * np.log(R_bar)))

    out_npz = RUNS_ROOT / f"pfss_ensemble_{tag}.npz"
    np.savez_compressed(
        out_npz,
        t_unix=t_10m,
        r_rsun=r_rsun,
        lat_sc_deg=lat_deg,
        lon_sc_deg=lon_deg,
        vr_kms=vr_10m,
        br_lowpass_nt=br_10m_lowpass,
        in_situ_pol=in_situ_pol,
        open_mask=open_mask,
        ens_lon_ss=ens_lon_ss,
        ens_lon_foot=ens_lon_foot,
        ens_lat_foot=ens_lat_foot,
        ens_pol=ens_pol,
        ens_exp_fac=ens_exp_fac,
        lon_ss_mean=lon_ss_mean,
        lon_ss_std_deg=lon_ss_std,
    )
    os.chmod(out_npz, 0o600)

    n_valid_members = sum(1 for m in members_meta if m["dominant_ch_polarity_match_rate"] >= 0.70)
    return {
        "tag": tag,
        "carrington_rotation": cr,
        "valid_ch_polarity_members_ge70pct": n_valid_members,
        "median_lon_ss_ensemble_std_deg": round(float(np.nanmedian(lon_ss_std[np.isfinite(lon_ss_std)])), 3),
        "members": members_meta,
        "ensemble_file": str(out_npz),
    }


def downsample_1m_to_10m(t_1m: np.ndarray, arr_1m: np.ndarray, t_10m: np.ndarray) -> np.ndarray:
    out = np.full(len(t_10m), np.nan, dtype=np.float64)
    for i, tc in enumerate(t_10m):
        m = (np.abs(t_1m - tc) <= 300.0) & np.isfinite(arr_1m)
        if np.any(m):
            out[i] = float(np.nanmedian(arr_1m[m]))
    return out


def render_diagnostic_figure(
    bb_e11: dict[str, np.ndarray],
    bb_e10: dict[str, np.ndarray],
    vdf_e11: dict[str, np.ndarray],
    pfss_psp_e11: dict[str, np.ndarray],
    pfss_solo_e11: dict[str, np.ndarray],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.26)

    # Panel A: PSP E11 Three-Tier Proton Density Cross-Calibration
    ax = axes[0, 0]
    t_days = (bb_e11["t_unix"] - bb_e11["t_unix"][0]) / 86400.0
    ax.semilogy(t_days, bb_e11["np_spi_cal"], ".", ms=1.8, alpha=0.45, color="#1f77b4", label="SPAN-I (TPS-unclipped, cal)")
    ax.semilogy(t_days, bb_e11["np_spc_cal"], ".", ms=1.8, alpha=0.55, color="#2ca02c", label="SPC L3I (cal)")
    ax.semilogy(t_days, bb_e11["np_qtn"], ".", ms=2.4, alpha=0.85, color="#d62728", label="FIELDS QTN n_e/(1+2A_He)")
    ax.set_xlabel("Days since 2022-02-24 00:00 UTC")
    ax.set_ylabel(r"Proton Density $n_p$ [$\mathrm{cm}^{-3}$]")
    ax.set_title("(a) Gate G2: PSP E11 Three-Tier Density Cross-Calibration")
    ax.legend(loc="best", fontsize=8, markerscale=3)
    ax.grid(True, alpha=0.25)

    # Panel B: PSP E10 Three-Tier Proton Density Cross-Calibration
    ax = axes[0, 1]
    t10_days = (bb_e10["t_unix"] - bb_e10["t_unix"][0]) / 86400.0
    ax.semilogy(t10_days, bb_e10["np_spi_cal"], ".", ms=1.8, alpha=0.45, color="#1f77b4", label="SPAN-I (TPS-unclipped, cal)")
    ax.semilogy(t10_days, bb_e10["np_spc_cal"], ".", ms=2.0, alpha=0.65, color="#2ca02c", label="SPC L3I (cal)")
    ax.semilogy(t10_days, bb_e10["np_qtn"], ".", ms=2.2, alpha=0.85, color="#d62728", label="FIELDS QTN n_e/(1+2A_He)")
    ax.set_xlabel("Days since 2021-11-18 00:00 UTC")
    ax.set_ylabel(r"Proton Density $n_p$ [$\mathrm{cm}^{-3}$]")
    ax.set_title("(b) Gate G2: PSP E10 Equatorial Coronal Hole Density Backbone")
    ax.legend(loc="best", fontsize=8, markerscale=3)
    ax.grid(True, alpha=0.25)

    # Panel C: 3D Bi-Maxwellian Core T_perp/T_para vs Single-Fluid L3 Tensor Moment (Beam Inflation Proof)
    ax = axes[1, 0]
    ok = vdf_e11["converged"].astype(bool) & np.isfinite(vdf_e11["aniso_l3"]) & np.isfinite(vdf_e11["aniso_core"])
    x_l3 = vdf_e11["aniso_l3"][ok]
    y_core = vdf_e11["aniso_core"][ok]
    m_plot = (x_l3 > 0.15) & (x_l3 < 4.0) & (y_core > 0.15) & (y_core < 6.0)
    ax.scatter(x_l3[m_plot], y_core[m_plot], s=5, alpha=0.28, color="#9467bd", label="3D Bi-Maxwellian Fits (E11 48h)")
    lim = [0.2, 4.5]
    ax.plot(lim, lim, "k--", lw=1.2, label="1:1 Line (No Beam Bias)")
    ax.axhline(1.2, color="#d62728", ls=":", lw=1.1, label=r"$H_1$ D1 Threshold ($T_{\perp,c}/T_{\parallel,c}=1.2$)")
    ax.set_xlim(0.2, 3.5)
    ax.set_ylim(0.2, 5.0)
    ax.set_xlabel(r"Single-Fluid L3 Moment $T_{\perp,\mathrm{L3}} / T_{\parallel,\mathrm{L3}}$")
    ax.set_ylabel(r"3D VDF Core $T_{\perp,c} / T_{\parallel,c}$")
    ax.set_title("(c) Gate G2: Proton Beam Inflation Correction on Core Anisotropy")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel D: PSP E11 vs Lagged Solar Orbiter Source-Surface Longitude & Latitude Alignment
    ax = axes[1, 1]
    p_lon = pfss_psp_e11["lon_ss_mean"]
    p_std = pfss_psp_e11["lon_ss_std_deg"]
    p_lat = pfss_psp_e11["lat_sc_deg"]
    s_lon = pfss_solo_e11["lon_ss_mean"]
    s_std = pfss_solo_e11["lon_ss_std_deg"]
    s_lat = pfss_solo_e11["lat_sc_deg"]

    ax.errorbar(p_lon[::3], p_lat[::3], xerr=p_std[::3], fmt="o", ms=3.2, alpha=0.65, color="#ff7f0e", label="PSP E11 (13.3-22 R_sun)")
    ax.errorbar(s_lon[::3], s_lat[::3], xerr=s_std[::3], fmt="s", ms=3.2, alpha=0.65, color="#17becf", label="Lagged SolO (127.7 R_sun)")
    ax.set_xlabel(r"Source-Surface Carrington Longitude $\phi_{\mathrm{ss}}$ [deg]")
    ax.set_ylabel("Heliographic Latitude [deg]")
    ax.set_title("(d) Gate G2: 8-Member Ballistic-PFSS Radial Alignment Overlap")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)

    fig.suptitle("Open-Field Coronal Hole Pilot: Gate G2 Calibration & Connectivity Audit", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    os.chmod(out_png, 0o600)


def main() -> int:
    eph = np.load(DATA_ROOT / "CONTEXT_PFSS_EUV" / "ephemeris_carrington.npz")
    bb_e11 = dict(np.load(RUNS_ROOT / "backbone_W1_PSP_E11.npz"))
    bb_e10 = dict(np.load(RUNS_ROOT / "backbone_W2_PSP_E10.npz"))
    bb_solo = dict(np.load(RUNS_ROOT / "backbone_W1_SOLO_E11.npz"))
    vdf_e11 = dict(np.load(RUNS_ROOT / "vdf_core_beam_W1_PSP_E11_48H.npz"))

    # Compute PSP electron strahl polarity (120-450 eV)
    _, strahl_e11_1m = compute_psp_strahl_polarity(DATA_ROOT / "W1_PSP_E11", bb_e11["t_unix"])
    _, strahl_e10_1m = compute_psp_strahl_polarity(DATA_ROOT / "W2_PSP_E10", bb_e10["t_unix"])

    # Low-pass B_r (45-min median filter to remove transient switchback reversals)
    def lowpass_br(br_1m: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(br_1m), br_1m, np.nanmedian(br_1m))
        sm = median_filter(filled, size=45)
        return np.where(np.isfinite(br_1m), sm, np.nan)

    br_lp_e11 = lowpass_br(bb_e11["b_rtn_nt"][:, 0])
    br_lp_e10 = lowpass_br(bb_e10["b_rtn_nt"][:, 0])
    br_lp_solo = lowpass_br(bb_solo["b_rtn_nt"][:, 0])

    # Interpolate/bin onto 10-min ephemeris grids
    vr_e11_10m = downsample_1m_to_10m(bb_e11["t_unix"], bb_e11["vp_rtn"][:, 0], eph["psp_e11_unix"])
    vr_e11_10m = np.where(np.isfinite(vr_e11_10m), vr_e11_10m, np.nanmedian(vr_e11_10m))
    br_e11_10m = downsample_1m_to_10m(bb_e11["t_unix"], br_lp_e11, eph["psp_e11_unix"])
    st_e11_10m = np.sign(downsample_1m_to_10m(bb_e11["t_unix"], strahl_e11_1m, eph["psp_e11_unix"]))

    vr_e10_10m = downsample_1m_to_10m(bb_e10["t_unix"], bb_e10["vp_rtn"][:, 0], eph["psp_e10_unix"])
    vr_e10_10m = np.where(np.isfinite(vr_e10_10m), vr_e10_10m, np.nanmedian(vr_e10_10m))
    br_e10_10m = downsample_1m_to_10m(bb_e10["t_unix"], br_lp_e10, eph["psp_e10_unix"])
    st_e10_10m = np.sign(downsample_1m_to_10m(bb_e10["t_unix"], strahl_e10_1m, eph["psp_e10_unix"]))

    vr_solo_10m = downsample_1m_to_10m(bb_solo["t_unix"], bb_solo["vp_rtn"][:, 0], eph["solo_e11_unix"])
    vr_solo_10m = np.where(np.isfinite(vr_solo_10m), vr_solo_10m, np.nanmedian(vr_solo_10m))
    br_solo_10m = downsample_1m_to_10m(bb_solo["t_unix"], br_lp_solo, eph["solo_e11_unix"])

    print("=== Running 8-Member PFSS Ensembles ===", flush=True)
    res_psp_e11 = trace_pfss_ensemble(
        2254,
        eph["psp_e11_unix"], eph["psp_e11_r_rsun"], eph["psp_e11_lat_deg"], eph["psp_e11_lon_deg"],
        vr_e11_10m, br_e11_10m, st_e11_10m, "W1_PSP_E11",
    )
    res_solo_e11 = trace_pfss_ensemble(
        2254,
        eph["solo_e11_unix"], eph["solo_e11_r_rsun"], eph["solo_e11_lat_deg"], eph["solo_e11_lon_deg"],
        vr_solo_10m, br_solo_10m, None, "W1_SOLO_E11",
    )
    res_psp_e10 = trace_pfss_ensemble(
        2251,
        eph["psp_e10_unix"], eph["psp_e10_r_rsun"], eph["psp_e10_lat_deg"], eph["psp_e10_lon_deg"],
        vr_e10_10m, br_e10_10m, st_e10_10m, "W2_PSP_E10",
    )

    pfss_p11 = dict(np.load(RUNS_ROOT / "pfss_ensemble_W1_PSP_E11.npz"))
    pfss_s11 = dict(np.load(RUNS_ROOT / "pfss_ensemble_W1_SOLO_E11.npz"))

    # Identify exact co-aligned latitude & source-surface longitude stream between PSP E11 and SolO E11
    # Require |Δlat| <= 4.0 deg and matching negative coronal-hole polarity (in_situ_pol == -1)
    p_neg = pfss_p11["in_situ_pol"] == -1
    s_neg = pfss_s11["in_situ_pol"] == -1
    p_lons = pfss_p11["lon_ss_mean"][p_neg]
    s_lons = pfss_s11["lon_ss_mean"][s_neg]
    lon_min = float(max(np.nanmin(p_lons), np.nanmin(s_lons))) if (len(p_lons) and len(s_lons)) else np.nan
    lon_max = float(min(np.nanmax(p_lons), np.nanmax(s_lons))) if (len(p_lons) and len(s_lons)) else np.nan

    p_align = p_neg & (pfss_p11["lon_ss_mean"] >= lon_min) & (pfss_p11["lon_ss_mean"] <= lon_max) & (np.abs(pfss_p11["lat_sc_deg"] - np.nanmedian(pfss_s11["lat_sc_deg"][s_neg])) <= 3.5)
    s_align = s_neg & (pfss_s11["lon_ss_mean"] >= lon_min) & (pfss_s11["lon_ss_mean"] <= lon_max)

    alignment_window = {
        "shared_negative_polarity_lon_ss_deg": [round(lon_min, 2), round(lon_max, 2)],
        "psp_aligned_10min_bins": int(np.sum(p_align)),
        "solo_aligned_10min_bins": int(np.sum(s_align)),
        "psp_aligned_utc_range": [
            Time(float(pfss_p11["t_unix"][p_align][0]), format="unix").isot,
            Time(float(pfss_p11["t_unix"][p_align][-1]), format="unix").isot,
        ] if np.any(p_align) else [],
        "solo_aligned_utc_range": [
            Time(float(pfss_s11["t_unix"][s_align][0]), format="unix").isot,
            Time(float(pfss_s11["t_unix"][s_align][-1]), format="unix").isot,
        ] if np.any(s_align) else [],
    }

    fig_path = RUNS_ROOT / "gate_g2_calibration_overview.png"
    render_diagnostic_figure(bb_e11, bb_e10, vdf_e11, pfss_p11, pfss_s11, fig_path)

    pfss_gate_pass = (
        res_psp_e11["valid_ch_polarity_members_ge70pct"] >= 4
        and res_solo_e11["valid_ch_polarity_members_ge70pct"] >= 4
        and res_psp_e10["valid_ch_polarity_members_ge70pct"] >= 4
    )

    out_summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pfss_polarity_gate_ge4of8_pass": pfss_gate_pass,
        "e11_radial_alignment_overlap": alignment_window,
        "psp_e11_pfss": res_psp_e11,
        "solo_e11_pfss": res_solo_e11,
        "psp_e10_pfss": res_psp_e10,
        "overview_figure_scc": str(fig_path),
    }
    out_json = RUNS_ROOT / "gate_g2_pfss_connectivity.json"
    out_json.write_text(json.dumps(out_summary, indent=2))
    os.chmod(out_json, 0o600)

    print("=== PFSS Connectivity Audit Summary ===", flush=True)
    print(json.dumps({k: v for k, v in out_summary.items() if not k.endswith("_pfss")}, indent=2), flush=True)
    return 0 if pfss_gate_pass else 1


if __name__ == "__main__":
    sys.exit(main())
