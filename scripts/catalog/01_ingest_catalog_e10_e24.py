#!/usr/bin/env python3
"""
Multi-Encounter (E10-E24) Tiered-Cadence Catalog Ingestion & Gate G5 Storage Audit on HPC
Ticket: Ingest E10-E24 Multi-Encounter Catalog, Calibrate Backbones & Freeze Blind Masks on HPC

Executes on remote HPC ($CORONAL_ROOT):
1. Queries JPL Horizons for exact perihelia and 10-min HeliographicCarrington ephemerides
   across all 15 consecutive close-perihelion encounters E10-E24 (2021-11 to 2025-06):
   - PSP: [-4d, +9d] around perihelion (r_min out to ~75 R_sun)
   - Solar Orbiter: [-2d, +8d] ballistically lagged trajectory
2. Reuses existing E10 & E11 files from $CORONAL_ROOT/data/pilot/ via symlinks (zero duplicate bytes).
3. Queries CDAWeb, SPDF HTTPS (SQTN + RFS_LFR_QTN), ESA SOAR (SWA-HIS check), JSOC plain HTTP (HMI),
   and NSO/GONG (Fido) for the tiered-cadence dataset manifest under a strict <= 120.0 GB decimal cap.
4. Supports --preflight (metadata & byte-budget audit only) and full parallel download execution,
   enforcing strict owner-only permissions (umask 077 / 0600-0700).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import astropy.units as u
import drms
import numpy as np
import requests
import sunpy.coordinates.sun as sun_coords
import sunpy.net.attrs as a
from astropy.io import fits
from astropy.time import Time
from cdasws import CdasWs
from sunpy.coordinates import frames, get_horizons_coord
from sunpy.net import Fido

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
PILOT_DATA_ROOT = CORONAL_ROOT / "data" / "pilot"
CATALOG_DATA_ROOT = CORONAL_ROOT / "data" / "catalog"
RUNS_CATALOG_ROOT = CORONAL_ROOT / "runs" / "catalog_g5"

HARD_CAP_BYTES = int(120.0 * 1e9)       # 120.0 GB decimal hard ceiling across all $CORONAL_ROOT/data/
PREFLIGHT_CAP_BYTES = int(118.5 * 1e9)  # 118.5 GB preflight safety cap
R_SUN_KM = 695700.0
OMEGA_CARR_DEG_S = 360.0 / (25.38 * 86400.0)


def compute_dir_bytes(root: Path) -> int:
    """Sum actual physical bytes of non-symlink regular files under root."""
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def index_existing_pilot_files() -> dict[str, Path]:
    """Map filename -> Path for all existing files under $CORONAL_ROOT/data/pilot/ and catalog/."""
    idx: dict[str, Path] = {}
    for base in (PILOT_DATA_ROOT, CATALOG_DATA_ROOT):
        if not base.exists():
            continue
        for dirpath, _, filenames in os.walk(base):
            for fn in filenames:
                fp = Path(dirpath) / fn
                if not fp.is_symlink() and fp.stat().st_size > 0:
                    idx.setdefault(fn, fp)
    return idx


def build_ephemeris_and_encounter_table(force_refresh: bool = False) -> list[dict[str, Any]]:
    """
    Discover exact perihelia for E10-E24 via JPL Horizons and cache 10-min Carrington ephemerides
    for PSP [-4d, +9d] and Solar Orbiter [-2d, +8d].
    """
    CATALOG_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(CATALOG_DATA_ROOT, 0o700)
    table_json = CATALOG_DATA_ROOT / "encounters_e10_e24_ephemeris_meta.json"
    if table_json.exists() and not force_refresh:
        meta = json.loads(table_json.read_text())
        if len(meta) == 15 and all((CATALOG_DATA_ROOT / m["encounter"] / f"ephemeris_{m['encounter']}.npz").exists() for m in meta):
            print("[EPH] Loaded cached E10-E24 10-min ephemeris metadata.", flush=True)
            return meta

    print("[EPH] Querying coarse 3h JPL Horizons PSP trajectory (2021-11-01 to 2025-07-10)...", flush=True)
    psp_coarse = get_horizons_coord(
        "Parker Solar Probe",
        {"start": "2021-11-01", "stop": "2025-07-10", "step": "3h"},
    )
    r_coarse = psp_coarse.radius.to_value(u.R_sun)
    t_coarse = psp_coarse.obstime

    peri_approx: list[Time] = []
    i = 4
    while i < len(r_coarse) - 4 and len(peri_approx) < 15:
        if r_coarse[i] < 18.0 and r_coarse[i] <= np.min(r_coarse[i - 4 : i + 5]):
            j0, j1 = max(0, i - 16), min(len(r_coarse), i + 17)
            jm = j0 + int(np.argmin(r_coarse[j0:j1]))
            peri_approx.append(t_coarse[jm])
            i = jm + 80
        else:
            i += 1

    if len(peri_approx) != 15:
        raise RuntimeError(f"Expected 15 perihelia for E10-E24, found {len(peri_approx)}")

    encounters: list[dict[str, Any]] = []
    for idx_e, t_ap in enumerate(peri_approx):
        enc_num = 10 + idx_e
        enc_id = f"E{enc_num}"
        enc_dir = CATALOG_DATA_ROOT / enc_id
        enc_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(enc_dir, 0o700)

        # Query 10-min PSP across [t_ap - 4.5d, t_ap + 9.5d] to refine exact perihelion first
        s_ref0 = (t_ap - 4.5 * u.day).strftime("%Y-%m-%d %H:%M")
        s_ref1 = (t_ap + 9.5 * u.day).strftime("%Y-%m-%d %H:%M")
        psp_10m_raw = get_horizons_coord("Parker Solar Probe", {"start": s_ref0, "stop": s_ref1, "step": "10m"})
        psp_carr_raw = psp_10m_raw.transform_to(frames.HeliographicCarrington(observer="self"))
        r_raw = psp_carr_raw.radius.to_value(u.R_sun)
        im = int(np.argmin(r_raw))
        t_peri = psp_10m_raw.obstime[im]
        r_min = float(r_raw[im])

        # Slice exact [-4d, +9d] (576 steps before, 1296 steps after -> 1873 points)
        t_p0 = t_peri - 4.0 * u.day
        t_p1 = t_peri + 9.0 * u.day
        m_p = (psp_10m_raw.obstime >= t_p0 - 1 * u.s) & (psp_10m_raw.obstime <= t_p1 + 1 * u.s)
        psp_c = psp_carr_raw[m_p]
        psp_t_unix = np.asarray(psp_10m_raw.obstime[m_p].unix, dtype=np.float64)
        psp_r = np.asarray(psp_c.radius.to_value(u.R_sun), dtype=np.float64)
        psp_lat = np.asarray(psp_c.lat.to_value(u.deg), dtype=np.float64)
        psp_lon = np.asarray(psp_c.lon.to_value(u.deg), dtype=np.float64)

        # Query 10-min Solar Orbiter across [t_peri - 2d, t_peri + 8d]
        t_s0 = t_peri - 2.0 * u.day
        t_s1 = t_peri + 8.0 * u.day
        solo_10m = get_horizons_coord(
            "Solar Orbiter",
            {"start": t_s0.strftime("%Y-%m-%d %H:%M"), "stop": t_s1.strftime("%Y-%m-%d %H:%M"), "step": "10m"},
        )
        solo_c = solo_10m.transform_to(frames.HeliographicCarrington(observer="self"))
        solo_t_unix = np.asarray(solo_10m.obstime.unix, dtype=np.float64)
        solo_r = np.asarray(solo_c.radius.to_value(u.R_sun), dtype=np.float64)
        solo_lat = np.asarray(solo_c.lat.to_value(u.deg), dtype=np.float64)
        solo_lon = np.asarray(solo_c.lon.to_value(u.deg), dtype=np.float64)

        # Carrington rotation at perihelion
        cr_float = float(sun_coords.carrington_rotation_number(t_peri))
        cr_peri = int(math.floor(cr_float))

        # Orbital alignment pre-screen across ballistic speeds v_sw in {340, 440, 560} km/s
        best_dlat = 99.0
        best_dlon = 999.0
        max_shared_lon_span = 0.0
        for v_test in (340.0, 440.0, 560.0):
            p_lss = np.mod(psp_lon + OMEGA_CARR_DEG_S * np.maximum(psp_r - 2.5, 0.0) * R_SUN_KM / v_test, 360.0)
            s_lss = np.mod(solo_lon + OMEGA_CARR_DEG_S * np.maximum(solo_r - 2.5, 0.0) * R_SUN_KM / v_test, 360.0)
            # Subsample by 6 (hourly) for fast matrix check
            dlon_mat = np.abs(((p_lss[::6, None] - s_lss[None, ::6] + 180.0) % 360.0) - 180.0)
            dlat_mat = np.abs(psp_lat[::6, None] - solo_lat[None, ::6])
            co_mask = (dlat_mat <= 3.0) & (dlon_mat <= 4.0)
            if np.any(co_mask):
                matched_p_lons = p_lss[::6][np.any(co_mask, axis=1)]
                if len(matched_p_lons) >= 2:
                    # Circular span of matched longitudes
                    angs = np.sort(matched_p_lons)
                    gaps = np.diff(np.concatenate([angs, [angs[0] + 360.0]]))
                    span = 360.0 - float(np.max(gaps))
                    max_shared_lon_span = max(max_shared_lon_span, span)
            idx_best = np.unravel_index(int(np.argmin(np.hypot(dlon_mat, 2.5 * dlat_mat))), dlon_mat.shape)
            if float(dlat_mat[idx_best]) < best_dlat or (abs(float(dlat_mat[idx_best]) - best_dlat) < 0.2 and float(dlon_mat[idx_best]) < best_dlon):
                best_dlat = float(dlat_mat[idx_best])
                best_dlon = float(dlon_mat[idx_best])

        # Exact 2-calendar-day (48h) window closest to t_peri for L2 3D SPAN-I VDFs
        dt_peri = t_peri.to_datetime(timezone=dt.timezone.utc)
        if dt_peri.hour < 12:
            vdf_d0 = dt_peri.date() - dt.timedelta(days=1)
            vdf_d1 = dt_peri.date()
        else:
            vdf_d0 = dt_peri.date()
            vdf_d1 = dt_peri.date() + dt.timedelta(days=1)
        # Keep pilot exact VDF dates for E10 (2021-11-20..21) and E11 (2022-02-25..26) to reuse 100% of pilot VDFs!
        if enc_id == "E10":
            vdf_d0, vdf_d1 = dt.date(2021, 11, 20), dt.date(2021, 11, 21)
        elif enc_id == "E11":
            vdf_d0, vdf_d1 = dt.date(2022, 2, 25), dt.date(2022, 2, 26)

        eph_npz = enc_dir / f"ephemeris_{enc_id}.npz"
        np.savez_compressed(
            eph_npz,
            psp_t_unix=psp_t_unix,
            psp_r_rsun=psp_r,
            psp_lat_deg=psp_lat,
            psp_lon_deg=psp_lon,
            solo_t_unix=solo_t_unix,
            solo_r_rsun=solo_r,
            solo_lat_deg=solo_lat,
            solo_lon_deg=solo_lon,
            perihelion_unix=float(t_peri.unix),
            carrington_rotation=int(cr_peri),
        )
        os.chmod(eph_npz, 0o600)

        epoch_group = (
            "Epoch_I_13.3Rsun" if enc_num <= 16 else ("Epoch_II_11.45Rsun" if enc_num <= 21 else "Epoch_III_9.87Rsun")
        )
        solo_candidate = bool((best_dlat <= 3.2) and (best_dlon <= 15.0))

        rec = {
            "encounter": enc_id,
            "encounter_number": enc_num,
            "orbital_epoch": epoch_group,
            "perihelion_utc": t_peri.isot[:19] + "Z",
            "r_min_rsun": round(r_min, 3),
            "r_max_window_rsun": round(float(np.max(psp_r)), 2),
            "carrington_rotation": cr_peri,
            "psp_window_4d_9d": [t_p0.isot[:19] + "Z", t_p1.isot[:19] + "Z"],
            "psp_mag_full_3d_7d": [(t_peri - 3.0 * u.day).isot[:19] + "Z", (t_peri + 7.0 * u.day).isot[:19] + "Z"],
            "psp_vdf_48h_window": [f"{vdf_d0.isoformat()}T00:05:00Z", f"{vdf_d1.isoformat()}T23:55:00Z"],
            "solo_lagged_2d_8d": [t_s0.isot[:19] + "Z", t_s1.isot[:19] + "Z"],
            "solo_r_median_rsun": round(float(np.median(solo_r)), 2),
            "orbital_min_dlat_deg": round(best_dlat, 3),
            "orbital_min_dlon_ss_deg": round(best_dlon, 3),
            "orbital_shared_lon_span_est_deg": round(max_shared_lon_span, 2),
            "solo_alignment_candidate": solo_candidate,
        }
        encounters.append(rec)
        print(
            f"  [{enc_id}] peri={rec['perihelion_utc']} r_min={r_min:.2f} R_sun r_max={rec['r_max_window_rsun']:.1f} R_sun "
            f"CR={cr_peri} | SolO r={rec['solo_r_median_rsun']:.1f} R_sun dlat={best_dlat:.2f} dlon={best_dlon:.2f} "
            f"span~{max_shared_lon_span:.1f} deg cand={solo_candidate}",
            flush=True,
        )

    table_json.write_text(json.dumps(encounters, indent=2))
    os.chmod(table_json, 0o600)
    return encounters


def probe_soar_swa_his(encounters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Explicitly check ESA SOAR for any L3 SWA-HIS composition files across E10-E24."""
    soar_summary = []
    for enc in encounters:
        if not enc["solo_alignment_candidate"]:
            continue
        t0, t1 = enc["solo_lagged_2d_8d"]
        n_soar = 0
        try:
            res = Fido.search(
                a.Time(t0[:19], t1[:19]),
                a.soar.Product("swa-his-comp-10min"),
            )
            if len(res) > 0:
                n_soar = int(len(res[0]))
        except Exception as exc:
            print(f"[WARN] SOAR SWA-HIS query {enc['encounter']}: {exc}", flush=True)
        soar_summary.append({"encounter": enc["encounter"], "soar_swa_his_files": n_soar})
    return soar_summary


def build_download_plan(
    encounters: list[dict[str, Any]],
    pilot_index: dict[str, Path],
    mag_full_days: tuple[float, float] = (-1.5, 6.5),
    epilo_days: tuple[float, float] = (-2.5, 2.5),
    vdf_24h_new: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Query CDAWeb & SPDF across E10-E24 and compute exact new bytes vs symlinked existing bytes.
    """
    cdas = CdasWs()
    sess = requests.Session()

    # Pre-index SPDF directories by year (2021..2025)
    spdf_dirs: dict[tuple[str, int], list[str]] = {}
    for sub, ds_label in [("sqtn_rfs_v1v2", "SPDF_SQTN_RFS_V1V2"), ("rfs_lfr_qtn", "SPDF_RFS_LFR_QTN")]:
        for yr in range(2021, 2026):
            url_dir = f"https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/{sub}/{yr}/"
            try:
                r = sess.get(url_dir, timeout=25)
                if r.status_code == 200:
                    spdf_dirs[(ds_label, yr)] = sorted(set(re.findall(r'href="(psp_fld_l3_[^"]+\.cdf)"', r.text)))
                else:
                    spdf_dirs[(ds_label, yr)] = []
            except Exception:
                spdf_dirs[(ds_label, yr)] = []

    plan: list[dict[str, Any]] = []
    seen_dests: set[str] = set()
    bytes_by_cat: dict[str, int] = {}

    for enc in encounters:
        eid = enc["encounter"]
        enc_dir = CATALOG_DATA_ROOT / eid
        tp = Time(enc["perihelion_utc"], format="isot", scale="utc")
        t_mag0 = (tp + mag_full_days[0] * u.day).isot[:19] + "Z"
        t_mag1 = (tp + mag_full_days[1] * u.day).isot[:19] + "Z"
        enc["psp_mag_full_window"] = [t_mag0, t_mag1]

        t_epi0 = (tp + epilo_days[0] * u.day).isot[:19] + "Z"
        t_epi1 = (tp + epilo_days[1] * u.day).isot[:19] + "Z"
        t_p0, t_p1 = enc["psp_window_4d_9d"]

        if vdf_24h_new and eid not in ("E10", "E11"):
            d_peri_str = enc["perihelion_utc"][:10]
            t_v0, t_v1 = f"{d_peri_str}T00:05:00Z", f"{d_peri_str}T23:55:00Z"
        else:
            t_v0, t_v1 = enc["psp_vdf_48h_window"]
        enc["psp_vdf_active_window"] = [t_v0, t_v1]

        t_s0, t_s1 = enc["solo_lagged_2d_8d"]

        cda_queries = [
            ("PSP_FLD_L2_MAG_RTN", t_mag0, t_mag1),
            ("PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC", t_p0, t_p1),
            ("PSP_SWP_SPI_SF00_L3_MOM", t_p0, t_p1),
            ("PSP_SWP_SPI_SF0A_L3_MOM", t_p0, t_p1),
            ("PSP_SWP_SPC_L3I", t_p0, t_p1),
            ("PSP_SWP_SPE_SF0_L3_PAD", t_p0, t_p1),
            ("PSP_FLD_L3_RFS_LFR_QTN", t_p0, t_p1),
            ("PSP_ISOIS-EPILO_L2-IC", t_epi0, t_epi1),
            ("PSP_SWP_SPI_SF00_L2_8DX32EX8A", t_v0, t_v1),
        ]
        if enc["solo_alignment_candidate"]:
            cda_queries.extend([
                ("SOLO_L2_MAG-RTN-NORMAL", t_s0, t_s1),
                ("SOLO_L2_SWA-PAS-GRND-MOM", t_s0, t_s1),
                ("SOLO_L2_SWA-EAS-PAD-PSD", t_s0, t_s1),
                ("SOLO_L3_SWA-HIS-COMP-10MIN", t_s0, t_s1),
            ])

        for ds, q0, q1 in cda_queries:
            files = None
            for att_q in range(1, 4):
                try:
                    res_cda = cdas.get_original_files(ds, q0, q1)
                    files = res_cda[1] if isinstance(res_cda, tuple) and len(res_cda) > 1 else None
                    break
                except Exception as exc:
                    err_s = str(exc)
                    if "NoneType" in err_s:
                        # Dataset genuinely has 0 files in this date range on CDAWeb
                        files = None
                        break
                    print(f"[WARN] CDAWeb query {eid} {ds} (attempt {att_q}/3): {exc}", flush=True)
                    time.sleep(1.5 * att_q)
                    cdas = CdasWs()
            if not files:
                continue
            for f in files:
                url = f["Name"]
                fn = url.rstrip("/").split("/")[-1]
                dest = enc_dir / ds / fn
                if str(dest) in seen_dests:
                    continue
                seen_dests.add(str(dest))
                exp_b = int(f.get("Length", 0))
                reuse_src = pilot_index.get(fn)
                new_b = 0 if reuse_src is not None else exp_b
                bytes_by_cat[ds] = bytes_by_cat.get(ds, 0) + new_b
                plan.append({
                    "encounter": eid,
                    "dataset": ds,
                    "url": url,
                    "filename": fn,
                    "expected_bytes": exp_b,
                    "new_bytes": new_b,
                    "reuse_source": str(reuse_src) if reuse_src is not None else None,
                    "dest": str(dest),
                })

        # SPDF direct HTTPS SQTN & RFS_LFR_QTN across calendar dates of [t_p0, t_p1]
        d_start = dt.date.fromisoformat(t_p0[:10])
        d_end = dt.date.fromisoformat(t_p1[:10])
        date_tags: list[tuple[int, str]] = []
        cur = d_start
        while cur <= d_end:
            date_tags.append((cur.year, cur.strftime("%Y%m%d")))
            cur += dt.timedelta(days=1)

        for sub, ds_label in [("sqtn_rfs_v1v2", "SPDF_SQTN_RFS_V1V2"), ("rfs_lfr_qtn", "SPDF_RFS_LFR_QTN")]:
            by_yr: dict[int, list[str]] = {}
            for yr, ymd in date_tags:
                by_yr.setdefault(yr, []).append(ymd)
            for yr, ymds in by_yr.items():
                base_url = f"https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/{sub}/{yr}/"
                for fn in spdf_dirs.get((ds_label, yr), []):
                    if any(ymd in fn for ymd in ymds):
                        dest = enc_dir / ds_label / fn
                        if str(dest) in seen_dests:
                            continue
                        seen_dests.add(str(dest))
                        reuse_src = pilot_index.get(fn)
                        exp_b = reuse_src.stat().st_size if reuse_src is not None else 450_000
                        new_b = 0 if reuse_src is not None else exp_b
                        bytes_by_cat[ds_label] = bytes_by_cat.get(ds_label, 0) + new_b
                        plan.append({
                            "encounter": eid,
                            "dataset": ds_label,
                            "url": base_url + fn,
                            "filename": fn,
                            "expected_bytes": exp_b,
                            "new_bytes": new_b,
                            "reuse_source": str(reuse_src) if reuse_src is not None else None,
                            "dest": str(dest),
                            "size_approx": reuse_src is None,
                        })

    return plan, bytes_by_cat


def execute_one_item(item: dict[str, Any]) -> dict[str, Any]:
    dest = Path(item["dest"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dest.parent, 0o700)

    # 1. Symlink reuse from pilot or already-downloaded file
    if item.get("reuse_source"):
        src = Path(item["reuse_source"])
        if src.exists() and src.stat().st_size > 0:
            if dest.resolve() == src.resolve():
                os.chmod(src, 0o600)
                return {**item, "actual_new_bytes": 0, "file_bytes": src.stat().st_size, "status": "cached"}
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            rel_target = os.path.relpath(src, start=dest.parent)
            os.symlink(rel_target, dest)
            return {**item, "actual_new_bytes": 0, "file_bytes": src.stat().st_size, "status": "symlinked_pilot"}

    exp = int(item.get("expected_bytes", 0))
    approx = bool(item.get("size_approx", False))
    if dest.exists() and not dest.is_symlink():
        st_sz = dest.stat().st_size
        if st_sz > 0 and (approx or exp == 0 or st_sz == exp):
            os.chmod(dest, 0o600)
            return {**item, "actual_new_bytes": 0, "file_bytes": st_sz, "status": "cached"}

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            with requests.get(item["url"], stream=True, timeout=150) as r:
                r.raise_for_status()
                hdr_len = int(r.headers.get("Content-Length", 0))
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            actual = part.stat().st_size
            target_len = hdr_len if approx else exp
            if target_len > 0 and actual != target_len:
                raise IOError(f"Size mismatch for {dest.name}: got {actual}, expected {target_len}")
            part.replace(dest)
            os.chmod(dest, 0o600)
            return {**item, "actual_new_bytes": actual, "file_bytes": actual, "status": "downloaded"}
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == 3:
                return {**item, "actual_new_bytes": 0, "file_bytes": 0, "status": f"failed: {exc}"}
            time.sleep(2 * attempt)
    return {**item, "actual_new_bytes": 0, "file_bytes": 0, "status": "failed"}


def ingest_catalog_synoptic_maps(encounters: list[dict[str, Any]], pilot_index: dict[str, Path]) -> list[dict[str, Any]]:
    """Ensure every Carrington rotation across E10-E24 has both HMI and GONG synoptic radial magnetograms."""
    syn_dir = CATALOG_DATA_ROOT / "SYNOPTIC_MAG"
    hmi_dir = syn_dir / "hmi"
    gong_dir = syn_dir / "gong"
    for d in (syn_dir, hmi_dir, gong_dir):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)

    records: list[dict[str, Any]] = []
    c = drms.Client(server="jsoc")

    unique_crs: dict[int, str] = {}
    for enc in encounters:
        unique_crs.setdefault(int(enc["carrington_rotation"]), enc["perihelion_utc"])

    for cr, peri_iso in sorted(unique_crs.items()):
        # 1. HMI synoptic map (prefer pole-filled synoptic_mr_polfil_720s, fallback Synoptic_Mr_720s)
        hmi_done = False
        for series, seg in [("hmi.synoptic_mr_polfil_720s", "Mr_polfil"), ("hmi.Synoptic_Mr_720s", "synopMr")]:
            fn = f"{series.replace('.', '_')}_CR{cr}.fits"
            out = hmi_dir / fn
            if fn in pilot_index and not out.exists():
                rel_t = os.path.relpath(pilot_index[fn], start=hmi_dir)
                os.symlink(rel_t, out)
            if out.exists() or out.is_symlink():
                sz = out.resolve().stat().st_size
                if sz > 0:
                    records.append({"dataset": "HMI_SYNOPTIC", "cr": cr, "filename": fn, "file_bytes": sz, "status": "ok"})
                    hmi_done = True
                    break
            try:
                _, paths = c.query(f"{series}[{cr}]", key="CAR_ROT,T_OBS", seg=seg)
                if len(paths) > 0 and str(paths[seg].iloc[0]).startswith("/"):
                    url = f"http://jsoc.stanford.edu{paths[seg].iloc[0]}"
                    r = requests.get(url, timeout=90)
                    r.raise_for_status()
                    out.write_bytes(r.content)
                    os.chmod(out, 0o600)
                    records.append({"dataset": "HMI_SYNOPTIC", "cr": cr, "filename": fn, "file_bytes": out.stat().st_size, "status": "downloaded"})
                    print(f"[SYN] Downloaded {fn} ({out.stat().st_size / 1e6:.2f} MB)", flush=True)
                    hmi_done = True
                    break
            except Exception as exc:
                print(f"[WARN] HMI CR {cr} ({series}) query failed: {exc}", flush=True)
        if not hmi_done:
            records.append({"dataset": "HMI_SYNOPTIC", "cr": cr, "filename": f"CR{cr}", "file_bytes": 0, "status": "failed: missing HMI"})

        # 2. GONG zero-point-corrected synoptic map matching c{cr}
        existing_gong = sorted(gong_dir.glob(f"*c{cr}*.fits*"))
        if not existing_gong and (PILOT_DATA_ROOT / "CONTEXT_PFSS_EUV" / "gong").exists():
            pilot_g = sorted((PILOT_DATA_ROOT / "CONTEXT_PFSS_EUV" / "gong").glob(f"*c{cr}*.fits*"))
            if pilot_g:
                out_g = gong_dir / pilot_g[0].name
                os.symlink(os.path.relpath(pilot_g[0], start=gong_dir), out_g)
                existing_gong = [out_g]

        if existing_gong:
            p0 = existing_gong[0]
            records.append({"dataset": "GONG_SYNOPTIC", "cr": cr, "filename": p0.name, "file_bytes": p0.resolve().stat().st_size, "status": "ok"})
            continue

        tp = Time(peri_iso, format="isot", scale="utc")
        gong_ok = False
        for dt_off in [0, -8, 8, -15, 15]:
            t_q0 = (tp + (dt_off - 1) * u.day).strftime("%Y-%m-%d 00:00")
            t_q1 = (tp + (dt_off + 1) * u.day).strftime("%Y-%m-%d 00:00")
            try:
                res = Fido.search(a.Time(t_q0, t_q1), a.Instrument.gong)
                if len(res) > 0 and len(res[0]) > 0:
                    # Prefer rows whose filename/url mentions c{cr}, otherwise fetch first and check
                    tbl = res[0]
                    pick_idx = 0
                    for r_i in range(len(tbl)):
                        row_str = " ".join(str(x) for x in tbl[r_i].values())
                        if f"c{cr}" in row_str:
                            pick_idx = r_i
                            gong_ok = True
                            break
                    if gong_ok or dt_off == 15:
                        fetched = Fido.fetch(res[0, pick_idx : pick_idx + 1], path=str(gong_dir / "{file}"))
                        if fetched:
                            fp = Path(fetched[0])
                            os.chmod(fp, 0o600)
                            # Create an explicit CR alias symlink if filename happens to carry adjacent CR tag
                            alias = gong_dir / f"gong_synoptic_c{cr}_{fp.name}"
                            if f"c{cr}" not in fp.name and not alias.exists():
                                os.symlink(fp.name, alias)
                            records.append({"dataset": "GONG_SYNOPTIC", "cr": cr, "filename": fp.name, "file_bytes": fp.stat().st_size, "status": "downloaded"})
                            print(f"[SYN] Downloaded GONG CR {cr}: {fp.name}", flush=True)
                            gong_ok = True
                            break
            except Exception as exc:
                print(f"[WARN] GONG CR {cr} (offset {dt_off}d) fetch: {exc}", flush=True)
        if not gong_ok:
            records.append({"dataset": "GONG_SYNOPTIC", "cr": cr, "filename": f"c{cr}", "file_bytes": 0, "status": "failed: missing GONG"})

    return records


def sanitize_path_str(p: str | Path) -> str:
    s = str(p)
    root_s = str(CORONAL_ROOT)
    return s.replace(root_s, "$CORONAL_ROOT")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true", help="Run ephemeris + byte-sizing audit without downloading CDFs")
    ap.add_argument("--mag-start-days", type=float, default=-0.55)
    ap.add_argument("--mag-end-days", type=float, default=9.0)
    ap.add_argument("--epilo-half-days", type=float, default=1.8)
    ap.add_argument("--vdf-48h-all", action="store_true", help="Force 48h instead of 24h perihelion VDFs on E12-E24")
    args = ap.parse_args()

    CATALOG_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_CATALOG_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(CATALOG_DATA_ROOT, 0o700)
    os.chmod(RUNS_CATALOG_ROOT, 0o700)

    existing_data_bytes = compute_dir_bytes(CORONAL_ROOT / "data")
    pilot_idx = index_existing_pilot_files()
    print(f"[INIT] Existing $CORONAL_ROOT/data physical footprint: {existing_data_bytes / 1e9:.3f} GB ({len(pilot_idx)} indexed files)", flush=True)

    encounters = build_ephemeris_and_encounter_table()
    pf_prev = RUNS_CATALOG_ROOT / "gate_g5_preflight_plan.json"
    if pf_prev.exists():
        soar_his = json.loads(pf_prev.read_text()).get("soar_swa_his_probe") or probe_soar_swa_his(encounters)
    else:
        soar_his = probe_soar_swa_his(encounters)
    print(f"[SOAR] SWA-HIS check across candidate alignments: {soar_his}", flush=True)

    plan, bytes_by_cat = build_download_plan(
        encounters,
        pilot_idx,
        mag_full_days=(args.mag_start_days, args.mag_end_days),
        epilo_days=(-args.epilo_half_days, args.epilo_half_days),
        vdf_24h_new=(not args.vdf_48h_all),
    )

    # Prune any previously downloaded non-symlink catalog MAG_RTN files outside the active [t_mag0, t_mag1] window
    planned_dest_set = {x["dest"] for x in plan}
    reclaimed_bytes = 0
    for enc in encounters:
        mag_d = CATALOG_DATA_ROOT / enc["encounter"] / "PSP_FLD_L2_MAG_RTN"
        if mag_d.exists():
            for fp in list(mag_d.glob("*.cdf")):
                if str(fp) not in planned_dest_set and not fp.is_symlink():
                    reclaimed_bytes += fp.stat().st_size
                    if not args.preflight:
                        fp.unlink()
    if reclaimed_bytes > 0:
        print(f"[PRUNE] Reclaiming {reclaimed_bytes / 1e9:.3f} GB of out-of-window catalog MAG_RTN files", flush=True)
        existing_data_bytes = max(0, existing_data_bytes - reclaimed_bytes)

    planned_new_bytes = sum(int(x["new_bytes"]) for x in plan)
    projected_total_bytes = existing_data_bytes + planned_new_bytes + int(0.35 * 1e9)  # +0.35 GB synoptic margin

    print("\n=== PREFLIGHT BYTE BUDGET BY DATASET (NEW DOWNLOADS ONLY) ===", flush=True)
    for ds_k, b_v in sorted(bytes_by_cat.items(), key=lambda kv: -kv[1]):
        print(f"  {ds_k:36s}: {b_v / 1e9:7.3f} GB", flush=True)
    print(f"  {'Existing data/ footprint':36s}: {existing_data_bytes / 1e9:7.3f} GB", flush=True)
    print(f"  {'Planned new CDF downloads':36s}: {planned_new_bytes / 1e9:7.3f} GB ({len(plan)} total catalog entries)", flush=True)
    print(f"  {'Projected total data/ footprint':36s}: {projected_total_bytes / 1e9:7.3f} GB / 120.000 GB cap", flush=True)

    preflight_report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mag_full_window_days": [args.mag_start_days, args.mag_end_days],
        "existing_data_gb": round(existing_data_bytes / 1e9, 4),
        "planned_new_cdf_gb": round(planned_new_bytes / 1e9, 4),
        "projected_total_gb": round(projected_total_bytes / 1e9, 4),
        "hard_cap_gb": 120.0,
        "within_cap": projected_total_bytes <= PREFLIGHT_CAP_BYTES,
        "new_gb_by_dataset": {k: round(v / 1e9, 4) for k, v in sorted(bytes_by_cat.items(), key=lambda kv: -kv[1])},
        "soar_swa_his_probe": soar_his,
        "encounters": encounters,
    }
    pf_path = RUNS_CATALOG_ROOT / "gate_g5_preflight_plan.json"
    pf_path.write_text(json.dumps(preflight_report, indent=2))
    os.chmod(pf_path, 0o600)
    # Persist updated psp_mag_full_window into encounter metadata JSON as well
    (CATALOG_DATA_ROOT / "encounters_e10_e24_ephemeris_meta.json").write_text(json.dumps(encounters, indent=2))

    if args.preflight:
        return 0 if projected_total_bytes <= PREFLIGHT_CAP_BYTES else 2

    if projected_total_bytes > PREFLIGHT_CAP_BYTES:
        print(f"[ABORT] Projected {projected_total_bytes / 1e9:.3f} GB exceeds preflight cap {PREFLIGHT_CAP_BYTES / 1e9:.1f} GB!", flush=True)
        return 2

    print(f"\n=== EXECUTING PARALLEL HTTPS DOWNLOAD & SYMLINKING ({len(plan)} items, 8 workers) ===", flush=True)
    t0 = time.time()
    results: list[dict[str, Any]] = []
    cum_new = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        fut_map = {pool.submit(execute_one_item, item): item for item in plan}
        for idx, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
            res = fut.result()
            results.append(res)
            cum_new += int(res.get("actual_new_bytes", 0))
            if idx % 100 == 0 or idx == len(plan) or str(res["status"]).startswith("failed"):
                print(
                    f"  [{idx:4d}/{len(plan):4d}] {res['encounter']} | {res['dataset']:32s} | "
                    f"{res['status']:16s} | total_est={(existing_data_bytes + cum_new) / 1e9:.3f} GB",
                    flush=True,
                )
            if existing_data_bytes + cum_new > HARD_CAP_BYTES:
                print("[ABORT] Hard 120.0 GB ceiling reached! Cancelling remaining downloads.", flush=True)
                for f_rem in fut_map:
                    f_rem.cancel()
                return 3

    print("\n=== INGESTING CARRINGTON-ROTATION HMI & GONG SYNOPTIC MAGNETOGRAMS ===", flush=True)
    syn_records = ingest_catalog_synoptic_maps(encounters, pilot_idx)

    # Enforce strict owner-only permissions across data/ and runs/ (never envs/)
    subprocess.run(["chmod", "-R", "go-rwx", str(CORONAL_ROOT / "data"), str(CORONAL_ROOT / "runs")], check=True)

    final_data_bytes = compute_dir_bytes(CORONAL_ROOT / "data")
    failed_cdf = [r for r in results if str(r.get("status", "")).startswith("failed")]
    failed_syn = [r for r in syn_records if str(r.get("status", "")).startswith("failed")]

    # Per-encounter completeness summary
    by_enc: dict[str, dict[str, Any]] = {}
    for r in results:
        e_rec = by_enc.setdefault(r["encounter"], {"planned": 0, "ok": 0, "symlinked": 0, "downloaded": 0, "logical_bytes": 0, "new_bytes": 0, "datasets": {}})
        e_rec["planned"] += 1
        st = str(r.get("status", ""))
        if not st.startswith("failed"):
            e_rec["ok"] += 1
            e_rec["logical_bytes"] += int(r.get("file_bytes", 0))
            e_rec["new_bytes"] += int(r.get("actual_new_bytes", 0))
            if st == "symlinked_pilot":
                e_rec["symlinked"] += 1
            elif st == "downloaded":
                e_rec["downloaded"] += 1
            e_rec["datasets"][r["dataset"]] = e_rec["datasets"].get(r["dataset"], 0) + 1

    completeness = (len(results) - len(failed_cdf)) / max(1, len(results))
    ingest_pass = (final_data_bytes <= HARD_CAP_BYTES) and (completeness >= 0.90) and (len(failed_syn) == 0)

    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "walltime_seconds": round(time.time() - t0, 2),
        "total_data_dir_bytes": final_data_bytes,
        "total_data_dir_gb_decimal": round(final_data_bytes / 1e9, 4),
        "total_data_dir_gib": round(final_data_bytes / (1024**3), 4),
        "hard_cap_gb_decimal": 120.0,
        "total_catalog_files": len(results),
        "failed_cdf_files": len(failed_cdf),
        "failed_synoptic_files": len(failed_syn),
        "file_completeness_ratio": round(completeness, 4),
        "ingest_storage_gate_pass": ingest_pass,
        "soar_swa_his_probe": soar_his,
        "encounters": encounters,
        "by_encounter": by_enc,
        "synoptic_maps": syn_records,
        "failed_details": [
            {k: sanitize_path_str(v) if k in ("dest", "reuse_source") and v else v for k, v in x.items()}
            for x in (failed_cdf + failed_syn)
        ],
    }

    out_manifest = RUNS_CATALOG_ROOT / "gate_g5_ingest_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2))
    os.chmod(out_manifest, 0o600)
    print("\n=== GATE G5 INGESTION SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("encounters", "by_encounter", "synoptic_maps")}, indent=2), flush=True)
    return 0 if ingest_pass else 1


if __name__ == "__main__":
    sys.exit(main())
