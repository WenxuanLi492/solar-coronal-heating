#!/usr/bin/env python3
"""
Pilot Dataset Ingestion & Gate G1 Audit on BU SCC
Ticket: Ingest Pilot Datasets, Install sunkit-magex & Audit Open-Field Instrument Calibrations on SCC

Downloads the locked dual-window pilot dataset (~14.27 GB <= 20.0 GB hard cap)
exclusively onto remote HPC storage ($CORONAL_ROOT/data/)
with strict owner-only permissions (umask 077 / mode 0600-0700) and produces
a complete JSON inventory + Gate G1 verification report.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import drms
import requests
import sunpy.net.attrs as a
from cdasws import CdasWs
from sunpy.net import Fido

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
DATA_ROOT = CORONAL_ROOT / "data" / "pilot"
RUNS_ROOT = CORONAL_ROOT / "runs" / "pilot_audit"
HARD_CAP_BYTES = int(20.0 * 1e9)  # 20.0 GB decimal hard ceiling (<= 18.63 GiB)
PREFLIGHT_CAP_BYTES = int(19.5 * 1e9)

CDAWEB_MANIFEST = [
    # Window 1: PSP Encounter 11 (2022-02-24 to 2022-02-28)
    ("W1_PSP_E11", "PSP_FLD_L2_MAG_RTN", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_SWP_SPI_SF00_L3_MOM", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_SWP_SPI_SF0A_L3_MOM", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_SWP_SPC_L3I", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_SWP_SPE_SF0_L3_PAD", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_ISOIS-EPILO_L2-PE", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    ("W1_PSP_E11", "PSP_FLD_L3_RFS_LFR_QTN", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
    # Core 48h 3D VDFs for E11 radial alignment (2022-02-25 to 2022-02-26)
    ("W1_PSP_E11_VDF48H", "PSP_SWP_SPI_SF00_L2_8DX32EX8A", "2022-02-25T00:00:00Z", "2022-02-26T23:59:59Z"),
    # Window 1: Ballistically lagged Solar Orbiter (2022-02-26 to 2022-03-04)
    ("W1_SOLO_E11", "SOLO_L2_MAG-RTN-NORMAL", "2022-02-26T00:00:00Z", "2022-03-04T23:59:59Z"),
    ("W1_SOLO_E11", "SOLO_L2_MAG-RTN-BURST", "2022-02-26T00:00:00Z", "2022-03-04T23:59:59Z"),
    ("W1_SOLO_E11", "SOLO_L2_SWA-PAS-GRND-MOM", "2022-02-26T00:00:00Z", "2022-03-04T23:59:59Z"),
    ("W1_SOLO_E11", "SOLO_L2_SWA-PAS-VDF", "2022-02-26T00:00:00Z", "2022-03-04T23:59:59Z"),
    ("W1_SOLO_E11", "SOLO_L2_SWA-EAS-PAD-PSD", "2022-02-26T00:00:00Z", "2022-03-04T23:59:59Z"),
    ("W1_SOLO_E11", "SOLO_L3_SWA-HIS-COMP-10MIN", "2022-02-26T00:00:00Z", "2022-03-04T23:59:59Z"),
    # Window 2: PSP Encounter 10 fast equatorial coronal hole (2021-11-18 to 2021-11-23)
    ("W2_PSP_E10", "PSP_FLD_L2_MAG_RTN", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_FLD_L2_MAG_RTN_4_SA_PER_CYC", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_SWP_SPI_SF00_L3_MOM", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_SWP_SPI_SF0A_L3_MOM", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_SWP_SPC_L3I", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_SWP_SPE_SF0_L3_PAD", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_ISOIS-EPILO_L2-PE", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ("W2_PSP_E10", "PSP_FLD_L3_RFS_LFR_QTN", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    # Core 48h 3D VDFs for E10 coronal-hole funnels (2021-11-20 to 2021-11-21)
    ("W2_PSP_E10_VDF48H", "PSP_SWP_SPI_SF00_L2_8DX32EX8A", "2021-11-20T00:00:00Z", "2021-11-21T23:59:59Z"),
]


def discover_spdf_sqtn_urls() -> list[dict[str, Any]]:
    """Discover SPDF direct HTTPS SQTN L3 files for E10 (2021-11) and E11 (2022-02)."""
    targets = [
        ("W2_PSP_E10", "SPDF_SQTN_RFS_V1V2", "https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/sqtn_rfs_v1v2/2021/",
         [f"202111{d:02d}" for d in range(18, 24)]),
        ("W1_PSP_E11", "SPDF_SQTN_RFS_V1V2", "https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/sqtn_rfs_v1v2/2022/",
         [f"202202{d:02d}" for d in range(24, 29)]),
        ("W2_PSP_E10", "SPDF_RFS_LFR_QTN", "https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/rfs_lfr_qtn/2021/",
         [f"202111{d:02d}" for d in range(18, 24)]),
        ("W1_PSP_E11", "SPDF_RFS_LFR_QTN", "https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l3/rfs_lfr_qtn/2022/",
         [f"202202{d:02d}" for d in range(24, 29)]),
    ]
    found: list[dict[str, Any]] = []
    sess = requests.Session()
    for win, ds, base_url, dates in targets:
        try:
            r = sess.get(base_url, timeout=30)
            if r.status_code != 200:
                continue
            hrefs = re.findall(r'href="(psp_fld_l3_[^"]+\.cdf)"', r.text)
            for fn in sorted(set(hrefs)):
                if any(dt in fn for dt in dates):
                    url = base_url + fn
                    hr = sess.head(url, timeout=20)
                    length = int(hr.headers.get("Content-Length", 0))
                    found.append({
                        "window": win,
                        "dataset": ds,
                        "url": url,
                        "filename": fn,
                        "expected_bytes": length,
                        "dest": str(DATA_ROOT / win / ds / fn),
                    })
        except Exception as exc:
            print(f"[WARN] SPDF SQTN probe {base_url}: {exc}", flush=True)
    return found


def build_cdaweb_queue() -> list[dict[str, Any]]:
    cdas = CdasWs()
    queue: list[dict[str, Any]] = []
    for win, ds, t0, t1 in CDAWEB_MANIFEST:
        try:
            st, files = cdas.get_original_files(ds, t0, t1)
            if not files:
                print(f"[INFO] {win} | {ds}: 0 files on CDAWeb", flush=True)
                continue
            tot_mb = sum(int(f.get("Length", 0)) for f in files) / 1e6
            print(f"[PLAN] {win:18s} | {ds:32s} | {len(files):3d} files | {tot_mb:8.2f} MB", flush=True)
            for f in files:
                url = f["Name"]
                fn = url.rstrip("/").split("/")[-1]
                queue.append({
                    "window": win,
                    "dataset": ds,
                    "url": url,
                    "filename": fn,
                    "expected_bytes": int(f.get("Length", 0)),
                    "start_time": str(f.get("StartTime", "")),
                    "end_time": str(f.get("EndTime", "")),
                    "dest": str(DATA_ROOT / win / ds / fn),
                })
        except Exception as exc:
            print(f"[WARN] CDAWeb query {ds} ({t0}..{t1}) returned empty/error: {exc}", flush=True)
    return queue


def download_one(item: dict[str, Any]) -> dict[str, Any]:
    dest = Path(item["dest"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dest.parent, 0o700)
    exp = item["expected_bytes"]
    if dest.exists() and (exp == 0 or dest.stat().st_size == exp):
        os.chmod(dest, 0o600)
        return {**item, "actual_bytes": dest.stat().st_size, "status": "cached"}

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            with requests.get(item["url"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            actual = part.stat().st_size
            if exp > 0 and actual != exp:
                raise IOError(f"Size mismatch for {dest.name}: got {actual}, expected {exp}")
            part.replace(dest)
            os.chmod(dest, 0o600)
            return {**item, "actual_bytes": actual, "status": "downloaded"}
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == 3:
                return {**item, "actual_bytes": 0, "status": f"failed: {exc}"}
            time.sleep(2 * attempt)
    return {**item, "actual_bytes": 0, "status": "failed"}


def ingest_pfss_and_euv_context() -> list[dict[str, Any]]:
    ctx_dir = DATA_ROOT / "CONTEXT_PFSS_EUV"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ctx_dir, 0o700)
    records: list[dict[str, Any]] = []

    # 1. SDO/HMI pole-filled radial synoptic maps via JSOC plain HTTP (CR 2251 & CR 2254)
    c = drms.Client(server="jsoc")
    for cr in (2251, 2254):
        for series, seg in [("hmi.synoptic_mr_polfil_720s", "Mr_polfil"), ("hmi.Synoptic_Mr_720s", "synopMr")]:
            qstr = f"{series}[{cr}]"
            try:
                _, paths = c.query(qstr, key="CAR_ROT,T_OBS", seg=seg)
                if len(paths) > 0:
                    rel_path = paths[seg].iloc[0]
                    url = f"http://jsoc.stanford.edu{rel_path}"
                    fn = f"{series.replace('.', '_')}_CR{cr}.fits"
                    out = ctx_dir / fn
                    if not out.exists() or out.stat().st_size == 0:
                        r = requests.get(url, timeout=90)
                        r.raise_for_status()
                        out.write_bytes(r.content)
                        os.chmod(out, 0o600)
                    records.append({
                        "window": "CONTEXT_PFSS_EUV",
                        "dataset": series,
                        "filename": fn,
                        "actual_bytes": out.stat().st_size,
                        "status": "ok",
                        "dest": str(out),
                    })
                    print(f"[CTX] Downloaded {fn} ({out.stat().st_size / 1e6:.2f} MB)", flush=True)
            except Exception as exc:
                print(f"[WARN] HMI synoptic {qstr} failed: {exc}", flush=True)

    # 2. NSO GONG zero-point-corrected synoptic magnetograms (mrbqs) for Nov 2021 & Feb 2022
    gong_dir = ctx_dir / "gong"
    gong_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(gong_dir, 0o700)
    for tag, t0, t1 in [
        ("CR2251_E10", "2021-11-20 00:00", "2021-11-21 00:00"),
        ("CR2254_E11", "2022-02-26 00:00", "2022-02-27 00:00"),
    ]:
        try:
            res = Fido.search(a.Time(t0, t1), a.Instrument.gong)
            if len(res) > 0 and len(res[0]) > 0:
                fetched = Fido.fetch(res[0, 0:2], path=str(gong_dir / "{file}"))
                for fp in fetched:
                    p = Path(fp)
                    os.chmod(p, 0o600)
                    records.append({
                        "window": "CONTEXT_PFSS_EUV",
                        "dataset": f"GONG_{tag}",
                        "filename": p.name,
                        "actual_bytes": p.stat().st_size,
                        "status": "ok",
                        "dest": str(p),
                    })
                    print(f"[CTX] Downloaded GONG {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
        except Exception as exc:
            print(f"[WARN] GONG {tag} fetch failed: {exc}", flush=True)

    # 3. Daily context EUV full-disk coronal-hole maps (AIA 193 A via JSOC HTTP + SolO EUI-FSI 174 via SOAR)
    euv_dir = ctx_dir / "euv"
    euv_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(euv_dir, 0o700)
    aia_dates = [f"2021.11.{d:02d}_12:00:00_TAI" for d in range(18, 24)] + [
        f"2022.02.{d:02d}_12:00:00_TAI" for d in range(24, 29)
    ]
    for ts in aia_dates:
        try:
            q = f"aia.lev1_euv_12s[{ts}/1m][193]"
            keys, paths = c.query(q, key="T_OBS,WAVELNTH", seg="image")
            if len(paths) > 0:
                url = f"http://jsoc.stanford.edu{paths['image'].iloc[0]}"
                clean_ts = ts.replace(".", "").replace(":", "").replace("_TAI", "")
                fn = f"aia193_{clean_ts}.fits"
                out = euv_dir / fn
                if not out.exists() or out.stat().st_size == 0:
                    r = requests.get(url, timeout=90)
                    r.raise_for_status()
                    out.write_bytes(r.content)
                    os.chmod(out, 0o600)
                records.append({
                    "window": "CONTEXT_PFSS_EUV",
                    "dataset": "AIA_193_CONTEXT",
                    "filename": fn,
                    "actual_bytes": out.stat().st_size,
                    "status": "ok",
                    "dest": str(out),
                })
        except Exception as exc:
            print(f"[WARN] AIA 193 context {ts}: {exc}", flush=True)

    try:
        res_fsi = Fido.search(
            a.Time("2022-02-25 00:00", "2022-03-01 00:00"),
            a.soar.Product("eui-fsi174-image"),
            a.Level(2),
        )
        if len(res_fsi) > 0 and len(res_fsi[0]) > 0:
            step = max(1, len(res_fsi[0]) // 6)
            fetched_fsi = Fido.fetch(res_fsi[0, ::step][:6], path=str(euv_dir / "{file}"))
            for fp in fetched_fsi:
                p = Path(fp)
                os.chmod(p, 0o600)
                records.append({
                    "window": "CONTEXT_PFSS_EUV",
                    "dataset": "SOLO_EUI_FSI174_CONTEXT",
                    "filename": p.name,
                    "actual_bytes": p.stat().st_size,
                    "status": "ok",
                    "dest": str(p),
                })
    except Exception as exc:
        print(f"[WARN] SolO EUI-FSI174 context fetch: {exc}", flush=True)

    return records


def compute_dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def main() -> int:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(DATA_ROOT, 0o700)
    os.chmod(RUNS_ROOT, 0o700)

    print("=== Phase 1: Building Verified Download Queue ===", flush=True)
    queue = build_cdaweb_queue()
    spdf_q = discover_spdf_sqtn_urls()
    print(f"[PLAN] Discovered {len(spdf_q)} SPDF direct QTN files", flush=True)
    queue.extend(spdf_q)

    planned_bytes = sum(x["expected_bytes"] for x in queue)
    print(f"[PREFLIGHT] Total planned CDF volume: {planned_bytes / 1e9:.3f} GB ({len(queue)} files)", flush=True)
    if planned_bytes > PREFLIGHT_CAP_BYTES:
        print(f"[ABORT] Planned volume {planned_bytes / 1e9:.3f} GB exceeds {PREFLIGHT_CAP_BYTES / 1e9:.1f} GB preflight cap!", flush=True)
        return 2

    print("=== Phase 2: Parallel HTTPS Download (6 workers) ===", flush=True)
    results: list[dict[str, Any]] = []
    running_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        fut_map = {pool.submit(download_one, item): item for item in queue}
        for idx, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
            res = fut.result()
            results.append(res)
            running_bytes += res.get("actual_bytes", 0)
            if idx % 20 == 0 or idx == len(queue) or str(res["status"]).startswith("failed"):
                print(
                    f"  [{idx:3d}/{len(queue):3d}] {res['dataset']:32s} | {res['filename']} | "
                    f"{res['status']} | cum={running_bytes / 1e9:.3f} GB",
                    flush=True,
                )
            if running_bytes > HARD_CAP_BYTES:
                print("[ABORT] Hard 20.0 GB ceiling reached! Cancelling remaining tasks.", flush=True)
                for f_rem in fut_map:
                    f_rem.cancel()
                return 3

    print("=== Phase 3: Ingesting PFSS Synoptic & EUV Coronal-Hole Context ===", flush=True)
    ctx_records = ingest_pfss_and_euv_context()
    results.extend(ctx_records)

    # Enforce strict owner-only permissions across data/ and runs/
    subprocess.run(["chmod", "-R", "go-rwx", str(CORONAL_ROOT / "data"), str(CORONAL_ROOT / "runs")], check=True)

    total_data_bytes = compute_dir_bytes(CORONAL_ROOT / "data")
    failed = [r for r in results if str(r.get("status", "")).startswith("failed")]

    # Gate G1 Dataset-by-Dataset Completeness Summary
    by_ds: dict[str, dict[str, Any]] = {}
    for r in results:
        key = f"{r['window']}::{r['dataset']}"
        entry = by_ds.setdefault(key, {"planned_files": 0, "ok_files": 0, "bytes": 0})
        entry["planned_files"] += 1
        if not str(r.get("status", "")).startswith("failed"):
            entry["ok_files"] += 1
            entry["bytes"] += int(r.get("actual_bytes", 0))

    completeness_ratio = (len(results) - len(failed)) / max(1, len(results))
    gate_g1_pass = (total_data_bytes <= HARD_CAP_BYTES) and (completeness_ratio >= 0.95) and (len(failed) == 0)

    manifest_out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_data_dir_bytes": total_data_bytes,
        "total_data_dir_gb_decimal": round(total_data_bytes / 1e9, 4),
        "total_data_dir_gib": round(total_data_bytes / (1024**3), 4),
        "hard_cap_gb_decimal": 20.0,
        "total_files": len(results),
        "failed_files": len(failed),
        "file_completeness_ratio": round(completeness_ratio, 4),
        "gate_g1_pass": gate_g1_pass,
        "by_dataset": by_ds,
        "failed_details": failed,
    }
    manifest_path = RUNS_ROOT / "gate_g1_ingest_manifest.json"
    manifest_path.write_text(json.dumps(manifest_out, indent=2))
    os.chmod(manifest_path, 0o600)

    print("=== Gate G1 Summary ===", flush=True)
    print(json.dumps({k: v for k, v in manifest_out.items() if k != "by_dataset"}, indent=2), flush=True)
    return 0 if gate_g1_pass else 1


if __name__ == "__main__":
    sys.exit(main())
