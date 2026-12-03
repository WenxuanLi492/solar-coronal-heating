#!/usr/bin/env python3
"""
Fetch PSP_ISOIS-EPILO_L2-IC (10-100 keV TOF/ChanP protons) for E10 & E11
within the <= 20.0 GB pilot cap and inspect exact proton variables + alignment preview.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path

import cdflib
import numpy as np
import requests
from cdasws import CdasWs

os.umask(0o077)

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
DATA_ROOT = CORONAL_ROOT / "data" / "pilot"
RUNS_ROOT = CORONAL_ROOT / "runs" / "pilot_audit"


def fetch_one(task: tuple[Path, str, int]) -> tuple[str, int]:
    dest, url, exp_len = task
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dest.parent, 0o700)
    if dest.exists() and dest.stat().st_size == exp_len:
        os.chmod(dest, 0o600)
        return (dest.name, exp_len)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        part = dest.with_suffix(".cdf.part")
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    fh.write(chunk)
        part.replace(dest)
    os.chmod(dest, 0o600)
    return (dest.name, dest.stat().st_size)


def main() -> None:
    cdas = CdasWs()
    tasks = []
    for win, t0, t1 in [
        ("W1_PSP_E11", "2022-02-24T00:00:00Z", "2022-02-28T23:59:59Z"),
        ("W2_PSP_E10", "2021-11-18T00:00:00Z", "2021-11-23T23:59:59Z"),
    ]:
        _, files = cdas.get_original_files("PSP_ISOIS-EPILO_L2-IC", t0, t1)
        for f in files:
            fn = f["Name"].rstrip("/").split("/")[-1]
            tasks.append((DATA_ROOT / win / "PSP_ISOIS-EPILO_L2-IC" / fn, f["Name"], int(f["Length"])))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        done = list(pool.map(fetch_one, tasks))
    print(f"Fetched {len(done)} L2-IC files, sum={sum(x[1] for x in done)/1e6:.2f} MB")

    total_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(CORONAL_ROOT / "data")
        for fn in fns
        if not os.path.islink(os.path.join(dp, fn))
    )
    print(f"Updated total data/ volume: {total_bytes/1e9:.4f} GB decimal (<= 20.0 GB: {total_bytes <= 20e9})")

    sample = sorted((DATA_ROOT / "W2_PSP_E10" / "PSP_ISOIS-EPILO_L2-IC").glob("*.cdf"))[2]
    cdf = cdflib.CDF(str(sample))
    info = cdf.cdf_info()
    all_v = list(info.zVariables) + list(info.rVariables)
    for v in all_v:
        if any(k in v for k in ("H_", "Proton", "Epoch")):
            vi = cdf.varinq(v)
            atts = cdf.varattsget(v)
            u_str = str(atts.get("UNITS", ""))
            print(f"{v:38s} | rec={vi.Last_Rec:5d} | dim={vi.Dim_Sizes} | units={u_str}")
            if "Energy" in v and "DELTA" not in v and "LABL" not in v and vi.Last_Rec >= 0:
                arr = np.asarray(cdf.varget(v), dtype=float)
                m = np.isfinite(arr) & (arr > 0) & (arr < 1e6)
                if np.any(m):
                    print(f"   -> Energy range {v}: [{np.nanmin(arr[m]):.2f}, {np.nanmax(arr[m]):.2f}] keV, shape={arr.shape}")

    # Quick check of SPAN-I high-energy channels too
    spi_fp = sorted((DATA_ROOT / "W2_PSP_E10" / "PSP_SWP_SPI_SF00_L3_MOM").glob("*.cdf"))[2]
    c_spi = cdflib.CDF(str(spi_fp))
    en_spi = np.asarray(c_spi.varget("ENERGY_VALS"), dtype=float)
    print("SPAN-I ENERGY_VALS min/max (eV):", np.nanmin(en_spi[en_spi > 0]), np.nanmax(en_spi[en_spi < 1e6]))


if __name__ == "__main__":
    main()
