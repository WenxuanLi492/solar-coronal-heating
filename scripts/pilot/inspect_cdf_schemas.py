#!/usr/bin/env python3
"""
Inspect exact CDF variable names, shapes, and units + FITS WCS keys
across one representative file per dataset in data/pilot/ on BU SCC.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cdflib
from astropy.io import fits

_coronal_root = os.environ.get("CORONAL_ROOT")
if not _coronal_root:
    raise RuntimeError("CORONAL_ROOT is not set. Source activate_env.sh on your HPC cluster before running.")
CORONAL_ROOT = Path(_coronal_root)
DATA_ROOT = CORONAL_ROOT / "data" / "pilot"


def summarize_cdf(path: Path) -> dict:
    cdf = cdflib.CDF(str(path))
    info = cdf.cdf_info()
    all_vars = list(info.zVariables) + list(info.rVariables)
    summary = {}
    for v in all_vars:
        try:
            vi = cdf.varinq(v)
            atts = cdf.varattsget(v)
            summary[v] = {
                "dtype": vi.Data_Type_Description,
                "dim_sizes": list(vi.Dim_Sizes),
                "last_rec": int(vi.Last_Rec),
                "units": str(atts.get("UNITS", "")),
                "depend_0": str(atts.get("DEPEND_0", "")),
                "depend_1": str(atts.get("DEPEND_1", "")),
                "depend_2": str(atts.get("DEPEND_2", "")),
            }
        except Exception as exc:
            summary[v] = {"error": str(exc)}
    return {"sample_file": path.name, "num_vars": len(all_vars), "vars": summary}


def summarize_fits(path: Path) -> dict:
    with fits.open(path) as hdul:
        hdus = []
        for idx, h in enumerate(hdul):
            hdr_keys = {
                k: str(h.header.get(k))
                for k in ("NAXIS1", "NAXIS2", "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "BUNIT", "CAR_ROT", "DATE-OBS", "T_OBS")
                if k in h.header
            }
            hdus.append({"hdu": idx, "shape": list(h.shape) if h.data is not None else [], "keys": hdr_keys})
    return {"sample_file": path.name, "hdus": hdus}


def main() -> None:
    report = {"cdfs": {}, "fits": {}}
    seen_ds = set()
    for p in sorted(DATA_ROOT.rglob("*.cdf")):
        ds = p.parent.name
        if ds in seen_ds:
            continue
        seen_ds.add(ds)
        report["cdfs"][ds] = summarize_cdf(p)

    for p in sorted((DATA_ROOT / "CONTEXT_PFSS_EUV").rglob("*.fits*")):
        key = p.parent.name + "/" + p.name.split("_")[0]
        if key in report["fits"]:
            continue
        try:
            report["fits"][key] = summarize_fits(p)
        except Exception as exc:
            report["fits"][key] = {"error": str(exc)}

    out = CORONAL_ROOT / "runs" / "pilot_audit" / "pilot_schema_summary.json"
    out.write_text(json.dumps(report, indent=2))
    os.chmod(out, 0o600)
    print(f"Saved schema summary for {len(report['cdfs'])} CDF datasets and {len(report['fits'])} FITS groups -> {out}")
    for ds, meta in sorted(report["cdfs"].items()):
        vnames = list(meta["vars"].keys())
        print(f"CDF {ds:32s} ({meta['sample_file']}): {vnames[:22]}")
    for fk, meta in sorted(report["fits"].items()):
        print(f"FITS {fk:31s}: {meta}")


if __name__ == "__main__":
    main()
