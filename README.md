# Solar Coronal Heating Mechanism Investigation

An observational and 1D physical-modeling investigation of **Quiescent Coronal Heating** in the **Open-Field Coronal Hole** regime, testing a falsifiable two-stage hybrid hypothesis (**DC** supergranulation **Basal Seeding** + **AC** **Helicity Barrier** **Coronal Dissipation**) across ~10–130 $R_\odot$ using radially aligned Parker Solar Probe (PSP) and Solar Orbiter (SolO) observations.

## Scientific Scope & Architecture

- **Target Regime**: **Open-Field Coronal Hole** and nascent Alfvénic solar wind (see [ADR-0001](docs/adr/0001-in-situ-open-field-closure-and-two-stage-hypothesis.md)).
- **Shared Vocabulary**: Canonical physical and validation terms live in [GLOSSARY.md](GLOSSARY.md).
- **Primary Hypothesis ($H_1$)**: Small-scale interchange reconnection at supergranulation boundaries imprints basal modulation (`2.5°–6.0°`), `A_He` variations, and `10–100 keV` ion tails (**Basal Seeding**), while ≥ 65% of extended proton heating and solar-wind acceleration across `~10–130 R_☉` is supplied by Alfvén-wave pressure work and reflection-driven turbulent dissipation mediated by the **Helicity Barrier** (`β_i ≤ 0.5`, `|σ_c| ≥ 0.4`).
- **Pre-Registered Discriminants**: Multi-species **Flux-Tube Energy Conservation** (`C1`) + 1D flux-tube ODE closure (`M0/M1/M2`), **Helicity Barrier** kinetic transition (`D1`), Carrington supergranulation wavelet & suprathermal-ion correlation (`D2`), and **Freeze-In Composition** topology gate (`D3`).

## Repository Layout

```text
.
├── AGENTS.md                       # Workspace storage, compute, and agent-skill policy
├── GLOSSARY.md                     # Canonical domain terminology
├── docs/
│   ├── adr/                        # Architecture & methodology decision records
│   └── agents/                     # GitHub issue-tracker, triage-label, and domain-doc specs
├── reports/
│   └── research/                   # Cited primary-source landscape surveys (open-field, AR loops, quiet Sun)
├── scripts/
│   └── pilot/                      # Pilot data ingestion and CDF/FITS schema inspection scripts (run on HPC)
└── .agents/skills/                 # Installed mattpocock/skills workflow suite (Wayfinder, grilling, etc.)
```

## Storage & Compute Policy

This repository intentionally stores **only** reports, domain documentation, lightweight analysis scripts, and configurations—never raw or processed FITS/CDF/HDF5 datasets.

Heavy datasets, conda environments, and batch runs live exclusively on remote HPC storage pointed to by `$CORONAL_ROOT` (with strict owner-only `umask 077` / `chmod go-rwx` permissions). Local machine/cluster paths are kept outside version control in `.local/scc-config.md`.

```bash
# On HPC compute node:
source "$CORONAL_ROOT/activate_env.sh"
python scripts/pilot/01_ingest_pilot_data.py
python scripts/pilot/inspect_cdf_schemas.py
```

## Workflow & Tracking

This investigation is organized with the [Wayfinder](.agents/skills/wayfinder/SKILL.md) cartography workflow tracked natively in **GitHub Issues** (`wayfinder:map`, sub-issues, and native blocking dependencies):

- **Shared Wayfinder Map**: [Solar Coronal Heating Mechanism Investigation](https://github.com/WenxuanLi492/solar-coronal-heating/issues/1)
