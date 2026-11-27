# Solar Coronal Heating Investigation

Workspace for investigating the solar coronal heating mechanism using the Wayfinder workflow (`mattpocock/skills`).

## Storage & Compute Policy (Mandatory)

- **Local repository**: Keep lightweight! Store **only** reports, literature notes (`reports/`), domain documentation (`GLOSSARY.md`, `docs/`), and small analysis scripts/configs (`scripts/`). **Do NOT download, store, or commit raw/processed datasets, simulation outputs, large FITS/CDF/HDF5/NetCDF files, or heavy intermediate artifacts locally.**
- **Remote data & compute (HPC / BU SCC)**: Store all datasets, simulation outputs, caches, conda environments, and heavy compute artifacts remotely under `$CORONAL_ROOT` (see gitignored local config `.local/scc-config.md` for SSH host alias, cluster path, activation script, and SGE project details).
- **Privacy requirement**: Remote storage under `$CORONAL_ROOT` is strictly owner-only (`drwx--S---`, `user::rwx`, `group::---`, `other::---`). Preserve owner-only permissions (`chmod go-rwx` / `umask 077`) on all newly created files and subdirectories, and never commit personal usernames, cluster home paths, or credentials to this public repository.

## Agent skills

Full `mattpocock/skills` suite (`engineering`, `productivity`, and `misc` — 31 skills) installed under `.agents/skills/`.

### Issue tracker

GitHub Issues on `WenxuanLi492/solar-coronal-heating` (via `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical triage role labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at repo root). See `docs/agents/domain.md`.
