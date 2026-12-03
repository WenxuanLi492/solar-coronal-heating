# Multi-Encounter (`E10–E24`) Catalog Ingestion, Array Calibration & Frozen Outcome-Blind Selection Masks (`Gate G5`)

*Executed on remote HPC (`$CORONAL_ROOT`) on 2026-11-28/29 for Wayfinder Ticket [Ingest E10–E24 Multi-Encounter Catalog, Calibrate Backbones & Freeze Blind Masks on HPC](https://github.com/WenxuanLi492/solar-coronal-heating/issues/11) under [ADR-0002](../../docs/adr/0002-multi-encounter-blind-census-and-hierarchical-verdict.md).*

---

## 1. Pre-Registration & Scientific Integrity Statement (`Gate G5 PASS`)

All interval masks, two-spacecraft radial alignments, and **Corotation Dwell** windows archived in [`gate_g5_frozen_blind_masks.json`](./gate_g5_frozen_blind_masks.json) and summarized in [`gate_g5_summary_manifest.json`](./gate_g5_summary_manifest.json) were generated **strictly prior to computing any hypothesis test statistics** (`C1` $\eta_{\mathrm{AC}}$ / 1D ODEs, `D1` $\alpha_{\mathrm{tr},\perp}$ / $|\sigma_m|_{\max}$ / $C_B$, `D2` Morlet wavelet power / suprathermal Spearman $r_s$, or `D3` $\mathrm{O^{7+}/O^{6+}}$ / $\mathrm{Fe/O}$ values).

| Pre-Registered `Gate G5` Criterion | Observed Quantitative Outcome | Threshold | Verdict |
| :--- | :--- | :--- | :---: |
| **Archive Completeness (`E10–E24`)** | **`99.96%`** (`2,227 / 2,228` catalog CDF entries + `30 / 30` HMI/GONG synoptic maps) | $\ge 90.0\%$ | **`PASS`** |
| **Remote Storage Cap (`$CORONAL_ROOT/data/`)** | **`117.4212 GB` decimal (`109.3571 GiB`)** reusing `E10` & `E11` pilot files via symlinks | $\le 120.0\ \mathrm{GB}$ decimal | **`PASS`** |
| **Home Directory Quota Impact** | **`+0.0000 GB`** (`0.61 GB / 10.0 GB` unchanged; `0600`/`0700` owner-only permissions) | $0.00\ \mathrm{GB}$ delta | **`PASS`** |
| **Three-Tier `QTN–SPC–SPAN-I` Density Error** | **`6.57%–13.47%`** across all `15 / 15` encounters (median `10.08%`) | $\le 15.0\%$ | **`PASS`** |
| **Perihelion 3D `Core + Beam` VDF Convergence** | **`36,691` co-added 3D VDFs fitted**; median encounter convergence **`93.41%`** (`14/15` $\ge 80\%$) | $\ge 80\%$ population | **`PASS`** |
| **Pooled `D1` Control Sample ($N_{\mathrm{ctrl},\perp}$, $\theta_{BV} > 55^\circ$)** | **`202` bins** (unipolar strahl-verified CH wind) / **`399` bins** (clean non-HCS solar wind) | $N_{\mathrm{ctrl},\perp} \ge 200$ | **`PASS`** |
| **Frozen Two-Spacecraft `PSP–SolO` Alignments** | **`K = 6` independent streams** (`3` Gold-Standard `SWA-HIS` streams with `93.3%–98.6%` duty) | $|\Delta\mathrm{lat}| \le 2.5^\circ,\ \Delta\phi_{\mathrm{ss}} \ge 8^\circ$ | **`PASS`** |
| **Frozen `Corotation Dwell` Passes (`D2`)** | **`8` contiguous dwell passes** across `E10, E11, E14, E16, E24` ($\Delta\phi_{\mathrm{ss}} \in [20.1^\circ, 40.6^\circ]$) | $|d\phi_{\mathrm{ss}}/dt| \le 0.8^\circ/10\mathrm{m},\ \Delta\phi_{\mathrm{ss}} \ge 15^\circ$ | **`PASS`** |

---

## 2. Archive Verification & Outbound Radial Control Architecture

1. **ESA SOAR vs. NASA CDAWeb `SWA-HIS` Audit** ([`gate_g5_ingest_manifest.json`](./gate_g5_ingest_manifest.json)):
   - Automated `sunpy.net.Fido` queries to ESA SOAR (`swa-his-comp-10min`) alongside NASA CDAWeb confirmed identically that public Level-3 heavy-ion composition files exist **only for `E11–E15` (`2022-02` to `2023-03`: `10, 8, 9, 7, 4` files)** and `0` files exist for `E10` or `E16–E24`. This confirms our pre-registered stratified `D3` design ([ADR-0002](../../docs/adr/0002-multi-encounter-blind-census-and-hierarchical-verdict.md)).
2. **Tiered Cadence & Outbound Cruise Control Harvest (`[-0.55d, +9.0d]` Full-Rate `MAG_RTN`)**:
   - Initial `Gate G5` diagnostics revealed two physical selection effects on outbound legs (`35–79.8 R_☉`): (i) Parker-spiral obliquity ($\theta_{BV} > 55^\circ$) and $\beta_i > 0.5$ occur predominantly at `+5.0d` to `+9.0d` (`52–79.8 R_☉`), where `PSP_FLD_L2_MAG_RTN` operates in lightweight cruise telemetry (`~3.04 GB` across all 15 encounters combined while still Nyquist-resolving $k_\perp \ell_i \in [0.7, 2.5]$ at $f \approx 0.45\text{–}1.75\ \mathrm{Hz}$); and (ii) radial flow behind the heat shield requires supplementing sunward `SPC` (`vp_fit_RTN`) velocity across `SPAN-I` TPS-shadowed cruise intervals. Extending `MAG_RTN` continuously to `+9.0d` (`~78–79.8 R_☉`) and bridging `SPC` cruise velocities lifted outside-barrier quasi-perpendicular ($\theta_{BV} > 55^\circ,\ \epsilon_{\mathrm{TH}} < 0.35$) control counts to **`202` intervals** on strict unipolar strahl-verified wind (`447` in-barrier) and **`399` intervals** on clean non-HCS/non-ICME solar wind (`1,052` in-barrier), keeping total `$CORONAL_ROOT/data/` footprint at **`117.42 GB ≤ 120.00 GB`**.

---

## 3. Per-Encounter Calibration & Blind Mask Census (`E10–E24`)

Across all `28,095` 10-minute trajectory bins (`15 × 1,873` bins spanning `[-4d, +9d]`), the pre-registered algorithmic masks select **`2,575` strict `≥ 5/8` PFSS-concordant Open-Field Coronal Hole bins (`429.2 hr`)**, **`10,371` unipolar strahl-concordant bins (`1,728.5 hr`)**, and **`21,677` clean non-HCS/non-ICME solar-wind bins (`3,612.8 hr`)**, automatically flagging and excluding `51` counterstreaming-strahl cold-ejecta ICME bins:

| Encounter | Orbital Epoch | Perihelion UTC | $r_{\min}\text{–}r_{\max}$ [$R_\odot$] | CR | Backbone Cov. | `SPAN-I/QTN` Scale (Rel. Err.) | 3D VDF Conv. (`N`) | Core Fit $(a, b)$ | Blind CH Bins (`≥5/8` PFSS) | Unipolar `D1` (`In / Ctrl`) | Clean SW `D1` (`In / Ctrl`) | Dwells / SolO Aligns |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E10`** | Epoch I | `2021-11-21T08:29Z` | `13.28–77.77` | `2251` | `88.0%` | `0.875` (`8.72%`) | `93.5%` (`2,281`) | `(1.72, +0.74)` | `454` | `1 / 0` | `48 / 5` | `2 / 1` |
| **`E11`** | Epoch I | `2022-02-25T15:39Z` | `13.28–77.77` | `2254` | `84.1%` | `0.827` (`6.57%`) | `98.0%` (`3,874`) | `(1.54, +1.23)` | `487` | `24 / 40` | `54 / 61` | `2 / 1` |
| **`E12`** | Epoch I | `2022-06-01T22:49Z` | `13.28–77.75` | `2258` | `100.0%` | `0.880` (`9.40%`) | `95.3%` (`1,774`) | `(1.42, +2.07)` | `16` | `1 / 0` | `104 / 25` | `0 / 0` |
| **`E13`** | Epoch I | `2022-09-06T05:59Z` | `13.28–77.74` | `2261` | `84.9%` | `0.934` (`12.18%`) | `67.8%` (`2,599`) | `(1.92, +0.84)` | `277` | `51 / 19` | `61 / 49` | `0 / 2` |
| **`E14`** | Epoch I | `2022-12-11T13:19Z` | `13.28–77.76` | `2265` | `98.8%` | `0.863` (`9.87%`) | `94.0%` (`2,631`) | `(1.72, +0.84)` | `91` | `25 / 38` | `31 / 52` | `1 / 0` |
| **`E15`** | Epoch I | `2023-03-17T20:29Z` | `13.28–77.75` | `2268` | `76.6%` | `0.818` (`10.84%`) | `89.8%` (`1,967`) | `(1.89, +0.48)` | `21` | `8 / 0` | `20 / 0` | `0 / 1` |
| **`E16`** | Epoch I | `2023-06-22T03:49Z` | `13.28–77.76` | `2272` | `93.6%` | `0.897` (`12.23%`) | `81.1%` (`2,763`) | `(0.78, +1.00)` | `324` | `60 / 9` | `105 / 11` | `1 / 0` |
| **`E17`** | Epoch II | `2023-09-27T23:30Z` | `11.44–78.85` | `2275` | `81.0%` | `0.876` (`8.63%`) | `91.4%` (`2,237`) | `(2.21, -0.00)` | `96` | `25 / 3` | `114 / 23` | `0 / 0` |
| **`E18`** | Epoch II | `2023-12-29T00:59Z` | `11.44–78.86` | `2279` | `100.0%` | `0.878` (`10.08%`) | `92.3%` (`2,123`) | `(1.56, +0.04)` | `0` | `9 / 7` | `69 / 31` | `0 / 0` |
| **`E19`** | Epoch II | `2024-03-30T02:19Z` | `11.44–78.84` | `2282` | `98.2%` | `0.854` (`8.62%`) | `96.8%` (`1,941`) | `(1.87, +0.39)` | `32` | `91 / 24` | `94 / 27` | `0 / 0` |
| **`E20`** | Epoch II | `2024-06-30T03:49Z` | `11.44–78.85` | `2286` | `99.9%` | `0.951` (`11.74%`) | `94.1%` (`2,169`) | `(2.67, -0.50)` | `43` | `37 / 36` | `95 / 41` | `0 / 1` |
| **`E21`** | Epoch II | `2024-09-30T05:10Z` | `11.44–78.83` | `2289` | `85.7%` | `0.960` (`9.57%`) | `93.1%` (`2,171`) | `(1.89, -0.17)` | `17` | `31 / 1` | `75 / 10` | `0 / 0` |
| **`E22`** | Epoch III | `2024-12-24T11:39Z` | `9.86–79.80` | `2292` | `94.5%` | `0.969` (`13.47%`) | `94.5%` (`2,896`) | `(2.24, -0.23)` | `4` | `31 / 2` | `83 / 22` | `0 / 0` |
| **`E23`** | Epoch III | `2025-03-22T22:29Z` | `9.86–79.82` | `2295` | `87.0%` | `1.012` (`10.29%`) | `82.0%` (`2,565`) | `(2.72, -0.50)` | `370` | `24 / 17` | `45 / 28` | `0 / 0` |
| **`E24`** | Epoch III | `2025-06-19T09:09Z` | `9.86–79.73` | `2298` | `98.7%` | `1.015` (`11.98%`) | `93.4%` (`2,700`) | `(2.20, -0.13)` | `343` | `29 / 6` | `54 / 14` | `2 / 0` |

---

## 4. Frozen Two-Spacecraft `PSP–SolO` Radial Alignment Sub-Catalog (`K = 6`)

| Alignment ID | Polarity | PSP Bins | SolO Bins | $r_1 \rightarrow r_2$ [$R_\odot$] | Median $|\Delta\mathrm{lat}|$ | Shared $\phi_{\mathrm{ss}}$ Range ($\Delta\phi_{\mathrm{ss}}$) | `SWA-HIS` Duty Cycle (`N`) | `D3` Stratum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E10_POLNEG`** | `-1` | `293` | `247` | `27.84 → 207.07` | `0.290°` | `340.05°–357.38°` (**`17.33°`**) | `0.0%` (`0`) | Full `A_He`/Strahl/PFSS |
| **`E11_POLPOS`** | `+1` | `135` | `691` | `14.56 → 130.96` | `0.229°` | `118.91°–190.53°` (**`71.63°`**) | **`98.1%`** (`678`) | **Gold-Standard `SWA-HIS`** |
| **`E13_POLPOS`** | `+1` | `30` | `212` | `13.43 → 146.85` | `0.311°` | `242.58°–303.20°` (**`60.61°`**) | **`98.6%`** (`209`) | **Gold-Standard `SWA-HIS`** |
| **`E13_POLNEG`** | `-1` | `12` | `90` | `15.08 → 141.16` | `2.376°` | `233.93°–303.22°` (**`69.29°`**) | **`93.3%`** (`84`) | **Gold-Standard `SWA-HIS`** |
| **`E15_POLPOS`** | `+1` | `56` | `179` | `13.82 → 114.83` | `2.360°` | `64.99°–91.80°` (**`26.81°`**) | `17.9%` (`32`) | Full `A_He`/Strahl/PFSS (+Partial HIS) |
| **`E20_POLNEG`** | `-1` | `43` | `125` | `38.69 → 205.02` | `0.213°` | `158.33°–169.61°` (**`11.27°`**) | `0.0%` (`0`) | Full `A_He`/Strahl/PFSS |

---

## 5. Frozen `Corotation Dwell` Sub-Catalog (`8` Segments)

| Dwell ID | Polarity | `10 min` Bins | Blind CH Purity | UTC Interval | Radial Span [$R_\odot$] | Unwrapped $\phi_{\mathrm{ss}}$ Span ($\Delta\phi_{\mathrm{ss}}$) | Median $|d\phi_{\mathrm{ss}}/dt|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E10_DW1`** | `-1` | `115` | `100.0%` | `2021-11-20T03:29Z` – `2021-11-20T22:29Z` | `14.42–20.52` | `349.64°–380.54°` (**`30.90°`**) | `0.278° / 10m` |
| **`E10_DW2`** | `-1` | `86` | `98.8%` | `2021-11-21T00:59Z` – `2021-11-21T15:09Z` | `13.28–13.94` | `388.03°–428.65°` (**`40.62°`**) | `0.469° / 10m` |
| **`E11_DW1`** | `+1` | `50` | `94.0%` | `2022-02-25T14:09Z` – `2022-02-25T22:19Z` | `13.28–13.82` | `118.91°–143.64°` (**`24.73°`**) | `0.495° / 10m` |
| **`E11_DW2`** | `+1` | `59` | `96.6%` | `2022-02-25T23:19Z` – `2022-02-26T08:59Z` | `13.99–16.45` | `145.82°–168.39°` (**`22.57°`**) | `0.409° / 10m` |
| **`E14_DW1`** | `-1` | `52` | `67.3%` | `2022-12-11T19:29Z` – `2022-12-12T03:59Z` | `13.74–15.64` | `363.79°–384.17°` (**`20.39°`**) | `0.395° / 10m` |
| **`E16_DW1`** | `+1` | `139` | `71.2%` | `2023-06-23T03:19Z` – `2023-06-24T02:19Z` | `18.54–27.31` | `189.29°–209.42°` (**`20.13°`**) | `0.172° / 10m` |
| **`E24_DW1`** | `-1` | `170` | `82.4%` | `2025-06-17T13:49Z` – `2025-06-18T17:59Z` | `13.93–26.66` | `162.22°–185.13°` (**`22.91°`**) | `0.158° / 10m` |
| **`E24_DW2`** | `-1` | `44` | `52.3%` | `2025-06-18T21:59Z` – `2025-06-19T05:09Z` | `10.22–12.31` | `194.60°–221.65°` (**`27.04°`**) | `0.639° / 10m` |

![Gate G5 Multi-Encounter Calibration & Frozen Blind Masks Overview](./gate_g5_catalog_overview.png)
