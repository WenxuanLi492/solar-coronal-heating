# Pilot Data Ingestion & Gate G1–G2 Open-Field Calibration Audit

*Executed on remote HPC (`$CORONAL_ROOT`) on 2026-11-27 for Wayfinder Ticket [Ingest Pilot Datasets, Install sunkit-magex & Audit Open-Field Instrument Calibrations on HPC](https://github.com/WenxuanLi492/solar-coronal-heating/issues/8).*

---

## 1. Environment & Gate G1 Storage / Integrity Verification (`PASS`)

- **PFSS Stack Addition**: Installed `sunkit-magex 1.2.0` (`streamtracer 2.7.0`, `scikit-image 0.26.0`) inside `$CORONAL_ROOT/envs/coronal_heating` (`pfss.tracing.PerformanceTracer` verified; note that deprecated `FortranTracer` alias in `sunkit-magex 1.2.0` has an upstream `super()` bug and must not be called).
- **Storage & Privacy Audit** ([gate_g1_ingest_manifest.json](./gate_g1_ingest_manifest.json)):
  - **Files Ingested**: `188 / 188` files (`failed_files = 0`, `file_completeness_ratio = 1.0000`), including 6 direct SPDF `SQTN` L3 electron-density files, CR 2251 & CR 2254 SDO/HMI pole-filled (`hmi.synoptic_mr_polfil_720s`) and standard synoptic radial magnetograms, NSO/GONG `mrzqs` synoptic magnetograms, 11 daily SDO/AIA `193 Å` coronal-hole maps, 6 Solar Orbiter `EUI-FSI174` maps, and cached 10-minute JPL Horizons `HeliographicCarrington` trajectories (plus 11 `PSP_ISOIS-EPILO_L2-IC` 20–100 keV proton files added for `D2`, bringing total pilot footprint to `17.84 GB ≤ 20.0 GB`).
  - **Total Disk Footprint (`data/`)**: **`16.9723 GB` decimal (`15.8067 GiB`)** initial (`17.8372 GB` with `EPILO_L2-IC`), strictly within the **`≤ 20.0 GB`** pilot ceiling (`gate_g1_pass = true`).
  - **Home Quota Impact**: `+0.0000 GB` (zero home-directory data/cache leakage).
  - **Permissions**: Strict owner-only permissions preserved across `$CORONAL_ROOT` (`drwx--S---`), `data/` (`drwx--S---`), and `runs/pilot_audit/` (`drwx------`).

---

## 2. Gate G2 Three-Tier Density Cross-Calibration & 3D VDF Core–Beam Separation (`PASS`)

Full metrics archived in [gate_g2_moments_vdf_audit.json](./gate_g2_moments_vdf_audit.json) and illustrated in [gate_g2_calibration_overview.png](./gate_g2_calibration_overview.png):

| Window | Total Grid (`1 min`) | Valid Backbone Coverage | `QTN` Tier-1 Mins | `SPC` Tier-2 Mins | `SPAN-I` Tier-3 Mins | `SPAN-I` Scale to `QTN` | `SPC` Scale to `QTN` | Post-Cal Median Rel. Error vs `QTN` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **W1: PSP E11** (`2022-02-24..28`) | `7,200` | **`95.71%`** | `1,944` | `669` | `4,278` | `0.8125` | `0.3060` | **`6.55%`** (`SPAN-I`, `1,090` m) / **`8.03%`** (`SPC`, `484` m) |
| **W2: PSP E10** (`2021-11-18..23`) | `8,640` | **`99.85%`** | `8,553` | `0` | `74` | `0.8559` | `1.0000` | **`10.79%`** (`SPAN-I`, `5,443` m) |
| **W1: SolO E11** (`2022-02-26..03-04`) | `10,080` | **`90.57%`** (`PAS`) / **`99.99%`** (`MAG`) | — | — | — | — | — | `928` valid `10 min` `SWA-HIS` records (`O⁷⁺/O⁶⁺` median = **`0.0613 ≤ 0.10`**) |

- **Gate G2 Density Verdict**: Max overlap median relative error = **`10.79% ≤ 15.0%` (`PASS`)**.
- **Gate G2 48-Hour 3D Detector-Grid Bi-Maxwellian (`Core + Anisotropic Proton Beam`) VDF Audit**:
  - **Crucial methodological finding**: Fitting single `3.5 s` sweeps or collapsing gyrophase into 2D `(v_para, v_perp)` energy-flux bins fails (`18.6%–37.9%` convergence) because (i) single-sweep discrete ion counts introduce a ~22% Poisson L1 floor, (ii) spacecraft-frame energy $E_i$ varies with gyrophase so $J_E \propto E_i^2 f(v_\parallel, v_\perp)$ breaks under gyrophase averaging, and (iii) the sunward TPS-shadowed boundary anode (`phi ≈ 174°`, Livi et al. 2022) artificially zeroes wing flux. Co-adding consecutive unclipped sweeps (`Δθ_B < 18°`, including zero-count bins!) directly on the 2,048-bin 3D detector grid while masking the TPS-shadowed boundary anode resolved all three biases:
    - **W1 (`PSP E11 48h`, `2022-02-25..26`)**: **`5,065 / 5,202` converged (`97.37% ≥ 80%`)**, median 3D core flux residual = **`14.77% < 20%`**; isolating the proton core from the secondary proton beam (`n_b / n_c = 0.431`) raises median temperature anisotropy from single-fluid L3 `1.722` to **`T_⊥,c / T_∥,c = 4.049`** (`2.17×` beam-decontamination boost; linear empirical relation `aniso_core ≈ 1.511 * aniso_L3 + 1.267`).
    - **W2 (`PSP E10 48h`, `2021-11-20..21`)**: **`2,138 / 2,281` converged (`93.73% ≥ 80%`)**, median 3D core flux residual = **`14.94% < 20%`**; isolating the core (`n_b / n_c = 0.434`) raises median anisotropy from L3 `1.727` to **`T_⊥,c / T_∥,c = 3.676`** (`2.14×` boost; `aniso_core ≈ 1.703 * aniso_L3 + 0.762`).

---

## 3. Gate G2 8-Member Ballistic–PFSS Connectivity & Polarity Validation (`PASS`)

Full ensemble diagnostics archived in [gate_g2_pfss_connectivity.json](./gate_g2_pfss_connectivity.json) (accounting for JSOC HMI synoptic `CDELT1 = -0.1°` longitude orientation vs. GONG `CDELT1 = +1.0°`, zero-monopole correction, `14.1844°/day` sidereal Carrington rate, `SPAN-E` `120–450 eV` strahl anisotropy, and `45 min` switchback-filtered `B_r` polarity):

- **PSP E11 (`CR 2254`)**: **`8 / 8` members** achieve `≥ 70%` dominant coronal-hole polarity agreement (`97.7%–100.0%` CH match; overall multi-sector match `88.4%–92.5%` on HMI, `64.6%–68.4%` on GONG); source-surface longitude ensemble spread `σ(φ_ss) = 0.22°`.
- **Solar Orbiter E11 (`CR 2254`)**: **`8 / 8` members** achieve `≥ 70%` dominant coronal-hole polarity agreement (`89.6%–94.5%` on HMI, `100.0%` on GONG); `σ(φ_ss) = 0.12°`.
- **PSP E10 (`CR 2251`)**: **`5 / 8` members** achieve `≥ 70%` dominant coronal-hole polarity agreement (`100.0%` on GONG `R_ss = 1.8, 2.0 R_☉`, `87.6%` on GONG `2.5 R_☉`, `71.9%–73.1%` on HMI `1.8, 2.0 R_☉`, while `R_ss = 2.5–3.0 R_☉` HMI sits right at `69.0%–69.3%`, favoring `R_ss ≈ 1.8–2.2 R_☉` during E10 in agreement with Badman et al. 2023 / Bale et al. 2023).
- **Autonomous Recovery of the E11–SolO Grazing Radial Alignment**:
  - Shared negative-polarity coronal-hole source-surface longitude band `φ_ss ∈ [60.66°, 136.67°]` with exact heliographic latitude co-alignment (`lat ≈ -3.88°` at `φ_ss ≈ 125°–149°`, `|Δlat| < 0.1°` at perihelion apex!), mapping `2022-02-24T19:20`–`2022-02-25T12:30 UTC` at PSP (`104` 10-min bins) directly to `2022-02-26T14:50`–`2022-03-05T00:00 UTC` at Solar Orbiter (`471` 10-min bins).

![Gate G2 Calibration & Connectivity Overview](./gate_g2_calibration_overview.png)
