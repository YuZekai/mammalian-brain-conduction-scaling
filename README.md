# Brain size, white matter routing and sensitivity to conduction slowing in mammalian connectomes

Core analysis scripts accompanying the manuscript:

> **Brain size, white matter routing and sensitivity to conduction slowing in mammalian connectomes**  
> Zekai Yu, Haoyang Hu, Jialiang Zheng, Fei Yang, Feiwei Qin

All scripts compute numerical tables and statistics only (no figure-plotting dependencies, and no raw public datasets are redistributed in this repository).

## Environment

Tested with Python 3.8.6 and:
- `numpy == 1.24.3`
- `scipy == 1.10.1`
- `pandas == 2.0.3`
- `statsmodels == 0.14.1`

## Quick Start

```bash
pip install numpy==1.24.3 scipy==1.10.1 pandas==2.0.3 statsmodels==0.14.1

export BRAIN_SCALING_ROOT=/path/to/project_root

python 01_cross_species_scaling.py
python 02_pgls_and_multiscale.py
python 03_budget_optimization.py
python 04_simulate_kuramoto.py
python 05_analyze_kuramoto.py
python 06_clinical_enigma_spin.py
python 07_sensitivity_checks.py
```

On Windows PowerShell:
```powershell
$env:BRAIN_SCALING_ROOT = "C:\path\to\project_root"
python 01_cross_species_scaling.py
python 02_pgls_and_multiscale.py
python 03_budget_optimization.py
python 04_simulate_kuramoto.py
python 05_analyze_kuramoto.py
python 06_clinical_enigma_spin.py
python 07_sensitivity_checks.py
```

## Repository Files

- `mesh_utils.py` — Shared GIFTI (`.gii`) cortical surface vertex loader used by scripts `04` and `06`.
- `kuramoto_cohort.csv` — 34-network cohort manifest (`Name`, `Order`, `BR`) for the 33 MaMI species and human HCP-200 reference used in scripts `04`, `05`, and `07`.
- `01_cross_species_scaling.py` through `07_sensitivity_checks.py` — Complete numerical analysis pipeline.

## Data Directory Structure

`BRAIN_SCALING_ROOT` defaults to the repository directory (all outputs are written to `./results/`):

```text
BRAIN_SCALING_ROOT/
└── data/
    └── raw/
        ├── mami/
        │   └── data/
        │       ├── info/
        │       │   ├── info.csv
        │       │   └── extra_info.csv
        │       └── connectivity/
        │           └── mami/
        │               ├── conn_50/*.npy
        │               ├── conn_100/*.npy
        │               ├── conn_150/*.npy
        │               └── coords/*.npy
        └── human_enigma/
            ├── conte69_32k_lh.gii
            ├── conte69_32k_rh.gii
            ├── aparc_conte69.csv
            ├── schaefer_200_conte69.csv
            ├── strucMatrix_ctx.csv
            ├── strucLabels_ctx.csv
            ├── strucMatrix_ctx_schaefer_200.csv
            ├── asd_meta-analysis_case-controls_CortThick.csv
            ├── mddadult_case-controls_CortThick.csv
            ├── tlemtsl_case-controls_CortThick.csv
            ├── allepi_case-controls_CortThick.csv
            ├── scz_case-controls_CortThick.csv
            ├── 22q_case-controls_CortThick.csv
            └── ocdadults_case-controls_CortThick.csv
```

## Data Sources

1. **MaMI mammalian connectome dataset** (Assaf et al., 2020): Zenodo DOI [10.5281/zenodo.7143143](https://doi.org/10.5281/zenodo.7143143). Inner-joining `info.csv` and `extra_info.csv` on `["Order", "Filename"]` yields 221 scans across 121 unique `Name` entries (4 scans with mismatched `Order` labels across the two metadata tables—`Armadillo`, `CommonTreeShrew`, `Hyrax1`, `Hyrax2`—are excluded and logged by `01_cross_species_scaling.py`).
2. **Human Connectome Project (HCP) structural matrices (`DK-68` and `Schaefer-200`), `conte69_32k` surfaces, and ENIGMA seven-disorder cortical thinning maps (`d_icv`)**: [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA) (Larivière et al., 2021).

## Scripts and Expected Outputs

- `01_cross_species_scaling.py` — Computes 221-scan and 121-species geometric–structural spectral alignment (`K = 10`: `r = 0.780`, `P = 5.34e-26`; `K = 20`: `r = 0.788`, `P = 7.88e-27`; default multi-threaded BLAS on NumPy 1.24.3, whereas single-threaded BLAS yields `0.770` / `0.780` due to zero-eigenvalue basis ordering on disconnected scans), white-matter path compression (`r = 0.764`, `P = 2.38e-24`), white-to-gray-matter super-allometry (`exponent = 1.176`, `R^2 = 0.958`), and conduction delay exponents (`0.326` local geometry, `0.168` variable-speed structural paths; speedup `r = 0.962`, `P = 5.11e-69`). Writes `results/mami_221_scans_metrics.csv` and `results/mami_species_metrics.csv`.
- `02_pgls_and_multiscale.py` — Runs phylogenetic generalized least squares (`Pagel's lambda`) controlling for density and SNR, eight robustness specifications (`k_NN = 6, 10, 15`, `K = 5, 10, 20`, binary edges, LH/RH intra-hemispheric), and multi-parcellation scaling (`conn_50`, `conn_100`, `conn_150`; `n = 116` species with files across all three scales). Writes `results/pgls_results.csv`, `results/mami_multiscale_50_100_150.csv`, and `results/mami_sensitivity_sweep.csv`.
- `03_budget_optimization.py` — Performs continuous bounded Brent minimization of the conduction-budget model (Eqs. 8–9) yielding optimal fast-tier allocations (`6.01%` macaque, `7.80%` human) and `p0` parameter sensitivity (`0.02–0.07`). Writes `results/budget_optimization_sensitivity.csv`.
- `04_simulate_kuramoto.py` — Runs 20-seed paired delayed-Kuramoto oscillator simulations across the 34 networks in `kuramoto_cohort.csv` (33 MaMI species + human HCP-200) for both the main conditions (`intact`, `gain75`, `edge5`, `slow25`, `slow50`, `slow75`) and the fixed `3.2 m/s` speed ceiling (`fixed_intact`, `fixed_slow25`, `fixed_slow50`, `fixed_slow75`). Writes `results/runs.csv` and `results/fixed_runs.csv` (use `--main-only` or `--fixed` to run one batch separately).
- `05_analyze_kuramoto.py` — Computes paired relative and absolute synchrony losses (`gain75 r = 0.940` vs. `edge5 r = -0.254`), baseline-synchrony-adjusted HC3 regressions, PGLS controls, and fixed-ceiling summaries. Writes `results/paired_changes.csv`, `results/species.csv`, `results/statistics.csv`, `results/fixed_species.csv`, `results/fixed_statistics.csv`, and `results/new_means.csv`.
- `06_clinical_enigma_spin.py` — Evaluates human HCP-200 (`conte69_32k`) travel times (`62.61 -> 10.81 ms`, `5.79x` speedup) and DK-68 ENIGMA seven-disorder cortical thinning spin tests (`mean Delta r = +0.411` vs. geometry, nearest spin `P = 0.047`, bijective Hungarian spin `P = 0.052`; vs. row-normalized structural connectivity `+0.072`, `P = 0.949 / 0.458`). Writes `results/clinical_spins.csv`.
- `07_sensitivity_checks.py` — Runs the all-221-scan velocity-scaling exponent sweep (`gamma = 0.00–0.22` in `0.01` steps: `r = 0.761` at `gamma = 0`; `r = 0.955–0.964` across `gamma = 0.10–0.22`), binomial taxonomy harmonization (`n = 120`: `K = 10` align `0.782` / comp `0.761`; `n = 119`: `K = 10` align `0.780` / comp `0.760`), and Holm-corrected leave-one-order-out inverse-U checks across all nine matched-slowing conditions (`7/9` all, `7/9` excl. human, `6/9` excl. primates, `4/9` excl. bats). Writes `results/gamma_sensitivity_221scans.csv`.

## Usage

These scripts are shared for peer review and reproducibility verification of the accompanying manuscript. All rights reserved.
