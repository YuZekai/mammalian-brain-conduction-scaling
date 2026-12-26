# Brain size, white matter routing and sensitivity to conduction slowing in mammalian connectomes

Core analysis scripts accompanying the manuscript:

> **Brain size, white matter routing and sensitivity to conduction slowing in mammalian connectomes**  
> Zekai Yu, Haoyang Hu, Jialiang Zheng, Fei Yang, Feiwei Qin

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

## Data Directory Structure

`BRAIN_SCALING_ROOT` defaults to the repository directory:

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
        │               ├── conn_100/*.npy      (221 scans across 121 species)
        │               └── coords/*.npy
        └── human_enigma/
            ├── conte69_32k_lh.gii
            ├── conte69_32k_rh.gii
            ├── schaefer_200_conte69.csv
            ├── strucMatrix_ctx_schaefer_200.csv
            ├── strucMatrix_ctx_dk68.csv
            └── enigma_d_icv_7disorders.csv     (ENIGMA Toolbox cortical thinning maps)
```

## Data Sources

1. **MaMI mammalian connectome dataset** (221 diffusion MRI scans across 121 nonhuman species; Assaf et al., 2020): Zenodo DOI [10.5281/zenodo.4003835](https://doi.org/10.5281/zenodo.4003835)
2. **Human Connectome Project (HCP-200) structural matrices, `conte69_32k` surfaces, and ENIGMA seven-disorder cortical thinning maps (`d_icv`)**: [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA) (Larivière et al., 2021)

## Scripts and Expected Outputs

- `01_cross_species_scaling.py` — Computes 221-scan and 121-species geometric–structural spectral alignment (`r = 0.780`, `P = 5.34e-26`), white-matter path compression (`r = 0.764`, `P = 2.38e-24`), white-to-gray-matter super-allometry (`exponent = 1.176`, `R^2 = 0.958`), and three-tier conduction delay exponents (`0.326` local geometry, `0.298` constant-velocity structural paths, `0.168` variable-speed structural paths; speedup `r = 0.962`, `P = 5.11e-69`). Writes `results/mami_221_scans_metrics.csv` and `results/mami_species_metrics.csv`.
- `02_pgls_and_multiscale.py` — Runs phylogenetic generalized least squares (`Pagel's lambda`), within-order regressions across five mammalian orders, eight robustness specifications (`k = 6, 10, 15`, `K = 5, 10, 20`, binary edges, density/SNR controls), hemisphere symmetry, replicate scan ICC, and multiscale sensitivity. Writes `results/pgls_and_multiscale_summary.csv`.
- `03_budget_optimization.py` — Performs continuous bounded Brent minimization of the conduction-budget model (Eqs. 8–9) yielding optimal fast-tier allocations (`6.01%` macaque, `7.80%` human) and `p0` parameter sensitivity (`0.02–0.07`). Writes `results/budget_optimization_sensitivity.csv`.
- `04_simulate_kuramoto.py` — Runs 20-seed paired delayed-Kuramoto oscillator simulations across 33 MaMI species and the human HCP-200 reference for velocity-gain reduction, 5% edge deletion, matched fractional slowing (`25%`, `50%`, `75%`), and fixed `3.2 m/s` speed ceiling. Writes `results/runs.csv`, `results/species.csv`, `results/fixed_runs.csv`, and `results/fixed_species.csv`.
- `05_analyze_kuramoto.py` — Computes paired relative and absolute synchrony losses (`gain75 r = 0.940` vs. `edge5 r = -0.254`), baseline-synchrony-adjusted HC3 regressions, PGLS controls, and leave-one-order-out checks. Writes `results/statistics.csv` and `results/fixed_statistics.csv`.
- `06_clinical_enigma_spin.py` — Evaluates human HCP-200 (`conte69_32k`) travel times (`62.61 -> 10.81 ms`, `5.79x` speedup) and ENIGMA seven-disorder cortical thinning correlations (`mean Delta r = +0.411` vs. geometry, nearest spin `P = 0.047`, bijective Hungarian spin `P = 0.052`; vs. unweighted structural connectivity `+0.072`, `P = 0.949 / 0.458`). Writes `results/clinical_spins.csv`.
- `07_sensitivity_checks.py` — Runs the all-221-scan velocity-scaling exponent sweep (`gamma = 0.00–0.22` in `0.01` steps: `r = 0.761` at `gamma = 0`; `r = 0.955–0.964` across `gamma = 0.10–0.22`), binomial taxonomy harmonization (`n = 120`: `0.782 / 0.761`; `n = 119`: `0.780 / 0.760`), and Holm-corrected leave-one-order-out inverse-U checks across all nine matched-slowing conditions (`7/9` all, `7/9` excl. human, `6/9` excl. primates, `4/9` excl. bats). Writes `results/gamma_sensitivity_221scans.csv`.

## Usage

These scripts are shared for peer review and reproducibility verification of the accompanying manuscript. Figure-layout and visualization scripts are available from the corresponding author upon reasonable request. All rights reserved.
