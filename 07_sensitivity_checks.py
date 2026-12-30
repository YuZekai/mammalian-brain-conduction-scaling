"""Reproducible sensitivity checks across all 221 MaMI scans (121 species) and 34 Kuramoto networks:
1. Velocity-scaling exponent sweep (gamma = 0.00 to 0.22 in 0.01 increments).
2. Binomial taxonomy harmonization (merging domestic/wild pig, rabbit, and rat pairs; separating mixed Oryx).
3. Leave-one-order-out inverse-U sensitivity across the 9 matched-slowing panels (Fig. 6).
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path

ROOT = Path(os.environ.get("BRAIN_SCALING_ROOT", str(Path(__file__).resolve().parent)))
MAMI = ROOT / "data" / "raw" / "mami" / "data"
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(parents=True, exist_ok=True)
SCANS_CSV = RES / "mami_221_scans_metrics.csv" if (RES / "mami_221_scans_metrics.csv").exists() else ROOT / "data" / "processed" / "mami_221_scans_metrics.csv"


def run_gamma_sweep():
    info = pd.read_csv(MAMI / "info" / "info.csv")
    extra = pd.read_csv(MAMI / "info" / "extra_info.csv")
    df_meta = info.merge(extra, on=["Order", "Filename"], how="inner")
    df_scans = pd.read_csv(SCANS_CSV)
    df_meta = df_meta.merge(df_scans[["Filename", "tau_geo_ms"]], on="Filename", how="inner")
    df_sp = pd.read_csv(RES / "mami_species_metrics.csv")

    scans = []
    for _, r in df_meta.iterrows():
        pw = MAMI / "connectivity" / "mami" / "conn_100" / f"{r['Filename']}.npy"
        pc = MAMI / "connectivity" / "mami" / "coords" / f"{r['Filename']}.npy"
        if not (pw.exists() and pc.exists()):
            continue
        W = np.load(pw).astype(float); W = 0.5 * (W + W.T); np.fill_diagonal(W, 0.0); W = np.log1p(W)
        C = np.load(pc).astype(float) * float(r["DTI resolution"])
        D = squareform(pdist(C)); iu = np.triu_indices(len(C), k=1)
        scans.append((r["Name"], float(r["BR"]), float(r["tau_geo_ms"]), W, D, iu))

    gammas = np.round(np.arange(0.00, 0.225, 0.01), 2)
    out_rows = []
    for g in gammas:
        per_scan = []
        for nm, br, t_geo, W, D, iu in scans:
            vmax = 3.2 * (br ** g)
            ve = 1.5 + (vmax - 1.5) * (W / (W.max() + 1e-12))
            ts = shortest_path(np.where(W > 0, D / ve, np.inf), directed=False)[iu]
            t_sc = float(np.mean(ts[np.isfinite(ts)]))
            per_scan.append((nm, t_sc, t_geo / t_sc))
        df_g = pd.DataFrame(per_scan, columns=["Name", "tau_sc", "speedup"]).groupby("Name", as_index=False).mean()
        m = df_sp[["Name", "log10_BR"]].merge(df_g, on="Name")
        sl, _, _, _, _ = stats.linregress(m["log10_BR"], np.log10(m["tau_sc"]))
        r_sp, p_sp = stats.pearsonr(m["log10_BR"], m["speedup"])
        out_rows.append({"gamma": g, "delay_exponent": sl, "speedup_r": r_sp, "speedup_p": p_sp})
    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(RES / "gamma_sensitivity_221scans.csv", index=False)
    print(df_out[df_out["gamma"].isin([0.0, 0.10, 0.15, 0.18, 0.22])].to_string(index=False))


def run_taxonomy_check():
    df_scans = pd.read_csv(SCANS_CSV)
    df_scans["spec_align_10"] = 1.0 - df_scans["spec_div_10"]
    df_scans["spec_align_20"] = 1.0 - df_scans["spec_div_20"]
    info = pd.read_csv(MAMI / "info" / "info.csv")[["Filename", "Species"]].rename(columns={"Species": "Binomial"})
    df = df_scans.merge(info, on="Filename", how="left")
    sp_clean = df["Binomial"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.lower()

    def eval_group(gcol, label):
        sp = df.groupby(gcol, as_index=False)[["log10_BR", "spec_align_10", "spec_align_20", "path_compression_ratio"]].mean()
        ra10, _ = stats.pearsonr(sp["log10_BR"], sp["spec_align_10"])
        ra20, _ = stats.pearsonr(sp["log10_BR"], sp["spec_align_20"])
        rc, _ = stats.pearsonr(sp["log10_BR"], sp["path_compression_ratio"])
        print(f"{label:38s}: n={len(sp):3d}, align(K=10) r={ra10:.3f}, align(K=20) r={ra20:.3f}, comp r={rc:.3f}")

    # 1. Merge Sus scrofa (Porcine / Wild Boar) & Oryctolagus cuniculus (Rabbit / Wild Rabbit), split Oryx by Binomial
    g1 = df["Name"].replace({"Wild Boar": "Porcine", "Wild Rabbit": "Rabbit"}).copy()
    oryx_m = df["Name"] == "Oryx"
    g1.loc[oryx_m] = sp_clean.loc[oryx_m]
    df["grp_pig_rabbit_oryx"] = g1
    eval_group("grp_pig_rabbit_oryx", "Merge pig/rabbit + split Oryx")

    # 2. Also merge Rattus norvegicus (Rat / Wild Rat)
    df["grp_plus_rat"] = g1.replace({"Wild Rat": "Rat"})
    eval_group("grp_plus_rat", "Merge pig/rabbit/rat + split Oryx")


def run_leave_one_order_out():
    from statsmodels.stats.multitest import multipletests
    s = pd.read_csv(RES / "species.csv")
    f = pd.read_csv(RES / "fixed_species.csv").set_index("Name").loc[s.Name]
    x_all = s.logV.to_numpy()
    human = s.Name.str.startswith("Human").values
    panels = dict(zip("ABCDEFGHI", [d[pref + "slow" + str(n)].to_numpy() for d, pref in [(s, ""), (s, "abs_"), (f, "fixed_")] for n in (25, 50, 75)]))

    def inv_u_p(x, y):
        X = np.c_[np.ones(len(x)), x, x * x]
        b = sm.OLS(y, X).fit(cov_type="HC3", use_t=True)
        p_ends = [stats.t.sf(sign * (b.params @ c) / np.sqrt(c @ b.cov_params() @ c), len(y) - 3)
                  for c, sign in [(np.array([0, 1, 2 * x.min()]), 1), (np.array([0, 1, 2 * x.max()]), -1)]]
        return max(p_ends) if b.params[2] < 0 else 1.0

    subsets = [
        ("All 34 networks", np.ones(len(s), dtype=bool)),
        ("Excl. Human (33)", ~human),
        ("Excl. Human & Chiroptera", ~human & (s["Order"].values != "Chiroptera")),
        ("Excl. Human & Primates", ~human & (s["Order"].values != "Primates")),
    ]
    for label, mask in subsets:
        pvals = [inv_u_p(x_all[mask], y[mask]) for y in panels.values()]
        p_holm = multipletests(pvals, method="holm")[1]
        print(f"{label:28s}: {int(np.sum(p_holm < 0.05))}/9 panels support inverse-U (Holm p<0.05)")


if __name__ == "__main__":
    run_gamma_sweep()
    run_taxonomy_check()
    run_leave_one_order_out()
