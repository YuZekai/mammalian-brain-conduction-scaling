from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats, sparse
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh, svd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("BRAIN_SCALING_ROOT", str(HERE)))
MAMI_DIR = os.path.join(str(DATA_ROOT), "data", "raw", "mami", "data")
OUT_DIR = os.path.join(str(HERE), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def gini_coeff(x):
    x = np.asarray(x, dtype=float)
    x = x[x > 0]
    if len(x) < 2:
        return np.nan
    x = np.sort(x)
    n = len(x)
    cumx = np.cumsum(x)
    return (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n


def normalized_laplacian_eigs(W, k=20):
    W = np.asarray(W, dtype=float)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    # Handle isolated nodes safely
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L = np.eye(len(W)) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
    L = 0.5 * (L + L.T)
    vals, vecs = eigh(L)
    # Skip trivial zero mode(s): take modes 1..k (0-indexed)
    return vals[1:k+1], vecs[:, 1:k+1]


def subspace_divergence(U, V):
    """1 - mean(cos(principal angles)) between two k-dim orthonormal subspaces."""
    M = U.T @ V
    s = svd(M, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return 1.0 - np.mean(s)


def build_geometric_graph(D_mm, k_nn=10):
    """Pure 3D cortical neighborhood graph (k-NN with Gaussian distance weights)."""
    n = D_mm.shape[0]
    W_geo = np.zeros((n, n), dtype=float)
    D_knn = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(D_knn, 0.0)

    # Collect k nearest neighbors per node
    nn_dists = []
    for i in range(n):
        idx = np.argsort(D_mm[i])[1:k_nn+1]
        nn_dists.extend(D_mm[i, idx])
    sigma = np.median(nn_dists)
    if sigma <= 0:
        sigma = 1.0

    for i in range(n):
        idx = np.argsort(D_mm[i])[1:k_nn+1]
        for j in idx:
            d = D_mm[i, j]
            w = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
            W_geo[i, j] = max(W_geo[i, j], w)
            W_geo[j, i] = max(W_geo[j, i], w)
            D_knn[i, j] = min(D_knn[i, j], d)
            D_knn[j, i] = min(D_knn[j, i], d)

    # Geodesic-like shortest path along 3D cortical k-NN manifold
    D_geo = shortest_path(D_knn, directed=False)
    return W_geo, D_geo


def analyze_single_brain(row):
    fn = row["Filename"]
    conn_path = os.path.join(MAMI_DIR, "connectivity", "mami", "conn_100", f"{fn}.npy")
    coord_path = os.path.join(MAMI_DIR, "connectivity", "mami", "coords", f"{fn}.npy")
    if not (os.path.exists(conn_path) and os.path.exists(coord_path)):
        return None

    W_raw = np.load(conn_path).astype(float)
    coords_vox = np.load(coord_path).astype(float)
    res_mm = float(row["DTI resolution"])
    coords_mm = coords_vox * res_mm

    n = W_raw.shape[0]
    if n != 200 or coords_mm.shape[0] != 200:
        return None

    # Symmetrize & zero diagonal
    W = 0.5 * (W_raw + W_raw.T)
    np.fill_diagonal(W, 0.0)
    W_log = np.log1p(W)

    # Pairwise physical Euclidean distance (mm)
    D_euc = squareform(pdist(coords_mm, metric="euclidean"))
    iu = np.triu_indices(n, k=1)
    d_vec = D_euc[iu]
    w_vec = W[iu]
    wlog_vec = W_log[iu]

    # Network density
    density = np.mean(w_vec > 0)

    # Hemisphere split (MaMI conn_100: 100 LH + 100 RH)
    hemi = np.array([0] * 100 + [1] * 100)
    same_hemi = (hemi[iu[0]] == hemi[iu[1]])

    # Brain linear scale (mm)
    br_cm3 = float(row["BR"])
    R_mm = (br_cm3 ** (1.0 / 3.0)) * 10.0

    # Pure 3D cortical geometry k-NN graph
    W_geo, D_geo = build_geometric_graph(D_euc, k_nn=10)
    d_geo_vec = D_geo[iu]
    finite_geo = np.isfinite(d_geo_vec)
    mean_d_euc_mm = np.mean(d_vec)
    mean_d_geo_mm = np.mean(d_geo_vec[finite_geo]) if np.any(finite_geo) else np.nan
    geo_tortuosity = mean_d_geo_mm / mean_d_euc_mm if mean_d_euc_mm > 0 else np.nan

    # 1. Geometry vs Connectome Spectral Divergence (k=10 and k=20 eigenmodes)
    _, U_geo20 = normalized_laplacian_eigs(W_geo, k=20)
    _, U_sc20 = normalized_laplacian_eigs(W_log, k=20)
    spec_div_10 = subspace_divergence(U_geo20[:, :10], U_sc20[:, :10])
    spec_div_20 = subspace_divergence(U_geo20[:, :20], U_sc20[:, :20])

    # 2. Long-range structural expressway metrics (top 25% physical distance)
    d_thr75 = np.percentile(d_vec, 75)
    lr_mask = d_vec >= d_thr75
    lr_intra_mask = lr_mask & same_hemi
    lr_inter_mask = lr_mask & (~same_hemi)

    tot_w = np.sum(w_vec) + 1e-12
    lr_weight_frac = np.sum(w_vec[lr_mask]) / tot_w
    lr_intra_weight_frac = np.sum(w_vec[lr_intra_mask]) / (np.sum(w_vec[same_hemi]) + 1e-12)
    lr_inter_weight_frac = np.sum(w_vec[lr_inter_mask]) / tot_w

    # Weight concentration (Gini) among existing long-range intra-hemispheric connections
    lr_intra_gini = gini_coeff(w_vec[lr_intra_mask])
    all_edge_gini = gini_coeff(w_vec)

    # Top 5% strongest edges: mean geodesic-to-euclidean shortcut ratio
    nz_mask = w_vec > 0
    if np.sum(nz_mask) > 20:
        top5_thr = np.percentile(w_vec[nz_mask], 95)
        top5_mask = w_vec >= top5_thr
        top5_mean_dist_norm = np.mean(d_vec[top5_mask]) / R_mm
        # Among long-range edges, top 10% strongest vs rest
        lr_nz = lr_mask & nz_mask
        if np.sum(lr_nz) > 5:
            lr_top10_thr = np.percentile(w_vec[lr_nz], 90)
            lr_top10_geo_ratio = np.mean(d_geo_vec[lr_nz & (w_vec >= lr_top10_thr) & finite_geo] /
                                         np.maximum(d_vec[lr_nz & (w_vec >= lr_top10_thr) & finite_geo], 1e-6))
        else:
            lr_top10_geo_ratio = np.nan
    else:
        top5_mean_dist_norm = np.nan
        lr_top10_geo_ratio = np.nan

    # 3. Structural vs Geometric Path Compression (purely physical mm, no speed assumption!)
    # Shortest path along empirical SC weighted by physical Euclidean length of direct white-matter chords
    D_sc_chord = np.where(W > 0, D_euc, np.inf)
    np.fill_diagonal(D_sc_chord, 0.0)
    sp_sc_mm = shortest_path(D_sc_chord, directed=False)
    sp_sc_vec = sp_sc_mm[iu]
    valid_both = np.isfinite(sp_sc_vec) & finite_geo & (d_geo_vec > 0)
    mean_sp_sc_mm = np.mean(sp_sc_vec[valid_both]) if np.any(valid_both) else np.nan
    # Pure geometric compression: how much shorter is white-matter chord path vs cortical manifold path?
    path_compression_ratio = mean_d_geo_mm / mean_sp_sc_mm if (mean_sp_sc_mm and mean_sp_sc_mm > 0) else np.nan

    # Also compute density-matched Geometric Null (take top M shortest Euclidean edges, where M = nnz(W))
    M = int(np.sum(nz_mask))
    order_d = np.argsort(d_vec)
    null_mask = np.zeros_like(nz_mask)
    null_mask[order_d[:M]] = True
    D_null = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(D_null, 0.0)
    D_null[iu[0][null_mask], iu[1][null_mask]] = d_vec[null_mask]
    D_null[iu[1][null_mask], iu[0][null_mask]] = d_vec[null_mask]
    sp_null_mm = shortest_path(D_null, directed=False)
    sp_null_vec = sp_null_mm[iu]
    valid_null = np.isfinite(sp_null_vec) & np.isfinite(sp_sc_vec)
    mean_sp_null_mm = np.mean(sp_null_vec[valid_null]) if np.any(valid_null) else np.nan
    shortcut_gain_vs_null = mean_sp_null_mm / mean_sp_sc_mm if (mean_sp_sc_mm and mean_sp_sc_mm > 0 and np.isfinite(mean_sp_null_mm)) else np.nan

    # 4. Biophysical Conduction Delay Model (ms)
    # Regime A: Pure cortical geometry propagation at constant slow cortical axon speed v0 = 1.5 m/s (1.5 mm/ms)
    v_geo = 1.5  # mm/ms
    tau_geo_ms = mean_d_geo_mm / v_geo

    # Regime B: White-matter expressway model
    # Cross-species max axon diameter scales weakly with brain size (~V^0.12-0.15, Wang 2008 / Caminiti 2009),
    # and within each brain, stronger white-matter tracts conduct faster (Paper 2: weight-coupled velocity).
    # v_max(V) anchored at mouse (0.3 cm3 -> 2.5 m/s) to human (1350 cm3 -> 12.0 m/s): v_max = 3.2 * (BR ** 0.18)
    v_max_species = 3.2 * (br_cm3 ** 0.18)  # mm/ms, ~2.6 m/s mouse, ~11.7 m/s human
    w_max = np.max(W_log) + 1e-12
    # Edge velocity interpolated between v_geo (weakest) and v_max_species (strongest expressways)
    v_edge = v_geo + (v_max_species - v_geo) * ((W_log / w_max) ** 1.0)
    T_edge = np.where(W > 0, D_euc / v_edge, np.inf)
    np.fill_diagonal(T_edge, 0.0)
    sp_tau_sc = shortest_path(T_edge, directed=False)
    sp_tau_vec = sp_tau_sc[iu]
    tau_sc_ms = np.mean(sp_tau_vec[np.isfinite(sp_tau_vec)]) if np.any(np.isfinite(sp_tau_vec)) else np.nan
    time_saved_ms = tau_geo_ms - tau_sc_ms
    speedup_ratio = tau_geo_ms / tau_sc_ms if (tau_sc_ms and tau_sc_ms > 0) else np.nan

    return {
        "Filename": fn,
        "Order": row["Order"],
        "SuperOrder": row["Super-Order"],
        "Family": row["Family"],
        "Genus": row["Genus"],
        "Species": row["Species"],
        "Name": row["Name"],
        "CommonName": str(row["Common-Name"]).replace("\r", " ").replace("\n", " "),
        "BR": br_cm3,
        "GM": float(row["GM"]),
        "WM": float(row["WM"]),
        "log10_BR": np.log10(br_cm3),
        "log10_GM": np.log10(float(row["GM"])),
        "log10_WM": np.log10(float(row["WM"])),
        "WM_GM_ratio": float(row["WM"]) / float(row["GM"]),
        "DTI_res": res_mm,
        "SNR": float(row["SNR"]),
        "density": density,
        "mean_d_euc_mm": mean_d_euc_mm,
        "mean_d_geo_mm": mean_d_geo_mm,
        "geo_tortuosity": geo_tortuosity,
        "spec_div_10": spec_div_10,
        "spec_div_20": spec_div_20,
        "lr_weight_frac": lr_weight_frac,
        "lr_intra_weight_frac": lr_intra_weight_frac,
        "lr_inter_weight_frac": lr_inter_weight_frac,
        "lr_intra_gini": lr_intra_gini,
        "all_edge_gini": all_edge_gini,
        "top5_mean_dist_norm": top5_mean_dist_norm,
        "lr_top10_geo_ratio": lr_top10_geo_ratio,
        "mean_sp_sc_mm": mean_sp_sc_mm,
        "mean_sp_null_mm": mean_sp_null_mm,
        "path_compression_ratio": path_compression_ratio,
        "shortcut_gain_vs_null": shortcut_gain_vs_null,
        "tau_geo_ms": tau_geo_ms,
        "tau_sc_ms": tau_sc_ms,
        "time_saved_ms": time_saved_ms,
        "speedup_ratio": speedup_ratio,
        "Com_Ratio": float(row["Com Ratio"]),
    }


def main():
    info = pd.read_csv(os.path.join(MAMI_DIR, "info", "info.csv"))
    extra = pd.read_csv(os.path.join(MAMI_DIR, "info", "extra_info.csv"))
    df_meta = info.merge(extra, on=["Order", "Filename"], how="inner")
    excluded = sorted(set(info["Filename"]) - set(df_meta["Filename"]))
    if excluded:
        print(f"Note: {len(excluded)} scans excluded due to Order mismatch between info.csv and extra_info.csv: {excluded}")

    results = []
    for _, row in df_meta.iterrows():
        res = analyze_single_brain(row)
        if res is not None:
            results.append(res)

    df_scans = pd.DataFrame(results)
    df_scans.to_csv(os.path.join(OUT_DIR, "mami_221_scans_metrics.csv"), index=False)

    # Aggregate to unique species (using 'Name' which gives ~121 distinct species cleanly)
    num_cols = df_scans.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = ["Order", "SuperOrder", "Family", "Genus", "Species", "CommonName"]
    agg_dict = {c: "mean" for c in num_cols}
    for c in cat_cols:
        agg_dict[c] = "first"
    df_sp = df_scans.groupby("Name", as_index=False).agg(agg_dict)
    df_sp.to_csv(os.path.join(OUT_DIR, "mami_species_metrics.csv"), index=False)

    print(f"Processed {len(df_scans)} scans -> {len(df_sp)} unique species.")
    print("\n=== Largest 10 Primates in MaMI ===")
    print(df_sp[df_sp["Order"] == "Primates"].sort_values("BR", ascending=False)[
        ["Name", "CommonName", "BR", "WM_GM_ratio", "spec_div_10", "lr_intra_weight_frac", "tau_geo_ms", "tau_sc_ms"]
    ].head(10).to_string(index=False))

    print("\n=== Core Cross-Species Scaling Correlations with log10(BR) (n=%d species) ===" % len(df_sp))
    metrics = [
        ("WM/GM Ratio", "WM_GM_ratio"),
        ("Geometry-Connectome Spectral Divergence (k=10)", "spec_div_10"),
        ("Geometry-Connectome Spectral Divergence (k=20)", "spec_div_20"),
        ("Long-Range Intra-Hemi Weight Fraction", "lr_intra_weight_frac"),
        ("Long-Range Inter-Hemi Weight Fraction", "lr_inter_weight_frac"),
        ("Long-Range Intra-Hemi Weight Gini (Expressway Concentration)", "lr_intra_gini"),
        ("All-Edge Weight Gini", "all_edge_gini"),
        ("Path Compression (Geodesic / SC Chord)", "path_compression_ratio"),
        ("Shortcut Gain vs Density-Matched Geometric Null", "shortcut_gain_vs_null"),
        ("log10(Pure Geometry Delay ms)", "tau_geo_ms"),
        ("log10(White-Matter Expressway Delay ms)", "tau_sc_ms"),
        ("Evolutionary Time Saved (ms)", "time_saved_ms"),
        ("Speedup Ratio (tau_geo / tau_sc)", "speedup_ratio"),
    ]

    for label, col in metrics:
        sub = df_sp[["log10_BR", col, "density", "SNR", "DTI_res"]].dropna()
        y = np.log10(sub[col]) if label.startswith("log10(") else sub[col]
        x = sub["log10_BR"]
        r, p = stats.pearsonr(x, y)
        rho, prho = stats.spearmanr(x, y)

        # Partial regression controlling for network density + SNR
        X_ctrl = sm.add_constant(sub[["log10_BR", "density", "SNR"]])
        ols = sm.OLS(y, X_ctrl).fit()
        beta_br = ols.params["log10_BR"]
        t_br = ols.tvalues["log10_BR"]
        p_br = ols.pvalues["log10_BR"]
        print(f"{label:60s} | r={r:+.3f} (p={p:.2e}) | rho={rho:+.3f} | ctrl(dens,SNR): beta={beta_br:+.3f}, t={t_br:+.2f}, p={p_br:.2e}")

    # Check Zhang-Sejnowski WM vs GM scaling exponent
    sub_wm = df_sp[["log10_GM", "log10_WM"]].dropna()
    slope, intercept, r_val, p_val, _ = stats.linregress(sub_wm["log10_GM"], sub_wm["log10_WM"])
    print(f"\n=== White Matter vs Gray Matter Allometry: log10(WM) = {slope:.3f} * log10(GM) + {intercept:.3f} (R2={r_val**2:.4f}) ===")

    # Check scaling exponents of tau_geo vs tau_sc with BR
    for name, col in [("Pure Geometry Delay (tau_geo)", "tau_geo_ms"), ("WM Expressway Delay (tau_sc)", "tau_sc_ms")]:
        sub_t = df_sp[["log10_BR", col]].dropna()
        sl, ic, rv, pv, _ = stats.linregress(sub_t["log10_BR"], np.log10(sub_t[col]))
        print(f"{name:35s}: tau ~ BR^{sl:.3f} (R2={rv**2:.4f})")


if __name__ == "__main__":
    main()
