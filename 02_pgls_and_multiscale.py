from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh, svd, cholesky, solve_triangular
import statsmodels.api as sm

warnings.filterwarnings("ignore")

BASE_DIR = str(Path(__file__).resolve().parent)
MAMI_DIR = os.path.join(BASE_DIR, "data", "raw", "mami", "data")
PROC_DIR = os.path.join(BASE_DIR, "results")


ORDER_COLORS = {
    "Primates": "#D55E00",
    "Cetartiodactyla": "#0072B2",
    "Carnivora": "#009E73",
    "Rodentia": "#E69F00",
    "Chiroptera": "#CC79A7",
    "Perissodactyla": "#56B4E9",
    "Marsupialia": "#8C564B",
    "Eulipotyphla": "#3B4CC0",
    "Lagomorpha": "#999933",
}


def build_phylogenetic_cov(df_sp):
    """
    Build an ultrametric mammalian phylogenetic covariance matrix C (scaled to [0, 1])
    from MaMI taxonomic hierarchy calibrated to TimeTree mammalian divergence depths (Ma):
    Root(160 Ma) -> Infraclass(Placentalia=95 Ma) -> SuperOrder(82 Ma) ->
    Order(65 Ma) -> Family(30 Ma) -> Genus(12 Ma) -> Species(0 Ma).
    Shared evolutionary branch length from root = 160 - divergence_time.
    """
    n = len(df_sp)
    root_age = 160.0
    C = np.zeros((n, n), dtype=float)
    so = df_sp["SuperOrder"].astype(str).values
    od = df_sp["Order"].astype(str).values
    fa = df_sp["Family"].astype(str).values
    ge = df_sp["Genus"].astype(str).values

    for i in range(n):
        C[i, i] = root_age
        for j in range(i + 1, n):
            if ge[i] == ge[j] and ge[i] not in ("nan", "None", ""):
                div = 12.0
            elif fa[i] == fa[j] and fa[i] not in ("nan", "None", ""):
                div = 30.0
            elif od[i] == od[j]:
                div = 65.0
            elif so[i] == so[j] and so[i] != "Marsupialia":
                div = 82.0
            elif od[i] != "Marsupialia" and od[j] != "Marsupialia":
                div = 95.0
            else:
                div = 160.0
            shared = root_age - div
            C[i, j] = C[j, i] = shared

    return C / root_age


def fit_pgls_lambda(y, X, C):
    """
    Maximum-likelihood Pagel's lambda PGLS:
    V(lambda) = lambda * C_offdiag + diag(C), where diag(C) = 1.
    Returns dict with lambda_hat, betas, se, tvals, pvals, r2_gls.
    """
    n, p = X.shape
    C_off = C - np.diag(np.diag(C))
    I_n = np.eye(n)

    def neg_loglik(lam):
        V = I_n + lam * C_off
        try:
            L = cholesky(V, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        yt = solve_triangular(L, y, lower=True)
        Xt = solve_triangular(L, X, lower=True)
        beta, _, _, _ = np.linalg.lstsq(Xt, yt, rcond=None)
        resid = yt - Xt @ beta
        sigma2 = np.dot(resid, resid) / n
        if sigma2 <= 1e-18:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        return 0.5 * (n * np.log(2.0 * np.pi * sigma2) + logdet + n)

    res = optimize.minimize_scalar(neg_loglik, bounds=(0.0, 0.999), method="bounded")
    lam_hat = float(res.x)
    V = I_n + lam_hat * C_off
    L = cholesky(V, lower=True)
    yt = solve_triangular(L, y, lower=True)
    Xt = solve_triangular(L, X, lower=True)
    beta, _, _, _ = np.linalg.lstsq(Xt, yt, rcond=None)
    resid = yt - Xt @ beta
    dof = n - p
    s2 = np.dot(resid, resid) / dof
    cov_beta = s2 * np.linalg.inv(Xt.T @ Xt)
    se = np.sqrt(np.diag(cov_beta))
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=dof)
    # GLS R2 relative to intercept-only GLS
    X0 = solve_triangular(L, np.ones((n, 1)), lower=True)
    b0, _, _, _ = np.linalg.lstsq(X0, yt, rcond=None)
    ss_tot = np.sum((yt - X0 @ b0) ** 2)
    r2_gls = 1.0 - np.dot(resid, resid) / ss_tot
    return {
        "lambda": lam_hat,
        "beta": beta,
        "se": se,
        "t": tvals,
        "p": pvals,
        "r2": r2_gls,
    }


def normalized_laplacian_eigs(W, k=20):
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    d = W.sum(axis=1)
    inv = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.eye(len(W)) - inv[:, None] * W * inv[None, :]
    vals, vecs = eigh(0.5 * (L + L.T))
    return vals[1:k+1], vecs[:, 1:k+1]


def compute_multiscale_and_sensitivity():
    info = pd.read_csv(os.path.join(MAMI_DIR, "info", "info.csv"))
    extra = pd.read_csv(os.path.join(MAMI_DIR, "info", "extra_info.csv"))
    df_meta = info.merge(extra, on=["Order", "Filename"], how="inner")

    # 1. Multi-parcellation topological consistency (conn_50, conn_100, conn_150)
    ms_rows = []
    for _, row in df_meta.iterrows():
        fn = row["Filename"]
        rec = {"Name": row["Name"], "Order": row["Order"], "log10_BR": np.log10(row["BR"]), "SNR": row["SNR"]}
        ok_all = True
        for scale in [50, 100, 150]:
            p = os.path.join(MAMI_DIR, "connectivity", "mami", f"conn_{scale}", f"{fn}.npy")
            if not os.path.exists(p):
                ok_all = False
                break
            W = np.load(p).astype(float)
            W = 0.5 * (W + W.T)
            np.fill_diagonal(W, 0.0)
            n = W.shape[0]
            h = n // 2
            # Compute algebraic connectivity (lambda_2, Fiedler value) of normalized Laplacian
            vals, _ = normalized_laplacian_eigs(np.log1p(W), k=3)
            # Inter-hemispheric weight fraction
            inter_w = np.sum(W[:h, h:]) * 2.0 / (np.sum(W) + 1e-12)
            # Global efficiency on log-weighted inverse cost
            cost = np.where(W > 0, 1.0 / np.log1p(W), np.inf)
            np.fill_diagonal(cost, 0.0)
            sp = shortest_path(cost, directed=False)
            iu = np.triu_indices(n, k=1)
            eff = np.mean(np.where(np.isfinite(sp[iu]) & (sp[iu] > 0), 1.0 / sp[iu], 0.0))
            dens = np.mean(W[iu] > 0)
            rec[f"fiedler_{scale}"] = vals[0]
            rec[f"inter_frac_{scale}"] = inter_w
            rec[f"eff_{scale}"] = eff
            rec[f"dens_{scale}"] = dens
        if ok_all:
            ms_rows.append(rec)

    df_ms = pd.DataFrame(ms_rows).groupby("Name", as_index=False).mean(numeric_only=True)

    # 2. Sensitivity sweep on conn_100 (k_NN in {6,10,15}, K in {5,10,20}, weight in {log1p, binary}, scope in {Whole, LH})
    sens_specs = [
        ("Whole, kNN=10, K=10 (main)", "whole", 10, 10, "log"),
        ("Whole, kNN=6, K=10", "whole", 6, 10, "log"),
        ("Whole, kNN=15, K=10", "whole", 15, 10, "log"),
        ("Whole, kNN=10, K=5", "whole", 10, 5, "log"),
        ("Whole, kNN=10, K=20", "whole", 10, 20, "log"),
        ("Whole, Binary SC", "whole", 10, 10, "bin"),
        ("Intra-hemi (LH), kNN=8", "lh", 8, 10, "log"),
        ("Intra-hemi (RH), kNN=8", "rh", 8, 10, "log"),
    ]

    # Preload conn_100 and coords_mm once for speed
    cache = []
    for _, row in df_meta.iterrows():
        fn = row["Filename"]
        cp = os.path.join(MAMI_DIR, "connectivity", "mami", "conn_100", f"{fn}.npy")
        xp = os.path.join(MAMI_DIR, "connectivity", "mami", "coords", f"{fn}.npy")
        if not (os.path.exists(cp) and os.path.exists(xp)):
            continue
        W = np.load(cp).astype(float)
        C = np.load(xp).astype(float) * float(row["DTI resolution"])
        if W.shape[0] != 200:
            continue
        W = 0.5 * (W + W.T)
        np.fill_diagonal(W, 0.0)
        cache.append({
            "Name": row["Name"],
            "log10_BR": np.log10(row["BR"]),
            "SNR": float(row["SNR"]),
            "W": W,
            "D": squareform(pdist(C)),
        })

    sens_summary = []
    for label, scope, knn, K, wmode in sens_specs:
        srows = []
        for item in cache:
            if scope == "whole":
                W = item["W"]
                D = item["D"]
            elif scope == "lh":
                W = item["W"][:100, :100]
                D = item["D"][:100, :100]
            else:
                W = item["W"][100:, 100:]
                D = item["D"][100:, 100:]

            n = W.shape[0]
            iu = np.triu_indices(n, k=1)
            dens = np.mean(W[iu] > 0)
            W_use = (W > 0).astype(float) if wmode == "bin" else np.log1p(W)

            # Build kNN geometry
            Wg = np.zeros((n, n))
            Dk = np.full((n, n), np.inf)
            np.fill_diagonal(Dk, 0.0)
            nns = [D[i, np.argsort(D[i])[1:knn+1]] for i in range(n)]
            sig = np.median(nns)
            for i in range(n):
                for j in np.argsort(D[i])[1:knn+1]:
                    w = np.exp(-(D[i, j] ** 2) / (2.0 * sig ** 2))
                    Wg[i, j] = Wg[j, i] = max(Wg[i, j], w)
                    Dk[i, j] = Dk[j, i] = min(Dk[i, j], D[i, j])

            _, Ug = normalized_laplacian_eigs(Wg, k=K)
            _, Us = normalized_laplacian_eigs(W_use, k=K)
            align = np.mean(np.clip(svd(Ug.T @ Us, compute_uv=False), 0.0, 1.0))

            d_geo = shortest_path(Dk, directed=False)[iu]
            D_sc = np.where(W > 0, D, np.inf)
            np.fill_diagonal(D_sc, 0.0)
            d_sc = shortest_path(D_sc, directed=False)[iu]
            ok = np.isfinite(d_geo) & np.isfinite(d_sc)
            comp = np.mean(d_geo[ok]) / np.mean(d_sc[ok]) if np.any(ok) else np.nan
            srows.append({"Name": item["Name"], "log10_BR": item["log10_BR"], "SNR": item["SNR"],
                          "dens": dens, "align": align, "comp": comp})

        dfs = pd.DataFrame(srows).groupby("Name", as_index=False).mean(numeric_only=True).dropna()
        # Standardized partial beta controlling for density + SNR
        def std_partial(col):
            Xz = (dfs[["log10_BR", "dens", "SNR"]] - dfs[["log10_BR", "dens", "SNR"]].mean()) / dfs[["log10_BR", "dens", "SNR"]].std()
            yz = (dfs[col] - dfs[col].mean()) / dfs[col].std()
            m = sm.OLS(yz, sm.add_constant(Xz)).fit()
            return m.params["log10_BR"], m.bse["log10_BR"], m.pvalues["log10_BR"]

        ba, sea, pa = std_partial("align")
        bc, sec, pc = std_partial("comp")
        sens_summary.append({
            "spec": label, "beta_align": ba, "se_align": sea, "p_align": pa,
            "beta_comp": bc, "se_comp": sec, "p_comp": pc
        })

    return df_ms, pd.DataFrame(sens_summary)


def main():
    df_sp = pd.read_csv(os.path.join(PROC_DIR, "mami_species_metrics.csv"))
    df_sp["spec_align_10"] = 1.0 - df_sp["spec_div_10"]
    df_sp["log10_tau_geo"] = np.log10(df_sp["tau_geo_ms"])
    df_sp["log10_tau_sc"] = np.log10(df_sp["tau_sc_ms"])

    C = build_phylogenetic_cov(df_sp)

    # Run PGLS vs OLS on 5 core metrics (standardized betas, controlling for density & SNR)
    pgls_targets = [
        ("Geo–SC alignment", "spec_align_10"),
        ("WM path compression", "path_compression_ratio"),
        ("WM/GM ratio", "WM_GM_ratio"),
        ("Log10(WM volume)", "log10_WM"),
        ("Speedup ratio", "speedup_ratio"),
    ]
    pgls_rows = []
    print("=== PGLS (Pagel's lambda) vs OLS Controlling for Density & SNR (n=121 species) ===")
    for label, col in pgls_targets:
        sub = df_sp[["log10_BR", col, "density", "SNR"]].copy()
        # Standardize for comparable effect sizes
        X_raw = sub[["log10_BR", "density", "SNR"]].values
        X_z = (X_raw - X_raw.mean(0)) / X_raw.std(0)
        X_mat = np.column_stack([np.ones(len(sub)), X_z])
        y_z = (sub[col].values - sub[col].mean()) / sub[col].std()

        ols = sm.OLS(y_z, X_mat).fit()
        pgls = fit_pgls_lambda(y_z, X_mat, C)
        print(f"{label:24s} | OLS beta={ols.params[1]:+.3f} (p={ols.pvalues[1]:.2e}) | "
              f"PGLS beta={pgls['beta'][1]:+.3f} (t={pgls['t'][1]:+.2f}, p={pgls['p'][1]:.2e}, lam={pgls['lambda']:.2f})")
        pgls_rows.append({
            "label": label,
            "ols_beta": ols.params[1], "ols_se": ols.bse[1], "ols_p": ols.pvalues[1],
            "pgls_beta": pgls["beta"][1], "pgls_se": pgls["se"][1], "pgls_p": pgls["p"][1],
            "lambda": pgls["lambda"]
        })
    df_pgls = pd.DataFrame(pgls_rows)
    df_pgls.to_csv(os.path.join(PROC_DIR, "pgls_results.csv"), index=False)

    # Multi-scale & sensitivity checks
    df_ms, df_sens = compute_multiscale_and_sensitivity()
    df_ms.to_csv(os.path.join(PROC_DIR, "mami_multiscale_50_100_150.csv"), index=False)
    df_sens.to_csv(os.path.join(PROC_DIR, "mami_sensitivity_sweep.csv"), index=False)

    print("\n=== Sensitivity Sweep (Standardized Partial Beta ctrl for Density & SNR) ===")
    print(df_sens.to_string(index=False))

    print("\n=== Multi-Parcellation (conn_50 / 100 / 150) Scaling of Algebraic Connectivity (Fiedler) ===")
    for sc in [50, 100, 150]:
        r_f, p_f = stats.pearsonr(df_ms["log10_BR"], df_ms[f"fiedler_{sc}"])
        r_i, p_i = stats.pearsonr(df_ms["log10_BR"], df_ms[f"inter_frac_{sc}"])
        print(f"Scale {sc:3d} ({2*sc:3d} nodes): Fiedler r={r_f:+.3f} (p={p_f:.2e}) | Inter-hemi frac r={r_i:+.3f} (p={p_i:.2e})")

    # =========================================================================
    print('PGLS and multiscale robustness analysis complete.')
