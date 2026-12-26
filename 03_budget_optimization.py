"""Continuous Pareto conduction-budget optimization and p0 sensitivity (Eqs. 8-9)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)

def solve_optimum(V, L_geo, L_ch, v0=1.5, p0=0.035):
    B = 1.0 + 0.85 * ((V / 0.3) ** 0.18 - 1.0)
    def delay(p):
        r = np.sqrt(max(1.0, (B - 1.0 + p) / p))
        return L_ch / (r * v0) + ((L_geo - L_ch) / v0) * np.exp(-p / p0)
    res = minimize_scalar(delay, bounds=(0.005, 0.95), method="bounded")
    p_opt = float(res.x)
    r_opt = float(np.sqrt(max(1.0, (B - 1.0 + p_opt) / p_opt)))
    return p_opt, r_opt, float(res.fun)

def main():
    species = [("Mouse", 0.3, 7.0, 5.5), ("Macaque", 82.0, 34.0, 26.0), ("Human", 1350.0, 82.0, 62.0)]
    rows = []
    for p0 in (0.020, 0.035, 0.050, 0.070):
        for name, V, Lg, Lc in species:
            p_opt, r_opt, tau_opt = solve_optimum(V, Lg, Lc, p0=p0)
            rows.append({"p0": p0, "Species": name, "V_cm3": V, "p_opt_pct": 100.0 * p_opt,
                         "speed_ratio": r_opt, "tau_opt_ms": tau_opt})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "budget_optimization_sensitivity.csv", index=False)
    print(df[df["p0"] == 0.035].to_string(index=False))
    print("\np0 sensitivity (Human & Macaque p_opt %):")
    print(df[df["Species"].isin(["Macaque", "Human"])].pivot(index="p0", columns="Species", values="p_opt_pct").round(2).to_string())

if __name__ == "__main__":
    main()
