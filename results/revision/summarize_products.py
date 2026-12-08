from pathlib import Path
import pandas as pd
p = Path(__file__).parent
x = pd.read_csv(p / "products_eval_all.csv")
c = pd.read_csv(p / "products_calibration_all.csv")
f = x[x.target.isna()].groupby(["model_seed", "solver", "budget", "method"]).median(numeric_only=True).reset_index()
t = x[x.target.notna()].groupby(["model_seed", "solver", "target", "method"]).median(numeric_only=True).reset_index()
a = f[(f.solver == "anderson05") & (f.budget == 8)].pivot(index="model_seed",columns="method",values="relative_residual")
b = t[(t.solver == "anderson05") & (t.target == .001)].pivot(index="model_seed",columns="method",values="seconds")
print("Paired residual reduction (%)", 100*(1-a.rfi_graph/a.static_graph).mean())
print("Paired time reduction (%)", 100*(1-b.rfi_graph/b.static_graph).mean())
print(f.groupby(["solver","budget","method"])[["relative_residual","accuracy","total_spmm"]].mean().to_string())
print(t.groupby(["solver","target","method"])[["relative_residual","accuracy","total_nfe","total_spmm","seconds","target_success"]].mean().to_string())
print(c.groupby("method")[["fit_nfe","fit_extra_spmm","fitted_coefficients","total_calibration_seconds"]].mean().to_string())
