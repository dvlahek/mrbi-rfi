from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def residual_reductions(name, solver=None):
    df = pd.read_csv(ROOT / name)
    if solver is not None:
        df = df[df.solver == solver]
    values = df.pivot(index="budget", columns="method", values="rel_residual")
    # Usporedba srednjih reziduala, ne srednja vrijednost pojedinačnih omjera.
    return pd.DataFrame({
        "vs Learned2 (%)": 100 * (1 - values.feedback_cross / values.learned2),
        "vs Static-cross (%)": 100 * (1 - values.feedback_cross / values.static_cross),
    })


def main():
    for name, solver in [
        ("cifar_summary.csv", None),
        ("imagenet_summary.csv", "anderson05"),
        ("imagenet_summary.csv", "fixed_point"),
    ]:
        print(name, solver or "anderson05")
        print(residual_reductions(name, solver).round(2).to_string())
        print()

    costs = pd.read_csv(ROOT / "target_summary.csv")
    print("Time to target (all batches, including unsuccessful solves)")
    for (solver, target), data in costs.groupby(["solver", "target_relative"]):
        rows = data.set_index("method")
        zero, rfi = rows.loc["zero"], rows.loc["feedback_cross"]
        nfe = 100 * (1 - rfi.total_map_calls / zero.total_map_calls)
        latency = 100 * (1 - rfi.batch_seconds / zero.batch_seconds)
        print(f"{solver}, tolerance {target:g}: NFE {nfe:.2f}%, time {latency:.2f}%")

    graph = pd.read_csv(ROOT / "ignn_primary.csv")
    fixed = graph[graph.budget == 8].pivot(index="model_seed", columns="method",
                                           values="relative_residual")
    target = graph[graph.target == 0.001].pivot(index="model_seed", columns="method",
                                                values="median_seconds")
    print("\nGraph equilibrium models (Anderson05)")
    print(f"Residual vs Static-graph: {(100*(1-fixed.rfi_graph/fixed.static_graph)).mean():.2f}%")
    for method in ("static_graph", "zero"):
        print(f"Online time vs {method}: {(100*(1-target.rfi_graph/target[method])).mean():.2f}%")
    train = pd.read_csv(ROOT / "mdeq_training_final.csv")
    print("\nMDEQ training (five seeds)")
    for metric in ("solve_nfe", "continuation_nfe", "total_train_nfe"):
        values = train.pivot(index="seed", columns="method", values=metric)
        print(f"{metric} vs zero: {(100*(1-values.feedback_cross/values.zero)).mean():.2f}%")


if __name__ == "__main__":
    main()
