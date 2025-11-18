# src/parameter_sweep.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.workload_generator import generate_workload
from src.energy_model import calculate_power_df, total_energy
from src.migration_agent_with_budget import apply_consolidation_with_budget

os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)

def compute_metrics(df, df_after, migrations, shutdown_util=0.05):
    """Return dictionary of metrics given before/after dataframes and migrations list."""
    power_before = calculate_power_df(df, shutdown_util=shutdown_util)
    power_after = calculate_power_df(df_after, shutdown_util=shutdown_util)
    E_before = total_energy(power_before)
    E_after = total_energy(power_after)
    total_migrated = float(np.sum(migrations))
    avg_mig_per_t = float(np.mean(migrations)) if len(migrations)>0 else 0.0
    # SLA proxy: fraction of timesteps where any server util > 0.95 after migration
    server_cols = [c for c in df_after.columns if c.startswith("server_")]
    sla_violations = (df_after[server_cols] > 0.95).any(axis=1).sum()
    sla_risk_fraction = sla_violations / len(df_after) if len(df_after)>0 else 0.0
    return {
        "E_before": E_before,
        "E_after": E_after,
        "total_migrated": total_migrated,
        "avg_mig_per_timestep": avg_mig_per_t,
        "sla_risk_fraction": sla_risk_fraction
    }

def sweep(seed=42,
          num_servers=10,
          timesteps=48,
          cost_values=[1,5,10,20,50],
          max_mig_values=[0.5,1.0,2.0,5.0],
          capacity_per_server=1.0,
          shutdown_util=0.05):
    # generate one workload trace
    df = generate_workload(num_servers=num_servers, timesteps=timesteps, seed=seed)
    # baseline metrics
    power_baseline = calculate_power_df(df, shutdown_util=shutdown_util)
    E_baseline = total_energy(power_baseline)
    records = []
    # for each combination
    for cost in cost_values:
        for max_mig in max_mig_values:
            df_after, migrations = apply_consolidation_with_budget(df,
                                                                  capacity_per_server=capacity_per_server,
                                                                  max_migration_volume=max_mig)
            metrics = compute_metrics(df, df_after, migrations, shutdown_util=shutdown_util)
            # compute migration penalty and combined energy
            migration_penalty = metrics["total_migrated"] * cost
            E_after_with_penalty = metrics["E_after"] + migration_penalty
            perc_reduction_no_penalty = 100.0 * (E_baseline - metrics["E_after"]) / E_baseline if E_baseline>0 else 0.0
            perc_reduction_with_penalty = 100.0 * (E_baseline - E_after_with_penalty) / E_baseline if E_baseline>0 else 0.0
            rec = {
                "migration_energy_cost": cost,
                "max_migration_volume_per_timestep": max_mig,
                "E_baseline": E_baseline,
                "E_after": metrics["E_after"],
                "total_migrated_units": metrics["total_migrated"],
                "migration_penalty": migration_penalty,
                "E_after_with_penalty": E_after_with_penalty,
                "perc_reduction_no_penalty": perc_reduction_no_penalty,
                "perc_reduction_with_penalty": perc_reduction_with_penalty,
                "avg_mig_per_timestep": metrics["avg_mig_per_timestep"],
                "sla_risk_fraction": metrics["sla_risk_fraction"]
            }
            records.append(rec)
            print(f"cost={cost}, max_mig={max_mig} -> reduction_with_penalty={perc_reduction_with_penalty:.2f}% "
                  f"(migrated={metrics['total_migrated']:.2f}, sla_risk={metrics['sla_risk_fraction']:.3f})")
    df_res = pd.DataFrame.from_records(records)
    out_csv = "results/parameter_sweep_results.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved sweep results to {out_csv}")

    # produce heatmap for reduction_with_penalty
    pivot = df_res.pivot(index="migration_energy_cost", columns="max_migration_volume_per_timestep",
                         values="perc_reduction_with_penalty")
    fig, ax = plt.subplots(figsize=(7,5))
    cax = ax.imshow(pivot.values, aspect='auto', origin='lower')
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_yticklabels([str(x) for x in pivot.index])
    ax.set_xlabel("max_migration_volume_per_timestep")
    ax.set_ylabel("migration_energy_cost")
    ax.set_title("Energy reduction (%) after penalty")
    # colorbar
    fig.colorbar(cax, ax=ax, label='reduction_with_penalty (%)')
    plt.tight_layout()
    out_plot = "results/plots/heatmap_reduction_with_penalty.png"
    plt.savefig(out_plot, dpi=150)
    print(f"Saved heatmap to {out_plot}")

    # Also save a small summary table of best combos
    best = df_res.sort_values(by="perc_reduction_with_penalty", ascending=False).head(5)
    best.to_csv("results/parameter_sweep_best5.csv", index=False)
    print("Saved top-5 combos to results/parameter_sweep_best5.csv")
    return df_res

if __name__ == "__main__":
    # you can change ranges here if needed
    cost_vals = [1, 5, 10, 20, 50]
    max_mig_vals = [0.5, 1.0, 2.0, 5.0]
    sweep(num_servers=10, timesteps=48, cost_values=cost_vals, max_mig_values=max_mig_vals)
