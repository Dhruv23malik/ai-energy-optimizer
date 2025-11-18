# src/simulate_with_overhead.py

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.workload_generator import generate_workload
from src.energy_model import calculate_power_df, total_energy
from src.migration_agent_with_budget import apply_consolidation_with_budget

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)

def simulate(seed=42,
             num_servers=10,
             timesteps=48,
             max_migration_volume=1.0,
             migration_energy_cost=10.0,
             capacity_per_server=1.0,
             shutdown_util=0.05):
    """
    Runs one simulation:
    - baseline (no migration)
    - consolidation with migration limits
    - adds migration energy penalty

    migration_energy_cost: energy units added per util-unit migrated.
    """

    # --------------- Workload ---------------
    df = generate_workload(num_servers=num_servers, timesteps=timesteps, seed=seed)
    df.to_csv("data/workloads_baseline.csv", index=False)

    # --------------- Baseline energy ---------------
    power_baseline = calculate_power_df(df, shutdown_util=shutdown_util)
    E_baseline = total_energy(power_baseline)

    # --------------- Consolidation with budget ---------------
    df_after, migrations = apply_consolidation_with_budget(
        df,
        capacity_per_server=capacity_per_server,
        max_migration_volume=max_migration_volume
    )

    df_after.to_csv("data/workloads_after_budget.csv", index=False)

    power_after = calculate_power_df(df_after, shutdown_util=shutdown_util)
    E_after = total_energy(power_after)

    # --------------- Migration overhead ---------------
    total_migrated = float(np.sum(migrations))
    migration_energy_penalty = total_migrated * migration_energy_cost
    E_after_with_penalty = E_after + migration_energy_penalty

    # Save migrations per timestep
    mig_df = pd.DataFrame({"timestamp": df_after["timestamp"].values, "migrated_util": migrations})
    mig_df.to_csv("results/migration_volume_timeseries.csv", index=False)

    # --------------- Plot comparison ---------------
    plt.figure(figsize=(10,4))
    plt.plot(power_baseline['timestamp'], power_baseline['total_energy'], label=f'Baseline (E={E_baseline:.1f})')
    plt.plot(power_after['timestamp'], power_after['total_energy'], label=f'Consolidated (E={E_after:.1f})')

    # Horizontal line showing overhead added
    plt.axhline(E_after_with_penalty, color='gray', linestyle='--',
                label=f'Consolidated + penalty (E={E_after_with_penalty:.1f})')

    plt.xlabel('Timestep')
    plt.ylabel('Total Power (W)')
    plt.title('Energy: Baseline vs Consolidated (with migration overhead)')
    plt.legend()
    plt.tight_layout()

    out_plot = "results/plots/energy_with_overhead.png"
    plt.savefig(out_plot, dpi=150)

    # --------------- Summary ---------------
    summary = {
        "E_baseline": E_baseline,
        "E_after": E_after,
        "total_migrated_units": total_migrated,
        "migration_energy_penalty": migration_energy_penalty,
        "E_after_with_penalty": E_after_with_penalty,
        "perc_reduction_no_penalty": 100.0 * (E_baseline - E_after) / E_baseline if E_baseline > 0 else 0.0,
        "perc_reduction_with_penalty": 100.0 * (E_baseline - E_after_with_penalty) / E_baseline if E_baseline > 0 else 0.0
    }

    power_baseline.to_csv("results/power_baseline.csv", index=False)
    power_after.to_csv("results/power_consolidated.csv", index=False)
    pd.DataFrame([summary]).to_csv("results/summary_with_overhead.csv", index=False)

    # --------------- Print summary ---------------
    print("\nSimulation summary:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    print(f"\nSaved plot to {out_plot}")
    print("Saved results to results/summary_with_overhead.csv")

    return summary


if __name__ == "__main__":
    simulate()
