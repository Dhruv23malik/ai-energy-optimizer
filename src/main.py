# src/main.py
import os
import matplotlib.pyplot as plt

# import modules from src
from src.workload_generator import generate_workload
from src.energy_model import calculate_power_df, total_energy
from src.migration_agent import apply_migration

# ensure directories exist (paths are relative to project root)
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

def main():
    # 1) Generate workload and save CSV
    print("Generating workload...")
    df = generate_workload(num_servers=10, timesteps=48, seed=42)
    df.to_csv("data/workloads.csv", index=False)
    print("Saved data/workloads.csv")

    # 2) Energy before migration
    print("Calculating energy before migration...")
    power_before = calculate_power_df(df)
    E_before = total_energy(power_before)
    print(f"Total energy BEFORE migration: {E_before:.2f} W")

    # 3) Apply migration policy
    print("Applying migration policy...")
    # IMPORTANT: set migrate_fraction > 0 to actually move load
    df_after = apply_migration(df, threshold=0.65, migrate_fraction=0.25, max_iters=10)
    df_after.to_csv("data/workloads_after_migration.csv", index=False)
    print("Saved data/workloads_after_migration.csv")

    # 4) Energy after migration
    power_after = calculate_power_df(df_after)
    E_after = total_energy(power_after)
    print(f"Total energy AFTER migration:  {E_after:.2f} W")

    # 5) Reduction %
    reduction = 100.0 * (E_before - E_after) / E_before if E_before > 0 else 0.0
    print(f"Energy reduction: {reduction:.2f}%")

    # 6) Plot and save results
    plt.figure(figsize=(8,4))
    plt.plot(power_before['timestamp'], power_before['total_energy'], label='Before Migration')
    plt.plot(power_after['timestamp'], power_after['total_energy'], label='After Migration')
    plt.xlabel('Timestep')
    plt.ylabel('Total Power (W)')
    plt.title('Energy Consumption Before vs After Migration')
    plt.legend()
    plt.tight_layout()
    out_path = "results/energy_comparison.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    main()
