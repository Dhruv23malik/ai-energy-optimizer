# src/test_energy.py
from src.workload_generator import generate_workload
from src.energy_model import calculate_power_df, total_energy, count_turned_off
from src.migration_agent import apply_migration
import pandas as pd

def brief_test(mode="consolidate"):
    df = generate_workload(num_servers=10, timesteps=48, seed=42)
    power_before = calculate_power_df(df)
    E_before = total_energy(power_before)
    off_before = count_turned_off(df, shutdown_util=0.05)

    if mode == "consolidate":
        df_after = apply_migration(df, mode="consolidate")
    else:
        df_after = apply_migration(df, threshold=0.65, migrate_fraction=0.25, max_iters=10, mode="iterative")

    power_after = calculate_power_df(df_after)
    E_after = total_energy(power_after)
    off_after = count_turned_off(df_after, shutdown_util=0.05)

    print("Mode:", mode)
    print(f"Total energy BEFORE: {E_before:.2f} W")
    print(f"Total energy AFTER : {E_after:.2f} W")
    print(f"Energy reduction    : {100.0*(E_before-E_after)/E_before if E_before>0 else 0:.4f}%")
    print("Servers considered 'turned off' (sum over timesteps):")
    print("  before:", int(off_before))
    print("  after : ", int(off_after))
    print("\nSample first 3 rows BEFORE:\n", df.head(3))
    print("\nSample first 3 rows AFTER:\n", df_after.head(3))

if __name__ == "__main__":
    brief_test(mode="consolidate")  # change to "iterative" to test that mode
