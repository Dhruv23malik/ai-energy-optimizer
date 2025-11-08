import pandas as pd

# Function to calculate energy consumption per server
def calculate_power_df(df, idle_power=100, max_power=400):
    """
    Calculates power consumption for each server based on utilization.
    idle_power = power (W) when server is idle
    max_power = power (W) when server is fully loaded
    """
    df_power = df.copy()
    server_cols = [c for c in df_power.columns if c.startswith("server_")]

    for col in server_cols:
        # Power = Idle + Utilization * (Max - Idle)
        df_power[col] = idle_power + df_power[col] * (max_power - idle_power)

    # Total energy used at each timestep (sum of all servers)
    df_power["total_energy"] = df_power[server_cols].sum(axis=1)
    return df_power


# Function to compute total energy over the whole time period
def total_energy(df_power):
    return df_power["total_energy"].sum()


# Test it quickly (optional)
if __name__ == "__main__":
    df = pd.read_csv("../data/workloads.csv")
    power_df = calculate_power_df(df)
    print("✅ Energy calculation complete. Example data:")
    print(power_df.head())
    print(f"Total energy used: {total_energy(power_df):.2f} watts")
