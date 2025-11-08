import numpy as np
import pandas as pd

def generate_workload(num_servers=10, timesteps=48, seed=42):
    np.random.seed(seed)
    t = np.arange(timesteps)
    diurnal = 0.5 + 0.3 * np.sin(2 * np.pi * t / 24)
    data = []
    for ts in range(timesteps):
        row = diurnal[ts] * np.random.uniform(0.6, 1.4, size=num_servers)
        data.append(row.clip(0, 1))
    df = pd.DataFrame(data, columns=[f"server_{i+1}" for i in range(num_servers)])
    df["timestamp"] = range(timesteps)
    return df

if __name__ == "__main__":
    df = generate_workload()
    df.to_csv("../data/workloads.csv", index=False)
    print("✅ Workload data saved to data/workloads.csv")
