# src/migration_agent.py
import numpy as np
import pandas as pd

def migrate_once(workload_row, threshold=0.8, migrate_fraction=0.2):
    """
    Migrate some load from overloaded servers to least-loaded servers in a single timestep.
    - workload_row: 1D numpy array of utilizations (values in [0,1])
    - threshold: utilization above which a server is considered overloaded
    - migrate_fraction: fraction of (util-threshold) to move
    Returns a new workload_row (numpy array) after migration.
    """
    w = workload_row.copy().astype(float)
    overloaded = np.where(w > threshold)[0]
    if len(overloaded) == 0:
        return w

    # find candidate targets (servers below threshold), pick the least loaded
    targets = np.where(w < threshold)[0]
    if len(targets) == 0:
        return w

    for o in overloaded:
        amount = migrate_fraction * max(0.0, w[o] - threshold)
        if amount <= 0:
            continue
        # choose the least loaded target
        t = targets[np.argmin(w[targets])]
        w[o] = max(0.0, w[o] - amount)
        w[t] = min(1.0, w[t] + amount)

    # ensure values are between 0 and 1
    w = np.clip(w, 0.0, 1.0)
    return w


def apply_migration(workload_df, threshold=0.8, migrate_fraction=0.2):
    """
    Apply migration policy row-by-row for the whole workload dataframe.
    - workload_df: pandas DataFrame with server_x columns and 'timestamp'
    Returns a new DataFrame with migrated workloads and same 'timestamp'.
    """
    server_cols = [c for c in workload_df.columns if c.startswith("server_")]
    migrated_rows = []
    for _, row in workload_df[server_cols].iterrows():
        new_row = migrate_once(row.values, threshold=threshold, migrate_fraction=migrate_fraction)
        migrated_rows.append(new_row)
    df_new = pd.DataFrame(migrated_rows, columns=server_cols)
    df_new["timestamp"] = workload_df["timestamp"].values
    return df_new


# quick test when run directly
if __name__ == "__main__":
    # small sample
    sample = np.array([0.9, 0.6, 0.4, 0.2])
    print("Before:", sample)
    after = migrate_once(sample, threshold=0.5, migrate_fraction=0.4)
    print("After: ", after)

