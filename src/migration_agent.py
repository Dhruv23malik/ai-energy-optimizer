# src/migration_agent.py
import numpy as np
import pandas as pd

def migrate_once(workload_row, threshold=0.65, migrate_fraction=0.25):
    """
    One-step migration on a single timestep row.
    Moves a fraction of overload from overloaded servers (>threshold)
    to the least loaded server (<threshold), chosen greedily.
    """
    w = np.array(workload_row, dtype=float).copy()
    overloaded = np.where(w > threshold)[0]
    if len(overloaded) == 0:
        return w
    for o in overloaded:
        amount = migrate_fraction * max(0.0, w[o] - threshold)
        if amount <= 0:
            continue
        targets = np.where(w < threshold)[0]
        if len(targets) == 0:
            break
        t = targets[np.argmin(w[targets])]
        w[o] = max(0.0, w[o] - amount)
        w[t] = min(1.0, w[t] + amount)
    return np.clip(w, 0.0, 1.0)

def apply_iterative_migration(workload_df, threshold=0.65, migrate_fraction=0.25, max_iters=5):
    """
    Apply migrate_once repeatedly for each row until stable or max_iters reached.
    Returns dataframe with server_* columns and timestamp.
    """
    server_cols = [c for c in workload_df.columns if c.startswith("server_")]
    df_cur = workload_df[server_cols].copy().reset_index(drop=True)
    for it in range(max_iters):
        changed = False
        rows = []
        for _, row in df_cur.iterrows():
            new_row = migrate_once(row.values, threshold=threshold, migrate_fraction=migrate_fraction)
            if not np.allclose(new_row, row.values, atol=1e-9):
                changed = True
            rows.append(new_row)
        df_new = pd.DataFrame(rows, columns=server_cols)
        df_cur = df_new
        if not changed:
            break
    df_cur["timestamp"] = workload_df["timestamp"].values
    return df_cur

def consolidate_row(workloads, capacity_per_server=1.0):
    """
    Aggressively pack the total workload into as few servers as possible.
    - workloads: 1D array of server utilizations (0..1)
    - capacity_per_server: maximum util per server (usually 1.0)
    Returns array of same length with packed loads (rest zeros).
    """
    total_load = float(np.sum(workloads))
    num_servers = len(workloads)
    packed = np.zeros(num_servers, dtype=float)
    i = 0
    while total_load > 1e-12 and i < num_servers:
        take = min(capacity_per_server, total_load)
        packed[i] = take
        total_load -= take
        i += 1
    return np.clip(packed, 0.0, 1.0)

def apply_consolidation(workload_df, capacity_per_server=1.0):
    """
    Apply greedy per-timestep consolidation (pack into few servers).
    This enables turning off (or sleeping) leftover servers.
    """
    server_cols = [c for c in workload_df.columns if c.startswith("server_")]
    rows = []
    for _, row in workload_df[server_cols].iterrows():
        packed = consolidate_row(row.values, capacity_per_server=capacity_per_server)
        rows.append(packed)
    df_new = pd.DataFrame(rows, columns=server_cols)
    df_new["timestamp"] = workload_df["timestamp"].values
    return df_new

def apply_migration(workload_df, threshold=0.65, migrate_fraction=0.25, max_iters=5, mode="iterative"):
    """
    Public entrypoint used by main.py.
    mode:
      - "iterative": run apply_iterative_migration (default)
      - "consolidate": run greedy per-timestep consolidation (aggressive)
    """
    if mode == "consolidate":
        return apply_consolidation(workload_df, capacity_per_server=1.0)
    else:
        return apply_iterative_migration(workload_df, threshold=threshold,
                                         migrate_fraction=migrate_fraction, max_iters=max_iters)
