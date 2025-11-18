# src/migration_agent_with_budget.py
import numpy as np
import pandas as pd

def consolidate_row_target(workloads, capacity_per_server=1.0):
    """Return the ideal packed target (greedy) for a single row."""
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

def apply_consolidation_with_budget(workload_df, capacity_per_server=1.0, max_migration_volume=1.0):
    """
    Iteratively move each row towards its greedy-packed target but limit migration volume per timestep.
    Returns: (df_after, migrations_per_timestep_list)
    migrations_per_timestep_list gives total util units moved in each timestep.
    """
    server_cols = [c for c in workload_df.columns if c.startswith("server_")]
    rows_after = []
    migrations = []
    for _, row in workload_df[server_cols].iterrows():
        cur = row.values.astype(float).copy()
        target = consolidate_row_target(cur, capacity_per_server=capacity_per_server)
        # compute positive decreases (amount removed from any server) as migration volume needed
        needed_move = np.maximum(0.0, cur - target).sum()
        allowed = min(needed_move, max_migration_volume)
        if needed_move <= 1e-12 or allowed <= 1e-12:
            rows_after.append(cur)
            migrations.append(0.0)
            continue
        # move from servers with largest surplus first
        surplus_idx = np.argsort(- (cur - target))  # desc by surplus
        moved = np.zeros_like(cur)
        remaining = allowed
        for idx in surplus_idx:
            s = max(0.0, cur[idx] - target[idx])
            if s <= 0:
                continue
            take = min(s, remaining)
            cur[idx] -= take
            remaining -= take
            moved[idx] = take
            if remaining <= 1e-12:
                break
        # put moved units into servers with deficit in target order (fill earliest)
        deficit_idx = np.argsort(target - cur)[::-1]  # servers that need more (desc)
        remaining_put = allowed - moved.sum()
        i = 0
        while remaining_put > 1e-12 and i < len(deficit_idx):
            j = deficit_idx[i]
            space = max(0.0, 1.0 - cur[j])
            put = min(space, remaining_put)
            cur[j] += put
            remaining_put -= put
            i += 1
        rows_after.append(np.clip(cur, 0.0, 1.0))
        migrations.append(float(allowed))
    df_new = pd.DataFrame(rows_after, columns=server_cols)
    df_new["timestamp"] = workload_df["timestamp"].values
    return df_new, migrations
