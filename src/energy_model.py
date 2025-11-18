# src/energy_model.py
import pandas as pd
import numpy as np

def calculate_power_df(df, idle_power=100.0, max_power=400.0, shutdown_util=0.05, sleep_power=5.0):
    """
    Power model per server:
      - If utilization < shutdown_util -> server considered turned off (sleep_power)
      - Otherwise: Power = idle_power + util * (max_power - idle_power)
    Returns a dataframe with same server cols and 'total_energy'
    """
    df_power = df.copy()
    server_cols = [c for c in df_power.columns if c.startswith("server_")]
    for col in server_cols:
        util = df_power[col].astype(float)
        # compute active power
        active_power = idle_power + util * (max_power - idle_power)
        # where util < shutdown -> sleep power, else active_power
        df_power[col] = np.where(util < shutdown_util, sleep_power, active_power)
    df_power["total_energy"] = df_power[server_cols].sum(axis=1)
    return df_power

def total_energy(df_power):
    return float(df_power["total_energy"].sum())

def count_turned_off(df, shutdown_util=0.05):
    server_cols = [c for c in df.columns if c.startswith("server_")]
    # per timestep number of servers with util < shutdown_util
    return (df[server_cols] < shutdown_util).sum(axis=1).sum()
