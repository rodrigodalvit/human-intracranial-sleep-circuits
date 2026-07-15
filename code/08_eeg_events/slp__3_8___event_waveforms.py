#!/usr/bin/env python
# coding: utf-8

#%% Libraries
try:
    from IPython import get_ipython
    ip = get_ipython()
    if ip is not None:
        ip.magic("reset -sf")
        ip.magic("clear")
except Exception:
    pass

import os
import numpy as np
import pandas as pd
import mne

import utils__config
os.chdir(utils__config.working_directory)
print("Working directory:", os.getcwd())

#%% Helper Functions
def read_event_csv(path, name=None):
    label = name if name is not None else os.path.basename(path)
    if not os.path.exists(path):
        print(f"[WARN] Missing file for {label}: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "Channel" in df.columns:
        df["Channel"] = df["Channel"].astype(str)
    if "RIP_Channel" in df.columns:
        df["RIP_Channel"] = df["RIP_Channel"].astype(str)
    return df

def extract_segment(raw_obj, ch, ref_time, tb, ta):
    """
    Extract one event-centered segment in µV.
    """
    if raw_obj is None:
        return None, None
    ch = str(ch)
    if ch not in raw_obj.ch_names:
        return None, None
    if pd.isna(ref_time):
        return None, None
    sf = float(raw_obj.info["sfreq"])
    n_before = int(round(tb * sf))
    n_after = int(round(ta * sf))
    center = int(round(float(ref_time) * sf))
    s0 = center - n_before
    s1 = center + n_after
    if s0 < 0 or s1 > raw_obj.n_times or s1 <= s0:
        return None, None
    x = raw_obj.get_data(picks=[ch], start=s0, stop=s1)[0] * 1e6
    t = np.arange(-n_before, n_after) / sf
    return t, x

def condition_to_average_long(
    df_ev,
    condition,
    raw_obj,
    ref_col,
    channel_col="Channel",
    tb=1.0,
    ta=2.0,
    max_events=1000,
    target_fs=200.0
):
    """
    Convert one condition into old-style averaged long output:

        time | condition | channel | value

    value = mean µV across events for each channel and time.
    """
    output_cols = ["time", "condition", "channel", "value"]
    if df_ev is None or df_ev.empty:
        return pd.DataFrame(columns=output_cols)
    if raw_obj is None:
        print(f"[WARN] {condition}: raw object is None.")
        return pd.DataFrame(columns=output_cols)
    if ref_col not in df_ev.columns:
        print(f"[WARN] {condition}: missing ref_col '{ref_col}'")
        return pd.DataFrame(columns=output_cols)
    if channel_col not in df_ev.columns:
        print(f"[WARN] {condition}: missing channel_col '{channel_col}'")
        return pd.DataFrame(columns=output_cols)
    df_use = df_ev.copy()
    df_use = df_use.dropna(subset=[ref_col, channel_col]).copy()
    df_use[channel_col] = df_use[channel_col].astype(str)
    if df_use.empty:
        return pd.DataFrame(columns=output_cols)
    if len(df_use) > max_events:
        df_use = df_use.sample(n=max_events, random_state=0)
    sf = float(raw_obj.info["sfreq"])
    decim = max(1, int(np.floor(sf / target_fs)))
    rows = []
    for event_index, (_, row) in enumerate(df_use.iterrows()):
        ch = str(row[channel_col])
        ref_time = row[ref_col]
        t, x = extract_segment(
            raw_obj=raw_obj,
            ch=ch,
            ref_time=ref_time,
            tb=tb,
            ta=ta
        )
        if x is None:
            continue
        tmp = pd.DataFrame({
            "time": t[::decim],
            "condition": condition,
            "channel": ch,
            "value": x[::decim]
        })
        rows.append(tmp)
    if len(rows) == 0:
        return pd.DataFrame(columns=output_cols)
    individual_long = pd.concat(rows, ignore_index=True)
    average_long = (
        individual_long
        .groupby(["time", "condition", "channel"], as_index=False)
        .agg(value=("value", "mean"))
    )
    return average_long[output_cols]

def build_one_output(condition_specs):
    parts = []
    for spec in condition_specs:
        tmp = condition_to_average_long(
            df_ev=spec["df"],
            condition=spec["condition"],
            raw_obj=spec["raw"],
            ref_col=spec["ref"],
            channel_col=spec["channel"],
            tb=spec["tb"],
            ta=spec["ta"],
            max_events=max_events_long,
            target_fs=target_long_fs
        )
        if not tmp.empty:
            parts.append(tmp)
    if len(parts) == 0:
        return pd.DataFrame(columns=["time", "condition", "channel", "value"])
    out = pd.concat(parts, ignore_index=True)
    out = out[["time", "condition", "channel", "value"]]
    return out

#%% Subject / Path Parameters
sub = "41"
night = "1"
base_dir = r"D:\sleep_data"
fif_path = rf"{base_dir}\fif\S{sub}_{night}_bipolar.fif"
hpc_path = rf"{base_dir}\fif\S{sub}_{night}_hpc.fif"
clean_dir = rf"{base_dir}\event_detection\clean"
os.makedirs(clean_dir, exist_ok=True)
# Final single output
final_output_path = os.path.join(
    clean_dir,
    f"S{sub}_{night}_event_epochs.csv"
)

#%% Window Parameters
# Default event-centered window
long_tb_default = 1.0
long_ta_default = 2.0
# Ripple-centered window
long_tb_ripple = 0.2
long_ta_ripple = 0.2
# Downsample traces for compact output
target_long_fs = 200.0
# Maximum number of events per condition
max_events_long = 1000
# Ripple band
rip_low = 80
rip_high = 120

#%% Clean Event File Paths
sw_clean_path       = rf"{clean_dir}\S{sub}_{night}_SW_iso_clean.csv"
kc_clean_path       = rf"{clean_dir}\S{sub}_{night}_KC_iso_clean.csv"
sp_clean_path       = rf"{clean_dir}\S{sub}_{night}_SP_iso_clean.csv"
fastsp_clean_path   = rf"{clean_dir}\S{sub}_{night}_fastSP_iso_clean.csv"
slowsp_clean_path   = rf"{clean_dir}\S{sub}_{night}_slowSP_iso_clean.csv"
rip_iso_path        = rf"{clean_dir}\S{sub}_{night}_RIP_iso_clean.csv"
sw_kc_path          = rf"{clean_dir}\S{sub}_{night}_SW_KC.csv"
sw_kc_sp_path       = rf"{clean_dir}\S{sub}_{night}_SW_KC_SP.csv"
sw_kc_fastsp_path   = rf"{clean_dir}\S{sub}_{night}_SW_KC_fastSP.csv"
sw_kc_slowsp_path   = rf"{clean_dir}\S{sub}_{night}_SW_KC_slowSP.csv"
kc_sp_path          = rf"{clean_dir}\S{sub}_{night}_KC_SP.csv"
kc_fastsp_path      = rf"{clean_dir}\S{sub}_{night}_KC_fastSP.csv"
kc_slowsp_path      = rf"{clean_dir}\S{sub}_{night}_KC_slowSP.csv"
sp_kc_path          = rf"{clean_dir}\S{sub}_{night}_SP_KC.csv"
sp_kc_sp_path       = rf"{clean_dir}\S{sub}_{night}_SP_KC_SP.csv"
fastsp_kc_path      = rf"{clean_dir}\S{sub}_{night}_fastSP_KC.csv"
fastsp_kc_fastsp_path = rf"{clean_dir}\S{sub}_{night}_fastSP_KC_fastSP.csv"
slowsp_kc_path      = rf"{clean_dir}\S{sub}_{night}_slowSP_KC.csv"
slowsp_kc_slowsp_path = rf"{clean_dir}\S{sub}_{night}_slowSP_KC_slowSP.csv"
kc_rip_path         = rf"{clean_dir}\S{sub}_{night}_KC_RIP.csv"
kc_fastsp_rip_path  = rf"{clean_dir}\S{sub}_{night}_KC_fastSP_RIP.csv"
kc_slowsp_rip_path  = rf"{clean_dir}\S{sub}_{night}_KC_slowSP_RIP.csv"
fastsp_rip_path     = rf"{clean_dir}\S{sub}_{night}_fastSP_RIP.csv"
slowsp_rip_path     = rf"{clean_dir}\S{sub}_{night}_slowSP_RIP.csv"
sw_rip_path         = rf"{clean_dir}\S{sub}_{night}_SW_RIP.csv"
sw_fastsp_rip_path  = rf"{clean_dir}\S{sub}_{night}_SW_fastSP_RIP.csv"
sw_slowsp_rip_path  = rf"{clean_dir}\S{sub}_{night}_SW_slowSP_RIP.csv"
cleanwin_path       = rf"{clean_dir}\S{sub}_{night}_CleanWin.csv"

#%% Load Raw Data
raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
print("Original channel count:", len(raw.ch_names))
raw.pick_types(seeg=True, ecog=True)
print("iEEG channel count:", len(raw.ch_names))

#%% Load Hippocampal Raw and Ripple-Band Raw
if os.path.exists(hpc_path):
    raw_hpc = mne.io.read_raw_fif(hpc_path, preload=True, verbose=False)
    raw_hpc.pick_types(seeg=True, ecog=True)
    print("HPC channel count:", len(raw_hpc.ch_names))
    raw_rip = raw_hpc.copy().filter(
        l_freq=rip_low,
        h_freq=rip_high,
        l_trans_bandwidth=5.0,
        h_trans_bandwidth=5.0,
        method="fir",
        fir_design="firwin",
        phase="zero",
        n_jobs=-1,
        verbose=False
    )
else:
    raw_hpc = None
    raw_rip = None
    print("[WARN] HPC raw file not found. Ripple conditions will be skipped.")

#%% Load New Clean Event Tables
SW_iso_clean        = read_event_csv(sw_clean_path, "SW_iso_clean")
KC_only_clean       = read_event_csv(kc_clean_path, "KC_only_clean")
SP_only_clean       = read_event_csv(sp_clean_path, "SP_only_clean")
fast_SP_only_clean  = read_event_csv(fastsp_clean_path, "fast_SP_only_clean")
slow_SP_only_clean  = read_event_csv(slowsp_clean_path, "slow_SP_only_clean")
RIP_only_clean      = read_event_csv(rip_iso_path, "RIP_only_clean")
SW_KC               = read_event_csv(sw_kc_path, "SW_KC")
SW_KC_SP            = read_event_csv(sw_kc_sp_path, "SW_KC_SP")
SW_KC_fastSP        = read_event_csv(sw_kc_fastsp_path, "SW_KC_fastSP")
SW_KC_slowSP        = read_event_csv(sw_kc_slowsp_path, "SW_KC_slowSP")
KC_SP               = read_event_csv(kc_sp_path, "KC_SP")
KC_fastSP           = read_event_csv(kc_fastsp_path, "KC_fastSP")
KC_slowSP           = read_event_csv(kc_slowsp_path, "KC_slowSP")
SP_KC               = read_event_csv(sp_kc_path, "SP_KC")
SP_KC_SP            = read_event_csv(sp_kc_sp_path, "SP_KC_SP")
fastSP_KC           = read_event_csv(fastsp_kc_path, "fastSP_KC")
fastSP_KC_fastSP    = read_event_csv(fastsp_kc_fastsp_path, "fastSP_KC_fastSP")
slowSP_KC           = read_event_csv(slowsp_kc_path, "slowSP_KC")
slowSP_KC_slowSP    = read_event_csv(slowsp_kc_slowsp_path, "slowSP_KC_slowSP")
KC_RIP              = read_event_csv(kc_rip_path, "KC_RIP")
KC_fastSP_RIP       = read_event_csv(kc_fastsp_rip_path, "KC_fastSP_RIP")
KC_slowSP_RIP       = read_event_csv(kc_slowsp_rip_path, "KC_slowSP_RIP")
fastSP_RIP          = read_event_csv(fastsp_rip_path, "fastSP_RIP")
slowSP_RIP          = read_event_csv(slowsp_rip_path, "slowSP_RIP")
SW_RIP              = read_event_csv(sw_rip_path, "SW_RIP")
SW_fastSP_RIP       = read_event_csv(sw_fastsp_rip_path, "SW_fastSP_RIP")
SW_slowSP_RIP       = read_event_csv(sw_slowsp_rip_path, "SW_slowSP_RIP")
CleanWin            = read_event_csv(cleanwin_path, "CleanWin")
if not CleanWin.empty and "CenterTime" not in CleanWin.columns:
    CleanWin["CenterTime"] = 0.5 * (CleanWin["WinStart"] + CleanWin["WinEnd"])

#%% Define All Conditions for the Single Output
condition_specs = [
    dict(condition="SW only",              df=SW_iso_clean,        ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC only",              df=KC_only_clean,       ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SP only",              df=SP_only_clean,       ref="Peak",       raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="fastSP only",          df=fast_SP_only_clean,  ref="Peak",       raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="slowSP only",          df=slow_SP_only_clean,  ref="Peak",       raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="RIP only",             df=RIP_only_clean,      ref="RMSPeak",    raw=raw_rip, channel="Channel", tb=long_tb_ripple,  ta=long_ta_ripple),
    dict(condition="SW + RIP",             df=SW_RIP,              ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SW + fastSP + RIP",    df=SW_fastSP_RIP,       ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SW + slowSP + RIP",    df=SW_slowSP_RIP,       ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SW + KC",              df=SW_KC,               ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SW + KC + SP",         df=SW_KC_SP,            ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SW + KC + fastSP",     df=SW_KC_fastSP,        ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SW + KC + slowSP",     df=SW_KC_slowSP,        ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC + RIP",             df=KC_RIP,              ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC + fastSP + RIP",    df=KC_fastSP_RIP,       ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC + slowSP + RIP",    df=KC_slowSP_RIP,       ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC + SP",              df=KC_SP,               ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC + fastSP",          df=KC_fastSP,           ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="KC + slowSP",          df=KC_slowSP,           ref="NegPeak",    raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SP + KC",              df=SP_KC,               ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="SP + KC + SP",         df=SP_KC_SP,            ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="fastSP + KC",          df=fastSP_KC,           ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="fastSP + KC + fastSP", df=fastSP_KC_fastSP,    ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="fastSP + RIP",         df=fastSP_RIP,          ref="Peak",       raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="slowSP + KC",          df=slowSP_KC,           ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="slowSP + KC + slowSP", df=slowSP_KC_slowSP,    ref="KC_NegPeak", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="slowSP + RIP",         df=slowSP_RIP,          ref="Peak",       raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
    dict(condition="Clean windows",        df=CleanWin,            ref="CenterTime", raw=raw,     channel="Channel", tb=long_tb_default, ta=long_ta_default),
]

#%% Build Single Output
event_signal_long = build_one_output(condition_specs)
# Sort for readability
event_signal_long = event_signal_long.sort_values(
    ["condition", "channel", "time"]
).reset_index(drop=True)
# Keep exactly the old-style columns
event_signal_long = event_signal_long[["time", "condition", "channel", "value"]]

#%% Save Single Output
event_signal_long.to_csv(final_output_path, index=False)