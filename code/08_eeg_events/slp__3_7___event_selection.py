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
import math
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
from scipy.signal import hilbert
import scipy.signal as sps

import utils__config
os.chdir(utils__config.working_directory)

from utils__helpers_macro import robust_zscore

#%% Window Parameters
# Baseline windows
# For SW/KC/spindle baseline cleaning, relative to event reference time.
baseline_start = -3.0
baseline_end   = -1.0
# For ripple baseline cleaning, relative to ripple RMSPeak.
# Shorter baseline is better for ripples.
ripple_baseline_start = -0.5
ripple_baseline_end   = -0.2

# RMS / artifact-cleaning parameters
# Broad high-frequency band for artifact/RMS cleaning of SW/KC/SP events.
hf_lfreq = 16
hf_hfreq = 120
# Ripple band for ripple RMSPeak, ripple cleaning, and ripple plotting.
rip_low = 80
rip_high = 120
# Robust z-score threshold for RMS-based rejection.
rms_z_thresh = 5

# Isolation windows
# Used for SW/KC/spindle isolated categories.
isolation_window = 3.0
# Used for ripple-only isolation.
# Do not use 3 s for ripple-only unless you want very strict isolation.
ripple_isolation_window = 0.5

# Event-window RMS cleaning windows
# Around SW/KC/SP event references.
event_win_pre = isolation_window
event_win_post = isolation_window
# Around ripple RMSPeak.
ripple_event_win_pre = 0.2
ripple_event_win_post = 0.2

# Sequence windows already in your original code
# SW trough -> KC trough
sw_kc_follow = (0.0, 2.0)
# KC trough -> spindle start
kc_sp_follow = (0.0, 3.0)
# Spindle start -> KC trough
sp_kc_follow = (0.0, 2.0)

# New ripple-combination windows
# KC trough -> ripple RMSPeak
kc_rip_follow = (0.0, 3.0)
# SW trough -> ripple RMSPeak
sw_rip_follow = (0.0, 3.0)
# Spindle Peak -> ripple RMSPeak
sp_rip_follow = (0.0, 2.0)
# SW trough -> spindle start, for SW -> spindle -> ripple
sw_sp_follow = (0.0, 3.0)

# Ripple RMSPeak calculation
ripple_rms_smooth_ms = 20.0
ripple_rms_search_pad = 0.02

# Plotting parameters
plot_tb_default = 1.0
plot_ta_default = 2.0
plot_tb_ripple = 0.2
plot_ta_ripple = 0.2
target_plot_fs = 200.0
max_events_plot = 1000

#%% Helpers
def _ensure_channel_str(df):
    df = df.copy()
    if "Channel" in df.columns:
        df["Channel"] = df["Channel"].astype(str)
    return df

def baseline_and_rms(events_df, ref_col,
                     sw_df, kc_df, sp_df,
                     raw_hf, hf_data, sf_hf, t0,
                     baseline_start_rel=-3.0,
                     baseline_end_rel=-1.0,
                     rms_z_thresh=3):
    """
    Add baseline-clean columns to an event table.

    The baseline is considered clean if:
      1. It is inside the recording.
      2. It contains no SW/KC/SP in the same channel.
      3. Its HF RMS robust z-score is within threshold.
    """
    df = events_df.copy()

    if df.empty:
        df["baseline_start"] = np.nan
        df["baseline_end"] = np.nan
        df["baseline_valid"] = False
        df["baseline_no_events"] = False
        df["baseline_rms"] = np.nan
        df["baseline_rms_rz"] = np.nan
        df["baseline_hf_clean"] = False
        df["baseline_clean_all"] = False
        return df

    if ref_col not in df.columns:
        raise ValueError(f"Reference column '{ref_col}' not found in events_df.")

    df = _ensure_channel_str(df)
    sw_df = _ensure_channel_str(sw_df)
    kc_df = _ensure_channel_str(kc_df)
    sp_df = _ensure_channel_str(sp_df)

    rec_start, rec_end = raw_hf.times[0], raw_hf.times[-1]

    df["baseline_start"] = df[ref_col].astype(float) + baseline_start_rel
    df["baseline_end"] = df[ref_col].astype(float) + baseline_end_rel

    df["baseline_valid"] = (
        (df["baseline_start"] >= rec_start) &
        (df["baseline_end"] <= rec_end)
    )

    df = df.dropna(
        subset=["Channel", "Start", "End", ref_col,
                "baseline_start", "baseline_end"]
    )

    sw_start = sw_df["Start"].values
    sw_end = sw_df["End"].values
    sw_chan = sw_df["Channel"].values

    kc_start = kc_df["Start"].values
    kc_end = kc_df["End"].values
    kc_chan = kc_df["Channel"].values

    sp_start = sp_df["Start"].values
    sp_end = sp_df["End"].values
    sp_chan = sp_df["Channel"].values

    df["baseline_no_events"] = False
    df["baseline_rms"] = np.nan
    df["baseline_rms_rz"] = np.nan

    for ch in df["Channel"].unique():

        if ch not in raw_hf.ch_names:
            continue

        ch_idx = raw_hf.ch_names.index(ch)
        sig = hf_data[ch_idx, :]

        mask = (df["Channel"] == ch) & df["baseline_valid"]
        if not mask.any():
            continue

        idx_list = []
        rms_list = []
        no_evt_list = []

        ch_sw = (sw_chan == ch)
        ch_kc = (kc_chan == ch)
        ch_sp = (sp_chan == ch)

        for idx, row in df.loc[mask].iterrows():

            bs = float(row["baseline_start"])
            be = float(row["baseline_end"])

            s0 = int(np.floor((bs - t0) * sf_hf))
            s1 = int(np.ceil((be - t0) * sf_hf))

            if s0 < 0 or s1 > sig.size or s1 <= s0:
                continue

            overlap_sw = np.any((sw_end[ch_sw] > bs) & (sw_start[ch_sw] < be))
            overlap_kc = np.any((kc_end[ch_kc] > bs) & (kc_start[ch_kc] < be))
            overlap_sp = np.any((sp_end[ch_sp] > bs) & (sp_start[ch_sp] < be))

            no_events = not (overlap_sw or overlap_kc or overlap_sp)

            seg = sig[s0:s1]
            rms = np.sqrt(np.mean(seg ** 2))

            idx_list.append(idx)
            rms_list.append(rms)
            no_evt_list.append(no_events)

        if len(rms_list) == 0:
            continue

        rms_arr = np.asarray(rms_list, dtype=float)
        rz_arr = robust_zscore(rms_arr)

        df.loc[idx_list, "baseline_rms"] = rms_arr
        df.loc[idx_list, "baseline_rms_rz"] = rz_arr
        df.loc[idx_list, "baseline_no_events"] = no_evt_list

    df["baseline_hf_clean"] = (
        (df["baseline_rms_rz"].abs() <= rms_z_thresh) |
        df["baseline_rms_rz"].isna()
    )

    df["baseline_clean_all"] = (
        df["baseline_valid"] &
        df["baseline_no_events"] &
        df["baseline_hf_clean"]
    )

    return df

def add_event_rms_window(df, ref_col,
                         raw_hf, hf_data, sf_hf, t0,
                         win_pre=5.0,
                         win_post=5.0,
                         rms_z_thresh=3.0):
    """
    Add event-window RMS-clean columns.
    """
    df = df.copy()

    if df.empty:
        df["event_win_start"] = np.nan
        df["event_win_end"] = np.nan
        df["event_rms"] = np.nan
        df["event_rms_rz"] = np.nan
        df["event_win_valid"] = False
        df["event_hf_clean_window"] = False
        df["event_window_clean_all"] = False
        return df

    if ref_col not in df.columns:
        raise ValueError(f"Reference column '{ref_col}' not found in dataframe.")

    df = _ensure_channel_str(df)

    df["event_win_start"] = df[ref_col].astype(float) - win_pre
    df["event_win_end"] = df[ref_col].astype(float) + win_post
    df["event_rms"] = np.nan
    df["event_rms_rz"] = np.nan

    rec_start, rec_end = raw_hf.times[0], raw_hf.times[-1]

    df["event_win_valid"] = (
        (df["event_win_start"] >= rec_start) &
        (df["event_win_end"] <= rec_end)
    )

    for ch in df["Channel"].unique():

        if ch not in raw_hf.ch_names:
            continue

        ch_idx = raw_hf.ch_names.index(ch)
        sig = hf_data[ch_idx, :]

        mask = (df["Channel"] == ch) & df["event_win_valid"]

        if not mask.any():
            continue

        idx_list = []
        rms_list = []

        for idx, row in df.loc[mask].iterrows():

            w0 = float(row["event_win_start"])
            w1 = float(row["event_win_end"])

            s0 = int(np.floor((w0 - t0) * sf_hf))
            s1 = int(np.ceil((w1 - t0) * sf_hf))

            if s0 < 0 or s1 > sig.size or s1 <= s0:
                continue

            seg = sig[s0:s1]
            rms = np.sqrt(np.mean(seg ** 2))

            idx_list.append(idx)
            rms_list.append(rms)

        if len(rms_list) == 0:
            continue

        rms_arr = np.asarray(rms_list, dtype=float)
        rz_arr = robust_zscore(rms_arr)

        df.loc[idx_list, "event_rms"] = rms_arr
        df.loc[idx_list, "event_rms_rz"] = rz_arr

    df["event_hf_clean_window"] = (
        (df["event_rms_rz"].abs() <= rms_z_thresh) |
        df["event_rms_rz"].isna()
    )

    df["event_window_clean_all"] = (
        df["event_win_valid"] &
        df["event_hf_clean_window"]
    )

    return df

def sw_isolated(sw_df, kc_df, sp_df, isolation_window=5.0):

    sw = _ensure_channel_str(sw_df)

    if sw.empty:
        sw["SW_iso"] = False
        return sw

    kc_df = _ensure_channel_str(kc_df)
    sp_df = _ensure_channel_str(sp_df)

    sw["SW_iso"] = False

    sw_start = sw["Start"].values
    sw_end = sw["End"].values
    sw_chan = sw["Channel"].values
    sw_ref = sw["NegPeak"].values

    kc_start = kc_df["Start"].values
    kc_end = kc_df["End"].values
    kc_chan = kc_df["Channel"].values

    sp_start = sp_df["Start"].values
    sp_end = sp_df["End"].values
    sp_chan = sp_df["Channel"].values

    for i, row in sw.iterrows():

        ch = str(row["Channel"])
        t_ref = float(row["NegPeak"])

        w0 = t_ref - isolation_window
        w1 = t_ref + isolation_window

        same_ch = sw_chan == ch
        other_sw = same_ch & (sw_ref != t_ref)

        ov_sw = np.any((sw_end[other_sw] > w0) & (sw_start[other_sw] < w1))

        ch_kc = kc_chan == ch
        ov_kc = np.any((kc_end[ch_kc] > w0) & (kc_start[ch_kc] < w1))

        ch_sp = sp_chan == ch
        ov_sp = np.any((sp_end[ch_sp] > w0) & (sp_start[ch_sp] < w1))

        sw.at[i, "SW_iso"] = not (ov_sw or ov_kc or ov_sp)

    return sw[(sw["SW_iso"]) & (sw["baseline_clean_all"])].copy()

def kc_isolated(kc_df, sw_df, sp_df, isolation_window=5.0):

    kc = _ensure_channel_str(kc_df)

    if kc.empty:
        kc["KC_iso"] = False
        return kc

    sw_df = _ensure_channel_str(sw_df)
    sp_df = _ensure_channel_str(sp_df)

    kc["KC_iso"] = False

    sw_start = sw_df["Start"].values
    sw_end = sw_df["End"].values
    sw_chan = sw_df["Channel"].values

    kc_start = kc["Start"].values
    kc_end = kc["End"].values
    kc_chan = kc["Channel"].values

    sp_start = sp_df["Start"].values
    sp_end = sp_df["End"].values
    sp_chan = sp_df["Channel"].values

    for i, row in kc.iterrows():

        ch = str(row["Channel"])
        t_ref = float(row["NegPeak"])

        w0 = t_ref - isolation_window
        w1 = t_ref + isolation_window

        ch_sw = sw_chan == ch
        ov_sw = np.any((sw_end[ch_sw] > w0) & (sw_start[ch_sw] < w1))

        ch_kc = kc_chan == ch
        same_evt = (kc_start == row["Start"]) & (kc_end == row["End"])
        other_kc = ch_kc & (~same_evt)

        ov_kc = np.any((kc_end[other_kc] > w0) & (kc_start[other_kc] < w1))

        ch_sp = sp_chan == ch
        ov_sp = np.any((sp_end[ch_sp] > w0) & (sp_start[ch_sp] < w1))

        kc.at[i, "KC_iso"] = not (ov_sw or ov_kc or ov_sp)

    return kc[(kc["KC_iso"]) & (kc["baseline_clean_all"])].copy()

def sp_isolated(sp_df, sw_df, kc_df, isolation_window=5.0):

    sp = _ensure_channel_str(sp_df)

    if sp.empty:
        sp["SP_iso"] = False
        return sp

    sw_df = _ensure_channel_str(sw_df)
    kc_df = _ensure_channel_str(kc_df)

    sp["SP_iso"] = False

    sw_start = sw_df["Start"].values
    sw_end = sw_df["End"].values
    sw_chan = sw_df["Channel"].values

    kc_start = kc_df["Start"].values
    kc_end = kc_df["End"].values
    kc_chan = kc_df["Channel"].values

    sp_start = sp["Start"].values
    sp_end = sp["End"].values
    sp_chan = sp["Channel"].values

    for i, row in sp.iterrows():

        ch = str(row["Channel"])
        t_ref = float(row["Start"])

        w0 = t_ref - isolation_window
        w1 = t_ref + isolation_window

        ch_sw = sw_chan == ch
        ov_sw = np.any((sw_end[ch_sw] > w0) & (sw_start[ch_sw] < w1))

        ch_kc = kc_chan == ch
        ov_kc = np.any((kc_end[ch_kc] > w0) & (kc_start[ch_kc] < w1))

        ch_sp = sp_chan == ch
        same_evt = (sp_start == row["Start"]) & (sp_end == row["End"])
        other_sp = ch_sp & (~same_evt)

        ov_sp = np.any((sp_end[other_sp] > w0) & (sp_start[other_sp] < w1))

        sp.at[i, "SP_iso"] = not (ov_sw or ov_kc or ov_sp)

    return sp[(sp["SP_iso"]) & (sp["baseline_clean_all"])].copy()

def add_ripple_rms_peak(rip_df, raw_rip,
                        ref_col="RMSPeak",
                        smooth_ms=20.0,
                        pad_s=0.02):
    """
    Add an RMS-based reference time for each ripple.
    This is the ripple equivalent of NegPeak/Peak.
    """
    rip = _ensure_channel_str(rip_df)

    if rip.empty:
        rip[ref_col] = np.nan
        return rip

    required = {"Channel", "Start", "End"}
    if not required.issubset(rip.columns):
        raise ValueError("Ripple dataframe must contain Channel, Start, and End.")

    rip[ref_col] = np.nan

    sf_local = float(raw_rip.info["sfreq"])
    win = int(round((smooth_ms / 1000.0) * sf_local))
    win = max(win, 1)

    for idx, row in rip.iterrows():

        ch = str(row["Channel"])

        if ch not in raw_rip.ch_names:
            continue

        ch_idx = raw_rip.ch_names.index(ch)

        t0 = float(row["Start"]) - pad_s
        t1 = float(row["End"]) + pad_s

        s0 = int(np.floor(t0 * sf_local))
        s1 = int(np.ceil(t1 * sf_local))

        s0 = max(0, s0)
        s1 = min(raw_rip.n_times, s1)

        if s1 <= s0:
            continue

        x = raw_rip.get_data(picks=[ch_idx], start=s0, stop=s1)[0] * 1e6

        rms = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, mode="same"))

        if rms.size == 0 or np.all(~np.isfinite(rms)):
            continue

        peak_local = int(np.nanargmax(rms))
        peak_sample = s0 + peak_local
        peak_time = peak_sample / sf_local

        rip.at[idx, ref_col] = peak_time

    return rip

def ripple_isolated(rip_df, sw_df, kc_df, sp_df, isolation_window=0.5):
    """
    Isolated ripples:
      - no SW/KC/SP in same channel within ±isolation_window
      - no other ripple in same channel within ±isolation_window
      - requires baseline_clean_all already computed
    """
    rip = _ensure_channel_str(rip_df)

    if rip.empty:
        rip["RIP_iso"] = False
        return rip

    sw_df = _ensure_channel_str(sw_df)
    kc_df = _ensure_channel_str(kc_df)
    sp_df = _ensure_channel_str(sp_df)

    rip["RIP_iso"] = False

    sw_start = sw_df["Start"].values
    sw_end = sw_df["End"].values
    sw_chan = sw_df["Channel"].values

    kc_start = kc_df["Start"].values
    kc_end = kc_df["End"].values
    kc_chan = kc_df["Channel"].values

    sp_start = sp_df["Start"].values
    sp_end = sp_df["End"].values
    sp_chan = sp_df["Channel"].values

    rip_start = rip["Start"].values
    rip_end = rip["End"].values
    rip_chan = rip["Channel"].values

    for i, row in rip.iterrows():

        ch = str(row["Channel"])
        t_ref = float(row["RMSPeak"])

        w0 = t_ref - isolation_window
        w1 = t_ref + isolation_window

        ch_sw = sw_chan == ch
        ch_kc = kc_chan == ch
        ch_sp = sp_chan == ch
        ch_rip = rip_chan == ch

        ov_sw = np.any((sw_end[ch_sw] > w0) & (sw_start[ch_sw] < w1))
        ov_kc = np.any((kc_end[ch_kc] > w0) & (kc_start[ch_kc] < w1))
        ov_sp = np.any((sp_end[ch_sp] > w0) & (sp_start[ch_sp] < w1))

        same_evt = (rip_start == row["Start"]) & (rip_end == row["End"])
        other_rip = ch_rip & (~same_evt)

        ov_rip = np.any((rip_end[other_rip] > w0) & (rip_start[other_rip] < w1))

        rip.at[i, "RIP_iso"] = not (ov_sw or ov_kc or ov_sp or ov_rip)

    return rip[(rip["RIP_iso"]) & (rip["baseline_clean_all"])].copy()

def sw_follow_categories(sw_df, kc_df, sp_df,
                         sw_kc_window=(0.0, 2.0),
                         kc_sp_window=(0.0, 3.0)):
    """
    SW -> KC and SW -> KC -> SP.
    SW and KC/SP must be in the same channel.
    """
    sw = _ensure_channel_str(sw_df)

    if sw.empty:
        sw["SW_follow_KC"] = False
        sw["SW_follow_KC_SP"] = False
        sw["KC_NegPeak"] = np.nan
        return sw[[]].copy(), sw[[]].copy()

    kc_df = _ensure_channel_str(kc_df)
    sp_df = _ensure_channel_str(sp_df)

    sw["SW_follow_KC"] = False
    sw["SW_follow_KC_SP"] = False
    sw["KC_NegPeak"] = np.nan

    kc_ref = kc_df["NegPeak"].values
    kc_chan = kc_df["Channel"].values

    sp_start = sp_df["Start"].values
    sp_chan = sp_df["Channel"].values

    for i, row in sw.iterrows():

        ch = str(row["Channel"])
        t_sw = float(row["NegPeak"])

        ch_kc = kc_chan == ch
        t1 = t_sw + sw_kc_window[0]
        t2 = t_sw + sw_kc_window[1]

        kc_after_mask = ch_kc & (kc_ref >= t1) & (kc_ref <= t2)

        if not np.any(kc_after_mask):
            continue

        kc_times = kc_ref[kc_after_mask]
        kc_t0 = np.min(kc_times)

        sw.at[i, "SW_follow_KC"] = True
        sw.at[i, "KC_NegPeak"] = kc_t0

        has_sp_after_kc = False

        for kc_t in kc_times:

            ch_sp = sp_chan == ch
            ks1 = kc_t + kc_sp_window[0]
            ks2 = kc_t + kc_sp_window[1]

            sp_after = np.any(ch_sp & (sp_start >= ks1) & (sp_start <= ks2))

            if sp_after:
                has_sp_after_kc = True
                break

        if has_sp_after_kc:
            sw.at[i, "SW_follow_KC_SP"] = True

    SW_KC = sw[(sw["baseline_clean_all"]) & (sw["SW_follow_KC"])].copy()
    SW_KC_SP = sw[(sw["baseline_clean_all"]) & (sw["SW_follow_KC_SP"])].copy()

    return SW_KC, SW_KC_SP

def kc_followed_by_spindles(kc_df, sp_df, kc_sp_window=(0.0, 3.0)):
    """
    KC -> spindle.
    KC and spindle must be in the same channel.
    """
    kc = _ensure_channel_str(kc_df)

    if kc.empty:
        kc["KC_follow_SP"] = False
        kc["KC_NegPeak"] = np.nan
        return kc[[]].copy()

    sp_df = _ensure_channel_str(sp_df)

    kc["KC_follow_SP"] = False
    kc["KC_NegPeak"] = kc["NegPeak"].values

    sp_start = sp_df["Start"].values
    sp_chan = sp_df["Channel"].values

    for i, row in kc.iterrows():

        ch = str(row["Channel"])
        t_kc = float(row["NegPeak"])

        ch_sp = sp_chan == ch
        t1 = t_kc + kc_sp_window[0]
        t2 = t_kc + kc_sp_window[1]

        has_sp = np.any(ch_sp & (sp_start >= t1) & (sp_start <= t2))

        kc.at[i, "KC_follow_SP"] = has_sp

    KC_SP = kc[(kc["baseline_clean_all"]) & (kc["KC_follow_SP"])].copy()

    return KC_SP

def sp_follow_categories(sp_df, kc_df, sp_all_df,
                         sp_kc_window=(0.0, 2.0),
                         kc_sp_window=(0.0, 3.0)):
    """
    SP -> KC and SP -> KC -> SP.
    SP and KC/SP must be in the same channel.
    """
    sp = _ensure_channel_str(sp_df)

    if sp.empty:
        sp["SP_follow_KC"] = False
        sp["SP_follow_KC_SP"] = False
        sp["KC_NegPeak"] = np.nan
        return sp[[]].copy(), sp[[]].copy()

    kc_df = _ensure_channel_str(kc_df)
    sp_all_df = _ensure_channel_str(sp_all_df)

    sp["SP_follow_KC"] = False
    sp["SP_follow_KC_SP"] = False
    sp["KC_NegPeak"] = np.nan

    kc_ref = kc_df["NegPeak"].values
    kc_chan = kc_df["Channel"].values

    sp2_start = sp_all_df["Start"].values
    sp2_chan = sp_all_df["Channel"].values

    for i, row in sp.iterrows():

        ch = str(row["Channel"])
        t_sp = float(row["Start"])

        ch_kc = kc_chan == ch
        t1 = t_sp + sp_kc_window[0]
        t2 = t_sp + sp_kc_window[1]

        kc_after_mask = ch_kc & (kc_ref >= t1) & (kc_ref <= t2)

        if not np.any(kc_after_mask):
            continue

        kc_times = kc_ref[kc_after_mask]
        kc_t0 = np.min(kc_times)

        sp.at[i, "SP_follow_KC"] = True
        sp.at[i, "KC_NegPeak"] = kc_t0

        has_sp_after_kc = False

        for kc_t in kc_times:

            ch_sp2 = sp2_chan == ch
            ks1 = kc_t + kc_sp_window[0]
            ks2 = kc_t + kc_sp_window[1]

            sp_after = np.any(
                ch_sp2 &
                (sp2_start >= ks1) &
                (sp2_start <= ks2) &
                (sp2_start != t_sp)
            )

            if sp_after:
                has_sp_after_kc = True
                break

        if has_sp_after_kc:
            sp.at[i, "SP_follow_KC_SP"] = True

    SP_KC = sp[(sp["baseline_clean_all"]) & (sp["SP_follow_KC"])].copy()
    SP_KC_SP = sp[(sp["baseline_clean_all"]) & (sp["SP_follow_KC_SP"])].copy()

    return SP_KC, SP_KC_SP

def _earliest_ripple_after(t_ref, rip_df, ripple_window=(0.0, 2.0)):
    """
    Find earliest ripple after a reference time.

    This does NOT require same-channel matching because ripples are detected
    from hippocampal channels, whereas SW/KC/SP may be cortical.
    """
    if rip_df is None or rip_df.empty:
        return None

    t1 = float(t_ref) + ripple_window[0]
    t2 = float(t_ref) + ripple_window[1]

    mask = (
        (rip_df["RMSPeak"] >= t1) &
        (rip_df["RMSPeak"] <= t2)
    )

    if not mask.any():
        return None

    candidates = rip_df.loc[mask].copy()
    candidates = candidates.sort_values("RMSPeak")

    return candidates.iloc[0]

def event_followed_by_ripple(anchor_df, rip_df, anchor_ref_col,
                             ripple_window=(0.0, 2.0),
                             anchor_label="EVENT"):
    """
    Generic EVENT -> RIP category.

    Examples:
      KC -> ripple
      SW -> ripple
    """
    ev = anchor_df.copy()

    if ev.empty:
        ev[f"{anchor_label}_follow_RIP"] = False
        ev["RIP_Channel"] = np.nan
        ev["RIP_Start"] = np.nan
        ev["RIP_End"] = np.nan
        ev["RIP_RMSPeak"] = np.nan
        return ev[[]].copy()

    ev[f"{anchor_label}_follow_RIP"] = False
    ev["RIP_Channel"] = np.nan
    ev["RIP_Start"] = np.nan
    ev["RIP_End"] = np.nan
    ev["RIP_RMSPeak"] = np.nan

    for i, row in ev.iterrows():

        if anchor_ref_col not in row or pd.isna(row[anchor_ref_col]):
            continue

        rip = _earliest_ripple_after(
            t_ref=row[anchor_ref_col],
            rip_df=rip_df,
            ripple_window=ripple_window
        )

        if rip is None:
            continue

        ev.at[i, f"{anchor_label}_follow_RIP"] = True
        ev.at[i, "RIP_Channel"] = rip["Channel"]
        ev.at[i, "RIP_Start"] = rip["Start"]
        ev.at[i, "RIP_End"] = rip["End"]
        ev.at[i, "RIP_RMSPeak"] = rip["RMSPeak"]

    out = ev[
        (ev["baseline_clean_all"]) &
        (ev[f"{anchor_label}_follow_RIP"])
    ].copy()

    return out

def spindle_followed_by_ripple(sp_df, rip_df,
                               sp_ref_col="Peak",
                               ripple_window=(0.0, 2.0),
                               spindle_label="SP"):
    """
    SP -> RIP category.

    Examples:
      fast spindle -> ripple
      slow spindle -> ripple
    """
    sp = sp_df.copy()

    if sp.empty:
        sp[f"{spindle_label}_follow_RIP"] = False
        sp["RIP_Channel"] = np.nan
        sp["RIP_Start"] = np.nan
        sp["RIP_End"] = np.nan
        sp["RIP_RMSPeak"] = np.nan
        return sp[[]].copy()

    sp[f"{spindle_label}_follow_RIP"] = False
    sp["RIP_Channel"] = np.nan
    sp["RIP_Start"] = np.nan
    sp["RIP_End"] = np.nan
    sp["RIP_RMSPeak"] = np.nan

    for i, row in sp.iterrows():

        if sp_ref_col not in row or pd.isna(row[sp_ref_col]):
            continue

        rip = _earliest_ripple_after(
            t_ref=row[sp_ref_col],
            rip_df=rip_df,
            ripple_window=ripple_window
        )

        if rip is None:
            continue

        sp.at[i, f"{spindle_label}_follow_RIP"] = True
        sp.at[i, "RIP_Channel"] = rip["Channel"]
        sp.at[i, "RIP_Start"] = rip["Start"]
        sp.at[i, "RIP_End"] = rip["End"]
        sp.at[i, "RIP_RMSPeak"] = rip["RMSPeak"]

    out = sp[
        (sp["baseline_clean_all"]) &
        (sp[f"{spindle_label}_follow_RIP"])
    ].copy()

    return out

def kc_spindle_ripple(kc_df, sp_df, rip_df,
                      kc_sp_window=(0.0, 3.0),
                      sp_rip_window=(0.0, 2.0),
                      spindle_label="SP"):
    """
    KC -> spindle -> ripple.

    KC and spindle are required to be in the same channel.
    Ripple is not required to be in the same channel.
    """
    kc = _ensure_channel_str(kc_df)
    sp = _ensure_channel_str(sp_df)

    if kc.empty or sp.empty or rip_df.empty:
        kc[f"KC_follow_{spindle_label}_RIP"] = False
        return kc[[]].copy()

    kc[f"KC_follow_{spindle_label}_RIP"] = False

    kc["SP_Channel"] = np.nan
    kc["SP_Start"] = np.nan
    kc["SP_End"] = np.nan
    kc["SP_Peak"] = np.nan

    kc["RIP_Channel"] = np.nan
    kc["RIP_Start"] = np.nan
    kc["RIP_End"] = np.nan
    kc["RIP_RMSPeak"] = np.nan

    sp_start = sp["Start"].values
    sp_end = sp["End"].values
    sp_chan = sp["Channel"].values

    for i, row in kc.iterrows():

        ch = str(row["Channel"])
        t_kc = float(row["NegPeak"])

        s1 = t_kc + kc_sp_window[0]
        s2 = t_kc + kc_sp_window[1]

        ch_sp = sp_chan == ch

        sp_mask = (
            ch_sp &
            (sp_start >= s1) &
            (sp_start <= s2)
        )

        if not np.any(sp_mask):
            continue

        sp_candidates = sp.loc[sp_mask].copy()
        sp_candidates = sp_candidates.sort_values("Start")

        chosen_sp = sp_candidates.iloc[0]

        if "Peak" in chosen_sp and not pd.isna(chosen_sp["Peak"]):
            sp_ref = float(chosen_sp["Peak"])
        else:
            sp_ref = 0.5 * (float(chosen_sp["Start"]) + float(chosen_sp["End"]))

        rip = _earliest_ripple_after(
            t_ref=sp_ref,
            rip_df=rip_df,
            ripple_window=sp_rip_window
        )

        if rip is None:
            continue

        kc.at[i, f"KC_follow_{spindle_label}_RIP"] = True

        kc.at[i, "SP_Channel"] = chosen_sp["Channel"]
        kc.at[i, "SP_Start"] = chosen_sp["Start"]
        kc.at[i, "SP_End"] = chosen_sp["End"]
        kc.at[i, "SP_Peak"] = sp_ref

        kc.at[i, "RIP_Channel"] = rip["Channel"]
        kc.at[i, "RIP_Start"] = rip["Start"]
        kc.at[i, "RIP_End"] = rip["End"]
        kc.at[i, "RIP_RMSPeak"] = rip["RMSPeak"]

    out = kc[
        (kc["baseline_clean_all"]) &
        (kc[f"KC_follow_{spindle_label}_RIP"])
    ].copy()

    return out

def sw_spindle_ripple(sw_df, sp_df, rip_df,
                      sw_sp_window=(0.0, 3.0),
                      sp_rip_window=(0.0, 2.0),
                      spindle_label="SP"):
    """
    SW -> spindle -> ripple.

    SW and spindle are required to be in the same channel.
    Ripple is not required to be in the same channel.
    """
    sw = _ensure_channel_str(sw_df)
    sp = _ensure_channel_str(sp_df)

    if sw.empty or sp.empty or rip_df.empty:
        sw[f"SW_follow_{spindle_label}_RIP"] = False
        return sw[[]].copy()

    sw[f"SW_follow_{spindle_label}_RIP"] = False

    sw["SP_Channel"] = np.nan
    sw["SP_Start"] = np.nan
    sw["SP_End"] = np.nan
    sw["SP_Peak"] = np.nan

    sw["RIP_Channel"] = np.nan
    sw["RIP_Start"] = np.nan
    sw["RIP_End"] = np.nan
    sw["RIP_RMSPeak"] = np.nan

    sp_start = sp["Start"].values
    sp_end = sp["End"].values
    sp_chan = sp["Channel"].values

    for i, row in sw.iterrows():

        ch = str(row["Channel"])
        t_sw = float(row["NegPeak"])

        s1 = t_sw + sw_sp_window[0]
        s2 = t_sw + sw_sp_window[1]

        ch_sp = sp_chan == ch

        sp_mask = (
            ch_sp &
            (sp_start >= s1) &
            (sp_start <= s2)
        )

        if not np.any(sp_mask):
            continue

        sp_candidates = sp.loc[sp_mask].copy()
        sp_candidates = sp_candidates.sort_values("Start")

        chosen_sp = sp_candidates.iloc[0]

        if "Peak" in chosen_sp and not pd.isna(chosen_sp["Peak"]):
            sp_ref = float(chosen_sp["Peak"])
        else:
            sp_ref = 0.5 * (float(chosen_sp["Start"]) + float(chosen_sp["End"]))

        rip = _earliest_ripple_after(
            t_ref=sp_ref,
            rip_df=rip_df,
            ripple_window=sp_rip_window
        )

        if rip is None:
            continue

        sw.at[i, f"SW_follow_{spindle_label}_RIP"] = True

        sw.at[i, "SP_Channel"] = chosen_sp["Channel"]
        sw.at[i, "SP_Start"] = chosen_sp["Start"]
        sw.at[i, "SP_End"] = chosen_sp["End"]
        sw.at[i, "SP_Peak"] = sp_ref

        sw.at[i, "RIP_Channel"] = rip["Channel"]
        sw.at[i, "RIP_Start"] = rip["Start"]
        sw.at[i, "RIP_End"] = rip["End"]
        sw.at[i, "RIP_RMSPeak"] = rip["RMSPeak"]

    out = sw[
        (sw["baseline_clean_all"]) &
        (sw[f"SW_follow_{spindle_label}_RIP"])
    ].copy()

    return out

def find_clean_windows(raw_hf, hf_data, sf_hf, t0,
                       sw_df, kc_df, sp_df,
                       win_len=5.0,
                       step=5.0,
                       rms_z_thresh=3.0):

    rec_start, rec_end = raw_hf.times[0], raw_hf.times[-1]
    max_start = rec_end - win_len

    sw_df = _ensure_channel_str(sw_df)
    kc_df = _ensure_channel_str(kc_df)
    sp_df = _ensure_channel_str(sp_df)

    sw_start = sw_df["Start"].values
    sw_end = sw_df["End"].values
    sw_chan = sw_df["Channel"].values

    kc_start = kc_df["Start"].values
    kc_end = kc_df["End"].values
    kc_chan = kc_df["Channel"].values

    sp_start = sp_df["Start"].values
    sp_end = sp_df["End"].values
    sp_chan = sp_df["Channel"].values

    rows = []

    for ch in raw_hf.ch_names:

        ch_idx = raw_hf.ch_names.index(ch)
        sig = hf_data[ch_idx, :]

        ch_sw = sw_chan == ch
        ch_kc = kc_chan == ch
        ch_sp = sp_chan == ch

        t = rec_start

        while t <= max_start:

            w0 = t
            w1 = t + win_len

            overlap_sw = np.any((sw_end[ch_sw] > w0) & (sw_start[ch_sw] < w1))
            overlap_kc = np.any((kc_end[ch_kc] > w0) & (kc_start[ch_kc] < w1))
            overlap_sp = np.any((sp_end[ch_sp] > w0) & (sp_start[ch_sp] < w1))

            if not (overlap_sw or overlap_kc or overlap_sp):

                s0 = int(np.floor((w0 - t0) * sf_hf))
                s1 = int(np.ceil((w1 - t0) * sf_hf))

                if s0 >= 0 and s1 <= sig.size and s1 > s0:

                    seg = sig[s0:s1]
                    rms = np.sqrt(np.mean(seg ** 2))

                    rows.append({
                        "Channel": ch,
                        "WinStart": w0,
                        "WinEnd": w1,
                        "RMS": rms
                    })

            t += step

    if not rows:
        return pd.DataFrame(
            columns=["Channel", "WinStart", "WinEnd", "RMS", "RMS_rz", "HF_clean"]
        )

    df = pd.DataFrame(rows)
    df["RMS_rz"] = np.nan

    for ch in df["Channel"].unique():

        mask = df["Channel"] == ch
        rz = robust_zscore(df.loc[mask, "RMS"].values.astype(float))
        df.loc[mask, "RMS_rz"] = rz

    df["HF_clean"] = df["RMS_rz"].abs() <= rms_z_thresh

    return df[df["HF_clean"]].copy()

def stack_segments_for_avg_event(df_ev, ref_col, raw,
                                 tb=5.0,
                                 ta=5.0,
                                 sf=None,
                                 perc=(10, 90),
                                 max_events=100):

    if sf is None:
        sf = float(raw.info["sfreq"])
    else:
        sf = float(sf)

    df_ev = df_ev.copy()

    if df_ev.empty:
        return np.array([]), None, None, (None, None)

    if ref_col not in df_ev.columns:
        raise ValueError(f"Reference column '{ref_col}' not found in dataframe.")

    df_ev = _ensure_channel_str(df_ev)

    if len(df_ev) > max_events:
        df_ev = df_ev.iloc[:max_events].copy()

    n_before = int(tb * sf)
    n_after = int(ta * sf)
    n_samp = n_before + n_after

    t0_rec = raw.times[0]

    segments = []

    for _, row in df_ev.iterrows():

        ch = str(row["Channel"])

        if ch not in raw.ch_names:
            continue

        t_ref = row[ref_col]

        if pd.isna(t_ref):
            continue

        center_sample = int(round((float(t_ref) - t0_rec) * sf))

        s0 = center_sample - n_before
        s1 = center_sample + n_after

        if s0 < 0 or s1 > raw.n_times:
            continue

        seg = raw.get_data(picks=[ch], start=s0, stop=s1)[0] * 1e6

        if seg.shape[0] != n_samp:
            continue

        segments.append(seg)

    if len(segments) == 0:
        return np.array([]), None, None, (None, None)

    X = np.vstack(segments)
    t = np.arange(-n_before, n_after) / sf

    mean_wave = np.nanmean(X, axis=0)
    p_low, p_high = np.nanpercentile(X, perc, axis=0)

    return t, X, mean_wave, (p_low, p_high)

def get_filtered_raw(raw_obj, source_name, l_freq, h_freq):
    key = (source_name, float(l_freq), float(h_freq))
    if key not in _filtered_cache:
        _filtered_cache[key] = raw_obj.copy().filter(
            l_freq=l_freq,
            h_freq=h_freq,
            method="fir",
            fir_design="firwin",
            phase="zero",
            verbose=False
        )
    return _filtered_cache[key]

def _get_segment(raw_obj, ch, center_time, tb, ta):
    """
    Extract one event-centered segment in µV.
    """
    if raw_obj is None:
        return None, None

    ch = str(ch)

    if ch not in raw_obj.ch_names:
        return None, None

    sf_local = float(raw_obj.info["sfreq"])

    n_before = int(round(tb * sf_local))
    n_after = int(round(ta * sf_local))

    center = int(round(float(center_time) * sf_local))

    s0 = center - n_before
    s1 = center + n_after

    if s0 < 0 or s1 > raw_obj.n_times or s1 <= s0:
        return None, None

    seg = raw_obj.get_data(picks=[ch], start=s0, stop=s1)[0] * 1e6
    t = np.arange(-n_before, n_after) / sf_local

    return t, seg

def _stack_segments(events, raw_obj, ref_col, tb, ta,
                    max_events=1000, channel_col="Channel"):
    """
    Stack event-centered segments from a given channel column.
    """
    if events is None or len(events) == 0:
        return None, None, None, (None, None)

    df = events.copy()

    if ref_col not in df.columns or channel_col not in df.columns:
        return None, None, None, (None, None)

    df = df.dropna(subset=[ref_col, channel_col]).copy()
    df[channel_col] = df[channel_col].astype(str)

    if len(df) == 0:
        return None, None, None, (None, None)

    if len(df) > max_events:
        df = df.sample(n=max_events, random_state=1)

    X = []
    t_ref = None

    for _, row in df.iterrows():
        ch = str(row[channel_col])
        t_event = float(row[ref_col])

        t, seg = _get_segment(raw_obj, ch, t_event, tb, ta)
        if seg is None:
            continue

        X.append(seg)
        t_ref = t

    if len(X) == 0:
        return None, None, None, (None, None)

    X = np.vstack(X)
    mean = np.nanmean(X, axis=0)
    p_lo = np.nanpercentile(X, 10, axis=0)
    p_hi = np.nanpercentile(X, 90, axis=0)

    return t_ref, X, mean, (p_lo, p_hi)

def _pick_representative_event(events, raw_filt, ref_col, tb, ta,
                               max_scan=1000, channel_col="Channel"):
    """
    Pick a representative event near the 75th percentile amplitude.
    """
    if events is None or len(events) == 0:
        return None

    df = events.copy()

    if ref_col not in df.columns or channel_col not in df.columns:
        return None

    df = df.dropna(subset=[ref_col, channel_col]).copy()

    if len(df) == 0:
        return None

    if len(df) > max_scan:
        df = df.sample(n=max_scan, random_state=2)

    scores = []

    for idx, row in df.iterrows():
        ch = str(row[channel_col])
        t_event = float(row[ref_col])

        _, seg = _get_segment(raw_filt, ch, t_event, tb, ta)
        if seg is None:
            continue

        ptp = np.nanmax(seg) - np.nanmin(seg)
        if np.isfinite(ptp):
            scores.append((idx, ptp))

    if len(scores) == 0:
        return None

    idxs = np.array([x[0] for x in scores])
    vals = np.array([x[1] for x in scores])

    target = np.nanpercentile(vals, 75)
    best_idx = idxs[np.argmin(np.abs(vals - target))]

    return events.loc[best_idx]

def _plot_representative(ax, event_row, raw_broad, raw_filt, ref_col,
                         tb, ta, color, title,
                         show_env=False, channel_col="Channel"):
    """
    Column 1: representative event with raw + filtered (+ envelope optional).
    """
    if event_row is None:
        ax.text(0.5, 0.5, "No event", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    if channel_col not in event_row or ref_col not in event_row:
        ax.text(0.5, 0.5, "Missing ref/channel", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    ch = str(event_row[channel_col])
    center_time = float(event_row[ref_col])

    t_raw, x_raw = _get_segment(raw_broad, ch, center_time, tb, ta)
    t_filt, x_filt = _get_segment(raw_filt, ch, center_time, tb, ta)

    if x_filt is None:
        ax.text(0.5, 0.5, "No valid segment", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    def _norm(x):
        x = x - np.nanmedian(x)
        s = np.nanpercentile(np.abs(x), 95)
        if not np.isfinite(s) or s == 0:
            s = 1.0
        return x / s

    if show_env:
        levels = [2.0, 1.0, 0.0]
    else:
        levels = [1.0, 0.0]

    if x_raw is not None:
        ax.plot(t_raw, _norm(x_raw) * 0.35 + levels[0], lw=0.8, color="0.65")
        ax.text(t_filt[0], levels[0], "Raw", va="center", ha="right",
                fontsize=7, color="0.45")

    ax.plot(t_filt, _norm(x_filt) * 0.35 + levels[1], lw=1.0, color=color)
    ax.text(t_filt[0], levels[1], "Filtered", va="center", ha="right",
            fontsize=7, color=color)

    if show_env:
        env = np.abs(hilbert(x_filt))
        ax.plot(t_filt, _norm(env) * 0.35 + levels[2], lw=1.0,
                color="#6A3D9A")
        ax.text(t_filt[0], levels[2], "Envelope", va="center", ha="right",
                fontsize=7, color="#6A3D9A")

    ax.axvline(0, lw=0.8, ls="--", color="0.35")
    ax.set_xlim(-tb, ta)
    ax.set_yticks([])
    ax.set_title(title, fontsize=8, fontweight="bold")
    ax.set_xlabel("Time (s)")

def _plot_average(ax, events, raw_filt, ref_col, tb, ta, color,
                  max_events=1000, show_env=False, channel_col="Channel"):
    """
    Column 2: event-triggered average.
    """
    t, X, mean, (p_lo, p_hi) = _stack_segments(
        events, raw_filt, ref_col, tb, ta,
        max_events=max_events, channel_col=channel_col
    )

    if X is None:
        ax.text(0.5, 0.5, "No events", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return None

    ax.plot(t, mean, lw=1.4, color=color)
    ax.fill_between(t, p_lo, p_hi, color=color, alpha=0.18, linewidth=0)

    if show_env:
        env_stack = np.abs(hilbert(X, axis=1))
        env_mean = np.nanmean(env_stack, axis=0)

        if np.nanmax(env_mean) > 0:
            env_scaled = env_mean / np.nanmax(env_mean)

            ymin, ymax = ax.get_ylim()
            env_scaled = (
                env_scaled * (0.25 * (ymax - ymin)) +
                ymin +
                0.08 * (ymax - ymin)
            )

            ax.plot(t, env_scaled, lw=1.0, color="#6A3D9A", alpha=0.9)

    ax.axvline(0, lw=0.8, ls="--", color="0.35")
    ax.axhline(0, lw=0.6, color="0.75")
    ax.set_xlim(-tb, ta)
    ax.set_title(f"N = {X.shape[0]}", fontsize=7)
    ax.set_ylabel("µV")
    ax.set_xlabel("Time (s)")

    return X.shape[0]

def _average_spectrogram(events, raw_broad, ref_col, tb, ta,
                         fmin, fmax, nperseg_sec,
                         max_events=1000,
                         channel_col="Channel"):
    """
    Average event-locked spectrogram in dB relative to pre-event baseline.
    """
    if events is None or len(events) == 0:
        return None, None, None

    df = events.copy()

    if ref_col not in df.columns or channel_col not in df.columns:
        return None, None, None

    df = df.dropna(subset=[ref_col, channel_col]).copy()

    if len(df) == 0:
        return None, None, None

    if len(df) > max_events:
        df = df.sample(n=max_events, random_state=3)

    P_all = []
    t_tf_ref = None
    f_ref = None

    sf_local = float(raw_broad.info["sfreq"])

    nperseg = int(round(nperseg_sec * sf_local))
    nperseg = max(16, min(nperseg, int(round((tb + ta) * sf_local)) // 2))
    noverlap = int(round(nperseg * 0.85))

    for _, row in df.iterrows():
        ch = str(row[channel_col])
        t_event = float(row[ref_col])

        t_seg, x = _get_segment(raw_broad, ch, t_event, tb, ta)
        if x is None:
            continue

        x = x - np.nanmean(x)

        f, tt, Sxx = sps.spectrogram(
            x,
            fs=sf_local,
            nperseg=nperseg,
            noverlap=noverlap,
            scaling="density",
            mode="psd"
        )

        tt = tt - tb
        mask_f = (f >= fmin) & (f <= fmax)

        if not np.any(mask_f):
            continue

        P = Sxx[mask_f, :]

        # baseline
        if tb >= 1.0:
            base_mask = (tt >= -tb + 0.1) & (tt <= -0.3)
        else:
            base_mask = (tt >= -tb + 0.01) & (tt <= -0.03)

        if np.sum(base_mask) < 2:
            base_mask = tt < 0

        baseline = np.nanmean(P[:, base_mask], axis=1, keepdims=True)
        P_db = 10 * np.log10((P + 1e-12) / (baseline + 1e-12))

        P_all.append(P_db)
        t_tf_ref = tt
        f_ref = f[mask_f]

    if len(P_all) == 0:
        return None, None, None

    P_mean = np.nanmean(np.stack(P_all, axis=0), axis=0)

    return t_tf_ref, f_ref, P_mean

def _plot_spectrogram(ax, events, raw_broad, ref_col, tb, ta,
                      fmin, fmax, nperseg_sec,
                      title="Power change",
                      max_events=1000,
                      channel_col="Channel"):
    """
    Column 3: average spectrogram.
    """
    tt, ff, P = _average_spectrogram(
        events, raw_broad, ref_col, tb, ta,
        fmin, fmax, nperseg_sec,
        max_events=max_events,
        channel_col=channel_col
    )

    if P is None:
        ax.text(0.5, 0.5, "No TF", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return None

    v = np.nanpercentile(np.abs(P), 98)
    if not np.isfinite(v) or v == 0:
        v = 1.0

    im = ax.imshow(
        P,
        aspect="auto",
        origin="lower",
        extent=[tt[0], tt[-1], ff[0], ff[-1]],
        cmap="magma",
        vmin=-v,
        vmax=v
    )

    ax.axvline(0, lw=0.8, ls="--", color="white", alpha=0.9)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hz")

    return im

def plot_family_figure(specs, figure_title, file_stem, max_events_plot=1000):

    n_rows = len(specs)

    fig = plt.figure(figsize=(7.4, 1.55 * n_rows), constrained_layout=False)

    gs = fig.add_gridspec(
        n_rows,
        3,
        width_ratios=[1.15, 1.15, 1.25],
        wspace=0.45,
        hspace=0.75
    )

    tf_images = []

    for r, spec in enumerate(specs):

        raw_broad = spec["raw_obj"]
        raw_filt = get_filtered_raw(
            raw_obj=spec["raw_obj"],
            source_name=spec["source_name"],
            l_freq=spec["filt_low"],
            h_freq=spec["filt_high"]
        )

        show_env = spec.get("show_env", False)

        # representative event
        ax_ex = fig.add_subplot(gs[r, 0])

        rep = _pick_representative_event(
            spec["events"],
            raw_filt,
            spec["ref_col"],
            spec["tb"],
            spec["ta"],
            max_scan=max_events_plot,
            channel_col=spec["channel_col"]
        )

        _plot_representative(
            ax_ex,
            rep,
            raw_broad,
            raw_filt,
            spec["ref_col"],
            spec["tb"],
            spec["ta"],
            spec["color"],
            spec["name"],
            show_env=show_env,
            channel_col=spec["channel_col"]
        )

        # average
        ax_avg = fig.add_subplot(gs[r, 1])

        _plot_average(
            ax_avg,
            spec["events"],
            raw_filt,
            spec["ref_col"],
            spec["tb"],
            spec["ta"],
            spec["color"],
            max_events=max_events_plot,
            show_env=show_env,
            channel_col=spec["channel_col"]
        )

        # spectrogram
        ax_tf = fig.add_subplot(gs[r, 2])

        im = _plot_spectrogram(
            ax_tf,
            spec["events"],
            raw_broad,
            spec["ref_col"],
            spec["tb"],
            spec["ta"],
            spec["tf_fmin"],
            spec["tf_fmax"],
            spec["tf_win"],
            title=f"{spec['tf_fmin']:.1f}–{spec['tf_fmax']:.0f} Hz",
            max_events=max_events_plot,
            channel_col=spec["channel_col"]
        )

        if im is not None:
            tf_images.append(im)

    fig.text(0.17, 0.985, "Representative event", ha="center", va="top",
             fontsize=9, fontweight="bold")
    fig.text(0.49, 0.985, "Event-triggered average", ha="center", va="top",
             fontsize=9, fontweight="bold")
    fig.text(0.81, 0.985, "Event-locked spectrogram", ha="center", va="top",
             fontsize=9, fontweight="bold")

    if len(tf_images) > 0:
        cax = fig.add_axes([0.92, 0.20, 0.012, 0.60])
        cb = fig.colorbar(tf_images[-1], cax=cax)
        cb.set_label("Power change (dB)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

    fig.suptitle(figure_title, y=1.025, fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.90, top=0.94, bottom=0.08)

    svg_path = os.path.join(out_fig_dir, f"S{sub}_{night}_{file_stem}.svg")

    fig.savefig(svg_path, bbox_inches="tight")

    plt.show()

    print(f"[SAVE] SVG → {svg_path}")

#%% Parameters
sub = "41"
night = "1"

base_dir = r"D:\sleep_data"

fif_path = rf"{base_dir}\fif\S{sub}_{night}_bipolar.fif"
# hpc_path = rf"{base_dir}\fif\S{sub}_{night}_hpc.fif"
hpc_path = rf"{base_dir}\fif\S16_1_hpc.fif"

sw_path = rf"{base_dir}\event_detection\S{sub}_{night}_SW.csv"
kc_path = rf"{base_dir}\event_detection\S{sub}_{night}_KC.csv"
sp_path = rf"{base_dir}\event_detection\S{sub}_{night}_SP.csv"
slow_sp_path = rf"{base_dir}\event_detection\S{sub}_{night}_slowSP.csv"
fast_sp_path = rf"{base_dir}\event_detection\S{sub}_{night}_fastSP.csv"

# Choose ripple file here
rip_path = rf"{base_dir}\event_detection\S16_1_RIP_test.csv"
# rip_path = rf"{base_dir}\event_detection\S{sub}_{night}_RIP.csv"

out_dir_clean = rf"{base_dir}\event_detection\clean"
os.makedirs(out_dir_clean, exist_ok=True)

#%% Load Data
raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
raw.pick_types(seeg=True, ecog=True)

slow_waves = pd.read_csv(sw_path)
k_complexes = pd.read_csv(kc_path)
spindles = pd.read_csv(sp_path)
fast_sp = pd.read_csv(fast_sp_path)
slow_sp = pd.read_csv(slow_sp_path)
ripples = pd.read_csv(rip_path)

slow_waves = _ensure_channel_str(slow_waves)
k_complexes = _ensure_channel_str(k_complexes)
spindles = _ensure_channel_str(spindles)
fast_sp = _ensure_channel_str(fast_sp)
slow_sp = _ensure_channel_str(slow_sp)
ripples = _ensure_channel_str(ripples)

print("Loaded events:")
print("  SW:", len(slow_waves))
print("  KC:", len(k_complexes))
print("  SP:", len(spindles))
print("  fastSP:", len(fast_sp))
print("  slowSP:", len(slow_sp))
print("  RIP:", len(ripples))

#%% Filter Data
raw_hf = raw.copy().filter(
    l_freq=hf_lfreq,
    h_freq=hf_hfreq,
    n_jobs=-1,
    verbose=False
)

hf_data = raw_hf.get_data() * 1e6
sf_hf = float(raw_hf.info["sfreq"])
t0_hf = raw_hf.times[0]

raw_hpc = mne.io.read_raw_fif(hpc_path, preload=True, verbose=False)
raw_hpc.pick_types(seeg=True, ecog=True)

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

rip_data = raw_rip.get_data() * 1e6
sf_rip = float(raw_rip.info["sfreq"])
t0_rip = raw_rip.times[0]

#%% Prepare Ripples: Add RMSPeak
if not ripples.empty:

    ripples = ripples[ripples["Channel"].isin(raw_rip.ch_names)].copy()

    ripples = add_ripple_rms_peak(
        ripples,
        raw_rip=raw_rip,
        ref_col="RMSPeak",
        smooth_ms=ripple_rms_smooth_ms,
        pad_s=ripple_rms_search_pad
    )

    ripples = ripples.dropna(subset=["RMSPeak"]).copy()

print("Ripples with RMSPeak:", len(ripples))

#%% Baseline Cleaning
sw_clean = baseline_and_rms(
    slow_waves,
    ref_col="NegPeak",
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    baseline_start_rel=baseline_start,
    baseline_end_rel=baseline_end,
    rms_z_thresh=rms_z_thresh
)

kc_clean = baseline_and_rms(
    k_complexes,
    ref_col="NegPeak",
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    baseline_start_rel=baseline_start,
    baseline_end_rel=baseline_end,
    rms_z_thresh=rms_z_thresh
)

sp_clean = baseline_and_rms(
    spindles,
    ref_col="Peak",
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    baseline_start_rel=baseline_start,
    baseline_end_rel=baseline_end,
    rms_z_thresh=rms_z_thresh
)

fast_sp_clean = baseline_and_rms(
    fast_sp,
    ref_col="Peak",
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    baseline_start_rel=baseline_start,
    baseline_end_rel=baseline_end,
    rms_z_thresh=rms_z_thresh
)

slow_sp_clean = baseline_and_rms(
    slow_sp,
    ref_col="Peak",
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    baseline_start_rel=baseline_start,
    baseline_end_rel=baseline_end,
    rms_z_thresh=rms_z_thresh
)

rip_clean_baseline = baseline_and_rms(
    ripples,
    ref_col="RMSPeak",
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    raw_hf=raw_rip,
    hf_data=rip_data,
    sf_hf=sf_rip,
    t0=t0_rip,
    baseline_start_rel=ripple_baseline_start,
    baseline_end_rel=ripple_baseline_end,
    rms_z_thresh=rms_z_thresh
)

sw_with_clean_baseline = sw_clean[sw_clean["baseline_clean_all"]].copy()
kc_with_clean_baseline = kc_clean[kc_clean["baseline_clean_all"]].copy()
sp_with_clean_baseline = sp_clean[sp_clean["baseline_clean_all"]].copy()
fast_sp_with_clean_baseline = fast_sp_clean[fast_sp_clean["baseline_clean_all"]].copy()
slow_sp_with_clean_baseline = slow_sp_clean[slow_sp_clean["baseline_clean_all"]].copy()
rip_with_clean_baseline = rip_clean_baseline[rip_clean_baseline["baseline_clean_all"]].copy()

print("After baseline cleaning:")
print("  SW:", len(sw_with_clean_baseline))
print("  KC:", len(kc_with_clean_baseline))
print("  SP:", len(sp_with_clean_baseline))
print("  fastSP:", len(fast_sp_with_clean_baseline))
print("  slowSP:", len(slow_sp_with_clean_baseline))
print("  RIP:", len(rip_with_clean_baseline))

#%% Ripple Event-Window Cleaning for Combination Analyses
# Important:
# RIP_clean is used for combinations.
# RIP_only_clean is isolated later.
RIP_clean_tmp = add_event_rms_window(
    rip_with_clean_baseline,
    ref_col="RMSPeak",
    raw_hf=raw_rip,
    hf_data=rip_data,
    sf_hf=sf_rip,
    t0=t0_rip,
    win_pre=ripple_event_win_pre,
    win_post=ripple_event_win_post,
    rms_z_thresh=rms_z_thresh
)

RIP_clean = RIP_clean_tmp[RIP_clean_tmp["event_window_clean_all"]].copy()

print("RIP_clean for combinations:", len(RIP_clean))

#%% Isolated Events
SW_iso = sw_isolated(
    sw_with_clean_baseline,
    kc_df=k_complexes,
    sp_df=spindles,
    isolation_window=isolation_window
)

KC_iso = kc_isolated(
    kc_with_clean_baseline,
    sw_df=slow_waves,
    sp_df=spindles,
    isolation_window=isolation_window
)

SP_iso = sp_isolated(
    sp_with_clean_baseline,
    sw_df=slow_waves,
    kc_df=k_complexes,
    isolation_window=isolation_window
)

fast_SP_iso = sp_isolated(
    fast_sp_with_clean_baseline,
    sw_df=slow_waves,
    kc_df=k_complexes,
    isolation_window=isolation_window
)

slow_SP_iso = sp_isolated(
    slow_sp_with_clean_baseline,
    sw_df=slow_waves,
    kc_df=k_complexes,
    isolation_window=isolation_window
)

RIP_iso = ripple_isolated(
    rip_with_clean_baseline,
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    isolation_window=ripple_isolation_window
)

#%% Event-Window Cleaning for Isolated Events
SW_iso = add_event_rms_window(
    SW_iso,
    ref_col="NegPeak",
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    win_pre=event_win_pre,
    win_post=event_win_post,
    rms_z_thresh=rms_z_thresh
)

KC_iso = add_event_rms_window(
    KC_iso,
    ref_col="NegPeak",
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    win_pre=event_win_pre,
    win_post=event_win_post,
    rms_z_thresh=rms_z_thresh
)

SP_iso = add_event_rms_window(
    SP_iso,
    ref_col="Peak",
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    win_pre=event_win_pre,
    win_post=event_win_post,
    rms_z_thresh=rms_z_thresh
)

fast_SP_iso = add_event_rms_window(
    fast_SP_iso,
    ref_col="Peak",
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    win_pre=event_win_pre,
    win_post=event_win_post,
    rms_z_thresh=rms_z_thresh
)

slow_SP_iso = add_event_rms_window(
    slow_SP_iso,
    ref_col="Peak",
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    win_pre=event_win_pre,
    win_post=event_win_post,
    rms_z_thresh=rms_z_thresh
)

RIP_iso = add_event_rms_window(
    RIP_iso,
    ref_col="RMSPeak",
    raw_hf=raw_rip,
    hf_data=rip_data,
    sf_hf=sf_rip,
    t0=t0_rip,
    win_pre=ripple_event_win_pre,
    win_post=ripple_event_win_post,
    rms_z_thresh=rms_z_thresh
)

SW_iso_clean = SW_iso[SW_iso["event_window_clean_all"]].copy()
KC_only_clean = KC_iso[KC_iso["event_window_clean_all"]].copy()
SP_only_clean = SP_iso[SP_iso["event_window_clean_all"]].copy()
fast_SP_only_clean = fast_SP_iso[fast_SP_iso["event_window_clean_all"]].copy()
slow_SP_only_clean = slow_SP_iso[slow_SP_iso["event_window_clean_all"]].copy()
RIP_only_clean = RIP_iso[RIP_iso["event_window_clean_all"]].copy()

print("After isolation + event-window cleaning:")
print("  SW_iso_clean:", len(SW_iso_clean))
print("  KC_only_clean:", len(KC_only_clean))
print("  SP_only_clean:", len(SP_only_clean))
print("  fast_SP_only_clean:", len(fast_SP_only_clean))
print("  slow_SP_only_clean:", len(slow_SP_only_clean))
print("  RIP_only_clean:", len(RIP_only_clean))

#%% Sequence Categories: SW/KC/Spindle
SW_KC, SW_KC_SP = sw_follow_categories(
    sw_with_clean_baseline,
    k_complexes,
    spindles,
    sw_kc_window=sw_kc_follow,
    kc_sp_window=kc_sp_follow
)

_, SW_KC_fastSP = sw_follow_categories(
    sw_with_clean_baseline,
    k_complexes,
    fast_sp,
    sw_kc_window=sw_kc_follow,
    kc_sp_window=kc_sp_follow
)

_, SW_KC_slowSP = sw_follow_categories(
    sw_with_clean_baseline,
    k_complexes,
    slow_sp,
    sw_kc_window=sw_kc_follow,
    kc_sp_window=kc_sp_follow
)

KC_SP = kc_followed_by_spindles(
    kc_with_clean_baseline,
    spindles,
    kc_sp_window=kc_sp_follow
)

KC_fastSP = kc_followed_by_spindles(
    kc_with_clean_baseline,
    fast_sp,
    kc_sp_window=kc_sp_follow
)

KC_slowSP = kc_followed_by_spindles(
    kc_with_clean_baseline,
    slow_sp,
    kc_sp_window=kc_sp_follow
)

SP_KC, SP_KC_SP = sp_follow_categories(
    sp_with_clean_baseline,
    k_complexes,
    spindles,
    sp_kc_window=sp_kc_follow,
    kc_sp_window=kc_sp_follow
)

fastSP_KC, fastSP_KC_fastSP = sp_follow_categories(
    fast_sp_with_clean_baseline,
    k_complexes,
    fast_sp,
    sp_kc_window=sp_kc_follow,
    kc_sp_window=kc_sp_follow
)

slowSP_KC, slowSP_KC_slowSP = sp_follow_categories(
    slow_sp_with_clean_baseline,
    k_complexes,
    slow_sp,
    sp_kc_window=sp_kc_follow,
    kc_sp_window=kc_sp_follow
)

print("SW/KC/spindle sequence categories:")
print("  SW_KC:", len(SW_KC), "| SW_KC_SP:", len(SW_KC_SP))
print("  SW_KC_fastSP:", len(SW_KC_fastSP))
print("  SW_KC_slowSP:", len(SW_KC_slowSP))
print("  KC_SP:", len(KC_SP))
print("  KC_fastSP:", len(KC_fastSP))
print("  KC_slowSP:", len(KC_slowSP))
print("  SP_KC:", len(SP_KC))
print("  SP_KC_SP:", len(SP_KC_SP))
print("  fastSP_KC:", len(fastSP_KC))
print("  fastSP_KC_fastSP:", len(fastSP_KC_fastSP))
print("  slowSP_KC:", len(slowSP_KC))
print("  slowSP_KC_slowSP:", len(slowSP_KC_slowSP))

#%% Sequence Categories: Ripple Combinations
KC_RIP = event_followed_by_ripple(
    anchor_df=kc_with_clean_baseline,
    rip_df=RIP_clean,
    anchor_ref_col="NegPeak",
    ripple_window=kc_rip_follow,
    anchor_label="KC"
)

SW_RIP = event_followed_by_ripple(
    anchor_df=sw_with_clean_baseline,
    rip_df=RIP_clean,
    anchor_ref_col="NegPeak",
    ripple_window=sw_rip_follow,
    anchor_label="SW"
)

fastSP_RIP = spindle_followed_by_ripple(
    sp_df=fast_sp_with_clean_baseline,
    rip_df=RIP_clean,
    sp_ref_col="Peak",
    ripple_window=sp_rip_follow,
    spindle_label="fastSP"
)

slowSP_RIP = spindle_followed_by_ripple(
    sp_df=slow_sp_with_clean_baseline,
    rip_df=RIP_clean,
    sp_ref_col="Peak",
    ripple_window=sp_rip_follow,
    spindle_label="slowSP"
)

KC_fastSP_RIP = kc_spindle_ripple(
    kc_df=kc_with_clean_baseline,
    sp_df=fast_sp_with_clean_baseline,
    rip_df=RIP_clean,
    kc_sp_window=kc_sp_follow,
    sp_rip_window=sp_rip_follow,
    spindle_label="fastSP"
)

KC_slowSP_RIP = kc_spindle_ripple(
    kc_df=kc_with_clean_baseline,
    sp_df=slow_sp_with_clean_baseline,
    rip_df=RIP_clean,
    kc_sp_window=kc_sp_follow,
    sp_rip_window=sp_rip_follow,
    spindle_label="slowSP"
)

SW_fastSP_RIP = sw_spindle_ripple(
    sw_df=sw_with_clean_baseline,
    sp_df=fast_sp_with_clean_baseline,
    rip_df=RIP_clean,
    sw_sp_window=sw_sp_follow,
    sp_rip_window=sp_rip_follow,
    spindle_label="fastSP"
)

SW_slowSP_RIP = sw_spindle_ripple(
    sw_df=sw_with_clean_baseline,
    sp_df=slow_sp_with_clean_baseline,
    rip_df=RIP_clean,
    sw_sp_window=sw_sp_follow,
    sp_rip_window=sp_rip_follow,
    spindle_label="slowSP"
)

print("Ripple-combination categories:")
print("  KC_RIP:", len(KC_RIP))
print("  KC_fastSP_RIP:", len(KC_fastSP_RIP))
print("  KC_slowSP_RIP:", len(KC_slowSP_RIP))
print("  fastSP_RIP:", len(fastSP_RIP))
print("  slowSP_RIP:", len(slowSP_RIP))
print("  SW_RIP:", len(SW_RIP))
print("  SW_fastSP_RIP:", len(SW_fastSP_RIP))
print("  SW_slowSP_RIP:", len(SW_slowSP_RIP))

#%% Clean Event-Free Windows
CleanWin = find_clean_windows(
    raw_hf=raw_hf,
    hf_data=hf_data,
    sf_hf=sf_hf,
    t0=t0_hf,
    sw_df=slow_waves,
    kc_df=k_complexes,
    sp_df=spindles,
    win_len=15.0,
    step=15.0,
    rms_z_thresh=rms_z_thresh
)

CleanWin = CleanWin.copy()
CleanWin["CenterTime"] = 0.5 * (CleanWin["WinStart"] + CleanWin["WinEnd"])

print("CleanWin:", len(CleanWin))

#%% Save Clean Event Tables
# Isolated categories
SW_iso_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_iso_clean.csv"), index=False)
KC_only_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_iso_clean.csv"), index=False)
SP_only_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SP_iso_clean.csv"), index=False)
fast_SP_only_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_fastSP_iso_clean.csv"), index=False)
slow_SP_only_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_slowSP_iso_clean.csv"), index=False)
RIP_only_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_RIP_iso_clean.csv"), index=False)

# Clean ripples for combination use
RIP_clean.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_RIP_clean.csv"), index=False)

# SW/KC/spindle sequences
SW_KC.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_KC.csv"), index=False)
SW_KC_SP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_KC_SP.csv"), index=False)
SW_KC_fastSP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_KC_fastSP.csv"), index=False)
SW_KC_slowSP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_KC_slowSP.csv"), index=False)

KC_SP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_SP.csv"), index=False)
KC_fastSP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_fastSP.csv"), index=False)
KC_slowSP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_slowSP.csv"), index=False)

SP_KC.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SP_KC.csv"), index=False)
SP_KC_SP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SP_KC_SP.csv"), index=False)
fastSP_KC.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_fastSP_KC.csv"), index=False)
fastSP_KC_fastSP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_fastSP_KC_fastSP.csv"), index=False)
slowSP_KC.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_slowSP_KC.csv"), index=False)
slowSP_KC_slowSP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_slowSP_KC_slowSP.csv"), index=False)

# Ripple combinations
KC_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_RIP.csv"), index=False)
KC_fastSP_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_fastSP_RIP.csv"), index=False)
KC_slowSP_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_KC_slowSP_RIP.csv"), index=False)

fastSP_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_fastSP_RIP.csv"), index=False)
slowSP_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_slowSP_RIP.csv"), index=False)

SW_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_RIP.csv"), index=False)
SW_fastSP_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_fastSP_RIP.csv"), index=False)
SW_slowSP_RIP.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_SW_slowSP_RIP.csv"), index=False)

# Clean windows
CleanWin.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_CleanWin.csv"), index=False)

print(f"[SAVE] Clean events written to {out_dir_clean}")

#%% Summary Table
summary_rows = [
    ("SW_iso_clean", len(SW_iso_clean)),
    ("KC_only_clean", len(KC_only_clean)),
    ("SP_only_clean", len(SP_only_clean)),
    ("fast_SP_only_clean", len(fast_SP_only_clean)),
    ("slow_SP_only_clean", len(slow_SP_only_clean)),
    ("RIP_only_clean", len(RIP_only_clean)),
    ("RIP_clean", len(RIP_clean)),

    ("SW_KC", len(SW_KC)),
    ("SW_KC_SP", len(SW_KC_SP)),
    ("SW_KC_fastSP", len(SW_KC_fastSP)),
    ("SW_KC_slowSP", len(SW_KC_slowSP)),

    ("KC_SP", len(KC_SP)),
    ("KC_fastSP", len(KC_fastSP)),
    ("KC_slowSP", len(KC_slowSP)),

    ("SP_KC", len(SP_KC)),
    ("SP_KC_SP", len(SP_KC_SP)),
    ("fastSP_KC", len(fastSP_KC)),
    ("fastSP_KC_fastSP", len(fastSP_KC_fastSP)),
    ("slowSP_KC", len(slowSP_KC)),
    ("slowSP_KC_slowSP", len(slowSP_KC_slowSP)),

    ("KC_RIP", len(KC_RIP)),
    ("KC_fastSP_RIP", len(KC_fastSP_RIP)),
    ("KC_slowSP_RIP", len(KC_slowSP_RIP)),
    ("fastSP_RIP", len(fastSP_RIP)),
    ("slowSP_RIP", len(slowSP_RIP)),
    ("SW_RIP", len(SW_RIP)),
    ("SW_fastSP_RIP", len(SW_fastSP_RIP)),
    ("SW_slowSP_RIP", len(SW_slowSP_RIP)),

    ("CleanWin", len(CleanWin))
]

summary_df = pd.DataFrame(summary_rows, columns=["Category", "N"])
summary_df.to_csv(os.path.join(out_dir_clean, f"S{sub}_{night}_category_summary.csv"), index=False)

print(summary_df)

#%% Average Traces
groups = [
    ("SW only",              SW_iso_clean,        "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("KC only",              KC_only_clean,       "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SP only",              SP_only_clean,       "Peak",        raw,     plot_tb_default, plot_ta_default, "black", False),
    ("fastSP only",          fast_SP_only_clean,  "Peak",        raw,     plot_tb_default, plot_ta_default, "black", False),
    ("slowSP only",          slow_SP_only_clean,  "Peak",        raw,     plot_tb_default, plot_ta_default, "black", False),
    ("RIP only",             RIP_only_clean,      "RMSPeak",     raw_rip, plot_tb_ripple,  plot_ta_ripple,  "#6A3D9A", True),

    ("SW → RIP",             SW_RIP,              "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SW → fastSP → RIP",    SW_fastSP_RIP,       "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SW → slowSP → RIP",    SW_slowSP_RIP,       "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SW → KC",              SW_KC,               "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SW → KC + SP",         SW_KC_SP,            "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SW → KC + fastSP",     SW_KC_fastSP,        "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SW → KC + slowSP",     SW_KC_slowSP,        "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),

    ("KC → RIP",             KC_RIP,              "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("KC → fastSP → RIP",    KC_fastSP_RIP,       "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("KC → slowSP → RIP",    KC_slowSP_RIP,       "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("KC → SP",              KC_SP,               "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("KC → fastSP",          KC_fastSP,           "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),
    ("KC → slowSP",          KC_slowSP,           "NegPeak",     raw,     plot_tb_default, plot_ta_default, "black", False),

    ("SP → KC",              SP_KC,               "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("SP → KC + SP",         SP_KC_SP,            "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("fastSP → KC",          fastSP_KC,           "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("fastSP → KC + fastSP", fastSP_KC_fastSP,    "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("fastSP → RIP",         fastSP_RIP,          "Peak",        raw,     plot_tb_default, plot_ta_default, "black", False),
    ("slowSP → KC",          slowSP_KC,           "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("slowSP → KC + slowSP", slowSP_KC_slowSP,    "KC_NegPeak",  raw,     plot_tb_default, plot_ta_default, "black", False),
    ("slowSP → RIP",         slowSP_RIP,          "Peak",        raw,     plot_tb_default, plot_ta_default, "black", False),

    ("Clean windows",        CleanWin,            "CenterTime",  raw,     plot_tb_default, plot_ta_default, "black", False)
]

#%% Plot
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 6,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

out_fig_dir = os.path.join(base_dir, "Figures\event_detection")
os.makedirs(out_fig_dir, exist_ok=True)

_filtered_cache = {}

# 1) Isolated events figure
isolated_specs = [
    dict(
        name="SW only",
        events=SW_iso_clean,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.5, ta=1.5,
        filt_low=0.3, filt_high=1.5,
        tf_fmin=0.3, tf_fmax=20,
        tf_win=0.8,
        color="#2C3E50"
    ),
    dict(
        name="KC only",
        events=KC_only_clean,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=2.0, ta=2.0,
        filt_low=0.3, filt_high=4.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.8,
        color="#1F77B4"
    ),
    dict(
        name="SP only",
        events=SP_only_clean,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.5, ta=1.5,
        filt_low=8.0, filt_high=16.0,
        tf_fmin=4, tf_fmax=25,
        tf_win=0.5,
        color="#7F7F7F"
    ),
    dict(
        name="fastSP only",
        events=fast_SP_only_clean,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.5, ta=1.5,
        filt_low=12.0, filt_high=16.0,
        tf_fmin=4, tf_fmax=25,
        tf_win=0.5,
        color="#C0392B"
    ),
    dict(
        name="slowSP only",
        events=slow_SP_only_clean,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.5, ta=1.5,
        filt_low=8.0, filt_high=12.0,
        tf_fmin=4, tf_fmax=25,
        tf_win=0.5,
        color="#D4A017"
    ),
    dict(
        name="RIP only",
        events=RIP_only_clean,
        raw_obj=raw_hpc,
        source_name="raw_hpc",
        ref_col="RMSPeak",
        channel_col="Channel",
        tb=0.20, ta=0.20,
        filt_low=80.0, filt_high=120.0,
        tf_fmin=40, tf_fmax=125,
        tf_win=0.08,
        color="#6A3D9A",
        show_env=True
    ),
]

plot_family_figure(
    isolated_specs,
    figure_title=f"Isolated clean sleep events — S{sub}, night {night}",
    file_stem="nature_isolated"
)

# 2) SW family figure
sw_specs = [
    dict(
        name="SW → RIP",
        events=SW_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.5,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#2C3E50"
    ),
    dict(
        name="SW → fastSP → RIP",
        events=SW_fastSP_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.5,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#2C3E50"
    ),
    dict(
        name="SW → slowSP → RIP",
        events=SW_slowSP_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.5,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#2C3E50"
    ),
    dict(
        name="SW → KC",
        events=SW_KC,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=4.0,
        tf_fmin=0.3, tf_fmax=10,
        tf_win=0.6,
        color="#2C3E50"
    ),
    dict(
        name="SW → KC + SP",
        events=SW_KC_SP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#2C3E50"
    ),
    dict(
        name="SW → KC + fastSP",
        events=SW_KC_fastSP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#2C3E50"
    ),
    dict(
        name="SW → KC + slowSP",
        events=SW_KC_slowSP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#2C3E50"
    ),
]

plot_family_figure(
    sw_specs,
    figure_title=f"SW-centered event sequences — S{sub}, night {night}",
    file_stem="nature_sw_family"
)

# 3) KC family figure
kc_specs = [
    dict(
        name="KC → RIP",
        events=KC_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.5,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#1F77B4"
    ),
    dict(
        name="KC → fastSP → RIP",
        events=KC_fastSP_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.5,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#1F77B4"
    ),
    dict(
        name="KC → slowSP → RIP",
        events=KC_slowSP_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.5,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#1F77B4"
    ),
    dict(
        name="KC → SP",
        events=KC_SP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#1F77B4"
    ),
    dict(
        name="KC → fastSP",
        events=KC_fastSP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#1F77B4"
    ),
    dict(
        name="KC → slowSP",
        events=KC_slowSP,
        raw_obj=raw,
        source_name="raw",
        ref_col="NegPeak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#1F77B4"
    ),
]

plot_family_figure(
    kc_specs,
    figure_title=f"KC-centered event sequences — S{sub}, night {night}",
    file_stem="nature_kc_family"
)

# 4) Spindle family figure
spindle_specs = [
    dict(
        name="SP → KC",
        events=SP_KC,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#7F7F7F"
    ),
    dict(
        name="SP → KC + SP",
        events=SP_KC_SP,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#7F7F7F"
    ),
    dict(
        name="fastSP → KC",
        events=fastSP_KC,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#C0392B"
    ),
    dict(
        name="fastSP → KC + fastSP",
        events=fastSP_KC_fastSP,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#C0392B"
    ),
    dict(
        name="fastSP → RIP",
        events=fastSP_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#C0392B"
    ),
    dict(
        name="slowSP → KC",
        events=slowSP_KC,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#D4A017"
    ),
    dict(
        name="slowSP → KC + slowSP",
        events=slowSP_KC_slowSP,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=16.0,
        tf_fmin=0.3, tf_fmax=25,
        tf_win=0.35,
        color="#D4A017"
    ),
    dict(
        name="slowSP → RIP",
        events=slowSP_RIP,
        raw_obj=raw,
        source_name="raw",
        ref_col="Peak",
        channel_col="Channel",
        tb=1.0, ta=3.0,
        filt_low=0.3, filt_high=120.0,
        tf_fmin=0.3, tf_fmax=125,
        tf_win=0.25,
        color="#D4A017"
    ),
]

plot_family_figure(
    spindle_specs,
    figure_title=f"Spindle-centered event sequences — S{sub}, night {night}",
    file_stem="nature_spindle_family"
)

# 5) Clean windows figure
clean_specs = [
    dict(
        name="Clean windows",
        events=CleanWin,
        raw_obj=raw,
        source_name="raw",
        ref_col="CenterTime",
        channel_col="Channel",
        tb=1.5, ta=1.5,
        filt_low=0.3, filt_high=30.0,
        tf_fmin=0.3, tf_fmax=30,
        tf_win=0.5,
        color="black"
    ),
]

plot_family_figure(
    clean_specs,
    figure_title=f"Clean event-free windows — S{sub}, night {night}",
    file_stem="nature_clean_windows"
)
