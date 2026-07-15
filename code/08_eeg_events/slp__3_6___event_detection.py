""" Sleep Oscillation Detection Pipeline

Detects slow waves, K-complexes, and sleep spindles from intracranial
macroelectrode recordings.

Strategy:
  - Slow waves: CAR-referenced signals, robust z-scored, 0.3–1.5 Hz.
  - K-complexes: bipolar signals, 0.3–4 Hz, tested in both polarities
    to identify events expressed on either contact.
  - Spindles: bipolar signals, 9–16 Hz, later separated into slow
    and fast spindles based on peak frequency.

The pipeline removes events overlapping IEDs and bad epochs, computes
event counts/rates by contact, and launches a QC viewer showing raw,
SW-band, KC-band, spindle-band signals, and the hypnogram.
"""

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')
get_ipython().magic('clear')

import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne
from yasa import sw_detect, spindles_detect
import scipy.signal as sps
from matplotlib.widgets import Button
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import matplotlib.cm as cm

sys.path.append(r"/gpfs/radev/project/damisah/mm4853/sleep_project/scripts/utilities")
import utils__config
from utils__helpers_macro import (ied_event_rejection, epoch_rejection)

os.chdir(utils__config.working_directory)
os.getcwd()

#%% Helpers
def robust_zscore_axis0_fast(data, eps=1e-12):
    """
    Fast robust z-score across channels at each time point.

    Input shape:
        data = channels x samples

    Equivalent to:
        np.apply_along_axis(robust_zscore, axis=0, arr=data)

    but much faster.
    """

    data = np.asarray(data, dtype=np.float32)

    # Median across channels for each time point
    med = np.median(data, axis=0, keepdims=True)

    # MAD across channels for each time point
    mad = np.median(np.abs(data - med), axis=0, keepdims=True)

    # Robust z-score
    rz = np.divide(
        0.6745 * (data - med),
        mad,
        out=np.zeros_like(data, dtype=np.float32),
        where=mad > eps
    )

    return rz

def extract_aligned_segment_kc(ev):
    """
    Extract KC segment from CAR signal.

    The returned segment is polarity-oriented so that both:
      - raw negative-to-positive KCs
      - raw positive-to-negative KCs

    are represented as negative-to-positive for morphology analysis.
    """

    ch = str(ev["Channel"])

    if ch not in raw_kc.ch_names:
        return None

    ch_idx = raw_kc.ch_names.index(ch)

    idx0 = int(round(float(ev["NegPeak"]) * sf))
    a = idx0 - n_before
    b = idx0 + n_after

    if a < 0 or b > data_kc.shape[1]:
        return None

    seg = data_kc[ch_idx, a:b].astype(float)

    polarity = ev.get("polarity", 1)

    try:
        polarity = float(polarity)
    except Exception:
        polarity = 1.0

    if not np.isfinite(polarity) or polarity == 0:
        polarity = 1.0

    # Orient for morphology only
    seg = polarity * seg

    # After orientation, the main KC deflection should be negative near the center.
    half_win = int(0.15 * sf)
    center_win = seg[n_before - half_win:n_before + half_win]

    if center_win.size == 0 or not np.any(np.isfinite(center_win)):
        return None

    if np.nanmin(center_win) >= 0:
        return None

    return seg

def _w(a,b): 
    ia,ib=int((a+tb)*sf),int((b+tb)*sf)
    L=n_before+n_after
    return slice(max(0,min(ia,L)), max(0,min(ib,L)))

def qc_stage_code(stage):
    if not np.isfinite(stage):
        return np.nan
    stage = int(stage)
    if stage == -1:
        return -1              # Artifact
    elif stage in (0, 4):
        return 0               # Wake + REM
    elif stage == 1:
        return 1               # N1
    elif stage == 2:
        return 2               # N2
    elif stage == 3:
        return 3               # N3
    return np.nan

def vector_to_stage_spans(hypnogram, hypno_fs, raw_duration):
    hyp = np.asarray(hypnogram, dtype=float).squeeze()
    t = np.arange(len(hyp)) / float(hypno_fs)

    keep = t <= raw_duration
    hyp = hyp[keep]
    t = t[keep]

    if len(hyp) == 0:
        return pd.DataFrame(columns=["start_sec", "end_sec", "stage_qc"])

    hyp_qc = np.array([qc_stage_code(x) for x in hyp], dtype=float)

    change_idx = np.where(np.diff(hyp_qc) != 0)[0] + 1
    starts_idx = np.r_[0, change_idx]
    ends_idx = np.r_[change_idx, len(hyp_qc)]

    rows = []
    for s_idx, e_idx in zip(starts_idx, ends_idx):
        stage_qc = hyp_qc[s_idx]
        if not np.isfinite(stage_qc):
            continue
        rows.append({
            "start_sec": s_idx / float(hypno_fs),
            "end_sec": min(raw_duration, e_idx / float(hypno_fs)),
            "stage_qc": int(stage_qc)
        })

    return pd.DataFrame(rows)

def event_intervals(df):
    """
    Return event intervals for shading.

    Priority:
      1) Use Start/End directly from the event table.
      2) Fallback to NegPeak ± DurationNeg/DurationPos only if Start/End
         are not available.
    """

    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["start", "end"])

    d = df.copy()

    if {"Start", "End"}.issubset(d.columns):
        start = pd.to_numeric(d["Start"], errors="coerce")
        end = pd.to_numeric(d["End"], errors="coerce")

    elif {"NegPeak", "DurationNeg", "DurationPos"}.issubset(d.columns):
        start = (
            pd.to_numeric(d["NegPeak"], errors="coerce") -
            pd.to_numeric(d["DurationNeg"], errors="coerce")
        )
        end = (
            pd.to_numeric(d["NegPeak"], errors="coerce") +
            pd.to_numeric(d["DurationPos"], errors="coerce")
        )

    else:
        return pd.DataFrame(columns=["start", "end"])

    out = pd.DataFrame({"start": start, "end": end})
    out = out[np.isfinite(out["start"]) & np.isfinite(out["end"])].copy()
    out = out.loc[out["end"] > out["start"]].copy()

    return out

def count_events_by_contact_car(
    raw_car,
    sw_events,
    kc_events,
    slow_sp,
    fast_sp,
    n23_minutes=None,
    legui_df=None,
    region_col="Atlas_Yemi",
    save_path=None
):
    contacts = pd.DataFrame({"Channel": raw_car.ch_names})
    contacts["Channel"] = contacts["Channel"].astype(str)

    # ------------------------------------------------------------
    # Add anatomical localization
    # ------------------------------------------------------------
    if legui_df is not None:
        loc = legui_df.copy()

        # Make sure labels are strings
        loc["elec_label"] = loc["elec_label"].astype(str)

        # Keep only useful columns if they exist
        loc_cols = ["elec_label"]

        for c in [region_col, "region_type", "status", "type"]:
            if c in loc.columns:
                loc_cols.append(c)

        loc = loc[loc_cols].drop_duplicates("elec_label")

        out = contacts.merge(
            loc,
            left_on="Channel",
            right_on="elec_label",
            how="left"
        )

        out = out.drop(columns=["elec_label"])

        # Rename region column to something clearer
        if region_col in out.columns:
            out = out.rename(columns={region_col: "Brain_region"})
        else:
            out["Brain_region"] = np.nan

    else:
        out = contacts.copy()
        out["Brain_region"] = np.nan

    # ------------------------------------------------------------
    # Event counters
    # ------------------------------------------------------------
    def count_by_channel(df, out_name):
        if df is None or len(df) == 0 or "Channel" not in df.columns:
            return pd.DataFrame(columns=["Channel", out_name])

        return (
            df.assign(Channel=lambda d: d["Channel"].astype(str))
              .groupby("Channel", as_index=False)
              .size()
              .rename(columns={"size": out_name})
        )

    out = (
        out
        .merge(count_by_channel(sw_events, "n_SW"), on="Channel", how="left")
        .merge(count_by_channel(kc_events, "n_KC"), on="Channel", how="left")
        .merge(count_by_channel(slow_sp, "n_slowSP"), on="Channel", how="left")
        .merge(count_by_channel(fast_sp, "n_fastSP"), on="Channel", how="left")
    )

    for col in ["n_SW", "n_KC", "n_slowSP", "n_fastSP"]:
        out[col] = out[col].fillna(0).astype(int)

    out["n_total"] = out[["n_SW", "n_KC", "n_slowSP", "n_fastSP"]].sum(axis=1)

    if n23_minutes is not None and np.isfinite(n23_minutes) and n23_minutes > 0:
        out["SW_per_min_N23"] = np.round(out["n_SW"] / n23_minutes, 2)
        out["KC_per_min_N23"] = np.round(out["n_KC"] / n23_minutes, 2)
        out["slowSP_per_min_N23"] = np.round(out["n_slowSP"] / n23_minutes, 2)
        out["fastSP_per_min_N23"] = np.round(out["n_fastSP"] / n23_minutes, 2)

    # Put region columns near the front
    front_cols = ["Channel", "Brain_region"]

    for c in ["region_type", "status", "type"]:
        if c in out.columns:
            front_cols.append(c)

    other_cols = [c for c in out.columns if c not in front_cols]
    out = out[front_cols + other_cols]

    out = out.sort_values(
        ["n_KC", "n_slowSP", "n_fastSP", "n_SW", "n_total"],
        ascending=False
    ).reset_index(drop=True)

    if save_path is not None:
        out.to_csv(save_path, index=False)
        print(f"[EVENT COUNTS] Saved table to: {save_path}")

    return out

def get_window_signal_uV(raw_obj, ch, t0, t1, target_fs=None):
    """
    Extract signal in µV from [t0, t1].
    No polarity inversion is applied.
    """
    if ch is None or ch not in raw_obj.ch_names:
        return None, None

    sf = float(raw_obj.info["sfreq"])

    start = max(0, int(np.floor(t0 * sf)))
    stop = min(raw_obj.n_times, int(np.ceil(t1 * sf)))

    if stop <= start:
        return None, None

    x = raw_obj.get_data(picks=[ch], start=start, stop=stop)[0] * 1e6
    t = raw_obj.times[start:stop]

    if target_fs is not None and sf > target_fs:
        decim = max(1, int(np.floor(sf / target_fs)))
        x = x[::decim]
        t = t[::decim]

    return t, x

def load_micro_spikes_all_regions(
    spike_path,
    time_col="seconds",
    unit_col="unit_id",
    region_col="unit_region",
    require_region=True
):
    """
    Load ALL micro-unit spikes for the GUI.

    Expected spike CSV:
        one row per spike

    Required columns:
        seconds, unit_id

    Region/color column:
        unit_region by default

    Output:
        DataFrame with:
            seconds
            unit_id
            unit_region
            unit_label

    Unlike the previous thalamus-only version, this function does NOT filter
    to pulvinar/thalamus. It keeps all micro units and uses unit_region for color.
    """
    spike_path = str(spike_path)

    if not os.path.exists(spike_path):
        print(f"[MICRO GUI] Spike file not found: {spike_path}")
        return pd.DataFrame(columns=[time_col, unit_col, region_col, "unit_label"])

    spk = pd.read_csv(spike_path)

    if time_col not in spk.columns or unit_col not in spk.columns:
        print(
            f"[MICRO GUI] Spike file must contain '{time_col}' and '{unit_col}'. "
            f"Found columns: {list(spk.columns)}"
        )
        return pd.DataFrame(columns=[time_col, unit_col, region_col, "unit_label"])

    spk = spk.copy()
    spk[time_col] = pd.to_numeric(spk[time_col], errors="coerce")
    spk = spk[np.isfinite(spk[time_col])].copy()
    spk[unit_col] = spk[unit_col].astype(str)

    if region_col not in spk.columns:
        fallback_region_cols = [
            "unit_region", "region", "Region", "Brain_region",
            "combined_region_label", "micro_combined_region_label"
        ]
        found = [c for c in fallback_region_cols if c in spk.columns]

        if len(found) > 0:
            region_col = found[0]
            print(f"[MICRO GUI] Using '{region_col}' as micro region/color column.")
        elif require_region:
            print(
                "[MICRO GUI] No micro region column found. "
                "Cannot color units by region."
            )
            return pd.DataFrame(columns=[time_col, unit_col, "unit_region", "unit_label"])
        else:
            spk["unit_region"] = "Unknown"
            region_col = "unit_region"

    if region_col != "unit_region":
        spk["unit_region"] = spk[region_col].astype(str)
    else:
        spk["unit_region"] = spk["unit_region"].astype(str)

    spk["unit_region"] = (
        spk["unit_region"]
        .replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})
        .fillna("Unknown")
    )

    label_table = []
    for uid, g in spk.groupby(unit_col):
        first = g.iloc[0]

        region = str(first.get("unit_region", "Unknown"))

        lat = ""
        for c in ["unit_laterality", "laterality", "hemisphere", "unit_hemisphere", "side"]:
            if c in first.index and pd.notna(first[c]):
                lat = str(first[c])
                break

        ch = ""
        for c in ["channel", "micro_channel", "Channel"]:
            if c in first.index and pd.notna(first[c]):
                ch = str(first[c])
                break

        extra = " ".join([x for x in [lat, region, ch] if x != ""]).strip()
        unit_label = f"{uid} ({extra})" if extra else str(uid)

        label_table.append({
            unit_col: str(uid),
            "unit_label": unit_label,
            "unit_region_for_sort": region
        })

    label_table = pd.DataFrame(label_table)
    spk = spk.merge(label_table, on=unit_col, how="left")

    print(
        f"[MICRO GUI] Loaded ALL micro spikes: "
        f"{len(spk)} spikes | {spk[unit_col].nunique()} units | "
        f"{spk['unit_region'].nunique()} regions"
    )

    print("[MICRO GUI] unit_region counts by unit:")
    unit_region_counts = (
        spk.drop_duplicates(unit_col)
           ["unit_region"]
           .value_counts(dropna=False)
    )
    print(unit_region_counts)

    return spk.reset_index(drop=True)

# Backward-compatible alias.
# It no longer filters to thalamus; it loads all regions for the region-colored GUI.
load_thalamic_micro_spikes = load_micro_spikes_all_regions

PUL_VIEWER_BURST_PARAMS = {
    "max_isi_start": 0.010,
    "max_isi_end": 0.012,
    "min_spikes": 3,
    "min_interval_between_bursts": 0.000,
    "min_burst_duration": 0.000,
    "pre_silence_s": 0.050,
    "allow_one_spike_in_silence": True,
}


def canonical_micro_region_for_burst(region):
    """Return compact region labels such as PUL, AMY, CLA, HPC, ACC, AINS."""
    import re

    txt = str(region).strip()
    txt_upper = txt.upper()
    tokens = re.findall(r"[A-Z0-9]+", txt_upper)

    # Pulvinar labels may appear as PUL, pulvinar, left pulvinar, etc.
    if "PUL" in tokens or "PULVINAR" in tokens or "PUL" in txt_upper or "PULVINAR" in txt_upper:
        return "PUL"

    for key in ["CLA", "ACC", "AMY", "HPC", "AINS"]:
        if key in tokens or key in txt_upper:
            return key

    return txt_upper


def detect_mi_region_specific_for_viewer(
    spk,
    max_isi_start,
    max_isi_end,
    min_spikes,
    min_interval_between_bursts=0.000,
    min_burst_duration=0.000,
):
    """
    Region-specific MaxInterval burst detection.

    Start burst:
        ISI <= max_isi_start

    Continue burst:
        next ISI <= max_isi_end

    Keep:
        n_spikes >= min_spikes
        duration >= min_burst_duration
    """
    spk = np.asarray(spk, dtype=float)
    spk = np.sort(spk[np.isfinite(spk)])

    bursts = []

    if len(spk) < int(min_spikes):
        return bursts

    isi = np.diff(spk)
    i = 0

    while i < len(isi):
        if isi[i] <= max_isi_start:
            start_idx = i
            end_idx = i + 1

            while end_idx < len(spk) - 1:
                next_isi = spk[end_idx + 1] - spk[end_idx]

                if next_isi <= max_isi_end:
                    end_idx += 1
                else:
                    break

            n_spikes = end_idx - start_idx + 1
            duration = spk[end_idx] - spk[start_idx]

            if n_spikes >= int(min_spikes) and duration >= min_burst_duration:
                bursts.append((start_idx, end_idx))

            i = end_idx + 1
        else:
            i += 1

    if len(bursts) > 1 and min_interval_between_bursts > 0:
        merged = [bursts[0]]

        for start_idx, end_idx in bursts[1:]:
            prev_start, prev_end = merged[-1]
            gap = spk[start_idx] - spk[prev_end]

            if gap < min_interval_between_bursts:
                merged[-1] = (prev_start, end_idx)
            else:
                merged.append((start_idx, end_idx))

        bursts = merged

    return bursts


def has_region_pre_burst_silence_for_viewer(
    spk,
    start_idx,
    pre_silence_s,
    allow_one_spike_in_silence=True,
):
    """
    Optional pre-burst silence rule.

    For PUL, this implements the 50 ms thalamic/pulvinar pre-silence rule.
    """
    if pre_silence_s is None:
        return True

    if start_idx == 0:
        return True

    burst_start = spk[start_idx]
    window_start = burst_start - pre_silence_s

    previous_spikes = spk[(spk >= window_start) & (spk < burst_start)]

    if allow_one_spike_in_silence:
        return len(previous_spikes) <= 1

    return len(previous_spikes) == 0


def apply_region_specific_pre_silence_filter_for_viewer(spk, bursts, params):
    """Apply pre-burst silence only when params['pre_silence_s'] is not None."""
    pre_silence_s = params.get("pre_silence_s", None)

    if pre_silence_s is None:
        return bursts

    allow_one = params.get("allow_one_spike_in_silence", True)

    return [
        (s, e)
        for s, e in bursts
        if has_region_pre_burst_silence_for_viewer(
            spk=spk,
            start_idx=s,
            pre_silence_s=pre_silence_s,
            allow_one_spike_in_silence=allow_one,
        )
    ]


def make_pulvinar_burst_table_for_viewer(
    micro_spikes,
    time_col="seconds",
    unit_col="unit_id",
    region_col="unit_region",
    target_region="PUL",
    params=None,
):
    """
    Detect bursts only in the requested micro region, default PUL/pulvinar.

    Returns one row per detected burst with start/end/center time and n_spikes.
    """
    if params is None:
        params = PUL_VIEWER_BURST_PARAMS.copy()

    if micro_spikes is None or len(micro_spikes) == 0:
        return pd.DataFrame(columns=[
            unit_col, region_col, "start_time", "end_time", "center_time",
            "duration_s", "n_spikes", "start_spike_index", "end_spike_index",
            "burst_region"
        ])

    if time_col not in micro_spikes.columns or unit_col not in micro_spikes.columns:
        return pd.DataFrame(columns=[
            unit_col, region_col, "start_time", "end_time", "center_time",
            "duration_s", "n_spikes", "start_spike_index", "end_spike_index",
            "burst_region"
        ])

    df = micro_spikes.copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df = df[np.isfinite(df[time_col])].copy()
    df[unit_col] = df[unit_col].astype(str)

    if region_col not in df.columns:
        df[region_col] = "Unknown"

    target_canon = canonical_micro_region_for_burst(target_region)
    df["_burst_region_canon"] = df[region_col].map(canonical_micro_region_for_burst)
    df = df[df["_burst_region_canon"].eq(target_canon)].copy()

    if df.empty:
        print(f"[MICRO BURST GUI] No units found for target micro region: {target_region}")
        return pd.DataFrame(columns=[
            unit_col, region_col, "start_time", "end_time", "center_time",
            "duration_s", "n_spikes", "start_spike_index", "end_spike_index",
            "burst_region"
        ])

    rows = []

    for uid, g in df.groupby(unit_col):
        g = g.sort_values(time_col).reset_index(drop=True)
        spk = g[time_col].to_numpy(dtype=float)

        if len(spk) < int(params["min_spikes"]):
            continue

        bursts = detect_mi_region_specific_for_viewer(
            spk=spk,
            max_isi_start=float(params["max_isi_start"]),
            max_isi_end=float(params["max_isi_end"]),
            min_spikes=int(params["min_spikes"]),
            min_interval_between_bursts=float(params.get("min_interval_between_bursts", 0.0)),
            min_burst_duration=float(params.get("min_burst_duration", 0.0)),
        )

        bursts = apply_region_specific_pre_silence_filter_for_viewer(
            spk=spk,
            bursts=bursts,
            params=params,
        )

        unit_region = str(g[region_col].iloc[0]) if region_col in g.columns else target_canon

        for burst_id, (start_idx, end_idx) in enumerate(bursts, start=1):
            burst_spikes = spk[start_idx:end_idx + 1]
            rows.append({
                unit_col: str(uid),
                region_col: unit_region,
                "burst_id": int(burst_id),
                "start_time": float(burst_spikes[0]),
                "end_time": float(burst_spikes[-1]),
                "center_time": float((burst_spikes[0] + burst_spikes[-1]) / 2.0),
                "duration_s": float(burst_spikes[-1] - burst_spikes[0]),
                "n_spikes": int(len(burst_spikes)),
                "start_spike_index": int(start_idx),
                "end_spike_index": int(end_idx),
                "burst_region": target_canon,
                "burst_param_max_isi_start_s": float(params["max_isi_start"]),
                "burst_param_max_isi_end_s": float(params["max_isi_end"]),
                "burst_param_min_spikes": int(params["min_spikes"]),
                "burst_param_pre_silence_s": params.get("pre_silence_s", None),
            })

    out = pd.DataFrame(rows)

    if out.empty:
        print(f"[MICRO BURST GUI] Found 0 {target_canon} bursts.")
    else:
        print(
            f"[MICRO BURST GUI] Found {len(out)} {target_canon} bursts "
            f"across {out[unit_col].nunique()} units."
        )

    return out


class SleepEventViewer:
    def __init__(
        self,
        raw_car,
        sw_events,
        kc_events,
        slow_sp,
        fast_sp,
        hypnogram,
        hypno_fs,
        raw_sw=None,
        raw_kc=None,
        raw_sp=None,
        raw_scalp=None,
        scalp_channel="C4",
        contacts=None,
        micro_spikes=None,
        micro_time_col="seconds",
        micro_unit_col="unit_id",
        micro_marker_size=10,
        micro_region_col="unit_region",
        micro_color_by_region=True,
        micro_rate_bin=0.05,
        show_micro_rate=False,
        show_micro_bursts=True,
        micro_burst_region="PUL",
        micro_burst_params=None,
        micro_burst_color="red",
        micro_burst_lw=3.0,
        mode="multi",
        win=7,
        step=5,
        target_fs=None,
        font_size=12,
        x_major=0.5,
        x_minor=0.1,
        y_major=50,
        grid_alpha=0.25,
        fixed_ylim=True,
        raw_ylim_prc=(1, 99),
        filt_ylim_prc=99.5,
        sw_color=(0.45, 0.45, 0.45, 0.25),
        kc_color=(0.12, 0.47, 0.71, 0.25),
        slow_sp_color=(1.0, 0.85, 0.10, 0.25),
        fast_sp_color=(0.82, 0.10, 0.10, 0.25)
    ):

        # ------------------------------------------------------------
        # Inputs
        # ------------------------------------------------------------
        self.raw_car = raw_car
        self.raw_sw = raw_sw
        self.raw_kc = raw_kc
        self.raw_sp = raw_sp

        # Optional scalp EEG panel shown above the macro rows.
        # Example: raw_scalp from the original FIF after pick_types(eeg=True),
        # scalp_channel="C4". This is display-only and does not affect detection.
        self.raw_scalp = raw_scalp
        self.scalp_channel_requested = None if scalp_channel is None else str(scalp_channel)
        self.scalp_channel = self._resolve_scalp_channel(
            raw_scalp=self.raw_scalp,
            scalp_channel=self.scalp_channel_requested,
        )
        self.show_scalp = self.raw_scalp is not None and self.scalp_channel is not None

        self.sw_events = sw_events.copy() if sw_events is not None else pd.DataFrame()
        self.kc_events = kc_events.copy() if kc_events is not None else pd.DataFrame()
        self.slow_sp = slow_sp.copy() if slow_sp is not None else pd.DataFrame()
        self.fast_sp = fast_sp.copy() if fast_sp is not None else pd.DataFrame()

        self.hypnogram = np.asarray(hypnogram).squeeze()
        self.hypno_fs = float(hypno_fs)

        self.sf = float(raw_car.info["sfreq"])
        self.raw_duration = float(raw_car.times[-1])

        # ------------------------------------------------------------
        # Thalamic micro-unit spikes for GUI raster
        # ------------------------------------------------------------
        self.micro_time_col = str(micro_time_col)
        self.micro_unit_col = str(micro_unit_col)
        self.micro_marker_size = float(micro_marker_size)
        self.micro_region_col = str(micro_region_col)
        self.micro_color_by_region = bool(micro_color_by_region)
        self.micro_rate_bin = float(micro_rate_bin)
        self.show_micro_rate = bool(show_micro_rate)

        # Micro-panel event shading/peak lines are intentionally NOT drawn.
        # The micro panel now highlights PUL/pulvinar bursts only.
        self.show_micro_bursts = bool(show_micro_bursts)
        self.micro_burst_region = str(micro_burst_region)
        self.micro_burst_params = (
            PUL_VIEWER_BURST_PARAMS.copy()
            if micro_burst_params is None
            else dict(micro_burst_params)
        )
        self.micro_burst_color = micro_burst_color
        self.micro_burst_lw = float(micro_burst_lw)
        self.show_micro = True

        self.micro_spikes = self._prepare_micro_spikes(micro_spikes)
        self.micro_unit_table = self._build_micro_unit_table()
        self.micro_units = (
            self.micro_unit_table[self.micro_unit_col].astype(str).tolist()
            if not self.micro_unit_table.empty else []
        )

        self.micro_unit_labels = {}
        self.micro_unit_regions = {}
        self.micro_region_colors = {}

        if not self.micro_unit_table.empty:
            self.micro_unit_labels = (
                self.micro_unit_table
                .set_index(self.micro_unit_col)["unit_label"]
                .astype(str)
                .to_dict()
            )

            self.micro_unit_regions = (
                self.micro_unit_table
                .set_index(self.micro_unit_col)[self.micro_region_col]
                .astype(str)
                .to_dict()
            )

            self.micro_region_colors = self._build_micro_region_colors()
            print("[MICRO GUI] Region color map:")
            for _reg, _col in self.micro_region_colors.items():
                print(f"  {_reg}: {_col}")

        self.micro_bursts = make_pulvinar_burst_table_for_viewer(
            micro_spikes=self.micro_spikes,
            time_col=self.micro_time_col,
            unit_col=self.micro_unit_col,
            region_col=self.micro_region_col,
            target_region=self.micro_burst_region,
            params=self.micro_burst_params,
        )

        self.mode = str(mode).lower()
        if self.mode not in ("raw", "multi"):
            raise ValueError("mode must be 'raw' or 'multi'.")

        if self.mode == "multi":
            if self.raw_sw is None or self.raw_kc is None or self.raw_sp is None:
                raise ValueError(
                    "mode='multi' requires raw_sw, raw_kc, and raw_sp."
                )

        self.win = float(win)
        self.step = float(step)
        self.target_fs = target_fs
        self.font_size = int(font_size)

        self.x_major = float(x_major)
        self.x_minor = float(x_minor)
        self.y_major = float(y_major)
        self.grid_alpha = float(grid_alpha)

        self.fixed_ylim = bool(fixed_ylim)
        self.raw_ylim_prc = raw_ylim_prc
        self.filt_ylim_prc = float(filt_ylim_prc)

        self.sw_color = sw_color
        self.kc_color = kc_color
        self.slow_sp_color = slow_sp_color
        self.fast_sp_color = fast_sp_color

        self.show_events = True
        self.show_peak_lines = True

        # ------------------------------------------------------------
        # Contact list
        # ------------------------------------------------------------
        if contacts is None:
            contacts = self._build_priority_contacts()

        self.contacts = [str(c) for c in contacts if str(c) in self.raw_car.ch_names]

        if len(self.contacts) == 0:
            raise ValueError("No valid contacts found in raw_car.")

        self.contact_idx = 0
        self.t0 = 0.0

        # ------------------------------------------------------------
        # Hypnogram spans
        # ------------------------------------------------------------
        self.stage_spans = vector_to_stage_spans(
            hypnogram=self.hypnogram,
            hypno_fs=self.hypno_fs,
            raw_duration=self.raw_duration
        )

        self.stage_colors = {
            -1: "#FADBD8",  # Artifact
             0: "#D6EAF8",  # Wake/REM
             1: "#FCF3CF",  # N1
             2: "#FAD7A0",  # N2
             3: "#F8C471",  # N3
        }

        # ------------------------------------------------------------
        # Fixed y-limits across full recording
        # ------------------------------------------------------------
        self.ylim_cache = {}

        if self.show_scalp:
            self.ylim_cache["scalp"] = self._compute_ylim_cache(
                raw_obj=self.raw_scalp,
                mode="raw")

        self.ylim_cache["raw"] = self._compute_ylim_cache(
            raw_obj=self.raw_car,
            mode="raw")
        # Force raw CAR panel
        for ch in self.ylim_cache["raw"]:
            self.ylim_cache["raw"][ch] = (-350, 350)

        if self.mode == "multi":
            self.ylim_cache["sw"] = self._compute_ylim_cache(
                raw_obj=self.raw_sw,
                mode="filtered")        
            # Force SW CAR panel
            for ch in self.ylim_cache["sw"]:
                self.ylim_cache["sw"][ch] = (-150, 150)
        
            self.ylim_cache["kc"] = self._compute_ylim_cache(
                raw_obj=self.raw_kc,
                mode="filtered")        
            # Force KC CAR panel
            for ch in self.ylim_cache["kc"]:
                self.ylim_cache["kc"][ch] = (-500, 500)
        
            self.ylim_cache["sp"] = self._compute_ylim_cache(
                raw_obj=self.raw_sp,
                mode="filtered")        
            # Force SP CAR panel
            for ch in self.ylim_cache["sp"]:
                self.ylim_cache["sp"][ch] = (-100, 100)

        # ------------------------------------------------------------
        # Figure
        # ------------------------------------------------------------
        self._create_figure()

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw()

    def _resolve_scalp_channel(self, raw_scalp, scalp_channel):
        """Return the scalp EEG channel to display, with tolerant matching.

        Matching priority:
          1) exact channel name, e.g. "C4";
          2) case-insensitive exact match;
          3) common EEG labels with suffix/prefix, e.g. "EEG C4", "C4-REF".
        """
        if raw_scalp is None or scalp_channel is None:
            return None

        requested = str(scalp_channel).strip()
        if requested == "":
            return None

        ch_names = [str(ch) for ch in raw_scalp.ch_names]

        if requested in ch_names:
            return requested

        req_low = requested.lower()
        for ch in ch_names:
            if ch.lower() == req_low:
                print(f"[SCALP GUI] Using scalp channel '{ch}' for requested '{requested}'.")
                return ch

        # Tolerant match for labels such as 'EEG C4', 'C4-REF', 'C4-Pz'.
        import re
        pat = re.compile(rf"(^|[^A-Za-z0-9]){re.escape(requested)}([^A-Za-z0-9]|$)", re.IGNORECASE)
        for ch in ch_names:
            if pat.search(ch):
                print(f"[SCALP GUI] Using scalp channel '{ch}' for requested '{requested}'.")
                return ch

        print(
            f"[SCALP GUI] Requested scalp channel '{requested}' was not found. "
            f"Available EEG channels: {ch_names}"
        )
        return None

    def _create_figure(self):
        """
        Create a compact GUI layout.

        Main changes:
          - navigation buttons are in a narrow left column,
          - SW buttons sit beside the SW panel,
          - KC buttons sit beside the KC panel,
          - SP buttons sit beside the SP panel,
          - stage buttons sit beside the hypnogram,
          - the micro raster gets extra vertical space,
          - no large empty bottom strip is reserved for buttons.
        """

        def _blank_side_cell(gs_cell, text=None):
            ax = self.fig.add_subplot(gs_cell)
            ax.set_axis_off()

            if text is not None:
                ax.text(
                    0.5,
                    0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=max(7, self.font_size - 4),
                    color="0.25",
                    rotation=90,
                    transform=ax.transAxes
                )

            return ax

        def _add_vertical_buttons(gs_cell, button_defs):
            sub = gs_cell.subgridspec(
                len(button_defs),
                1,
                hspace=0.12
            )

            for i, (label, callback) in enumerate(button_defs):
                ax_btn = self.fig.add_subplot(sub[i, 0])
                btn = Button(ax_btn, label)
                btn.label.set_fontsize(max(7, self.font_size - 4))
                btn.on_clicked(callback)
                self.buttons.append(btn)

        self.buttons = []

        if self.mode == "raw":
            self.fig = plt.figure(figsize=(18, 11.5), constrained_layout=False)

            gs = self.fig.add_gridspec(
                4,
                2,
                width_ratios=[0.55, 12.0],
                height_ratios=[2.4, 3.5, 4.5, 1.1],
                left=0.035,
                right=0.965,
                bottom=0.035,
                top=0.955,
                wspace=0.045,
                hspace=0.12
            )

            _blank_side_cell(gs[0, 0], "Scalp")
            _blank_side_cell(gs[1, 0], "Macro")
            _blank_side_cell(gs[2, 0], "Micro")
            _add_vertical_buttons(
                gs[3, 0],
                [
                    ("< Stage", lambda event: self._jump_stage(direction=-1)),
                    ("Stage >", lambda event: self._jump_stage(direction=+1)),
                ]
            )

            self.ax_scalp = self.fig.add_subplot(gs[0, 1])
            self.ax_raw = self.fig.add_subplot(gs[1, 1], sharex=self.ax_scalp)
            self.ax_micro = self.fig.add_subplot(gs[2, 1], sharex=self.ax_scalp)
            self.ax_hyp = self.fig.add_subplot(gs[3, 1], sharex=self.ax_scalp)

            self.axes = [self.ax_scalp, self.ax_raw, self.ax_micro, self.ax_hyp]
            self.ax_sw = None
            self.ax_kc = None
            self.ax_sp = None

        else:
            self.fig = plt.figure(figsize=(19, 15.5), constrained_layout=False)

            # Micro panel is deliberately taller than the signal panels.
            # The scalp EEG panel is added above all existing rows and is
            # display-only, useful for checking movement/artifact in scalp EEG.
            gs = self.fig.add_gridspec(
                7,
                2,
                width_ratios=[0.55, 12.0],
                height_ratios=[2.1, 2.4, 2.4, 2.4, 2.4, 4.6, 1.15],
                left=0.035,
                right=0.965,
                bottom=0.035,
                top=0.955,
                wspace=0.045,
                hspace=0.10
            )

            _blank_side_cell(gs[0, 0], "Scalp")
            _blank_side_cell(gs[1, 0], "Raw")
            _add_vertical_buttons(
                gs[2, 0],
                [
                    ("< SW", lambda event: self._jump_event_type("SW", direction=-1)),
                    ("SW >", lambda event: self._jump_event_type("SW", direction=+1)),
                ]
            )
            _add_vertical_buttons(
                gs[3, 0],
                [
                    ("< KC", lambda event: self._jump_event_type("KC", direction=-1)),
                    ("KC >", lambda event: self._jump_event_type("KC", direction=+1)),
                ]
            )
            _add_vertical_buttons(
                gs[4, 0],
                [
                    ("< SP", lambda event: self._jump_event_type("SP", direction=-1)),
                    ("SP >", lambda event: self._jump_event_type("SP", direction=+1)),
                ]
            )
            _blank_side_cell(gs[5, 0], "Micro")
            _add_vertical_buttons(
                gs[6, 0],
                [
                    ("< Stage", lambda event: self._jump_stage(direction=-1)),
                    ("Stage >", lambda event: self._jump_stage(direction=+1)),
                ]
            )

            self.ax_scalp = self.fig.add_subplot(gs[0, 1])
            self.ax_raw = self.fig.add_subplot(gs[1, 1], sharex=self.ax_scalp)
            self.ax_sw = self.fig.add_subplot(gs[2, 1], sharex=self.ax_scalp)
            self.ax_kc = self.fig.add_subplot(gs[3, 1], sharex=self.ax_scalp)
            self.ax_sp = self.fig.add_subplot(gs[4, 1], sharex=self.ax_scalp)
            self.ax_micro = self.fig.add_subplot(gs[5, 1], sharex=self.ax_scalp)
            self.ax_hyp = self.fig.add_subplot(gs[6, 1], sharex=self.ax_scalp)

            self.axes = [
                self.ax_scalp,
                self.ax_raw,
                self.ax_sw,
                self.ax_kc,
                self.ax_sp,
                self.ax_micro,
                self.ax_hyp
            ]

        self._try_maximize_window()

    def _try_maximize_window(self):
        """
        Try to open the matplotlib window maximized.

        This is backend-dependent:
          - TkAgg on Windows usually supports window.state("zoomed")
          - Qt backends usually support showMaximized()
        If unsupported, the large figure size still gives a near-full-screen GUI.
        """
        try:
            manager = plt.get_current_fig_manager()
        except Exception:
            return

        # TkAgg / Windows
        try:
            manager.window.state("zoomed")
            return
        except Exception:
            pass

        # Qt backends
        try:
            manager.window.showMaximized()
            return
        except Exception:
            pass

        # Some backends expose resize instead.
        try:
            manager.resize(*manager.window.maxsize())
            return
        except Exception:
            pass

    def _compute_ylim_cache(self, raw_obj, mode="raw"):
        out = {}

        if raw_obj is None:
            return out

        data = raw_obj.get_data() * 1e6

        for ch_idx, ch in enumerate(raw_obj.ch_names):
            x = data[ch_idx].astype(float)
            x = x[np.isfinite(x)]

            if x.size == 0:
                continue

            if mode == "raw":
                lo, hi = np.nanpercentile(x, self.raw_ylim_prc)

                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    pad = max(5, 0.20 * (hi - lo))
                    out[ch] = (lo - pad, hi + pad)

            else:
                lim = np.nanpercentile(np.abs(x), self.filt_ylim_prc)

                if np.isfinite(lim) and lim > 0:
                    lim = lim * 1.25
                    lim = max(5, lim)
                    out[ch] = (-lim, lim)

        return out

    def _prepare_micro_spikes(self, micro_spikes):
        if micro_spikes is None:
            return pd.DataFrame(columns=[self.micro_time_col, self.micro_unit_col, "unit_label"])

        df = micro_spikes.copy()

        if df.empty:
            return pd.DataFrame(columns=[self.micro_time_col, self.micro_unit_col, "unit_label"])

        if self.micro_time_col not in df.columns or self.micro_unit_col not in df.columns:
            print(
                f"[MICRO GUI] micro_spikes must contain "
                f"'{self.micro_time_col}' and '{self.micro_unit_col}'."
            )
            return pd.DataFrame(columns=[self.micro_time_col, self.micro_unit_col, "unit_label"])

        df[self.micro_time_col] = pd.to_numeric(df[self.micro_time_col], errors="coerce")
        df = df[np.isfinite(df[self.micro_time_col])].copy()
        df[self.micro_unit_col] = df[self.micro_unit_col].astype(str)

        return df.sort_values([self.micro_unit_col, self.micro_time_col]).reset_index(drop=True)


    def _build_micro_unit_table(self):
        """
        One row per unit, sorted/grouped by unit_region.

        This makes the raster easier to read: units from the same region are
        adjacent and have the same color.
        """
        if self.micro_spikes is None or self.micro_spikes.empty:
            return pd.DataFrame(columns=[self.micro_unit_col, self.micro_region_col, "unit_label"])

        df = self.micro_spikes.copy()

        if self.micro_region_col not in df.columns:
            df[self.micro_region_col] = "Unknown"

        df[self.micro_region_col] = (
            df[self.micro_region_col]
            .astype(str)
            .replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})
            .fillna("Unknown")
        )

        if "unit_label" not in df.columns:
            df["unit_label"] = (
                df[self.micro_unit_col].astype(str)
                + " ("
                + df[self.micro_region_col].astype(str)
                + ")"
            )

        unit_table = (
            df[[self.micro_unit_col, self.micro_region_col, "unit_label"]]
            .drop_duplicates(self.micro_unit_col)
            .copy()
        )

        unit_table[self.micro_unit_col] = unit_table[self.micro_unit_col].astype(str)
        unit_table[self.micro_region_col] = unit_table[self.micro_region_col].astype(str)

        unit_table = unit_table.sort_values(
            [self.micro_region_col, self.micro_unit_col],
            ascending=[True, True]
        ).reset_index(drop=True)

        return unit_table

    def _build_micro_region_colors(self):
        """
        Assign one stable color per unit_region.

        Preferred colors follow the R palette:

            CLA  = #5C92C0
            ACC  = #80BA55
            AMY  = #E69978
            PUL  = #802f8c
            HPC  = #8C8C8C
            aINS = #CC79A7

        Matching is tolerant to labels such as:
            "PUL", "Left PUL", "right pul", "aINS", "L aINS"

        Regions not listed above fall back to tab20.
        """
        if self.micro_unit_table is None or self.micro_unit_table.empty:
            return {}

        import re
        import matplotlib.colors as mcolors

        preferred = {
            "CLA": "#5C92C0",
            "ACC": "#80BA55",
            "AMY": "#E69978",
            "PUL": "#802f8c",
            "HPC": "#8C8C8C",
            "AINS": "#CC79A7",
        }

        def _canonical_region(region):
            txt = str(region).strip()
            txt_upper = txt.upper()

            # Split into alphanumeric tokens, so "Left PUL" maps to PUL.
            tokens = re.findall(r"[A-Z0-9]+", txt_upper)

            # Important: aINS becomes AINS after uppercasing.
            for key in ["CLA", "ACC", "AMY", "PUL", "HPC", "AINS"]:
                if key in tokens or key == txt_upper:
                    return key

            # Additional fallback for strings without clean token separation.
            for key in ["CLA", "ACC", "AMY", "PUL", "HPC", "AINS"]:
                if key in txt_upper:
                    return key

            return txt_upper

        regions = sorted(self.micro_unit_table[self.micro_region_col].astype(str).unique())

        cmap = plt.get_cmap("tab20")
        colors = {}
        fallback_i = 0

        for reg in regions:
            canon = _canonical_region(reg)

            if canon in preferred:
                colors[reg] = preferred[canon]
            else:
                colors[reg] = mcolors.to_hex(cmap(fallback_i % cmap.N))
                fallback_i += 1

        return colors

    def _draw_micro_bursts(self, unit_to_y, t1):
        """
        Highlight detected PUL/pulvinar bursts in the micro raster.

        This replaces the old micro-panel event shading. Each burst is shown as:
            - a thick red horizontal segment from burst start to burst end
            - red circles on the spikes belonging to that burst
        """
        if not self.show_micro_bursts:
            return

        if self.micro_bursts is None or self.micro_bursts.empty:
            return

        b = self.micro_bursts.copy()
        b = b[
            (pd.to_numeric(b["end_time"], errors="coerce") >= self.t0) &
            (pd.to_numeric(b["start_time"], errors="coerce") <= t1)
        ].copy()

        if b.empty:
            return

        for _, row in b.iterrows():
            uid = str(row[self.micro_unit_col])
            y = unit_to_y.get(uid, np.nan)

            if not np.isfinite(y):
                continue

            x0 = max(float(row["start_time"]), self.t0)
            x1 = min(float(row["end_time"]), t1)

            if x1 <= x0:
                continue

            self.ax_micro.hlines(
                y=y,
                xmin=x0,
                xmax=x1,
                color=self.micro_burst_color,
                linewidth=self.micro_burst_lw,
                alpha=0.95,
                zorder=45,
            )

            # Overlay the actual spikes belonging to the burst.
            spk_b = self.micro_spikes[
                (self.micro_spikes[self.micro_unit_col].astype(str).eq(uid)) &
                (pd.to_numeric(self.micro_spikes[self.micro_time_col], errors="coerce") >= float(row["start_time"])) &
                (pd.to_numeric(self.micro_spikes[self.micro_time_col], errors="coerce") <= float(row["end_time"]))
            ].copy()

            if not spk_b.empty:
                xs = pd.to_numeric(spk_b[self.micro_time_col], errors="coerce").to_numpy(float)
                xs = xs[np.isfinite(xs)]

                if xs.size > 0:
                    self.ax_micro.scatter(
                        xs,
                        np.full(xs.shape, y, dtype=float),
                        marker="o",
                        s=max(self.micro_marker_size * 2.0, 18),
                        c=self.micro_burst_color,
                        edgecolors="none",
                        alpha=0.98,
                        zorder=50,
                    )

        self.ax_micro.text(
            0.99,
            0.94,
            f"{self.micro_burst_region} bursts",
            transform=self.ax_micro.transAxes,
            ha="right",
            va="top",
            fontsize=max(6, self.font_size - 3),
            color=self.micro_burst_color,
            fontweight="bold",
        )

    def _draw_micro_spikes(self):
        self.ax_micro.clear()

        t1 = min(self.raw_duration, self.t0 + self.win)

        if not self.show_micro:
            self.ax_micro.text(
                0.5, 0.5,
                "Micro spikes hidden (press M to toggle)",
                ha="center",
                va="center",
                transform=self.ax_micro.transAxes,
                fontsize=self.font_size
            )
            self.ax_micro.set_ylabel("Micro", fontsize=self.font_size)
            self.ax_micro.set_xlim(self.t0, t1)
            return

        if self.micro_spikes is None or self.micro_spikes.empty or len(self.micro_units) == 0:
            self.ax_micro.text(
                0.5, 0.5,
                "No micro spikes loaded",
                ha="center",
                va="center",
                transform=self.ax_micro.transAxes,
                fontsize=self.font_size
            )
            self.ax_micro.set_ylabel("Micro", fontsize=self.font_size)
            self.ax_micro.set_xlim(self.t0, t1)
            return

        df = self.micro_spikes
        t = pd.to_numeric(df[self.micro_time_col], errors="coerce").to_numpy(float)
        keep = np.isfinite(t) & (t >= self.t0) & (t <= t1)

        dfw = df.loc[keep].copy()

        unit_to_y = {
            uid: i + 1
            for i, uid in enumerate(self.micro_units)
        }

        if not dfw.empty:
            x = pd.to_numeric(dfw[self.micro_time_col], errors="coerce").to_numpy(float)
            y = dfw[self.micro_unit_col].astype(str).map(unit_to_y).to_numpy(float)

            if self.micro_color_by_region:
                regs = dfw[self.micro_unit_col].astype(str).map(self.micro_unit_regions).fillna("Unknown")
                colors = regs.map(self.micro_region_colors).fillna("0.25").to_numpy()
            else:
                colors = "tab:blue"

            self.ax_micro.scatter(
                x,
                y,
                marker="s",
                s=self.micro_marker_size,
                c=colors,
                edgecolors="none",
                alpha=0.95,
                zorder=20
            )

        self._draw_micro_bursts(unit_to_y=unit_to_y, t1=t1)

        n_units = len(self.micro_units)
        self.ax_micro.set_ylim(0.5, n_units + 1.25)
        self.ax_micro.set_ylabel("Micro\nunits", fontsize=self.font_size)
        self.ax_micro.tick_params(axis="both", labelsize=self.font_size)
        self.ax_micro.set_xlim(self.t0, t1)

        # Label units only when it remains readable.
        if n_units <= 18:
            self.ax_micro.set_yticks(np.arange(1, n_units + 1))
            self.ax_micro.set_yticklabels(
                [self.micro_unit_labels.get(uid, uid) for uid in self.micro_units],
                fontsize=max(6, self.font_size - 3)
            )
        else:
            self.ax_micro.set_yticks([])
            self.ax_micro.text(
                0.01, 0.90,
                f"{n_units} micro units | {len(self.micro_region_colors)} regions",
                transform=self.ax_micro.transAxes,
                fontsize=self.font_size - 1,
                ha="left",
                va="top",
                color="0.15"
            )

        # Optional population firing-rate trace, scaled to the top of the raster panel.
        if self.show_micro_rate and n_units > 0:
            all_spk = pd.to_numeric(dfw[self.micro_time_col], errors="coerce").to_numpy(float)

            if all_spk.size > 0:
                bins = np.arange(self.t0, t1 + self.micro_rate_bin, self.micro_rate_bin)

                if len(bins) > 2:
                    counts, edges = np.histogram(all_spk, bins=bins)
                    centers = edges[:-1] + np.diff(edges) / 2.0

                    # Population rate in spikes/s/unit.
                    pop_rate = counts / self.micro_rate_bin / max(n_units, 1)

                    if np.nanmax(pop_rate) > 0:
                        scaled = (
                            (pop_rate / np.nanmax(pop_rate)) * 0.22 * n_units
                            + n_units + 0.65
                        )

                        self.ax_micro.plot(
                            centers,
                            scaled,
                            color="black",
                            linewidth=1.0,
                            alpha=0.9,
                            zorder=25
                        )

                        self.ax_micro.text(
                            0.99, 0.94,
                            "scaled pop. FR",
                            transform=self.ax_micro.transAxes,
                            ha="right",
                            va="top",
                            fontsize=max(6, self.font_size - 3),
                            color="black"
                        )

        # Region color legend + burst legend inside the micro panel.
        handles = []

        if self.show_micro_bursts:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=self.micro_burst_color,
                    linewidth=self.micro_burst_lw,
                    label=f"{self.micro_burst_region} burst"
                )
            )

        if self.micro_color_by_region and len(self.micro_region_colors) > 0:
            legend_regions = list(self.micro_region_colors.keys())

            # Keep legend readable if many regions exist.
            max_legend = 8
            shown_regions = legend_regions[:max_legend]

            handles.extend([
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="None",
                    markersize=5,
                    markerfacecolor=self.micro_region_colors[reg],
                    markeredgecolor="none",
                    label=reg
                )
                for reg in shown_regions
            ])

            if len(legend_regions) > max_legend:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="s",
                        linestyle="None",
                        markersize=5,
                        markerfacecolor="0.5",
                        markeredgecolor="none",
                        label=f"+{len(legend_regions) - max_legend} regions"
                    )
                )

        if len(handles) > 0:
            self.ax_micro.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(1.005, 1.0),
                fontsize=max(6, self.font_size - 4),
                frameon=False,
                borderaxespad=0
            )

    def _build_priority_contacts(self):
        """
        Rank contacts for inspection.

        Priority:
          1) more KCs
          2) more spindles
          3) more SWs
        """

        contacts = pd.DataFrame({
            "Channel": self.raw_car.ch_names,
            "n_SW": 0,
            "n_KC": 0,
            "n_SP": 0
        })

        def count_channel(df, colname):
            if df is None or len(df) == 0 or "Channel" not in df.columns:
                return pd.DataFrame(columns=["Channel", colname])

            return (
                df.assign(Channel=lambda d: d["Channel"].astype(str))
                  .groupby("Channel", as_index=False)
                  .size()
                  .rename(columns={"size": colname})
            )

        sp_all = []

        if self.slow_sp is not None and len(self.slow_sp) > 0:
            sp_all.append(self.slow_sp)

        if self.fast_sp is not None and len(self.fast_sp) > 0:
            sp_all.append(self.fast_sp)

        sp_df = pd.concat(sp_all, ignore_index=True) if len(sp_all) > 0 else pd.DataFrame()

        contacts = (
            contacts
            .drop(columns=["n_SW", "n_KC", "n_SP"])
            .merge(count_channel(self.sw_events, "n_SW"), on="Channel", how="left")
            .merge(count_channel(self.kc_events, "n_KC"), on="Channel", how="left")
            .merge(count_channel(sp_df, "n_SP"), on="Channel", how="left")
        )

        for c in ["n_SW", "n_KC", "n_SP"]:
            contacts[c] = contacts[c].fillna(0).astype(int)

        contacts["score"] = (
            1000 * contacts["n_KC"] +
            10 * contacts["n_SP"] +
            contacts["n_SW"]
        )

        contacts = contacts.sort_values(
            ["score", "n_KC", "n_SP", "n_SW", "Channel"],
            ascending=[False, False, False, False, True]
        ).reset_index(drop=True)

        self.contact_priority_table = contacts.copy()

        return contacts["Channel"].tolist()

    def _current_contact(self):
        return self.contacts[self.contact_idx]

    def _filter_events_for_contact(self, df, contact):
        if df is None or len(df) == 0 or "Channel" not in df.columns:
            return pd.DataFrame()

        return df.loc[
            df["Channel"].astype(str) == str(contact)
        ].copy()

    def _spindle_cmap_norm(self, fmin=9.0, fmax=16.0):
        """
        Continuous spindle-frequency colormap.
    
        9 Hz  = yellow
        16 Hz = red
        """
    
        import matplotlib.colors as mcolors
    
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "spindle_yellow_to_red",
            [
                (1.0, 1.0, 0.0),  # yellow, 9 Hz
                (1.0, 0.0, 0.0)   # red, 16 Hz
            ]
        )
    
        norm = mcolors.Normalize(
            vmin=fmin,
            vmax=fmax
        )
    
        return cmap, norm

    def _event_times_by_type(self, event_type):
        contact = self._current_contact()
    
        if event_type == "SW":
            df = self._filter_events_for_contact(self.sw_events, contact)
            time_col = "NegPeak"
    
        elif event_type == "KC":
            df = self._filter_events_for_contact(self.kc_events, contact)
            time_col = "NegPeak"
    
        elif event_type == "SP":
            slow_df = self._filter_events_for_contact(self.slow_sp, contact)
            fast_df = self._filter_events_for_contact(self.fast_sp, contact)
    
            df = pd.concat(
                [slow_df, fast_df],
                ignore_index=True
            )
    
            time_col = "Peak"
    
        else:
            return np.array([], dtype=float)
    
        if df.empty or time_col not in df.columns:
            return np.array([], dtype=float)
    
        times = pd.to_numeric(df[time_col], errors="coerce").to_numpy(float)
        times = times[np.isfinite(times)]
    
        return np.sort(times)

    def _jump_event_type(self, event_type, direction=1):
        times = self._event_times_by_type(event_type)

        if times.size == 0:
            print(f"[Viewer] No {event_type} events for current contact.")
            return

        current_center = self.t0 + self.win / 2.0

        if direction > 0:
            candidates = times[times > current_center + 0.05]
            target_time = candidates[0] if candidates.size > 0 else times[-1]
        else:
            candidates = times[times < current_center - 0.05]
            target_time = candidates[-1] if candidates.size > 0 else times[0]

        self.t0 = float(
            np.clip(
                target_time - self.win / 2.0,
                0.0,
                max(0.0, self.raw_duration - self.win)
            )
        )

        self._draw()

    def _jump_stage(self, direction=1):
        if self.stage_spans is None or len(self.stage_spans) == 0:
            return

        starts = self.stage_spans["start_sec"].to_numpy(float)
        starts = starts[np.isfinite(starts)]
        starts = np.sort(starts)

        if starts.size == 0:
            return

        current_center = self.t0 + self.win / 2.0

        if direction > 0:
            candidates = starts[starts > current_center + 0.5]
            target_time = candidates[0] if candidates.size > 0 else starts[-1]
        else:
            candidates = starts[starts < current_center - 0.5]
            target_time = candidates[-1] if candidates.size > 0 else starts[0]

        self.t0 = float(
            np.clip(
                target_time,
                0.0,
                max(0.0, self.raw_duration - self.win)
            )
        )

        self._draw()

    def _on_key(self, event):
        key = event.key

        if key == "right":
            self.t0 = min(
                max(0.0, self.raw_duration - self.win),
                self.t0 + self.step
            )
            self._draw()

        elif key == "left":
            self.t0 = max(0.0, self.t0 - self.step)
            self._draw()

        elif key == "up":
            self.contact_idx = (self.contact_idx - 1) % len(self.contacts)
            self._draw()

        elif key == "down":
            self.contact_idx = (self.contact_idx + 1) % len(self.contacts)
            self._draw()

        elif key in ("+", "="):
            center = self.t0 + self.win / 2.0
            self.win = max(1.0, self.win / 1.25)
            self.t0 = float(
                np.clip(
                    center - self.win / 2.0,
                    0.0,
                    max(0.0, self.raw_duration - self.win)
                )
            )
            self._draw()

        elif key in ("-", "_"):
            center = self.t0 + self.win / 2.0
            self.win = min(self.raw_duration, self.win * 1.25)
            self.t0 = float(
                np.clip(
                    center - self.win / 2.0,
                    0.0,
                    max(0.0, self.raw_duration - self.win)
                )
            )
            self._draw()

        elif key in ("s", "S"):
            self.show_events = not self.show_events
            self._draw()

        elif key in ("p", "P"):
            self.show_peak_lines = not self.show_peak_lines
            self._draw()

        elif key in ("m", "M"):
            self.show_micro = not self.show_micro
            self._draw()

        elif key in ("g", "G"):
            try:
                val = float(input("Go to time in seconds: ").strip())
                self.t0 = float(
                    np.clip(
                        val,
                        0.0,
                        max(0.0, self.raw_duration - self.win)
                    )
                )
                self._draw()
            except Exception:
                pass

    def _shade_events(self, ax, intervals, color, label):
        if intervals is None or len(intervals) == 0:
            return

        shown = False
        t1 = self.t0 + self.win

        for _, r in intervals.iterrows():
            a = float(r["start"])
            b = float(r["end"])

            if b < self.t0 or a > t1:
                continue

            ax.axvspan(
                max(a, self.t0),
                min(b, t1),
                color=color,
                alpha=color[3] if len(color) == 4 else 0.25,
                label=(label if not shown else None),
                linewidth=0,
                zorder=1
            )

            shown = True
    
    def _spindle_freq_color(self, freq, fmin=9.0, fmax=16.0, alpha=0.30):
        """
        Convert spindle frequency to a continuous color.
    
        9 Hz  = yellow
        16 Hz = red
        """
    
        try:
            freq = float(freq)
        except Exception:
            freq = np.nan
    
        if not np.isfinite(freq):
            freq = fmin
    
        freq = np.clip(freq, fmin, fmax)
    
        cmap, norm = self._spindle_cmap_norm(
            fmin=fmin,
            fmax=fmax
        )
    
        rgba = cmap(norm(freq))
    
        return (
            rgba[0],
            rgba[1],
            rgba[2],
            alpha
        )    
    
    def _shade_spindles_by_frequency(self, ax, spindle_df, label="Spindle frequency"):
        """
        Shade spindle events using frequency-specific colors.
    
        9 Hz  = yellow
        16 Hz = red
        """
    
        if spindle_df is None or len(spindle_df) == 0:
            return
    
        if "Frequency" not in spindle_df.columns:
            return
    
        df = spindle_df.copy()
    
        t1 = self.t0 + self.win
        shown = False
    
        for _, ev in df.iterrows():
    
            # Prefer Start/End from YASA
            if "Start" in ev.index and "End" in ev.index:
                try:
                    a = float(ev["Start"])
                    b = float(ev["End"])
                except Exception:
                    continue
    
            # Fallback: Peak +/- Duration/2
            elif "Peak" in ev.index and "Duration" in ev.index:
                try:
                    peak = float(ev["Peak"])
                    dur = float(ev["Duration"])
                    a = peak - dur / 2.0
                    b = peak + dur / 2.0
                except Exception:
                    continue
    
            else:
                continue
    
            if not np.isfinite(a) or not np.isfinite(b):
                continue
    
            if b <= a:
                continue
    
            if b < self.t0 or a > t1:
                continue
    
            color = self._spindle_freq_color(ev["Frequency"])
    
            ax.axvspan(
                max(a, self.t0),
                min(b, t1),
                color=color,
                alpha=color[3],
                label=(label if not shown else None),
                linewidth=0,
                zorder=1
            )
    
            shown = True
            
    def _draw_peak_lines(self, ax, df, event_type):
        if df is None or len(df) == 0:
            return

        t1 = self.t0 + self.win

        if event_type in ("SW", "KC"):
            peak_col = "NegPeak"
        else:
            return

        if peak_col not in df.columns:
            return

        times = pd.to_numeric(df[peak_col], errors="coerce").to_numpy(float)
        times = times[np.isfinite(times)]
        times = times[(times >= self.t0) & (times <= t1)]

        for tt in times:
            ax.axvline(
                tt,
                color="red",
                linestyle="-",
                linewidth=1.1,
                alpha=0.95,
                zorder=30
            )

    def _draw_signal(
        self,
        ax,
        raw_obj,
        ch,
        ylabel,
        ylim_key,
        fallback_mode="robust",
        ylim_prc=(1, 99),
        pad_frac=0.20,
        min_pad=5
    ):
        ax.clear()

        t1 = min(self.raw_duration, self.t0 + self.win)

        t, x = get_window_signal_uV(
            raw_obj=raw_obj,
            ch=ch,
            t0=self.t0,
            t1=t1,
            target_fs=self.target_fs
        )

        if t is None:
            ax.text(
                0.5, 0.5,
                f"No signal for channel: {ch}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=self.font_size
            )
            ax.set_ylabel(ylabel, fontsize=self.font_size)
            ax.set_xlim(self.t0, t1)
            return

        ax.plot(t, x, color="black", linewidth=0.7, zorder=10)
        ax.axhline(0, color="0.5", linewidth=0.7, zorder=5)

        ax.set_ylabel(ylabel, fontsize=self.font_size)
        ax.tick_params(axis="both", labelsize=self.font_size)
        ax.set_xlim(self.t0, t1)

        if self.fixed_ylim:
            ydict = self.ylim_cache.get(ylim_key, {})
            if ch in ydict:
                ax.set_ylim(*ydict[ch])
                return

        # fallback window-based scaling
        x_finite = x[np.isfinite(x)]

        if x_finite.size == 0:
            return

        if fallback_mode == "full":
            lo = np.nanmin(x_finite)
            hi = np.nanmax(x_finite)
        elif fallback_mode == "symmetric_full":
            lim = np.nanmax(np.abs(x_finite))
            lo, hi = -lim, lim
        elif fallback_mode == "symmetric_robust":
            lim = np.nanpercentile(np.abs(x_finite), ylim_prc[1])
            lo, hi = -lim, lim
        else:
            lo, hi = np.nanpercentile(x_finite, ylim_prc)

        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            pad = max(min_pad, pad_frac * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)

    def _draw_hypnogram(self):
        self.ax_hyp.clear()

        t1 = min(self.raw_duration, self.t0 + self.win)

        for _, r in self.stage_spans.iterrows():
            a = float(r["start_sec"])
            b = float(r["end_sec"])
            s = int(r["stage_qc"])

            if b < self.t0 or a > t1:
                continue

            self.ax_hyp.axvspan(
                max(a, self.t0),
                min(b, t1),
                color=self.stage_colors.get(s, "0.9"),
                alpha=0.85,
                linewidth=0
            )

        hyp = np.asarray(self.hypnogram, dtype=float)
        th = np.arange(len(hyp)) / self.hypno_fs

        keep = (th >= self.t0) & (th <= t1)
        th = th[keep]
        hyp = hyp[keep]

        if len(th) > 0:
            hyp_qc = np.array([qc_stage_code(x) for x in hyp], dtype=float)
            self.ax_hyp.step(
                th,
                hyp_qc,
                where="post",
                color="black",
                linewidth=0.9
            )

        self.ax_hyp.set_ylim(-1.5, 3.5)
        self.ax_hyp.set_yticks([-1, 0, 1, 2, 3])
        self.ax_hyp.set_yticklabels(
            ["Art", "Wake/REM", "N1", "N2", "N3"],
            fontsize=self.font_size
        )

        self.ax_hyp.set_ylabel("Stage", fontsize=self.font_size)
        self.ax_hyp.set_xlabel("Time (s)", fontsize=self.font_size)
        self.ax_hyp.tick_params(axis="both", labelsize=self.font_size)
        self.ax_hyp.set_xlim(self.t0, t1)

    def _format_axes_grid(self):
        t1 = min(self.raw_duration, self.t0 + self.win)

        signal_axes = []

        if hasattr(self, "ax_scalp") and self.ax_scalp is not None:
            signal_axes.append(self.ax_scalp)

        signal_axes.append(self.ax_raw)

        if self.mode == "multi":
            signal_axes.extend([self.ax_sw, self.ax_kc, self.ax_sp])

        micro_axes = [self.ax_micro]
        all_axes = signal_axes + micro_axes + [self.ax_hyp]

        for ax in all_axes:
            if ax is None:
                continue

            ax.set_xlim(self.t0, t1)

            ax.xaxis.set_major_locator(mticker.MultipleLocator(self.x_major))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(self.x_minor))
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

            ax.tick_params(
                axis="x",
                which="major",
                length=5,
                width=0.8,
                labelsize=self.font_size
            )

            ax.tick_params(
                axis="x",
                which="minor",
                length=2.5,
                width=0.6
            )

        # x labels only on hypnogram
        for ax in signal_axes + micro_axes:
            ax.tick_params(labelbottom=False)

        # signal grid: x and y
        for ax in signal_axes:
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(mticker.MultipleLocator(self.y_major))

            ax.grid(
                True,
                which="major",
                axis="both",
                color="0.5",
                alpha=self.grid_alpha,
                linewidth=0.6,
                linestyle="-"
            )

            ax.grid(
                True,
                which="minor",
                axis="x",
                color="0.5",
                alpha=self.grid_alpha * 0.5,
                linewidth=0.4,
                linestyle="-"
            )

        # micro raster: time grid only
        for ax in micro_axes:
            ax.set_axisbelow(True)
            ax.grid(
                True,
                which="major",
                axis="x",
                color="0.5",
                alpha=self.grid_alpha,
                linewidth=0.6,
                linestyle="-"
            )
            ax.grid(
                True,
                which="minor",
                axis="x",
                color="0.5",
                alpha=self.grid_alpha * 0.5,
                linewidth=0.4,
                linestyle="-"
            )

        # hypnogram: time grid only
        self.ax_hyp.set_axisbelow(True)

        self.ax_hyp.grid(
            True,
            which="major",
            axis="x",
            color="0.5",
            alpha=self.grid_alpha,
            linewidth=0.6,
            linestyle="-"
        )

        self.ax_hyp.grid(
            True,
            which="minor",
            axis="x",
            color="0.5",
            alpha=self.grid_alpha * 0.5,
            linewidth=0.4,
            linestyle="-"
        )

    def _add_legends(self):    
        # ---------- Top event legend ----------
        event_legend = [
            Patch(facecolor=self.sw_color, label="SW"),
            Patch(facecolor=self.kc_color, label="KC"),
            Patch(facecolor=(0.75, 0.75, 0.75, 0.30), label="SP"),
        ]
    
        if self.show_peak_lines:
            event_legend.append(
                Line2D(
                    [0], [0],
                    color="red",
                    linestyle="-",
                    linewidth=1.1,
                    label="SW/KC trough"
                )
            )
    
        # Put legend at the top signal panel: scalp when available, otherwise raw macro.
        legend_ax = self.ax_scalp if hasattr(self, "ax_scalp") and self.ax_scalp is not None else self.ax_raw

        legend_ax.legend(
            handles=event_legend,
            loc="upper right",
            bbox_to_anchor=(0.82, 1.38),   # move left/right if needed
            ncol=len(event_legend),
            fontsize=self.font_size,
            frameon=False,
            borderaxespad=0,
            columnspacing=1.2,
            handletextpad=0.5
        )
    
        # ---------- Remove previous spindle colorbar if it exists ----------
        if hasattr(self, "sp_cax") and self.sp_cax is not None:
            try:
                self.sp_cax.remove()
            except Exception:
                pass
            self.sp_cax = None
    
        if hasattr(self, "sp_cbar") and self.sp_cbar is not None:
            try:
                self.sp_cbar.remove()
            except Exception:
                pass
            self.sp_cbar = None
    
        # ---------- Small spindle frequency colorbar beside legend ----------
        cmap, norm = self._spindle_cmap_norm(fmin=9.0, fmax=16.0)
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
    
        # Get raw axis position in figure coordinates
        bbox = legend_ax.get_position()
    
        # [left, bottom, width, height] in figure coordinates
        # Adjust these numbers if needed
        cbar_left   = bbox.x1 - 0.11
        cbar_bottom = bbox.y1 + 0.025
        cbar_width  = 0.09
        cbar_height = 0.018
    
        self.sp_cax = self.fig.add_axes([
            cbar_left,
            cbar_bottom,
            cbar_width,
            cbar_height
        ])
    
        self.sp_cbar = self.fig.colorbar(
            sm,
            cax=self.sp_cax,
            orientation="horizontal"
        )
    
        self.sp_cbar.set_ticks([9, 16])
        self.sp_cbar.set_ticklabels(["9", "16"])
        self.sp_cbar.ax.tick_params(labelsize=self.font_size - 1, pad=1, length=2)
        self.sp_cbar.outline.set_visible(False)
        self.sp_cbar.ax.set_title("SP freq", fontsize=self.font_size - 1, pad=2)
    
        # ---------- Hypnogram legend ----------
        stage_legend = [
            Patch(facecolor=self.stage_colors[-1], label="Artifact"),
            Patch(facecolor=self.stage_colors[0], label="Wake/REM"),
            Patch(facecolor=self.stage_colors[1], label="N1"),
            Patch(facecolor=self.stage_colors[2], label="N2"),
            Patch(facecolor=self.stage_colors[3], label="N3")
        ]
    
        self.ax_hyp.legend(
            handles=stage_legend,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.02),
            ncol=5,
            fontsize=self.font_size,
            frameon=False,
            borderaxespad=0
        )
    
    def _draw(self):
        contact = self._current_contact()

        # ------------------------------------------------------------
        # Draw optional scalp EEG above macro signals
        # ------------------------------------------------------------
        if hasattr(self, "ax_scalp") and self.ax_scalp is not None:
            if self.show_scalp:
                self._draw_signal(
                    ax=self.ax_scalp,
                    raw_obj=self.raw_scalp,
                    ch=self.scalp_channel,
                    ylabel=f"Scalp {self.scalp_channel}\nEEG (µV)",
                    ylim_key="scalp",
                    fallback_mode="symmetric_robust",
                    ylim_prc=(1, 99),
                    pad_frac=0.25
                )
            else:
                self.ax_scalp.clear()
                t1 = min(self.raw_duration, self.t0 + self.win)
                self.ax_scalp.text(
                    0.5, 0.5,
                    f"No scalp EEG channel loaded/requested: {self.scalp_channel_requested}",
                    transform=self.ax_scalp.transAxes,
                    ha="center",
                    va="center",
                    fontsize=self.font_size
                )
                self.ax_scalp.set_ylabel("Scalp EEG", fontsize=self.font_size)
                self.ax_scalp.set_xlim(self.t0, t1)

        # ------------------------------------------------------------
        # Draw macro signals
        # ------------------------------------------------------------
        self._draw_signal(
            ax=self.ax_raw,
            raw_obj=self.raw_car,
            ch=contact,
            ylabel="Raw CAR\n(µV)",
            ylim_key="raw",
            fallback_mode="robust",
            ylim_prc=self.raw_ylim_prc,
            pad_frac=0.20
        )

        if self.mode == "multi":
            self._draw_signal(
                ax=self.ax_sw,
                raw_obj=self.raw_sw,
                ch=contact,
                ylabel="SW CAR\n0.3–1.5 Hz",
                ylim_key="sw",
                fallback_mode="symmetric_robust",
                ylim_prc=(1, 99),
                pad_frac=0.25
            )

            self._draw_signal(
                ax=self.ax_kc,
                raw_obj=self.raw_kc,
                ch=contact,
                ylabel="KC CAR\n0.3–4 Hz",
                ylim_key="kc",
                fallback_mode="symmetric_robust",
                ylim_prc=(1, 99),
                pad_frac=0.25
            )

            self._draw_signal(
                ax=self.ax_sp,
                raw_obj=self.raw_sp,
                ch=contact,
                ylabel="SP CAR\n9–16 Hz",
                ylim_key="sp",
                fallback_mode="symmetric_robust",
                ylim_prc=(1, 99),
                pad_frac=0.35
            )

        # ------------------------------------------------------------
        # Events for current macro contact
        # ------------------------------------------------------------
        sw_df = self._filter_events_for_contact(self.sw_events, contact)
        kc_df = self._filter_events_for_contact(self.kc_events, contact)
        slow_df = self._filter_events_for_contact(self.slow_sp, contact)
        fast_df = self._filter_events_for_contact(self.fast_sp, contact)

        sw_intervals = event_intervals(sw_df)
        kc_intervals = event_intervals(kc_df)
        sp_df = pd.concat([slow_df, fast_df], ignore_index=True)

        # ------------------------------------------------------------
        # Draw thalamic micro-unit spikes in the same time window
        # ------------------------------------------------------------
        self._draw_micro_spikes()

        if self.show_events:
            # scalp panel: same event highlights as raw macro, for movement/artifact QC
            if hasattr(self, "ax_scalp") and self.ax_scalp is not None:
                self._shade_events(self.ax_scalp, sw_intervals, self.sw_color, "SW")
                self._shade_events(self.ax_scalp, kc_intervals, self.kc_color, "KC")
                self._shade_spindles_by_frequency(self.ax_scalp, sp_df, label="Spindle frequency")

            # raw panel: all events
            self._shade_events(self.ax_raw, sw_intervals, self.sw_color, "SW")
            self._shade_events(self.ax_raw, kc_intervals, self.kc_color, "KC")
            self._shade_spindles_by_frequency(self.ax_raw, sp_df, label="Spindle frequency")

            # Do NOT shade sleep events on the micro panel.
            # The micro panel now highlights detected PUL/pulvinar bursts only.

            if self.mode == "multi":
                self._shade_events(self.ax_sw, sw_intervals, self.sw_color, "SW")
                self._shade_events(self.ax_kc, kc_intervals, self.kc_color, "KC")
                self._shade_spindles_by_frequency(self.ax_sp, sp_df, label="Spindle frequency")

        if self.show_peak_lines:
            if hasattr(self, "ax_scalp") and self.ax_scalp is not None:
                self._draw_peak_lines(self.ax_scalp, sw_df, "SW")
                self._draw_peak_lines(self.ax_scalp, kc_df, "KC")

            if self.mode == "multi":
                self._draw_peak_lines(self.ax_sw, sw_df, "SW")
                self._draw_peak_lines(self.ax_kc, kc_df, "KC")
            else:
                self._draw_peak_lines(self.ax_raw, sw_df, "SW")
                self._draw_peak_lines(self.ax_raw, kc_df, "KC")

            # Do NOT draw SW/KC peak lines on the micro raster.
            # Micro visual emphasis is reserved for detected PUL/pulvinar bursts.

        # ------------------------------------------------------------
        # Hypnogram, legends, grid
        # ------------------------------------------------------------
        self._draw_hypnogram()
        self._add_legends()

        top_title_ax = self.ax_scalp if hasattr(self, "ax_scalp") and self.ax_scalp is not None else self.ax_raw
        scalp_txt = f" | = {self.scalp_channel}" if self.show_scalp else ""
        top_title_ax.set_title(
            f"{'Raw CAR' if self.mode == 'raw' else 'Multi-panel'} event viewer | "
            f"contact = {contact}{scalp_txt} | "
            f"micro units = {len(self.micro_units)} | regions = {len(self.micro_region_colors)} | "
            f"window = {self.t0:.1f}–{min(self.raw_duration, self.t0 + self.win):.1f} s",
            fontsize=self.font_size
        )

        self._format_axes_grid()

        self.fig.canvas.draw_idle()

      
def _get_event_polarity(event_row, polarity_col=None):
    if polarity_col is None:
        return 1.0

    if polarity_col not in event_row.index:
        return 1.0

    try:
        p = float(event_row[polarity_col])
    except Exception:
        p = 1.0

    if not np.isfinite(p) or p == 0:
        p = 1.0

    return p

def _get_segment_event(raw_obj, event_row, center_col, tb, ta,
                       channel_col="Channel", polarity_col=None):

    if event_row is None:
        return None, None

    ch = str(event_row[channel_col])

    if ch not in raw_obj.ch_names:
        return None, None

    sf = float(raw_obj.info["sfreq"])
    ch_idx = raw_obj.ch_names.index(ch)

    center_t = float(event_row[center_col])
    idx0 = int(round(center_t * sf))

    n_before = int(round(tb * sf))
    n_after = int(round(ta * sf))

    a = idx0 - n_before
    b = idx0 + n_after

    if a < 0 or b > raw_obj.n_times:
        return None, None

    x = raw_obj.get_data(picks=[ch_idx], start=a, stop=b)[0] * 1e6
    t = (np.arange(a, b) - idx0) / sf

    # Polarity orientation for KC averages/examples
    polarity = _get_event_polarity(event_row, polarity_col)
    x = polarity * x

    return t, x

def _stack_segments(events, raw_obj, center_col, tb, ta,
                    channel_col="Channel", polarity_col=None,
                    max_events=1000):

    if events is None or len(events) == 0:
        return None, None, None, (None, None)

    evs = events.copy()

    if len(evs) > max_events:
        evs = evs.sample(max_events, random_state=1)

    X = []
    t_ref = None

    for _, ev in evs.iterrows():

        t, x = _get_segment_event(
            raw_obj=raw_obj,
            event_row=ev,
            center_col=center_col,
            tb=tb,
            ta=ta,
            channel_col=channel_col,
            polarity_col=polarity_col
        )

        if x is None:
            continue

        # Baseline-correct each event before averaging
        base_mask = (t >= -tb) & (t <= -0.4)
        if np.any(base_mask):
            x = x - np.nanmedian(x[base_mask])
        else:
            x = x - np.nanmedian(x)

        if not np.any(np.isfinite(x)):
            continue

        X.append(x)

        if t_ref is None:
            t_ref = t

    if len(X) == 0:
        return None, None, None, (None, None)

    X = np.vstack(X)

    mean = np.nanmean(X, axis=0)
    p_lo = np.nanpercentile(X, 25, axis=0)
    p_hi = np.nanpercentile(X, 75, axis=0)

    return t_ref, X, mean, (p_lo, p_hi)

def _pick_representative_event(events, raw_filt, center_col, tb, ta,
                               channel_col="Channel", polarity_col=None,
                               max_scan=1000):

    if events is None or len(events) == 0:
        return None

    df = events.copy()

    if len(df) > max_scan:
        df = df.sample(n=max_scan, random_state=2)

    scores = []

    for idx, row in df.iterrows():
        _, seg = _get_segment_event(
            raw_obj=raw_filt,
            event_row=row,
            center_col=center_col,
            tb=tb,
            ta=ta,
            channel_col=channel_col,
            polarity_col=polarity_col
        )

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

def _plot_example(ax, event_row, raw_broad, raw_filt, center_col,
                  tb, ta, color, label, channel_col="Channel",
                  polarity_col=None):

    if event_row is None:
        ax.text(0.5, 0.5, "No event", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    t_raw, x_raw = _get_segment_event(
        raw_broad,
        event_row,
        center_col,
        tb,
        ta,
        channel_col=channel_col,
        polarity_col=polarity_col
    )

    t_filt, x_filt = _get_segment_event(
        raw_filt,
        event_row,
        center_col,
        tb,
        ta,
        channel_col=channel_col,
        polarity_col=polarity_col
    )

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

    if x_raw is not None:
        ax.plot(t_raw, _norm(x_raw) * 0.35 + 1.0,
                lw=0.8, color=COLORS["raw"])
        raw_label = "Raw, oriented" if polarity_col is not None else "Raw"
        ax.text(t_filt[0], 1.0, raw_label, va="center", ha="right",
                fontsize=6, color=COLORS["raw"])

    ax.plot(t_filt, _norm(x_filt) * 0.35 + 0.0,
            lw=1.0, color=color)
    ax.text(t_filt[0], 0.0, "Filtered", va="center", ha="right",
            fontsize=6, color=color)

    ax.axvline(0, lw=0.8, ls="--", color="0.35")
    ax.set_xlim(-tb, ta)
    ax.set_yticks([])
    ax.set_title(label, fontsize=8, fontweight="bold")
    ax.set_xlabel("Time (s)")

def _plot_average(ax, events, raw_filt, center_col, tb, ta, color,
                  channel_col="Channel", polarity_col=None,
                  max_events=1000):

    t, X, mean, (p_lo, p_hi) = _stack_segments(
        events=events,
        raw_obj=raw_filt,
        center_col=center_col,
        tb=tb,
        ta=ta,
        channel_col=channel_col,
        polarity_col=polarity_col,
        max_events=max_events
    )

    if X is None:
        ax.text(0.5, 0.5, "No events", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    ax.plot(t, mean, lw=1.4, color=color)
    ax.fill_between(t, p_lo, p_hi, color=color, alpha=0.18, linewidth=0)

    ax.axvline(0, lw=0.8, ls="--", color="0.35")
    ax.axhline(0, lw=0.6, color="0.75")
    ax.set_xlim(-tb, ta)
    ax.set_title(f"N = {X.shape[0]}", fontsize=6)
    ax.set_ylabel("µV")
    ax.set_xlabel("Time (s)")

def _average_time_frequency(events, raw_broad, center_col, tb, ta,
                            fmin, fmax, nperseg_sec,
                            channel_col="Channel",
                            polarity_col=None,
                            max_events=1000):

    if events is None or len(events) == 0:
        return None, None, None

    df = events.copy()

    if len(df) > max_events:
        df = df.sample(n=max_events, random_state=3)

    sf_local = float(raw_broad.info["sfreq"])
    nperseg = int(round(nperseg_sec * sf_local))
    nperseg = max(16, min(nperseg, int(round((tb + ta) * sf_local)) // 2))
    noverlap = int(round(nperseg * 0.85))

    P_all = []
    t_ref = None
    f_ref = None

    for _, row in df.iterrows():

        t_seg, x = _get_segment_event(
            raw_obj=raw_broad,
            event_row=row,
            center_col=center_col,
            tb=tb,
            ta=ta,
            channel_col=channel_col,
            polarity_col=polarity_col
        )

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

        if tb >= 1.0:
            base_mask = (tt >= -tb + 0.1) & (tt <= -0.4)
        else:
            base_mask = tt < 0

        if np.sum(base_mask) < 2:
            base_mask = tt < 0

        baseline = np.nanmean(P[:, base_mask], axis=1, keepdims=True)
        P_db = 10 * np.log10((P + 1e-12) / (baseline + 1e-12))

        P_all.append(P_db)
        t_ref = tt
        f_ref = f[mask_f]

    if len(P_all) == 0:
        return None, None, None

    P_mean = np.nanmean(np.stack(P_all, axis=0), axis=0)

    return t_ref, f_ref, P_mean

def _plot_tf(ax, events, raw_broad, center_col, tb, ta,
             fmin, fmax, nperseg_sec, title,
             channel_col="Channel", polarity_col=None,
             max_events=1000):

    tt, ff, P = _average_time_frequency(
        events=events,
        raw_broad=raw_broad,
        center_col=center_col,
        tb=tb,
        ta=ta,
        fmin=fmin,
        fmax=fmax,
        nperseg_sec=nperseg_sec,
        channel_col=channel_col,
        polarity_col=polarity_col,
        max_events=max_events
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

def enforce_kc_min_distance(kc_events, min_dist=1.5):
    """
    Keep only one KC-like event when two events on the same channel
    have NegPeaks closer than min_dist.

    Priority: keep event with larger PTP.
    """

    if kc_events is None or len(kc_events) == 0:
        return pd.DataFrame()

    df = kc_events.copy()

    df["Channel"] = df["Channel"].astype(str)
    df["NegPeak"] = pd.to_numeric(df["NegPeak"], errors="coerce")
    df["PTP"] = pd.to_numeric(df["PTP"], errors="coerce")

    kept = []

    for ch, g in df.groupby("Channel"):
        g = g.sort_values("NegPeak").reset_index(drop=True)

        selected = []

        for _, ev in g.iterrows():
            if not np.isfinite(ev["NegPeak"]):
                continue

            if len(selected) == 0:
                selected.append(ev)
                continue

            last = selected[-1]
            dt = ev["NegPeak"] - last["NegPeak"]

            if dt < min_dist:
                # keep the larger / cleaner event
                if ev["PTP"] > last["PTP"]:
                    selected[-1] = ev
            else:
                selected.append(ev)

        if len(selected) > 0:
            kept.append(pd.DataFrame(selected))

    if len(kept) == 0:
        return pd.DataFrame()

    out = pd.concat(kept, ignore_index=True)
    out = out.sort_values(["Channel", "NegPeak"]).reset_index(drop=True)
    out["ID"] = np.arange(1, len(out) + 1, dtype=int)

    return out

def add_legui_region(df, legui_df, channel_col="Channel"):
    """
    Add elec_label and Brain_region from LeGUI to an event/count table.

    Matches:
        df[channel_col]  <->  legui_df["elec_label"]

    Uses:
        legui_df["Atlas_yemi"] or legui_df["Atlas_Yemi"]
    """

    if df is None or len(df) == 0:
        return df

    out = df.copy()
    out[channel_col] = out[channel_col].astype(str)

    loc = legui_df.copy()
    loc["elec_label"] = loc["elec_label"].astype(str)

    if "Atlas_yemi" in loc.columns:
        atlas_col = "Atlas_yemi"
    elif "Atlas_Yemi" in loc.columns:
        atlas_col = "Atlas_Yemi"
    else:
        raise ValueError("Could not find Atlas_yemi or Atlas_Yemi in legui_df.")

    keep_cols = ["elec_label", atlas_col]

    for c in ["region_type", "type"]:
        if c in loc.columns:
            keep_cols.append(c)

    loc = loc[keep_cols].drop_duplicates("elec_label")

    loc = loc.rename(columns={
        atlas_col: "Brain_region"
    })

    out = out.merge(
        loc,
        left_on=channel_col,
        right_on="elec_label",
        how="left"
    )

    # Put elec_label and Brain_region immediately after Channel
    front_cols = [channel_col, "elec_label", "Brain_region"]

    for c in ["region_type", "type"]:
        if c in out.columns:
            front_cols.append(c)

    other_cols = [c for c in out.columns if c not in front_cols]

    out = out[front_cols + other_cols]

    return out

#%% Parameters
sub = '43' # sub 40 (1-3), 43 (1-2), 52 (1-3)
night = '1'
# Input
base_dir = r'/gpfs/radev/project/damisah/mm4853/sleep_project'
fif_path = rf'{base_dir}/data/fif/S{sub}_{night}_car.fif'
fif_org_path = rf'{base_dir}/data/fif/fif_raw_and_car/S{sub}_{night}.fif'
potato_path = rf'{base_dir}//data/hypnograms/S{sub}_{night}_potatogram.csv'
epoch_path   = rf'{base_dir}/data/bad_epochs/S{sub}_{night}_bad_epochs.csv'
legui_path = f'{base_dir}/data/electrodes/Subject{sub}_electrodes.csv'
ied_path = rf'{base_dir}/data/IED/S{sub}_{night}_IED.csv'
spike_path = rf'{base_dir}/data/spikes/S{sub}_{night}_spikes.csv'
ied_events = pd.read_csv(ied_path)

#Output
sw_path = rf'{base_dir}/data/event_detection/S{sub}_{night}_SW.csv' # slow waves
kc_path = rf'{base_dir}/data/event_detection/S{sub}_{night}_KC.csv' # k-complex
sp_path = rf'{base_dir}/data/event_detection/S{sub}_{night}_SP.csv' # all spindles

sw_color = (0.45, 0.45, 0.45, 0.25) # gray
kc_color = (0.12, 0.47, 0.71, 0.25)     # blue
slow_sp_color = (1.0, 0.85, 0.10, 0.25) # yellow
fast_sp_color = (0.82, 0.1, 0.1, 0.25)  # red

#%% Load Data
# Scalp
raw_org = mne.io.read_raw_fif(fif_org_path, preload = True, verbose = False)
raw_org.pick_types(eeg = True, seeg = True)
# Macro CAR
raw_car = mne.io.read_raw_fif(fif_path, preload = True, verbose = False)
print('Original channel count:', len(raw_car.ch_names))
# Select only macroelectrodes
raw_car.pick_types(seeg = True, ecog = True)
# Load hypnogram
hypnogram = np.loadtxt(potato_path, delimiter = ',')
sf = float(raw_car.info["sfreq"])

# Load all micro-unit spikes for the GUI.
# This does not affect macro event detection; it only adds a region-colored micro raster panel.
micro_spikes = load_micro_spikes_all_regions(
    spike_path,
    region_col="unit_region",
    require_region=True
)

#%% Apply LeGUI/localization to remove white matter
legui_df = pd.read_csv(legui_path)
# Macro channels accepted/localized by LeGUI
keep_channels = legui_df.loc[
    (legui_df["region_type"].isin(["Gray"])) &
    (legui_df["type"] == "macro"),
    "elec_label"
].astype(str).to_list()
# Keep only gray matter channels
keep_channels = [
    ch for ch in keep_channels
    if ch in raw_car.ch_names
]
raw_car = raw_car.pick_channels(keep_channels)

#%% Find Thalamic channels and multiply by a constant
keep_th = legui_df.loc[
    (legui_df["region_type"].isin(["Gray"])) &
    ((legui_df["Atlas_yemi"].isin(["Right Thalamus Proper"])) |
    (legui_df["Atlas_yemi"].isin(["Left Thalamus Proper"]))) &
    (legui_df["type"] == "macro"),
    "elec_label"
].astype(str).to_list()

th_chs = [
    ch for ch in keep_th
    if ch in raw_car.ch_names
]
# Multiply only thalamic channels in the detection copy
if th_chs:
    th_idx = mne.pick_channels(raw_car.ch_names, include=th_chs)
    # Compute amplitude-based gain BEFORE applying gain
    data_original = raw_car.get_data()  # MNE data are in Volts
    amp_table_original = pd.DataFrame({
        "Channel": raw_car.ch_names,
        "mean_abs": np.nanmean(np.abs(data_original), axis=1)})
    amp_table_original["is_thalamus"] = amp_table_original["Channel"].isin(th_chs)
    # Separate thalamus and non-thalamus
    amp_non_th = amp_table_original.loc[
        ~amp_table_original["is_thalamus"]].copy()
    amp_th = amp_table_original.loc[
        amp_table_original["is_thalamus"]].copy()
    # Gain estimates
    gain_from_mean_abs = (
        amp_non_th["mean_abs"].median() /
        amp_th["mean_abs"].median())    
    raw_car._data[th_idx, :] *= gain_from_mean_abs

#%% Normalize with Robust Z-Score
data_car = raw_car.get_data() * 1e6  # V to µV
rz_data = robust_zscore_axis0_fast(data_car)

#%% Slow Wave Detection
# SleepTrip equivalent parameters (for comparison): 
# Bandpass:                         0.2 - 4 Hz (Subject01), 0.5 - 4 Hz (Subject02)
# Duration of entire SW:            0.5 - 3.3 seconds
# Minimum of positive peak:         25 uV
# Maximum of negative peak:         -50 uV (Subject01), -100 uV (Subject02)
# Peak-to-trough amplitude:         200 - 5000 uV
# Outlier removal:                  100 standard deviations
# If not passing an MNE raw object, you will need to convert 
# values from V to uV and specify sf (sf) and ch_names
sw = sw_detect(rz_data,
               sf = sf,
               ch_names = raw_car.ch_names,
               hypno=hypnogram, # optionally load a hypnogram file
               include=(2,3), # only include SW's detected in N2 and N3 sleep (if hypnogram is specified)
               freq_sw=(0.3,1.5), # bandpass to look at SW's (Hz); default (0.3, 1.5)
               dur_neg=(0.3,1.5), # min/max duration of negative deflection (seconds); default (0.3, 1.5)
               dur_pos=(0.1,1.5), # min/max duration of positive reflection (seconds); default (0.1, 1.0)
               amp_neg=(1,None), # min/max peak amplitude of negative deflection; can be (None, None); default (40, 200)
               amp_pos=(1,None), # min/max peak amplitude of positive reflection (uV); can be (None, None); default (10, 150)
               amp_ptp=(4,np.inf), # min/max peak-to-peak amplitude (uV); upper limit can be set as np.inf; default (75, 350)
               coupling=False, # irrelevant to us (see documentation)
               remove_outliers=True, # automatically remove outliers using sklearn's Isolation Forest (original = True)
               verbose=False)
sw_events = sw.summary()
sw_events['ID'] = sw_events.index + 1
sw.summary(grp_stage = True)
sw_events = sw_events.rename(columns={
    "ValNegPeak": "ValNegPeak_z",
    "ValPosPeak": "ValPosPeak_z",
    "PTP": "PTP_z",
    "Slope": "Slope_z_per_sec"
})

#%% K-Complex Detection
# Parameters
low_freq = 0.3
high_freq = 4.0
# Detection frequency/duration
KC_FREQ = (0.3, 4.0)
KC_DUR_NEG = (0.1, 0.6) # duration of neg peak (most important peak)
KC_DUR_POS = (0.1, 1.3) # duration of post peak
KC_TOTAL_DUR = (0.5, 2.0)
KC_NEG_TO_POS_LAT = (0.1, 0.7)
# Fixed amplitude thresholds in µV
# These are intentionally fixed for CAR contact-level data.
KC_NEG_MIN_UV = 100     # minimum negative trough magnitude
KC_POS_MIN_UV = 35      # minimum positive rebound
KC_PTP_MIN_UV = 200     # minimum peak-to-peak amplitude
KC_NEG_MAX_UV = 1000    # reject extreme negative deflections
KC_POS_MAX_UV = 950     # reject extreme positive rebounds
KC_PTP_MAX_UV = KC_NEG_MAX_UV + KC_POS_MAX_UV # reject extreme peak-to-peak events
# Shape / morphology filters
POS_NEG_RATIO_MAX = 1.5
# More permissive morphology for adjacent/clustered KC-like events
AREA_HARD_MIN = 0.6     # post_area must be at least 0.6 × pre_area
PEAK_DOM_MIN = 1.05     # post peak must be at least 5% larger than pre peak
REBOUND_RATIO_MIN = 0.20  # rebound must exist
REBOUND_RATIO_MAX = 0.9  # rebound must not be too large
POST_SAME_RATIO_MAX = 0.20  # no large same-polarity post-peak
# Set to None if you do not want to reject based on baseline/slope
BASE_MAX_UV = None
SLOPE_RATIO_MIN = None
# Filtered signal for morphology inspection
raw_kc = raw_car.copy().filter(
    l_freq=low_freq,
    h_freq=high_freq,
    l_trans_bandwidth=0.2,
    h_trans_bandwidth=1.0,
    method="fir",
    fir_design="firwin",
    phase="zero",
    verbose=False)
data_kc = raw_kc.get_data() * 1e6
# Use hypno_detect if you created it earlier, otherwise fall back to hypnogram
hypno_for_detect = hypnogram
# Detect KC candidates in all channels, both polarities
kc_rows = []
# Detect both raw CAR polarities:
# polarity = +1 -> raw event is negative-to-positive
# polarity = -1 -> raw event is positive-to-negative, detected after signal inversion
KC_POLARITIES = [+1, -1]
for polarity in KC_POLARITIES:
    if polarity == 1:
        x_det = data_car
        polarity_label = "raw_neg_to_pos"
    else:
        x_det = -data_car
        polarity_label = "raw_pos_to_neg"
    kc_tmp = sw_detect(
        data=x_det,
        sf=sf,
        ch_names=raw_car.ch_names,
        hypno=hypno_for_detect,
        include=(2, 3),
        freq_sw=KC_FREQ,
        dur_neg=KC_DUR_NEG,
        dur_pos=KC_DUR_POS,
        amp_neg=(KC_NEG_MIN_UV, KC_NEG_MAX_UV),
        amp_pos=(KC_POS_MIN_UV, KC_POS_MAX_UV),
        amp_ptp=(KC_PTP_MIN_UV, KC_PTP_MAX_UV),
        remove_outliers=False,
        verbose=False)
    if kc_tmp is None: continue
    df = kc_tmp.summary().reset_index(drop=True)
    if df.empty: continue
    # Total duration filter
    df = df.loc[
        df["Duration"].between(
            KC_TOTAL_DUR[0],
            KC_TOTAL_DUR[1],
            inclusive="both")].copy()
    if df.empty: continue
    # In the oriented signal, this is always negative peak -> positive rebound
    dt = df["PosPeak"] - df["NegPeak"]
    df = df.loc[
        (dt >= KC_NEG_TO_POS_LAT[0]) &
        (dt <= KC_NEG_TO_POS_LAT[1])].copy()
    if df.empty: continue
    # Metadata
    df["Channel"] = df["Channel"].astype(str)
    df["target_contact"] = df["Channel"]
    df["physical_pair"] = df["Channel"]
    # Important:
    # +1 = raw CAR already negative-to-positive
    # -1 = raw CAR was positive-to-negative, detected after inversion
    df["polarity"] = polarity
    df["polarity_label"] = polarity_label
    # Keep original raw amplitudes for transparency.
    # ValNegPeak / ValPosPeak remain the oriented values used for detection.
    df["ValNegPeak_raw"] = polarity * df["ValNegPeak"]
    df["ValPosPeak_raw"] = polarity * df["ValPosPeak"]
    # Extra amplitude ratio filter in oriented signal
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_over_neg = df["ValPosPeak"] / np.abs(df["ValNegPeak"])
    ratio_mask = (
        (pos_over_neg <= POS_NEG_RATIO_MAX) |
        ~np.isfinite(pos_over_neg))
    df = df.loc[ratio_mask].copy()
    if df.empty: continue
    kc_rows.append(df)
    
kc = pd.concat(kc_rows, ignore_index=True) if kc_rows else pd.DataFrame()

# Morphology post-filtering
if kc.empty:
    kc_events = pd.DataFrame()
    df_metrics = pd.DataFrame()
    df_thresholds = pd.DataFrame()
else:
    df = kc.copy().reset_index(drop=True)
    df["candidate_ID"] = np.arange(1, len(df) + 1, dtype=int)
    tb, ta = 1.0, 1.2
    sf = float(sf)
    n_before = int(tb * sf)
    n_after = int(ta * sf)
    win_base   = _w(-0.6, -0.4)
    win_prepos = _w(-0.6, -0.1)
    win_down   = _w(-0.2,  0.0)
    win_up     = _w( 0.0,  0.2)
    win_post   = _w( 0.1,  0.8)
    win_post_same = _w( 0.3, 0.8)    
    metrics = []
    for i, ev in df.reset_index().iterrows():
        seg = extract_aligned_segment_kc(ev)
        if seg is None: continue
        ch = ev["Channel"]
        base = np.abs(np.nanmedian(seg[win_base]))
        down = np.nanmean(np.diff(seg[win_down])) * sf
        up = np.nanmean(np.diff(seg[win_up])) * sf
        slope_ratio = np.nan
        if np.isfinite(down) and np.isfinite(up) and up != 0:
            slope_ratio = abs(down) / abs(up)
        pre_area = np.trapz(
            np.clip(seg[win_prepos], 0, None),
            dx=1 / sf)
        post_area = np.trapz(
            np.clip(seg[win_post], 0, None),
            dx=1 / sf)
        area_ratio = np.nan
        if np.isfinite(pre_area) and pre_area > 0:
            area_ratio = post_area / pre_area
        peak_pre = np.nanmax(seg[win_prepos])
        peak_post = np.nanmax(seg[win_post])
        trough = np.nanmin(
            seg[n_before - int(0.15 * sf):n_before + int(0.15 * sf)])
        # Same-polarity post activity.
        # After polarity orientation, the main KC peak is negative.
        # Therefore, any large negative peak after the main peak is bad.        
        post_min = np.nanmin(seg[win_post_same])        
        post_same_ratio = np.nan
        if np.isfinite(post_min) and np.isfinite(trough) and trough < 0:
            post_same_amp = max(0, -post_min)
            post_same_ratio = post_same_amp / abs(trough)            
        rebound_ratio = np.nan
        if np.isfinite(trough) and abs(trough) > 0:
            rebound_ratio = peak_post / abs(trough)
        neg_dom_ratio = np.nan
        if np.isfinite(peak_post) and peak_post > 0:
            neg_dom_ratio = abs(trough) / peak_post
        post_pre_peak_ratio = np.nan
        if np.isfinite(peak_pre) and peak_pre > 0:
            post_pre_peak_ratio = peak_post / peak_pre            
        metrics.append(dict(
            index=ev["index"],
            candidate_ID=ev["candidate_ID"],
            Channel=ch,
            physical_pair=ev.get("physical_pair", pd.NA),
            target_contact=ev.get("target_contact", pd.NA),
            polarity=ev.get("polarity", np.nan),
            base=base,
            slope_ratio=slope_ratio,
            pre_area=pre_area,
            post_area=post_area,
            area_ratio=area_ratio,
            peak_pre=peak_pre,
            peak_post=peak_post,
            post_pre_peak_ratio=post_pre_peak_ratio,
            post_same_ratio=post_same_ratio,
            rebound_ratio=rebound_ratio,
            neg_dom_ratio=neg_dom_ratio))
    df_metrics = pd.DataFrame(metrics)
    if df_metrics.empty:
        kc_events = pd.DataFrame()
        df_thresholds = pd.DataFrame()
    else:
        # Store fixed morphology parameters for transparency
        df_thresholds = pd.DataFrame({
            "BASE_MAX_UV": [BASE_MAX_UV],
            "SLOPE_RATIO_MIN": [SLOPE_RATIO_MIN],
            "AREA_HARD_MIN": [AREA_HARD_MIN],
            "PEAK_DOM_MIN": [PEAK_DOM_MIN],
            "REBOUND_RATIO_MIN": [REBOUND_RATIO_MIN],
            "REBOUND_RATIO_MAX": [REBOUND_RATIO_MAX],
            "POS_NEG_RATIO_MAX": [POS_NEG_RATIO_MAX],
            "POST_SAME_RATIO_MAX": [POST_SAME_RATIO_MAX],
            "KC_NEG_MIN_UV": [KC_NEG_MIN_UV],
            "KC_POS_MIN_UV": [KC_POS_MIN_UV],
            "KC_PTP_MIN_UV": [KC_PTP_MIN_UV],
            "KC_NEG_MAX_UV": [KC_NEG_MAX_UV],
            "KC_POS_MAX_UV": [KC_POS_MAX_UV],
            "KC_PTP_MAX_UV": [KC_PTP_MAX_UV]})
        keep_idx = []
        for _, row in df_metrics.iterrows():
            # Require core morphology metrics
            if not np.isfinite(row["rebound_ratio"]):
                continue
            # Optional baseline rejection
            if BASE_MAX_UV is not None:
                if np.isfinite(row["base"]) and row["base"] > BASE_MAX_UV:
                    continue
            # Optional slope rejection
            if SLOPE_RATIO_MIN is not None:
                if np.isfinite(row["slope_ratio"]) and row["slope_ratio"] < SLOPE_RATIO_MIN:
                    continue
            pre = row.get("pre_area", np.nan)
            post = row.get("post_area", np.nan)
            # Post-trough area should be present and not much smaller than pre-trough area
            if np.isfinite(pre) and pre > 0:
                if not (np.isfinite(post) and post > AREA_HARD_MIN * pre):
                    continue
            pre_pk = row.get("peak_pre", np.nan)
            post_pk = row.get("peak_post", np.nan)
            # Require actual positive rebound after trough
            if not (np.isfinite(post_pk) and post_pk > 0):
                continue
            # Reject only if pre-trough positive peak strongly dominates rebound
            if np.isfinite(pre_pk) and pre_pk > 0:
                if not (post_pk >= PEAK_DOM_MIN * pre_pk):
                    continue
            # Require rebound to be present but smaller than the main KC peak
            if not np.isfinite(row["rebound_ratio"]): continue            
            if row["rebound_ratio"] < REBOUND_RATIO_MIN: continue            
            if row["rebound_ratio"] > REBOUND_RATIO_MAX: continue
            # Rebound must be opposite polarity or near zero.
            # After orientation, same-polarity post activity is negative.
            if np.isfinite(row.get("post_same_ratio", np.nan)):
                if row["post_same_ratio"] > POST_SAME_RATIO_MAX: continue        
            keep_idx.append(row["index"])
        kc_events = df.loc[keep_idx].copy().reset_index(drop=True)
        kc_events["ID"] = np.arange(1, len(kc_events) + 1, dtype=int)
        kc_events["reference"] = "CAR"
        kc_events["event_type"] = "KC"   
# Remove KC occuring within 1.5s of each other
kc_events = enforce_kc_min_distance(kc_events, min_dist=1.5)
print("[KC polarity]")
if len(kc_events) > 0 and "polarity_label" in kc_events.columns:
    print(kc_events["polarity_label"].value_counts())
    
#%% Spindle Detection
# Parameters
low_freq = 9
high_freq = 16
SP_THRESH = {
    "rel_pow": 0.08, # sigma power / broadband power (old 0.2)
    "corr": None,    # correlation between broadband and sigma-filtered signal (old 0.4):
                     # KC-coupled spindles may contain sharp KC, SW, sigma oscillation
                     # so the raw signal may not correlate well with the sigma-filtered signal
    "rms": 1.0       # RMS above channel/stage background (old 1.5)
}

# Post-YASA sanity filters in physical units
hypno_for_detect = hypnogram
sp = spindles_detect(
    data_car,
    sf=sf,
    ch_names=raw_car.ch_names,
    hypno=hypno_for_detect,
    include=(2, 3),
    freq_sp=(low_freq,high_freq),
    freq_broad=(4, 30),
    duration=(0.5, 2),
    min_distance=500, 
    thresh=SP_THRESH,
    multi_only=False,
    remove_outliers=False,
    verbose=False
)

if sp is None:
    sp_events = pd.DataFrame()    
else:
    sp_events = sp.summary().reset_index(drop=True)
    if sp_events.empty:
        sp_events = pd.DataFrame()        
    else:
        sp_events["ID"] = np.arange(1, len(sp_events) + 1, dtype=int)
        sp_events["reference"] = "CAR"
        sp_events["event_type"] = "SP"
        sp_events["Channel"] = sp_events["Channel"].astype(str)               
        raw_sp = raw_car.copy().filter(
            l_freq=low_freq,
            h_freq=high_freq,
            l_trans_bandwidth=0.5,
            h_trans_bandwidth=1.0,
            method="fir",
            fir_design="firwin",
            phase="zero",
            verbose=False
        )

#%% Post-Processing / Cleaning
# Load bad epochs
bad_epochs = pd.read_csv(epoch_path)

# Remove events overlapping IEDs
time_remove = 1.0       # seconds around IEDs
rejected_sw = ied_event_rejection(event_data=sw_events, ied_data=ied_events,
                                  rej_int=time_remove)
rejected_kc = ied_event_rejection(event_data=kc_events, ied_data=ied_events,
                                  rej_int=time_remove)
rejected_sp = ied_event_rejection(event_data=sp_events, ied_data=ied_events,
                                  rej_int=time_remove)

sw_events = sw_events.loc[~sw_events["ID"].isin(rejected_sw)].copy()
kc_events = kc_events.loc[~kc_events["ID"].isin(rejected_kc)].copy()
sp_events  = sp_events.loc[~sp_events["ID"].isin(rejected_sp)].copy()

# Remove events intersecting bad epochs
rejected_sw = epoch_rejection(event_data=sw_events, epoch_data=bad_epochs)
rejected_kc = epoch_rejection(event_data=kc_events, epoch_data=bad_epochs)
rejected_sp = epoch_rejection(event_data=sp_events, epoch_data=bad_epochs)

sw_events = sw_events.loc[~sw_events["ID"].isin(rejected_sw)].copy()
kc_events = kc_events.loc[~kc_events["ID"].isin(rejected_kc)].copy()
sp_events  = sp_events.loc[~sp_events["ID"].isin(rejected_sp)].copy()

# Remove channels/contacts with few events per minute of N2/N3
hypno_arr = np.asarray(hypnogram).squeeze()
n23_samples = np.sum(np.isin(hypno_arr, [2, 3]))
# If hypnogram is sample-wise, len(hypnogram) == raw_car.n_times.
# Otherwise, assume one hypnogram value per second.
if len(hypno_arr) == raw_car.n_times:
    n23_minutes = (n23_samples / sf) / 60.0
else:
    n23_minutes = n23_samples / 60.0

if n23_minutes <= 0 or not np.isfinite(n23_minutes):
    raise ValueError("Invalid N2/N3 duration. Check hypnogram alignment.")

# Reset IDs after cleaning
sw_events = sw_events.reset_index(drop=True)
kc_events = kc_events.reset_index(drop=True)
sp_events = sp_events.reset_index(drop=True)
sw_events["ID"] = np.arange(1, len(sw_events) + 1, dtype=int)
kc_events["ID"] = np.arange(1, len(kc_events) + 1, dtype=int)
sp_events["ID"] = np.arange(1, len(sp_events) + 1, dtype=int)

# Recompute slow/fast spindles after cleaning
slow_sp, fast_sp = [], []
if len(sp_events) > 0 and "Frequency" in sp_events.columns:
    slow_sp = sp_events.loc[
        sp_events["Frequency"].between(9, 12, inclusive="left")].copy()
    fast_sp = sp_events.loc[
        sp_events["Frequency"].between(12, 16, inclusive="both")].copy()
    slow_sp = slow_sp.reset_index(drop=True)
    slow_sp["ID"] = np.arange(1, len(slow_sp) + 1, dtype=int)
    fast_sp = fast_sp.reset_index(drop=True)
    fast_sp["ID"] = np.arange(1, len(fast_sp) + 1, dtype=int)
else:
    slow_sp = pd.DataFrame()
    fast_sp = pd.DataFrame()

print(np.round(n23_minutes, 1), "minutes of N2/N3")
print("  SW:", len(sw_events), "| KC:", len(kc_events), "| SP", len(slow_sp)+len(fast_sp), " (Slow SP:", len(slow_sp), "| Fast SP:", len(fast_sp), ")")

# Rebuild spindle viewer events after cleaning
if len(sp_events) > 0:
    sp_events = sp_events.copy()
    sp_events["NegPeak"] = sp_events["Peak"].astype(float)
    dur = sp_events["Duration"].astype(float)
    sp_events["DurationNeg"] = dur / 2.0
    sp_events["DurationPos"] = dur / 2.0
    sp_events["Channel"] = sp_events["Channel"].astype(str)
else:
    sp_events = pd.DataFrame()

sw_events = add_legui_region(sw_events, legui_df=legui_df, channel_col="Channel")
kc_events = add_legui_region(kc_events, legui_df=legui_df, channel_col="Channel")
sp_events = add_legui_region(sp_events, legui_df=legui_df, channel_col="Channel")
slow_sp = add_legui_region(slow_sp, legui_df=legui_df, channel_col="Channel")
fast_sp = add_legui_region(fast_sp, legui_df=legui_df, channel_col="Channel")
# Event counts by contact/channel
event_count_by_contact = count_events_by_contact_car(
    raw_car=raw_car,
    sw_events=sw_events,
    kc_events=kc_events,
    slow_sp=slow_sp,
    fast_sp=fast_sp,
    n23_minutes=n23_minutes,
    legui_df=legui_df,
    region_col="Atlas_yemi",
    save_path=rf"{base_dir}\data\event_detection\S{sub}_{night}_event_counts_by_contact.csv"
)
  
#%% SW / KC / SP viewer
# 0.3–1.5 Hz filtered CAR
raw_sw_view = raw_car.copy().filter(
    l_freq=0.3,
    h_freq=1.5,
    l_trans_bandwidth=0.1,
    h_trans_bandwidth=0.1,
    method="fir",
    fir_design="firwin",
    phase="zero",
    verbose=False)

# Define viewer
# event = "raw" # only the raw data
event = "multi" # all
# Thalamus-only contacts for viewer
atlas_col = "Atlas_yemi" if "Atlas_yemi" in legui_df.columns else "Atlas_Yemi"

th_chs_view = (
    legui_df.loc[
        (legui_df["region_type"].eq("Gray")) &
        (legui_df["type"].eq("macro")) &
        (
            legui_df[atlas_col]
            .astype(str)
            .str.contains("Thalamus Proper", case=False, na=False)
        ),
        "elec_label"
    ]
    .astype(str)
    .tolist()
)

# Keep only thalamus contacts that are still present after raw_car channel selection
th_chs_view = [ch for ch in th_chs_view if ch in raw_car.ch_names]

print("\n[VIEWER] Thalamus contacts available:")
print(th_chs_view)

if len(th_chs_view) == 0:
    raise ValueError("No thalamus contacts found in raw_car. Check Atlas_yemi labels.")
viewer_raw = SleepEventViewer(
    raw_car=raw_car,
    raw_sw=raw_sw_view,
    raw_kc=raw_kc,
    raw_sp=raw_sp,
    raw_scalp=raw_org,
    scalp_channel="C4",
    sw_events=sw_events,
    kc_events=kc_events,
    slow_sp=slow_sp,
    fast_sp=fast_sp,
    hypnogram=hypnogram,
    hypno_fs=sf,
    # contacts=None,
    contacts=th_chs_view,
    micro_spikes=micro_spikes,
    micro_marker_size=10,
    micro_region_col="unit_region",
    micro_color_by_region=True,
    micro_rate_bin=0.05,
    show_micro_rate=False,      # remove scaled population FR highlight from micro panel
    show_micro_bursts=True,     # highlight detected PUL/pulvinar bursts instead
    micro_burst_region="PUL",
    micro_burst_params=PUL_VIEWER_BURST_PARAMS,
    micro_burst_color="red",
    micro_burst_lw=3.0,
    mode=event,
    win=7,
    step=5,
    target_fs=None,
    font_size=10,
    x_major=0.5,
    x_minor=0.1,
    y_major=50,
    grid_alpha=0.25,
    fixed_ylim=True,
    sw_color=sw_color,
    kc_color=kc_color,
    slow_sp_color=slow_sp_color,
    fast_sp_color=fast_sp_color
)
plt.show()

#%% Export Events
# Save per-channel summary and final cleaned events
sw_events.to_csv(sw_path, index=False)
kc_events.to_csv(kc_path, index=False)
sp_events.to_csv(sp_path, index=False)

print(f"[SAVE] Slow Waves → {sw_path}")
print(f"[SAVE] K-complexes → {kc_path}")
print(f"[SAVE] Spindles → {sp_path}")

#%% Nature-style summary figure for SW, KC, slow/fast SP
# plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.linewidth": 0.8,
#                      "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.8,
#                      "ytick.major.width": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
# COLORS = {"SW": "#2C3E50", "KC": "#1F77B4", "Slow spindle": "#D4A017", "Fast spindle": "#C0392B", "raw": "0.65"}

# # Filtered signals for figure
# raw_slow_sp_plot = raw_car.copy().filter(l_freq=9, h_freq=12, l_trans_bandwidth=0.5,
#                                         h_trans_bandwidth=1.0, method="fir",
#                                         fir_design="firwin", phase="zero",
#                                         verbose=False)
# raw_fast_sp_plot = raw_car.copy().filter(l_freq=12, h_freq=16, l_trans_bandwidth=0.5,
#                                         h_trans_bandwidth=1.0, method="fir",
#                                         fir_design="firwin", phase="zero",
#                                         verbose=False)

# event_specs = [
#     dict(name="Slow wave", events=sw_events, raw_broad=raw_car, raw_filt=raw_sw_view,
#          channel_col="Channel", center_col="NegPeak", polarity_col=None,
#          tb=1.5, ta=1.5, color=COLORS["SW"], tf_fmin=0.3, tf_fmax=20, tf_win=0.8),

#     dict(name="K-complex", events=kc_events, raw_broad=raw_car, raw_filt=raw_kc,
#          channel_col="Channel", center_col="NegPeak", polarity_col="polarity",
#          tb=2.0, ta=2.0, color=COLORS["KC"], tf_fmin=0.3, tf_fmax=25, tf_win=0.8),

#     dict(name="Slow spindle", events=slow_sp, raw_broad=raw_car, raw_filt=raw_slow_sp_plot,
#          channel_col="Channel", center_col="Peak", polarity_col=None,
#          tb=1.5, ta=1.5, color=COLORS["Slow spindle"], tf_fmin=4, tf_fmax=25, tf_win=0.5),

#     dict(name="Fast spindle", events=fast_sp, raw_broad=raw_car, raw_filt=raw_fast_sp_plot,
#          channel_col="Channel", center_col="Peak", polarity_col=None,
#          tb=1.5, ta=1.5, color=COLORS["Fast spindle"], tf_fmin=4, tf_fmax=25, tf_win=0.5)
# ]

# # Plot figure
# n_rows = len(event_specs)
# fig = plt.figure(figsize=(7.2, 1.55 * n_rows), constrained_layout=False)
# gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.15, 1.15, 1.25], wspace=0.45, hspace=0.75)

# tf_images = []
# for r, spec in enumerate(event_specs):
#     ax_ex = fig.add_subplot(gs[r, 0])
#     rep = _pick_representative_event(events=spec["events"], raw_filt=spec["raw_filt"],
#                                      center_col=spec["center_col"], tb=spec["tb"],
#                                      ta=spec["ta"], channel_col=spec["channel_col"],
#                                      polarity_col=spec["polarity_col"])
#     _plot_example(ax=ax_ex, event_row=rep, raw_broad=spec["raw_broad"], raw_filt=spec["raw_filt"],
#                   center_col=spec["center_col"], tb=spec["tb"], ta=spec["ta"], color=spec["color"],
#                   label=spec["name"], channel_col=spec["channel_col"], polarity_col=spec["polarity_col"])

#     ax_avg = fig.add_subplot(gs[r, 1])
#     _plot_average(ax=ax_avg, events=spec["events"], raw_filt=spec["raw_filt"], center_col=spec["center_col"],
#                   tb=spec["tb"], ta=spec["ta"], color=spec["color"], channel_col=spec["channel_col"],
#                   polarity_col=spec["polarity_col"], max_events=1000)

#     ax_tf = fig.add_subplot(gs[r, 2])
#     im = _plot_tf(ax=ax_tf, events=spec["events"], raw_broad=spec["raw_broad"], center_col=spec["center_col"],
#                   tb=spec["tb"], ta=spec["ta"], fmin=spec["tf_fmin"], fmax=spec["tf_fmax"], nperseg_sec=spec["tf_win"],
#                   title="Power change", channel_col=spec["channel_col"], polarity_col=spec["polarity_col"], max_events=1000)

#     if im is not None:
#         tf_images.append(im)
        
# if len(tf_images) > 0:
#     cax = fig.add_axes([0.92, 0.20, 0.012, 0.60])
#     cb = fig.colorbar(tf_images[-1], cax=cax)
#     cb.set_label("Power change (dB)", fontsize=8)
#     cb.ax.tick_params(labelsize=7)

# fig.suptitle(f"Sleep microevents in subject S{sub}, night {night}",
#              y=1.025, fontsize=8, fontweight="bold")
# fig.subplots_adjust(left=0.08, right=0.90, top=0.94, bottom=0.08)
# # Save
# out_fig_dir = os.path.join(base_dir, "Figures\event_detection")
# pdf_path = os.path.join(out_fig_dir, f"S{sub}_{night}_sleep_events.pdf")
# fig.savefig(pdf_path, format="pdf", bbox_inches="tight", transparent=False)
# # plt.show()
# plt.close(fig)

# plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.linewidth": 0.8,
#                      "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.8,
#                      "ytick.major.width": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
# COLORS = {"SW": "#2C3E50", "KC": "#1F77B4", "Slow spindle": "#D4A017", "Fast spindle": "#C0392B", "raw": "0.65"}

# # Filtered signals for figure
# raw_slow_sp_plot = raw_car.copy().filter(l_freq=9, h_freq=12, l_trans_bandwidth=0.5,
#                                         h_trans_bandwidth=1.0, method="fir",
#                                         fir_design="firwin", phase="zero",
#                                         verbose=False)
# raw_fast_sp_plot = raw_car.copy().filter(l_freq=12, h_freq=16, l_trans_bandwidth=0.5,
#                                         h_trans_bandwidth=1.0, method="fir",
#                                         fir_design="firwin", phase="zero",
#                                         verbose=False)

# event_specs = [
#     dict(name="Slow wave", events=sw_events, raw_broad=raw_car, raw_filt=raw_sw_view,
#          channel_col="Channel", center_col="NegPeak", polarity_col=None,
#          tb=1.5, ta=1.5, color=COLORS["SW"], tf_fmin=0.3, tf_fmax=20, tf_win=0.8),

#     dict(name="K-complex", events=kc_events, raw_broad=raw_car, raw_filt=raw_kc,
#          channel_col="Channel", center_col="NegPeak", polarity_col="polarity",
#          tb=2.0, ta=2.0, color=COLORS["KC"], tf_fmin=0.3, tf_fmax=25, tf_win=0.8),

#     dict(name="Slow spindle", events=slow_sp, raw_broad=raw_car, raw_filt=raw_slow_sp_plot,
#          channel_col="Channel", center_col="Peak", polarity_col=None,
#          tb=1.5, ta=1.5, color=COLORS["Slow spindle"], tf_fmin=4, tf_fmax=25, tf_win=0.5),

#     dict(name="Fast spindle", events=fast_sp, raw_broad=raw_car, raw_filt=raw_fast_sp_plot,
#          channel_col="Channel", center_col="Peak", polarity_col=None,
#          tb=1.5, ta=1.5, color=COLORS["Fast spindle"], tf_fmin=4, tf_fmax=25, tf_win=0.5)
# ]

# # Plot figure
# n_rows = len(event_specs)
# fig = plt.figure(figsize=(7.2, 1.55 * n_rows), constrained_layout=False)
# gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.15, 1.15, 1.25], wspace=0.45, hspace=0.75)

# tf_images = []
# for r, spec in enumerate(event_specs):
#     ax_ex = fig.add_subplot(gs[r, 0])
#     rep = _pick_representative_event(events=spec["events"], raw_filt=spec["raw_filt"],
#                                      center_col=spec["center_col"], tb=spec["tb"],
#                                      ta=spec["ta"], channel_col=spec["channel_col"],
#                                      polarity_col=spec["polarity_col"])
#     _plot_example(ax=ax_ex, event_row=rep, raw_broad=spec["raw_broad"], raw_filt=spec["raw_filt"],
#                   center_col=spec["center_col"], tb=spec["tb"], ta=spec["ta"], color=spec["color"],
#                   label=spec["name"], channel_col=spec["channel_col"], polarity_col=spec["polarity_col"])

#     ax_avg = fig.add_subplot(gs[r, 1])
#     _plot_average(ax=ax_avg, events=spec["events"], raw_filt=spec["raw_filt"], center_col=spec["center_col"],
#                   tb=spec["tb"], ta=spec["ta"], color=spec["color"], channel_col=spec["channel_col"],
#                   polarity_col=spec["polarity_col"], max_events=1000)

#     ax_tf = fig.add_subplot(gs[r, 2])
#     im = _plot_tf(ax=ax_tf, events=spec["events"], raw_broad=spec["raw_broad"], center_col=spec["center_col"],
#                   tb=spec["tb"], ta=spec["ta"], fmin=spec["tf_fmin"], fmax=spec["tf_fmax"], nperseg_sec=spec["tf_win"],
#                   title="Power change", channel_col=spec["channel_col"], polarity_col=spec["polarity_col"], max_events=1000)

#     if im is not None:
#         tf_images.append(im)
        
# if len(tf_images) > 0:
#     cax = fig.add_axes([0.92, 0.20, 0.012, 0.60])
#     cb = fig.colorbar(tf_images[-1], cax=cax)
#     cb.set_label("Power change (dB)", fontsize=8)
#     cb.ax.tick_params(labelsize=7)

# fig.suptitle(f"Sleep microevents in subject S{sub}, night {night}",
#              y=1.025, fontsize=8, fontweight="bold")
# fig.subplots_adjust(left=0.08, right=0.90, top=0.94, bottom=0.08)
# # Save
# out_fig_dir = os.path.join(base_dir, "Figures\event_detection")
# pdf_path = os.path.join(out_fig_dir, f"S{sub}_{night}_sleep_events.pdf")
# fig.savefig(pdf_path, format="pdf", bbox_inches="tight", transparent=False)
# # plt.show()
# plt.close(fig)

