"""
EEG/SEEG Preprocessing for Large Recordings (New Version)
Rodrigo Dalvit
-------------------------------------------------------

This script preprocesses large-scale intracranial (sEEG) and scalp EEG
recordings stored as multiple MATLAB v7.3 `.mat` files (one channel per file)
and converts them into MNE-compatible `.fif` format. It is optimized for
high-memory recordings that cannot be processed as a single dataset.

Main Steps:
1. Iteratively load each `.mat` file using `hdf5storage`
2. Extract and merge channels with subject-specific metadata
3. Apply notch filtering, resampling, and re-referencing (CAR and bipolar)
4. Select accepted macro and physiological channels (EEG, EOG, EMG, ECG)
5. Export CAR and bipolar datasets as `.fif` files for MNE processing
"""

#%% Libraries
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
import mne
from tqdm import tqdm
import datetime
if not hasattr(np, "unicode_"):
    np.unicode_ = np.str_
import hdf5storage
from mne.preprocessing import annotate_amplitude
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Patch

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Helpers
def plot_combined_psd_notch_qc(
    raw_before,
    raw_after,
    fmin=0,
    fmax=125,
    variability="sd",   # "sd", "sem", or "percentile"
    max_duration_sec=None,
    picks_type="macro", # "macro", "eeg_seeg", or "all"
    alpha_lines=0.18,
    out_file=None
):
    """
    One combined PSD QC figure:

        Panel 1: all channel PSDs before notch
        Panel 2: all channel PSDs after notch
        Panel 3: mean before vs after with variability band

    PSDs are plotted in dB for easier visual comparison.
    """

    rb = raw_before.copy()
    ra = raw_after.copy()

    # Optional crop for speed
    if max_duration_sec is not None:
        tmax = min(max_duration_sec, rb.times[-1], ra.times[-1])
        rb.crop(tmin=0, tmax=tmax)
        ra.crop(tmin=0, tmax=tmax)

    # Channel selection
    if picks_type == "macro":
        picks = mne.pick_types(
            rb.info,
            eeg=False,
            seeg=True,
            ecog=True,
            eog=False,
            ecg=False,
            emg=False,
            stim=False,
            misc=False,
            exclude=[]
        )

    elif picks_type == "eeg_seeg":
        picks = mne.pick_types(
            rb.info,
            eeg=True,
            seeg=True,
            ecog=True,
            eog=False,
            ecg=False,
            emg=False,
            stim=False,
            misc=False,
            exclude=[]
        )

    elif picks_type == "all":
        picks = np.arange(len(rb.ch_names))

    else:
        raise ValueError("picks_type must be 'macro', 'eeg_seeg', or 'all'.")

    if len(picks) == 0:
        raise RuntimeError("No channels found for selected picks_type.")

    print(f"Number of channels used for PSD QC: {len(picks)}")

    sfreq = rb.info["sfreq"]
    n_fft = int(sfreq * 4)

    # Compute PSD before notch
    psd_before = rb.compute_psd(
        method="welch",
        fmin=fmin,
        fmax=fmax,
        picks=picks,
        n_fft=n_fft,
        n_per_seg=n_fft,
        n_overlap=n_fft // 2,
        verbose=False
    )

    # Compute PSD after notch
    psd_after = ra.compute_psd(
        method="welch",
        fmin=fmin,
        fmax=fmax,
        picks=picks,
        n_fft=n_fft,
        n_per_seg=n_fft,
        n_overlap=n_fft // 2,
        verbose=False
    )

    psds_before, freqs = psd_before.get_data(return_freqs=True)
    psds_after, _ = psd_after.get_data(return_freqs=True)

    # Convert to dB
    eps = np.finfo(float).tiny
    psds_before_db = 10 * np.log10(psds_before + eps)
    psds_after_db = 10 * np.log10(psds_after + eps)

    mean_before = np.mean(psds_before_db, axis=0)
    mean_after = np.mean(psds_after_db, axis=0)

    if variability == "sd":
        lower_before = mean_before - np.std(psds_before_db, axis=0)
        upper_before = mean_before + np.std(psds_before_db, axis=0)

        lower_after = mean_after - np.std(psds_after_db, axis=0)
        upper_after = mean_after + np.std(psds_after_db, axis=0)

        var_label = "mean ± SD"

    elif variability == "sem":
        sem_before = np.std(psds_before_db, axis=0) / np.sqrt(psds_before_db.shape[0])
        sem_after = np.std(psds_after_db, axis=0) / np.sqrt(psds_after_db.shape[0])

        lower_before = mean_before - sem_before
        upper_before = mean_before + sem_before

        lower_after = mean_after - sem_after
        upper_after = mean_after + sem_after

        var_label = "mean ± SEM"

    elif variability == "percentile":
        lower_before = np.percentile(psds_before_db, 5, axis=0)
        upper_before = np.percentile(psds_before_db, 95, axis=0)

        lower_after = np.percentile(psds_after_db, 5, axis=0)
        upper_after = np.percentile(psds_after_db, 95, axis=0)

        var_label = "mean with 5–95% channel range"

    else:
        raise ValueError("variability must be 'sd', 'sem', or 'percentile'.")

    # ----------------------------
    # Plot
    # ----------------------------
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1.2, 1.4]}
    )

    ax_before, ax_after, ax_summary = axes

    # Panel 1: all before-notch PSDs
    for i in range(psds_before_db.shape[0]):
        ax_before.plot(
            freqs,
            psds_before_db[i],
            color="black",
            alpha=alpha_lines,
            linewidth=0.7
        )

    ax_before.plot(
        freqs,
        mean_before,
        color="red",
        linewidth=2.0,
        label="Mean PSD"
    )

    ax_before.set_title(f"All channel PSDs BEFORE notch filter (n={len(picks)})")
    ax_before.set_ylabel("PSD (dB)")
    ax_before.legend(frameon=False)

    # Panel 2: all after-notch PSDs
    for i in range(psds_after_db.shape[0]):
        ax_after.plot(
            freqs,
            psds_after_db[i],
            color="black",
            alpha=alpha_lines,
            linewidth=0.7
        )

    ax_after.plot(
        freqs,
        mean_after,
        color="red",
        linewidth=2.0,
        label="Mean PSD"
    )

    ax_after.set_title(f"All channel PSDs AFTER notch filter (n={len(picks)})")
    ax_after.set_ylabel("PSD (dB)")
    ax_after.legend(frameon=False)

    # Panel 3: summary before vs after, like your old plot_full_psd_before_after()
    ax_summary.plot(
        freqs,
        mean_before,
        label=f"Before notch: {var_label}",
        linewidth=1.8
    )

    ax_summary.fill_between(
        freqs,
        lower_before,
        upper_before,
        alpha=0.20
    )

    ax_summary.plot(
        freqs,
        mean_after,
        label=f"After notch: {var_label}",
        linewidth=1.8
    )

    ax_summary.fill_between(
        freqs,
        lower_after,
        upper_after,
        alpha=0.20
    )

    ax_summary.axvline(60, linestyle="--", alpha=0.6)
    ax_summary.axvline(120, linestyle="--", alpha=0.6)
    ax_summary.set_title("Mean PSD before vs after notch filter")
    ax_summary.set_xlabel("Frequency (Hz)")
    ax_summary.set_ylabel("PSD (dB)")
    ax_summary.legend(frameon=False)

    for ax in axes:
        ax.set_xlim(fmin, fmax)

    plt.tight_layout()

    if out_file is not None:
        fig.savefig(out_file, dpi=300, bbox_inches="tight")

    plt.show()

    return fig

def load_hypnogram_vector(potato_path, raw):
    """
    Load one-column numeric hypnogram:
    -1 = Artifact
     0 = Wake
     1 = N1
     2 = N2
     3 = N3
     4 = REM

    Returns hypnogram vector and its sampling frequency.
    """

    hyp = np.loadtxt(potato_path, delimiter=",")
    hyp = np.asarray(hyp).squeeze()

    if hyp.ndim != 1:
        raise ValueError(f"Hypnogram must be one column/vector. Shape found: {hyp.shape}")

    raw_duration = float(raw.times[-1])

    # Case 1: sample-wise hypnogram
    if abs(len(hyp) - raw.n_times) < raw.info["sfreq"]:
        hypno_fs = float(raw.info["sfreq"])

    # Case 2: epoch-wise hypnogram
    else:
        hypno_fs = len(hyp) / raw_duration

    return hyp.astype(float), hypno_fs

def flag_windows_to_spans(win_df, flag_col):
    """
    Convert consecutive flagged 5-s windows into longer spans.
    This avoids drawing thousands of tiny axvspan regions.
    """

    if win_df is None or len(win_df) == 0 or flag_col not in win_df.columns:
        return []

    df = win_df.loc[win_df[flag_col]].copy()

    if len(df) == 0:
        return []

    df = df.sort_values("start_sec").reset_index(drop=True)

    spans = []
    start = float(df.loc[0, "start_sec"])
    end = float(df.loc[0, "end_sec"])

    for i in range(1, len(df)):
        s = float(df.loc[i, "start_sec"])
        e = float(df.loc[i, "end_sec"])

        # Consecutive or overlapping windows
        if s <= end + 1e-6:
            end = max(end, e)
        else:
            spans.append((start, end))
            start, end = s, e

    spans.append((start, end))

    return spans

def plot_channel_qc_fullnight_decision(
    raw_obj,
    ch,
    win_df,
    hypnogram=None,
    hypno_fs=None,
    max_eeg_points=150000
):
    sf = float(raw_obj.info["sfreq"])
    raw_duration = float(raw_obj.times[-1])

    decision = {"value": None}

    # ----------------------------
    # Load full EEG/LFP trace
    # ----------------------------
    x_uV = raw_obj.get_data(picks=[ch])[0] * 1e6
    t = np.arange(len(x_uV)) / sf

    # Downsample only for plotting
    if len(t) > max_eeg_points:
        step = int(np.ceil(len(t) / max_eeg_points))
        t_plot = t[::step]
        x_plot = x_uV[::step]
    else:
        t_plot = t
        x_plot = x_uV

    # ----------------------------
    # Figure
    # ----------------------------
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(18, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 4]}
    )

    # Leave space for buttons
    plt.subplots_adjust(bottom=0.16)

    ax_hyp, ax_raw = axes

    # ----------------------------
    # Stage color settings
    # ----------------------------
    stage_colors = {
        -1: "#FADBD8",  # Artifact, light red
         0: "#D6EAF8",  # Wake/REM, light blue
         1: "#FCF3CF",  # N1, light yellow
         2: "#FAD7A0",  # N2, light orange
         3: "#F8C471",  # N3, slightly stronger orange
    }

    # ----------------------------
    # Top: full hypnogram
    # ----------------------------
    if hypnogram is not None and hypno_fs is not None:
        stage_spans = vector_to_stage_spans(
            hypnogram=hypnogram,
            hypno_fs=hypno_fs,
            raw_duration=raw_duration
        )

        # Shaded sleep-stage background
        for _, r in stage_spans.iterrows():
            stage_qc = int(r["stage_qc"])
            ax_hyp.axvspan(
                r["start_sec"],
                r["end_sec"],
                color=stage_colors.get(stage_qc, "0.9"),
                alpha=0.85,
                linewidth=0
            )

        # Also draw a thin step line to show stage transitions
        hyp = np.asarray(hypnogram, dtype=float)
        th = np.arange(len(hyp)) / float(hypno_fs)

        keep = th <= raw_duration
        th = th[keep]
        hyp = hyp[keep]

        hyp_qc = np.array([qc_stage_code(x) for x in hyp], dtype=float)

        # Downsample plotted step if sample-wise
        max_hypno_points = 500000
        if len(th) > max_hypno_points:
            step_h = int(np.ceil(len(th) / max_hypno_points))
            th_plot = th[::step_h]
            hyp_plot = hyp_qc[::step_h]
        else:
            th_plot = th
            hyp_plot = hyp_qc

        ax_hyp.step(
            th_plot,
            hyp_plot,
            where="post",
            linewidth=0.9,
            color="black"
        )

        ax_hyp.set_ylim(-1.5, 3.5)
        ax_hyp.set_yticks([-1, 0, 1, 2, 3])
        ax_hyp.set_yticklabels(["Artifact", "Wake/REM", "N1", "N2", "N3"])
        ax_hyp.set_ylabel("Stage")

        stage_legend = [
            Patch(facecolor=stage_colors[-1], label="Artifact"),
            Patch(facecolor=stage_colors[0], label="Wake/REM"),
            Patch(facecolor=stage_colors[1], label="N1"),
            Patch(facecolor=stage_colors[2], label="N2"),
            Patch(facecolor=stage_colors[3], label="N3"),
        ]

        ax_hyp.legend(
            handles=stage_legend,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.02),
            ncol=5,
            fontsize=8,
            frameon=False,
            borderaxespad=0
        )

    else:
        ax_hyp.text(
            0.5,
            0.5,
            "No hypnogram available",
            ha="center",
            va="center",
            transform=ax_hyp.transAxes
        )
        ax_hyp.set_yticks([])

    ax_hyp.set_title(f"{ch} | full-night pre-CAR QC")

    # ----------------------------
    # Bottom: full raw trace
    # ----------------------------
    ax_raw.plot(t_plot, x_plot, linewidth=0.4, color="black")
    ax_raw.axhline(0, linewidth=0.7, color="0.5")

    # Highlight flat / low / high amplitude spans
    flat_spans = flag_windows_to_spans(win_df, "flag_flat_win")
    low_spans = flag_windows_to_spans(win_df, "flag_low_amp_win")

    used_labels = set()

    for a, b in low_spans:
        label = "Low amplitude" if "low" not in used_labels else None
        ax_raw.axvspan(a, b, alpha=0.22, color="orange", label=label)
        used_labels.add("low")

    for a, b in flat_spans:
        label = "Flat" if "flat" not in used_labels else None
        ax_raw.axvspan(a, b, alpha=0.24, color="blue", label=label)
        used_labels.add("flat")
 
    # Red shade now means actual signal crossing ±500 µV
    PHYS_LIMIT_UV = 500    
    high_mask = np.abs(x_uV) > PHYS_LIMIT_UV    
    high_spans = boolean_mask_to_spans(
        t=t,
        mask=high_mask,
        min_duration_sec=0.0,
        merge_gap_sec=0.05
    )    
    for a, b in high_spans:
        label = "Signal > ±500 µV" if "high" not in used_labels else None
        ax_raw.axvspan(
            a,
            b,
            alpha=0.22,
            color="red",
            label=label
        )
        used_labels.add("high")
    
    # Fixed display range and physiological reference limits
    DISPLAY_YLIM_UV = 750
    PHYS_LIMIT_UV = 500
    
    ax_raw.set_ylim(-DISPLAY_YLIM_UV, DISPLAY_YLIM_UV)
    
    # Horizontal dashed red lines at ±500 µV
    ax_raw.axhline(
        PHYS_LIMIT_UV,
        color="red",
        linestyle="--",
        linewidth=1.0,
        alpha=0.9,
        zorder=5,
        label="+500 µV reference"
    )
    
    ax_raw.axhline(
        -PHYS_LIMIT_UV,
        color="red",
        linestyle="--",
        linewidth=1.0,
        alpha=0.9,
        zorder=5,
        label="-500 µV reference"
    )
    
    # Optional label on the plot
    ax_raw.text(
        0.99,
        0.92,
        f"±{PHYS_LIMIT_UV} µV reference",
        transform=ax_raw.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="red",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
    )

    ax_raw.set_ylabel("Amplitude (µV)")
    ax_raw.set_xlabel("Time from recording start (s)")
    ax_raw.set_xlim(0, raw_duration)

    if len(used_labels) > 0:
        ax_raw.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.02),
            ncol=3,
            fontsize=8,
            frameon=False,
            borderaxespad=0
        )

    # ----------------------------
    # Embedded buttons
    # ----------------------------
    ax_exclude = plt.axes([0.30, 0.035, 0.12, 0.06])
    ax_keep = plt.axes([0.45, 0.035, 0.12, 0.06])
    ax_stop = plt.axes([0.60, 0.035, 0.12, 0.06])

    btn_exclude = Button(ax_exclude, "Exclude")
    btn_keep = Button(ax_keep, "Keep")
    btn_stop = Button(ax_stop, "Stop")

    def _exclude(event):
        decision["value"] = "exclude"
        plt.close(fig)

    def _keep(event):
        decision["value"] = "keep"
        plt.close(fig)

    def _stop(event):
        decision["value"] = "stop"
        plt.close(fig)

    btn_exclude.on_clicked(_exclude)
    btn_keep.on_clicked(_keep)
    btn_stop.on_clicked(_stop)

    plt.show(block=True)

    # If the user closes the window without clicking, default to keep
    if decision["value"] is None:
        decision["value"] = "keep"

    return decision["value"]

def qc_stage_code(stage):

    if not np.isfinite(stage):
        return np.nan

    stage = int(stage)

    if stage == -1:
        return -1
    elif stage in (0, 4):
        return 0
    elif stage == 1:
        return 1
    elif stage == 2:
        return 2
    elif stage == 3:
        return 3
    else:
        return np.nan

def vector_to_stage_spans(hypnogram, hypno_fs, raw_duration):
    """
    Convert full hypnogram vector into continuous spans after merging Wake/REM.
    This keeps the full-night information but avoids drawing one object per sample.
    """

    hyp = np.asarray(hypnogram, dtype=float)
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

        start_sec = s_idx / float(hypno_fs)
        end_sec = e_idx / float(hypno_fs)

        rows.append({
            "start_sec": max(0, start_sec),
            "end_sec": min(raw_duration, end_sec),
            "stage_qc": int(stage_qc)
        })

    return pd.DataFrame(rows)

def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 0 else (np.nanstd(x) if np.nanstd(x) > 0 else 1.0)
    return (x - med) / scale

def compute_channel_qc_windows(
    raw_obj,
    ch,
    win_sec=5,
    flat_thr_uV=1.0,
    low_thr_uV=1.0,
    high_thr_uV=500.0
):
    sf = raw_obj.info["sfreq"]
    win_samp = int(win_sec * sf)

    x_uV = raw_obj.get_data(picks=[ch])[0] * 1e6

    n_win = len(x_uV) // win_samp

    if n_win < 1:
        raise ValueError(f"Signal too short for {win_sec}-s windows: {ch}")

    x_trim = x_uV[:n_win * win_samp]
    x_win = x_trim.reshape(n_win, win_samp)

    win_amp_uV = (
        np.percentile(x_win, 99, axis=1) -
        np.percentile(x_win, 1, axis=1)
    )

    win_mad_uV = np.median(
        np.abs(x_win - np.median(x_win, axis=1, keepdims=True)),
        axis=1
    )

    start_sec = np.arange(n_win) * win_sec
    end_sec = start_sec + win_sec

    out = pd.DataFrame({
        "channel": ch,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "win_amp_uV": win_amp_uV,
        "win_mad_uV": win_mad_uV
    })

    out["flag_flat_win"] = out["win_amp_uV"] < flat_thr_uV
    out["flag_low_amp_win"] = out["win_amp_uV"] < low_thr_uV
    out["flag_high_amp_win"] = out["win_amp_uV"] > high_thr_uV

    return out

def boolean_mask_to_spans(t, mask, min_duration_sec=0.0, merge_gap_sec=0.05):
    """
    Convert a boolean mask into time spans.

    t: time vector in seconds
    mask: True where the signal exceeds the threshold
    """

    t = np.asarray(t)
    mask = np.asarray(mask, dtype=bool)

    if len(t) == 0 or len(mask) == 0 or not np.any(mask):
        return []

    idx = np.where(mask)[0]
    breaks = np.where(np.diff(idx) > 1)[0]

    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]

    spans = []

    for s, e in zip(starts, ends):
        start_t = float(t[s])
        end_t = float(t[e])

        if end_t - start_t >= min_duration_sec:
            spans.append((start_t, end_t))

    if len(spans) == 0:
        return []

    merged = [spans[0]]

    for start_t, end_t in spans[1:]:
        prev_start, prev_end = merged[-1]

        if start_t - prev_end <= merge_gap_sec:
            merged[-1] = (prev_start, end_t)
        else:
            merged.append((start_t, end_t))

    return merged

def make_stage_sample_mask(raw_obj, hypnogram, hypno_fs, target_stages=(2, 3)):
    """
    Create a sample-level boolean mask for selected sleep stages.

    target_stages:
        2 = N2
        3 = N3
    """

    raw_duration = float(raw_obj.times[-1])

    spans = vector_to_stage_spans(
        hypnogram=hypnogram,
        hypno_fs=hypno_fs,
        raw_duration=raw_duration
    )

    t = np.arange(raw_obj.n_times) / float(raw_obj.info["sfreq"])

    mask = np.zeros(raw_obj.n_times, dtype=bool)

    stage_spans = spans.loc[
        spans["stage_qc"].isin(target_stages)
    ].copy()

    for _, r in stage_spans.iterrows():
        mask |= (
            (t >= float(r["start_sec"])) &
            (t < float(r["end_sec"]))
        )

    return mask, spans

def join_candidate_reasons(row):
    def is_true(x):
        return pd.notna(x) and bool(x)
    reasons = []
    if is_true(row.get("flag_flat", False)):
        reasons.append("flat/dead")
    if is_true(row.get("flag_low_amp", False)):
        reasons.append("low amplitude robust-z")
    if is_true(row.get("flag_high_amp", False)):
        reasons.append("high amplitude robust-z")
    if is_true(row.get("flag_repeated_or_clustered_high_amp_n23", False)):
        reasons.append("repeated/clustered ±500 µV during N2/N3")
    if len(reasons) == 0:
        return "not candidate"
    return "; ".join(reasons)

#%% Parameters

# os._exit(0)

sub = '16'
night = '1'
main_path = r'D:\sleep_data'
dir_path = f'{main_path}\sub0{sub}\sleep_{night}\Macro'
dictionary_path = f'{main_path}/electrodes/Subject{sub}_dictionary.xlsx'
legui_path = f'{main_path}\electrodes\Subject{sub}_electrodes.csv'
potato_path = rf'{main_path}\hypnograms\S{sub}_{night}_potatogram.csv'

save_path = rf'{main_path}\fif\S{sub}_{night}.fif'
# save_path_bipolar = rf'D:\sleep_data\fif\S{sub}_{night}_bip.fif'

# for NWB
save_mat_dir = rf'{main_path}\sub0{sub}\sleep_{night}\Macro_resampled_notched'
os.makedirs(save_mat_dir, exist_ok=True)

sampling_freq = 256

#%% Convert MAT to MNE Object
ch_dictionary = pd.read_excel(dictionary_path)
channel_map = {'macro' : 'seeg',
               'scalp' : 'eeg',
               'ecg' : 'ecg',
               'emg' : 'emg',
               'eog' : 'eog',
               'micro' : 'misc',
               'ttl' : 'stim',
               'vitals' : 'bio',
               'empty' : 'misc'}

channel_numbers_in_raw = []
source_files_in_raw = []
channel_names_in_raw = []
for channel in tqdm(os.listdir(dir_path)):
    # Load Data
    file_path = os.path.join(dir_path, channel)
    data = hdf5storage.loadmat(file_path)
    # Convert uV to V
    time_series = data['time_series'] * 1e-6
    # Channel Name
    if "Channel" in channel.split('_')[1].split('.')[0]:
        ch_num = int(channel.split('_')[1].split('.')[0].split("Channel")[1])
    elif "Macro" in channel.split('_')[2].split('.')[0]:
        ch_num = int(channel.split('_')[2].split('.')[0].split("Macro")[1])
    else:
        raise ValueError(f"Unknown file format: {channel}")
    channel_numbers_in_raw.append(ch_num)
    source_files_in_raw.append(channel)
    ch_name = ch_dictionary.loc[ch_dictionary['number'] == ch_num, 'name'].tolist()
    if len(ch_name) != 1:
        raise ValueError(f"Could not uniquely map channel number {ch_num} to a channel name.")    
    channel_names_in_raw.append(ch_name[0])
    # Channel Type
    ch_type = ch_dictionary.loc[ch_dictionary['number'] == ch_num, 'type'].tolist()[0]
    ch_type = channel_map[ch_type]
    # Sampling Frequency
    sfreq = data['meta_data']['sampling_rate'].astype(np.int64)[0][0][0]
    # Start Time
    raw_time = data['meta_data']['time_stamp'][0][0][0][0].astype(np.int64)
    time_start = datetime.datetime(raw_time[0], raw_time[1], raw_time[3], 
                                   raw_time[4], raw_time[5], raw_time[6], 
                                   raw_time[7], tzinfo = datetime.timezone.utc)
    # Create Raw object
    info = mne.create_info(ch_names = ch_name,
                           sfreq = sfreq,
                           ch_types = ch_type)
    single_raw = mne.io.RawArray(data = time_series,
                          info = info)
    single_raw.set_meas_date(time_start)
    # Crop start and stop times (optional)
    if ('tmin' in locals() or 'tmin' in globals()):
        tmin = (tmin - time_start).total_seconds()
        tmax = (tmax - time_start).total_seconds()
        single_raw.crop(tmin = tmin, tmax = tmax)
    # Decimate (automatic bandpass to Nyquist frequency)
    single_raw.resample(sfreq = sampling_freq)
    # Concatenate channels
    if ('raw' in locals() or 'raw' in globals()):
        raw.add_channels([single_raw])
    else:
        raw = single_raw.copy()

#%% Apply LeGUI/localization selection BEFORE PSD and QC
print("\nApplying LeGUI/localization channel selection before PSD/QC...")
print("Original raw channel count:", len(raw.ch_names))
legui_df = pd.read_csv(legui_path)
# Macro channels accepted/localized by LeGUI
legui_macro_good = legui_df.loc[
    (legui_df["region_type"].isin(["Gray", "White"])) &
    (legui_df["type"] == "macro"),
    "elec_label"
].astype(str).to_list()
# Physiological/scalp channels to keep
other_channels = ch_dictionary.loc[
    ch_dictionary["type"].isin(["scalp", "emg", "eog", "ecg"]),
    "name"
].astype(str).to_list()
# Final channels allowed to remain before filtering/QC
keep_channels = legui_macro_good + other_channels
# Keep only channels that actually exist in raw
keep_channels = [
    ch for ch in keep_channels
    if ch in raw.ch_names
]
# Useful diagnostics
raw_macro_all = ch_dictionary.loc[
    ch_dictionary["type"] == "macro",
    "name"
].astype(str).to_list()
raw_macro_present = [
    ch for ch in raw_macro_all
    if ch in raw.ch_names
]
macro_present_but_not_legui = [
    ch for ch in raw_macro_present
    if ch not in legui_macro_good
]
legui_missing_from_raw = [
    ch for ch in legui_macro_good
    if ch not in raw.ch_names
]
print("Macro channels present in raw:", len(raw_macro_present))
print("Macro channels accepted by LeGUI:", len(legui_macro_good))
print("Accepted LeGUI macro channels present in raw:", len([ch for ch in legui_macro_good if ch in raw.ch_names]))
print("Macro channels present but NOT accepted/localized by LeGUI:", len(macro_present_but_not_legui))
print(macro_present_but_not_legui)
print("LeGUI macro channels missing from raw:", len(legui_missing_from_raw))
print(legui_missing_from_raw)
# Now subset raw before PSD, notch check, and QC
raw = raw.pick_channels(keep_channels)
print("Channel count after LeGUI/localization selection:", len(raw.ch_names))
print(raw.ch_names)

#%% Filter + PSD before/after notch
# # Bandpass filter 
# (Note that the .NS3 files already had
#  an 0.3 - 500 Hz filter applied at 
#  the hardware level)

# Folder to save PSD figures
psd_dir = rf'D:\sleep_data\psd_check\S{sub}_{night}'
os.makedirs(psd_dir, exist_ok=True)

# Copy raw BEFORE notch
raw_before_notch = raw.copy()

# Define notch frequencies
notch_freqs = np.arange(60, sampling_freq / 2, 60)
print("Notch frequencies:", notch_freqs)

# Apply notch filter
raw.notch_filter(notch_freqs, n_jobs=-1)

# Copy raw AFTER notch
raw_after_notch = raw.copy()

plot_combined_psd_notch_qc(
    raw_before=raw_before_notch,
    raw_after=raw_after_notch,
    fmin=0,
    fmax=45,
    variability="sd",       # "sd", "sem", or "percentile"
    max_duration_sec=None,
    picks_type="macro",     # "macro", "eeg_seeg", or "all"
    alpha_lines=0.15,
    out_file=os.path.join(psd_dir, "PSD_combined_before_after_notch.png")
)

del raw_before_notch
del raw_after_notch

import gc
gc.collect()

#%% Save resampled + notch-filtered channels as MAT files using channel numbers
channel_metadata_df = pd.DataFrame({
    "ch_name": channel_names_in_raw,
    "channel_number": channel_numbers_in_raw,
    "source_file": source_files_in_raw
})
# Keep only channels that survived LeGUI/localization selection
channel_metadata_df = channel_metadata_df[
    channel_metadata_df["ch_name"].isin(raw.ch_names)
].copy()
for _, row in channel_metadata_df.iterrows():
    ch_name = row["ch_name"]
    ch_num = row["channel_number"]
    source_file = row["source_file"]
    ch_data = raw.get_data(picks=[ch_name])  # volts
    ch_data_uv = ch_data * 1e6
    out_path = os.path.join(
        save_mat_dir,
        f'S0{sub}_sleep{night}_Macro{ch_num}.mat'
    )
    mat_out = {
        'time_series': ch_data_uv,
        'channel_number': ch_num,
        'ch_name': ch_name,
        'sfreq': raw.info['sfreq'],
        'notch_freqs': np.arange(60, sampling_freq/2, 60),
        'units': 'uV',
        'source_file': source_file,
        'subject': sub,
        'night': night
    }
    hdf5storage.savemat(
        out_path,
        mat_out,
        format='7.3'
    )
print(f'Saved resampled + notch-filtered MAT files to: {save_mat_dir}')

#%% First-pass bad-channel QC
# Goal: identify obvious flat/dead/extremely noisy macro channels
# before they contaminate the common average reference.

# Macro channels present in raw
macro_ref_all = ch_dictionary[ch_dictionary['type'] == 'macro']['name'].astype(str).to_list()
macro_ref_all = [ch for ch in macro_ref_all if ch in raw.ch_names]

# Work only on macro channels for this first-pass QC
raw_macro = raw.copy().pick_channels(macro_ref_all)

# 1) Flat/dead channel detector
flat_annotations, flat_channels = annotate_amplitude(
    raw=raw_macro,
    peak=None,
    flat=1e-8,          # 1e-8 V = 0.01 µV
    bad_percent=95, # channel flat for 95% of the time
    min_duration=5 # flat segment lasting 5s
)

flat_channels = list(flat_channels)

# Load hypnogram/potatogram BEFORE amplitude QC
try:
    hypnogram, hypno_fs = load_hypnogram_vector(potato_path, raw_macro)

    print(f"Loaded numeric hypnogram: {potato_path}")
    print(f"Hypnogram length: {len(hypnogram)}")
    print(f"Hypnogram fs: {hypno_fs:.4f} Hz")
    print(pd.Series(hypnogram).value_counts(dropna=False).sort_index())

    n23_mask, n23_spans = make_stage_sample_mask(
        raw_obj=raw_macro,
        hypnogram=hypnogram,
        hypno_fs=hypno_fs,
        target_stages=(2, 3)
    )

    n23_duration_min = n23_mask.sum() / raw_macro.info["sfreq"] / 60
    print(f"N2/N3 duration available for QC: {n23_duration_min:.2f} min")

    if n23_mask.sum() == 0:
        raise RuntimeError("No N2/N3 samples found. Check hypnogram coding.")

except Exception as e:
    print(f"Could not load/use hypnogram for N2/N3 QC: {e}")
    raise
    
# 2) Amplitude-based detector using ONLY N2/N3 samples
amp_rows = []
for ch in raw_macro.ch_names:
    x_uV = raw_macro.get_data(picks=[ch])[0] * 1e6
    # Use only N2/N3 samples
    x_n23_uV = x_uV[n23_mask]
    amp_range_n23 = (
        np.percentile(x_n23_uV, 99) -
        np.percentile(x_n23_uV, 1)
    )
    mad_n23 = np.median(
        np.abs(x_n23_uV - np.median(x_n23_uV))
    )
    # Direct ±500 µV burden during N2/N3
    ABS_LIMIT_UV = 500.0
    N23_WIN_SEC = 1.0    
    sf = float(raw_macro.info["sfreq"])
    win_samp = int(N23_WIN_SEC * sf)    
    # Sample-level burden
    n23_sample_frac_over_500 = np.mean(np.abs(x_n23_uV) > ABS_LIMIT_UV)
    n23_n_samples_over_500 = int(np.sum(np.abs(x_n23_uV) > ABS_LIMIT_UV))
    max_abs_n23 = np.nanmax(np.abs(x_n23_uV))    
    # Window-level burden using only N2/N3 samples as a continuous vector
    n_win_n23 = len(x_n23_uV) // win_samp    
    if n_win_n23 > 0:
        x_n23_trim = x_n23_uV[:n_win_n23 * win_samp]
        x_n23_win = x_n23_trim.reshape(n_win_n23, win_samp)    
        # For each 1-s N2/N3 window: fraction of samples exceeding ±500 µV
        win_frac_over_500 = np.mean(np.abs(x_n23_win) > ABS_LIMIT_UV, axis=1)        
        # A bad 1-s window = at least 5% of samples exceed ±500 µV
        # At 256 Hz, 5% is about 13 samples.
        BAD_WIN_MIN_FRAC_OVER_500 = 0.03  
        bad_n23_win = win_frac_over_500 >= BAD_WIN_MIN_FRAC_OVER_500
        n23_n_high_windows = int(np.sum(bad_n23_win))
        n23_high_win_frac = np.mean(bad_n23_win)
        n23_max_frac_over_500_in_win = np.max(win_frac_over_500)    
        # Cluster metric: longest consecutive run of bad 1-s windows
        if np.any(bad_n23_win):
            idx = np.where(bad_n23_win)[0]
            breaks = np.where(np.diff(idx) > 1)[0]
            run_starts = np.r_[idx[0], idx[breaks + 1]]
            run_ends = np.r_[idx[breaks], idx[-1]]
            run_lengths = run_ends - run_starts + 1
            n23_max_consecutive_high_windows = int(np.max(run_lengths))
        else:
            n23_max_consecutive_high_windows = 0    
    else:
        n23_n_high_windows = 0
        n23_high_win_frac = 0.0
        n23_max_frac_over_500_in_win = 0.0
        n23_max_consecutive_high_windows = 0
    amp_rows.append({
        "channel": ch,    
        # Keep these names so the rest of your code still works,
        # but now they mean N2/N3-only metrics
        "amp_range_uV": amp_range_n23,
        "mad_uV": mad_n23,    
        # Explicit N2/N3 summary metrics
        "amp_range_n23_uV": amp_range_n23,
        "mad_n23_uV": mad_n23,
        "max_abs_n23_uV": max_abs_n23,    
        # New burden metrics
        "n23_sample_frac_over_500uV": n23_sample_frac_over_500,
        "n23_n_samples_over_500uV": n23_n_samples_over_500,
        "n23_n_high_1s_windows": n23_n_high_windows,
        "n23_high_1s_window_frac": n23_high_win_frac,
        "n23_max_frac_over_500uV_in_1s_window": n23_max_frac_over_500_in_win,
        "n23_max_consecutive_high_1s_windows": n23_max_consecutive_high_windows
    })
    del x_uV
    del x_n23_uV
amp_df = pd.DataFrame(amp_rows)
amp_df["amp_rz"] = robust_z(amp_df["amp_range_uV"].values)
amp_df["mad_rz"] = robust_z(amp_df["mad_uV"].values)

# Conservative first-pass rules
cutoff = 2
low_amp_channels = amp_df.loc[
    (amp_df["amp_rz"] < -cutoff) | (amp_df["mad_rz"] < -cutoff),
    "channel"
].tolist()

high_amp_channels = amp_df.loc[
    (amp_df["amp_rz"] > cutoff) | (amp_df["mad_rz"] > cutoff),
    "channel"
].tolist()
# Channels with repeated ±500 µV exceedance during N2/N3
N23_MIN_HIGH_WINDOWS = 30          # at least 30 bad 1-s windows
N23_MIN_HIGH_WINDOW_FRAC = 0.03    # at least 3% of N2/N3 1-s windows
N23_MIN_CLUSTER_SEC = 8            # cluster lasting at least 8 consecutive 1-s windows

burden_high_channels = amp_df.loc[
    (
        (amp_df["n23_n_high_1s_windows"] >= N23_MIN_HIGH_WINDOWS) &
        (amp_df["n23_high_1s_window_frac"] >= N23_MIN_HIGH_WINDOW_FRAC)
    ) |
    (
        amp_df["n23_max_consecutive_high_1s_windows"] >= N23_MIN_CLUSTER_SEC
    ),
    "channel"
].tolist()

# 3) Combine first-pass bad channels
bad_channels = sorted(
    set(flat_channels)
    .union(low_amp_channels)
    .union(high_amp_channels)
    .union(burden_high_channels)
)

candidate_channels = sorted(
    set(flat_channels)
    .union(low_amp_channels)
    .union(high_amp_channels)
    .union(burden_high_channels)
)

print("Flat channels:", flat_channels)
print("Low-amplitude/dead candidates during N2/N3:", low_amp_channels)
print("High-amplitude/noisy candidates by robust-z during N2/N3:", high_amp_channels)
print("Channels with repeated/clustered ±500 µV events during N2/N3:", burden_high_channels)
print("Candidate bad channels for visual review:", candidate_channels)

#%% Visual QC of first-pass candidate bad channels
# Load hypnogram/potatogram
# try:
#     hypnogram, hypno_fs = load_hypnogram_vector(potato_path, raw_macro)
#     print(f"Loaded numeric hypnogram: {potato_path}")
#     print(f"Hypnogram length: {len(hypnogram)}")
#     print(f"Hypnogram fs: {hypno_fs:.4f} Hz")
#     print(pd.Series(hypnogram).value_counts(dropna=False).sort_index())
# except Exception as e:
#     print(f"Could not load hypnogram: {e}")
#     hypnogram, hypno_fs = None, None

# Compute window-level QC for all candidate channels
qc_window_list = []

for ch in candidate_channels:
    win_ch = compute_channel_qc_windows(
        raw_obj=raw_macro,
        ch=ch,
        win_sec=5,
        flat_thr_uV=0.5,
        low_thr_uV=1,
        high_thr_uV=500
    )
    qc_window_list.append(win_ch)

if len(qc_window_list) > 0:
    qc_window_df = pd.concat(qc_window_list, ignore_index=True)
else:
    qc_window_df = pd.DataFrame()

# Add window summaries to amp_df report
if len(qc_window_df) > 0:
    window_summary = qc_window_df.groupby("channel").agg(
        flat_frac_win=("flag_flat_win", "mean"),
        low_amp_frac_win=("flag_low_amp_win", "mean"),
        high_amp_frac_win=("flag_high_amp_win", "mean"),
        max_win_amp_uV=("win_amp_uV", "max"),
        median_win_amp_uV=("win_amp_uV", "median")
    ).reset_index()

    # Remove old window-summary columns before merging again
    window_cols = [
        "flat_frac_win",
        "low_amp_frac_win",
        "high_amp_frac_win",
        "max_win_amp_uV",
        "median_win_amp_uV"
    ]

    # Also remove possible suffix leftovers from previous failed/rerun merges
    cols_to_drop = []
    for col in amp_df.columns:
        if (
            col in window_cols or
            any(col.startswith(base + "_") for base in window_cols)
        ):
            cols_to_drop.append(col)

    amp_df = amp_df.drop(columns=cols_to_drop, errors="ignore")
    amp_df = amp_df.merge(
        window_summary,
        on="channel",
        how="left",
        validate="one_to_one"
    )

# Plot candidate channels full-night and manually confirm bad channels
flat_dir = rf'{main_path}\flat'
os.makedirs(flat_dir, exist_ok=True)
decision_path = rf'{flat_dir}\S{sub}_{night}_QC_decisions.csv'
bad_confirmed = []
qc_decisions = []
if len(candidate_channels) == 0:
    print("\nNo candidate channels to review.")
else:
    for i, ch in enumerate(candidate_channels, start=1):
        print(f"\n[{i}/{len(candidate_channels)}] Reviewing: {ch}")
        win_ch = qc_window_df[qc_window_df["channel"] == ch].copy()
        decision = plot_channel_qc_fullnight_decision(
            raw_obj=raw_macro,
            ch=ch,
            win_df=win_ch,
            hypnogram=hypnogram,
            hypno_fs=hypno_fs,
            max_eeg_points=150000
        )
        qc_decisions.append({
            "channel": ch,
            "decision": decision
        })
        if decision == "exclude":
            bad_confirmed.append(ch)
            print(f"Excluded: {ch}")
        elif decision == "stop":
            print("Stopping manual QC review.")
            pd.DataFrame(qc_decisions).to_csv(decision_path, index=False)
            raise SystemExit("QC stopped by user. Rerun or resume QC before saving .fif.")
        else:
            print(f"Kept: {ch}")
        # Save decisions after every channel, so progress is not lost
        pd.DataFrame(qc_decisions).to_csv(decision_path, index=False)
        plt.close("all")
    
#%% Automatically confirm algorithm-detected bad channels
# This skips the visual reviewer and treats all candidate_channels as bad_confirmed.
flat_dir = rf'{main_path}\bad_channels\flat'
os.makedirs(flat_dir, exist_ok=True)

decision_path = rf'{flat_dir}\S{sub}_{night}_QC_decisions.csv'

# Automatically exclude all candidate channels
bad_confirmed = sorted(set(candidate_channels))

# Save decisions in the same format as before
qc_decisions = pd.DataFrame({
    "channel": bad_confirmed,
    "decision": "exclude",
    "decision_source": "automatic_algorithm"
})

qc_decisions.to_csv(decision_path, index=False)

print("Automatically confirmed bad channels:")
print(bad_confirmed)
bad_confirmed = sorted(set(bad_confirmed))

#%% Save flat/amplitude report
raw_copy = raw.copy()
flat_dir = rf'{main_path}\bad_channels\flat'
os.makedirs(flat_dir, exist_ok=True)
amp_df["flag_flat"] = amp_df["channel"].isin(flat_channels)
amp_df["flag_low_amp"] = amp_df["channel"].isin(low_amp_channels)
amp_df["flag_high_amp"] = amp_df["channel"].isin(high_amp_channels)
amp_df["flag_repeated_or_clustered_high_amp_n23"] = amp_df["channel"].isin(burden_high_channels)
amp_df["candidate_bad"] = amp_df["channel"].isin(candidate_channels)
amp_df["confirmed_bad"] = amp_df["channel"].isin(bad_confirmed)
amp_df["candidate_reason"] = amp_df.apply(join_candidate_reasons, axis=1)
qc_path = rf'{flat_dir}\S{sub}_{night}_flat_amplitude_report.csv'
amp_df.to_csv(qc_path, index=False)
print(f"Saved flat/amplitude report -> {qc_path}")
# Remove confirmed bad macro channels
bad_present = [
    ch for ch in bad_confirmed
    if ch in raw.ch_names
]
print("\nConfirmed bad channels to remove:")
print(bad_present)
if len(bad_present) > 0:
    raw.drop_channels(bad_present)
print("Channel count after removing confirmed bad channels:", len(raw.ch_names))

#%% Export
raw.save(save_path, overwrite = True)

#%% restart kernel
# os._exit(0)

