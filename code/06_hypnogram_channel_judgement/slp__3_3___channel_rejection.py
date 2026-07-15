#!/usr/bin/env python
# coding: utf-8

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
import xarray as xr
import mne
import matplotlib.pyplot as plt
import plotly.express as px

from mne.time_frequency import psd_array_welch
from sklearn.neighbors import LocalOutlierFactor
#from pyriemann.clustering import Potato
from scipy.stats import kurtosis
from scipy.signal import welch
from sklearn.preprocessing import RobustScaler
from pathlib import Path
import re
from collections import defaultdict
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Button
from matplotlib.patches import Patch

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Helpers
def bandpower_welch(x, fs, fmin, fmax, nperseg):
    # Welch PSD; returns mean power within [fmin,fmax] (in V^2/Hz)
    freqs, Pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg//2, detrend='constant')
    idx = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(idx):
        return np.nan, freqs, Pxx
    return np.trapz(Pxx[idx], freqs[idx]), freqs, Pxx

def one_over_f_slope(freqs, psd, fmin=2.0, fmax=40.0, notch_band=(57,63)):
    # Fit slope on log-log PSD excluding notch band
    idx = (freqs >= fmin) & (freqs <= fmax)
    if notch_band:
        idx &= ~((freqs >= notch_band[0]) & (freqs <= notch_band[1]))
    f = freqs[idx]
    p = psd[idx]
    valid = (p > 0) & np.isfinite(p)
    f, p = f[valid], p[valid]
    if len(f) < 10:
        return np.nan
    x = np.log10(f)
    y = np.log10(p)
    A = np.vstack([x, np.ones_like(x)]).T
    slope, _intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return slope  # typically negative for 1/f

def hjorth_params(x):
    # Activity, Mobility, Complexity (time-domain)
    # x in microvolts
    var0 = np.var(x)
    dx = np.diff(x)
    var1 = np.var(dx)
    ddx = np.diff(dx)
    var2 = np.var(ddx)
    activity = var0
    mobility = np.sqrt(var1/var0) if var0 > 0 else 0.0
    complexity = np.sqrt(var2/var1)/mobility if (var1 > 0 and mobility > 0) else 0.0
    return activity, mobility, complexity

def flatline_fraction(x_uV, eps_uV):
    dx = np.abs(np.diff(x_uV))
    return np.mean(dx < eps_uV)

def shaft_of(name: str) -> str:
    m = re.match(r"([A-Za-z]+(?:[-_][A-Za-z]+)*)", name)
    return m.group(1) if m else name

def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 0 else (np.nanstd(x) if np.nanstd(x) > 0 else 1.0)
    return (x - med) / scale

def _keep_present(df, present, col="channel"):
    df = df.copy()
    if col in df.columns:
        df = df[df[col].isin(present)]
    return df

class ClickableBarChannelQC:
    def __init__(
        self,
        score_df,
        score_col,
        threshold,
        save_path,
        initially_selected=None,
        title="Clickable channel QC"
    ):

        self.df = score_df.copy().reset_index(drop=True)
        self.score_col = score_col
        self.threshold = threshold
        self.save_path = save_path
        self.selected = set(initially_selected or [])

        self.fig, self.ax = plt.subplots(figsize=(14, 5))
        self.fig.subplots_adjust(bottom=0.28)

        self.bars = self.ax.bar(
            np.arange(len(self.df)),
            self.df[self.score_col].values,
            picker=True
        )

        self.ax.axhline(
            y=self.threshold,
            color="red",
            linestyle="--",
            label=f"candidate cutoff = {self.threshold}"
        )

        self.ax.set_xticks(np.arange(len(self.df)))
        self.ax.set_xticklabels(self.df["channel"].tolist(), rotation=90)
        self.ax.set_ylabel("LOF score, negative_outlier_factor_")
        self.ax.set_title(title)
        self.ax.legend()

        self.status_text = self.ax.text(
            0.01,
            1.03,
            "",
            transform=self.ax.transAxes,
            ha="left",
            va="bottom"
        )

        # Buttons
        ax_save = plt.axes([0.35, 0.05, 0.12, 0.07])
        ax_clear = plt.axes([0.50, 0.05, 0.12, 0.07])
        ax_done = plt.axes([0.65, 0.05, 0.12, 0.07])

        self.btn_save = Button(ax_save, "Save")
        self.btn_clear = Button(ax_clear, "Clear")
        self.btn_done = Button(ax_done, "Done")

        self.btn_save.on_clicked(self._save)
        self.btn_clear.on_clicked(self._clear)
        self.btn_done.on_clicked(self._done)

        self.fig.canvas.mpl_connect("pick_event", self._on_pick)

        self._refresh_colors()

        print("Click bars to toggle channels for exclusion.")
        print("Red = selected for exclusion.")
        print("Orange = below LOF threshold but not manually selected.")

    def _on_pick(self, event):

        if event.artist not in self.bars:
            return

        idx = list(self.bars).index(event.artist)
        ch = str(self.df.loc[idx, "channel"])

        if ch in self.selected:
            self.selected.remove(ch)
        else:
            self.selected.add(ch)

        self._refresh_colors()

    def _refresh_colors(self):

        for i, bar in enumerate(self.bars):
            ch = str(self.df.loc[i, "channel"])

            if ch in self.selected:
                bar.set_color("red")
            elif self.df.loc[i, self.score_col] < self.threshold:
                bar.set_color("orange")
            else:
                bar.set_color("C0")

        self.status_text.set_text(
            f"Selected for exclusion: {len(self.selected)}"
        )

        self.fig.canvas.draw_idle()

    def _save(self, event=None):

        out = pd.DataFrame({"channel": sorted(self.selected)})
        out.to_csv(self.save_path, index=False)

        print(
            f"[HP visual QC] Saved {len(out)} selected channels to: "
            f"{self.save_path}"
        )

    def _clear(self, event=None):

        self.selected = set()
        self._refresh_colors()

    def _done(self, event=None):

        self._save()
        plt.close(self.fig)

def compute_stage_psd_from_spans(
    raw_obj,
    ch,
    spans_df,
    target_stages=(2, 3),
    nper_sec=4.0,
    fmax=120
):
    """
    Compute PSD using only continuous spans from selected sleep stages.

    For this QC viewer:
        target_stages=(2, 3) means N2 + N3 only.

    This avoids concatenating discontinuous N2/N3 segments, which could
    create artificial jumps at segment boundaries.
    """

    if spans_df is None or len(spans_df) == 0:
        return None, None, 0.0

    sf = float(raw_obj.info["sfreq"])
    nper = int(nper_sec * sf)

    pick = mne.pick_channels(
        raw_obj.ch_names,
        include=[ch],
        ordered=True
    )

    psd_list = []
    weight_list = []
    freqs_ref = None
    total_stage_sec = 0.0

    stage_spans = spans_df.loc[
        spans_df["stage_qc"].isin(target_stages)
    ].copy()

    if len(stage_spans) == 0:
        return None, None, 0.0

    for _, r in stage_spans.iterrows():

        start_samp = int(np.floor(float(r["start_sec"]) * sf))
        stop_samp = int(np.ceil(float(r["end_sec"]) * sf))

        start_samp = max(0, start_samp)
        stop_samp = min(raw_obj.n_times, stop_samp)

        if stop_samp <= start_samp:
            continue

        seg_len = stop_samp - start_samp
        seg_sec = seg_len / sf

        # Need at least one Welch window
        if seg_len < nper:
            continue

        x_seg = raw_obj.get_data(
            picks=pick,
            start=start_samp,
            stop=stop_samp
        )[0]

        f, Pxx = welch(
            x_seg,
            fs=sf,
            nperseg=nper,
            noverlap=nper // 2,
            detrend="constant"
        )

        keep = f <= fmax
        f = f[keep]
        Pxx = Pxx[keep]

        if freqs_ref is None:
            freqs_ref = f
        else:
            # Should match because nper is fixed, but keep this safety check
            if len(f) != len(freqs_ref) or not np.allclose(f, freqs_ref):
                continue

        psd_list.append(Pxx)
        weight_list.append(seg_sec)
        total_stage_sec += seg_sec

    if len(psd_list) == 0:
        return None, None, 0.0

    psd_arr = np.vstack(psd_list)
    weights = np.asarray(weight_list, dtype=float)

    Pxx_weighted = np.average(
        psd_arr,
        axis=0,
        weights=weights
    )

    return freqs_ref, Pxx_weighted, total_stage_sec

class ChannelQCNavigator:
    def __init__(
        self,
        raw,
        raw_lp,
        qc_df,
        sfreq,
        win_sec=8.0,
        max_peers=10,
        start_idx=0,
        hypnogram=None,
        hypno_fs=None
    ):

        self.raw = raw
        self.raw_lp = raw_lp
        self.qc = qc_df.reset_index(drop=True)
        self.sf = float(sfreq)
        self.max_peers = int(max_peers)
        self.hypnogram = hypnogram
        self.hypno_fs = hypno_fs
        
        if self.hypnogram is not None and self.hypno_fs is not None:
            self.hypno_spans = compress_hypnogram_spans(
                hypnogram=self.hypnogram,
                hypno_fs=self.hypno_fs,
                raw_duration=float(self.raw.times[-1])
            )
        else:
            self.hypno_spans = None

        self.idx = int(max(0, min(start_idx, len(self.qc) - 1)))
        self.t_center = (raw.times[0] + raw.times[-1]) / 2.0
        self.win = float(win_sec)

        # filtering mode: all | reviewbad | badonly
        self.filter_mode = "all"
        self.filtered_indices = self._compute_filtered_indices()

        if self.idx not in self.filtered_indices and self.filtered_indices:
            self.idx = self.filtered_indices[0]
        
        # Figure layout: hypnogram, whole-night signal, full PSD, N2/N3 PSD, LOF scores
        self.fig = plt.figure(figsize=(15, 12))
        
        gs = GridSpec(
            5,
            1,
            height_ratios=[0.7, 2.0, 1.3, 1.3, 1.0],
            hspace=0.40
        )
        
        self.ax_hyp = self.fig.add_subplot(gs[0, 0])
        self.ax_tr = self.fig.add_subplot(gs[1, 0])
        self.ax_psd = self.fig.add_subplot(gs[2, 0])
        self.ax_psd_n23 = self.fig.add_subplot(gs[3, 0])
        self.ax_bars = self.fig.add_subplot(gs[4, 0])

        # Buttons
        self.ax_exclude = plt.axes([0.28, 0.03, 0.12, 0.06])
        self.ax_keep = plt.axes([0.43, 0.03, 0.12, 0.06])
        self.ax_save = plt.axes([0.58, 0.03, 0.12, 0.06])
        self.ax_stop = plt.axes([0.73, 0.03, 0.12, 0.06])

        self.btn_exclude = Button(self.ax_exclude, "Exclude")
        self.btn_keep = Button(self.ax_keep, "Keep")
        self.btn_save = Button(self.ax_save, "Save")
        self.btn_stop = Button(self.ax_stop, "Stop")

        self.btn_exclude.on_clicked(self._button_exclude)
        self.btn_keep.on_clicked(self._button_keep)
        self.btn_save.on_clicked(self._button_save)
        self.btn_stop.on_clicked(self._button_stop)

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        self._draw()

        # print(
        #     "Keys/buttons: ←/→ prev/next | [/ ] move time | +/- zoom | "
        #     "E/Exclude reject | K/Keep keep | SPACE toggle | "
        #     "F filter all/review+bad/bad | S/Save"
        # )

    def _compute_filtered_indices(self):

        if self.filter_mode == "all":
            mask = np.ones(len(self.qc), dtype=bool)

        elif self.filter_mode == "reviewbad":
            mask = self.qc["recommendation"].isin(["bad", "review"])

        else:
            mask = self.qc["recommendation"].eq("bad") | self.qc["flag_reject"]

        indices = np.where(mask)[0].tolist()

        return indices or list(range(len(self.qc)))

    def _move_idx(self, step):

        if not self.filtered_indices:
            return

        k = self.filtered_indices.index(self.idx) if self.idx in self.filtered_indices else 0
        k = (k + step) % len(self.filtered_indices)

        self.idx = self.filtered_indices[k]

    def _window_bounds(self):

        half = self.win / 2.0

        t0 = max(self.raw.times[0], self.t_center - half)
        t1 = min(self.raw.times[-1], self.t_center + half)

        s0 = int(np.floor(t0 * self.sf))
        s1 = int(np.ceil(t1 * self.sf))

        return s0, s1, t0, t1

    def _peer_channels(self, ch):

        if ch not in self.raw.ch_names:
            fallback = next((c for c in self.raw.ch_names if c in set(self.qc["channel"])), None)
            return [fallback] if fallback else [self.raw.ch_names[0]]

        sh = self.qc.loc[self.idx, "shaft"]

        peers_all = shaft_map.get(sh, [])
        peers_all = [c for c in peers_all if c in self.raw.ch_names]

        peers = [ch] + [c for c in peers_all if c != ch]
        peers = peers[:max(1, self.max_peers)]

        return peers
            
    def _draw(self):  
        def add_sleep_oscillation_bands(ax, show_legend=False):        
            bands = [
                ("K-complexes",   0.3, 4.0,  "#D9DDE2", 0.22),  # light gray-blue
                ("Slow waves",    0.3, 1.5,  "#BFCAD6", 0.28),  # slightly darker blue-gray
                ("Slow spindles", 9.0, 12.0, "#D6E3EA", 0.25),  # pale blue
                ("Fast spindles", 12.0, 16.0, "#C9D6DF", 0.25), # muted blue-gray
            ]
            handles = []
        
            for label, f0, f1, color, alpha in bands:
                ax.axvspan(
                    f0,
                    f1,
                    color=color,
                    alpha=alpha,
                    linewidth=0,
                    zorder=0
                )
        
                handles.append(
                    Patch(
                        facecolor=color,
                        alpha=alpha,
                        label=f"{label} ({f0:g}–{f1:g} Hz)"
                    )
                )
        
            if show_legend:
                ax.legend(
                    handles=handles,
                    loc="lower right",
                    bbox_to_anchor=(1.0, 1.02),
                    ncol=2,
                    fontsize=7,
                    frameon=False,
                    borderaxespad=0
                )     
                
        self.ax_hyp.clear()
        self.ax_tr.clear()
        self.ax_psd.clear()
        self.ax_psd_n23.clear()
        self.ax_bars.clear()
    
        row = self.qc.iloc[self.idx]
        ch = row["channel"]
    
        # LOF alert status for this channel    
        lof_cutoff = -2.0    
        lof_values = {
            "low ≤50Hz": row.get("lof_low", np.nan),
            # "high 50–120": row.get("lof_high", np.nan),
            "derivative": row.get("lof_dx", np.nan),
            "raw-LOF": row.get("lof_raw_score", np.nan),
        }    
        high_lof_metrics = [
            name for name, val in lof_values.items()
            if np.isfinite(val) and val < lof_cutoff
        ]    
        has_high_lof = len(high_lof_metrics) > 0
    
        # Panel 1: hypnogram / potatogram    
        stage_colors = {
            -1: "#FADBD8", # Artifact, light red
             0: "#D6EAF8", # Wake/REM, light blue
             1: "#FCF3CF", # N1, light yellow
             2: "#FAD7A0", # N2, light orange
             3: "#F8C471", # N3, stronger orange
        }    
        if self.hypno_spans is not None and len(self.hypno_spans) > 0:
            for _, r in self.hypno_spans.iterrows():
                st = int(r["stage_qc"])    
                self.ax_hyp.axvspan(
                    r["start_sec"],
                    r["end_sec"],
                    color=stage_colors.get(st, "0.9"),
                    alpha=0.9,
                    linewidth=0
                )    
                self.ax_hyp.plot(
                    [r["start_sec"], r["end_sec"]],
                    [st, st],
                    color="black",
                    linewidth=0.8
                )    
            self.ax_hyp.set_yticks([-1, 0, 1, 2, 3])
            self.ax_hyp.set_yticklabels(["Artifact", "Wake/REM", "N1", "N2", "N3"])
            self.ax_hyp.set_ylim(-1.5, 3.5)
            self.ax_hyp.set_ylabel("Stage")
            self.ax_hyp.set_xlim(self.raw.times[0], self.raw.times[-1])    
            # Sleep-stage legend
            stage_legend = [
                Patch(facecolor=stage_colors[-1], label="Artifact"),
                Patch(facecolor=stage_colors[0], label="Wake/REM"),
                Patch(facecolor=stage_colors[1], label="N1"),
                Patch(facecolor=stage_colors[2], label="N2"),
                Patch(facecolor=stage_colors[3], label="N3"),
            ]    
            self.ax_hyp.legend(
                handles=stage_legend,
                loc="lower right",
                bbox_to_anchor=(1.0, 1.02),
                ncol=5,
                fontsize=8,
                frameon=False,
                borderaxespad=0
            )    
        else:
            self.ax_hyp.text(
                0.5,
                0.5,
                "No hypnogram",
                ha="center",
                va="center",
                transform=self.ax_hyp.transAxes
            )
            self.ax_hyp.set_yticks([])    
        
        # Panel 2: whole-night signal for selected channel        
        pick_raw = mne.pick_channels(
            self.raw.ch_names,
            include=[ch],
            ordered=True
        )    
        x_full_uV = self.raw.get_data(picks=pick_raw)[0] * 1e6
        t_full = np.arange(len(x_full_uV)) / self.sf    
        # Downsample while preserving visible speed
        max_points = 50000    
        if len(t_full) > max_points:
            step = int(np.ceil(len(t_full) / max_points))
            t_plot = t_full[::step]
            x_plot = x_full_uV[::step]
        else:
            t_plot = t_full
            x_plot = x_full_uV    
        # Light red background if this channel has at least one high-LOF alert
        # Important: this is channel-level, not time-specific.
        if has_high_lof:
            self.ax_tr.axvspan(
                t_full[0],
                t_full[-1],
                color="#FADBD8",
                alpha=0.35,
                linewidth=0,
                zorder=0
            )    
        self.ax_tr.plot(
            t_plot,
            x_plot,
            lw=0.35,
            color="black",
            zorder=2
        )    
        # Display range and physiological reference limits
        DISPLAY_YLIM_UV = 1000
        PHYS_LIMIT_UV = 500    
        self.ax_tr.set_ylim(-DISPLAY_YLIM_UV, DISPLAY_YLIM_UV)    
        # Physiological reference lines at ±500 µV
        self.ax_tr.axhline(
            PHYS_LIMIT_UV,
            color="red",
            linestyle="--",
            linewidth=1.0,
            alpha=0.9,
            zorder=3
        )    
        self.ax_tr.axhline(
            -PHYS_LIMIT_UV,
            color="red",
            linestyle="--",
            linewidth=1.0,
            alpha=0.9,
            zorder=3
        )            
        self.ax_tr.text(
            0.99,
            0.82,
            f"±{PHYS_LIMIT_UV} µV reference",
            transform=self.ax_tr.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="red",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
        )    
        if has_high_lof:
            self.ax_tr.text(
                0.99,
                0.95,
                "LOF alert: " + ", ".join(high_lof_metrics),
                transform=self.ax_tr.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="red",
                bbox=dict(facecolor="white", alpha=0.75, edgecolor="none")
            )    
        self.ax_tr.set_xlim(t_full[0], t_full[-1])
        self.ax_tr.set_ylabel("Signal (µV)")
        self.ax_tr.set_xlabel("Time from recording start (s)")    
        # Panel 3: full-recording PSD in dB    
        x = self.raw.get_data(picks=pick_raw)[0]    
        nper = int(10 * self.sf)    
        f, Pxx = welch(
            x,
            fs=self.sf,
            nperseg=nper,
            noverlap=nper // 2,
            detrend="constant"
        )    
        eps = np.finfo(float).tiny
        Pxx_dB = 10 * np.log10(Pxx + eps)    
        self.ax_psd.plot(
            f,
            Pxx_dB,
            color="black",
            lw=0.9
        )    
        add_sleep_oscillation_bands(
            self.ax_psd,
            show_legend=True
        )
        self.ax_psd.set_xlim(0.3, 45)
        self.ax_psd.set_ylabel("PSD (dB)")
        self.ax_psd.set_xlabel("Frequency (Hz)")   
        # Panel 4: N2/N3-only PSD in dB        
        if self.hypno_spans is not None and len(self.hypno_spans) > 0:    
            f_n23, Pxx_n23, n23_sec = compute_stage_psd_from_spans(
                raw_obj=self.raw,
                ch=ch,
                spans_df=self.hypno_spans,
                target_stages=(2, 3),
                nper_sec=4.0,
                fmax=45
            )    
            if f_n23 is not None and Pxx_n23 is not None:    
                Pxx_n23_dB = 10 * np.log10(Pxx_n23 + eps)    
                self.ax_psd_n23.plot(
                    f_n23,
                    Pxx_n23_dB,
                    color="black",
                    lw=0.9
                )    
                add_sleep_oscillation_bands(
                    self.ax_psd_n23,
                    show_legend=False
                )
                self.ax_psd_n23.set_xlim(0.3, 45)
                self.ax_psd_n23.set_ylabel("N2/N3 PSD\n(dB)")
                self.ax_psd_n23.set_xlabel("Frequency (Hz)")    
                self.ax_psd_n23.text(
                    0.01,
                    0.92,
                    f"N2/N3 used: {n23_sec/60:.1f} min",
                    transform=self.ax_psd_n23.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
                )    
            else:
                self.ax_psd_n23.text(
                    0.5,
                    0.5,
                    "Not enough N2/N3 data for PSD",
                    ha="center",
                    va="center",
                    transform=self.ax_psd_n23.transAxes
                )
                self.ax_psd_n23.set_yticks([])    
        else:
            self.ax_psd_n23.text(
                0.5,
                0.5,
                "No hypnogram available for N2/N3 PSD",
                ha="center",
                va="center",
                transform=self.ax_psd_n23.transAxes
            )
            self.ax_psd_n23.set_yticks([])
            
        # Panel 5: LOF scores    
        vals = list(lof_values.items())
        labels, y = zip(*vals)    
        bar_colors = [
            "red" if np.isfinite(v) and v < lof_cutoff else "C0"
            for v in y
        ]    
        self.ax_bars.bar(
            range(len(y)),
            y,
            color=bar_colors
        )    
        self.ax_bars.axhline(
            y=lof_cutoff,
            color="red",
            linestyle="--",
            linewidth=1.2,
            label="candidate cutoff = -2"
        )    
        self.ax_bars.set_xticks(range(len(labels)))
        self.ax_bars.set_xticklabels(labels, rotation=0)
        self.ax_bars.set_ylabel("LOF score")
        self.ax_bars.legend(fontsize=8, frameon=False)
    
        # Title/status
        status = "REJECT" if bool(row["flag_reject"]) else row["recommendation"]
        viol = str(row.get("violated_features_local", "") or "")
        bad_feats_preview = ", ".join(viol.split(";")[:6])    
        if viol and len(viol.split(";")) > 6:
            bad_feats_preview += "..."    
        lof_preview = ""
        if has_high_lof:
            lof_preview = " | LOF alert: " + ", ".join(high_lof_metrics)    
        self.ax_hyp.set_title(
            f"{ch} | shaft={row['shaft']} | {status} | "
            f"violations={int(row.get('n_feature_violations_local', 0))} "
            f"[{bad_feats_preview}]"
            f"{lof_preview}",
            pad=22
        )    
        self.fig.tight_layout(rect=[0, 0.12, 1, .9])
        self.fig.canvas.draw_idle()  
        
    def _write_outputs(self):

        flagged = self.qc.loc[
            self.qc["flag_reject"],
            ["channel"]
        ].copy()

        base, ext = os.path.splitext(
            badlist_path if "badlist_path" in globals() else out_path
        )

        qc_path = f"{base}_qc{ext}"
        full_qc_path = f"{base}_full_qc{ext}"

        # Manual QC version
        flagged.to_csv(qc_path, index=False)

        # Downstream file used by later scripts
        flagged.to_csv(badlist_path, index=False)

        # Full table with decisions
        self.qc.to_csv(full_qc_path, index=False)

        # print(f"[QC] Saved rejected channels to: {qc_path}")
        # print(f"[QC] Updated downstream bad-channel file: {badlist_path}")
        # print(f"[QC] Saved full QC table to: {full_qc_path}")

    def _advance_after_decision(self):

        if not self.filtered_indices:
            return

        current_pos = (
            self.filtered_indices.index(self.idx)
            if self.idx in self.filtered_indices
            else 0
        )

        if current_pos < len(self.filtered_indices) - 1:
            self.idx = self.filtered_indices[current_pos + 1]

        self._draw()

    def _button_exclude(self, event=None):

        ch = self.qc.loc[self.idx, "channel"]

        self.qc.loc[self.idx, "flag_reject"] = True

        # print(f"[QC] Exclude: {ch}")

        self._write_outputs()
        self._advance_after_decision()

    def _button_keep(self, event=None):

        ch = self.qc.loc[self.idx, "channel"]

        self.qc.loc[self.idx, "flag_reject"] = False

        # print(f"[QC] Keep: {ch}")

        self._write_outputs()
        self._advance_after_decision()

    def _button_save(self, event=None):

        self._write_outputs()

    def _button_stop(self, event=None):

        self._write_outputs()

        # print("[QC] Stopped by user.")

        plt.close(self.fig)

    def _save_qc(self):

        self._write_outputs()

    def _on_key(self, ev):

        if ev.key in ("right", "."):
            self._move_idx(+1)
            self._draw()

        elif ev.key in ("left", ","):
            self._move_idx(-1)
            self._draw()

        elif ev.key in ("[",):
            self.t_center = max(
                self.raw.times[0],
                self.t_center - 0.25 * self.win
            )
            self._draw()

        elif ev.key in ("]",):
            self.t_center = min(
                self.raw.times[-1],
                self.t_center + 0.25 * self.win
            )
            self._draw()

        elif ev.key in ("+", "="):
            self.win = min(
                self.raw.times[-1] - self.raw.times[0],
                self.win * 1.25
            )
            self._draw()

        elif ev.key in ("-", "_"):
            self.win = max(2.0, self.win / 1.25)
            self._draw()

        elif ev.key in ("e", "E"):
            self._button_exclude()

        elif ev.key in ("k", "K"):
            self._button_keep()

        elif ev.key == " ":
            self.qc.loc[self.idx, "flag_reject"] = not bool(
                self.qc.loc[self.idx, "flag_reject"]
            )
            self._draw()

        elif ev.key in ("f", "F"):
            self.filter_mode = {
                "all": "reviewbad",
                "reviewbad": "badonly",
                "badonly": "all"
            }[self.filter_mode]

            self.filtered_indices = self._compute_filtered_indices()

            if self.idx not in self.filtered_indices and self.filtered_indices:
                self.idx = self.filtered_indices[0]

            self._draw()

        elif ev.key in ("s", "S"):
            self._save_qc()
       
def load_potatogram_vector(potato_path, raw):
    """
    Load one-column numeric potatogram/hypnogram.

    Expected coding:
        -1 = Artifact, optional
         0 = Wake
         1 = N1
         2 = N2
         3 = N3
         4 = REM

    Returns:
        hypnogram, hypno_fs
    """

    hyp = np.loadtxt(potato_path, delimiter=",")
    hyp = np.asarray(hyp).squeeze()

    if hyp.ndim != 1:
        raise ValueError(f"Potatogram must be one column/vector. Shape found: {hyp.shape}")

    raw_duration = float(raw.times[-1])

    # If sample-wise, hypnogram length is close to raw.n_times
    if abs(len(hyp) - raw.n_times) < raw.info["sfreq"]:
        hypno_fs = float(raw.info["sfreq"])
    else:
        # Otherwise infer epoch frequency from duration
        hypno_fs = len(hyp) / raw_duration

    return hyp.astype(float), hypno_fs

def qc_stage_code(stage):
    """
    Merge Wake and REM for QC visualization.

    Original potatogram:
        -1 = Artifact
         0 = Wake
         1 = N1
         2 = N2
         3 = N3
         4 = REM

    QC display:
        -1 = Artifact
         0 = Wake/REM
         1 = N1
         2 = N2
         3 = N3
    """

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
    
def compress_hypnogram_spans(hypnogram, hypno_fs, raw_duration):
    """
    Convert sample-wise or epoch-wise hypnogram vector into continuous stage spans.
    Wake and REM are merged for QC visualization.
    """

    hyp = np.asarray(hypnogram, dtype=float)
    t = np.arange(len(hyp)) / float(hypno_fs)

    keep = t <= raw_duration
    hyp = hyp[keep]

    if len(hyp) == 0:
        return pd.DataFrame(columns=["start_sec", "end_sec", "stage_qc"])

    # Merge Wake and REM here
    hyp_qc = np.array([qc_stage_code(x) for x in hyp], dtype=float)

    hyp_clean = hyp_qc.copy()
    hyp_clean[~np.isfinite(hyp_clean)] = -999

    change_idx = np.where(np.diff(hyp_clean) != 0)[0] + 1
    start_idx = np.r_[0, change_idx]
    end_idx = np.r_[change_idx, len(hyp_clean)]

    rows = []

    for s, e in zip(start_idx, end_idx):
        stage_qc = hyp_clean[s]

        if stage_qc == -999:
            continue

        rows.append({
            "start_sec": s / float(hypno_fs),
            "end_sec": min(e / float(hypno_fs), raw_duration),
            "stage_qc": int(stage_qc)
        })

    return pd.DataFrame(rows)

#%% Parameters
sub = '52'
night = '2'
fif_path = rf'D:\sleep_data\fif\S{sub}_{night}.fif'
potato_path = rf'D:\sleep_data\hypnograms\S{sub}_{night}_potatogram.csv'

badlist_path = rf'D:\sleep_data\bad_channels\S{sub}_{night}_bad_channel.csv'
final_car_path = rf"D:\sleep_data\fif\S{sub}_{night}_car.fif"
sampling_freq = 256
lof_threshold = -2
lof_neighbors = 10

#%% Load Data
raw = mne.io.read_raw_fif(fif_path, preload = True, verbose = False)
# Select only macroelectrodes
raw.pick_types(seeg = True, ecog = True)

#%% Load potatogram / hypnogram
try:
    hypnogram, hypno_fs = load_potatogram_vector(potato_path, raw)
    print(f"Loaded potatogram: {potato_path}")
    print(f"Hypnogram length: {len(hypnogram)}")
    print(f"Hypnogram fs: {hypno_fs:.6f} Hz")
    print(pd.Series(hypnogram).value_counts(dropna=False).sort_index())
except Exception as e:
    print(f"Could not load potatogram: {e}")
    hypnogram, hypno_fs = None, None
    
#%% Manual Review of Welch PSD
# Compute Welch PSD for all channels
# Check whether some channels have abnormal spectral profiles

ts_data = raw.get_data()
# Compute Power Spectral Density (PSD) using Welch's method
n_fft = int(raw.info["sfreq"] * 2)
psd, freqs = psd_array_welch(
    x=ts_data,
    sfreq=raw.info["sfreq"],
    fmin=0.3,
    fmax=45,
    n_fft=n_fft,
    n_per_seg=n_fft,
    n_overlap=n_fft // 2,
    n_jobs=-2
)

# Convert to Xarray as an intermediate step in
# getting data into Pandas long (2d) format:
tfr = xr.DataArray(psd,
                   dims = ('channel', 'frequency'),
                   coords = {'channel' : raw.ch_names,
                             'frequency' : freqs})
tfr = tfr.to_dataframe(name = 'power').reset_index()
# Calculate log-power
tfr['log_power'] = 10 * np.log10(tfr['power'])

# Dynamic plot with Plotly
fig = px.line(tfr, x = 'frequency', y = 'log_power', color = 'channel', template = 'plotly_white', width = 800, height = 600)
fig.update_layout(xaxis_title = 'Frequency', yaxis_title = 'Log Power', legend_title = 'Channel')
fig.show(renderer="browser")
fig.show()

#%% Feature Engineering for LOF
# LOF(local outlier factor) + Flatline Detector validated for scalp EEG: https://doi.org/10.3390/s22197314
#%% Low Frequency (0.3 - 50 Hz)
# Creates a low-pass filterd copy
# Copy data and bandpass
low_data = raw.copy()
low_data.filter(l_freq = 0.3, h_freq = 50, n_jobs = -2)
low_data = low_data.get_data()
# Convert to within-channel Z-Scores
#low_data = zscore(low_data, axis = 0)

# Run LOF with input (n_samples, n_features)
# (note that fit_predict() will return a boolean array
#  indicating inlier status; but it also modifies the 
#  LOF object and stores the actual LOF scores in an
#  object attribute called negative_outlier_factor_)
lof_low = LocalOutlierFactor(n_neighbors = lof_neighbors)
_ = lof_low.fit_predict(low_data)
# Extract LOF scores, munge, and merge
low_features = lof_low.negative_outlier_factor_
low_features = pd.DataFrame({'channel' : raw.ch_names,
                             'lof_low' : low_features})
#lof_feats = mf_features.merge(low_features, left_on = 'channel', right_on = 'channel')
lof_feats = low_features

#%% High Frequency (50 - 120 Hz)
# # See low-frequency section for comments
# high_data = raw.copy()
# high_data.filter(l_freq = 50, h_freq = 120, n_jobs = -2)
# high_data = high_data.get_data()
# #high_data = zscore(high_data, axis = 0)
# lof_high = LocalOutlierFactor(n_neighbors = lof_neighbors)
# _ = lof_high.fit_predict(high_data)
# high_features = lof_high.negative_outlier_factor_
# high_features = pd.DataFrame({'channel' : raw.ch_names,
#                               'lof_high' : high_features})
# lof_feats = lof_feats.merge(high_features, left_on = 'channel', right_on = 'channel')

#%% First Derivative
# We need to extract both the voltages and the
# time values themselves to calculate derivative
raw_data, raw_times = raw.get_data(return_times = True)

# # Layton (old)
# # There are many methods to numerically solve for the derivative
# # (versus analytically solving); they can be divided into local and
# # global methods, of which the global is the fancier; the simplest
# # approximation uses a local method called the Finite Difference.
# for channel in range(raw_data.shape[0]):
#     ch_dx = dxdt(x = raw_data[channel, :], t = raw_times, kind = 'finite_difference', k = 3)   
#     if channel == 0:
#         dx_data = ch_dx[np.newaxis, :]
#     else:
#         ch_dx = ch_dx[np.newaxis, :]
#         dx_data = np.append(dx_data, ch_dx, axis = 0)

# Rodrigo (new)
dt = np.mean(np.diff(raw_times))  # 1 / sampling_freq
# Central-difference derivative, vectorized for all channels
dx_data = (np.roll(raw_data, -1, axis=1) - np.roll(raw_data, 1, axis=1)) / (2 * dt)
# Optional: handle boundaries (roll wraps around, so replace edges with nan or copy neighbors)
dx_data[:, 0] = (raw_data[:, 1] - raw_data[:, 0]) / dt
dx_data[:, -1] = (raw_data[:, -1] - raw_data[:, -2]) / dt

# Z-Score data
#dx_data = zscore(dx_data, axis = 0)
# Calculate LOF
lof_dx = LocalOutlierFactor(n_neighbors = lof_neighbors)
_ = lof_dx.fit_predict(dx_data)
dx_features = lof_dx.negative_outlier_factor_
dx_features = pd.DataFrame({'channel' : raw.ch_names,
                            'lof_dx' : dx_features})
# Merge with other features
lof_feats = lof_feats.merge(dx_features, left_on = 'channel', right_on = 'channel')

#%% Detection Plus
# Parameters
hpfreq_vis = 120
lpfreq_vis = 50
psd_fmin, psd_fmax = 0.3, 45
psd_nperseg = 4 * int(raw.info['sfreq'])   # ~4 s windows
flat_eps_uV = 0.05    # derivative threshold in microvolts (tweak as needed)
corr_resample = 200.0 # Hz for correlation & flatline checks
lof_neighbors = max(10, min(30, len(raw.ch_names)//4))
out_dir = Path("./qc_outputs")
out_dir.mkdir(parents=True, exist_ok=True)

# Picks (EEG/SEEG only)
picks = mne.pick_types(
    raw.info,
    eeg=False,
    seeg=True,
    ecog=True,
    eog=False,
    ecg=False,
    stim=False,
    exclude='bads'
)
ch_names = [raw.ch_names[p] for p in picks]
if len(picks) == 0:
    raise RuntimeError("No EEG/SEEG channels found after excluding bads.")

# Prep copies (low-pass copy)
raw_lp = raw.copy().pick(picks).filter(l_freq=None, h_freq=lpfreq_vis, n_jobs=-2, verbose=False)
# samplelow_data.filter(l_freq = None, h_freq = 50, n_jobs = -2)
# For derivative & correlation, use a light resample to reduce cost
raw_ds = raw_lp.copy().resample(corr_resample, npad="auto")

X = raw_lp.get_data()                     # (n_chan, n_time) in Volts
X_ds = raw_ds.get_data()                  # (n_chan, n_time_ds) in Volts
sf = raw_lp.info['sfreq']

# Convert to microvolts for some time-domain thresholds (keeps intuition)
X_uV = X * 1e6
X_ds_uV = X_ds * 1e6

# Spectral bands
bands = {
    "bp_delta": (0.3, 4),
    "bp_theta": (4, 8),
    "bp_alpha": (8, 12),
    "bp_beta":  (12, 30),
    "bp_glo":   (30, 45),  # low-gamma-ish within our low-pass
}

# CHUNK 2: Feature engineering (sEEG-aware) + LOF on features
shafts = [shaft_of(nm) for nm in ch_names]
shaft_idx = defaultdict(list)
for idx, sh in enumerate(shafts):
    shaft_idx[sh].append(idx)

# Precompute per-shaft correlation matrices on the downsampled data
# This is computed within the same shaft.
# Low correlation with neighboring contacts can suggest a bad contact
C_map = {}
for sh, idxs in shaft_idx.items():
    Xs = X_ds[idxs, :]                      # channels from this shaft
    C = np.corrcoef(Xs, rowvar=True)
    if np.isnan(C).any():
        C = np.nan_to_num(C, nan=0.0)
    C_map[sh] = C

# Helper: (shaft_name, position_in_shaft) for each global channel index
pos_in_shaft = {}
for sh, idxs in shaft_idx.items():
    for k, gi in enumerate(idxs):
        pos_in_shaft[gi] = (sh, k)

# Compute features per channel
rows = []
for i, nm in enumerate(ch_names):
    xi    = X[i]       # Volts
    xi_uV = X_uV[i]    # microvolts

    # --- time-domain ---
    var_v = float(np.var(xi))  # V^2
    mad_uv = float(np.median(np.abs(xi_uV - np.median(xi_uV))))
    p1, p99 = np.percentile(xi_uV, [1, 99])
    amp_range_uv = float(p99 - p1)
    kurt_val = float(kurtosis(xi_uV, fisher=True, bias=False))
    flat_frac = float(flatline_fraction(X_ds_uV[i], flat_eps_uV))
    hj_act, hj_mob, hj_cmp = hjorth_params(xi_uV)

    # --- PSD + bandpowers (via helpers from Chunk 1) ---
    bp_total, freqs, Pxx = bandpower_welch(xi, sf, psd_fmin, psd_fmax, psd_nperseg)

    # Initialize feature holders (avoid leakage)
    band_feats = {k: np.nan for k in bands}
    rel_beta   = np.nan
    slope_1f   = np.nan
    line_ratio = np.nan

    if np.isfinite(bp_total) and (bp_total > 0):
        for k, (f1, f2) in bands.items():
            bp_k, _, _ = bandpower_welch(xi, sf, f1, f2, psd_nperseg)
            band_feats[k] = float(bp_k) if np.isfinite(bp_k) else np.nan

        beta_val = band_feats.get("bp_beta", np.nan)
        if np.isfinite(beta_val) and np.isfinite(bp_total) and bp_total > 0:
            rel_beta = float(beta_val / bp_total)

        slope_1f = float(one_over_f_slope(freqs, Pxx, fmin=2.0, fmax=40.0, notch_band=(57, 63)))

        # Line-noise ratio: mean 58–62 / mean 20–40 (may be NaN if psd_fmax<63)
        if freqs.size:
            ln_hi = (freqs >= 58) & (freqs <= 62)
            mid   = (freqs >= 20) & (freqs <= 40)
            num = np.mean(Pxx[ln_hi]) if np.any(ln_hi) else np.nan
            den = np.mean(Pxx[mid])   if np.any(mid)   else np.nan
            line_ratio = float(num / den) if (np.isfinite(num) and np.isfinite(den) and den > 0) else np.nan

    # --- correlation feature (within shaft) ---
    sh, k = pos_in_shaft[i]
    # C_sh = C_map[sh]
    C_sh = np.atleast_2d(C_map[sh])
    if C_sh.shape[0] > 1:
        mean_abs_corr = float(np.mean(np.abs(C_sh[k, np.arange(C_sh.shape[0]) != k])))
    else:
        mean_abs_corr = np.nan  # single-contact shaft fallback

    rows.append({
        "channel": nm,
        # time-domain
        "var_V2": var_v,
        "mad_uV": mad_uv,
        "amp_range_uV": amp_range_uv,
        "kurtosis": kurt_val,
        "flatline_frac": flat_frac,
        "hj_activity": hj_act,
        "hj_mobility": hj_mob,
        "hj_complexity": hj_cmp,
        # spectral
        **band_feats,
        "bp_total": float(bp_total) if np.isfinite(bp_total) else np.nan,
        "rel_beta": rel_beta,
        "slope_1f": slope_1f,
        "line_noise_ratio": line_ratio,
        # connectivity
        "mean_abs_corr": mean_abs_corr,
    })

feat_df = pd.DataFrame(rows)

# Keep shaft labels for downstream (reporting, per-shaft QC)
feat_df["shaft"] = shafts

# Harmonize column names and ensure bp_total
# If earlier code used "bp_glo", rename to "bp_lowg"
if "bp_lowg" not in feat_df.columns and "bp_glo" in feat_df.columns:
    feat_df = feat_df.rename(columns={"bp_glo": "bp_lowg"})

# Create bp_total if missing (sum of sub-bands with NaN-aware sum)
if "bp_total" not in feat_df.columns or feat_df["bp_total"].isna().all():
    needed = ["bp_delta", "bp_theta", "bp_alpha", "bp_beta", "bp_lowg"]
    missing = [c for c in needed if c not in feat_df.columns]
    if missing:
        raise ValueError(f"Missing band columns needed to form bp_total: {missing}")
    feat_df["bp_total"] = feat_df[needed].sum(axis=1, min_count=1)

# Clean NaN/inf and LOF on features
for col in feat_df.columns:
    if col in ("channel", "shaft"):
        continue
    v = feat_df[col].values.astype(float)
    bad = ~np.isfinite(v)
    if bad.any():
        med = np.nanmedian(v)
        v[bad] = med
        feat_df[col] = v

num_cols = [c for c in feat_df.columns if c not in ("channel", "shaft")]
scaler = RobustScaler()
Xf = scaler.fit_transform(feat_df[num_cols])

# LOF on engineered features (global across channels)
lof_neighbors = max(10, min(30, len(ch_names)//4))  # re-evaluate in case picks changed
lof = LocalOutlierFactor(n_neighbors=lof_neighbors, metric='euclidean')
pred = lof.fit_predict(Xf)                 # +1 inlier, -1 outlier
scores = lof.negative_outlier_factor_

feat_df["lof_score"] = scores
feat_df["lof_label"] = pred

# Decide bad channels (feature-based)
bad_lof = feat_df.loc[feat_df["lof_label"] == -1, "channel"].tolist()
q = np.quantile(scores, 0.05)
bad_q = feat_df.loc[feat_df["lof_score"] <= q, "channel"].tolist()
bad_channels_plus = sorted(set(bad_lof).union(bad_q))

print(f"[LOF] Outliers by label: {bad_lof}")
print(f"[LOF] Outliers by 5% score: {bad_q}")
print(f"[LOF] Final bad_channels_plus (union): {bad_channels_plus}")

# CHUNK 3: Raw-LOF + per-shaft feature violations + combined report
# A) RAW-DATA LOF (timepoints as features)
# Use the same low-passed data from Chunk 1 (raw_lp)
# Standardize within each channel over time to avoid scale issues
X_raw = raw_lp.get_data()                        # (n_chan, n_time)
X_raw = (X_raw - X_raw.mean(axis=1, keepdims=True)) / (X_raw.std(axis=1, keepdims=True) + 1e-12)

lof_raw = LocalOutlierFactor(n_neighbors=lof_neighbors, metric='euclidean')
_ = lof_raw.fit_predict(X_raw)                   # +1/-1 labels not used directly here
raw_scores = lof_raw.negative_outlier_factor_    # more negative => more outlier-like
raw_labels = np.where(raw_scores < np.quantile(raw_scores, 0.05), -1, 1)  # optional 5% tail
raw_lof_df = pd.DataFrame({
    "channel": ch_names,
    "lof_raw_score": raw_scores,
    "lof_raw_label": raw_labels
})

# B) Per-shaft (local) robust z-scores & feature-violation flags
FEATURES = [
    "bp_total","bp_delta","bp_theta","bp_alpha","bp_beta","bp_lowg",
    "rel_beta","slope_1f","mean_abs_corr",
    "var_V2","mad_uV","amp_range_uV","kurtosis","flatline_frac",
    "hj_activity","hj_mobility","hj_complexity"
]

feat_df = feat_df.copy()
feat_df["shaft"] = feat_df["channel"].apply(shaft_of)
# Compute GLOBAL rz (reference)
for col in FEATURES:
    feat_df[f"{col}_rz_global"] = robust_z(feat_df[col].values)

# LOCAL rz per shaft with fallback for small shafts
MIN_SHAFT_SIZE = 5
for shaft, idx in feat_df.groupby("shaft").groups.items():
    idx = list(idx)
    if len(idx) >= MIN_SHAFT_SIZE:
        for col in FEATURES:
            feat_df.loc[idx, f"{col}_rz_local"] = robust_z(feat_df.loc[idx, col].values)
    else:
        for col in FEATURES:
            feat_df.loc[idx, f"{col}_rz_local"] = feat_df.loc[idx, f"{col}_rz_global"]

# Violation rules (LOCAL rz).
# Two-sided unless physiology suggests direction.
rules = {
    "bp_total"      : ("two", 3.0),
    "bp_delta"      : ("two", 3.0),
    "bp_theta"      : ("two", 3.0),
    "bp_alpha"      : ("two", 3.0),
    "bp_beta"       : ("high", 3.0),
    "bp_lowg"       : ("high", 3.0),
    "rel_beta"      : ("high", 3.0),
    "slope_1f"      : ("two", 3.0),
    "mean_abs_corr" : ("low", 3.0),
    "var_V2"        : ("high", 3.0),
    "mad_uV"        : ("high", 3.0),
    "amp_range_uV"  : ("high", 3.0),
    "kurtosis"      : ("high", 3.0),
    "hj_activity"   : ("high", 3.0),
    "hj_mobility"   : ("two", 3.0),
    "hj_complexity" : ("two", 3.0),
}

# Hard raw-value rules in addition to rz
HARD = {}

# Boolean violations per feature (LOCAL rz + HARD)
# Create default False violation columns for all features.
# This prevents KeyError when a feature is kept for reporting
# but not used as a rejection rule.
for feat in FEATURES:
    feat_df[f"{feat}_viol_local"] = False

# Apply only the post-CAR residual-noise rules
for feat, (mode, thr) in rules.items():
    rz = feat_df[f"{feat}_rz_local"].values
    if mode == "two":
        viol = np.abs(rz) > thr
    elif mode == "high":
        viol = rz > thr
    else:  # "low"
        viol = rz < -thr
    if feat in HARD:
        raw_vals = feat_df[feat].values.astype(float)
        hard = np.array([HARD[feat](v) for v in raw_vals])
        viol = np.logical_or(viol, hard)
    feat_df[f"{feat}_viol_local"] = viol
# Count only the features that actually have violation columns
viol_cols = [f"{f}_viol_local" for f in FEATURES]
feat_df["n_feature_violations_local"] = feat_df[viol_cols].sum(axis=1)
feat_df["violated_features_local"] = feat_df.apply(
    lambda r: ";".join([
        f for f in FEATURES
        if bool(r.get(f"{f}_viol_local", False))
    ]),
    axis=1
)

# C) Merge raw-LOF with feature table (which already has feature-LOF from Chunk 2)
combined = feat_df.merge(raw_lof_df, on="channel", how="left")

# D) Final recommendation rule
# You can tune this logic. Current default (conservative):
# BAD if:
#  - feature LOF label == -1  OR
#  - raw LOF label == -1      OR
#  - >= 2 local feature violations
# Otherwise "review" if any 1 local violation OR scores near cutoff; else "ok".
hard_bad = np.zeros(len(combined), dtype=bool)

multi_evidence_bad = (
    (combined["lof_label"] == -1).astype(int) +
    (combined["lof_raw_label"] == -1).astype(int) +
    (combined["n_feature_violations_local"] >= 2).astype(int)
) >= 2

feat_bad = hard_bad | multi_evidence_bad

feat_review = (
    (~feat_bad) &
    (
        (combined["lof_label"] == -1) |
        (combined["lof_raw_label"] == -1) |
        (combined["n_feature_violations_local"] >= 1) |
        (combined["lof_score"] <= np.quantile(combined["lof_score"], 0.10)) |
        (combined["lof_raw_score"] <= np.quantile(combined["lof_raw_score"], 0.10))
    )
)

combined["recommendation"] = np.where(feat_bad, "bad",
                               np.where(feat_review, "review", "ok"))

# E) Save combined report
combined.to_csv(badlist_path, index=False)

# Quick peek
cols_preview = ["channel","shaft","recommendation",
                "lof_label","lof_score","lof_raw_label","lof_raw_score",
                "n_feature_violations_local","violated_features_local",
                "amp_range_uV","flatline_frac","line_noise_ratio","mean_abs_corr","slope_1f","rel_beta"]

#%% Rejection Thresholding
lof_feats.describe()
# Set the string column to index so that 
# the next selection step can work (it 
# parses all columns and can only take numbers)
lof_feats = lof_feats.set_index(['channel'])
# Create boolean indicating if any of the three LOF
# scores were less than the selection threshold
lof_feats['lof_any'] = 0
lof_feats.loc[(lof_feats < lof_threshold).any(axis = 1), 'lof_any'] = 1
# Keep only channels where LOF < threshold for any of three time series
lof_feats = lof_feats[lof_feats.lof_any == 1]
# Manually inspect rejected channels
rejected_channels = lof_feats.reset_index()
raw_rejected = raw.copy().pick_channels(ch_names=rejected_channels['channel'].tolist())
# raw.pick_channels(ch_names = rejected_channels['channel'].tolist())
#raw.plot()

#%% Visual QC for bad-channel detection (LOF + features)
present = set(raw.ch_names)
low_features = _keep_present(low_features, present, "channel")
# high_features = _keep_present(high_features, present, "channel")
dx_features = _keep_present(dx_features, present, "channel")
raw_lof_df = _keep_present(raw_lof_df, present, "channel")
combined = _keep_present(combined, present, "channel")
ch_names = [c for c in ch_names if c in present]
qc = pd.DataFrame({"channel": ch_names})
qc = qc.merge(low_features, on="channel", how="left")
# qc = qc.merge(high_features, on="channel", how="left")
qc = qc.merge(dx_features, on="channel", how="left")
qc = qc.merge(raw_lof_df[["channel", "lof_raw_score"]], on="channel", how="left")
keep_cols = [
    "shaft",
    "recommendation",
    "n_feature_violations_local",
    "violated_features_local",
    "line_noise_ratio",
    "flatline_frac",
    "mean_abs_corr",
    "amp_range_uV",
    "slope_1f",
    "rel_beta"
]

for c in keep_cols:
    if c not in combined.columns:
        combined[c] = np.nan
qc = qc.merge(combined[["channel"] + keep_cols], on="channel", how="left")
qc["shaft"] = qc["shaft"].fillna(qc["channel"].apply(shaft_of))
# Automatic initial rejection from combined rule
qc["flag_reject"] = (qc["recommendation"] == "bad")
# Keep only channels that need manual review
review_mask = (
    qc["recommendation"].isin(["bad", "review"]) |
    qc["flag_reject"]
)
qc_review = qc.loc[review_mask].reset_index(drop=True)
print("\nChannels sent to manual QC viewer:")
print(qc_review[["channel", "recommendation", "flag_reject"]])

# Shaft map for navigator
shaft_map = qc.groupby("shaft")["channel"].apply(list).to_dict()
# Launch main visual QC viewer
if len(qc_review) == 0:
    print("No bad/review channels to inspect. Saving current bad-channel list.")
    flagged = qc.loc[
        qc["flag_reject"],
        ["channel"]
    ].copy()
    qc.to_csv(
        rf"D:\sleep_data\bad_channels\S{sub}_{night}_bad_channels.csv",
        index=False
    )
else:
    viewer = ChannelQCNavigator(
        raw=raw,
        raw_lp=raw_lp,
        qc_df=qc_review,
        sfreq=sampling_freq,
        win_sec=8.0,
        max_peers=10,
        start_idx=0,
        hypnogram=hypnogram,
        hypno_fs=hypno_fs
    )
    plt.show(block=True)
    # Save final decisions after closing viewer
    viewer._write_outputs()

#%% Remove final bad channels, apply CAR, and save final clean CAR file
if len(qc_review) == 0:
    final_qc = qc.copy()
else:
    final_qc = qc.copy()
    viewer_decisions = (
        viewer.qc[["channel", "flag_reject"]]
        .copy()
        .set_index("channel")["flag_reject"]
    )
    final_qc["flag_reject"] = final_qc.apply(
        lambda r: bool(viewer_decisions.loc[r["channel"]])
        if r["channel"] in viewer_decisions.index
        else bool(r["flag_reject"]),
        axis=1
    )
# Final bad channels defined directly from the final QC table
final_bad_channels = (
    final_qc.loc[final_qc["flag_reject"], "channel"]
    .dropna()
    .astype(str)
    .tolist()
)
# Keep only channels still present in raw
final_bad_channels = [
    ch for ch in final_bad_channels
    if ch in raw.ch_names
]
print("\nFinal bad channels to remove BEFORE CAR:")
print(final_bad_channels)
print(f"Number of bad channels: {len(final_bad_channels)}")
print(f"Number of channels before final bad-channel removal: {len(raw.ch_names)}")
# Drop final bad channels
raw_clean = raw.copy()
if len(final_bad_channels) > 0:
    raw_clean.drop_channels(final_bad_channels)
print(f"Number of channels after final bad-channel removal: {len(raw_clean.ch_names)}")
# Apply final macro CAR
macro_ref = mne.pick_types(
    raw_clean.info,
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
macro_ref_channels = [
    raw_clean.ch_names[p]
    for p in macro_ref
]
if len(macro_ref_channels) == 0:
    raise RuntimeError("No macro/sEEG/ECoG channels left for CAR.")
print(f"\nMacro channels used for final CAR: {len(macro_ref_channels)}")
print(macro_ref_channels)
raw_clean = raw_clean.set_eeg_reference(
    ref_channels=macro_ref_channels,
    ch_type="seeg"
)

# Save final CAR file
raw_clean.save(
    final_car_path,
    overwrite=True
)
print(f"\nSaved CAR file -> {final_car_path}")

#%% restart kernel
os._exit(0)
