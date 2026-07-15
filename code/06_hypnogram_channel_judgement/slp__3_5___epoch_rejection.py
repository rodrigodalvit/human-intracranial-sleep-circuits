#!/usr/bin/env python
# coding: utf-8

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
import mne
from mne_features.feature_extraction import extract_features
from sklearn.neighbors import LocalOutlierFactor
import matplotlib.pyplot as plt

from utils__helpers_macro import robust_zscore
import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Helpers
class EpochLOFQC:
    def __init__(self, raw, qc_tbl, lof_long, chan_order, sfreq, epoch_len, save_path, max_ch_show=24):
        self.raw = raw
        self.qc = qc_tbl.reset_index(drop=True)
        self.lof_long = lof_long.copy()
        self.chan_order = list(chan_order)
        self.sfreq = float(sfreq)
        self.ep_len = float(epoch_len)
        self.max_ch_show = int(max_ch_show)
        self.save_path = str(save_path)
        self.idx = 0
        self._ensure_valid_index(0, step=+1)

        # pre-make figure with two axes: top traces, bottom LOF bars
        self.fig = plt.figure(figsize=(12, 7))
        gs = self.fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.25)
        self.ax_traces = self.fig.add_subplot(gs[0, 0])
        self.ax_bars   = self.fig.add_subplot(gs[1, 0])

        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        print("Keys: ←/→ prev/next  |  SPACE toggle reject  |  S save CSV  |  +/- zoom window")
        self.win_scale = 1.0   # 1× epoch window; grow/shrink with +/- for context
        self._draw()

    def _ensure_valid_index(self, start_idx, step):
        i = int(start_idx)
        n = len(self.qc)
        while 0 <= i < n:
            self.idx = i
            return True
            i += step
        return False

    def _epoch_window_samples(self):
        row = self.qc.iloc[self.idx]
        start = int(row['start_samp'])
        stop  = int(row['stop_samp'])
        # expand around center with win_scale
        center = (start + stop) / 2.0
        half = (stop - start) / 2.0 * self.win_scale
        s0 = int(max(int(center - half), int(self.raw.first_samp)))
        s1 = int(min(int(center + half), int(self.raw.last_samp) + 1))
        return s0, s1

    def _bad_channels_this_epoch(self):
        row = self.qc.iloc[self.idx]
        return list(row['bad_ch_list'])

    def _lof_series_this_epoch(self):
        e = int(self.qc.iloc[self.idx]['lof_epoch'])
        s = self.lof_long[self.lof_long['epoch'] == e][['channel', 'lof']].set_index('channel').reindex(self.chan_order)
        return s['lof']

    def _pick_channels_to_plot(self):
        bads = self._bad_channels_this_epoch()
        if bads:
            # show all bad channels (up to max) + fill with others to keep context
            bads = [ch for ch in bads if ch in self.raw.ch_names]
            others = [ch for ch in self.raw.ch_names if ch not in bads]
            show = (bads + others)[:self.max_ch_show]
        else:
            show = self.raw.ch_names[:min(self.max_ch_show, len(self.raw.ch_names))]
        return show

    def _draw(self):
        self.ax_traces.clear()
        self.ax_bars.clear()

        s0, s1 = self._epoch_window_samples()
        t = np.arange(s0, s1) / self.sfreq
        chans = self._pick_channels_to_plot()
        picks = mne.pick_channels(self.raw.ch_names, include=chans)
        data = self.raw.get_data(picks=picks, start=s0, stop=s1)

        # robust per-channel scaling for visibility
        if data.size > 0:
            scale = np.nanpercentile(np.abs(data), 95, axis=1)
            scale[scale == 0] = 1.0
            norm = (data.T / scale).T

            offsets = np.arange(len(chans))[::-1]
            bad_set = set(self._bad_channels_this_epoch())
            for k, ch in enumerate(chans):
                lw = 1.0
                # thicker line for channels that tripped LOF
                this_lw = 1.8 if ch in bad_set else lw
                self.ax_traces.plot(t, norm[k] + offsets[k], lw=this_lw)

            # vertical lines at epoch exact boundaries
            ep_start = int(self.qc.iloc[self.idx]['start_samp']) / self.sfreq
            ep_stop  = int(self.qc.iloc[self.idx]['stop_samp'])  / self.sfreq
            self.ax_traces.axvline(ep_start, ls='--')
            self.ax_traces.axvline(ep_stop,  ls='--')

            self.ax_traces.set_yticks(offsets)
            self.ax_traces.set_yticklabels(chans)
            self.ax_traces.set_xlim(t[0], t[-1])
        else:
            self.ax_traces.text(0.5, 0.5, 'No data in window', ha='center', va='center', transform=self.ax_traces.transAxes)

        # LOF bar plot
        s = self._lof_series_this_epoch()
        s_sorted = s.sort_values()  # low (more outlier) first
        self.ax_bars.bar(range(len(s_sorted)), s_sorted.values)
        self.ax_bars.axhline(lof_thr, color='r', linestyle='--', linewidth=1.2)
        self.ax_bars.set_xticks(range(len(s_sorted)))
        # show only every nth label to keep readable if many channels
        step = max(1, len(s_sorted)//20)
        xtlbls = [lbl if (i % step == 0) else "" for i, lbl in enumerate(s_sorted.index)]
        self.ax_bars.set_xticklabels(xtlbls, rotation=90)
        self.ax_bars.set_ylabel('LOF (higher is better)')
        self.ax_bars.set_xlabel('Channels (sorted by LOF)')

        # Title with status
        row = self.qc.iloc[self.idx]
        status = "REJECT" if bool(row['flag_reject']) else "KEEP"
        self.ax_traces.set_title(
            f"N2/N3 epoch #{int(row['lof_epoch'])}   "
            f"t=[{row['start_sec']:.2f}, {row['stop_sec']:.2f}] s   "
            f"bad_ch={int(row['n_bad_ch'])}   "
            f"[{status}]   "
            f"(←/→ nav, SPACE toggle, S save, +/- zoom)"
        )
        self.fig.tight_layout()
        self.fig.canvas.draw_idle()

    def _on_key(self, ev):
        if ev.key in ('right', '.'):
            if self._ensure_valid_index(self.idx + 1, step=+1): self._draw()
        elif ev.key in ('left', ','):
            if self._ensure_valid_index(self.idx - 1, step=-1): self._draw()
        elif ev.key == ' ':
            # toggle reject/keep
            self.qc.loc[self.idx, 'flag_reject'] = not bool(self.qc.loc[self.idx, 'flag_reject'])
            self._draw()
        elif ev.key in ('s', 'S'):
            self._save_qc_csv()
        elif ev.key in ('+', '='):
            self.win_scale = min(4.0, self.win_scale * 1.25)
            self._draw()
        elif ev.key in ('-', '_'):
            self.win_scale = max(0.5, self.win_scale / 1.25)
            self._draw()

    def _save_qc_csv(self):
        # Rebuild a bad_epochs-like table but only for flagged epochs
        flagged = self.qc[self.qc['flag_reject']].copy()    
        if flagged.empty:
            print("No epochs flagged; writing empty file.")    
        out = flagged[['start_samp', 'stop_samp']].copy()    
        # Pad ±1 s
        pad_samp = int(round(self.sfreq * 1.0))    
        out['start'] = (
            out['start_samp'] - pad_samp
        ).clip(lower=int(self.raw.first_samp))    
        out['stop'] = (
            out['stop_samp'] + pad_samp
        ).clip(upper=int(self.raw.last_samp) + 1)    
        out = out[['start', 'stop']].astype('int64')    
        out['start_time'] = (
            out['start'] - int(self.raw.first_samp)
        ) / float(self.sfreq)    
        out['stop_time'] = (
            out['stop'] - int(self.raw.first_samp)
        ) / float(self.sfreq)    
        out['duration_sec'] = out['stop_time'] - out['start_time']    
        # Save side-by-side with automatic output
        base, ext = os.path.splitext(self.save_path)
        qc_path = f"{base}_qc{ext}"    
        out.to_csv(qc_path, index=False)    
        print(f"[QC] Saved {len(out)} epochs to: {qc_path}")

#%% Parameters
sub = '52'
night = '3'
fif_path = rf'D:\sleep_data\fif\S{sub}_{night}_car.fif'
potato_path = rf'D:\sleep_data\hypnograms\S{sub}_{night}_potatogram.csv'

bad_epoch_path = rf'D:\sleep_data\bad_epochs\S{sub}_{night}_bad_epochs.csv'

# sampling_freq = 256 # Hz
epoch_length = 3 # seconds
lof_threshold = -2
chan_threshold = 3

#%% Load Data
raw = mne.io.read_raw_fif(fif_path, preload = True, verbose = False)
# Select only macroelectrodes
raw.pick_types(seeg = True, ecog = True)
# Load the upsampled hypnogram
hypnogram = np.loadtxt(potato_path, delimiter = ',')
sampling_freq = float(raw.info["sfreq"])

#%% Epoch Data
# Add hypnogram as a channel to the Raw object
# (optional safety — will only fire if something’s actually off) HP
assert hypnogram.ndim == 1, "Hypnogram should be 1-D."
assert hypnogram.size == raw.n_times, "Hypnogram length must match raw.n_times."

# Hypnogram dictionary: 
# (-2) = Unassigned
# (-1) = Artifact
# (0) = Awake
# (1) = N1
# (2) = N2
# (3) = N3
# (4) = REM 
# Re-value sleep stages for incorporation into Epochs object
hypnogram[(hypnogram != 2) & (hypnogram != 3)] = 0
hypnogram[(hypnogram == 2) | (hypnogram == 3)] = 1
# Create raw object from the hypnogram
hypnogram = hypnogram[np.newaxis, :]
hypno_info = mne.create_info(ch_names = ['hypno'], 
                             sfreq = raw.info['sfreq'], 
                             ch_types = ['misc'])
hypno = mne.io.RawArray(data = hypnogram,
                        info = hypno_info,
                        first_samp = raw.first_samp)
raw.add_channels([hypno], force_update_info = True)

#%% Create fixed-length epoch events safely
sfreq = float(raw.info["sfreq"])
samples_per_epoch = int(round(sfreq * epoch_length))
step = samples_per_epoch  # keep this if later code expects "step"
start_samp = int(raw.first_samp)
last_samp = int(raw.last_samp)
# Last possible onset that still allows a complete epoch
last_valid_onset = last_samp - samples_per_epoch + 1
epoch_onsets = np.arange(start_samp, last_valid_onset + 1, samples_per_epoch, dtype=int)
epoch_stim = np.column_stack([epoch_onsets, np.zeros(len(epoch_onsets), dtype=int),
                              np.ones(len(epoch_onsets), dtype=int)]).astype(int)
used_until_samp = (epoch_onsets[-1] + samples_per_epoch if len(epoch_onsets) > 0
                   else start_samp)
leftover_samp = (last_samp + 1) - used_until_samp
if leftover_samp > 0:
    tail_onset = (used_until_samp - start_samp) / sfreq
    tail_dur = leftover_samp / sfreq
    ann = mne.Annotations(onset=[tail_onset], duration=[tail_dur],
                          description=["BAD_leftover"])
    raw.set_annotations(raw.annotations + ann)
    print(f"Annotated leftover tail: {tail_dur:.3f} s")
else:
    print("No leftover tail.")       
# Create a dummy numpy event array and MNE info object
# and use them to create an empty dummy Raw channel
events_info = mne.create_info(ch_names = ['epoch_stim'], sfreq = raw.info['sfreq'], 
                              ch_types = ['stim'])
empty_events = np.zeros((1, len(raw.times)))
events_channel = mne.io.RawArray(empty_events, events_info)
# Create an event dictionary
event_dictionary = {'epoch_start' : 1}

#%% Epoch data using dummy stim data in the new channel
# Update the empty stim channel with the formatted epoch start times
raw.add_channels([events_channel], force_update_info = True)
raw.add_events(epoch_stim, 'epoch_stim')

# Find events and create epochs
events = mne.find_events(raw, 
                         stim_channel = 'epoch_stim', 
                         #shortest_event = sampling_freq * epoch_length,
                         shortest_event = 1,
                         initial_event = True)

sfreq = float(raw.info['sfreq'])
samples_per_epoch = int(sfreq * epoch_length)

epochs = mne.Epochs(raw, 
                    preload = True, 
                    events = events, 
                    event_id = event_dictionary, 
                    baseline = None,
                    verbose = True,
                    tmin = 0, 
                    # tmax = epoch_length)
                    tmax=(samples_per_epoch - 1) / sfreq,   # MINIMAL FIX: exact #samples/epoch
                    reject_by_annotation='on'                # MINIMAL ADD: drop leftover epoch (BAD_leftover)
)

# Drop the event channel before exporting data
if 'epoch_stim' in epochs.ch_names: ## add HP
    epochs = epochs.drop_channels(['epoch_stim'])

#%% Select epochs with more than 50% N2/3 sleep and save their sample number start times
# Get epoched hypnogram and get SWS% per epoch
# hypochs = epochs.get_data(picks = ['hypno']).squeeze()
# hypochs = hypochs.mean(axis = 1).transpose()
# hypochs = pd.DataFrame(hypochs, columns = ['hypno_score'])

# Get epoched hypnogram and get SWS% per epoch (0/1 → mean over time)
hypochs = epochs.copy().pick(['hypno']).get_data()[:, 0, :].mean(axis=1)
hypochs = pd.DataFrame({'hypno_score': hypochs})

# Keep epochs with more than 50% N2/N3 sleep
# nopochs = pd.Series(hypochs[hypochs['hypno_score'] <= 0.50].index)
# hypochs = pd.Series(hypochs[hypochs['hypno_score'] > 0.50].index)
# Keep epochs with more than 50% SWS
scores = hypochs['hypno_score']          # keep the DataFrame intact
nopochs = scores.index[scores <= 0.50].to_numpy()   # indices to drop
keep_idx = scores.index[scores >  0.50].to_numpy()  # indices to keep
scores = hypochs['hypno_score'].fillna(0.0)

# Remove hypno channel and get data
# epochs = epochs.drop_channels(['hypno'])
# data = epochs.get_data()

# Delete non-SWS epochs
# data = np.delete(data, nopochs, axis = 0)

# Remove hypno channel and get data
if 'hypno' in epochs.ch_names:                # minimal safety
    epochs = epochs.drop_channels(['hypno'])

data = epochs.get_data()                      # (n_epochs, n_ch, n_times)

# Keep only SWS-dominant epochs (from previous step)
# assumes you created: keep_idx = scores.index[scores > 0.50].to_numpy()
data = data[keep_idx, :, :]

#%% Feature Extraction
# Extract scalar features:
# Input is (n_epochs, n_channels, n_times)
# Output is (n_epochs, n_channels * n_features)
# Make sure names align with data's channel axis
ch_names = [ch for ch in epochs.ch_names if ch not in ('hypno', 'epoch_stim')]
assert data.shape[1] == len(ch_names), \
    f"Channel mismatch: data has {data.shape[1]} ch, ch_names has {len(ch_names)}"
    
mf_scalar = extract_features(data, 
                             # sfreq = sampling_freq, 
                             sfreq=float(epochs.info['sfreq']),      # use actual sampling rate in the Epochs
                             selected_funcs = ['mean', 'variance', 'std', 'ptp_amp', 
                                               'skewness', 'kurtosis', 'rms', 'quantile', 
                                               'zero_crossings', 'hurst_exp'], 
                             ch_names = epochs.ch_names, 
                             return_as_df = True, 
                             n_jobs = -1)
# Extract array features:
# Output array of (n_epochs, n_channels * n_features)
# but note that the second dimension will be a multi-index
# Use the actual sfreq from epochs to avoid tiny drift issues
sfreq = float(epochs.info['sfreq'])
nyq = sfreq / 2.0
eps = 1e-6  # stay strictly below Nyquist to avoid edge issues
freq_bands = np.array([0.5, 4, 8, 13, 30, 50, 70, 100, nyq - eps])
mf_params = {"pow_freq_bands__freq_bands": freq_bands,
             "spect_slope__fmin": 0.3, "spect_slope__fmax": nyq - eps}
# Ensure ch_names align with data's channel axis
ch_names = [ch for ch in epochs.ch_names if ch not in ('hypno', 'epoch_stim')]
assert data.shape[1] == len(ch_names), \
    f"Channel mismatch: data has {data.shape[1]} ch, ch_names has {len(ch_names)}"
mf_array = extract_features(data, 
                            # sfreq = sampling_freq, 
                            sfreq = sfreq,
                            selected_funcs = ['pow_freq_bands', 'spect_slope'], 
                            funcs_params = mf_params, 
                            ch_names = epochs.ch_names, 
                            return_as_df = True, 
                            n_jobs = -1)

#%% Feature Munging
# # Scalar features - Reshape multi-index to long - Original version
# mf_scalar = mf_scalar.unstack().reset_index()
# mf_scalar.columns = ['feature', 'channel', 'epoch', 'value']
# HP version
# Works even if columns are (channel, feature) or (feature, channel)
# stack both column levels to long
mf_scalar = mf_scalar.stack().stack().reset_index()
mf_scalar.columns = ['epoch', 'col1', 'col2', 'value']
# infer which is feature vs channel by name if available; else keep your target order
names = (mf_scalar.columns.name, getattr(mf_scalar, 'columns', None))
# Try to use original MultiIndex names if present
if isinstance(mf_scalar.columns, pd.MultiIndex) and mf_scalar.columns.names:
    pass  # not needed here; we already flattened above
# Reorder to: feature, channel, epoch, value
# Heuristic: if you know your extract puts columns as (channel, feature), swap accordingly:
feature_col, channel_col = 'col2', 'col1'  # (channel, feature) → swap
mf_scalar = mf_scalar.rename(columns={feature_col: 'feature', channel_col: 'channel'})
mf_scalar = mf_scalar[['feature', 'channel', 'epoch', 'value']]

# Array features - Reshape multi-index to long
mf_array = mf_array.unstack().reset_index()
mf_array.columns = ['long_feature', 'elec_feature', 'epoch', 'value']
# Extract channel and feature names from the aggregate output column
# (Note that channels with underscores in their name will break this)
# mf_array[['channel', 'feature']] = mf_array['elec_feature'].str.split('_', expand = True)
# Safer split: split only on the LAST underscore (so channel names with _ survive)
split = mf_array['elec_feature'].str.rsplit('_', n=1, expand=True)

# If the rsplit produced two parts, use them; else fall back to original split
if split.shape[1] == 2:
    mf_array[['channel', 'feature']] = split
else:
    mf_array[['channel', 'feature']] = mf_array['elec_feature'].str.split('_', n=1, expand=True)

# Convert to xarray
mf_array = mf_array[['channel', 'epoch', 'feature', 'value']]
# Append the scalar and array feature datasets:
mf_feats = pd.concat([mf_scalar, mf_array])
# Normalize features for comparability (robust z-score)
#mf_feats['zscore'] = mf_feats.groupby(['feature'])['value'].transform(zscore)
mf_feats['rzscore'] = mf_feats.groupby(['feature'])['value'].transform(robust_zscore)
mf_feats.drop(columns = ['value'], inplace = True)
# Convert to xarray
mf_feats = mf_feats.set_index(['channel', 'epoch', 'feature'])
mf_feats = mf_feats.to_xarray()
# Save meta-data for later
channels = mf_feats.channel.to_pandas()
# epochs = mf_feats.epoch.to_pandas()
epoch_index = mf_feats.epoch.to_pandas()   # <- renamed from 'epochs'

# Convert to numpy
# mf_feats = mf_feats.to_array().to_numpy().squeeze()
# Convert to numpy
arr = mf_feats.to_array().to_numpy().squeeze()  # shape: (channel, epoch, feature)
# (MINOR) Reorder to (epoch, channel, feature) for typical downstream usage
mf_feats = np.transpose(arr, (1, 0, 2))

#%% Local Outlier Factor
# Channel-wise LOF across N2/N3-dominant epochs
# mf_feats shape: (n_epochs, n_channels, n_features)
n_ep, n_ch, n_feat = mf_feats.shape
if n_ep < 6:
    raise RuntimeError(
        f"Too few N2/N3-dominant epochs for reliable LOF: n_ep={n_ep}."
    )
lof = np.empty((n_ch, n_ep), dtype=float)
for ci in range(n_ch):
    # For this channel, compare epochs using all extracted features
    X_ci = np.nan_to_num(mf_feats[:, ci, :], nan=0.0, posinf=0.0, neginf=0.0)
    n_neighbors = min(20, max(5, n_ep // 10), n_ep - 1)
    clf = LocalOutlierFactor(n_neighbors=n_neighbors)
    _ = clf.fit_predict(X_ci)
    lof[ci, :] = clf.negative_outlier_factor_
# Convert from wide to long format
lof = pd.DataFrame(lof, index=channels, columns=epoch_index)
lof = lof.rename_axis("channel").reset_index()
lof = lof.melt(id_vars="channel", var_name="epoch", value_name="lof")
lof["epoch"] = lof["epoch"].astype(int)

#%% Rejection Thresholding
# Epoch rejection is all-or-none. An epoch must be deleted from all channels if it is rejected at all. Thus, if an epoch is selected as abnormal in more than N channels, the epoch times will be marked and saved to later remove any sleep events detected during those times.
# Create a table of channel counts with LOF < threshold for each epoch
# epoch_ct = lof[['epoch', 'lof']].loc[lof['lof'] < lof_threshold].groupby(['epoch']).count().reset_index()
# Get epochs over the channel count threshold, these will be rejected
# below_lof = epoch_ct.loc[epoch_ct['lof'] > chan_threshold, 'epoch']
# HP verion
# Count how many channels have LOF < threshold in each epoch
lof['epoch'] = lof['epoch'].astype(int)  # safety
epoch_ct = (
    lof.assign(bad=(lof['lof'] < lof_threshold))
       .groupby('epoch', as_index=False)['bad']
       .sum()
       .rename(columns={'bad': 'n_bad_ch'})
)

# Get epochs at/over the channel-count threshold → reject these
# Use >= if the threshold is inclusive; switch to > to keep your original strictness.
below_lof = epoch_ct.loc[epoch_ct['n_bad_ch'] >= chan_threshold, 'epoch'].to_numpy()

#%% Save rejected epochs for exclusion
sfreq = float(raw.info["sfreq"])
samples_per_epoch = int(round(sfreq * epoch_length))
# Use actual epochs that survived MNE epoching/rejection
epoch_onsets_samp = epochs.events[:, 0].astype(int)
# Keep only N2/N3-dominant epochs
sws_onsets_samp = epoch_onsets_samp[keep_idx]
# Build one row per N2/N3-dominant epoch
bad_epochs = pd.DataFrame({
    "lof_epoch": np.arange(len(sws_onsets_samp), dtype=int),
    "start": sws_onsets_samp,
    "stop": sws_onsets_samp + samples_per_epoch
})
# Keep only LOF-rejected epochs
bad_epochs = bad_epochs.loc[
    bad_epochs["lof_epoch"].isin(below_lof)
].copy()
# Pad ±1 s and clip to valid range
pad_samp = int(round(sfreq * 1.0))
bad_epochs["start"] = (
    bad_epochs["start"] - pad_samp
).clip(lower=int(raw.first_samp))
bad_epochs["stop"] = (
    bad_epochs["stop"] + pad_samp
).clip(upper=int(raw.last_samp) + 1)
bad_epochs = bad_epochs.astype({
    "start": "int64",
    "stop": "int64"
})
# Convert to seconds relative to recording start
bad_epochs["start_time"] = (
    bad_epochs["start"] - int(raw.first_samp)
) / sfreq
bad_epochs["stop_time"] = (
    bad_epochs["stop"] - int(raw.first_samp)
) / sfreq
bad_epochs["duration_sec"] = (
    bad_epochs["stop_time"] - bad_epochs["start_time"]
)
# Save
os.makedirs(os.path.dirname(bad_epoch_path), exist_ok=True)
bad_epochs.to_csv(bad_epoch_path, index=False)
print(f"Saved {len(bad_epochs)} bad epochs to: {bad_epoch_path}")

#%% Visual QC for LOF-rejected N2/N3 epochs
# # One row per N2/N3-dominant epoch, aligned to LOF epoch index 0..n_N23-1
# epoch_onsets_samp = epochs.events[:, 0].astype(int)
# n23_onsets_samp = epoch_onsets_samp[keep_idx]
# samples_per_epoch = int(round(float(raw.info["sfreq"]) * float(epoch_length)))
# # LOF threshold
# lof_thr = float(lof_threshold)
# # LOF already uses N2/N3-only epoch indices
# lof_n23 = lof[lof["epoch"].isin(np.arange(len(n23_onsets_samp)))].copy()
# # Count how many channels are bad in each N2/N3 epoch
# bad_counts = (lof_n23.assign(is_bad=lof_n23["lof"] < lof_thr)
#               .groupby("epoch", as_index=False)["is_bad"].sum()
#               .rename(columns={"is_bad": "n_bad_ch"}))
# # List which channels are bad in each N2/N3 epoch
# bad_lists = (lof_n23.loc[lof_n23["lof"] < lof_thr]
#              .groupby("epoch")["channel"].apply(list).reset_index()
#              .rename(columns={"channel": "bad_ch_list"}))
# # Merge bad counts and bad-channel lists
# bad_by_epoch = bad_counts.merge(bad_lists, on="epoch", how="left")
# bad_by_epoch["bad_ch_list"] = bad_by_epoch["bad_ch_list"].apply(
#     lambda x: x if isinstance(x, list) else [])
# # Build QC table
# qc_tbl = pd.DataFrame({"lof_epoch": np.arange(len(n23_onsets_samp), dtype=int),
#                        "start_samp": n23_onsets_samp,
#                        "stop_samp": n23_onsets_samp + samples_per_epoch})
# qc_tbl = qc_tbl.merge(bad_by_epoch, left_on="lof_epoch", right_on="epoch",
#                       how="left").drop(columns=["epoch"])
# qc_tbl["n_bad_ch"] = qc_tbl["n_bad_ch"].fillna(0).astype(int)
# qc_tbl["bad_ch_list"] = qc_tbl["bad_ch_list"].apply(
#     lambda x: x if isinstance(x, list) else [])
# # Initial decision from LOF gate
# qc_tbl["flag_reject"] = qc_tbl["lof_epoch"].isin(below_lof)
# # Seconds for display
# qc_tbl["start_sec"] = (qc_tbl["start_samp"] - int(raw.first_samp)
#                        ) / float(raw.info["sfreq"])
# qc_tbl["stop_sec"] = (qc_tbl["stop_samp"] - int(raw.first_samp)
#                       ) / float(raw.info["sfreq"])
# # Channel order for LOF bar plot
# channel_order = list(lof["channel"].drop_duplicates())
# # Launch viewer
# qc_tbl_view = qc_tbl.loc[qc_tbl["flag_reject"]].reset_index(drop=True)
# resp = input("Launch LOF epoch visual QC? (y/n): ").strip().lower()
# if resp in ("y", "yes"):
#     if len(qc_tbl_view) == 0:
#         print("No LOF-rejected epochs to review.")
#     else:
#         viewer = EpochLOFQC(
#             raw=raw,
#             qc_tbl=qc_tbl_view,
#             lof_long=lof_n23[["channel", "epoch", "lof"]].copy(),
#             chan_order=channel_order,
#             sfreq=raw.info["sfreq"],
#             epoch_len=epoch_length,
#             save_path=bad_epoch_path,
#             max_ch_show=24)
#         plt.show()
# else:
#     print("Visual QC skipped.")
