#!/usr/bin/env python
# coding: utf-8
# You will need to install the Kleen Lab's IED detector manually by downloading it from GitHub,
# dragging it into your environment library folder, and renaming it. Then drag the contents of
# the linelength_event_detector sub-folder into the main folder. Conda doesn't like importing
# packages (linelength_event_detector) if they have a sub-folder with the exact same name.

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt

from linelength_event_detector.lldetect_events import lldetect_events
import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Helpers
class IEDNavigator:
    def __init__(self, raw, centers_sec, ied_ids, ied2ch, win=1.5, max_ch=24):
        self.raw = raw
        self.centers = centers_sec
        self.ids = ied_ids
        self.i2c = ied2ch
        self.win = float(win)
        self.max_ch = int(max_ch)

        # start at first valid IED (inside bounds)
        self.sfreq = float(raw.info['sfreq'])
        self.total = raw.times[-1]
        self.idx = 0
        self._ensure_valid_index(0, step=+1)

        # make figure
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self._draw()

    def _ensure_valid_index(self, start_idx, step):
        i = int(start_idx)
        n = len(self.centers)
        half = self.win / 2
        # find next index whose window fits in file bounds
        while 0 <= i < n:
            c = float(self.centers[i])
            if (c - half) >= 0 and (c + half) <= self.total:
                self.idx = i
                return True
            i += step
        return False

    def _current_channels(self):
        ied = int(self.ids[self.idx])
        chans = [ch for ch in self.i2c.get(ied, []) if ch in self.raw.ch_names]
        if not chans:
            # fallback: show top channels by variance in the window (keeps plot non-empty)
            return self.raw.ch_names[:min(self.max_ch, len(self.raw.ch_names))]
        return chans[:self.max_ch]  # cap to keep readable

    def _current_window(self):
        c = float(self.centers[self.idx])
        return (c - self.win/2, c + self.win/2, c)

    def _draw(self):
        self.ax.clear()
        t0, t1, c = self._current_window()
        chans = self._current_channels()
        picks = mne.pick_channels(self.raw.ch_names, include=chans)

        # pull data for the window
        s0 = int(np.floor(t0 * self.sfreq))
        s1 = int(np.ceil (t1 * self.sfreq))
        data = self.raw.get_data(picks=picks, start=s0, stop=s1)  # shape: (n_ch, n_samp)
        times = np.arange(s0, s1) / self.sfreq

        # simple stacked plot (no scaling magic): each channel offset vertically
        if data.size == 0:
            self.ax.text(0.5, 0.5, 'No data in window', ha='center', va='center', transform=self.ax.transAxes)
        else:
            # robust scale: divide each channel by its P95 to normalize amplitudes
            scale = np.nanpercentile(np.abs(data), 95, axis=1)
            scale[scale == 0] = 1.0
            norm = (data.T / scale).T

            offsets = np.arange(len(chans))[::-1]  # top-to-bottom
            for k, ch in enumerate(chans):
                self.ax.plot(times, norm[k] + offsets[k], lw=0.8)

            # center line
            self.ax.axvline(c, ls='--', lw=1.2)

            # y-ticks as channel labels
            self.ax.set_yticks(offsets)
            self.ax.set_yticklabels(chans)

        ied = int(self.ids[self.idx])
        ch_text = ", ".join(self._current_channels()[:10]) + ("..." if len(self._current_channels()) > 10 else "")
        self.ax.set_xlim(t0, t1)
        self.ax.set_xlabel("Time (s)")
        self.ax.set_title(f"IED #{ied} at {c:.3f}s  |  channels: {ch_text}\n(←/→ to navigate, +/- to change window)")
        self.fig.tight_layout()
        self.fig.canvas.draw_idle()

    def _on_key(self, ev):
        if ev.key in ('right', '.'):
            if self._ensure_valid_index(self.idx + 1, step=+1):
                self._draw()
        elif ev.key in ('left', ','):
            if self._ensure_valid_index(self.idx - 1, step=-1):
                self._draw()
        elif ev.key in ('+', '='):
            self.win = max(0.5, self.win * 1.25)
            # keep current center valid
            self._ensure_valid_index(self.idx, step=+1 if self.win < (self.total/2) else 0)
            self._draw()
        elif ev.key in ('-', '_'):
            self.win = max(0.25, self.win / 1.25)
            self._draw()
            
#%% Parameters
# restart kernel
# os._exit(0)

sub = '52'
night = '3'
sampling_freq = 256

fif_path = rf'D:\sleep_data\fif\S{sub}_{night}_car.fif'
dictionary_path = rf'D:\sleep_data\electrodes\Subject{sub}_dictionary.xlsx'

ied_path = rf'D:\sleep_data\IED\S{sub}_{night}_IED.csv'
    
#%% IED Detection
raw = mne.io.read_raw_fif(fif_path, preload = True, verbose = False)
# Select only macroelectrodes
# raw.pick(["eeg", "eog", "ecg"])
raw.pick_types(seeg = True, ecog = True)
ied_data = raw.get_data()
#  Inputs: d = list of float values (EEG data)
#          sfx = scalar (sampling frequency)
# Outputs: ets = 2d list (each row is one event; column 0 is start times
#                of each event; column 1 is stop times)
#          ech = 1d list of strings (each string is 1 event, each element
#                in string is the number of the channel involved)
ets, ech = lldetect_events(d = ied_data, sfx = sampling_freq)
# Split the channel numbers by their common divider, a comma
channels = pd.DataFrame(ech)[0].str.split(',')
# Convert IED times into a pandas dataframe for easier munging
ied_times = pd.DataFrame(data=ets, columns=['start', 'stop'])
# Initialize iterators
ied_df = pd.DataFrame()
ied_number = 0
# For every list of channels in the big list
for index in np.arange(0, len(channels)):
    # select the IED start/stop times for this IED
    times = ied_times.iloc[index]
    # advance the IED unique identifier
    ied_number = ied_number + 1
    # for every channel in the list of channels
    # that observed this particular IED
    for sub_index in np.arange(0, len(channels[index])):
        # since each list ends with a comma, each IED
        # will have a fake "empty" channel its end
        if channels[index][sub_index] == '':
            continue
        ch_index = int(channels[index][sub_index])
        ch_name = raw.ch_names[ch_index]
        # create the entry for this channel-IED combo
        ied_series = pd.DataFrame((ied_number,
                                   ch_name,
                                   ied_times.iloc[index][0],
                                   ied_times.iloc[index][1]))
        # add to the growing big dataframe
        ied_df = pd.concat([ied_df, ied_series.transpose()])
# Formatting
ied_df.columns = ['ied_number', 'name', 'start_time', 'stop_time']
ied_df.ied_number = ied_df.ied_number.astype(int)
# Merge with channel meta-data
macro_df = pd.read_excel(dictionary_path)
ied_df = ied_df.merge(macro_df, on='name')
ied_df['ROI'] = ied_df['laterality'] + '_' + ied_df['region']
# Convert start/stop times from 'samples' to 'seconds'
ied_df['start_time'] = ied_df['start_time'] / sampling_freq
ied_df['stop_time'] = ied_df['stop_time'] / sampling_freq

#%% Quality Control (Visual)
# # ---- Build: one row per IED (unique onset) ----
# ied_uni = (ied_df.sort_values(['ied_number','start_time'])
#                  .drop_duplicates('ied_number'))
# centers = ied_uni['start_time'].to_numpy(float)
# ied_ids = ied_uni['ied_number'].astype(int).to_numpy()

# # Map IED -> list of channels that fired it
# ied2ch = (ied_df.groupby('ied_number')['name']
#           .apply(lambda s: list(dict.fromkeys(s)))
#           .to_dict())

# # ---- Ask user whether to run the visual QC ----
# resp = input("Run IED visual quality control viewer? (y/n): ").strip().lower()

# if resp in ("y", "yes"):
#     print("Launching visual QC window... (use ←/→ to navigate, +/- to zoom)")
#     nav = IEDNavigator(raw, centers, ied_ids, ied2ch, win=1.5, max_ch=24)
#     plt.show()
# else:
#     print("Visual QC skipped.")

#%% Save
ied_df.to_csv(ied_path, index = False)
