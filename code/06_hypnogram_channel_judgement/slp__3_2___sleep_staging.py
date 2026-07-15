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
import yasa
import matplotlib.pyplot as plt

# Global style
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "svg.fonttype": "none",   # keeps text editable in Illustrator/Inkscape
    "pdf.fonttype": 42
})
import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Parameters
sub = '24'
night = '3'
fif_path = rf'D:\sleep_data\fif\S{sub}_{night}_car.fif'

hypno_path = rf'D:\sleep_data\hypnograms\S{sub}_{night}_hypnogram.csv'
potato_path = rf'D:\sleep_data\hypnograms\S{sub}_{night}_potatogram.csv'
fig_dir = r"D:\sleep_data\figures\hypnograms"
sampling_freq = 256

#%% Sleep Staging
# Validated on scalp EEG with 85% accuracy against expert consensus: https://doi.org/10.7554/eLife.70092
raw = mne.io.read_raw_fif(fif_path, preload = True, verbose = False)
times_hr = np.arange(raw.n_times) / sampling_freq / 3600
sls = yasa.SleepStaging(raw, 
                        eeg_name = 'C4', # required EEG channel, preferably central (C4 - M1)
                        eog_name = None, #'LOC', # optional EOG channel, preferably left LOC
                        emg_name = None # optional EMG channel, preferably chin
                        )
hypnogram = sls.predict()
# Print the results of automated sleep staging
print(pd.DataFrame(hypnogram, columns = ['sleep_stage'])['sleep_stage'].value_counts())
# Recode string hypnogram to integer hypnogram
hypnogram = yasa.hypno_str_to_int(hypno = hypnogram)
# Calculate sleep statistics
sleep_stats = yasa.sleep_statistics(hypno = hypnogram, sf_hyp = (1/30))
print(sleep_stats)
# Upsample hypnogram (30s resolution) for compatibility
# predicts the sleep stage for each 30s epoch
hypnogram = yasa.hypno_upsample_to_data(hypno = hypnogram,
                                        sf_hypno = (1/30),
                                        data = raw)
# Pick central electrode and plot
spectro_data = raw.copy().pick_channels(['C4']).get_data()[0]
fig = yasa.plot_spectrogram(data = spectro_data, 
                            sf = sampling_freq, 
                            hypno = hypnogram)
fig.savefig(os.path.join(fig_dir, f"S{sub}_{night}_spectrogram.jpg"), dpi=300, bbox_inches='tight')
plt.close(fig)

#%% Export hypnogram
# (hypnograms need to be 1D numpy arrays, so save it this way)
np.savetxt(hypno_path, hypnogram, delimiter = ",")

#%% Artifact Rejection (Riemann Potato)
boolean_artifacts, _ = yasa.art_detect(data = raw,
                                       sf = sampling_freq, 
                                       window = 5, # Window length of artifact evaluative epochs in seconds
                                       hypno = hypnogram, # this needs to be an upsampled hypnogram
                                       include = (1, 2, 3, 4), # Sleep stages to analyze
                                       method = 'covar', # Riemannian Potato algorithm
                                       threshold = 3, # Number of SD's for rejection
                                       verbose = 'info')
# Upsample artifact hypnogram (5s resolution) for compatibility
boolean_artifacts = yasa.hypno_upsample_to_data(hypno = boolean_artifacts,
                                                sf_hypno = (1/5),
                                                data = raw)
# Add -1 to hypnogram where artifacts were detected
processed_hypnogram = hypnogram.copy()
processed_hypnogram[boolean_artifacts] = -1
fig2 = yasa.plot_spectrogram(data = spectro_data, 
                             sf = sampling_freq, 
                             hypno = processed_hypnogram)

fig2.savefig(os.path.join(fig_dir, f"S{sub}_{night}_spectrogram_artifacts.jpg"), dpi=300, bbox_inches='tight')
plt.close(fig2)

#%% Export hypnogram with annotated artifacts
# (hypnograms need to be 1D numpy arrays, so save it this way)
np.savetxt(potato_path, processed_hypnogram, delimiter = ",")
