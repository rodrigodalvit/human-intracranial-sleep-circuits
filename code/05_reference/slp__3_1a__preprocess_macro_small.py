"""
Preprocessing Pipeline for Intracranial and Scalp EEG Recordings (New Version)
Rodrigo Dalvit
----------------------------------------------------------------------------

This script preprocesses intracranial (sEEG) and scalp EEG recordings stored in
MATLAB v7.3 `.mat` files, converting them into MNE-compatible `.fif` format for
subsequent analyses. It is optimized for smaller datasets where all channels can
fit into memory simultaneously.

Main Features:
---------------
1. Data Import: Loads `.mat` files using `hdf5storage`, extracts time series 
   and metadata (sampling rate, channel names, timestamps).
2. Channel Metadata Integration: Merges channel numbers with subject-specific
   dictionaries and electrode configuration files (LeGUI) to assign names and types.
3. Preprocessing:
   - Applies notch filtering to remove 60 Hz line noise.
   - Resamples to a user-specified frequency (default: 256 Hz).
   - Performs common average referencing (CAR) for both macro and scalp channels.
4. Bipolar Referencing: Automatically generates and applies bipolar montages 
   for accepted macro contacts based on LeGUI metadata.
5. Channel Selection: Retains only accepted macro contacts and relevant 
   physiological channels (scalp, EOG, EMG, ECG).
6. Export: Saves both CAR and bipolar-referenced datasets as `.fif` files, 
   compatible with the MNE-Python ecosystem.
   
Notes:
------
- This workflow assumes subject-specific metadata files:
  - `Subject##_dictionary.xlsx` (electrode names and types)
  - `Subject##_electrodes.csv` (LeGUI electrode status and labels)
"""

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
import mne
import datetime
if not hasattr(np, 'unicode_'):  # Fix for NumPy ≥ 2.0
    np.unicode_ = np.str_
import hdf5storage

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Parameters
sub = '16' # developed for sub16
night = '1'
file_path = f'D:\sleep_data\sub0{sub}\sleep_{night}\Macro\S0{sub}_Macro.mat'
dictionary_path = f'D:/sleep_data/electrodes/Subject{sub}_dictionary.xlsx'
legui_path = f'D:\sleep_data\electrodes\Subject{sub}_electrodes.csv'
save_path = rf'D:\sleep_data\fif\S{sub}_{night}_car.fif'
sampling_freq = 256

#%% Convert MAT to MNE Object
# Load .MAT data and format
# Load the .MAT (v7.3) dataset using hdf5storage
data = hdf5storage.loadmat(file_path) # , variable_names = ['foo', 'bar']
# Convert time series data from uV to Volts, which MNE expects
time_series = data['time_series'] * 1e-6
# Merge channel numbers with channel dictionary
# (MNE will not accept numbers as channel names)
ch_names = tuple(data['meta_data']['channel_names'][0][0])
ch_names = pd.DataFrame(ch_names, columns = ['number'])
ch_dictionary = pd.read_excel(dictionary_path)
ch_names = ch_names.merge(ch_dictionary, how = 'inner', on = 'number')
# Create list of channel types to pass to MNE info object
channel_map = {'macro' : 'seeg',
               'scalp' : 'eeg',
               'ecg' : 'ecg',
               'emg' : 'emg',
               'eog' : 'eog',
               'micro' : 'misc',
               'ttl' : 'stim',
               'vitals' : 'bio',
               'empty' : 'misc'}
ch_names = ch_names.assign(ch_types = ch_names.type.map(channel_map))
# Sampling Frequency
sfreq = data['meta_data']['sampling_rate'].astype(np.int64)[0][0][0]
# NSx raw timestamps are formatted YYYY-MM-?-DD-HH-MM-SS-MSMSMS
# (so you do not use the third element in the timestamp; 
#  also, MNE only accepts timestamps in the UTC timezone)
raw_time = data['meta_data']['time_stamp'][0][0][0][0].astype(np.int64)
time_start = datetime.datetime(raw_time[0], raw_time[1], raw_time[3], 
                               raw_time[4], raw_time[5], raw_time[6], 
                               raw_time[7], tzinfo = datetime.timezone.utc)
# Convert tmin/tmax to sample numbers if crop times were specified
if ('tmin' in locals() or 'tmin' in globals()):
    tmin = (tmin - time_start).total_seconds()
    tmax = (tmax - time_start).total_seconds()

#%% Create MNE Raw object
# Create Raw object from numpy array and meta-data
info = mne.create_info(ch_names = ch_names.name.to_list(),
                       sfreq = sfreq,
                       ch_types = ch_names.ch_types.to_list())
raw = mne.io.RawArray(data = time_series,
                      info = info)
# Set the starting timestamp
raw.set_meas_date(time_start)

#%% Preprocessing
if ('tmin' in locals() or 'tmin' in globals()):
    print('Start time:', tmin, '| Stop time:', tmax)
    raw.crop(tmin = tmin, tmax = tmax)

#%% Filter and decimate
# Bandpass Filter
# (Note that the .NS3 files already had an 0.3 - 500 Hz filter applied at the
# hardware level)
#raw.filter(l_freq = None, h_freq = 60, n_jobs = -1)

# Notch filter to remove 60 Hz line noise
raw.notch_filter(np.arange(60, sampling_freq/2, 60))
# Downsample via decimation
# (it applies a low-pass filter at half the desired sampling rate prior to
# decimation in order to prevent aliasing)
raw.resample(sfreq = sampling_freq)

#%% Re-reference
# Macro CAR
macro_ref = ch_dictionary[ch_dictionary['type'] == 'macro']['name'].to_list()
raw = raw.set_eeg_reference(ref_channels=macro_ref, ch_type='seeg') # you can do ref_channels = 'average' if you want to include white contacts
# Scalp CAR
scalp_ref = ch_dictionary[ch_dictionary['type'] == 'scalp']['name'].to_list()
raw = raw.set_eeg_reference(ref_channels=scalp_ref, ch_type='eeg')

#%% Subset electrodes
# LeGUI channel selection (but keep scalp, eog, and ecg)
print('Original channel count:', len(raw.info.ch_names))
legui_df = pd.read_csv(legui_path)
# legui_drop = legui_df.loc[(legui_df.status == 'accept') & (legui_df.type == 'macro')]
legui_drop = legui_df.loc[legui_df['region_type'].isin(['Gray', 'White']) & (legui_df.type == 'macro')]
legui_channels = legui_drop.elec_label.to_numpy()
other_channels = ch_dictionary.loc[ch_dictionary['type'].isin(['scalp', 'emg', 'eog', 'ecg']), 'name'].astype(str)
keep_channels_2 = legui_channels.tolist() + other_channels.tolist()
raw = raw.pick_channels(keep_channels_2)
print('Channels after LeGUI selection:', len(raw.ch_names))

#%% Export
#raw.plot()

# Note that MNE saves data to the .FIF file format, which has a maximum size
# of 2GB. Files larger than this are automatically split into numbered files.
# When reading those files back into MNE, you only need to specify the first,
# unnumbered file name. It will automatically look for the numbered splits,
# but those files need to be in the same folder.
raw.save(save_path, overwrite=True)