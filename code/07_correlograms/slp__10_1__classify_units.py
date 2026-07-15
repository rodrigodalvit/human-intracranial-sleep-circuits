#!/usr/bin/env python
# coding: utf-8

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import pandas as pd
import numpy as np

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Functions
def trough_to_peak_time(waveforms_df, sampling_rate=30000):
    """
    Calculate the trough-to-peak time for each neuron's average waveform (or will assign NaN if unit is positive-spiking).
    Parameters:
    - waveforms_df: A pandas DataFrame with columns 'unit_id', 'time_point', and 'amplitude'.
    - sampling_rate: The sampling rate in Hz. Default is 30000.
    Returns:
    - A DataFrame with columns 'unit_id' and 'trough_to_peak_time'.
    """
    # Reshape the data to wide format
    waveforms_wide = waveforms_df.pivot(index='time_point', columns='unit_id', values='amplitude')    
    unit_ids = []
    times_to_peak = []
    # Loop through each unit
    for unit in waveforms_wide.columns:
        # Check if the unit is positive-spiking
        if "pos" in unit:
            unit_ids.append(unit)
            times_to_peak.append(np.nan)
            continue
        # If the unit is negative-spiking, compute the trough-to-peak time
        waveform = waveforms_wide[unit].values
        trough_idx = np.argmin(waveform)
        peak_idx = trough_idx + np.argmax(waveform[trough_idx:])
        samples_to_peak = peak_idx - trough_idx
        time_to_peak = (samples_to_peak / sampling_rate) * 1000
        unit_ids.append(unit)
        times_to_peak.append(time_to_peak)
    # Create a DataFrame for the results
    results_df = pd.DataFrame({
        'unit_id': unit_ids,
        'trough_to_peak': times_to_peak
    })
    return results_df

def spike_width_fwhm(waveforms_df, sampling_rate=30000):
    """
    Calculate the Full Width at Half Maximum (FWHM) for each neuron's average waveform,
    distinguishing between positive and negative spiking units based on 'unit_id'.
    Parameters:
    - waveforms_df: A pandas DataFrame with columns 'unit_id', 'time_point', and 'amplitude'.
    - sampling_rate: The sampling rate in Hz. Default is 30000.
    Returns:
    - A DataFrame with columns 'unit_id' and 'fwhm'.
    """    
    waveforms_wide = waveforms_df.pivot(index='time_point', columns='unit_id', values='amplitude')
    unit_ids = []
    fwhm_values = []
    for unit in waveforms_wide.columns:
        waveform = waveforms_wide[unit].values
        if "_neg_" in unit:  # Negative-spiking unit
            half_amplitude = np.min(waveform) / 2
            reference_idx = np.argmin(waveform)
        elif "_pos_" in unit:  # Positive-spiking unit
            half_amplitude = np.max(waveform) / 2
            reference_idx = np.argmax(waveform)
        # Find indices where waveform crosses the half amplitude level
        cross_points = np.where(np.diff(np.sign(waveform - half_amplitude)))[0]
        # Find the closest points to the reference index (trough or peak)
        before_idx = cross_points[cross_points < reference_idx][-1] if len(cross_points[cross_points < reference_idx]) > 0 else reference_idx
        after_idx = cross_points[cross_points > reference_idx][0] if len(cross_points[cross_points > reference_idx]) > 0 else reference_idx      
        # Calculate FWHM
        samples_width = after_idx - before_idx
        fwhm_time = (samples_width / sampling_rate) * 1000  # Convert to milliseconds
        unit_ids.append(unit)
        fwhm_values.append(fwhm_time)
    results_df = pd.DataFrame({
        'unit_id': unit_ids,
        'fwhm': fwhm_values
    })
    return results_df

def calculate_burst_index(group):
    # Define the ISI threshold for bursts (10 ms)
    threshold = 0.01
    # Calculate ISIs
    isis = group['time'].diff().dropna()    
    # Identify spikes that are part of a burst
    burst_spikes = isis[isis < threshold].count() + 1  # + 1 to account for the first spike in each burst
    # Calculate Burst Index
    bi = burst_spikes / len(group)   
    return bi

# Assign response
def assign_response(row):
    if row['NREM'] > row['REM'] + 0.5:  # adjust threshold
        return 'Positive'
    elif row['NREM'] < row['REM'] - 0.5:
        return 'Negative'
    else:
        return 'None'

# Assign cell_type
def classify_cell_region(row):
    if pd.isna(row['trough_to_peak']) or pd.isna(row['fwhm']):
        return 'unknown'

    # Cortical-like regions
    if row['unit_region'] in ['CLA','ACC','aINS','FC']:
        if row['trough_to_peak'] > 0.4 and row['fwhm'] > 0.25:
            return 'pyramidal'
        elif row['trough_to_peak'] < 0.35 and row['fwhm'] < 0.2:
            return 'interneuron'
        else:
            return 'unknown'
    
    # Subcortical regions
    elif row['unit_region'] in ['AMY','HPC','TH']:
        if row['trough_to_peak'] > 0.45 and row['fwhm'] > 0.3:
            return 'pyramidal'
        elif row['trough_to_peak'] < 0.3 and row['fwhm'] < 0.2:
            return 'interneuron'
        else:
            return 'unknown'
    
    else:
        return 'unknown'

#%% Parameters
sub = 16
night = 1
recordings = [
    {
        'recording_id': f"sub{sub}_sleep{night}",
        'recording_length': 2,
        'spike_times_path': f'D:\sleep_data\spikes\S{sub}_{night}_spikes.csv',
        'spike_forms_path': f'D:\sleep_data\waveforms\S{sub}_{night}_mean_waveforms.csv',
        'hypno_path': f'D:\sleep_data\hypnograms\S{sub}_{night}_hypnogram.csv'
    }
    # {
    #     'recording_id': 'Jul11',
    #     'recording_length': 9.68,
    #     'spike_times_path': 'Data/S05_Jul11_spike_times.csv',
    #     'spike_forms_path': 'Data/S05_Jul11_spike_waveforms.csv'
    # },
    # {
    #     'recording_id': 'Jul12',
    #     'recording_length': 10.55,
    #     'spike_times_path': 'Data/S05_Jul12_spike_times.csv',
    #     'spike_forms_path': 'Data/S05_Jul12_spike_waveforms.csv'
    # },
    # {
    #     'recording_id': 'Jul13',
    #     'recording_length': 10.40,
    #     'spike_times_path': 'Data/S05_Jul13_spike_times.csv',
    #     'spike_forms_path': 'Data/S05_Jul13_spike_waveforms.csv'
    # }
]
output_path = rf'D:\sleep_data\cell_types\S{sub}_{night}_cell_type_metrics.csv'

#%% Load Data
# Empty lists to store dataframes for waveforms and times
waveforms_dfs, times_dfs = [], []
# Process each recording
for recording in recordings:
    # Load and process waveforms
    waveforms = pd.read_csv(recording['spike_forms_path'])
    waveforms = waveforms[['unit_id', 'time_point', 'amplitude', 'unit_region']]
    waveforms.columns = ['unit_id_old', 'time_point', 'amplitude', 'unit_region']
    waveforms['unit_id'] = waveforms['unit_id_old'].astype(str) + '_' + recording['recording_id']
    waveforms_dfs.append(waveforms)    
    # Load and process times
    times = pd.read_csv(recording['spike_times_path'])
    times = times[['unit_id', 'seconds']]
    times.columns = ['unit_id_old', 'time']
    times['unit_id'] = times['unit_id_old'].astype(str) + '_' + recording['recording_id']
    times['recording_id'] = recording['recording_id']
    times_dfs.append(times)
# Concatenate all dataframes for waveforms and times
waveforms = pd.concat(waveforms_dfs, ignore_index=True)
times = pd.concat(times_dfs, ignore_index=True)

#%% Assign sleep stage to each spike (for R compatibility)
for rec in recordings:
    hypno_path = rec.get('hypno_path', None)
    if hypno_path is None:
        continue
    hypno = pd.read_csv(hypno_path, header=None)  # no header
    hypno = hypno.reset_index()
    hypno.columns = ['idx', 'stage']              # define 'stage' here
    # Convert numeric stages to 'NREM' or 'WREM'
    hypno['stage'] = hypno['stage'].replace({2: 'NREM', 3: 'NREM'}).fillna('WREM')
    hypno['epoch'] = hypno.index + 1  # epochs are 1-indexed    
    # Compute spike epochs (30s bins)
    rec_times = times[times['recording_id'] == rec['recording_id']].copy()
    rec_times['epoch'] = (rec_times['time'] // 30).astype(int) + 1
    # Merge hypnogram info
    rec_times = rec_times.merge(hypno[['epoch', 'stage']], on='epoch', how='left')    
    # Write back to main times DataFrame
    times.loc[rec_times.index, 'stage'] = rec_times['stage']
    
#%% Firing Rate
# Group by unit_id and count the number of spikes for each unit_id
spike_counts = times.groupby('unit_id').size()
# Extract the recording_id from the unit_id and map it to its corresponding recording length in seconds
recording_lengths = {rec['recording_id']: rec['recording_length'] * 3600 for rec in recordings}  # convert hours to seconds
times['recording_length_seconds'] = times['recording_id'].map(recording_lengths)
# Ensure that each unit_id has the same recording length (this should be the case)
recording_lengths_by_unit = times.groupby('unit_id')['recording_length_seconds'].first()
# Calculate the average firing rate for each unit_id
firing_rates = spike_counts / recording_lengths_by_unit
# Convert the Series into a DataFrame
firing_rates = firing_rates.reset_index()
firing_rates.columns = ['unit_id', 'firing_rate']
ttp_times = trough_to_peak_time(waveforms)
fwhm_times = spike_width_fwhm(waveforms)

#%% Burst Index
# Calculate Burst Index for each unit
burst_indices = times.groupby('unit_id').apply(calculate_burst_index).reset_index()
burst_indices.columns = ['unit_id', 'burst_index']

#%% Merge metrics
merged_df = firing_rates.merge(ttp_times, on='unit_id').merge(burst_indices, on='unit_id').merge(fwhm_times, on='unit_id')
merged_df['log_firing_rate'] = np.log2(merged_df['firing_rate'])
id_frame = waveforms[['unit_id', 'unit_id_old', 'unit_region']].drop_duplicates()
final_df = merged_df.merge(id_frame, on='unit_id', how='left')
# Firing rate per stage for response
# After unstack
fr_means = times.groupby(['unit_id', 'stage'])['time'].count().unstack().fillna(0)
# Ensure both columns exist
for stage in ['NREM', 'REM']:
    if stage not in fr_means.columns:
        fr_means[stage] = 0  # fill missing stage with 0
# Now assign response
fr_means['response'] = fr_means.apply(assign_response, axis=1)
fr_means.reset_index(inplace=True)
# Cell type classification
final_df['cell_type'] = final_df.apply(classify_cell_region, axis=1)
# Merge response
final_df = final_df.merge(fr_means[['unit_id', 'response']], on='unit_id', how='left')
final_df.to_csv(output_path, index=False)
