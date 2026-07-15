#!/usr/bin/env python
# coding: utf-8
# New version

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')
get_ipython().magic('clear')

import os
import re
import numpy as np
import pandas as pd
from scipy import io
import hdf5storage
from tqdm import tqdm

import utils__config
os.chdir(utils__config.working_directory)

#%% Helper functions
def load_mat_file(path, mat_version='7.3'):
    if mat_version == '7.3':
        return hdf5storage.loadmat(path)
    else:
        return io.loadmat(path)

def extract_channel_and_sign(filename):
    """
    Expected filename structure similar to:
    S016_Ch195_neg.mat
    """
    base = os.path.splitext(filename)[0]
    parts = base.split('_')
    channel_str = parts[1]
    sign = parts[2]
    channel_num = int(re.sub(r'\D+', '', channel_str))
    return channel_num, sign

def get_scalar(x):
    """
    Safely extract scalar value from MATLAB-loaded arrays.
    """
    arr = np.asarray(x).squeeze()
    return arr.item() if arr.size == 1 else arr.flat[0]

#%% Parameters
sub = '52'
night = '2'

root_dir = f'D:/sleep_data/sub0{sub}/sleep_{night}/Micro'
dict_dir = f'D:/sleep_data/electrodes/Subject{sub}_dictionary.xlsx'
metric_dir = f'D:/sleep_data/spike_metrics/S{sub}_{night}_spike_metrics.csv'

out_dir = f'D:/sleep_data/waveforms/S{sub}_{night}_waveforms_sampled.csv'

samples = 1000
MAT_version = '7.3'

subject_id = 'S0' + sub

# Optional: use a seed if you want reproducible sampling
rng = np.random.default_rng(seed=123)

#%% Load metadata and QC units
allowed_regions = ['CLA', 'AMY', 'ACC', 'aINS', 'HPC', 'PUL']

micro_dict = pd.read_excel(dict_dir)
micro_dict = micro_dict[['number', 'laterality', 'region']]
micro_dict['number'] = micro_dict['number'].astype('int64')

# Keep only channels in the regions you want
micro_dict = micro_dict[micro_dict['region'].isin(allowed_regions)]

# Make channel lookup faster
micro_dict = micro_dict.drop_duplicates(subset='number')
micro_dict = micro_dict.set_index('number')

#%% Remove not spike_metrics units
spike_metrics = pd.read_csv(metric_dir)
qc_units = spike_metrics['unit_id'].astype(str).str.extract(
    r'(?P<subject>S\d+)_Ch(?P<channel>\d+)_(?P<sign>[^_]+)_Unit(?P<unit_num>\d+)'
)
qc_units['unit_id'] = spike_metrics['unit_id'].astype(str)
qc_units['channel'] = qc_units['channel'].astype(int)
qc_units['unit_num'] = qc_units['unit_num'].astype(int)
# Keep only current subject, just in case
qc_units = qc_units[qc_units['subject'] == subject_id]
# Dictionary:
# key = (channel, sign)
# value = list of approved unit numbers
qc_lookup = (
    qc_units
    .groupby(['channel', 'sign'])['unit_num']
    .apply(list)
    .to_dict()
)
# Dictionary to recover full unit_id quickly
unit_id_lookup = {
    (row.channel, row.sign, row.unit_num): row.unit_id
    for row in qc_units.itertuples(index=False)
}

#%% Extract only QC-approved units
all_units = []
for file in tqdm(os.listdir(root_dir)):
    if not file.lower().endswith('.mat'):
        continue
    # Extract channel and sign before loading the MAT file
    channel_num, sign = extract_channel_and_sign(file)
    # Skip channels outside selected brain regions
    if channel_num not in micro_dict.index:
        continue
    # Check whether this channel/sign has QC-approved units
    approved_unit_nums = qc_lookup.get((channel_num, sign), [])
    # If no approved units for this file, do not load the MAT file
    if len(approved_unit_nums) == 0:
        continue
    # Now get channel metadata
    channel_meta = micro_dict.loc[channel_num]
    unit_laterality = channel_meta['laterality']
    unit_region = channel_meta['region']
    # Load MAT file only once
    raw_data = load_mat_file(os.path.join(root_dir, file), MAT_version)
    n_units = len(raw_data['sp_types'])
    for unit_num in approved_unit_nums:
        # Safety check
        if unit_num >= n_units:
            continue
        unit_idx = unit_num
        unit_id = unit_id_lookup[(channel_num, sign, unit_num)]
        unit_type = int(get_scalar(raw_data['sp_types'][unit_idx]))
        # Remove artifact and unassigned units
        # artifact = -1 | unassigned = 0 | MUA = 1 | SUA = 2
        if unit_type in [-1, 0]:
            continue
        # Extract waveforms only for approved units
        waveforms = np.asarray(raw_data['sp_waveforms'][unit_idx][0])
        if waveforms.size == 0:
            continue
        if waveforms.ndim == 1:
            waveforms = waveforms.reshape(-1, 1)
        n_timepoints, n_spikes = waveforms.shape
        if n_spikes == 0:
            continue
        spike_ids = np.arange(n_spikes)
        # Sample before converting to long format
        if n_spikes > samples:
            sampled_spike_ids = rng.choice(spike_ids, size=samples, replace=False)
            waveforms = waveforms[:, sampled_spike_ids]
            spike_ids = sampled_spike_ids
        spike_times = np.asarray(raw_data['sp_times'][unit_idx][0]).squeeze()
        spike_times = spike_times[spike_ids]
        unit_data = pd.DataFrame({
            'time_point': np.tile(np.arange(1, n_timepoints + 1), len(spike_ids)),
            'spike_id': np.repeat(spike_ids, n_timepoints),
            'amplitude': waveforms.T.reshape(-1),
            'milliseconds': np.repeat(spike_times, n_timepoints),
            'unit_id': unit_id,
            'unit_laterality': unit_laterality,
            'unit_region': unit_region
        })
        all_units.append(unit_data)

#%% Combine and save
if len(all_units) == 0:
    print("No units passed the filtering criteria.")
else:
    data = pd.concat(all_units, ignore_index=True)
    data.to_csv(out_dir, index=False)
    print(f"Saved: {out_dir}")
    print(f"Number of units saved: {data['unit_id'].nunique()}")
    print(f"Number of rows saved: {len(data)}")