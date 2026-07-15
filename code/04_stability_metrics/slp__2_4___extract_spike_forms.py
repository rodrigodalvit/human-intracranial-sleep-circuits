#!/usr/bin/env python
# coding: utf-8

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


def get_unit_cell_entry(x, unit_idx):
    """
    Extract one unit entry from MATLAB-like cell arrays.
    Handles n_units x 1, 1 x n_units, and simple arrays.
    """
    x = np.asarray(x)

    if x.ndim == 1:
        entry = x[unit_idx]

    elif x.ndim == 2:
        if x.shape[1] == 1:
            entry = x[unit_idx, 0]
        elif x.shape[0] == 1:
            entry = x[0, unit_idx]
        else:
            entry = x[unit_idx]

    else:
        entry = x[unit_idx]

    while isinstance(entry, np.ndarray) and entry.dtype == object and entry.size == 1:
        entry = entry.item()

    return entry


#%% Parameters

sub = '52'
night = '2'

root_dir = f'D:/sleep_data/sub0{sub}/sleep_{night}/Micro'
dict_dir = f'D:/sleep_data/electrodes/Subject{sub}_dictionary.xlsx'
metric_dir = f'D:/sleep_data/spike_metrics/S{sub}_{night}_spike_metrics.csv'

mean_out_dir = f'D:/sleep_data/waveforms/S{sub}_{night}_mean_waveforms.csv'
ld_out_dir = f'D:/sleep_data/waveforms/S{sub}_{night}_logdensity_forms.csv'

MAT_version = '7.3'

subject_id = 'S0' + sub

allowed_regions = ['CLA', 'AMY', 'ACC', 'aINS', 'HPC', 'PUL']

#%% Load dictionary metadata

micro_dict = pd.read_excel(dict_dir)
micro_dict = micro_dict[['number', 'laterality', 'region']]
micro_dict['number'] = micro_dict['number'].astype('int64')

micro_dict = micro_dict[micro_dict['region'].isin(allowed_regions)]
micro_dict = micro_dict.drop_duplicates(subset='number')
micro_dict = micro_dict.set_index('number')

#%% Load spike_metrics and prepare QC lookup

spike_metrics = pd.read_csv(metric_dir)

qc_units = spike_metrics['unit_id'].astype(str).str.extract(
    r'(?P<subject>S\d+)_Ch(?P<channel>\d+)_(?P<sign>[^_]+)_Unit(?P<unit_num>\d+)'
)

qc_units['unit_id'] = spike_metrics['unit_id'].astype(str)
qc_units['channel'] = qc_units['channel'].astype(int)
qc_units['unit_num'] = qc_units['unit_num'].astype(int)

qc_units = qc_units[qc_units['subject'] == subject_id].copy()

qc_lookup = (
    qc_units
    .groupby(['channel', 'sign'])['unit_num']
    .apply(lambda x: sorted(set(x)))
    .to_dict()
)

unit_id_lookup = {
    (row.channel, row.sign, row.unit_num): row.unit_id
    for row in qc_units.itertuples(index=False)
}

#%% Extract only QC-approved units

mean_units = []
logdensity_units = []

for file in tqdm(os.listdir(root_dir), desc='Extracting waveform forms'):

    if not file.lower().endswith('.mat'):
        continue

    channel_num, sign = extract_channel_and_sign(file)

    if channel_num not in micro_dict.index:
        continue

    approved_unit_nums = qc_lookup.get((channel_num, sign), [])

    if len(approved_unit_nums) == 0:
        continue

    channel_meta = micro_dict.loc[channel_num]
    unit_laterality = channel_meta['laterality']
    unit_region = channel_meta['region']

    raw_data = load_mat_file(os.path.join(root_dir, file), MAT_version)

    n_units = len(raw_data['sp_types'])

    for unit_num in approved_unit_nums:

        # Unit number is zero-based, matching raw_data index
        unit_idx = unit_num

        if unit_idx >= n_units:
            continue

        unit_id = unit_id_lookup[(channel_num, sign, unit_num)]

        unit_type = int(get_scalar(raw_data['sp_types'][unit_idx]))

        # artifact = -1 | unassigned = 0 | MUA = 1 | SUA = 2
        if unit_type in [-1, 0]:
            continue

        waveforms = np.asarray(
            get_unit_cell_entry(raw_data['sp_waveforms'], unit_idx)
        )

        if waveforms.size == 0:
            continue

        if waveforms.ndim == 1:
            waveforms = waveforms.reshape(-1, 1)

        n_timepoints, n_spikes = waveforms.shape

        if n_spikes == 0:
            continue

        time_points = np.arange(1, n_timepoints + 1)

        # -----------------------------
        # 1. Mean waveform
        # -----------------------------
        mean_waveform = np.nanmean(waveforms, axis=1)

        mean_data = pd.DataFrame({
            'time_point': time_points,
            'spike_id': 1,
            'amplitude': mean_waveform,
            'subject': subject_id,
            'channel': channel_num,
            'number': channel_num,
            'sign': sign,
            'unit_type': unit_type,
            'unit_num': unit_num,
            'unit_id': unit_id,
            'unit_laterality': unit_laterality,
            'unit_region': unit_region
        })

        mean_units.append(mean_data)

        # -----------------------------
        # 2. Log-density waveform
        # -----------------------------
        amp_min = np.nanmin(waveforms)
        amp_max = np.nanmax(waveforms)

        if amp_min == amp_max:
            amp_min -= 0.5
            amp_max += 0.5

        x_bins = np.arange(1, n_timepoints + 2)
        y_bins = np.linspace(amp_min, amp_max, 101)

        histogram, xedges, yedges = np.histogram2d(
            np.repeat(time_points, n_spikes),
            waveforms.reshape(-1),
            bins=(x_bins, y_bins)
        )

        log_density = np.log(histogram + 1)

        x, y = np.meshgrid(
            xedges[:-1],
            yedges[:-1],
            indexing='ij'
        )

        ld_data = pd.DataFrame({
            'time_point': x.flatten(),
            'spike_id': 1,
            'amplitude': y.flatten(),
            'log_density': log_density.flatten(),
            'subject': subject_id,
            'channel': channel_num,
            'number': channel_num,
            'sign': sign,
            'unit_type': unit_type,
            'unit_num': unit_num,
            'unit_id': unit_id,
            'unit_laterality': unit_laterality,
            'unit_region': unit_region
        })

        logdensity_units.append(ld_data)

#%% Combine

if len(mean_units) == 0:
    print("No mean waveform units passed the filtering criteria.")
    data = pd.DataFrame()
else:
    data = pd.concat(mean_units, ignore_index=True)

if len(logdensity_units) == 0:
    print("No log-density waveform units passed the filtering criteria.")
    data_ld = pd.DataFrame()
else:
    data_ld = pd.concat(logdensity_units, ignore_index=True)

#%% Add spike metric metadata to mean waveform table

if len(data) > 0:

    spike_metrics_small = spike_metrics[
        ['unit_id', 'num_count', 'perc_isi_violations']
    ].copy()

    spike_metrics_small.columns = ['unit_id', 'count', 'isi']

    data = data.merge(spike_metrics_small, on='unit_id', how='left')

    grouping_vars = [
        'subject',
        'unit_id',
        'unit_region',
        'unit_laterality',
        'sign',
        'unit_type'
    ]

    min_max = (
        data
        .groupby(grouping_vars)
        .agg({'amplitude': ['min', 'max']})
        .reset_index()
    )

    min_max = min_max[['unit_id', 'amplitude']]
    min_max.columns = min_max.columns.droplevel()
    min_max.columns = ['unit_id', 'min', 'max']
    min_max['abs'] = min_max[['min', 'max']].abs().max(axis=1)

    data = data.merge(min_max, on='unit_id', how='left')

#%% Save outputs

if len(data) > 0:
    data.to_csv(mean_out_dir, index=False)
    print(f"Saved mean waveforms: {mean_out_dir}")
    print(f"Number of units saved: {data['unit_id'].nunique()}")

if len(data_ld) > 0:
    data_ld.to_csv(ld_out_dir, index=False)
    print(f"Saved log-density waveforms: {ld_out_dir}")
    print(f"Number of units saved: {data_ld['unit_id'].nunique()}")