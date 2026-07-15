# This script will take the output directory from Combinato and extract spike
# times and associated meta-data from the various H5 files contained in the directory.

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
from scipy import io
import hdf5storage
from tqdm import tqdm
import re

import sys
sys.path.append('D:\sleep_2-main')
import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Helpers
def get_n_units(raw_data):
    """
    Get number of units from sp_times.
    Usually sp_times is n_units x 1 cell or 1 x n_units cell.
    """
    sp_times = np.asarray(raw_data['sp_times'])
    if sp_times.ndim == 1:
        return sp_times.shape[0]
    if sp_times.ndim == 2:
        return max(sp_times.shape)
    raise ValueError("Unexpected sp_times shape.")

def get_unit_entry(x, unit_idx, n_units):
    """
    Extract one unit entry from a MATLAB-like cell array.
    Handles n_units x 1, 1 x n_units, and 1D formats.
    """
    x = np.asarray(x)
    if x.ndim == 1:
        return x[unit_idx]
    if x.ndim == 2:
        # n_units x 1
        if x.shape[0] == n_units:
            return x[unit_idx, 0] if x.shape[1] == 1 else x[unit_idx, :]
        # 1 x n_units
        if x.shape[1] == n_units:
            return x[0, unit_idx] if x.shape[0] == 1 else x[:, unit_idx]
    return x[unit_idx]

def unit_has_spikes(sp_times, unit_idx, n_units):
    """
    Check whether one unit has non-empty spike times.
    """
    entry = get_unit_entry(sp_times, unit_idx, n_units)
    # Unwrap object arrays with one element
    while isinstance(entry, np.ndarray) and entry.dtype == object and entry.size == 1:
        entry = entry.item()
    arr = np.asarray(entry)
    return arr.size > 0 and 0 not in arr.shape

def subset_unit_variable(x, keep_idx, n_units):
    """
    Subset a MATLAB variable organized by unit.
    Applies the same keep_idx to sp_times, sp_types, sp_waveforms, etc.
    """
    x = np.asarray(x)
    if x.ndim == 1:
        return x[keep_idx]
    if x.ndim == 2:
        # n_units x 1
        if x.shape[0] == n_units:
            return x[keep_idx, :]
        # 1 x n_units
        if x.shape[1] == n_units:
            return x[:, keep_idx]
    return x[keep_idx]

def match_spike_trains(t1, t2, tolerance=0.002):
    """
    Compare two spike trains.

    tolerance = 0.002 means ±2 ms.

    Returns:
    - fraction of spikes in t1 matched by t2
    - fraction of spikes in t2 matched by t1
    - fraction relative to smaller train
    - number of matched spikes
    """
    t1 = np.sort(np.asarray(t1, dtype=float))
    t2 = np.sort(np.asarray(t2, dtype=float))
    if len(t1) == 0 or len(t2) == 0:
        return {
            "frac_t1_matched": 0,
            "frac_t2_matched": 0,
            "frac_smaller_train_matched": 0,
            "n_matched_t1_to_t2": 0,
            "n_spikes_t1": len(t1),
            "n_spikes_t2": len(t2)
        }

    def count_matches(ref, target):
        idx = np.searchsorted(target, ref)
        min_dist = np.full(len(ref), np.inf)
        valid_right = idx < len(target)
        min_dist[valid_right] = np.minimum(
            min_dist[valid_right],
            np.abs(ref[valid_right] - target[idx[valid_right]])
        )
        valid_left = idx > 0
        min_dist[valid_left] = np.minimum(
            min_dist[valid_left],
            np.abs(ref[valid_left] - target[idx[valid_left] - 1])
        )
        return np.sum(min_dist <= tolerance)

    n_match_1 = count_matches(t1, t2)
    n_match_2 = count_matches(t2, t1)
    frac_1 = n_match_1 / len(t1)
    frac_2 = n_match_2 / len(t2)
    frac_smaller = max(
        n_match_1 / min(len(t1), len(t2)),
        n_match_2 / min(len(t1), len(t2))
    )
    return {
        "frac_t1_matched": frac_1,
        "frac_t2_matched": frac_2,
        "frac_smaller_train_matched": frac_smaller,
        "n_matched_t1_to_t2": n_match_1,
        "n_spikes_t1": len(t1),
        "n_spikes_t2": len(t2)
    }

def spike_time_overlap(t1, t2, tolerance=0.002):
    """
    Compare two spike trains and calculate how much the smaller train
    overlaps with the larger train within +/- tolerance.

    Returns:
    - fraction of smaller spike train matched
    - number of matched spikes
    - number of spikes in each train
    """
    t1 = np.sort(np.asarray(t1, dtype=float))
    t2 = np.sort(np.asarray(t2, dtype=float))
    if len(t1) == 0 or len(t2) == 0:
        return 0.0, 0, len(t1), len(t2)
    # Use the smaller spike train as reference
    if len(t1) <= len(t2):
        ref = t1
        target = t2
    else:
        ref = t2
        target = t1
    idx = np.searchsorted(target, ref)
    min_dist = np.full(len(ref), np.inf)
    # Compare with spike to the right
    valid_right = idx < len(target)
    min_dist[valid_right] = np.minimum(
        min_dist[valid_right],
        np.abs(ref[valid_right] - target[idx[valid_right]])
    )
    # Compare with spike to the left
    valid_left = idx > 0
    min_dist[valid_left] = np.minimum(
        min_dist[valid_left],
        np.abs(ref[valid_left] - target[idx[valid_left] - 1])
    )
    n_matched = np.sum(min_dist <= tolerance)
    frac_smaller_matched = n_matched / len(ref)
    return frac_smaller_matched, n_matched, len(t1), len(t2)

#%% Parameters
sub = '52'
night = '2'
root_dir = f'D:/sleep_data/sub0{sub}/sleep_{night}/Micro'
dict_dir = f'D:/sleep_data/electrodes/Subject{sub}_dictionary.xlsx'
recording_length_dir = 'D:/sleep_data/recording_times.xlsx'

# hypno_sf = 256  # same sampling_freq used in the hypnogram script
# potato_path = f'D:/sleep_data/hypnograms/S{sub}_{night}_potatogram.csv'
# # YASA integer codes:
# # -1 = artifact/rejected
# #  0 = Wake
# #  1 = N1
# #  2 = N2
# #  3 = N3
# #  4 = REM
# sleep_codes = [1, 2, 3, 4]  # total sleep = NREM + REM

metric_out_path = f'D:/sleep_data/spike_metrics/S{sub}_{night}_spike_metrics.csv'
spike_out_path = f'D:/sleep_data/spikes/S{sub}_{night}_spikes.csv'

# In[4]:
selected_regions = ['CLA', 'AMY', 'ACC', 'aINS', 'HPC', 'PUL'] # as including more sub, revise the selected regions
MAT_version = '7.3' # MAT file version (SciPy reads < 7.3, hdf5storage reads >= 7.3)
min_firing_rate = 0 # minimum firing rate in Hz
df = pd.read_excel(recording_length_dir)
recording_length = int(round(
    # df.loc[(df['subject'] == int(sub)) & (df['night'] == int(night)), 'corrected_sec'].iloc[0] # if layton's time
    df.loc[(df['subject'] == int(sub)) & (df['night'] == int(night)), 'seconds'].iloc[0]
))
min_spike_count = min_firing_rate * recording_length

micro_dict = pd.read_excel(dict_dir)
micro_dict = micro_dict[['number', 'laterality', 'region']]
data = pd.DataFrame()

for channel in tqdm(os.listdir(root_dir)):
    if not channel.lower().endswith('.mat'):
        continue
    if MAT_version == '7.3':
        raw_data = hdf5storage.loadmat(os.path.join(root_dir, channel))
    else:
        raw_data = io.loadmat(os.path.join(root_dir, channel))
    chan_data = pd.DataFrame()
    # Extract unit type and spike times
    for unit in np.arange(0, len(raw_data['sp_types'])):
        # Skip this unit if it has no spikes
        if raw_data['sp_times'][unit][0].shape[1] == 0:        
            continue        
        # Extract unit type & spike times
        unit_type = raw_data['sp_types'][unit][0]
        unit_times = raw_data['sp_times'][unit][0][:, 0] # .squeeze() won't work if you only have one spike time
        # Format data
        unit_data = pd.DataFrame(unit_times, columns = ['ms'])
        unit_data['unit_type'] = unit_type
        unit_data['unit_num'] = unit + 1
        chan_data = pd.concat([chan_data, unit_data])    
    # Extract channel meta-data
    chan_data['subject'] = 'S0'+sub
    chan_data['channel'] = channel.split('_')[1]    
    chan_data['channel'] = chan_data['channel'].str.replace(r'\D+', '', regex=True).astype(int)
    chan_data['channel'] = chan_data['channel'].astype('int64') # to merge with micro_dict
    chan_data['sign'] = channel.split('_')[2]
    chan_data['sign'] = chan_data['sign'].str.split('.', expand = True)[0]
    data = pd.concat([data, chan_data])

# Merge with dictionary meta-data
data = data.merge(micro_dict, left_on = 'channel', right_on = 'number')
print('Unique labels:', np.unique(data.region))
# Convert from milliseconds to seconds
data['seconds'] = data['ms'] / 1000 
# Account for the offset in unit number between Combinato and MATLAB
# so that you can compare units between Combinato GUI and your analysis (optional)
data['unit_num'] = data['unit_num'] - 1
# Create a unique unit ID
data['unit_id'] = data['subject'] + '_Ch' + data['channel'].astype('str') + '_' + data['sign'] + '_Unit' + data['unit_num'].astype('str')
# Rename laterality/region columns to specify that they apply to the unit
data.rename(columns = {'laterality' : 'unit_laterality', 'region' : 'unit_region'}, inplace = True)

#%% Quality Control (Layton)
# Remove artifactual units
# (artifact = -1 | unassigned = 0 | MUA = 1 | SUA = 2)
# data = data[data['unit_type'] == 2] # SUA only
data = data[(data['unit_type'] != -1) & (data['unit_type'] != 0)] # MUA + SUA

# Keep only units from certain regions
data = data[data['unit_region'].isin(selected_regions)]
# Calculate ISI's between each spike by unit and mark those < 3 ms
data['diff'] = data.groupby(['unit_id'])['seconds'].diff()
data['short_isi'] = np.where(data['diff'] < 0.003, 1, 0)

## Calculate total spike count and number of ISI's < 3 ms
spike_metrics = data.groupby(['unit_id']).agg({'seconds' : ['count'], 'short_isi': ['sum']}).reset_index()
spike_metrics.columns = spike_metrics.columns.droplevel()
spike_metrics.columns = ['unit_id', 'num_count', 'num_isi']

# Mark units with ISI violations < 3 ms in more than 5% of spikes
spike_metrics['perc_isi_violations'] = spike_metrics['num_isi'] / spike_metrics['num_count']
spike_metrics['isi_violator'] = np.where(spike_metrics['perc_isi_violations'] >= 0.05, 1, 0)

# Remove units that violate ISI or have too few spikes
spike_metrics = spike_metrics[(spike_metrics['isi_violator'] == 0) & (spike_metrics['num_count'] >= min_spike_count)]

# Keep units that has > 3500 spikes/hour
spike_metrics = spike_metrics[spike_metrics["num_count"] / (recording_length/3600) > 3500]
data = data[data['unit_id'].isin(spike_metrics['unit_id'])]
data.drop(['number', 'ms'], axis = 1, inplace = True)

#%% Check neg/pos duplicate units within the same channel
# This captures:
# 1. same channel + same unit number
# 2. same channel + different unit number
duplicate_tolerance_sec = 0.005       # ±5 ms
duplicate_overlap_threshold = 0.50    # 50% of the smaller spike train matched
# Unit-level table after QC
unit_table = (
    data[['unit_id', 'subject', 'channel', 'sign', 'unit_num']]
    .drop_duplicates()
    .copy()
)
neg_pos_pairs = []
for (subject, channel), g in unit_table.groupby(['subject', 'channel']):
    neg_rows = g[g['sign'] == 'neg'].copy()
    pos_rows = g[g['sign'] == 'pos'].copy()
    # Only channels containing both neg and pos units
    if len(neg_rows) == 0 or len(pos_rows) == 0:
        continue
    for _, neg_row in neg_rows.iterrows():
        for _, pos_row in pos_rows.iterrows():
            neg_unit = neg_row['unit_id']
            pos_unit = pos_row['unit_id']
            t_neg = data.loc[data['unit_id'] == neg_unit, 'seconds'].values
            t_pos = data.loc[data['unit_id'] == pos_unit, 'seconds'].values
            overlap = match_spike_trains(
                t_neg,
                t_pos,
                tolerance=duplicate_tolerance_sec
            )
            same_unit_number = neg_row['unit_num'] == pos_row['unit_num']
            neg_pos_pairs.append({
                'subject': subject,
                'channel': channel,
                'neg_unit': neg_unit,
                'pos_unit': pos_unit,
                'neg_unit_num': neg_row['unit_num'],
                'pos_unit_num': pos_row['unit_num'],
                'pair_type': 'same_unit_number' if same_unit_number else 'different_unit_number',
                'n_spikes_neg': overlap['n_spikes_t1'],
                'n_spikes_pos': overlap['n_spikes_t2'],
                'frac_neg_matched': overlap['frac_t1_matched'],
                'frac_pos_matched': overlap['frac_t2_matched'],
                'frac_smaller_train_matched': overlap['frac_smaller_train_matched'],
                'n_matched_spikes': overlap['n_matched_t1_to_t2']
            })
neg_pos_pairs = pd.DataFrame(neg_pos_pairs)
if len(neg_pos_pairs) > 0:
    neg_pos_pairs = neg_pos_pairs.sort_values(
        ['channel', 'frac_smaller_train_matched'],
        ascending=[True, False]
    )
    # Save all same-channel neg/pos comparisons
    overlap_out_path = f'D:/sleep_data/spike_metrics/S{sub}_{night}_same_channel_neg_pos_overlap.csv'
    neg_pos_pairs.to_csv(overlap_out_path, index=False)
    print("\nSame-channel neg/pos comparisons:")
    print(neg_pos_pairs)
    # Units considered likely duplicated
    possible_duplicates = neg_pos_pairs[
        neg_pos_pairs['frac_smaller_train_matched'] >= duplicate_overlap_threshold
    ].copy()
    print("\nLikely duplicate neg/pos pairs:")
    print(possible_duplicates)
    # Remove POS units from likely duplicate pairs
    pos_to_drop_temporal = possible_duplicates['pos_unit'].unique().tolist()
    print("\nRemoving these POS units as likely duplicates:")
    print(pos_to_drop_temporal)
    spike_metrics = spike_metrics[
        ~spike_metrics['unit_id'].isin(pos_to_drop_temporal)
    ].copy()
    data = data[
        ~data['unit_id'].isin(pos_to_drop_temporal)
    ].copy()
else:
    print("\nNo same-channel neg/pos pairs found after QC.")
    
#%% Export
spike_metrics.to_csv(metric_out_path, index=False)
data.to_csv(spike_out_path, index=False)

#%% Save new cleaned .mat files
clean_root_dir = f'D:/sleep_data/sub0{sub}/sleep_{night}/Micro_clean'
os.makedirs(clean_root_dir, exist_ok=True)

# Final good units after all QC steps
good_unit_ids = set(spike_metrics['unit_id'])

for channel_file in tqdm(os.listdir(root_dir), desc="Saving clean MAT files"):
    if not channel_file.lower().endswith('.mat'):
        continue
    in_path = os.path.join(root_dir, channel_file)
    out_path = os.path.join(clean_root_dir, channel_file.replace('.mat', '_clean.mat'))
    # Load original MAT file
    if MAT_version == '7.3':
        raw_data = hdf5storage.loadmat(in_path)
    else:
        raw_data = io.loadmat(in_path)
    # Extract channel and sign as in your original script
    channel_number = channel_file.split('_')[1]
    channel_number = int(re.sub(r'\D+', '', channel_number))
    sign = channel_file.split('_')[2]
    sign = sign.split('.')[0]
    subject_id = 'S0' + sub
    n_units = get_n_units(raw_data)

    keep_idx = []
    for unit_idx in range(n_units):
        # Skip units with empty sp_times
        if not unit_has_spikes(raw_data['sp_times'], unit_idx, n_units):
            continue
        # Your unit_id uses zero-based unit number
        unit_id = (
            subject_id +
            '_Ch' + str(channel_number) +
            '_' + sign +
            '_Unit' + str(unit_idx)
        )
        # Keep only units that passed QC
        if unit_id in good_unit_ids:
            keep_idx.append(unit_idx)

    keep_idx = np.array(keep_idx, dtype=int)
    # If no good non-empty units remain, do not save this file
    if len(keep_idx) == 0:
        # print(f"Skipping {channel_file}: no good non-empty units.")
        continue
    clean_data = raw_data.copy()
    # Clean all unit-level variables
    clean_data['sp_times'] = subset_unit_variable(raw_data['sp_times'], keep_idx, n_units)
    clean_data['sp_types'] = subset_unit_variable(raw_data['sp_types'], keep_idx, n_units)
    if 'sp_waveforms' in raw_data:
        clean_data['sp_waveforms'] = subset_unit_variable(raw_data['sp_waveforms'], keep_idx, n_units)    
    # Save clean MAT file
    if MAT_version == '7.3':
        hdf5storage.savemat(out_path, clean_data, format='7.3')
    else:
        io.savemat(out_path, clean_data, do_compression=True)