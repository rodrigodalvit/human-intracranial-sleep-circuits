#!/usr/bin/env python
# coding: utf-8

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import fdrcorrection
import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% Functions
def tfce(data, E=0.5, H=2, dh=0.1):
    tfce_vals = np.zeros_like(data)
    for i, value in enumerate(data):
        for h in np.arange(0, value, dh):
            # Determine cluster extent (adjacent bins above threshold h)
            extent = 0          
            for offset in [-1, 1]:  # Check bins to the left and right
                j = i
                while 0 <= j < len(data) and data[j] > h:
                    extent += 1
                    j += offset
            # TFCE formula for the bin
            tfce_vals[i] += (extent**E) * (h**H) * dh
    return tfce_vals

def apply_tfce_and_permutation(row, n_surrogates):
    # Extract the bin values
    bins = row.filter(regex='^lag_').values    
    # Apply TFCE to the original data
    tfce_vals = tfce(bins)
    max_tfce_value = np.max(tfce_vals)
    max_tfce_lag = np.argmax(tfce_vals) + 1  # +1 to match column naming
    # Compute TFCE for surrogate datasets
    surrogate_max_tfces = []
    for _ in range(n_surrogates):
        shuffled_bins = np.random.permutation(bins)
        surrogate_tfce_vals = tfce(shuffled_bins)
        surrogate_max_tfces.append(np.max(surrogate_tfce_vals))
    # Calculate permutation p-value
    permutation_p_value = np.mean(surrogate_max_tfces >= max_tfce_value)
    # Return the results for this row
    return pd.Series({
        'unit_1': row['unit_1'],
        'unit_2': row['unit_2'],
        'max_tfce': max_tfce_value,
        'max_tfce_lag': max_tfce_lag,
        'perm_p_val': permutation_p_value
    })

#%% Parameters
files = {
    's_16_1':r'D:\sleep_data\correlograms\S16_1_zcorrelogram_n1000_nrem_allpairs_new.csv'
    # 's_other':r'D:\sleep_data\correlograms\S24_1_zcorrelogram_n1000_nrem_allpairs_new.csv',
    # 's_other':r'D:\sleep_data\correlograms\S24_1_zcorrelogram_n1000_nrem_allpairs_new.csv'
         }
output_path = r'D:\sleep_data\correlograms\All_xcorr_tfce_n1000_nrem_allpairs.csv'

#%% Munging
# data = pd.read_csv(input_path)
dataframes = []
for suffix, filepath in files.items():
    df = pd.read_csv(filepath)
    df['unit_1'] = df['unit_1'].astype(str) + '_' + suffix
    df['unit_2'] = df['unit_2'].astype(str) + '_' + suffix
    dataframes.append(df)
data = pd.concat(dataframes, ignore_index=True)

#%% Threshold-free cluster enhancement
# Apply TFCE and permutation analysis to each row
tfce_and_perm_results = data.apply(apply_tfce_and_permutation, axis=1, n_surrogates=1000)
# Extract permutation p-values for FDR correction
perm_p_values = tfce_and_perm_results['perm_p_val'].values
# Apply FDR correction
_, corrected_p_vals = fdrcorrection(perm_p_values)
# Add corrected p-values to the results DataFrame
tfce_and_perm_results['perm_p_val_fdr'] = corrected_p_vals
# Final results DataFrame
final_results = tfce_and_perm_results[['unit_1', 'unit_2', 'max_tfce', 'max_tfce_lag', 'perm_p_val', 'perm_p_val_fdr']]
final_results.to_csv(output_path, index = False)
