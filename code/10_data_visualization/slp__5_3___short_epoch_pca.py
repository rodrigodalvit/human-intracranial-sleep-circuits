#!/usr/bin/env python
# coding: utf-8

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import pandas as pd
from scipy.stats import zscore
from sklearn.decomposition import PCA

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()
# from utils__helpers_epoch import make_pca

#%% Helpers
def run_pca_for_region(spikes, region, short_name):
    df = spikes[spikes.unit_region == region]
    if df.empty:
        print(f"Skipping {region}: no units found.")
        return None
    df = df[['epoch', 'unit_id', 'z_fr']]
    df.columns = ['time', 'group', 'value']
    return make_pca(df, short_name)

def make_pca(epoch_data, prefix, num_pc=1, seed=42):
    # Pivot wider
    data = epoch_data.pivot(index='group', columns='time', values='value')
    # Transpose matrix
    data = data.T
    # Set PCA parameters
    pca = PCA(n_components=num_pc, random_state=seed)
    # Train PCA using your data
    pca.fit(data)
    # Get total variance explained by each PC
    # explainer = pca.explained_variance_ratio_ * 100
    # print(explainer)
    # Fit PCA to the original data
    pca_data = pca.transform(data)
    # Reformat PCA data
    pca_data = pd.DataFrame(pca_data.T).reset_index()
    pca_data = pd.melt(pca_data, id_vars=['index'],
                       var_name='time', value_name='pc_value')
    pca_data.columns = ['PC', 'time', 'value']
    pca_data['PC'] = pca_data['PC'] + 1
    pca_data['feat_PC'] = prefix + '_' + pca_data['PC'].astype('str')
    # Z-score the values PC-wise
    pca_data['value'] = pca_data.groupby(['PC', 'feat_PC'])[
        'value'].transform(zscore)
    return(pca_data)

#%% Parameters
sub = '41'
night = '1'
epoch_length = 10 # bin width in seconds
spike_path = rf'D:\sleep_data\spikes\S{sub}_{night}_spike_epochs_{epoch_length}s.csv'
pca_out_path = rf'D:\sleep_data\PCA\S{sub}_{night}_pca_10s_epochs.csv'

#%% Load and preprocess data
spikes = pd.read_csv(spike_path)
spikes['z_fr'] = spikes.groupby(['unit_id'])['fr'].transform(zscore)

#%% Run PCA for all relevant regions
pca_results = {
    'cla': run_pca_for_region(spikes, 'CLA', 'cla'),
    'amy': run_pca_for_region(spikes, 'AMY', 'amy'),
    'acc': run_pca_for_region(spikes, 'ACC', 'acc'),
    'ins': run_pca_for_region(spikes, 'aINS', 'ins'),
    'hpc': run_pca_for_region(spikes, 'HPC', 'hpc'),
    'pul':  run_pca_for_region(spikes, 'PUL',  'pul'),
}

# Keep only non-empty results
pca_data = pd.concat([df for df in pca_results.values() if df is not None], axis=0)
pca_data.to_csv(pca_out_path, index = False)