#!/usr/bin/env python
# coding: utf-8

# ### Configuration

#%% Library
from IPython import get_ipython
get_ipython().magic('reset -sf')  # Reset environment, '-sf' forces a reset without confirmation
get_ipython().magic('clear')

import os
import numpy as np
import pandas as pd

import umap
from scipy.integrate import simpson
from scipy.spatial.distance import euclidean

from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()

#%% function
def calculate_unit_metrics(df, mean_waveforms):
    # Initialize results list
    results = []
    for unit_id, group in df.groupby('unit_id'):
        polarity = 'neg' if 'neg' in unit_id else 'pos'
        metrics = {
            'fwhm': [],
            'auc': [],
            'max_amplitude': [],
            'euclidean_distance': []
        }        
        mean_waveform = mean_waveforms[(mean_waveforms['unit_id'] == unit_id)].sort_values('time_point')['amplitude'].values        
        for _, spike_group in group.groupby('spike_id'):
            waveform = spike_group.sort_values('time_point')['amplitude'].values            
            # Handle polarity
            if polarity == 'neg':
                waveform = -waveform  # Flip waveform for negative-spiking units            
            # Calculate AUC
            auc = simpson(waveform, dx=1)
            metrics['auc'].append(auc)            
            # Calculate Maximum Amplitude
            max_amplitude = np.max(waveform)
            metrics['max_amplitude'].append(max_amplitude)            
            # Calculate FWHM
            half_max = max_amplitude / 2
            indices_above_half_max = np.where(waveform >= half_max)[0]
            fwhm = indices_above_half_max[-1] - indices_above_half_max[0] if len(indices_above_half_max) > 0 else np.nan
            metrics['fwhm'].append(fwhm)            
            # Calculate Euclidean distance from the mean waveform
            if len(mean_waveform) == len(waveform):
                euclidean_dist = euclidean(mean_waveform, waveform)
                metrics['euclidean_distance'].append(euclidean_dist)
        # Calculate Coefficient of Variation for each metric
        cv_results = {
            'unit_id': unit_id,
            'fwhm_cv': np.std(metrics['fwhm']) / np.mean(metrics['fwhm']) if np.mean(metrics['fwhm']) else np.nan,
            'auc_cv': np.std(metrics['auc']) / np.mean(metrics['auc']) if np.mean(metrics['auc']) else np.nan,
            'max_amplitude_cv': np.std(metrics['max_amplitude']) / np.mean(metrics['max_amplitude']) if np.mean(metrics['max_amplitude']) else np.nan,
            'euclidean_distance_cv': np.std(metrics['euclidean_distance']) / np.mean(metrics['euclidean_distance']) if np.mean(metrics['euclidean_distance']) else np.nan
        }
        results.append(cv_results)
    return pd.DataFrame(results)

def perform_umap(df):
    # Ensure the DataFrame is sorted by unit_id, spike_id, and time_point for consistent row ordering
    sorted_df = df.sort_values(['unit_id', 'spike_id', 'time_point'])
    # Pivot the data to create a 2D array where each row represents a spike and columns are time points
    waveforms = sorted_df.pivot(index='spike_id', columns='time_point', values='amplitude').values
    # Initialize UMAP reducer
    reducer = umap.UMAP(n_neighbors=15, random_state=42)
    # Perform UMAP transformation
    embedding = reducer.fit_transform(waveforms)
    # Create a DataFrame of the UMAP results
    umap_df = pd.DataFrame(embedding, columns=['umap_1', 'umap_2'])
    # Reset the index in sorted_df to make sure we can pull the correct spike_id and unit_id
    sorted_df = sorted_df.drop_duplicates('spike_id').set_index('spike_id')
    # Assign spike_id back to umap_df from the index of waveforms to ensure correct alignment
    umap_df['spike_id'] = sorted_df.index
    # Retrieve the unit_id for each spike_id and add it to umap_df
    umap_df['unit_id'] = sorted_df['unit_id']
    umap_df['unit_region'] = sorted_df['unit_region']
    return umap_df

def calculate_l_ratio(umap_df):
    l_ratios = []
    for (unit_id, unit_region), cluster in umap_df.groupby(['unit_id', 'unit_region']):
        cluster_center = cluster[['umap_1', 'umap_2']].mean().values
        other_data = umap_df[umap_df['unit_id'] != unit_id][['umap_1', 'umap_2']].values
        # Calculate covariance matrix of the cluster
        covariance_matrix = np.cov(cluster[['umap_1', 'umap_2']], rowvar=False)
        # Regularize matrix to prevent issues with matrix inversion if covariance matrix is singular or near-singular
        inv_cov_matrix = np.linalg.inv(covariance_matrix + np.eye(covariance_matrix.shape[0]) * 1e-5)
        # Calculate Mahalanobis distances within the cluster
        mahalanobis_distances = cluster[['umap_1', 'umap_2']].apply(
            lambda row: mahalanobis(row.values, cluster_center, inv_cov_matrix), axis=1
        )
        # Chi-squared cumulative distribution function values for the distances
        chi2_vals = chi2.cdf(mahalanobis_distances**2, df=2)  # 2 degrees of freedom for 2 features
        # Calculate Mahalanobis distances for all non-cluster spikes to the cluster center
        all_distances = [mahalanobis(point, cluster_center, inv_cov_matrix) for point in other_data]
        # L-Ratio calculation
        L_ratio = chi2_vals.sum() / len(all_distances)        
        l_ratios.append({
            'unit_id': unit_id,
            'unit_region': unit_region,
            'l_ratio': L_ratio
        })
    return pd.DataFrame(l_ratios)

#%% Parameters
sub = 16
night = 1
rt = pd.read_excel('D:/sleep_data/recording_times.xlsx')

# recordings = [
#     {
#         "recording_id": "sub16_sleep1",
#         'recording_length': int(round(
#             rt.loc[(rt['subject'] == int(16)) & (rt['night'] == int(1)), 'hours'].iloc[0]
#         )),
#         "mean_waveforms": "D:/sleep_data/waveforms/S16_1_mean_waveforms.csv",
#         "sampled_waveforms": "D:/sleep_data/waveforms/S16_1_waveforms_sampled.csv",
#     },
#     {
#         "recording_id": "sub24_sleep1",
#         'recording_length': int(round(
#             rt.loc[(rt['subject'] == int(24)) & (rt['night'] == int(1)), 'hours'].iloc[0]
#         )),
#         "mean_waveforms": "D:/sleep_data/waveforms/S24_1_mean_waveforms.csv",
#         "sampled_waveforms": "D:/sleep_data/waveforms/S24_1_waveforms_sampled.csv",
#     },
#     {
#         "recording_id": "sub24_sleep2",
#         'recording_length': int(round(
#             rt.loc[(rt['subject'] == int(24)) & (rt['night'] == int(2)), 'hours'].iloc[0]
#         )),
#         "mean_waveforms": "D:/sleep_data/waveforms/S24_2_mean_waveforms.csv",
#         "sampled_waveforms": "D:/sleep_data/waveforms/S24_2_waveforms_sampled.csv",
#     },
#     {
#         "recording_id": "sub24_sleep3",
#         'recording_length': int(round(
#             rt.loc[(rt['subject'] == int(24)) & (rt['night'] == int(3)), 'hours'].iloc[0]
#         )),
#         "mean_waveforms": "D:/sleep_data/waveforms/S24_3_mean_waveforms.csv",
#         "sampled_waveforms": "D:/sleep_data/waveforms/S24_3_waveforms_sampled.csv",    
#     }
# ]
# output_path = 'D:/sleep_data/waveforms/waveform_stability.csv'

recordings = [
    {
        "recording_id": f"sub{sub}_sleep{night}",
        "recording_length": int(round(
            rt.loc[(rt['subject'] == int(sub)) & (rt['night'] == int(night)), 'hours'].iloc[0]
        )),
        "mean_waveforms": f"D:/sleep_data/waveforms/S{sub}_{night}_mean_waveforms.csv",
        "sampled_waveforms": f"D:/sleep_data/waveforms/S{sub}_{night}_waveforms_sampled.csv",
    }
]
output_path = rf'D:/sleep_data/waveforms/S{sub}_{night}_waveform_stability.csv'
seed = 42

#%% Load Data
data = pd.DataFrame()
for recording in recordings:    
    # Process mean_waveforms
    mean_waveforms = pd.read_csv(recording['mean_waveforms'])
    mean_waveforms['type'] = 'mean' 
    mean_waveforms['percent'] = np.NaN
    mean_waveforms['spike_id'] = mean_waveforms.apply(lambda row: str(row['spike_id']) + "_" + str('mean'), axis=1)    
    # Process sampled_waveforms
    sampled_waveforms = pd.read_csv(recording['sampled_waveforms'])
    sampled_waveforms['type'] = 'sample'    
    sampled_waveforms['percent'] = ((sampled_waveforms['milliseconds'] / 1000) / (recording['recording_length'] * 3600)) * 100
    sampled_waveforms['spike_id'] = sampled_waveforms.apply(lambda row: str(row['spike_id']) + "_" + str('sample'), axis=1)
    # Row bind mean_waveforms and sampled_waveforms
    combined = pd.concat([mean_waveforms, sampled_waveforms], ignore_index=True)
    combined['unit_id'] = combined['unit_id'].astype(str) + '_' + recording['recording_id']
    combined['sub_session'] = recording['recording_id']
    combined['spike_id'] = combined.apply(lambda row: str(row['spike_id']) + "_" + str(row['unit_id']), axis=1)    
    # Append to data
    data = pd.concat([data, combined], ignore_index=True)

#%% Format data and set final spike_id
data = data[['unit_laterality', 'unit_region', 'unit_id', 'sub_session', 'type', 'spike_id', 'percent', 'time_point', 'amplitude']]
data['spike_id'] = pd.factorize(data['spike_id'])[0] + 1
# Filter out the mean waveforms for use as reference in calculating Euclidean distances
mean_waveforms = data[data['type'] == 'mean']
# Calculate metrics for sample waveforms
sample_waveforms = data[data['type'] == 'sample']

#%% Calculate Stability Metrics
unit_metrics = calculate_unit_metrics(sample_waveforms, mean_waveforms)
umap_results = perform_umap(sample_waveforms)
l_ratios = calculate_l_ratio(umap_results)
final_df = unit_metrics.merge(l_ratios, on='unit_id')
final_df = final_df.merge(
    sample_waveforms[['unit_id', 'sub_session', 'unit_region']].drop_duplicates(),
)

#%% Criterias (included by Rodrigo - optional but you need to correct _spikes and _spike_metrics from slp__2_3_extract_spike_times)
# final_df2 = final_df[
#     (final_df["auc_cv"] > -8) & (final_df["auc_cv"] < 7) &
#     (final_df["fwhm_cv"] < 1.6) &
#     (final_df["max_amplitude_cv"] > 0.1) & (final_df["max_amplitude_cv"] < 0.3) &
#     (final_df["euclidean_distance_cv"] < 0.4)# &
#     # (final_df["l_ratio_cv"] > 0.001) & (final_df["l_ratio_cv"] < 0.0045) # uses umap so you cannot define any cutoff
# ]

#%% Export for UMAP
final_df.to_csv(output_path, index=False)
