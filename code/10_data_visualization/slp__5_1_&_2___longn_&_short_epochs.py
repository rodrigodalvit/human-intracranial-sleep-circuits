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
from scipy.stats import zscore

import utils__config
os.chdir(utils__config.working_directory)
os.getcwd()
from utils__helpers_macro import hilbert_powerphase, hilbert_envelope
from utils__helpers_epoch import epoch_sw, epoch_kc, epoch_sp, epoch_spikes

#%% Parameters
# long 30
# short - You will need to run this script once for '1s epochs' and once for '10s epochs'

sub = '41'
night = '1'
epoch_length = 10 # bin width in seconds

fif_path    = rf'D:\sleep_data\fif\S{sub}_{night}_bipolar.fif'
hypno_path  = rf'D:\sleep_data\hypnograms\S{sub}_{night}_hypnogram.csv'
spike_path  = rf'D:\sleep_data\spikes\S{sub}_{night}_spikes.csv'
sw_path     = rf'D:\sleep_data\event_detection\S{sub}_{night}_SW.csv'
kc_path     = rf'D:\sleep_data\event_detection\S{sub}_{night}_KC.csv'
sp_path     = rf'D:\sleep_data\event_detection\S{sub}_{night}_SP.csv'
fastsp_path = rf'D:\sleep_data\event_detection\S{sub}_{night}_fastSP.csv'
slowsp_path = rf'D:\sleep_data\event_detection\S{sub}_{night}_slowSP.csv'

sw_out_path     = rf'D:\sleep_data\event_detection\S{sub}_{night}_sw_epochs_{epoch_length}s.csv'
kc_out_path     = rf'D:\sleep_data\event_detection\S{sub}_{night}_kc_epochs_{epoch_length}s.csv'
sp_out_path     = rf'D:\sleep_data\event_detection\S{sub}_{night}_sp_epochs_{epoch_length}s.csv'
fastsp_out_path = rf'D:\sleep_data\event_detection\S{sub}_{night}_fastsp_epochs_{epoch_length}s.csv'
slowsp_out_path = rf'D:\sleep_data\event_detection\S{sub}_{night}_slowsp_epochs_{epoch_length}s.csv'
spike_out_path  = rf'D:\sleep_data\spikes\S{sub}_{night}_spike_epochs_{epoch_length}s.csv'
hypno_out_path  = rf'D:\sleep_data\hypnograms\S{sub}_{night}_hypno_epochs_{epoch_length}s.csv' 

sw_merge_threshold = 1 # how close SW's need to be for merging (in seconds)
kc_merge_threshold = 0.15
sp_merge_threshold = 0.5
sampling_freq = 256 # (s.f. used to detect slow waves)
hypno_sfreq = 256 # (s.f. used to make hypnogram)
tmin = 'none' # datetime.datetime(2022, 4, 28, 0, 0, 0, 0, tzinfo = datetime.timezone.utc)
tmax = 'none'
n_jobs = -2

#%% Load Data
raw = mne.io.read_raw_fif(fif_path, preload = True, verbose = None)
# Select only macroelectrodes
raw.pick_types(seeg = True, ecog = True)
# Set the bin size; we set the stop interval
# to the total length of the recording
if tmin != 'none':
    last_bin = int((tmax - tmin).seconds / epoch_length) # will use this later
    bin_list = np.arange(0, (tmax - tmin).seconds + 1, epoch_length)
# Define tmin/tmax as the start/end of recording if not specified
else:  
    tmin = raw.times[0]
    tmax = raw.times[-1]
    last_bin = int((tmax - tmin) / epoch_length) # will use this later
    # bin_list = np.arange(0, (tmax - tmin) + 1, epoch_length)
    # Extend slightly beyond last time (to include last epoch)
    bin_list = np.arange(0, (tmax - tmin) + epoch_length + 1, epoch_length)

#%% Bin Hypnogram into Epochs
hypno = pd.read_csv(hypno_path, header = None)
hypno = hypno.reset_index()
hypno.columns = ['idx', 'stage']
# Bin the hypnogram into epochs based on sample number
hypno['epoch'] = pd.cut(hypno['idx'], bins = bin_list * hypno_sfreq, labels = False, include_lowest = True, right=False)
# Select the mode of the sleep stage within each epoch
hypno = hypno.groupby(['epoch'])['stage'].agg(pd.Series.mode).reset_index()
hypno.to_csv(hypno_out_path, index = False)

#%% Bin Delta Power into average per Epoch (SW and KC)
# Extract Power and Phase
delta = raw.copy()
delta = hilbert_powerphase(data = delta, lower = 0.3, upper = 4, njobs = n_jobs)
delta = delta[['time', 'channel', 'power']]
# Calculate z-score of power 
delta['log_power'] = 10 * np.log10(delta['power'])
delta['zlog_power'] = delta.groupby(['channel'])['log_power'].transform(zscore)
# Extract Envelope
delta_env = raw.copy()
delta_env = hilbert_envelope(data = delta_env, lower = 0.3, upper = 4, njobs = n_jobs)
delta_env = delta_env[['time', 'channel', 'envelope']]
# Calculate z-score of envelope
delta_env['z_envelope'] = delta_env.groupby(['channel'])['envelope'].transform(zscore)
# Combine Power/Phase and Envelope
delta = delta.merge(delta_env, on = ['time', 'channel'])
del delta_env
# Bin the data with integer bin labels (pandas.cut 
# by default will create bins open on the left)
delta['epoch'] = pd.cut(delta['time'], bins = bin_list, labels = False)
# Average delta power by Epoch
delta = delta.groupby(['epoch', 'channel'])[['log_power', 'zlog_power', 'envelope', 'z_envelope']].mean().round(2).reset_index()
delta = delta.rename(columns={'log_power':  'delta_log_power',
                              'zlog_power': 'delta_zlog_power',
                              'envelope':   'delta_envelope',
                              'z_envelope': 'delta_z_envelope'})

#%% Bin Sigma Power into average per Epoch (SP)
# Extract Power and Phase
sigma = raw.copy()
sigma = hilbert_powerphase(data = sigma, lower = 9, upper = 16, njobs = n_jobs)
sigma = sigma[['time', 'channel', 'power']]
# Calculate z-score of power 
sigma['log_power'] = 10 * np.log10(sigma['power'])
sigma['zlog_power'] = sigma.groupby(['channel'])['log_power'].transform(zscore)
# Extract Envelope
sigma_env = raw.copy()
sigma_env = hilbert_envelope(data = sigma_env, lower = 9, upper = 16, njobs = n_jobs)
sigma_env = sigma_env[['time', 'channel', 'envelope']]
# Calculate z-score of envelope
sigma_env['z_envelope'] = sigma_env.groupby(['channel'])['envelope'].transform(zscore)
# Combine Power/Phase and Envelope
sigma = sigma.merge(sigma_env, on = ['time', 'channel'])
del sigma_env
# Bin the data with integer bin labels (pandas.cut 
# by default will create bins open on the left)
sigma['epoch'] = pd.cut(sigma['time'], bins = bin_list, labels = False)
# Average sigma power by Epoch
sigma = sigma.groupby(['epoch', 'channel'])[['log_power', 'zlog_power', 'envelope', 'z_envelope']].mean().round(2).reset_index()
sigma['epoch'] = sigma['epoch'].astype(int)
sigma = sigma.rename(columns={'log_power':  'sigma_log_power',
                              'zlog_power': 'sigma_zlog_power',
                              'envelope':   'sigma_envelope',
                              'z_envelope': 'sigma_z_envelope'})

#%% Bin Beta Power into average per Epoch
# Extract Power and Phase
beta = raw.copy()
beta = hilbert_powerphase(data = beta, lower = 15, upper = 30, njobs = n_jobs)
beta = beta[['time', 'channel', 'power']]
# Calculate z-score of power and envelope
beta['log_power'] = 10 * np.log10(beta['power'])
beta['zlog_power'] = beta.groupby(['channel'])['log_power'].transform(zscore)
# Bin the data with integer bin labels (pandas.cut 
# by default will create bins open on the left)
beta['epoch'] = pd.cut(beta['time'], bins = bin_list, labels = False)
# Average beta power by Epoch
beta = beta.groupby(['epoch', 'channel'])[['log_power', 'zlog_power']].mean().round(2).reset_index()
beta['epoch']  = beta['epoch'].astype(int)
beta = beta.rename(columns={'log_power':  'beta_log_power',
                              'zlog_power': 'beta_zlog_power'})

#%% Bin SW's into duration per Epoch
sw = epoch_sw(sw_path = sw_path, 
                tmin = tmin, 
                tmax = tmax, 
                merge_threshold = sw_merge_threshold, 
                sampling_freq = sampling_freq, 
                bin_list = bin_list)
# Merge the Delta Power, Beta Power, and Slow Wave Duration data
sw_delta = delta.merge(sw, on = ['epoch', 'channel'])
sw_delta = sw_delta.merge(beta, on = ['epoch', 'channel'])
sw_delta.to_csv(sw_out_path, index = False)

#%% Bin KC's into duration per Epoch
kc = epoch_kc(kc_path = kc_path, 
                tmin = tmin, 
                tmax = tmax, 
                merge_threshold = kc_merge_threshold, 
                sampling_freq = sampling_freq, 
                bin_list = bin_list)
# Merge the Delta Power, Beta Power, and Slow Wave Duration data
kc_delta = delta.merge(kc, on = ['epoch', 'channel'])
kc_delta = kc_delta.merge(beta, on = ['epoch', 'channel'])
kc_delta.to_csv(kc_out_path, index = False)

#%% Bin SP's into duration per Epoch
sp = epoch_sp(sp_path = sp_path, 
                tmin = tmin, 
                tmax = tmax, 
                merge_threshold = sp_merge_threshold, 
                sampling_freq = sampling_freq, 
                bin_list = bin_list)
# Merge the Sigma Power, Beta Power, and Slow Wave Duration data
sp_sigma = sigma.merge(sp, on = ['epoch', 'channel'])
sp_sigma = sp_sigma.merge(beta, on = ['epoch', 'channel'])
sp_sigma.to_csv(sp_out_path, index = False)

#%% Bin Fast SP's into duration per Epoch
fastsp = epoch_sp(sp_path = fastsp_path, 
                tmin = tmin, 
                tmax = tmax, 
                merge_threshold = sp_merge_threshold, 
                sampling_freq = sampling_freq, 
                bin_list = bin_list)
# Merge the Sigma Power, Beta Power, and Slow Wave Duration data
fastsp_sigma = sigma.merge(fastsp, on = ['epoch', 'channel'])
fastsp_sigma = fastsp_sigma.merge(beta, on = ['epoch', 'channel'])
fastsp_sigma.to_csv(fastsp_out_path, index = False)

#%% Bin Slow SP's into duration per Epoch
slowsp = epoch_sp(sp_path = slowsp_path, 
                tmin = tmin, 
                tmax = tmax, 
                merge_threshold = sp_merge_threshold, 
                sampling_freq = sampling_freq, 
                bin_list = bin_list)
# Merge the Sigma Power, Beta Power, and Slow Wave Duration data
slowsp_sigma = sigma.merge(slowsp, on = ['epoch', 'channel'])
slowsp_sigma = slowsp_sigma.merge(beta, on = ['epoch', 'channel'])
slowsp_sigma.to_csv(slowsp_out_path, index = False)

#%% Bin spikes into FR per Epoch
spikes = epoch_spikes(spike_path = spike_path, bin_width = epoch_length, 
                      bin_list = bin_list, last_bin = last_bin)
spikes['epoch'] = spikes['epoch'].astype(int)
hypno['epoch'] = hypno['epoch'].astype(int)
delta['epoch'] = delta['epoch'].astype(int)
sw['epoch'] = sw['epoch'].astype(int)
kc['epoch'] = kc['epoch'].astype(int)
sp['epoch'] = sp['epoch'].astype(int)
fastsp['epoch'] = fastsp['epoch'].astype(int)
slowsp['epoch'] = slowsp['epoch'].astype(int)

# Delta band (SW and KC)
if 'delta_zlog_power' in delta.columns:
    delta = delta.rename(columns={'delta_zlog_power': 'delta_zscore'})
delta_mean = delta.groupby('epoch', as_index=False)['delta_zscore'].mean()

# Sigma band (SP)
if 'sigma_zlog_power' in sigma.columns:
    sigma = sigma.rename(columns={'sigma_zlog_power': 'sigma_zscore'})
sigma_mean = sigma.groupby('epoch', as_index=False)['sigma_zscore'].mean()

# Beta band
beta_mean = (beta.groupby('epoch', as_index=False)['beta_zlog_power'].mean()
             .rename(columns={'beta_zlog_power': 'beta_zscore'}))

# Event ratios
sw_mean = (sw.groupby('epoch', as_index=False)['ratio'].mean()
           .rename(columns={'ratio': 'SWs'}))
kc_mean = (kc.groupby('epoch', as_index=False)['ratio'].mean()
           .rename(columns={'ratio': 'KCs'}))
sp_mean = (sp.groupby('epoch', as_index=False)['ratio'].mean()
           .rename(columns={'ratio': 'SPs'}))
fastsp_mean = (fastsp.groupby('epoch', as_index=False)['ratio'].mean()
           .rename(columns={'ratio': 'fastSPs'}))
slowsp_mean = (slowsp.groupby('epoch', as_index=False)['ratio'].mean()
           .rename(columns={'ratio': 'slowSPs'}))

# Merge everything into spikes
spikes = (spikes
          .merge(delta_mean, on='epoch', how='left')   # delta power
          .merge(sigma_mean, on='epoch', how='left')   # sigma power
          .merge(beta_mean,  on='epoch', how='left')   # beta power
          .merge(sw_mean,    on='epoch', how='left')   # SW ratio
          .merge(kc_mean,    on='epoch', how='left')   # KC ratio
          .merge(sp_mean,    on='epoch', how='left')   # SP ratio
          .merge(fastsp_mean,    on='epoch', how='left')   # fast SP ratio
          .merge(slowsp_mean,    on='epoch', how='left')   # slow SP ratio
          .merge(hypno[['epoch', 'stage']], on='epoch', how='left'))

# Save
spikes.to_csv(spike_out_path, index=False)
