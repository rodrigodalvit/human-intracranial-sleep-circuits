#!/usr/bin/env python
# coding: utf-8

import os
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import neo
import quantities as pq

from tqdm import tqdm
from joblib import Parallel, delayed
from itertools import combinations, product

from elephant.conversion import BinnedSpikeTrain as elephant_bst
from elephant.spike_train_correlation import cross_correlation_histogram as elephant_cch
import elephant.spike_train_surrogates as sgt

import utils__config

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
os.chdir(utils__config.working_directory)

warnings.filterwarnings("ignore")
warnings.simplefilter("ignore", category=RuntimeWarning)
np.seterr(all="ignore")

BASE_DIR = Path(r"D:\sleep_data")
SPIKES_DIR = BASE_DIR / "spikes"
HYPNO_DIR = BASE_DIR / "hypnograms"
CORR_DIR = BASE_DIR / "correlograms"
RT_PATH = BASE_DIR / "recording_times.xlsx"

CORR_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------
nrem_spikes_only = True
all_region_pairs = True
surrogate_num = 100
hypno_sampling_freq = 256
bin_size = 5 * pq.ms
cc_window = [-10, 10]   # in number of bins
dither = 20 * pq.ms
n_cores = -4

# -----------------------------------------------------------------------------
# Choose what to run
# -----------------------------------------------------------------------------
# OPTION A: manually define subject/night combinations
subject_night_list = [
    (16, 1),
    (24, 1),(24, 2),(24, 3),
    (39, 1),(39, 2),(39, 3),
    (40, 1),(40, 2),(40, 3),
    (41, 1),(41, 2),(41, 3),
    (43, 1),(43, 2),
    (52, 1),(52, 2),(52, 3),
]

# OPTION B: automatically run all combinations from recording_times.xlsx
# rt = pd.read_excel(RT_PATH)
# subject_night_list = list(rt[["subject", "night"]].drop_duplicates().itertuples(index=False, name=None))

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
def compute_cross_correlation(spike_train_1, spike_train_2, bin_size):
    binned_st1 = elephant_bst(spike_train_1, bin_size=bin_size, tolerance=None)
    binned_st2 = elephant_bst(spike_train_2, bin_size=bin_size, tolerance=None)

    cc_hist, lags = elephant_cch(
        binned_st1,
        binned_st2,
        window=cc_window,
        border_correction=False,
        binary=False,
        kernel=None
    )
    return cc_hist.magnitude.flatten()

def compute_and_annotate_correlations(spike_train_1, spike_train_2, bin_size, surrogate_num, dither):
    surrogate_spike_trains = sgt.surrogates(
        spiketrain=spike_train_2,
        n_surrogates=surrogate_num,
        method="dither_spikes",
        dt=dither
    )

    original_hist_values = compute_cross_correlation(spike_train_1, spike_train_2, bin_size)

    surrogate_values = np.zeros((surrogate_num, len(original_hist_values)))
    for i, surrogate in enumerate(surrogate_spike_trains):
        surrogate_values[i, :] = compute_cross_correlation(spike_train_1, surrogate, bin_size)

    surrogate_mean = np.mean(surrogate_values, axis=0)
    surrogate_std = np.std(surrogate_values, axis=0)

    # avoid division by zero
    surrogate_std[surrogate_std == 0] = np.nan
    z_scores = (original_hist_values - surrogate_mean) / surrogate_std

    meta = {
        "unit_1": spike_train_1.annotations["unit_id"],
        "unit_2": spike_train_2.annotations["unit_id"],
        "region_1": spike_train_1.annotations["unit_region"],
        "region_2": spike_train_2.annotations["unit_region"],
        "laterality_1": spike_train_1.annotations["unit_laterality"],
        "laterality_2": spike_train_2.annotations["unit_laterality"],
    }

    z_scored_result = meta.copy()
    original_result = meta.copy()

    for ordinal, z_score in enumerate(z_scores, start=1):
        z_scored_result[f"lag_{ordinal}"] = z_score

    for ordinal, value in enumerate(original_hist_values, start=1):
        original_result[f"lag_{ordinal}"] = value

    return z_scored_result, original_result

def run_one_subject_night(sub, night, rt):
    input_path = SPIKES_DIR / f"S{sub}_{night}_spikes.csv"
    hypno_path = HYPNO_DIR / f"S{sub}_{night}_hypnogram.csv"

    if not input_path.exists():
        print(f"[SKIP] Missing spikes file: {input_path}")
        return None, None

    if not hypno_path.exists():
        print(f"[SKIP] Missing hypnogram file: {hypno_path}")
        return None, None

    row = rt.loc[(rt["subject"] == int(sub)) & (rt["night"] == int(night))]
    if row.empty:
        print(f"[SKIP] No recording length for subject {sub}, night {night}")
        return None, None

    recording_length = row["hours"].iloc[0]

    # -------------------------------------------------------------------------
    # Load spikes
    # -------------------------------------------------------------------------
    spike_times = pd.read_csv(input_path)
    spike_times = spike_times[["unit_laterality", "unit_region", "unit_id", "seconds"]].copy()

    t_start = 0
    t_stop = recording_length * 3600

    # -------------------------------------------------------------------------
    # Load hypnogram and merge
    # -------------------------------------------------------------------------
    hypno = pd.read_csv(hypno_path, header=None)
    hypno = hypno.reset_index()
    hypno.columns = ["sample", "stage"]
    hypno["time"] = hypno["sample"] / hypno_sampling_freq
    hypno["stage"] = np.where(hypno["stage"].isin([2, 3]), "NREM", "WREM")

    spike_times = pd.merge_asof(
        spike_times.sort_values("seconds"),
        hypno.sort_values("time"),
        left_on="seconds",
        right_on="time",
        direction="nearest"
    )
    spike_times.drop(columns=["sample", "time"], inplace=True)

    if nrem_spikes_only:
        spike_times = spike_times[spike_times["stage"] == "NREM"].copy()

    if spike_times.empty:
        print(f"[SKIP] No spikes after filtering for subject {sub}, night {night}")
        return None, None

    # -------------------------------------------------------------------------
    # Convert to Neo SpikeTrains
    # -------------------------------------------------------------------------
    unit_meta = (
        spike_times
        .drop_duplicates(subset=["unit_id"])
        .set_index("unit_id")[["unit_region", "unit_laterality"]]
        .to_dict("index")
    )

    spike_trains = []
    for unit_id in spike_times["unit_id"].unique():
        unit_times = spike_times.loc[spike_times["unit_id"] == unit_id, "seconds"].values

        st = neo.SpikeTrain(unit_times * pq.s, t_start=t_start * pq.s, t_stop=t_stop * pq.s)
        st.annotate(
            unit_id=unit_id,
            unit_region=unit_meta[unit_id]["unit_region"],
            unit_laterality=unit_meta[unit_id]["unit_laterality"]
        )
        spike_trains.append(st)

    if len(spike_trains) < 2:
        print(f"[SKIP] Fewer than 2 units for subject {sub}, night {night}")
        return None, None

    # -------------------------------------------------------------------------
    # Pairing
    # -------------------------------------------------------------------------
    if all_region_pairs:
        spike_train_pairs = list(combinations(spike_trains, 2))
    else:
        cla_spike_trains = [st for st in spike_trains if st.annotations["unit_region"] == "CLA"]
        amy_acc_spike_trains = [st for st in spike_trains if st.annotations["unit_region"] in ["AMY", "ACC"]]
        spike_train_pairs = list(product(cla_spike_trains, amy_acc_spike_trains))

    if len(spike_train_pairs) == 0:
        print(f"[SKIP] No valid unit pairs for subject {sub}, night {night}")
        return None, None

    # -------------------------------------------------------------------------
    # Compute correlations
    # -------------------------------------------------------------------------
    results = Parallel(n_jobs=n_cores)(
        delayed(compute_and_annotate_correlations)(st1, st2, bin_size, surrogate_num, dither)
        for st1, st2 in tqdm(spike_train_pairs, desc=f"S{sub}_N{night}", leave=False)
    )

    zscored_correlograms = []
    original_correlograms = []

    for z_scored_result, original_result in results:
        z_scored_result["subject"] = sub
        z_scored_result["night"] = night

        original_result["subject"] = sub
        original_result["night"] = night

        zscored_correlograms.append(z_scored_result)
        original_correlograms.append(original_result)

    z_df = pd.DataFrame(zscored_correlograms)
    o_df = pd.DataFrame(original_correlograms)

    return z_df, o_df

# -----------------------------------------------------------------------------
# Run all requested subject/night combinations
# -----------------------------------------------------------------------------
rt = pd.read_excel(RT_PATH)

all_z = []
all_o = []

for sub, night in subject_night_list:
    print(f"Running subject {sub}, night {night}...")
    z_df, o_df = run_one_subject_night(sub, night, rt)

    if z_df is not None and not z_df.empty:
        all_z.append(z_df)

        # optional: save each session separately
        z_df.to_csv(CORR_DIR / f"S{sub}_{night}_zcorrelogram_n{surrogate_num}_combined.csv", index=False)

    if o_df is not None and not o_df.empty:
        all_o.append(o_df)

        # optional: save each session separately
        o_df.to_csv(CORR_DIR / f"S{sub}_{night}_ocorrelogram_n{surrogate_num}_combined.csv", index=False)

# -----------------------------------------------------------------------------
# Save one unique combined output
# -----------------------------------------------------------------------------
if all_z:
    final_z = pd.concat(all_z, ignore_index=True)
    final_z.to_csv(CORR_DIR / f"ALLSUBJECTS_ALLNIGHTS_zcorrelogram_n{surrogate_num}.csv", index=False)
    print("Saved combined z-score correlogram file.")

if all_o:
    final_o = pd.concat(all_o, ignore_index=True)
    final_o.to_csv(CORR_DIR / f"ALLSUBJECTS_ALLNIGHTS_ocorrelogram_n{surrogate_num}.csv", index=False)
    print("Saved combined original correlogram file.")

print("Done.")