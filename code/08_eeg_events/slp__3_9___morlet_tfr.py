#!/usr/bin/env python
# coding: utf-8

# ============================================================
# Memory-efficient Morlet TFR for 30-s epochs
# Old-style output, frequency-batched
# ============================================================

#%% Libraries
import os
import gc
import numpy as np
import pandas as pd
import mne
from mne.time_frequency import tfr_array_morlet
from scipy.stats import zscore

try:
    import utils__config
    os.chdir(utils__config.working_directory)
    print("Working directory:", os.getcwd())
except Exception:
    print("utils__config not loaded. Using current directory:", os.getcwd())


#%% Helpers
def safe_zscore(x):
    x = np.asarray(x, dtype=float)

    if np.all(np.isnan(x)):
        return np.full_like(x, np.nan, dtype=float)

    if np.nanstd(x) == 0:
        return np.zeros_like(x, dtype=float)

    return zscore(x, nan_policy="omit")


def gaussian_rolling_mean_old_style(tfr, rolling_mean_samples=3):
    '''
    Match the old-code smoothing logic as closely as possible.

    Old code:
        saved_epochs = tfr['epoch']
        tfr = tfr.groupby(['channel', 'frequency']).rolling(...).mean()
        tfr = tfr.reset_index()
        tfr.drop(columns=['level_2'], inplace=True)
        tfr['epoch'] = saved_epochs
    '''

    if rolling_mean_samples is None or rolling_mean_samples <= 1:
        return tfr

    saved_epochs = tfr["epoch"].copy()

    try:
        tfr_smoothed = (
            tfr
            .groupby(["channel", "frequency"])
            .rolling(
                window=rolling_mean_samples,
                min_periods=1,
                center=True,
                win_type="gaussian"
            )
            .mean()
        )

    except TypeError:
        tfr_smoothed = (
            tfr
            .groupby(["channel", "frequency"])
            .rolling(
                window=rolling_mean_samples,
                min_periods=1,
                center=True,
                win_type="gaussian"
            )
            .mean(std=1)
        )

    tfr_smoothed = tfr_smoothed.reset_index()

    if "level_2" in tfr_smoothed.columns:
        tfr_smoothed.drop(columns=["level_2"], inplace=True)

    tfr_smoothed["epoch"] = saved_epochs.values

    return tfr_smoothed


def compute_tfr_30s_epochs_freq_batches_oldstyle(
    fif_path,
    output_path,
    resample_frequency,
    freqs,
    n_cycles=6.0,
    tfr_decimation=1,
    epoch_len_sec=30,
    rolling_mean_samples=3,
    mode="old_low",
    freq_batch_size=1,
    preload=True,
    use_float32=False,
    overwrite=True
):
    '''
    Memory-efficient Morlet TFR that keeps results close to the original code.

    Key choices for closest match:
      - old-style pd.cut() epoch binning
      - old-style gaussian smoothing
      - float64 by default
      - n_jobs=1
      - tfr_decimation=1
      - freq_batch_size=1

    Increase freq_batch_size only after validating that the output matches.
    '''

    print("\n======================================")
    print(f"Processing mode: {mode}")
    print("======================================")
    print("File:", fif_path)

    if not os.path.exists(fif_path):
        raise FileNotFoundError(f"File not found: {fif_path}")

    raw = mne.io.read_raw_fif(
        fif_path,
        preload=preload,
        verbose=False
    )

    print("Original channel count:", len(raw.ch_names))
    print("Original channel types:", sorted(set(raw.get_channel_types())))

    if mode == "old_low":
        print("Mode old_low: keeping original channel set. No pick_types applied.")

    elif mode == "hpc_ripple":
        raw.pick_types(seeg=True, eeg=False, ecog=False)
        print("Mode hpc_ripple: selected SEEG only.")

    else:
        raise ValueError("mode must be 'old_low' or 'hpc_ripple'.")

    print("Selected channel count:", len(raw.ch_names))
    print("Selected channel types:", sorted(set(raw.get_channel_types())))

    if len(raw.ch_names) == 0:
        raise RuntimeError("No channels found after selection.")

    freqs = np.asarray(freqs, dtype=float)

    if np.any(freqs <= 0):
        raise ValueError("All frequencies must be > 0 Hz. Morlet TFR cannot use 0 Hz.")

    original_sfreq = float(raw.info["sfreq"])
    effective_nyquist = min(original_sfreq / 2, resample_frequency / 2)

    if np.max(freqs) >= effective_nyquist:
        raise ValueError(
            f"Max requested frequency = {np.max(freqs)} Hz, "
            f"but effective Nyquist = {effective_nyquist} Hz. "
            f"Lower max frequency or increase resample_frequency."
        )

    if original_sfreq != resample_frequency:
        print(f"Resampling from {original_sfreq} Hz to {resample_frequency} Hz...")
        raw.resample(resample_frequency, npad="auto")

    sf = float(raw.info["sfreq"])
    print("Final sfreq:", sf)

    timestamps = raw.times
    if tfr_decimation > 1:
        timestamps = timestamps[::tfr_decimation]

    data = raw.get_data(
        units=dict(seeg="uV", eeg="uV", ecog="uV")
    )

    if use_float32:
        print("Using float32. Lower memory but may differ slightly from original.")
        data = data.astype(np.float32)
    else:
        print("Using float64. Closer to original.")
        data = data.astype(np.float64)

    ts_array = data[np.newaxis, :, :]

    del data
    gc.collect()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if overwrite and os.path.exists(output_path):
        os.remove(output_path)

    write_header = True
    total_freqs = len(freqs)

    for start in range(0, total_freqs, freq_batch_size):

        batch_freqs = freqs[start:start + freq_batch_size]

        print(
            f"\nComputing frequencies {start + 1}-{start + len(batch_freqs)} "
            f"of {total_freqs}: {batch_freqs[0]}-{batch_freqs[-1]} Hz"
        )

        if np.ndim(n_cycles) == 0:
            batch_n_cycles = n_cycles
        else:
            n_cycles_arr = np.asarray(n_cycles)
            if len(n_cycles_arr) != len(freqs):
                raise ValueError("If n_cycles is an array, it must have the same length as freqs.")
            batch_n_cycles = n_cycles_arr[start:start + freq_batch_size]

        tfr_batch = tfr_array_morlet(
            ts_array,
            sfreq=sf,
            freqs=batch_freqs,
            n_cycles=batch_n_cycles,
            zero_mean=False,
            use_fft=True,
            decim=tfr_decimation,
            output="power",
            n_jobs=-2,
            verbose=False
        )

        tfr_batch = np.asarray(tfr_batch)

        if use_float32:
            tfr_batch = tfr_batch.astype(np.float32)

        tfr_batch = np.squeeze(tfr_batch, axis=0)

        if tfr_batch.ndim == 2:
            tfr_batch = tfr_batch[:, np.newaxis, :]

        n_channels, n_freqs, n_times = tfr_batch.shape
        timestamps_batch = timestamps[:n_times]

        # Old-style pd.cut() binning
        bin_list = np.arange(0, 1000000, epoch_len_sec)

        epoch_ids = pd.cut(
            timestamps_batch,
            bins=bin_list,
            labels=False
        )

        valid_mask = ~pd.isna(epoch_ids)
        epoch_ids = np.asarray(epoch_ids[valid_mask], dtype=int)

        tfr_batch = tfr_batch[:, :, valid_mask]

        rows = []

        for ch_idx, ch_name in enumerate(raw.ch_names):

            for f_idx, freq in enumerate(batch_freqs):

                power_by_time = tfr_batch[ch_idx, f_idx, :].astype(float)

                tmp = pd.DataFrame({
                    "epoch": epoch_ids,
                    "power": power_by_time
                })

                tmp = (
                    tmp
                    .groupby("epoch", as_index=False)
                    .agg(power=("power", "mean"))
                )

                power = tmp["power"].to_numpy(dtype=float)
                epochs = tmp["epoch"].to_numpy(dtype=int)

                logpower = 10 * np.log10(power + 1e-12)

                meanpower = np.nanmean(power)
                log_meanpower = 10 * np.log10(meanpower + 1e-12)

                logpower_mean = np.nanmean(logpower)

                logmpower_freq = logpower - log_meanpower
                logpower_freq = logpower - logpower_mean

                lmpf_zscore = safe_zscore(logmpower_freq)
                lpf_zscore = safe_zscore(logpower_freq)

                out_tmp = pd.DataFrame({
                    "channel": ch_name,
                    "frequency": freq,
                    "epoch": epochs,
                    "power": power,
                    "logpower": logpower,
                    "logmpower_freq": logmpower_freq,
                    "logpower_freq": logpower_freq,
                    "lmpf_zscore": lmpf_zscore,
                    "lpf_zscore": lpf_zscore
                })

                rows.append(out_tmp)

        batch_df = pd.concat(rows, ignore_index=True)

        batch_df = gaussian_rolling_mean_old_style(
            batch_df,
            rolling_mean_samples=rolling_mean_samples
        )

        batch_df.to_csv(
            output_path,
            mode="a",
            header=write_header,
            index=False
        )

        write_header = False

        print("Batch output shape:", batch_df.shape)

        del tfr_batch, batch_df, rows
        gc.collect()

    print("\nFinished.")
    print(f"[SAVE] TFR 30-s epochs -> {output_path}")

    del ts_array, raw
    gc.collect()

    return output_path


#%% Main
if __name__ == "__main__":

    sub = "41"
    night = "1"

    base_dir = r"D:\sleep_data"

    low_fif_path = rf"{base_dir}\fif\S{sub}_{night}_bipolar.fif"

    out_dir = rf"{base_dir}\event_detection"
    os.makedirs(out_dir, exist_ok=True)

    tfr_low_path = rf"{out_dir}\S{sub}_{night}_tfr_30s_epochs.csv"

    # ------------------------------------------------------------
    # Frequency options
    # ------------------------------------------------------------

    # Option A: closest to original if original used 1-25 Hz
    freqs = np.round(np.arange(1, 26, 1), 2)

    # Option B: full 0.1-26 Hz, 0.1-Hz resolution
    # freqs = np.round(np.arange(0.1, 26.01, 0.1), 2)

    # ------------------------------------------------------------
    # n_cycles options
    # ------------------------------------------------------------

    # Option A: closest to original
    n_cycles = 6.0

    # Option B: recommended for 0.1-26 Hz
    # n_cycles = np.clip(freqs * 4, 2, 6)

    # ------------------------------------------------------------
    # Run
    # ------------------------------------------------------------

    tfr_path = compute_tfr_30s_epochs_freq_batches_oldstyle(
        fif_path=low_fif_path,
        output_path=tfr_low_path,
        resample_frequency=128,
        freqs=freqs,
        n_cycles=n_cycles,
        tfr_decimation=1,       # closest to original
        epoch_len_sec=30,
        rolling_mean_samples=3,
        mode="old_low",
        freq_batch_size=13,      # closest to original; try 5 or 10 after validating
        preload=True,
        use_float32=False,      # closest to original
        overwrite=True
    )

    print("Done:", tfr_path)
