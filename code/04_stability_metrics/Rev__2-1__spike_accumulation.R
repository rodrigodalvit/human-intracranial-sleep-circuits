## Configuration
# Mikaela, let me know if worked

rm(list = ls())

library(data.table)
library(ggplot2)
library(ggbeeswarm)

setwd("D:/sleep_data")

recording_lengths <- c(
  2.01,   #16 1
  13.56,  #24 1
  12.89,  #24 2
  13.40,  #24 3
  14.52,  #39 1
  5.77,   #39 2
  14.87,  #39 3
  14.64,  #40 1
  14.73,  #40 2
  14.79,  #40 3
  14.92,  #41 1
  15.11,  #41 2
  15.12,  #41 3
  14.18,  #43 1
  14.68,  #43 2
  15.65,  #52 1
  16.04,  #52 2
  15.80   #52 3
)

input_paths <- c(
  "spikes/S16_1_spikes.csv",
  "spikes/S24_1_spikes.csv",
  "spikes/S24_2_spikes.csv",
  "spikes/S24_3_spikes.csv",
  "spikes/S39_1_spikes.csv",
  "spikes/S39_2_spikes.csv",
  "spikes/S39_3_spikes.csv",
  "spikes/S40_1_spikes.csv",
  "spikes/S40_2_spikes.csv",
  "spikes/S40_3_spikes.csv",
  "spikes/S41_1_spikes.csv",
  "spikes/S41_2_spikes.csv",
  "spikes/S41_3_spikes.csv",
  "spikes/S43_1_spikes.csv",
  "spikes/S43_2_spikes.csv",
  "spikes/S52_1_spikes.csv",
  "spikes/S52_2_spikes.csv",
  "spikes/S52_3_spikes.csv"
)

output_dir <- "Figures/spike_stability"
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

unit_region_colors <- c(
  "CLA"  = "#5C92C0",
  "AMY"  = "#E69978",
  "ACC"  = "#80BA55",
  "PUL"  = "#802f8c",
  "HPC"  = "#8C8C8C",
  "aINS" = "#CC79A7"
)

base_font_size <- 5

theme_compact <- theme_minimal(base_family = "Arial", base_size = base_font_size) +
  theme(
    panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.3),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    axis.title = element_text(size = base_font_size),
    axis.text = element_text(size = base_font_size),
    plot.title = element_text(size = base_font_size, hjust = 0.5),
    legend.position = "none"
  )

## Bad units: use the same full unit_id format used in waveform stability
bad_units <- data.table(
  unit_region = c("ACC", "HPC", "CLA"),
  unit_id_full = c(
    "S016_Ch227_neg_Unit3_sub16_sleep1",
    "S024_Ch250_neg_Unit4_sub24_sleep1",
    "S052_Ch202_neg_Unit2_sub52_sleep2"
  )
)

## Fast import
cols_keep <- c(
  "unit_laterality",
  "unit_region",
  "channel",
  "unit_id",
  "seconds"
)

df_list <- vector("list", length(input_paths))

for (i in seq_along(input_paths)) {
  
  message("Reading: ", input_paths[i])
  
  tmp <- fread(
    input_paths[i],
    select = cols_keep,
    showProgress = FALSE
  )
  
  tmp[, recording_length := recording_lengths[i]]
  tmp[, recording_file := basename(input_paths[i])]
  
  df_list[[i]] <- tmp
}

df_raw <- rbindlist(df_list, use.names = TRUE)

## Format variables
df_raw[, unit_region := as.character(unit_region)]
df_raw[, channel := as.character(channel)]
df_raw[, unit_id := as.character(unit_id)]

df_raw[, total_time_sec := recording_length * 60 * 60]
df_raw[, time_percent := seconds / total_time_sec * 100]

## Extract subject and night from recording file
## Example: S52_2_spikes.csv -> subject 52, night 2
df_raw[, subject_num := as.integer(sub("^S0*([0-9]+)_.*", "\\1", recording_file))]
df_raw[, night_num := as.integer(sub("^S0*[0-9]+_([0-9]+)_.*", "\\1", recording_file))]

## Create full unit ID to match bad_units and waveform-stability naming
df_raw[, unit_id_full := paste0(unit_id, "_sub", subject_num, "_sleep", night_num)]

## Unique unit key
df_raw[, unit_key := paste(recording_file, unit_region, channel, unit_id, sep = "_")]

## Remove duplicated spike times within unit
setkey(df_raw, unit_key, seconds)
df_raw <- unique(df_raw, by = c("unit_key", "seconds"))

## Check bad units found
bad_units_found <- unique(
  df_raw[bad_units, on = c("unit_region", "unit_id_full"), nomatch = 0],
  by = c("unit_region", "unit_id_full", "unit_key")
)

print(bad_units_found[, .(unit_region, unit_id_full, unit_key)])

## Remove bad units
df <- df_raw[!bad_units, on = c("unit_region", "unit_id_full")]

rm(df_raw)
gc()

## Compute firing rate and ISI violation %
isi_threshold_ms <- 3

setorder(df, unit_key, seconds)

df[, isi_ms := (seconds - shift(seconds, type = "lag")) * 1000, by = unit_key]

unit_metrics <- df[
  ,
  .(
    total_spikes = .N,
    total_time_sec = first(total_time_sec),
    firing_rate_hz = .N / first(total_time_sec),
    num_short_isi = sum(isi_ms < isi_threshold_ms, na.rm = TRUE)
  ),
  by = .(unit_region, channel, unit_id, unit_id_full, unit_key)
]

unit_metrics[, isi_percent := num_short_isi / total_spikes * 100]

## Diagnostic: unit counts by region
unit_counts <- unit_metrics[
  ,
  .(n_units = uniqueN(unit_key)),
  by = unit_region
][order(unit_region)]

print(unit_counts)

## 1% bins and cumulative spikes
df[, time_bin := floor(time_percent)]

df[time_bin < 0, time_bin := 0]
df[time_bin > 100, time_bin := 100]

df_binned <- df[
  ,
  .(bin_spike_count = .N),
  by = .(unit_region, channel, unit_id, unit_id_full, unit_key, time_bin)
]

setorder(df_binned, unit_key, time_bin)

df_binned[
  ,
  cumulative_spike_count := cumsum(bin_spike_count),
  by = unit_key
]

df_binned[
  ,
  spike_percent := cumulative_spike_count / max(cumulative_spike_count) * 100,
  by = unit_key
]

rm(df)
gc()

## RMSE
df_binned[, error := spike_percent - time_bin]

rmse_df <- df_binned[
  ,
  .(RMSE = sqrt(mean(error^2))),
  by = .(unit_region, channel, unit_id, unit_id_full, unit_key)
]

## Split once by region
unit_metrics_by_region <- split(unit_metrics, unit_metrics$unit_region)
df_binned_by_region <- split(df_binned, df_binned$unit_region)
rmse_by_region <- split(rmse_df, rmse_df$unit_region)

## Plot loop
for (region in names(unit_region_colors)) {
  
  region_color <- unit_region_colors[[region]]
  
  unit_metrics_region <- unit_metrics_by_region[[region]]
  df_binned_region <- df_binned_by_region[[region]]
  rmse_region <- rmse_by_region[[region]]
  
  if (is.null(unit_metrics_region) || nrow(unit_metrics_region) == 0) next
  
  n_region <- uniqueN(unit_metrics_region$unit_key)
  
  ## ISI x firing rate
  p_isi_fr <- ggplot(
    unit_metrics_region,
    aes(x = isi_percent, y = firing_rate_hz)
  ) +
    geom_point(
      size = 1.2,
      alpha = 0.7,
      color = region_color
    ) +
    scale_y_continuous(
      limits = c(0, NA),
      breaks = function(x) unique(sort(c(0, pretty(x))))
    ) +
    labs(
      x = paste0("ISI < ", isi_threshold_ms, " ms (%)"),
      y = "Firing Rate (Hz)",
      title = paste0(region, " (n = ", n_region, ") - ISI")
    ) +
    theme_compact
  
  ggsave(
    file.path(output_dir, paste0("ISI_firing_rate_", region, ".svg")),
    p_isi_fr,
    width = 4.8,
    height = 4.8,
    units = "cm",
    device = "svg"
  )
  
  ## CDF plot
  p_cdf <- ggplot(
    df_binned_region,
    aes(x = time_bin, y = spike_percent, group = unit_key)
  ) +
    geom_line(alpha = 0.3, color = region_color, linewidth = 0.25) +
    geom_abline(
      intercept = 0,
      slope = 1,
      linetype = "dashed",
      color = "black",
      linewidth = 0.25
    ) +
    scale_x_continuous(
      limits = c(0, 100),
      breaks = seq(0, 100, 20),
      expand = c(0, 0)
    ) +
    scale_y_continuous(
      limits = c(0, 100),
      breaks = seq(0, 100, 20),
      expand = c(0, 0)
    ) +
    labs(
      x = "Recording Time (%)",
      y = "Spike Count (%)",
      title = paste0(region, " (n = ", n_region, ") - CDF")
    ) +
    theme_compact
  
  ggsave(
    file.path(output_dir, paste0("CDF_", region, ".svg")),
    p_cdf,
    width = 6.5,
    height = 4.8,
    units = "cm",
    device = "svg"
  )
  
  ## RMSE plot
  p_swarm <- ggplot(
    rmse_region,
    aes(x = unit_region, y = RMSE)
  ) +
    geom_quasirandom(
      shape = 21,
      size = 1.2,
      stroke = 0.25,
      alpha = 0.4,
      fill = region_color,
      color = region_color
    ) +
    labs(
      x = "Unit Region",
      y = "RMSE",
      title = paste0(region, " (n = ", n_region, ") - RMSE")
    ) +
    theme_compact
  
  ggsave(
    file.path(output_dir, paste0("RMSE_", region, ".svg")),
    p_swarm,
    width = 4.8,
    height = 4.8,
    units = "cm",
    device = "svg"
  )
}