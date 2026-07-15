## Configuration
rm(list = ls())

library(tidyverse)
library(gridExtra)
library(grid)

setwd("D:/sleep_data")

#### Parameters ####
input_paths <- c(
  "waveforms/S16_1_waveform_stability.csv",
  "waveforms/S24_1_waveform_stability.csv",
  "waveforms/S24_2_waveform_stability.csv",
  "waveforms/S24_3_waveform_stability.csv",
  "waveforms/S39_1_waveform_stability.csv",
  "waveforms/S39_2_waveform_stability.csv",
  "waveforms/S39_3_waveform_stability.csv",
  "waveforms/S40_1_waveform_stability.csv",
  "waveforms/S40_2_waveform_stability.csv",
  "waveforms/S40_3_waveform_stability.csv",
  "waveforms/S41_1_waveform_stability.csv",
  "waveforms/S41_2_waveform_stability.csv",
  "waveforms/S41_3_waveform_stability.csv",
  "waveforms/S43_1_waveform_stability.csv",
  "waveforms/S43_2_waveform_stability.csv",
  "waveforms/S52_1_waveform_stability.csv",
  "waveforms/S52_2_waveform_stability.csv",
  "waveforms/S52_3_waveform_stability.csv"
)

output_dir <- "D:/sleep_data/Figures/waveform_stability"
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

micro_regions <- c("CLA", "ACC", "AMY", "PUL", "HPC", "aINS")
micro_colors <- c(
  "#5C92C0", # CLA
  "#80BA55", # ACC
  "#E69978", # AMY
  "#802f8c", # PUL
  "#8C8C8C", # HPC
  "#CC79A7"  # aINS
)

#### Compact style ####
base_font_size <- 6

theme_compact <- theme_minimal(base_family = "Arial", base_size = base_font_size) +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.3),
    axis.title = element_text(size = base_font_size),
    axis.text = element_text(size = base_font_size),
    plot.title = element_text(size = base_font_size, hjust = 0.5),
    legend.title = element_text(size = base_font_size),
    legend.text = element_text(size = base_font_size)
  )

#### Load files ####
df_list <- lapply(input_paths, function(path) {
  tmp <- read.csv(path)
  tmp$recording <- tools::file_path_sans_ext(basename(path))
  tmp
})

df <- bind_rows(df_list)

#### Remove bad units ####
bad_units <- tibble(
  unit_region = c("ACC", "HPC", "CLA"),
  unit_id     = c(
    "S016_Ch227_neg_Unit3_sub16_sleep1",
    "S024_Ch250_neg_Unit4_sub24_sleep1",
    "S052_Ch202_neg_Unit2_sub52_sleep2"
  )
)
# remove them
df <- df %>%
  anti_join(bad_units, by = c("unit_region", "unit_id"))

#### Keep neg and pos as separate units ####
df_units <- df %>%
  distinct(recording, unit_region, unit_id, .keep_all = TRUE)

#### Add subject and sleep/night information ####
df_units <- df_units %>%
  mutate(
    subject_num = as.integer(stringr::str_match(recording, "^S0*([0-9]+)_([0-9]+)")[, 2]),
    night_num   = as.integer(stringr::str_match(recording, "^S0*([0-9]+)_([0-9]+)")[, 3]),
    subject     = paste0("sub", subject_num),
    sleep       = paste0("night ", night_num),
    recording_label = paste(subject, sleep)
  )

#### Unit counts per subject/night and region ####
unit_counts_by_recording <- df_units %>%
  count(subject_num, night_num, recording_label, unit_region, name = "n_units") %>%
  complete(
    nesting(subject_num, night_num, recording_label),
    unit_region = micro_regions,
    fill = list(n_units = 0)
  ) %>%
  mutate(unit_region = factor(unit_region, levels = micro_regions)) %>%
  arrange(subject_num, night_num, unit_region)

#### Wide table: one row per subject/night ####
unit_counts_by_recording_wide <- unit_counts_by_recording %>%
  select(recording_label, unit_region, n_units) %>%
  pivot_wider(
    names_from = unit_region,
    values_from = n_units,
    values_fill = 0
  ) %>%
  rowwise() %>%
  mutate(Total = sum(c_across(all_of(micro_regions)))) %>%
  ungroup()

#### Total number of units per region ####
unit_counts_total <- df_units %>%
  count(unit_region, name = "n_units") %>%
  complete(unit_region = micro_regions, fill = list(n_units = 0)) %>%
  mutate(unit_region = factor(unit_region, levels = micro_regions)) %>%
  arrange(unit_region)

#### Total row in wide format ####
unit_counts_total_wide <- unit_counts_total %>%
  pivot_wider(
    names_from = unit_region,
    values_from = n_units,
    values_fill = 0
  ) %>%
  mutate(
    recording_label = "TOTAL",
    Total = sum(c_across(all_of(micro_regions)))
  ) %>%
  select(recording_label, all_of(micro_regions), Total)

#### Final table: subject/night counts + total below ####
unit_counts_final <- bind_rows(
  unit_counts_by_recording_wide,
  unit_counts_total_wide
)
write.csv(
  unit_counts_final,
  file.path(output_dir, "unit_counts_by_subject_sleep_region.csv"),
  row.names = FALSE
)
print(unit_counts_final)
unit_counts <- unit_counts_total

#### Loop over regions ####
for (region in micro_regions) {
  
  df_region <- df_units %>% filter(unit_region == region)
  color_val <- micro_colors[which(micro_regions == region)]
  
  n_region <- unit_counts %>%
    filter(unit_region == region) %>%
    pull(n_units)
  
  if (length(n_region) == 0) n_region <- 0
  
  region_title <- paste0(region, " (n = ", n_region, ") - pooled recordings")
  
  plot1 <- ggplot(df_region, aes(x = fwhm_cv, y = max_amplitude_cv)) +
    geom_point(size = 1.2, color = color_val, alpha = 0.7) +
    labs(
      x = "FWHM (CoV)",
      y = "Amplitude (CoV)",
      title = region_title
    ) +
    theme_compact
  
  plot2 <- ggplot(df_region, aes(x = auc_cv, y = max_amplitude_cv)) +
    geom_point(size = 1.2, color = color_val, alpha = 0.7) +
    labs(
      x = "AUC (CoV)",
      y = "Amplitude (CoV)",
      title = region_title
    ) +
    theme_compact
  
  plot3 <- ggplot(df_region, aes(x = euclidean_distance_cv, y = l_ratio)) +
    geom_point(size = 1.2, color = color_val, alpha = 0.7) +
    labs(
      x = "Euclidean Distance from Mean (CoV)",
      y = "L-Ratio",
      title = region_title
    ) +
    theme_compact
  
  grid_layout <- arrangeGrob(plot1, plot2, plot3, ncol = 3)
  
  output_file <- file.path(
    output_dir,
    paste0(region, "_pooled.svg")
  )
  
  ggsave(
    output_file,
    grid_layout,
    width = 15, height = 5, units = "cm"
  )
}