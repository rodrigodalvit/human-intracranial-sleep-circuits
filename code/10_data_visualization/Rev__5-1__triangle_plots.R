#### Configuration ####
rm(list = ls())
library(tidyverse)
library(tune)
library(patchwork)

knitr::opts_knit$set(root.dir = 'D:/sleep_data')
setwd('D:/sleep_data')

#### Parameters ####
sub <- '16'
night <- '1'

paths <- list(
  short = paste0('spikes/S', sub,'_', night,'_spike_epochs_10s.csv'),
  long  = paste0('spikes/S', sub,'_', night,'_spike_epochs_30s.csv')
)

micro_regions <- c('CLA', 'AMY', 'ACC', 'TH', 'HPC', 'aINS')
micro_colors <- c('#0b74bb', '#E69978', '#80BA55', '#802f8c', '#8C8C8C', '#CC79A7')

#### Helper Functions ####
out_paths <- function(cond, type) paste0('Figures/S', sub,'_', night,'_', type, '_', cond, '.svg')

read_data <- function(paths, cols_select, id_col = "unit_id") {
  data <- lapply(paths, function(path) {
    date <- gsub(".*/(.*)/.*\\.csv$", "\\1", path)
    read.csv(path) %>%
      select(all_of(cols_select)) %>%
      mutate(unit_id = paste(.data[[id_col]], date, sep = "_"))
  }) %>% bind_rows()
  return(data)
}

process_condition <- function(data, region_col = "unit_region", condition_col, thresholds, labels) {
  data <- data %>%
    mutate(unit_region = factor(.data[[region_col]], levels = micro_regions)) %>%
    mutate(cond_group = case_when(
      .data[[condition_col]] >= thresholds[2] ~ labels[1],
      .data[[condition_col]] <= thresholds[1] ~ labels[2],
      TRUE ~ labels[3]
    )) %>%
    group_by(unit_id, unit_region, cond_group) %>%
    summarise(FR = mean(fr),
              logFR = log2(mean(fr)), .groups = 'drop') %>%
    pivot_wider(id_cols = c(unit_id, unit_region),
                names_from = cond_group,
                values_from = logFR)
  return(data)
}

compute_summary <- function(x) {
  n <- length(x)
  mu <- mean(x)
  stderr <- sd(x)/sqrt(n)
  ci_halfwidth <- stderr * qt(0.975, df = n-1)
  data.frame(mean = mu, lower = mu - ci_halfwidth, upper = mu + ci_halfwidth)
}

mini_bar_plot <- function(data, high_col, low_col, colors = micro_colors) {
  counts <- data %>%
    group_by(unit_region) %>%
    summarise(
      high_count = sum(.data[[high_col]] > .data[[low_col]], na.rm = TRUE),
      low_count  = sum(.data[[high_col]] <= .data[[low_col]], na.rm = TRUE),
      .groups = 'drop'
    ) %>%
    pivot_longer(
      cols      = c(high_count, low_count),
      names_to  = "condition",
      values_to = "count"
    ) %>%
    mutate(
      condition = ifelse(
        condition == "high_count",
        paste(high_col, ">",  low_col),
        paste(high_col, "<=", low_col)
      )
    )
  
  ggplot(counts, aes(x = condition, y = count, fill = unit_region)) +
    geom_bar(alpha = 0.6, stat = "identity") +
    geom_hline(yintercept = 0, color = "black", size = 1) +
    geom_text(aes(label = count, y = count / 2),
              vjust = 0.5,
              color = "black") +
    scale_fill_manual(
      values = setNames(colors, micro_regions),
      drop   = FALSE
    ) +
    facet_wrap(~ unit_region) +
    theme_void() +
    theme(
      legend.position = "none"
    )
}

triangle_plot <- function(data, high_col, low_col, xlab, ylab, colors = micro_colors) {
  
  # 1) Summary (mean + 95% CI) per region
  sum_data <- data %>%
    group_by(unit_region) %>%
    summarise(
      across(
        .cols  = c(x = .data[[high_col]], y = .data[[low_col]]),
        .fns   = compute_summary,
        .names = "{.col}_"
      )
    ) %>%
    tidyr::unnest(cols = c(x_, y_), names_sep = "")
  
  # 2) Plot (NO labels/numbers inside)
  ggplot() +
    geom_abline(
      slope     = 1,
      intercept = 0,
      linetype  = "dashed"
    ) +
    geom_point(
      data = data,
      aes(
        x     = .data[[high_col]],
        y     = .data[[low_col]],
        color = unit_region
      ),
      size  = 3,
      alpha = 0.5
    ) +
    geom_linerange(
      data  = sum_data,
      aes(
        y    = y_mean,
        xmin = x_lower,
        xmax = x_upper
      ),
      color     = "black",
      linewidth = 0.75
    ) +
    geom_linerange(
      data  = sum_data,
      aes(
        x    = x_mean,
        ymin = y_lower,
        ymax = y_upper
      ),
      color     = "black",
      linewidth = 0.75
    ) +
    scale_color_manual(
      values = setNames(colors, micro_regions),
      drop   = FALSE
    ) +
    facet_wrap(~ unit_region) +
    coord_obs_pred() +
    labs(
      x = xlab,
      y = ylab
    ) +
    theme_minimal() +
    theme(
      legend.position  = "none",
      axis.title       = element_text(size = 14),
      axis.text        = element_text(size = 10),
      axis.ticks       = element_line(size = 0.4),
      strip.text       = element_text(size = 8),
      legend.title     = element_blank(),
      legend.text      = element_text(size = 10),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.border     = element_rect(
        colour = "black",
        fill   = NA,
        size   = 1
      )
    )
}

#### Read Data ####
long_data <- read_data(paths$long, c("unit_id","unit_region","unit_laterality","fr","stage"))
short_data <- read_data(paths$short, c("unit_id","unit_region","unit_laterality","fr",
                                       "delta_zscore","SWs","KCs","SPs"))

#### Process Conditions ####
stage_data <- long_data %>%
  mutate(stage = ifelse(stage == 1, 'n23', 'not_n23')) %>%
  group_by(unit_id, unit_region, stage) %>%
  summarise(FR = mean(fr), logFR = log2(mean(fr)), .groups = 'drop') %>%
  pivot_wider(id_cols = c(unit_id, unit_region), names_from = stage, values_from = logFR)
# Correct factor order for stage_data
stage_data$unit_region <- factor(stage_data$unit_region,
                                 levels = c('CLA', 'AMY', 'ACC', 'TH', 'HPC', 'aINS'))

swa_data <- process_condition(short_data, "unit_region", "delta_zscore", 
                              thresholds = quantile(short_data$delta_zscore)[c(2,4)],
                              labels = c("SWA","noSWA","midSWA"))

sws_data <- process_condition(short_data, "unit_region", "SWs", 
                              thresholds = c(0, mean(short_data$SWs)),
                              labels = c("SWS","noSWS","midSWS"))

kc_data <- process_condition(short_data, "unit_region", "KCs", 
                             thresholds = c(0, mean(short_data$KCs)),
                             labels = c("KC","noKC","midKC"))

sp_data <- process_condition(short_data, "unit_region", "SPs", 
                             thresholds = c(0, mean(short_data$SPs)),
                             labels = c("SP","noSP","midSP"))

#### Mini Bar Plots ####
plots_mini <- list(
  stage = mini_bar_plot(stage_data, "n23", "not_n23"),
  swa   = mini_bar_plot(swa_data, "SWA", "noSWA"),
  sws   = mini_bar_plot(sws_data, "SWS", "noSWS"),
  kc    = mini_bar_plot(kc_data, "KC", "noKC"),
  sp    = mini_bar_plot(sp_data, "SP", "noSP")
)

## Save mini bar plots
#for(cond in names(plots_mini)) {
#  ggsave(filename = out_paths(cond, "mini_barplot"), plot = plots_mini[[cond]],
#         width = 3, height = 1.5, dpi = 300, limitsize = FALSE)
#}

#### Triangle Scatterplots ####
plots_triangle <- list(
  stage = triangle_plot(stage_data, "n23", "not_n23", "log2 FR in NREM", "log2 FR not in NREM"),
  swa   = triangle_plot(swa_data, "SWA", "noSWA", "log2 FR high SWA", "log2 FR low SWA"),
  sws   = triangle_plot(sws_data, "SWS", "noSWS", "log2 FR high SW presence", "log2 FR no SW presence"),
  kc    = triangle_plot(kc_data, "KC", "noKC", "log2 FR high KC", "log2 FR low KC"),
  sp    = triangle_plot(sp_data, "SP", "noSP", "log2 FR high SP", "log2 FR low SP")
)


## Save triangle plots
#for(cond in names(plots_triangle)) {
#  ggsave(filename = out_paths(cond, "triangle_scatterplot"), plot = plots_triangle[[cond]],
#         width = 9, height = 3, dpi = 300, limitsize = FALSE)
#}
#### Combined mini-bar + triangle side by side ####

combined_plots <- list()

for (cond in names(plots_triangle)) {
  combined_plots[[cond]] <-
    plots_mini[[cond]] + plots_triangle[[cond]] +
    plot_layout(widths = c(1, 3))  # left = mini-bar, right = triangle
}

# Save combined figures (this is what you want)
for (cond in names(combined_plots)) {
  ggsave(
    filename = out_paths(cond, "miniBar_plus_triangle"),
    plot     = combined_plots[[cond]],
    width    = 10,   # adjust as needed
    height   = 3,
    dpi      = 300,
    limitsize = FALSE
  )
}
#### Combined triangle + mini-bar side by side ####
combined_plots <- list()
for (cond in names(plots_triangle)) {
  combined_plots[[cond]] <-
    plots_triangle[[cond]] + plots_mini[[cond]] + 
    plot_layout(widths = c(3, 1))
}
# Save combined figures
for (cond in names(combined_plots)) {
  ggsave(
    filename = out_paths(cond, "miniBar_plus_triangle"),
    plot     = combined_plots[[cond]],
    width    = 5,
    height   = 3,
    dpi      = 300,
    limitsize = FALSE
  )
}

