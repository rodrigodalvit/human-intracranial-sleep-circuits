#### Configuration ####
rm(list = ls()) # clear all variables
library(tidyverse)
library(ggh4x)

setwd('D:/sleep_data')

#### Parameters ----
sub <- '16'
night <- '1'
spike_path <- paste0('spikes/S', sub,'_', night,'_spikes.csv')
#sws_corr_path <- paste0('Cache/Subject01/S', sub,'_', night,'_sws_corr.csv') # MISSING
plot_path <- paste0('Figures/rasters/S', sub,'_', night,'_unit_raster.svg')

#### Spike Munging ----
## Load and Format Spikes
spikes <- 
  read.csv(spike_path) %>%
  mutate(time = round(seconds/60, digits = 1)) %>%
  select(channel, unit_laterality, unit_region, sign, time) %>%
  distinct() %>%
  group_by(channel) %>%
  mutate(sort_value = n()) %>%
  ungroup()

spikes$side <- ifelse(spikes$unit_laterality == 'left', 'Left', 'Right')

## Merge with SW's to get distance correlation
#sws_corr <-
#  read.csv(sws_corr_path) %>%
#  select(unit_id, dcor) %>%
#  group_by(unit_id) %>%
#  filter(dcor == max(dcor))
data <- spikes
p <- ggplot(data, aes(x = time, y = reorder(channel, sort_value))) + 
  # all spikes same color (black); if you prefer side-based color, see below
  geom_raster(aes(fill = side)) +
  scale_fill_manual(values = c('Left' = 'gray40', 'Right' = 'red')) +
  # one panel per brain region (CLA, aINS, ACC, AMY, HPC, TH, etc.)
  facet_wrap(~ unit_region, scales = 'free_y') +
  scale_x_continuous(expand = c(0, 0)) +
  labs(x = 'Time (min)',
       y = 'Channel',
       caption = 'Channels sorted by spike count within each brain region') +
  theme_minimal() + 
  theme(
    axis.title.x = element_text(size = 14),
    axis.title.y = element_text(size = 14),
    axis.text.x  = element_text(size = 10),
    axis.ticks.x = element_line(size = 0.4),
    axis.ticks.y = element_blank(),
    strip.text   = element_text(size = 12),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.border     = element_rect(colour = 'black', fill = NA, size = 0.5)
  )

ggsave(file = plot_path, p, width = 10, height = 6, dpi = 300)