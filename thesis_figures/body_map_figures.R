# ============================================================================
# body_map_figures.R
#
# Body maps of forecast error for the model and for the Weller rule.
#
# This script uses the CHOIRBM's polygon coordinates directly and
# draws the map itself, with thin white borders and a green-yellow-red scale.
#
# Requires: install.packages(c("CHOIRBM", "ggplot2", "dplyr", "tibble", "scales"))
#
# DISCLAIMER: This code was generated using AI (DeepSeek)
# ============================================================================

library(CHOIRBM)
library(ggplot2)
library(dplyr)
library(tibble)
library(scales)

out_dir <- "./figures"
dir.create(out_dir, showWarnings = FALSE)

# Region-level results (test period, weeks) - Section 5.9
res <- tribble(
  ~region,                              ~mae_moe, ~mae_weller,
  "Head / neck / face",                 1.96,     2.65,
  "Trunk - chest",                       2.49,     2.98,
  "Trunk - abdomen / pelvis",            2.78,     3.13,
  "Upper extremity - wrist / hand",     3.15,     3.62,
  "Lower extremity - ankle / foot",     3.23,     4.14,
  "Lower extremity - knee / lower leg", 3.26,     4.19,
  "Upper extremity - elbow / forearm",  3.40,     3.61,
  "Spine",                               3.43,     3.63,
  "Lower extremity - hip / thigh",       4.07,     4.53,
  "Upper extremity - shoulder / arm",   4.12,     4.96
)

# Region -> CHOIR segment IDs (101-136 front, 201-238 back)
# Together, these cover all 74 segments of the silhouette
region_to_ids <- list(
  "Head / neck / face"                 = c(101, 102, 103, 104, 105, 106,
                                           201, 202, 203, 204, 205, 206),
  "Trunk - chest"                      = c(108, 109),
  "Trunk - abdomen / pelvis"           = c(116, 117, 121, 122, 223, 224),
  "Upper extremity - shoulder / arm"   = c(107, 110, 111, 112,
                                           207, 210, 211, 214),
  "Upper extremity - elbow / forearm"  = c(113, 114, 115, 118,
                                           215, 216, 217, 220),
  "Upper extremity - wrist / hand"     = c(119, 124, 125, 128,
                                           221, 226, 227, 230),
  "Lower extremity - hip / thigh"      = c(120, 123, 126, 127,
                                           222, 225, 228, 229),
  "Lower extremity - knee / lower leg" = c(129, 130, 131, 132,
                                           231, 232, 233, 234),
  "Lower extremity - ankle / foot"     = c(133, 134, 135, 136,
                                           235, 236, 237, 238),
  "Spine"                              = c(208, 209, 212, 213, 218, 219)
)

seg <- bind_rows(lapply(names(region_to_ids), function(r) {
  tibble(id = region_to_ids[[r]], region = r)
})) %>%
  left_join(res, by = "region")

# Polygon coordinates shipped with the package
front <- get("male_front_poly_coords_df", envir = asNamespace("CHOIRBM"))
back  <- get("male_back_poly_coords_df",  envir = asNamespace("CHOIRBM"))
positions <- bind_rows(front, back) %>%
  mutate(
    id    = as.numeric(id),
    group = ifelse(id < 200, "Front", "Back")   # the package's coordinates
  )

datapoly <- positions %>% inner_join(seg, by = "id")

stopifnot(
  nrow(datapoly) == nrow(positions),
  !any(is.na(datapoly$mae_moe)),
  !any(is.na(datapoly$mae_weller)),
  n_distinct(datapoly$id) == 74
)

# Shared colour scale: green (low) -> yellow -> orange -> red (high)
lim <- c(1.9, 5.0)
err_colours <- c("#1a9850", "#91cf60", "#d9ef8b", "#fee08b", "#fc8d59", "#d73027")

body_map <- function(value_col) {
  datapoly$value <- datapoly[[value_col]]
  ggplot(datapoly, aes(x = x, y = y, group = id, fill = value)) +
    geom_polygon(colour = "white", linewidth = 0.25) +
    scale_y_reverse() +
    scale_fill_gradientn(
      colours = err_colours, limits = lim, oob = squish,
      name = "MAE (weeks)", breaks = c(2, 3, 4, 5)
    ) +
    facet_wrap(~ factor(group, levels = c("Front", "Back")),
               labeller = as_labeller(c(Front = "Front", Back = "Back"))) +
    theme_void(base_size = 10) +
    theme(
      legend.position  = "bottom",
      legend.key.width = unit(22, "mm"),
      legend.key.height= unit(3, "mm"),
      strip.text       = element_text(size = 9),
      plot.margin      = margin(4, 4, 4, 4)
    )
}

p_moe    <- body_map("mae_moe")
p_weller <- body_map("mae_weller")

ggsave(file.path(out_dir, "body_map_moe.pdf"), p_moe, width = 5.6, height = 5.6)
ggsave(file.path(out_dir, "body_map_weller.pdf"), p_weller, width = 5.6, height = 5.6)