# Dependencies
# "cmdstanr", "posterior", "dplyr", "readr"
#
# @jeduque, 22022026

library(dplyr)
library(readr)
library(ggplot2)
library(cmdstanr)
library(posterior)
source("utils_hbr.R")

setwd('~/Library/CloudStorage/OneDrive-SegurosSuramericana,S.A/projects/harmonizing_neuroimaging/r_code')

# Select vol & output_file
pth_data <- '../data/'

options(mc.cores = parallel::detectCores())

df_tr <- readr::read_csv(paste0(pth_data, "61-vols-train-20022026.csv"), show_col_types = FALSE)
df_te <- readr::read_csv(paste0(pth_data, "61-vols-test-20022026.csv"), show_col_types = FALSE)

# ------------------------------------------------------------
# Fit HBR-het model for multiple features and collect convergence diagnostics
# ------------------------------------------------------------

# Map from user-friendly feature names to dataframe column names
features_to_run <- c("brain2icv","vol_CSF","vol_GM","vol_WM","vol_hipp","vol_accu",
                  "vol_amyg","vol_caud","vol_pall","vol_puta","vol_tha")

features_to_run <- c("vol_CSF","vol_accu",
                 "vol_amyg","vol_caud","vol_pall","vol_puta","vol_tha")

out_dir <- "~/data_dsk/msc_models"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

converg_list <- list()

for (feat in features_to_run) {
  message("\n==============================\nFitting feature: ", feat)

  out_rds <- file.path(out_dir, paste0("hbr_het_", feat, "_v1.rds"))

  model <- fit_hbr_model(
    df_train = df_tr,
    df_test  = df_te,
    y_col    = feat,
    stan_file = "hbr_heterosc.stan",
    X_formula = ~ 1 + age_z + sex
  )

  # Save model bundle
  saveRDS(model, out_rds)
  message("Saved model bundle to: ", out_rds)

  # Collect convergence diagnostics (if available)
  if (!is.null(model$df_converg)) {
    df_c <- model$df_converg |>
      dplyr::mutate(
        feature = feat,
        y_col = feat,
        model_path = out_rds
      )
    converg_list[[feat]] <- df_c
  } else {
    warning("model$df_converg is NULL for feature: ", feat)
  }
  out_csv <- file.path(out_dir, paste0("df_test_hbr_het_", feat, "_v1.csv"))
  readr::write_csv(model$df_test_out, out_csv)
}

df_converg_all <- dplyr::bind_rows(converg_list)

# Persist convergence summary
out_csv <- file.path(out_dir, "hbr_het_convergence_summary_part2.csv")
readr::write_csv(df_converg_all, out_csv)
message("Saved convergence summary to: ", out_csv)

print(df_converg_all)

