# Dependencies
# This script fits an HBR model and performs out-of-sample prediction for new observations from known sites.
#
# @jeduque, 20022026

library(dplyr)
library(readr)
library(cmdstanr)
library(posterior)

setwd('~/Library/CloudStorage/OneDrive-SegurosSuramericana,S.A/projects/harmonizing_neuroimaging/r_code')

# Import HBR utils functions
source("utils_hbr.R")

# {Part 1: Fit & save the model}-------------
# -------------------------------------------------------

# Select vol & output_file
wvol <-  'vol_hipp'
out_rds <-  '../models/hbr_mdl_vol_hipp_v1.rds'
pth_data <- '../data/'

df_tr <- readr::read_csv(paste0(pth_data,'61-vols-train-20022026.csv'), show_col_types = FALSE)

start_time <- Sys.time()
model <- fit_hbr_model(
  df_train = df_tr,
  y_col = 'vol_hipp',
  stan_file = "hbr_heterosc.stan",
  X_formula = ~ 1 + age + sex,
  prior_cfg = list(dist = 2, loc = 0, scale = 1, df = 3)
)
end_time <- Sys.time()
elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))

if (!dir.exists(dirname(out_rds))) dir.create(dirname(out_rds), recursive = TRUE)
saveRDS(model, out_rds)
message("Model bundle saved to: ", out_rds)


# Convergence diagnostics
sum_df <- model$fit$summary()
diag <- model$fit$sampler_diagnostics()
div <- diag[, , "divergent__"]
td <- diag[, , "treedepth__"]

df_convergence <- tibble(
  rhat_max = max(sum_df$rhat, na.rm = TRUE),
  rhat_mean = mean(sum_df$rhat, na.rm = TRUE),
  rhat_sd = sd(sum_df$rhat, na.rm = TRUE),
  ess_min = min(sum_df$ess_bulk, na.rm = TRUE),
  ess_median = median(sum_df$ess_bulk, na.rm = TRUE),
  ess_sd = sd(sum_df$ess_bulk, na.rm = TRUE),
  n_divergent = sum(div),
  max_treedepth_reached = sum(td >= 12),
  time_min = round(elapsed_sec/60, 2)
)
print(df_convergence)


# {Part 2: Load the model & predict}-------------
# -------------------------------------------------------

source("utils_hbr.R")
wvol <-  'vol_hipp'
out_rds <-  '../models/hbr_mdl_vol_hipp_v1.rds'
pth_data <- '../data/'

df_te <- readr::read_csv(paste0(pth_data,'61-vols-test-20022026.csv'), show_col_types = FALSE)

model <- readRDS(out_rds)

df_pred <- predict_hbr_model(
  model = model,
  df_new = df_te,
  keep_intermediate = keep_intermediate
)

if (!dir.exists(dirname(out_csv))) dir.create(dirname(out_csv), recursive = TRUE)
readr::write_csv(df_pred, out_csv)
message("Predictions saved to: ", out_csv)



# {Part 3: Update the model with new samples}----
# -----------------------------------------------

out_rds <-  '../models/hbr_mdl_vol_hipp_v1.rds'
pth_data <- '../data/'

# Load new data
df_te <- readr::read_csv(paste0(pth_data,'61-vols-test-20022026.csv'), show_col_types = FALSE)
df_tr2 <- df_te %>% filter(group == "HC")

# Load the model v1
model <- readRDS(out_rds)

model_v2 <- update_hbr_model(
  model = model,
  df_new_hc = df_tr2,
  chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.95,
  max_treedepth = 12
)

saveRDS(model_v2, '../models/hbr_mdl_vol_hipp_v2.rds')