# Dependencies
# - dplyr
# - cmdstanr
# - posterior
#
# @jeduque, 20022026

fit_hbr_model <- function(
    df_train,
    df_test = NULL,                    # Optional test set (same columns as df_train); used to populate Stan *_test fields
    y_col = "vol_hipp",                   # Name of the outcome column (e.g., vol_hipp, brain2icv, vol_GM, ...)
    stan_file = "hbr_heterosc.stan",
    X_formula = ~ 1 + age_z,              # You may change to ~ 1 + age_z + sex
    prior_cfg = list(dist = 1, loc = 0, scale = 1, df = 3),  # Half-normal by default
    seed = 123,
    chains = 4,
    iter_warmup = 1000,
    iter_sampling = 1000,
    adapt_delta = 0.95,
    max_treedepth = 12,
    refresh = 200
) {
  # -------------------------------------------------------
  # 0) Minimal column validation
  # -------------------------------------------------------
  required_cols <- c("age", "site")
  miss <- setdiff(required_cols, names(df_train))
  if (length(miss) > 0) stop("Missing required columns in df_train: ", paste(miss, collapse = ", "))

  if (!(y_col %in% names(df_train))) {
    stop("df_train must contain the outcome column specified in y_col: '", y_col, "'.")
  }
  if (!is.numeric(df_train[[y_col]])) {
    stop("The outcome column specified in y_col must be numeric. y_col='", y_col, "'.")
  }
  if (anyNA(df_train[[y_col]])) {
    stop("The outcome column specified in y_col contains NA values. Impute or filter before fitting the model. y_col='", y_col, "'.")
  }
  if (!is.null(df_test)) {
    miss_te <- setdiff(c("age", "site", y_col), names(df_test))
    if (length(miss_te) > 0) stop("Missing required columns in df_test: ", paste(miss_te, collapse = ", "))
    if (!is.numeric(df_test[[y_col]])) {
      stop("The outcome column specified in y_col must be numeric in df_test. y_col='", y_col, "'.")
    }
    if (anyNA(df_test[[y_col]])) {
      stop("The outcome column specified in y_col contains NA values in df_test. Impute or filter before fitting the model. y_col='", y_col, "'.")
    }
  }

  # -------------------------------------------------------
  # 1) Create stable site mapping
  # -------------------------------------------------------
  site_levels <- sort(unique(df_train$site))
  site_map <- setNames(seq_along(site_levels), site_levels)  # name -> id 1..S

  df_train <- df_train |>
    dplyr::mutate(
      site_id = unname(site_map[as.character(site)])
    )
  if (!is.null(df_test)) {
    site_chr_te <- as.character(df_test$site)
    unknown_sites_te <- setdiff(unique(site_chr_te), names(site_map))
    if (length(unknown_sites_te) > 0) {
      stop("Unknown site values in df_test (not seen in training): ", paste(unknown_sites_te, collapse = ", "))
    }
    df_test <- df_test |>
      dplyr::mutate(
        site_id = unname(site_map[site_chr_te])
      )
  }

  # -------------------------------------------------------
  # 2) Store standardization parameters (train) and create standardized variables
  # -------------------------------------------------------
  y_mean <- mean(df_train[[y_col]])
  y_sd <- stats::sd(df_train[[y_col]])

  age_mean <- mean(df_train$age)
  age_sd <- stats::sd(df_train$age)

  if (y_sd == 0) stop("y_sd = 0. Check the outcome column. y_col='", y_col, "'.")
  if (age_sd == 0) stop("age_sd = 0. Check df_train$age.")

  df_train <- df_train |>
    dplyr::mutate(
      y_raw = .data[[y_col]],
      age_z = (age - age_mean) / age_sd,
      y_std = (y_raw - y_mean) / y_sd
    )
  if (!is.null(df_test)) {
    df_test <- df_test |>
      dplyr::mutate(
        y_raw = .data[[y_col]],
        age_z = (age - age_mean) / age_sd,
        y_std = (y_raw - y_mean) / y_sd
      )
  }

  # Keep a lightweight, preprocessed copy of df_test for convenience (if provided)
  if (!is.null(df_test)) {
    df_test_proc <- df_test
  } else {
    df_test_proc <- NULL
  }

  # -------------------------------------------------------
  # 3) Build design matrix with explicit intercept
  # -------------------------------------------------------
  X <- stats::model.matrix(X_formula, df_train)
  K <- ncol(X)
  X_colnames <- colnames(X)
  S <- length(site_levels)
  N <- nrow(df_train)
  if (!is.null(df_test)) {
    X_test <- stats::model.matrix(X_formula, df_test)
    if (ncol(X_test) != K) {
      stop(sprintf("Test design matrix column count mismatch: expected %d, got %d.", K, ncol(X_test)))
    }
    if (!identical(colnames(X_test), X_colnames)) {
      stop(sprintf(
        "Test design matrix column names mismatch.\nExpected: %s\nGot: %s",
        paste(X_colnames, collapse = ", "),
        paste(colnames(X_test), collapse = ", ")
      ))
    }
  } else {
    X_test <- X
  }

  # -------------------------------------------------------
  # 4) Stan data (train) + placeholder for test
  #    (this allows the same model to be reused for prediction via generated quantities)
  # -------------------------------------------------------
  stan_data_train <- list(
    N = N,
    K = K,
    S = S,
    X = X,
    y = df_train$y_std,
    site_id = df_train$site_id,

    # Test set (optional). If df_test is NULL, use training data as default.
    N_test = if (is.null(df_test)) N else nrow(df_test),
    X_test = if (is.null(df_test)) X else X_test,
    site_id_test = if (is.null(df_test)) df_train$site_id else df_test$site_id,
    y_test = if (is.null(df_test)) df_train$y_std else df_test$y_std,

    # Prior selector
    prior_sigma_dist = prior_cfg$dist,
    prior_loc = prior_cfg$loc,
    prior_scale = prior_cfg$scale,
    prior_df = prior_cfg$df
  )

  # -------------------------------------------------------
  # 5) Compile and fit with cmdstanr
  # -------------------------------------------------------
  if (!requireNamespace("cmdstanr", quietly = TRUE)) {
    stop("cmdstanr is not installed. Install with install.packages('cmdstanr') and cmdstanr::install_cmdstan().")
  }

  mod <- cmdstanr::cmdstan_model(stan_file)

  start_time <- Sys.time()
  fit <- mod$sample(
    data = stan_data_train,
    seed = seed,
    chains = chains,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    refresh = refresh,
    parallel_chains = min(chains, parallel::detectCores()),
    adapt_delta = adapt_delta,
    max_treedepth = max_treedepth
  )

  sum_df <- fit$summary()
  end_time <- Sys.time()
  elapsed_sec <- as.numeric(difftime(end_time, start_time, units = "secs"))
  
  # Convergence diagnostics
  diag <- fit$sampler_diagnostics()
  div <- diag[, , "divergent__"]
  td <- diag[, , "treedepth__"]
  
  df_converg <- tibble(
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

  # -------------------------------------------------------
  # 5b) If df_test was provided, compute test predictions directly from the fitted draws
  # -------------------------------------------------------
  df_test_out <- NULL
  if (!is.null(df_test)) {
    if (!requireNamespace("posterior", quietly = TRUE)) {
      stop("The 'posterior' package is required to compute df_test_out. Please install it.")
    }

    draws_df <- posterior::as_draws_df(fit$draws())
    mu_cols <- grep("^mu_hat_test\\[", colnames(draws_df), value = TRUE)
    sigma_cols <- grep("^sigma_hat_test\\[", colnames(draws_df), value = TRUE)
    yrep_cols <- grep("^y_rep_test\\[", colnames(draws_df), value = TRUE)

    if (length(mu_cols) != nrow(df_test)) stop("mu_hat_test dimension mismatch with df_test.")
    if (length(sigma_cols) != nrow(df_test)) stop("sigma_hat_test dimension mismatch with df_test.")

    mu_mat <- as.matrix(draws_df[, mu_cols, drop = FALSE])
    sigma_mat <- as.matrix(draws_df[, sigma_cols, drop = FALSE])

    mu_hat_std <- colMeans(mu_mat)
    sigma_hat_std <- colMeans(sigma_mat)

    mu_ci_std <- apply(mu_mat, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)
    sigma_ci_std <- apply(sigma_mat, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)

    # Back-transform to original scale
    mu_hat <- mu_hat_std * y_sd + y_mean
    sigma_hat <- sigma_hat_std * y_sd

    mu_ci95_low <- mu_ci_std[1, ] * y_sd + y_mean
    mu_ci95_high <- mu_ci_std[2, ] * y_sd + y_mean
    sigma_ci95_low <- sigma_ci_std[1, ] * y_sd
    sigma_ci95_high <- sigma_ci_std[2, ] * y_sd

    # True posterior predictive interval if y_rep_test is available; otherwise use a normal approximation
    if (length(yrep_cols) == nrow(df_test)) {
      yrep_mat <- as.matrix(draws_df[, yrep_cols, drop = FALSE])
      yrep_orig <- yrep_mat * y_sd + y_mean
      yhat <- colMeans(yrep_orig)
      y_ci <- apply(yrep_orig, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)
      y_ci95_low <- y_ci[1, ]
      y_ci95_high <- y_ci[2, ]
    } else {
      yhat <- mu_hat
      y_ci95_low <- mu_hat - 1.96 * sigma_hat
      y_ci95_high <- mu_hat + 1.96 * sigma_hat
    }

    # z-score using posterior means of mu and sigma
    z_hat <- (df_test$y_raw - mu_hat) / sigma_hat

    df_test_out <- df_test
    df_test_out$yhat <- yhat
    df_test_out$mu_hat <- mu_hat
    df_test_out$sigma_hat <- sigma_hat
    df_test_out$z_hat <- z_hat

    df_test_out$mu_ci95_low <- mu_ci95_low
    df_test_out$mu_ci95_high <- mu_ci95_high
    df_test_out$sigma_ci95_low <- sigma_ci95_low
    df_test_out$sigma_ci95_high <- sigma_ci95_high
    df_test_out$y_ci95_low <- y_ci95_low
    df_test_out$y_ci95_high <- y_ci95_high
  }

  # -------------------------------------------------------
  # 6) Build sklearn-like model bundle (model object)
  # -------------------------------------------------------
  model_bundle <- list(
    engine = "cmdstanr",
    stan_file = stan_file,
    compiled_model = mod,
    fit = fit,
    stan_data_train = stan_data_train,
    has_test = !is.null(df_test),
    df_test = df_test_proc,
    X_test = X_test,
    df_test_out = df_test_out,

    # Preprocessing (for out-of-sample consistency)
    X_formula = X_formula,
    y_col = y_col,
    y_mean = y_mean,
    y_sd = y_sd,
    age_mean = age_mean,
    age_sd = age_sd,

    # Site mapping
    site_levels = site_levels,
    site_map = site_map,

    # Training design dimensions
    K = K,
    S = S,
    X_colnames = X_colnames,

    # Prior configuration (for reproducibility)
    prior_cfg = prior_cfg,
    
    # convergence 
    df_converg = df_converg
  )

  class(model_bundle) <- c("hbr_model", class(model_bundle))
  return(model_bundle)
}


#' -------------------------  Predict new data using a fitted HBR model
#'
#' @param model A fitted model object returned by `fit_hbr_model()`.
#' @param df_new A data.frame containing new data to predict. Must include columns `age`, `site`,
#'   and the outcome column specified in `model$y_col`.
#' @param keep_intermediate Logical, if FALSE (default) drops intermediate columns (`age_z`, `y_std`) from output.
#'
#' @return A data.frame with original `df_new` columns plus appended columns:
#'   `site_id`, `age_z`, `y_raw`, `yhat`, `mu_hat`, `sigma_hat`, `z_hat`,
#'   `mu_ci95_low`, `mu_ci95_high`, `sigma_ci95_low`, `sigma_ci95_high`, `y_ci95_low`, `y_ci95_high`.
#'   If `keep_intermediate=FALSE`, `age_z` and `y_std` columns are dropped (but `y_raw` and `site_id` remain).
#'   The predictive interval y_ci95_* is computed from posterior predictive draws (y_rep_test) returned by Stan.
predict_hbr_model <- function(model, df_new, keep_intermediate = FALSE) {
  # Validate required columns
  required_cols <- c("age", "site", model$y_col)
  miss <- setdiff(required_cols, names(df_new))
  if (length(miss) > 0) stop("Missing required columns in df_new: ", paste(miss, collapse = ", "))

  # Extract y_col name
  y_col <- model$y_col

  # Copy df_new to avoid modifying original
  df_pred <- df_new

  # Compute age_z using model's age_mean and age_sd
  df_pred$age_z <- (df_pred$age - model$age_mean) / model$age_sd

  # Extract y_raw and compute y_std using model's y_mean and y_sd
  df_pred$y_raw <- df_pred[[y_col]]
  if (!is.numeric(df_pred$y_raw)) stop("The outcome column in df_new must be numeric. y_col='", y_col, "'.")
  if (anyNA(df_pred$y_raw)) stop("The outcome column in df_new contains NA values. Impute or filter before prediction. y_col='", y_col, "'.")
  df_pred$y_std <- (df_pred$y_raw - model$y_mean) / model$y_sd

  # Build design matrix for new data
  X_new <- stats::model.matrix(model$X_formula, df_pred)

  # Check design matrix columns match training (same order and names)
  if (ncol(X_new) != model$K) {
    stop(sprintf("Design matrix column count mismatch: expected %d, got %d.", model$K, ncol(X_new)))
  }
  if (!identical(colnames(X_new), model$X_colnames)) {
    stop(sprintf(
      "Design matrix column names mismatch.\nExpected: %s\nGot: %s",
      paste(model$X_colnames, collapse = ", "),
      paste(colnames(X_new), collapse = ", ")
    ))
  }

  # Map site to site_id using model$site_map
  site_chr <- as.character(df_pred$site)
  unknown_sites <- setdiff(unique(site_chr), names(model$site_map))
  if (length(unknown_sites) > 0) {
    stop("Unknown site values in df_new: ", paste(unknown_sites, collapse = ", "))
  }
  df_pred$site_id <- unname(model$site_map[site_chr])

  # Prepare stan_data_pred with training data copied from the fitted bundle + test data filled
  stan_data_pred <- model$stan_data_train
  stan_data_pred$N_test <- nrow(df_pred)
  stan_data_pred$X_test <- X_new
  stan_data_pred$site_id_test <- df_pred$site_id
  stan_data_pred$y_test <- df_pred$y_std

  # Ensure prior settings match the fitted model bundle (for completeness)
  stan_data_pred$prior_sigma_dist <- model$prior_cfg$dist
  stan_data_pred$prior_loc <- model$prior_cfg$loc
  stan_data_pred$prior_scale <- model$prior_cfg$scale
  stan_data_pred$prior_df <- model$prior_cfg$df

  # Use generate_quantities to get posterior predictive draws for new data
  # NOTE: cmdstanr's generate_quantities() API varies by version.
  # Use positional argument for fitted parameters (draws) to avoid unused-argument errors.
  gq <- model$compiled_model$generate_quantities(
    model$fit$draws(),
    data = stan_data_pred
  )

  # Extract draws using posterior package
  if (!requireNamespace("posterior", quietly = TRUE)) {
    stop("The 'posterior' package is required for prediction. Please install it.")
  }
  draws_df <- posterior::as_draws_df(gq$draws())

  # Extract columns matching mu_hat_test[ and sigma_hat_test[ and y_rep_test[
  mu_cols <- grep("^mu_hat_test\\[", colnames(draws_df), value = TRUE)
  sigma_cols <- grep("^sigma_hat_test\\[", colnames(draws_df), value = TRUE)
  yrep_cols <- grep("^y_rep_test\\[", colnames(draws_df), value = TRUE)

  if (length(mu_cols) != nrow(df_pred)) stop("Number of mu_hat_test draws does not match number of new observations.")
  if (length(sigma_cols) != nrow(df_pred)) stop("Number of sigma_hat_test draws does not match number of new observations.")
  if (length(yrep_cols) != nrow(df_pred)) stop("Number of y_rep_test draws does not match number of new observations.")

  # Extract matrices: draws x observations
  mu_mat <- as.matrix(draws_df[, mu_cols, drop = FALSE])
  sigma_mat <- as.matrix(draws_df[, sigma_cols, drop = FALSE])
  yrep_mat <- as.matrix(draws_df[, yrep_cols, drop = FALSE])

  # Posterior summaries for mu and sigma (standardized scale)
  mu_hat <- colMeans(mu_mat)
  sigma_hat <- colMeans(sigma_mat)

  mu_ci95 <- apply(mu_mat, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)
  sigma_ci95 <- apply(sigma_mat, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)

  # True posterior predictive summaries from y_rep_test (standardized scale), back-transformed
  yrep_orig <- yrep_mat * model$y_sd + model$y_mean
  yhat <- colMeans(yrep_orig)

  y_ci95 <- apply(yrep_orig, 2, quantile, probs = c(0.025, 0.975), na.rm = TRUE)
  y_ci95_low <- y_ci95[1, ]
  y_ci95_high <- y_ci95[2, ]

  # z-score in original scale (based on posterior means of mu and sigma)
  z_hat <- (df_pred$y_raw - (mu_hat * model$y_sd + model$y_mean)) / (sigma_hat * model$y_sd)

  # Append results to df_pred (original scale)
  df_pred$yhat <- yhat
  df_pred$mu_hat <- mu_hat * model$y_sd + model$y_mean
  df_pred$sigma_hat <- sigma_hat * model$y_sd
  df_pred$z_hat <- z_hat
  df_pred$mu_ci95_low <- mu_ci95[1, ] * model$y_sd + model$y_mean
  df_pred$mu_ci95_high <- mu_ci95[2, ] * model$y_sd + model$y_mean
  df_pred$sigma_ci95_low <- sigma_ci95[1, ] * model$y_sd
  df_pred$sigma_ci95_high <- sigma_ci95[2, ] * model$y_sd
  df_pred$y_ci95_low <- y_ci95_low
  df_pred$y_ci95_high <- y_ci95_high

  # Drop intermediate columns if requested
  if (!keep_intermediate) {
    df_pred$age_z <- NULL
    df_pred$y_std <- NULL
  }

  return(df_pred)
}


#' -------------------------  Update a fitted HBR model with new healthy control data
#'
#' Periodic posterior refresh by refitting the same Stan model on (old training data + new healthy controls)
#' from previously seen sites, using the SAME preprocessing parameters and design matrix definition.
#'
#' @param model A fitted model object returned by `fit_hbr_model()`.
#' @param df_new_hc A data.frame with new healthy control data. Must include columns `age`, `site`,
#'   and the outcome column specified in `model$y_col`.
#' @param seed Random seed for sampling.
#' @param chains Number of chains for sampling.
#' @param iter_warmup Number of warmup iterations.
#' @param iter_sampling Number of sampling iterations.
#' @param adapt_delta Adapt delta parameter for Stan.
#' @param max_treedepth Maximum tree depth for Stan.
#' @param refresh Refresh rate for Stan sampling output.
#'
#' @return An updated model object with refitted posterior and incremented version tag.
update_hbr_model <- function(
  model,
  df_new_hc,
  seed = 123,
  chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.95,
  max_treedepth = 12,
  refresh = 200
) {
  # Validate model engine and components
  if (!identical(model$engine, "cmdstanr")) stop("Only models with engine 'cmdstanr' can be updated.")
  if (is.null(model$compiled_model) || is.null(model$fit) || is.null(model$stan_data_train)) {
    stop("Model object must contain compiled_model, fit, and stan_data_train elements to update.")
  }

  # Validate required columns in df_new_hc
  required_cols <- c("age", "site", model$y_col)
  miss <- setdiff(required_cols, names(df_new_hc))
  if (length(miss) > 0) stop("Missing required columns in df_new_hc: ", paste(miss, collapse = ", "))

  y_col <- model$y_col
  y_vals <- df_new_hc[[y_col]]
  if (!is.numeric(y_vals)) stop("The outcome column in df_new_hc must be numeric. y_col='", y_col, "'.")
  if (anyNA(y_vals)) stop("The outcome column in df_new_hc contains NA values. Impute or filter before updating. y_col='", y_col, "'.")

  # Validate all sites are previously seen
  site_chr <- as.character(df_new_hc$site)
  unknown_sites <- setdiff(unique(site_chr), names(model$site_map))
  if (length(unknown_sites) > 0) stop("Unknown site values in df_new_hc: ", paste(unknown_sites, collapse = ", "))

  # Preprocess new data using stored parameters
  df_upd <- df_new_hc
  df_upd$age_z <- (df_upd$age - model$age_mean) / model$age_sd
  df_upd$y_raw <- df_upd[[y_col]]
  df_upd$y_std <- (df_upd$y_raw - model$y_mean) / model$y_sd
  df_upd$site_id <- unname(model$site_map[site_chr])

  # Build design matrix for new data and validate columns
  X_new <- stats::model.matrix(model$X_formula, df_upd)
  if (ncol(X_new) != model$K) {
    stop(sprintf("Design matrix column count mismatch: expected %d, got %d.", model$K, ncol(X_new)))
  }
  if (!identical(colnames(X_new), model$X_colnames)) {
    stop(sprintf(
      "Design matrix column names mismatch.\nExpected: %s\nGot: %s",
      paste(model$X_colnames, collapse = ", "),
      paste(colnames(X_new), collapse = ", ")
    ))
  }

  # Append to previous training data (already standardized)
  old_X <- model$stan_data_train$X
  old_y <- model$stan_data_train$y
  old_site <- model$stan_data_train$site_id

  X_all <- rbind(old_X, X_new)
  y_all <- c(old_y, df_upd$y_std)
  site_all <- c(old_site, df_upd$site_id)
  N_all <- length(y_all)

  # Build updated Stan data (keep K, S, priors unchanged)
  stan_data_updated <- model$stan_data_train
  stan_data_updated$N <- N_all
  stan_data_updated$X <- X_all
  stan_data_updated$y <- y_all
  stan_data_updated$site_id <- site_all

  # Keep "Use same data for test" convention
  stan_data_updated$N_test <- N_all
  stan_data_updated$X_test <- X_all
  stan_data_updated$site_id_test <- site_all
  stan_data_updated$y_test <- y_all

  # Refit
  mod <- model$compiled_model
  fit_new <- mod$sample(
    data = stan_data_updated,
    seed = seed,
    chains = chains,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    refresh = refresh,
    parallel_chains = min(chains, parallel::detectCores()),
    adapt_delta = adapt_delta,
    max_treedepth = max_treedepth
  )

  # Update bundle
  model_updated <- model
  model_updated$fit <- fit_new
  model_updated$stan_data_train <- stan_data_updated

  if (is.null(model_updated$version)) model_updated$version <- 1L
  model_updated$version <- model_updated$version + 1L
  model_updated$updated_at <- format(Sys.time(), tz = "UTC")

  return(model_updated)
}


#' -------------------------  Update a fitted HBR model with new healthy control data
#'
#' Periodic posterior refresh by refitting the same Stan model on (old training data + new healthy controls)
#' from previously seen sites, using the SAME preprocessing parameters and design matrix definition.
#'
#' @param model A fitted model object returned by `fit_hbr_model()`.
#' @param df_new_hc A data.frame with new healthy control data. Must include columns `age`, `site`, and the outcome column specified in `model$y_col`.
#' @param seed Random seed for sampling.
#' @param chains Number of chains for sampling.
#' @param iter_warmup Number of warmup iterations.
#' @param iter_sampling Number of sampling iterations.
#' @param adapt_delta Adapt delta parameter for Stan.
#' @param max_treedepth Maximum tree depth for Stan.
#' @param refresh Refresh rate for Stan sampling output.
#'
#' @return An updated model object with refitted posterior.
update_hbr_model <- function(
  model,
  df_new_hc,
  seed = 123,
  chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.95,
  max_treedepth = 12,
  refresh = 200
) {
  # Validate required columns
  required_cols <- c("age", "site", model$y_col)
  miss <- setdiff(required_cols, names(df_new_hc))
  if (length(miss) > 0) stop("Missing required columns in df_new_hc: ", paste(miss, collapse = ", "))
  
  # Validate outcome column numeric and no NA
  y_col <- model$y_col
  y_vals <- df_new_hc[[y_col]]
  if (!is.numeric(y_vals)) stop("The outcome column in df_new_hc must be numeric. y_col='", y_col, "'.")
  if (anyNA(y_vals)) stop("The outcome column in df_new_hc contains NA values. Impute or filter before updating. y_col='", y_col, "'.")
  
  # Validate all sites known
  site_chr <- as.character(df_new_hc$site)
  unknown_sites <- setdiff(unique(site_chr), names(model$site_map))
  if (length(unknown_sites) > 0) {
    stop("Unknown site values in df_new_hc: ", paste(unknown_sites, collapse = ", "))
  }
  
  # Validate model engine and components
  if (!identical(model$engine, "cmdstanr")) {
    stop("Only models with engine 'cmdstanr' can be updated.")
  }
  if (is.null(model$compiled_model) || is.null(model$fit)) {
    stop("Model object must contain compiled_model and fit elements to update.")
  }
  
  # Preprocess df_new_hc using stored parameters
  df_upd <- df_new_hc
  df_upd$age_z <- (df_upd$age - model$age_mean) / model$age_sd
  df_upd$y_raw <- df_upd[[y_col]]
  df_upd$y_std <- (df_upd$y_raw - model$y_mean) / model$y_sd
  df_upd$site_id <- unname(model$site_map[site_chr])
  
  # Build design matrix for new data
  X_new <- stats::model.matrix(model$X_formula, df_upd)
  
  # Check design matrix columns match training (same order and names)
  if (ncol(X_new) != model$K) {
    stop(sprintf("Design matrix column count mismatch: expected %d, got %d.", model$K, ncol(X_new)))
  }
  if (!identical(colnames(X_new), model$X_colnames)) {
    stop(sprintf(
      "Design matrix column names mismatch.\nExpected: %s\nGot: %s",
      paste(model$X_colnames, collapse = ", "),
      paste(colnames(X_new), collapse = ", ")
    ))
  }
  
  # Append new data to old training data
  old_X <- model$stan_data_train$X
  old_y <- model$stan_data_train$y
  old_site <- model$stan_data_train$site_id
  
  new_X <- X_new
  new_y <- df_upd$y_std
  new_site <- df_upd$site_id
  
  X_all <- rbind(old_X, new_X)
  y_all <- c(old_y, new_y)
  site_all <- c(old_site, new_site)
  N_all <- length(y_all)
  
  # Construct updated stan data
  stan_data_updated <- model$stan_data_train
  stan_data_updated$N <- N_all
  stan_data_updated$X <- X_all
  stan_data_updated$y <- y_all
  stan_data_updated$site_id <- site_all
  
  stan_data_updated$N_test <- N_all
  stan_data_updated$X_test <- X_all
  stan_data_updated$site_id_test <- site_all
  stan_data_updated$y_test <- y_all
  
  # Keep K, S, prior fields unchanged (already in stan_data_train)
  
  # Refit model using compiled_model
  mod <- model$compiled_model
  
  fit_new <- mod$sample(
    data = stan_data_updated,
    seed = seed,
    chains = chains,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    refresh = refresh,
    parallel_chains = min(chains, parallel::detectCores()),
    adapt_delta = adapt_delta,
    max_treedepth = max_treedepth
  )
  
  # Build updated model object
  model_updated <- model
  model_updated$fit <- fit_new
  model_updated$stan_data_train <- stan_data_updated
  
  if (is.null(model_updated$version)) model_updated$version <- 1L
  model_updated$version <- model_updated$version + 1L
  model_updated$updated_at <- format(Sys.time(), tz="UTC")
  
  return(model_updated)
}
