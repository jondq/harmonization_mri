//
// This Stan program defines a HBR - homoscedastic version (site-specific mean and constant residual scale per site)
// Includes train + test prediction (yhat_test) and z-scores (z_test), plus log_lik for PSIS-LOO.
//
// Prior on site-level residual scale parameters sigma[j] is selectable via data:
//   prior_sigma_dist = 1  -> Half-Normal(0, prior_scale)        [default/baseline; strong regularization]
//   prior_sigma_dist = 2  -> LogNormal(prior_loc, prior_scale)  [right-skewed; allows noisier sites]
//   prior_sigma_dist = 3  -> Half-Student-t(prior_df, 0, prior_scale) [robust heavy tail; balanced]
//
// Recommended use:
//   - Half-Normal for stable baseline and well-calibrated z-scores
//   - Half-t for robustness to genuinely noisy/small sites
//   - LogNormal to stress-test sensitivity to long-tailed scale priors
//
// Notes:
// - sigma[j] is declared with <lower=0>, so Normal / Student-t become Half distributions via truncation.
// - Hyperpriors for (beta_mu, beta_0mu, sigma_mu, sigma_0mu) are kept as in the baseline model.
//
// @jeduque 10-01-2026

// Definitions used throughout the project (for downstream evaluation):
//   mu_hat[i]    := E[y_i | X_i, site_i, posterior]  (conditional mean)
//   sigma_hat[i] := SD[y_i | X_i, site_i, posterior] (site-specific residual scale; homoscedastic per site)
// In this file we expose these as generated quantities:
//   mu_hat_test (and yhat_test as backward-compatible alias) and sigma_hat_test
//

data {
  // Training data
  int<lower=1> N;                   // number of training observations
  int<lower=1> K;                   // number of covariates
  int<lower=1> J;                   // number of sites
  array[N] int<lower=1, upper=J> site;    // site ID for training data.  *** rstan: int<lower=1, upper=J> site[N];
  matrix[N, K] X;                   // design matrix for training data
  vector[N] y;                      // training outcomes

  // Test data
  int<lower=1> N_test;
  array[N_test] int<lower=1, upper=J> site_test; // site ID for test data. *** rstan int<lower=1, upper=J> site_test[N_test]; 
  matrix[N_test, K] X_test;                // design matrix for test data
  vector[N_test] y_test;                   // test outcomes (observed)

  // Prior selection for site-level residual scales sigma[j]
  // 1 = Half-Normal(0, prior_scale)  (requires sigma declared <lower=0>)
  // 2 = LogNormal(prior_loc, prior_scale)
  // 3 = Half-Student-t(prior_df, 0, prior_scale) (requires sigma declared <lower=0>)
  int<lower=1, upper=3> prior_sigma_dist;
  real prior_loc;                 // location for LogNormal (ignored otherwise)
  real<lower=0> prior_scale;      // scale parameter for all options
  real<lower=1> prior_df;         // degrees of freedom for Half-t (ignored otherwise)
}

parameters {
  // Global hyperparameters
  real<lower=0> sigma_mu;
  real<lower=0> sigma_0mu;
  vector[K] beta_mu;
  real beta_0mu;

  // Site-level parameters
  matrix[J, K] beta;
  vector[J] beta_0;
  vector<lower=0>[J] sigma;
}

model {
  // Priors on global hyperparameters
  beta_mu ~ normal(0, 1);
  beta_0mu ~ normal(0, 1);
  // Weakly informative Half-Normal priors on between-site variability
  // Assumes outcomes and covariates are standardized
  sigma_mu ~ normal(0, 1);
  sigma_0mu ~ normal(0, 1);

  // Site-level priors
  for (j in 1:J) {
    beta[j] ~ normal(beta_mu, sigma_mu);
    beta_0[j] ~ normal(beta_0mu, sigma_0mu);
    // Prior for site-level residual scale sigma[j] (selectable)
    if (prior_sigma_dist == 1) {
      // Half-Normal via truncation from <lower=0>
      sigma[j] ~ normal(0, prior_scale);
    } else if (prior_sigma_dist == 2) {
      // LogNormal on sigma (positive, right-skewed)
      sigma[j] ~ lognormal(prior_loc, prior_scale);
    } else if (prior_sigma_dist == 3) {
      // Half-Student-t via truncation from <lower=0>
      sigma[j] ~ student_t(prior_df, 0, prior_scale);
    }
  }

  // Likelihood for training data
  for (i in 1:N) {
    y[i] ~ normal(beta_0[site[i]] + X[i] * beta[site[i]]', sigma[site[i]]);
  }
}

generated quantities {
  vector[N] log_lik;                 // pointwise log-likelihood for PSIS-LOO
  vector[N_test] mu_hat_test;        // conditional mean for each test observation
  vector[N_test] sigma_hat_test;     // conditional residual SD for each test observation
  vector[N_test] yhat_test;          // alias of mu_hat_test (backward compatibility)
  vector[N_test] z_test;             // standardized residuals

  for (i in 1:N) {
    log_lik[i] = normal_lpdf(y[i] | beta_0[site[i]] + X[i] * beta[site[i]]', sigma[site[i]]);
  }

  for (i in 1:N_test) {
    real mu_pred = beta_0[site_test[i]] + X_test[i] * beta[site_test[i]]';
    mu_hat_test[i] = mu_pred;
    sigma_hat_test[i] = sigma[site_test[i]];
    yhat_test[i] = mu_pred;  // backward-compatible alias
    z_test[i] = (y_test[i] - mu_pred) / sigma_hat_test[i];
  }
}

