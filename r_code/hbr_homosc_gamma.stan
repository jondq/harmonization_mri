//
// HBR (Hierarchical Bayesian Regression) - Homoscedastic version
// Gamma prior on precision (inverse variance) for site-level residual noise.
//
// In this model, residual variability is assumed constant per site (homoscedastic),
// but varies across sites. Instead of placing a Gamma prior directly on sigma[j],
// we place a Gamma prior on the precision:
//
//   tau[j] ~ Gamma(a_tau, b_tau)
//   sigma[j] = 1 / sqrt(tau[j])
//
// Hyperparameters controlling between-site variability in regression coefficients
// (sigma_mu, sigma_0mu) are fixed and weakly informative (Half-Normal),
// to ensure fair comparison with heteroscedastic HBR variants.
//
// @jeduque 10-01-2026
//
// Definitions used throughout the project (for downstream evaluation):
//   mu_hat[i]    := E[y_i | X_i, site_i, posterior]  (conditional mean)
//   sigma_hat[i] := SD[y_i | X_i, site_i, posterior] (site-specific residual scale; homoscedastic per site)
// In this file we expose these as generated quantities:
//   mu_hat_test (and yhat_test as backward-compatible alias) and sigma_hat_test.
//

data {
  // Training data
  int<lower=1> N;                   // number of training observations
  int<lower=1> K;                   // number of covariates
  int<lower=1> J;                   // number of sites
  int<lower=1, upper=J> site[N];    // site ID for training data
  matrix[N, K] X;                   // design matrix for training data
  vector[N] y;                      // training outcomes

  // Test data
  int<lower=1> N_test;
  int<lower=1, upper=J> site_test[N_test];  // site ID for test data
  matrix[N_test, K] X_test;                // design matrix for test data
  vector[N_test] y_test;                   // test outcomes (observed)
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
  vector<lower=0>[J] tau;   // site-level precision (1 / variance)
}

transformed parameters {
  vector<lower=0>[J] sigma;
  for (j in 1:J) {
    sigma[j] = inv_sqrt(tau[j]);
  }
}

model {
  // Priors on global hyperparameters
  beta_mu ~ normal(0, 1);
  beta_0mu ~ normal(0, 1);
  // Weakly informative Half-Normal priors on between-site variability (assumes standardized y and X)
  sigma_mu ~ normal(0, 1);
  sigma_0mu ~ normal(0, 1);

  // Site-level priors
  for (j in 1:J) {
    beta[j] ~ normal(beta_mu, sigma_mu);
    beta_0[j] ~ normal(beta_0mu, sigma_0mu);
    // Gamma prior on site-level precision
    tau[j] ~ gamma(0.01, 0.01);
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

