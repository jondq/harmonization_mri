//
// This Stan program defines a simple model, with a
// vector of values 'y' modeled as normally distributed
// with mean 'mu' and standard deviation 'sigma'.
//
// Learn more about model development with Stan at:
//
//    http://mc-stan.org/users/interfaces/rstan.html
//    https://github.com/stan-dev/rstan/wiki/RStan-Getting-Started
//

data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;

  int<lower=1> N_test;
  matrix[N_test, K] X_test;
  vector[N_test] y_test;
}

parameters {
  vector[K] beta_mu;
  vector[K] beta_sigma;
}

model {
  beta_mu ~ normal(0, 100);
  beta_sigma ~ normal(0, 100);

  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu);
    //real sigma = log1p_exp(dot_product(X[i], beta_sigma));  // softplus
    real sigma = exp(dot_product(X[i], beta_sigma)); 
    y[i] ~ normal(mu, sigma);
  }
}

generated quantities {
  vector[N_test] y_hat_test;
  vector[N_test] z_test;
  vector[N] log_lik;

  for (i in 1:N_test) {
    real mu_test = dot_product(X_test[i], beta_mu);
    real sigma_test = log1p_exp(dot_product(X_test[i], beta_sigma));
    y_hat_test[i] = mu_test;
    z_test[i] = (y_test[i] - mu_test) / sigma_test;
  }
  for (i in 1:N){
    real mu = dot_product(X[i], beta_mu);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma));
    log_lik[i] = normal_lpdf(y[i] | mu, sigma);
  }
  
  
}

