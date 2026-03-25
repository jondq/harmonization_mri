//
// This Stan program defines a HBR - chatGPT versión
// 
// 
//
//
// @jeduque 10-07-2024

// The input data is a vector 'y' of length 'N'.
data {
  int<lower=1> N;                // Observaciones de entrenamiento
  int<lower=1> K;                // Covariables
  int<lower=1> S;                // Número de sitios
  matrix[N, K] X;                // Diseño entrenamiento
  vector[N] y;                   // Respuesta entrenamiento
  int<lower=1, upper=S> site_id[N]; // Sitio por observación entrenamiento

  // Datos de test
  int<lower=1> N_test;
  matrix[N_test, K] X_test;
  int<lower=1, upper=S> site_id_test[N_test];
  vector[N_test] y_test; // Si no tienes, puedes comentar esta línea
}

parameters {
  vector[K] mu_beta_mu;             // Media global de los coeficientes de la media
  vector[K] mu_beta_sigma;          // Media global de los coeficientes de la varianza

  vector<lower=0>[K] sigma_beta_mu;     // Desviaciones globales de los coeficientes de la media
  vector<lower=0>[K] sigma_beta_sigma;  // Desviaciones globales de los coeficientes de la varianza

  matrix[S, K] beta_mu_raw;         // Coeficientes por sitio para la media (sin escalar)
  matrix[S, K] beta_sigma_raw;      // Coeficientes por sitio para la varianza (sin escalar)
}



transformed parameters {
  matrix[S, K] beta_mu;
  matrix[S, K] beta_sigma;
  
  // Reconstrucción de los coeficientes reales beta_{site} a partir de sus versiones no centradas
  // beta_raw, usando las medias y desviaciones globales
  
  for (s in 1:S) {
    for (k in 1:K) {
      beta_mu[s, k] = mu_beta_mu[k] + sigma_beta_mu[k] * beta_mu_raw[s, k];
      beta_sigma[s, k] = mu_beta_sigma[k] + sigma_beta_sigma[k] * beta_sigma_raw[s, k];
    }
  }
}


// The model to be estimated. We model the output
model {
  // Priors hiperglobales
  mu_beta_mu ~ normal(0, 1000);
  mu_beta_sigma ~ normal(0, 1000);

  sigma_beta_mu ~ lognormal(0, 2.5);
  sigma_beta_sigma ~ lognormal(0, 2.5);

  // Priors no centrados
  to_vector(beta_mu_raw) ~ normal(0, 1);
  to_vector(beta_sigma_raw) ~ normal(0, 1);

  // Likelihood
  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu[site_id[i]]);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma[site_id[i]])); // softplus
    y[i] ~ normal(mu, sigma);
  }
}

generated quantities {
  vector[N_test] y_hat_test;
  vector[N_test] z_test;
  vector[N] log_lik;

  for (i in 1:N_test) {
    real mu_test = dot_product(X_test[i], beta_mu[site_id_test[i]]);
    real sigma_test = log1p_exp(dot_product(X_test[i], beta_sigma[site_id_test[i]]));
    y_hat_test[i] = mu_test;
    z_test[i] = (y_test[i] - mu_test) / sigma_test;
  }

  for (i in 1:N) {
    real mu = dot_product(X[i], beta_mu[site_id[i]]);
    real sigma = log1p_exp(dot_product(X[i], beta_sigma[site_id[i]]));
    log_lik[i] = normal_lpdf(y[i] | mu, sigma);
  }
}

