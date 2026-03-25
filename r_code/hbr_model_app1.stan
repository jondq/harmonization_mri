
data {
  int<lower=1> N;                   // N total de obervaciones
  int<lower=1> K;                   // N de covariables (incluyendo intercepto, edad, sexo)
  int<lower=1> M;                   // N de sitios (batches)
  array[N] int<lower=1, upper=M> site_id; // ID del sitio para cada participante (1 a M)
  matrix[N, K] X;                  // Matriz de covariables [1, edad_escalada, sexo]
  vector[N] y;                     // Medidas de neuroimagen - features
}

parameters {
  // 3th level a prioris
  // Hiperparámetros globales (media de los parámetros específicos del sitio) 
  vector[K] mu_beta_mu_global;            // Media de los coeficientes de regresión (para f_mu)
  real mu_log_sigma_noise_global;         // Media de log(sigma_noise) (para f_sigma)
  
  // Hiperparámetros globales (desviación estándar de los parámetros específicos del sitio, parametrización no centrada para sus logs)
  vector[K] log_sigma_beta_mu_global_raw; // Raw para log(desviación estándar de coeficientes de f_mu)
  real log_sigma_noise_global_raw; // Raw para log(desviación estándar de log(sigma_noise) de f_sigma)
  
  // 1th level
  // Parámetros específicos del sitio (parametrización no centrada para eficiencia)
  array[M] vector[K] beta_mu_site_raw;    // Coeficientes de regresión 'raw' para f_mu por sitio
  array[M] real sigma_noise_site_raw;     // Desviación estándar 'raw' para el ruido por sitio (homoscedástico)
}

transformed parameters {
  // 2th level
  // Desviaciones estándar de los hiperparámetros (re-centradas/escaladas)
  //Normal(0, 2.5) para el log de las desviaciones estándar de los hiperparámetros.
  vector<lower=0>[K] sigma_beta_mu_global;   // Desviación estándar de los coeficientes de regresión (para f_mu)
  real<lower=0> sigma_log_sigma_noise_global; // Desviación estándar de log(sigma_noise) (para f_sigma)

  for (k in 1:K) {
    sigma_beta_mu_global[k] = exp(log_sigma_beta_mu_global_raw[k] * 2.5); 
  }
  sigma_log_sigma_noise_global = exp(log_sigma_noise_global_raw * 2.5);

  // Parámetros específicos del sitio (re-centrados/escalados)
  array[M] vector[K] beta_mu_site;         // Coeficientes de regresión para la media (f_mu) por sitio
  array[M] real<lower=0> sigma_noise_site; // Desviación estándar para el ruido por sitio (f_sigma)

  for (m in 1:M) {
    // Parámetros específicos de beta_mu_site extraídos de la media global y la desviación estándar global
    beta_mu_site[m] = mu_beta_mu_global + sigma_beta_mu_global .* beta_mu_site_raw[m]; 
    
    // Parámetros específicos de log_sigma_noise extraídos de la media global y la desviación estándar global
    // Luego convertidos a sigma_noise usando exp() para asegurar positividad, coherente con la distribución log-normal.
    sigma_noise_site[m] = exp(mu_log_sigma_noise_global + sigma_log_sigma_noise_global * sigma_noise_site_raw[m]);
  }
}

model {
  // Hiperparámetros 3th nivel
  // Hiperpriores para los parámetros de la media (mu_beta_mu_global y mu_log_sigma_noise_global)
  mu_beta_mu_global ~ normal(0, 1000);      
  mu_log_sigma_noise_global ~ normal(0, 1000); 

  // Hiperpriores para los parámetros 'raw' de la desviación estándar global (parametrización no centrada)
  // Normal(0, 2.5) para el log de las desviaciones estándar de los hiperparámetros.
  // Aquí los 'raw' se multiplican por 2.5 en transformed parameters, así que el prior es Normal(0, 1).
  log_sigma_beta_mu_global_raw ~ normal(0, 1); 
  log_sigma_noise_global_raw ~ normal(0, 1);

  // Priores para los parámetros específicos del sitio (parametrización no centrada estándar)
  for (m in 1:M) {
    beta_mu_site_raw[m] ~ normal(0, 1);    
    sigma_noise_site_raw[m] ~ normal(0, 1); 
  }

  // Modelo de verosimilitud (likelihood) 
  for (n in 1:N) {
    // La media predicha para cada participante se basa en las covariables del participante
    // y los coeficientes de regresión específicos de su sitio.
    real mu_predicted = dot_product(X[n], beta_mu_site[site_id[n]]);
    // Cada observación se modela con la media y la desviación estándar específicas de su sitio.
    y[n] ~ normal(mu_predicted, sigma_noise_site[site_id[n]]);
  }
}

generated quantities {
  // Cálculo de Z-scores para cuantificar las desviaciones individuales
  vector[N] z_scores;
  for (n in 1:N) {
    real mu_predicted = dot_product(X[n], beta_mu_site[site_id[n]]);
    z_scores[n] = (y[n] - mu_predicted) / sigma_noise_site[site_id[n]];
  }
}

