# Dpendencies
# "rstan", "posterior"

library(rstan)
library(readr)
library(dplyr)
library(posterior) # as_draws_df y summarize_draws

setwd('/Users/jonedugr/Library/CloudStorage/OneDrive-SegurosSuramericana,S.A/projects/harmonizing_neuroimaging/r_code')

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores()) # Utiliza todos los núcleos disponibles para cadenas paralelas

# 1. Cargar los datos desde el archivo CSV
file_path <- '../data/01-colombian-fcon1000-07072025.csv'
df <- read_csv(file_path)

message("Dimensiones de los datos: ", nrow(df), " filas, ", ncol(df), " columnas.")
print(head(df))


# 2. Preprocesar los datos para Stan

# Medida cerebral a modelar (y)
y <- df$brain2icv

# Covariables de interés (X)
# Las covariables son 'age' y 'sex'. Necesitamos un intercepto y codificar 'sex' numéricamente.

# Escalar 'age' (edad) para mejorar la convergencia del muestreador de Stan. (media 0, desviación estándar 1)
age_scaled <- as.vector(scale(df$age)) # 'scale' devuelve una matriz, as.vector la convierte en un vector

# 'sex' ya está codificado (0: Femenino, 1: Masculino)

# Crear la matriz de diseño X.
# Las columnas serán: [Intercepto (columna de unos), age_escalada, sex_numerico].
X <- as.matrix(cbind(1, age_scaled, df$sex))

# Identificador de sitio (site_id) - Encoding
df$site_factor <- as.factor(df$site)
site_id <- as.integer(df$site_factor)

# Getting the N for Stan model
N <- nrow(df)                 # Número total de participantes
K <- ncol(X)                  # Número de covariables (incluido el intercepto)
M <- nlevels(df$site_factor)  # Número único de sitios

# Stan data in the correct fomat
stan_data <- list(
  N = N,
  K = K,
  M = M,
  site_id = site_id,
  X = X,
  y = y
)

message("\nDatos preparados para Stan:")
message("N (participantes): ", stan_data$N)
message("K (covariables): ", stan_data$K)
message("M (sitios): ", stan_data$M)
message("Primeros site_id: ", head(stan_data$site_id))
message("Primeras filas de X:\n", paste(capture.output(head(stan_data$X)), collapse = "\n"))
message("Primeros valores de y: ", head(stan_data$y))


# 3. Compilar y ejecutar el modelo Stan
stan_file <- "hbr_model_app1.stan" 

fit <- stan(
  file = stan_file, 
  data = stan_data,   
  chains = 4,         # Número de cadenas MCMC a correr
  iter = 2000,        # Número total de iteraciones por cadena (incluye warmup)
  warmup = 1000,      # Número de iteraciones para warmup (descartadas)
  thin = 1,           # Factor de adelgazamiento (cada cuántas muestras guardar). 1 = guardar todas.
  seed = 123,         # Semilla para reproducibilidad
  control = list(adapt_delta = 0.95) 
)


# 4. Analizar y extraer los resultados

message("\nResumen de los parámetros globales y z-scores:")
# Parámetros a mostrar:
# mu_beta_mu_global: Medias de los coeficientes de regresión a nivel global (intercepto, edad, sexo)
# mu_log_sigma_noise_global: Media global de los logaritmos de las desviaciones estándar de ruido por sitio
# sigma_beta_mu_global: Desviaciones estándar globales de los coeficientes de regresión (variabilidad entre sitios)
# sigma_log_sigma_noise_global: Desviación estándar global de los logaritmos de las desviaciones estándar de ruido (variabilidad entre sitios)
# z_scores: Las puntuaciones Z calculadas por el modelo para cada participante
print(fit, pars = c("mu_beta_mu_global", "mu_log_sigma_noise_global", 
                    "sigma_beta_mu_global", "sigma_log_sigma_noise_global"), 
      probs = c(0.025, 0.5, 0.975)) # Mostrar media, mediana y 95% de intervalo de credibilidad

# Visualización de las distribuciones posteriores para los parámetros globales
# Esto ayuda a evaluar la convergencia y las estimaciones.
message("\nGenerando gráficos de diagnóstico y densidad para parámetros globales...")
plot(fit, pars = c("mu_beta_mu_global", "mu_log_sigma_noise_global"))
# Para gráficos más avanzados, puedes usar `bayesplot` o `tidybayes`

# Extraer las muestras de los z-scores calculados
# Estas son las desviaciones individuales de la norma, ajustadas por los efectos de sitio.
posterior_z_scores <- rstan::extract(fit, pars = "z_scores")$z_scores
message("\nDimensiones de las muestras de z-scores: ", dim(posterior_z_scores)[17], " muestras por ", dim(posterior_z_scores)[18], " participantes.")

# Calcular la media posterior de los z-scores para cada observación
mean_z_scores <- apply(posterior_z_scores, 2, mean)
message("Primeras 10 medias de los z-scores: ", head(mean_z_scores, 10))

