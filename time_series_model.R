
# -------------------------
# Required packages
# -------------------------
packages <- c("quantmod", "forecast", "tseries", "ggplot2", "dplyr", "gridExtra", "scales")
new.packages <- packages[!(packages %in% installed.packages()[,"Package"])]
if(length(new.packages)) install.packages(new.packages)

library(quantmod)
library(forecast)
library(tseries)
library(ggplot2)
library(dplyr)
library(gridExtra)
library(scales)

# -------------------------
# Parameters
# -------------------------
start_date <- as.Date('2012-01-01')
end_date   <- as.Date('2025-10-31')
ticker     <- 'ICICIBANK.NS'
seasonal_period <- 12

# -------------------------
# Download data (Yahoo) and resample monthly (last day)
# -------------------------
raw_xts <- tryCatch(
  getSymbols(ticker, src = 'yahoo', from = start_date, to = end_date, auto.assign = FALSE),
  error = function(e) stop('Error downloading data: ', e$message)
)

# to.monthly returns an OHLC object where the index is the last trading day of the month
monthly_ohlc <- to.monthly(raw_xts, indexAt = 'lastof', name = ticker)
close_monthly <- Cl(monthly_ohlc)

# Convert to data.frame for ggplot convenience
data_df <- data.frame(Date = index(close_monthly), Close = as.numeric(close_monthly))
rownames(data_df) <- NULL

cat('Head of monthly data:\n')
print(head(data_df))
cat('\nSummary:\n')
print(summary(data_df$Close))

# -------------------------
# Plot monthly close
# -------------------------
p1 <- ggplot(data_df, aes(x = Date, y = Close)) +
  geom_line() +
  labs(title = 'ICICI Bank Monthly Close Prices', x = 'Date', y = 'Price') +
  theme_minimal()
print(p1)

# -------------------------
# Moving averages 3, 6, 12  (same as working version)
# -------------------------
data_df <- data_df %>%
  arrange(Date) %>%
  mutate(
    MA_3  = zoo::rollmean(Close, 3, fill = NA),
    MA_6  = zoo::rollmean(Close, 6, fill = NA),
    MA_12 = zoo::rollmean(Close, 12, fill = NA)
  )

p2 <- ggplot(data_df, aes(x = Date)) +
  geom_line(aes(y = Close, color = "Close")) +
  geom_line(aes(y = MA_3,  color = "3-Month MA")) +
  geom_line(aes(y = MA_6,  color = "6-Month MA")) +
  geom_line(aes(y = MA_12, color = "12-Month MA")) +
  labs(
    title = "ICICI Bank Closing Price with Moving Averages",
    x = "Date",
    y = "Price",
    color = ""
  ) +
  theme_minimal()

print(p2)


# -------------------------
# ADF Test on original series
# -------------------------
# Convert to numeric series without NA
close_ts <- ts(data_df$Close, frequency = seasonal_period, start = c(as.numeric(format(min(data_df$Date), '%Y')), as.numeric(format(min(data_df$Date), '%m'))))

cat('\nADF test on original Close series:\n')
adf_orig <- adf.test(na.omit(data_df$Close))
print(adf_orig)
if(adf_orig$p.value <= 0.05) cat('Series is Stationary\n') else cat('Series is Non-Stationary\n')

# First differencing
close_diff <- diff(na.omit(data_df$Close))
cat('\nADF test on first-differenced Close series:\n')
adf_diff <- adf.test(close_diff)
print(adf_diff)
if(adf_diff$p.value <= 0.05) cat('Differenced series is Stationary\n') else cat('Differenced series is Non-Stationary\n')

# -------------------------
# Seasonal decomposition (multiplicative)
# -------------------------
# decompose requires a ts object with frequency set
close_ts_full <- ts(na.omit(data_df$Close), frequency = seasonal_period, start = c(as.numeric(format(min(data_df$Date), '%Y')), as.numeric(format(min(data_df$Date), '%m'))))

decomp_mult <- tryCatch(decompose(close_ts_full, type = 'multiplicative'), error = function(e) NULL)
if(!is.null(decomp_mult)){
  plot(decomp_mult)
} else {
  cat('Multiplicative decomposition failed (maybe zeros in series).\n')
}

# -------------------------
# ACF / PACF plots for original and differenced
# -------------------------
par(mfrow = c(2,2))
acf(na.omit(data_df$Close), main = 'ACF - Close (original)', lag.max = 20)
pacf(na.omit(data_df$Close), main = 'PACF - Close (original)', lag.max = 20)
acf(close_diff, main = 'ACF - Close (1st diff)', lag.max = 20)
pacf(close_diff, main = 'PACF - Close (1st diff)', lag.max = 20)
par(mfrow = c(1,1))

# -------------------------
# Train-test split 80/20
# -------------------------
n <- nrow(data_df)
train_size <- floor(0.8 * n)
train_df <- data_df[1:train_size, ]
test_df  <- data_df[(train_size + 1):n, ]

train_ts <- ts(train_df$Close, frequency = seasonal_period, start = c(as.numeric(format(min(train_df$Date), '%Y')), as.numeric(format(min(train_df$Date), '%m'))))

# -------------------------
# SARIMA grid search (same grid as Python)
# p in 0:2, d in 0:1, q in 0:2
# P in 0:2, D in 0:1, Q in 0:2, seasonal = 12
# -------------------------
best_aic <- Inf
best_order <- NULL
best_seasonal <- NULL
best_model <- NULL

cat('\nStarting SARIMA grid search (this can take a while)...\n')
for(p in 0:2){
  for(d in 0:1){
    for(q in 0:2){
      for(P in 0:2){
        for(D in 0:1){
          for(Q in 0:2){
            # try fitting
            try({
              fit <- Arima(train_ts, order = c(p,d,q), seasonal = list(order = c(P,D,Q), period = seasonal_period), include.mean = TRUE, method = 'ML')
              fit_aic <- AIC(fit)
              if(!is.na(fit_aic) && fit_aic < best_aic){
                best_aic <- fit_aic
                best_order <- c(p,d,q)
                best_seasonal <- c(P,D,Q,seasonal_period)
                best_model <- fit
                cat(sprintf('New best - order=(%d,%d,%d) seasonal=(%d,%d,%d,%d) AIC=%.2f\n', p,d,q,P,D,Q,seasonal_period, best_aic))
              }
            }, silent = TRUE)
          }
        }
      }
    }
  }
}

cat('\nBest SARIMA Order:', paste(best_order, collapse = ','), '\n')
cat('Best Seasonal Order:', paste(best_seasonal, collapse = ','), '\n')
cat('Best AIC:', best_aic, '\n')

if(is.null(best_model)) stop('No SARIMA model was successfully fitted.')

# Forecast using best_model for the length of test set
h <- nrow(test_df)
sarima_fc <- forecast(best_model, h = h)

# Prepare plotting data
sarima_fc_df <- data.frame(Date = test_df$Date,
                           Observed = test_df$Close,
                           Forecast = as.numeric(sarima_fc$mean))

p3 <- ggplot() +
  geom_line(data = train_df, aes(x = Date, y = Close), color = 'black') +
  geom_line(data = test_df, aes(x = Date, y = Close), color = 'blue') +
  geom_line(data = sarima_fc_df, aes(x = Date, y = Forecast), color = 'orange') +
  labs(title = 'ICICI Bank Stock Price Prediction (SARIMA)', x = 'Date', y = 'Price') +
  theme_minimal()
print(p3)

# Compute RMSE & MAE for SARIMA
sarima_rmse <- sqrt(mean((sarima_fc_df$Observed - sarima_fc_df$Forecast)^2, na.rm = TRUE))
sarima_mae  <- mean(abs(sarima_fc_df$Observed - sarima_fc_df$Forecast), na.rm = TRUE)
cat(sprintf('\nSARIMA RMSE: %.4f\n', sarima_rmse))
cat(sprintf('SARIMA MAE: %.4f\n', sarima_mae))

# -------------------------
# Exponential Smoothing (multiplicative Holt-Winters / ets MMM)
# Use ets with model = 'MMM' to mimic multiplicative trend & seasonal
# -------------------------
cat('\nFitting Exponential Smoothing (ETS MMM)...\n')
ets_fit <- tryCatch(ets(train_ts, model = 'MMM'), error = function(e) {
  cat('ETS MMM failed, falling back to multiplicative HoltWinters. Error:', e$message, '\n')
  NULL
})

if(is.null(ets_fit)){
  # Fallback HoltWinters (multiplicative)
  hw_fit <- tryCatch(HoltWinters(train_ts, seasonal = 'multiplicative'), error = function(e) NULL)
  if(is.null(hw_fit)) stop('Both ETS and HoltWinters failed.')
  exp_fc_values <- forecast(hw_fit, h = h)$mean
} else {
  exp_fc_values <- forecast(ets_fit, h = h)$mean
}

exp_fc_df <- data.frame(Date = test_df$Date,
                        Observed = test_df$Close,
                        Forecast = as.numeric(exp_fc_values))

p4 <- ggplot() +
  geom_line(data = train_df, aes(x = Date, y = Close), color = 'black') +
  geom_line(data = test_df, aes(x = Date, y = Close), color = 'blue') +
  geom_line(data = exp_fc_df, aes(x = Date, y = Forecast), color = 'darkgreen') +
  labs(title = 'Exponential Smoothing Forecast', x = 'Date', y = 'Price') +
  theme_minimal()
print(p4)

# Compute RMSE & MAE for Exponential Smoothing
exp_rmse <- sqrt(mean((exp_fc_df$Observed - exp_fc_df$Forecast)^2, na.rm = TRUE))
exp_mae  <- mean(abs(exp_fc_df$Observed - exp_fc_df$Forecast), na.rm = TRUE)
cat(sprintf('\nExponential Smoothing RMSE: %.4f\n', exp_rmse))
cat(sprintf('Exponential Smoothing MAE: %.4f\n', exp_mae))

# -------------------------
# Compare models
# -------------------------
if(sarima_rmse < exp_rmse) cat('\nSARIMA performs better based on RMSE.\n') else cat('\nExponential Smoothing performs better based on RMSE.\n')
if(sarima_mae < exp_mae) cat('SARIMA performs better based on MAE.\n') else cat('Exponential Smoothing performs better based on MAE.\n')

# -------------------------
# Save plots (optional) - uncomment if you want files
# ggsave('icici_monthly_close.png', p1, width = 12, height = 6)
# ggsave('icici_moving_averages.png', p2, width = 12, height = 6)
# ggsave('icici_sarima_forecast.png', p3, width = 12, height = 6)
# ggsave('icici_exp_smoothing.png', p4, width = 12, height = 6)

cat('\nScript finished.\n')

