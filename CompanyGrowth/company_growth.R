library(tidyverse)
library(forecast)
library(prophet)
library(patchwork)

company <- vroom::vroom("CompanyGrowth.csv") %>%
  mutate(Date = lubridate::make_date(Year, Qrtr * 3 - 2, 1))

train <- company %>% filter(Year <= 2024)

p1 <- ggplot(train, aes(x = Date, y = PctGrowth)) +
  geom_point()
p1

forecast::ggAcf(train$PctGrowth, lag.max = 24)

# Linear regression
linear_model <- lm(
  PctGrowth ~ Income + Production + Savings + Unemployment,
  data = train
)
summary(linear_model)
fit_vals <- fitted.values(linear_model)

# Prophet
prophet_df <- train %>%
  rename(ds = Date, y = PctGrowth) %>%
  select(ds, y, Income, Production, Savings, Unemployment)

prophet_model <- prophet(
  yearly.seasonality = 1,
  weekly.seasonality = FALSE,
  daily.seasonality = FALSE
)
prophet_model <- add_regressor(prophet_model, "Income")
prophet_model <- add_regressor(prophet_model, "Production")
prophet_model <- add_regressor(prophet_model, "Savings")
prophet_model <- add_regressor(prophet_model, "Unemployment")
prophet_model <- fit.prophet(prophet_model, prophet_df, seed = 469)
yhat <- predict(prophet_model, prophet_df)$yhat

# ARIMA
XnoInt <- model.matrix(
  ~ Income + Production + Savings + Unemployment,
  data = train
)[, -1]

ts_data <- ts(train$PctGrowth, start = c(1976, 1), frequency = 4)
arima_model <- auto.arima(y = ts_data, xreg = XnoInt)
summary(arima_model)
arima_fit <- as.numeric(fitted.values(arima_model))

p2 <- ggplot(train, aes(x = Date)) +
  geom_point(aes(y = PctGrowth, color = "Actual")) +
  geom_point(aes(y = fit_vals, color = "Linear")) +
  geom_point(aes(y = yhat, color = "Prophet")) +
  geom_point(aes(y = arima_fit, color = "ARIMA")) +
  scale_color_manual(
    values = c(
      Actual = "black",
      Linear = "blue",
      Prophet = "green",
      ARIMA = "red"
    )
  )
p2

# Forecast the unknown 2025 predictors using data through 2024.
income_forecast <- forecast(auto.arima(ts(train$Income, frequency = 4)), h = 4)
production_forecast <- forecast(
  auto.arima(ts(train$Production, frequency = 4)),
  h = 4
)
savings_forecast <- forecast(
  auto.arima(ts(train$Savings, frequency = 4)),
  h = 4
)
unemployment_forecast <- forecast(
  auto.arima(ts(train$Unemployment, frequency = 4)),
  h = 4
)

future <- tibble(
  Date = make_date(2025, c(1, 4, 7, 10), 1),
  Income = as.numeric(income_forecast$mean),
  Production = as.numeric(production_forecast$mean),
  Savings = as.numeric(savings_forecast$mean),
  Unemployment = as.numeric(unemployment_forecast$mean)
)
future

linear_forecast <- predict(linear_model, newdata = future)

prophet_future <- future %>% rename(ds = Date)
prophet_forecast <- predict(prophet_model, prophet_future)

future_X <- model.matrix(
  ~ Income + Production + Savings + Unemployment,
  data = future
)[, -1]
arima_forecast <- forecast(arima_model, xreg = future_X)

predictions <- tibble(
  Date = future$Date,
  Linear = as.numeric(linear_forecast),
  Prophet = prophet_forecast$yhat,
  ARIMA = as.numeric(arima_forecast$mean)
) %>%
  left_join(company %>% select(Date, Actual = PctGrowth), by = "Date")
predictions

forecast_data <- predictions %>%
  pivot_longer(
    c(Linear, Prophet, ARIMA),
    names_to = "Model",
    values_to = "Prediction"
  )

p3 <- ggplot(train %>% filter(Year >= 2022), aes(x = Date, y = PctGrowth)) +
  geom_point() +
  geom_line(data = forecast_data, aes(y = Prediction, color = Model)) +
  geom_point(data = forecast_data, aes(y = Prediction, color = Model)) +
  geom_point(data = predictions, aes(y = Actual), na.rm = TRUE) +
  scale_color_manual(
    values = c(Linear = "blue", Prophet = "green", ARIMA = "red")
  )
p3

# Only Q1 and Q2 have actual 2025 growth to compare with predictions.
accuracy_table <- forecast_data %>%
  filter(!is.na(Actual)) %>%
  group_by(Model) %>%
  summarize(
    RMSE = sqrt(mean((Actual - Prediction)^2)),
    MAE = mean(abs(Actual - Prediction))
  )
accuracy_table

ggplot(accuracy_table, aes(x = Model, y = RMSE)) +
  geom_bar(stat = "identity")

model_diagnostics <- bind_rows(
  tibble(
    Model = "Linear",
    Fitted = fit_vals,
    Residual = residuals(linear_model)
  ),
  tibble(Model = "Prophet", Fitted = yhat, Residual = train$PctGrowth - yhat),
  tibble(
    Model = "ARIMA",
    Fitted = arima_fit,
    Residual = as.numeric(residuals(arima_model))
  )
)

ggplot(model_diagnostics, aes(x = Fitted, y = Residual)) +
  geom_point() +
  geom_hline(yintercept = 0, linetype = "dashed", color = "blue") +
  facet_wrap(~Model)

ggplot(model_diagnostics, aes(x = Residual)) +
  geom_histogram(bins = 25) +
  facet_wrap(~Model)

acf1 <- forecast::ggAcf(residuals(linear_model), lag.max = 24) +
  ggtitle("Linear")
acf2 <- forecast::ggAcf(train$PctGrowth - yhat, lag.max = 24) +
  ggtitle("Prophet")
acf3 <- forecast::ggAcf(as.numeric(residuals(arima_model)), lag.max = 24) +
  ggtitle("ARIMA")
acf1 + acf2 + acf3

# Adjusted predictor relationships under the linear model.
coef(linear_model)

# Rolling validation: observed X in 2023-24, forecast X in 2025.
cv_predictions <- list()
for (test_year in 2023:2025) {
  cv_train <- company %>% filter(Year < test_year)
  cv_test <- if (test_year == 2025) future else company %>% filter(Year == test_year)

  cv_linear <- lm(
    PctGrowth ~ Income + Production + Savings + Unemployment, data = cv_train
  )

  cv_prophet <- prophet(
    yearly.seasonality = 1, weekly.seasonality = FALSE, daily.seasonality = FALSE
  )
  cv_prophet <- add_regressor(cv_prophet, "Income")
  cv_prophet <- add_regressor(cv_prophet, "Production")
  cv_prophet <- add_regressor(cv_prophet, "Savings")
  cv_prophet <- add_regressor(cv_prophet, "Unemployment")
  cv_prophet <- fit.prophet(
    cv_prophet,
    cv_train %>% select(ds = Date, y = PctGrowth, Income, Production, Savings, Unemployment),
    seed = 469
  )

  cv_X <- model.matrix(
    ~ Income + Production + Savings + Unemployment, data = cv_train
  )[, -1]
  cv_future_X <- model.matrix(
    ~ Income + Production + Savings + Unemployment, data = cv_test
  )[, -1]
  cv_arima <- auto.arima(
    ts(cv_train$PctGrowth, start = c(1976, 1), frequency = 4), xreg = cv_X
  )

  cv_predictions[[as.character(test_year)]] <- tibble(
    Year = test_year, Date = cv_test$Date,
    X = if (test_year == 2025) "Forecast" else "Observed",
    Linear = as.numeric(predict(cv_linear, newdata = cv_test)),
    Prophet = predict(cv_prophet, cv_test %>% rename(ds = Date))$yhat,
    ARIMA = as.numeric(forecast(cv_arima, xreg = cv_future_X)$mean)
  ) %>%
    left_join(company %>% select(Date, Actual = PctGrowth), by = "Date")
}

cv_predictions <- bind_rows(cv_predictions)
cv_accuracy <- cv_predictions %>%
  pivot_longer(c(Linear, Prophet, ARIMA), names_to = "Model", values_to = "Prediction") %>%
  filter(!is.na(Actual)) %>%
  group_by(Year, X, Model) %>%
  summarize(N = n(), RMSE = sqrt(mean((Actual - Prediction)^2)),
            MAE = mean(abs(Actual - Prediction)), .groups = "drop")
cv_accuracy

