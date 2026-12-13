

# Data sources

- **PM2.5:** OpenAQ v3 API, daily mean over all PM2.5 monitors found in a box around each city. Licence varies by data provider, as listed on OpenAQ.
- **Weather:** Open-Meteo Historical Weather API (temperature, humidity, wind, precipitation, pressure), CC BY 4.0.
- **Files:** `lahore_openaq_daily.csv`, `islamabad_openaq_daily.csv`, `karachi_openaq_daily.csv`. Columns: pm2_5, n_sensors, and five weather variables.
- **Cleaning:** values at or below 0 or at or above 1000 removed; gaps of up to 3 days interpolated; longer gaps left missing.
- **Coverage:** Lahore had 1 sensor in 2019 to 2023, about 2 in 2024, about 8 in 2025 and about 10 in 2026. Add the same per-year numbers for the other two cities from your Colab output.
- **Multan:** downloaded and dropped for too little coverage.
- **Privacy:** no personal data. The app stores no user data.
