# SmogSense: Next-Day Air-Quality Early Warning for Pakistani Cities

CS-451 Artificial Intelligence, BSSE 7th Semester (Batch F23), IIUI. Instructor: Dr. Ahmad Mustafa

**Track:** B (Product Development)
**Team:** Yumna Tahir (4826-FOC/BSSE/F23, team lead) and Maryum Nasir (4667-FOC/BSSE/F23)
**Live app:** https://smogsense.streamlit.app/#smog-sense
**Demo video:** https://github.com/user-attachments/assets/b355b462-414c-4215-86a1-9ccc0a086f36

 | **Report, slides, user guide:** see `reports/`

## Problem and user
Most AQI apps show only the current reading with the same advice for everyone. SmogSense gives residents of Lahore, Islamabad-Rawalpindi and Karachi (parents of school-age children, people with asthma or respiratory conditions, and outdoor workers) tomorrow's forecast PM2.5, its AQI category, the current pollution regime, and short plain-language advice for their group.

## What the app does
1. The user picks a city, a user group and a date.
2. The app shows the next-day PM2.5 forecast (µg/m³), the AQI category (US EPA 2024 breakpoints), a typical error range, the pollution regime and advice.
3. Advice follows the cautious end of the forecast range. Dates with missing sensor history show a clear message instead of a forecast.

The demo uses stored data up to early December 2026, not live sensors.

## Techniques used
- **Preprocessing and EDA (Week 4):** daily aggregation, short-gap interpolation, lag, rolling-mean and season features.
- **Supervised regression with baselines (Weeks 5 to 8):** persistence, seasonal average, Ridge and Gradient Boosting. The AQI category is obtained by binning the forecast.
- **Clustering (Week 10):** K-means (K=4) on daily pollution and weather, shown in the app as the "pollution regime".
- **Advice:** template-based rules tied to the AQI category and EPA health guidance. No LLM and no external API is used by the app.

## Data
| Source | Used for | Licence |
|---|---|---|
| OpenAQ v3 API | Daily mean PM2.5 from monitors in each city | Set per data provider, as listed on OpenAQ |
| Open-Meteo Historical Weather API | Temperature, humidity, wind, precipitation, pressure | CC BY 4.0 |

Sensor coverage grows from 1 monitor (2019 to 2023) to about 10 (2026) in Lahore, so early years are less representative. Multan was tried and dropped for too little OpenAQ coverage. See `data/README.md`.

## Evaluation setup
Chronological split: oldest 70% train, next 15% validation, latest 15% test (used once). Final models are fitted on train + validation. Seeds are fixed (`random_state=42`). Metrics: RMSE and MAE in µg/m³, macro-F1 and recall on "Unhealthy or worse" days (PM2.5 at or above 55.5), silhouette for clusters.

## Results (test set)
| Metric | Lahore | Islamabad-Rawalpindi | Karachi |
|---|---|---|---|
| Persistence RMSE | L_PERS | 12.02 | 11.02 |
| Gradient Boosting RMSE | L_GB | 11.13 | 10.25 |
| Improvement over persistence | L_IMP | +7.4% | +7.0% |
| Macro-F1 (AQI category) | L_F1 | 0.64 | 0.42 |
| Recall on Unhealthy+ days | L_REC | 0.88 | 0.81 |
| Silhouette (K=4) | L_SIL | 0.30 | 0.31 |

## Known limitations
- Forecast gains over "tomorrow = today" are modest (about 7 to 11%).
- Karachi's macro-F1 is low, and the model tends to underestimate high-pollution days.
- Weather comes from a model (Open-Meteo), not ground measurements.
- Advice is generic and not medical guidance.

## How to run
Python 3.12 recommended.
```
git clone https://github.com/USERNAME/smogsense-cs451.git
cd smogsense-cs451
pip install -r requirements.txt
streamlit run app/app.py
```
The app loads the saved models in `models/` and does not retrain. Re-downloading data requires an OpenAQ API key in the environment variable `OPENAQ_API_KEY` (never commit it).

## Repository structure
`app/` Streamlit app | `data/` datasets and data README | `models/` saved models | `notebooks/` data collection and experiments | `src/` reusable pipeline code | `reports/` report, slides, user guide, weekly log

## Model summary
- **Intended use:** a next-day air-quality early-warning demo for the three cities, for coursework.
- **Training data:** daily PM2.5 (OpenAQ) and weather (Open-Meteo), 2019 to 2026.
- **Model:** Gradient Boosting regressor per city, K-means regimes.
- **Metrics:** see the results table above.
- **Not for:** medical, legal or financial decisions.

## Notice
Forecasts and advice can be wrong and are not for medical decisions. If you feel unwell, contact a doctor.

## AI-use statement
Tool: Claude (Anthropic). Used for: explaining errors, suggesting first drafts of data-download, model-training and Streamlit code, explaining AQI breakpoints, and drafting README and user-guide text. What we did: ran, tested and modified the code, chose models using validation data only, and checked the text against our results. Written without AI: the evaluation analysis, error grouping, regime naming, user testing and the report.

## Credits
OpenAQ, Open-Meteo (CC BY 4.0), US EPA AQI breakpoints, scikit-learn, pandas, NumPy, Streamlit.
