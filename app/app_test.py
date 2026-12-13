"""SmogSense: next-day PM2.5 forecast, AQI category and advice (Lahore, Islamabad-Rawalpindi)."""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent



CITIES = {
    "Lahore": ("lahore_openaq_daily.csv", "smogsense_model.joblib"),
    "Islamabad-Rawalpindi": ("islamabad_openaq_daily.csv", "smogsense_model_islamabad.joblib"),
    "Karachi": ("karachi_openaq_daily.csv", "smogsense_model_karachi.joblib"),
}


BREAKS = [9.0, 35.4, 55.4, 125.4, 225.4]        # US EPA 2024 PM2.5 breakpoints
NAMES = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
         "Unhealthy", "Very Unhealthy", "Hazardous"]
ICONS = ["🟢", "🟡", "🟠", "🔴", "🟣", "🟤"]

GENERAL = [
    "Air quality is satisfactory. Normal outdoor activity is fine.",
    "Air quality is acceptable. Unusually sensitive people may notice effects during long outdoor exertion.",
    "Sensitive groups should reduce long or heavy outdoor exertion.",
    "Everyone should reduce long or heavy outdoor exertion; sensitive groups should avoid it.",
    "Avoid outdoor exertion. Keep windows closed and stay indoors where possible.",
    "Health-emergency conditions. Avoid all outdoor physical activity and stay indoors with windows closed.",
]
GROUP_ADVICE = {
    "Parent of a school-age child": [
        "School runs and outdoor play are fine.",
        "Keep outdoor play and sports short or move them indoors. Watch for coughing or unusual tiredness.",
        "Keep children indoors with windows closed. Skip outdoor sports and outdoor school activities.",
    ],
    "Person with asthma or a respiratory condition": [
        "No extra precautions needed. Carry your usual medication.",
        "Limit time outside, avoid outdoor exercise, keep quick-relief medication close, and follow your doctor's plan.",
        "Stay indoors with windows closed and avoid exertion. Follow your doctor's plan and seek medical help if symptoms worsen.",
    ],
    "Outdoor worker (rider, warden, construction)": [
        "Work as normal.",
        "Take more breaks away from traffic and dust, drink water, and move heavy tasks to cleaner hours if possible.",
        "Reduce heavy outdoor work if you can and take frequent breaks indoors. A well-fitted N95/KN95-type mask helps; cloth masks give little protection against fine particles.",
    ],
}


def category(value):
    """Return the AQI category name for a PM2.5 value."""
    return NAMES[int(np.searchsorted(BREAKS, value))]


def build_features(df):
    """Rebuild the same features used in training (must match the notebook)."""
    d = df.drop(columns=["n_sensors"], errors="ignore").copy()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))
    for k in [1, 2, 3]:
        d[f"pm_lag{k}"] = d["pm2_5"].shift(k)
    for w in [3, 7, 14]:
        d[f"pm_roll{w}"] = d["pm2_5"].rolling(w).mean()
    d["pm_change"] = d["pm2_5"] - d["pm_lag1"]
    d["temp_change"] = d["temperature_2m"].diff()
    d["pressure_change"] = d["surface_pressure"].diff()
    doy = d.index.dayofyear
    d["season_sin"] = np.sin(2 * np.pi * doy / 365)
    d["season_cos"] = np.cos(2 * np.pi * doy / 365)
    return d


@st.cache_resource
def load_model(fname):
    return joblib.load(ROOT / "models" / fname)


@st.cache_data
def load_data(fname):
    return pd.read_csv(ROOT / "data" / fname, index_col=0, parse_dates=True)


st.set_page_config(page_title="SmogSense", page_icon="🌫️")
st.title("🌫️ SmogSense")
st.caption("Next-day air-quality early warning and plain-language advice")
st.warning("Forecasts and advice can be wrong and are NOT for medical decisions. "
           "If you feel unwell, contact a doctor.")

city = st.selectbox("City", list(CITIES))
data_file, model_file = CITIES[city]
art, raw = load_model(model_file), load_data(data_file)
feat_df = build_features(raw)

group = st.selectbox("Who is this advice for?", list(GROUP_ADVICE))
last = raw.index.max().date()
date = st.date_input("Today's date (the forecast is for the next day)", value=last,
                     min_value=raw.index.min().date(), max_value=last)
st.caption(f"This demo uses stored data up to {last}, not live sensors.")

start = time.perf_counter()
day = pd.Timestamp(date)
if day not in feat_df.index or feat_df.loc[day, art["feats"]].isna().any():
    st.error("Not enough recent sensor data for this date (a gap in the data). Please choose another date.")
    st.stop()

pred = max(float(art["model"].predict(feat_df.loc[[day], art["feats"]])[0]), 0.0)
err = art["typical_error"]
low, high = max(pred - err, 0.0), pred + err
i, j = NAMES.index(category(pred)), NAMES.index(category(high))   # advice uses the cautious end
tier = 0 if j <= 1 else (1 if j <= 3 else 2)

regime_id = int(art["km"].predict(art["scaler"].transform(feat_df.loc[[day], art["cl_cols"]]))[0])

st.metric("Forecast PM2.5 for the next day", f"{pred:.0f} µg/m³")
st.markdown(f"### {ICONS[i]} {NAMES[i]}")
st.write(f"**Pollution regime today:** {art['regime_names'].get(regime_id, regime_id)}")
st.write(f"Typical error of this model is about ±{err:.0f} µg/m³ (range {low:.0f} to {high:.0f}).")
if category(low) != category(high):
    st.info(f"The forecast is close to a category boundary: it could be {category(low)} or "
            f"{category(high)}. The advice below follows the more cautious one.")

st.subheader(f"Advice: {group}")
st.write(GENERAL[j])
st.write(GROUP_ADVICE[group][tier])

nxt = day + pd.Timedelta(days=1)
if nxt in raw.index and not np.isnan(raw.loc[nxt, "pm2_5"]):
    st.caption(f"For past dates: the actual next-day PM2.5 was {raw.loc[nxt, 'pm2_5']:.0f} µg/m³.")
st.caption(f"Forecast computed in {time.perf_counter() - start:.2f} s")

with st.expander("About this model"):
    st.write("One Gradient Boosting model per city, trained on daily OpenAQ PM2.5 and Open-Meteo weather. "
             "Sensor coverage differs by city and year. Weather is model-based, not measured. "
             "Advice is generic and not medical guidance.")
