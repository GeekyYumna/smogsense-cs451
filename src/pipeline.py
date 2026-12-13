import os, time, requests, joblib
import numpy as np, pandas as pd

from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             f1_score, recall_score, silhouette_score)


HEADERS = {"X-API-Key": os.environ.get("OPENAQ_API_KEY", "")}
BASE = "https://api.openaq.org/v3"
BINS  = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
NAMES = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]
to_cat = lambda x: pd.cut(x, bins=BINS, labels=NAMES).astype(str)
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))


def get_daily(sensor_id, start="2019-01-01", end="2026-12-08"):
    """Download daily average PM2.5 for one OpenAQ sensor."""
    out, page = [], 1
    while True:
        resp = requests.get(f"{BASE}/sensors/{sensor_id}/days", headers=HEADERS,
                            params={"datetime_from": start, "datetime_to": end,
                                    "limit": 1000, "page": page})
        time.sleep(1.2)
        if resp.status_code == 429:
            time.sleep(30)
            continue
        resp.raise_for_status()
        res = resp.json()["results"]
        for x in res:
            out.append({"date": x["period"]["datetimeFrom"]["local"][:10],
                        "pm25": x["value"], "sensor_id": sensor_id})
        if len(res) < 1000:
            break
        page += 1
    return pd.DataFrame(out)


def download_city(bbox, lat, lon, csv_name, max_sensors=20):
    """OpenAQ daily PM2.5 + Open-Meteo daily weather for one city -> CSV."""
    r = requests.get(f"{BASE}/locations", headers=HEADERS,
                     params={"bbox": bbox, "parameters_id": 2, "limit": 100})
    r.raise_for_status()
    ids = [s["id"] for loc in r.json()["results"] for s in loc.get("sensors", [])
           if s["parameter"]["id"] == 2]
    ids = list(dict.fromkeys(ids))[:max_sensors]
    print(len(ids), "PM2.5 sensors found")
    frames = []
    for sid in ids:
        d = get_daily(sid)
        print(sid, len(d), "days")
        if len(d):
            frames.append(d)
    if not frames:
        print("NO DATA FOUND for this city. Treat it as a no-go.")
        return None
    raw = pd.concat(frames)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[(raw["pm25"] > 0) & (raw["pm25"] < 1000)]
    city = raw.groupby("date").agg(pm25=("pm25", "mean"), n_sensors=("sensor_id", "nunique"))
    city = city.reindex(pd.date_range(city.index.min(), city.index.max(), freq="D"))
    print("Missing days:", city["pm25"].isna().sum(), "of", len(city))
    city["pm25"] = city["pm25"].interpolate(limit=3)

    w = requests.get("https://archive-api.open-meteo.com/v1/archive", params=dict(
        latitude=lat, longitude=lon,
        hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure",
        start_date=str(city.index.min().date()), end_date="2026-12-08",
        timezone="Asia/Karachi"), timeout=120)
    w.raise_for_status()
    wx = pd.DataFrame(w.json()["hourly"])
    wx["time"] = pd.to_datetime(wx["time"])
    wx_daily = wx.set_index("time").resample("D").mean()

    final = city.join(wx_daily, how="inner").dropna().rename(columns={"pm25": "pm2_5"})
    final.to_csv(csv_name)
    print("Usable days:", len(final))
    print(final.groupby(final.index.year).agg(days=("pm2_5", "count"),
                                              avg_sensors=("n_sensors", "mean")).round(1))
    return final


def make_features(df):
    """Same features as the Lahore notebook and the app."""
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


def run_city(csv_name, model_path, K=4):
    """Evaluate on validation, then once on test; cluster regimes; save the model."""
    d = make_features(pd.read_csv(csv_name, index_col=0, parse_dates=True))
    d["target"] = d["pm2_5"].shift(-1)
    d = d.dropna()
    n = len(d)
    train, val, test = d.iloc[:int(.70*n)], d.iloc[int(.70*n):int(.85*n)], d.iloc[int(.85*n):]
    feats = [c for c in d.columns if c != "target"]
    print("Rows:", n)
    for nm, part in [("Train", train), ("Val", val), ("Test", test)]:
        print(f"{nm}: {part.index.min().date()} to {part.index.max().date()}")

    new_gb = lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                   max_iter=200, random_state=42)
    gb = new_gb().fit(train[feats], train["target"])
    print(f"\nVALIDATION: persistence {rmse(val['target'], val['pm2_5']):.2f} | "
          f"GB train {rmse(train['target'], gb.predict(train[feats])):.2f}, "
          f"GB val {rmse(val['target'], gb.predict(val[feats])):.2f}")

    trval = pd.concat([train, val])
    gb_final = new_gb().fit(trval[feats], trval["target"])
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(trval[feats], trval["target"])
    month_mean = trval.groupby(trval.index.month)["target"].mean()
    preds = {"Persistence": test["pm2_5"].values,
             "Seasonal average": test.index.month.map(month_mean).values,
             "Ridge (linear)": ridge.predict(test[feats]),
             "Gradient Boosting": gb_final.predict(test[feats])}
    base = rmse(test["target"], preds["Persistence"])
    print("\nTEST RESULTS")
    for name, p in preds.items():
        r = rmse(test["target"], p)
        print(f"{name:18s} RMSE={r:.2f} MAE={mean_absolute_error(test['target'], p):.2f} "
              f"({(base - r) / base * 100:+.1f}% vs persistence)")
    test_rmse = rmse(test["target"], preds["Gradient Boosting"])

    true_cat = to_cat(test["target"])
    labels = [c for c in NAMES if c in set(true_cat)]
    print("\nAQI CATEGORY (test)")
    for name in ["Persistence", "Gradient Boosting"]:
        cat = to_cat(pd.Series(preds[name], index=test.index))
        f1 = f1_score(true_cat, cat, labels=labels, average="macro", zero_division=0)
        rec = recall_score(test["target"] >= 55.5, preds[name] >= 55.5)
        print(f"{name}: macro-F1={f1:.2f} | recall on Unhealthy+ = {rec:.2f}")

    err = pd.DataFrame({"actual_tomorrow": test["target"], "predicted": preds["Gradient Boosting"],
                        "today": test["pm2_5"], "wind": test["wind_speed_10m"],
                        "rain": test["precipitation"]})
    err["error"] = err["predicted"] - err["actual_tomorrow"]
    print("\n10 WORST FORECASTS")
    print(err.reindex(err["error"].abs().sort_values(ascending=False).index).head(10).round(1))

    cl_cols = ["pm2_5", "temperature_2m", "relative_humidity_2m",
               "wind_speed_10m", "precipitation", "surface_pressure"]
    scaler = StandardScaler().fit(train[cl_cols])
    Xtr = scaler.transform(train[cl_cols])
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xtr)
    print(f"\nREGIMES: K={K}, silhouette={silhouette_score(Xtr, km.labels_):.2f}")
    prof = train[cl_cols].groupby(km.labels_).mean().round(1)
    prof["days"] = pd.Series(km.labels_).value_counts().sort_index().values
    prof["top months"] = pd.Series(train.index.month, index=train.index).groupby(km.labels_)\
        .agg(lambda m: m.value_counts().head(3).index.tolist()).values
    print(prof.to_string())

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": gb_final, "km": km, "scaler": scaler, "cl_cols": cl_cols,
                 "feats": feats, "regime_names": {i: f"Regime {i}" for i in range(K)},
                 "typical_error": float(test_rmse)}, model_path)
    print("\nSaved:", model_path)


def set_regimes(path, names):
    """Write plain-language regime names into a saved model."""
    art = joblib.load(path)
    art["regime_names"] = names
    joblib.dump(art, path)
    print("saved", path)
