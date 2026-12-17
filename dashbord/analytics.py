from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
CSV = BASE / "SeoulBikeData.csv"

NUM_COLS = [
    "Rented_Bike_Count", "Hour", "Temperature", "Humidity", "Wind_Speed",
    "Visibility", "Dew_Point_Temperature", "Solar_Radiation", "Rainfall", "Snowfall"
]

WEATHER_COLS = [
    "Rented_Bike_Count", "Temperature", "Humidity", "Wind_Speed",
    "Visibility", "Dew_Point_Temperature", "Solar_Radiation", "Rainfall", "Snowfall"
]


def load_data() -> pd.DataFrame:
    if not CSV.exists():
        raise FileNotFoundError("Положите SeoulBikeData.csv рядом со скриптами")

    df = None
    for enc in ("utf-8", "cp1252", "ISO-8859-1"):
        try:
            df = pd.read_csv(CSV, encoding=enc)
            break
        except UnicodeDecodeError:
            pass
    if df is None:
        raise RuntimeError("Не удалось прочитать CSV")

    df = df.rename(columns={
        "Rented Bike Count": "Rented_Bike_Count",
        "Temperature(°C)": "Temperature",
        "Humidity(%)": "Humidity",
        "Wind speed (m/s)": "Wind_Speed",
        "Visibility (10m)": "Visibility",
        "Dew point temperature(°C)": "Dew_Point_Temperature",
        "Solar Radiation (MJ/m2)": "Solar_Radiation",
        "Rainfall(mm)": "Rainfall",
        "Snowfall (cm)": "Snowfall",
        "Functioning Day": "Functioning_Day"
    })
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["Date"] + NUM_COLS + ["Seasons", "Holiday", "Functioning_Day"]).copy()
    return df[df.Rented_Bike_Count >= 0].copy()


def run_analytics() -> dict:
    df = load_data()

    # 1. KPI
    kpi = {
        "total": int(df.Rented_Bike_Count.sum()),
        "mean_hour": df.Rented_Bike_Count.mean(),
        "peak_hour": int(df.groupby("Hour").Rented_Bike_Count.mean().idxmax()),
        "best_season": df.groupby("Seasons").Rented_Bike_Count.mean().idxmax(),
    }

    # 2. Regression
    reg_features = [
        "Temperature", "Humidity", "Wind_Speed", "Visibility",
        "Dew_Point_Temperature", "Solar_Radiation", "Rainfall", "Snowfall", "Hour"
    ]
    split = int(len(df) * 0.8)
    reg_model = LinearRegression().fit(df[reg_features].iloc[:split], df.Rented_Bike_Count.iloc[:split])
    reg_pred = reg_model.predict(df[reg_features].iloc[split:])
    reg_actual = df.Rented_Bike_Count.iloc[split:].to_numpy()
    reg_res = {
        "model": reg_model,
        "features": reg_features,
        "actual": reg_actual,
        "pred": reg_pred,
        "r2": r2_score(reg_actual, reg_pred),
        "rmse": np.sqrt(mean_squared_error(reg_actual, reg_pred)),
    }

    # 3. Classification
    q1, q2 = df.Rented_Bike_Count.quantile([1 / 3, 2 / 3])
    df["Demand_Level"] = pd.cut(
        df.Rented_Bike_Count, [-np.inf, q1, q2, np.inf],
        labels=["Низкий", "Средний", "Высокий"], include_lowest=True
    )
    clf_features = [
        "Hour", "Temperature", "Humidity", "Wind_Speed", "Visibility",
        "Dew_Point_Temperature", "Solar_Radiation", "Rainfall", "Snowfall",
        "Seasons", "Holiday", "Functioning_Day"
    ]
    X = pd.get_dummies(df[clf_features], columns=["Seasons", "Holiday", "Functioning_Day"])
    y = df.Demand_Level.astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced",
        min_samples_leaf=2, n_jobs=-1
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    labels = ["Низкий", "Средний", "Высокий"]
    clf_res = {
        "accuracy": accuracy_score(yte, pred),
        "labels": labels,
        "cm": confusion_matrix(yte, pred, labels=labels),
        "importance": pd.DataFrame({"Признак": X.columns, "Важность": clf.feature_importances_}).nlargest(12, "Важность"),
        "q1": q1,
        "q2": q2,
    }

    # 4. Clustering
    cluster_features = [
        "Hour", "Temperature", "Humidity", "Wind_Speed",
        "Visibility", "Solar_Radiation", "Rainfall", "Snowfall"
    ]
    Z = StandardScaler().fit_transform(df[cluster_features])
    rng = np.random.RandomState(42)
    sample = rng.choice(len(Z), size=min(2500, len(Z)), replace=False)
    sil = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labs = km.fit_predict(Z)
        sil[k] = silhouette_score(Z[sample], labs[sample])
    best_k = max(sil, key=sil.get)
    df["Cluster"] = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(Z)
    coords = PCA(n_components=2, random_state=42).fit_transform(Z)
    cluster_plot = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Кластер": df.Cluster.astype(str),
        "Аренды": df.Rented_Bike_Count
    })
    if len(cluster_plot) > 3500:
        cluster_plot = cluster_plot.sample(3500, random_state=42)

    cluster_res = {
        "best_k": best_k,
        "sil": sil,
        "plot": cluster_plot,
        "profile": df.groupby("Cluster").Rented_Bike_Count.mean().reset_index(),
    }

    # 5. Association rules
    transactions = []
    for _, r in df.iterrows():
        temp = "Холодно" if r.Temperature < 10 else ("Умеренно" if r.Temperature < 20 else "Тепло")
        humidity = "Низкая влажность" if r.Humidity < 40 else ("Средняя влажность" if r.Humidity < 70 else "Высокая влажность")
        rain = "Есть дождь" if r.Rainfall > 0 else "Нет дождя"
        wind = "Сильный ветер" if r.Wind_Speed >= 4 else "Слабый ветер"
        season = str(r.Seasons)
        period = "Ночь" if r.Hour < 6 else ("Утро" if r.Hour < 12 else ("День" if r.Hour < 18 else "Вечер"))
        demand = "Спрос=Низкий" if r.Rented_Bike_Count <= q1 else ("Спрос=Средний" if r.Rented_Bike_Count <= q2 else "Спрос=Высокий")
        transactions.append({
            f"Температура={temp}", f"Влажность={humidity}", f"Осадки={rain}",
            f"Ветер={wind}", f"Сезон={season}", f"Период={period}", demand
        })

    n = len(transactions)
    min_count = int(np.ceil(0.05 * n))
    counts = Counter(x for t in transactions for x in t)
    freq = {frozenset([x]): v for x, v in counts.items() if v >= min_count}
    allfreq = dict(freq)
    k = 2
    while freq and k <= 3:
        candidates = set()
        for a, b in combinations(list(freq), 2):
            u = a | b
            if len(u) == k and all(frozenset(s) in freq for s in combinations(u, k - 1)):
                candidates.add(u)
        c = Counter()
        for t in transactions:
            for x in candidates:
                if x.issubset(t):
                    c[x] += 1
        freq = {x: v for x, v in c.items() if v >= min_count}
        allfreq.update(freq)
        k += 1

    rules = []
    for itemset, cnt in allfreq.items():
        if len(itemset) < 2:
            continue
        demand = [x for x in itemset if x.startswith("Спрос=")]
        if not demand:
            continue
        consequent = demand[0]
        antecedent = itemset - {consequent}
        ant_count = sum(antecedent.issubset(t) for t in transactions)
        if not ant_count:
            continue
        support = cnt / n
        confidence = cnt / ant_count
        lift = confidence / (counts[consequent] / n)
        if confidence >= 0.35:
            cond = " + ".join(sorted(antecedent))
            rules.append({
                "Правило": cond + " → " + consequent.replace("Спрос=", ""),
                "Support": support,
                "Confidence": confidence,
                "Lift": lift
            })

    rules_df = pd.DataFrame(rules)
    if not rules_df.empty:
        rules_df = rules_df.sort_values("Lift", ascending=False)

    return {
        "df": df,
        "kpi": kpi,
        "reg": reg_res,
        "clf": clf_res,
        "cluster": cluster_res,
        "rules": rules_df,
    }


RESULTS = run_analytics()
