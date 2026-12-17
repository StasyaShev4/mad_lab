from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

BASE = Path(__file__).parent
CSV = BASE / "SeoulBikeData.csv"
if not CSV.exists():
    raise FileNotFoundError("Положите SeoulBikeData.csv рядом с dashboard_lab7.py")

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
    "Rented Bike Count":"Rented_Bike_Count", "Temperature(°C)":"Temperature",
    "Humidity(%)":"Humidity", "Wind speed (m/s)":"Wind_Speed",
    "Visibility (10m)":"Visibility", "Dew point temperature(°C)":"Dew_Point_Temperature",
    "Solar Radiation (MJ/m2)":"Solar_Radiation", "Rainfall(mm)":"Rainfall",
    "Snowfall (cm)":"Snowfall", "Functioning Day":"Functioning_Day"
})
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
num = ["Rented_Bike_Count","Hour","Temperature","Humidity","Wind_Speed","Visibility",
       "Dew_Point_Temperature","Solar_Radiation","Rainfall","Snowfall"]
for c in num:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["Date"]+num+["Seasons","Holiday","Functioning_Day"]).copy()
df = df[df.Rented_Bike_Count >= 0].copy()

# KPI
total = int(df.Rented_Bike_Count.sum())
mean_hour = df.Rented_Bike_Count.mean()
peak_hour = int(df.groupby("Hour").Rented_Bike_Count.mean().idxmax())
best_season = df.groupby("Seasons").Rented_Bike_Count.mean().idxmax()

# Regression, same chronological split as lab71.py
reg_features = ["Temperature","Humidity","Wind_Speed","Visibility","Dew_Point_Temperature",
                "Solar_Radiation","Rainfall","Snowfall","Hour"]
split = int(len(df)*.8)
reg = LinearRegression().fit(df[reg_features].iloc[:split], df.Rented_Bike_Count.iloc[:split])
reg_pred = reg.predict(df[reg_features].iloc[split:])
reg_actual = df.Rented_Bike_Count.iloc[split:].to_numpy()
r2 = r2_score(reg_actual, reg_pred)
rmse = np.sqrt(mean_squared_error(reg_actual, reg_pred))

# Classification, same approach as lab72.py
q1,q2 = df.Rented_Bike_Count.quantile([1/3,2/3])
df["Demand_Level"] = pd.cut(df.Rented_Bike_Count,[-np.inf,q1,q2,np.inf],
                            labels=["Низкий","Средний","Высокий"],include_lowest=True)
features = ["Hour","Temperature","Humidity","Wind_Speed","Visibility","Dew_Point_Temperature",
            "Solar_Radiation","Rainfall","Snowfall","Seasons","Holiday","Functioning_Day"]
X = pd.get_dummies(df[features],columns=["Seasons","Holiday","Functioning_Day"])
y = df.Demand_Level.astype(str)
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
clf = RandomForestClassifier(n_estimators=300,random_state=42,class_weight="balanced",
                             min_samples_leaf=2,n_jobs=-1)
clf.fit(Xtr,ytr)
pred = clf.predict(Xte)
accuracy = accuracy_score(yte,pred)
labels = ["Низкий","Средний","Высокий"]
cm = confusion_matrix(yte,pred,labels=labels)
importance = pd.DataFrame({"Признак":X.columns,"Важность":clf.feature_importances_}).nlargest(12,"Важность")

# KMeans, same feature set and k search as lab72.py
cluster_features = ["Hour","Temperature","Humidity","Wind_Speed","Visibility",
                    "Solar_Radiation","Rainfall","Snowfall"]
Z = StandardScaler().fit_transform(df[cluster_features])
rng = np.random.RandomState(42)
sample = rng.choice(len(Z),size=min(2500,len(Z)),replace=False)
sil = {}
for k in range(2,7):
    km = KMeans(n_clusters=k,random_state=42,n_init=10)
    labs = km.fit_predict(Z)
    sil[k] = silhouette_score(Z[sample],labs[sample])
best_k = max(sil,key=sil.get)
df["Cluster"] = KMeans(n_clusters=best_k,random_state=42,n_init=10).fit_predict(Z)
coords = PCA(n_components=2,random_state=42).fit_transform(Z)
cluster_plot = pd.DataFrame({"PC1":coords[:,0],"PC2":coords[:,1],
                             "Кластер":df.Cluster.astype(str),
                             "Аренды":df.Rented_Bike_Count})
if len(cluster_plot)>3500:
    cluster_plot = cluster_plot.sample(3500,random_state=42)
cluster_profile = df.groupby("Cluster").Rented_Bike_Count.mean().reset_index()

# Association rules: discretization and demand-consequent rules
transactions=[]
for _,r in df.iterrows():
    temp="Холодно" if r.Temperature<10 else ("Умеренно" if r.Temperature<20 else "Тепло")
    humidity="Низкая влажность" if r.Humidity<40 else ("Средняя влажность" if r.Humidity<70 else "Высокая влажность")
    rain="Есть дождь" if r.Rainfall>0 else "Нет дождя"
    wind="Сильный ветер" if r.Wind_Speed>=4 else "Слабый ветер"
    season=str(r.Seasons)
    period="Ночь" if r.Hour<6 else ("Утро" if r.Hour<12 else ("День" if r.Hour<18 else "Вечер"))
    demand="Спрос=Низкий" if r.Rented_Bike_Count<=q1 else ("Спрос=Средний" if r.Rented_Bike_Count<=q2 else "Спрос=Высокий")
    transactions.append({f"Температура={temp}",f"Влажность={humidity}",f"Осадки={rain}",
                         f"Ветер={wind}",f"Сезон={season}",f"Период={period}",demand})
from collections import Counter
from itertools import combinations
n=len(transactions); min_count=int(np.ceil(.05*n))
counts=Counter(x for t in transactions for x in t)
freq={frozenset([x]):v for x,v in counts.items() if v>=min_count}
allfreq=dict(freq); k=2
while freq and k<=3:
    candidates=set()
    for a,b in combinations(list(freq),2):
        u=a|b
        if len(u)==k and all(frozenset(s) in freq for s in combinations(u,k-1)):
            candidates.add(u)
    c=Counter()
    for t in transactions:
        for x in candidates:
            if x.issubset(t): c[x]+=1
    freq={x:v for x,v in c.items() if v>=min_count}
    allfreq.update(freq); k+=1
rules=[]
for itemset,cnt in allfreq.items():
    if len(itemset)<2: continue
    demand=[x for x in itemset if x.startswith("Спрос=")]
    if not demand: continue
    consequent=demand[0]; antecedent=itemset-{consequent}
    ant_count=sum(antecedent.issubset(t) for t in transactions)
    if not ant_count: continue
    support=cnt/n; confidence=cnt/ant_count
    lift=confidence/(counts[consequent]/n)
    if confidence>=.35:
        cond=" + ".join(sorted(antecedent))
        rules.append({"Правило":cond+" → "+consequent.replace("Спрос=",""),
                      "Support":support,"Confidence":confidence,"Lift":lift})
rules_df=pd.DataFrame(rules)
if not rules_df.empty: rules_df=rules_df.sort_values("Lift",ascending=False)

# Dash layout
app=Dash(__name__)
app.title="МАД — ЛР7"
BG="#f3f5fa"; BLUE="#203b70"
def kpi(title,value,sub):
    return html.Div([html.Div(title,style={"color":"#667085","fontSize":"13px"}),
                     html.Div(value,style={"fontSize":"20px","fontWeight":"bold","margin":"3px 0"}),
                     html.Div(sub,style={"color":"#667085","fontSize":"11px"})],
                    style={"background":"white","padding":"9px 12px","borderRadius":"9px",
                           "border":"1px solid #e3e7ef","flex":"1","minWidth":"130px"})
def card(fig,height=260):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=38,r=12,t=34,b=32),
                      title_font_size=13, font=dict(size=9), legend=dict(font=dict(size=9)))
    return html.Div(dcc.Graph(figure=fig, config={"displayModeBar":False,"responsive":True}),
                    style={"background":"white","padding":"2px","borderRadius":"7px",
                           "border":"1px solid #e3e7ef","minWidth":0,"overflow":"hidden"})
def chart_grid(children, columns=2):
    return html.Div(children, style={"display":"grid",
        "gridTemplateColumns":f"repeat({columns},minmax(0,1fr))",
        "gap":"7px","alignItems":"stretch"})
app.layout=html.Div([
    html.Div([
        html.Div([
            html.Div("МАД · ЛР №7", style={"color":"#cbd8f5","fontSize":"10px","whiteSpace":"nowrap"}),
            html.H1("Seoul Bike Sharing", style={"color":"white","fontSize":"20px","margin":"0","whiteSpace":"nowrap"}),
            html.Div(f"{df.Date.min():%d.%m.%Y} — {df.Date.max():%d.%m.%Y} · {len(df):,} наблюдений".replace(","," "),
                     style={"color":"#dbe4f5","fontSize":"10px","whiteSpace":"nowrap"}),
        ], style={"display":"flex","alignItems":"center","gap":"11px","flexWrap":"wrap","minWidth":"260px"}),
        html.Div([
            html.Div([html.Span("Всего аренд ",style={"color":"#dbe4f5"}),html.B(f"{total:,}".replace(","," "))]),
            html.Div([html.Span("Среднее ",style={"color":"#dbe4f5"}),html.B(f"{mean_hour:.1f}/ч")]),
            html.Div([html.Span("Пик ",style={"color":"#dbe4f5"}),html.B(f"{peak_hour:02d}:00")]),
            html.Div([html.Span("Лучший сезон ",style={"color":"#dbe4f5"}),html.B(str(best_season))]),
            html.Div([html.Span("Accuracy ",style={"color":"#dbe4f5"}),html.B(f"{accuracy:.1%}")]),
        ], style={"display":"flex","alignItems":"center","justifyContent":"flex-end","gap":"clamp(8px,1.3vw,20px)",
                  "flexWrap":"wrap","fontSize":"11px","color":"white","flex":"1","minWidth":"350px"}),
    ], style={"background":BLUE,"padding":"8px 14px","borderRadius":"9px","marginBottom":"5px",
              "display":"flex","alignItems":"center","justifyContent":"space-between","gap":"12px","flexWrap":"wrap"}),
    html.Div([
        html.Label("Сезон", style={"fontSize":"11px","fontWeight":"bold","whiteSpace":"nowrap"}),
        dcc.Dropdown(id="season",options=[{"label":"Все сезоны","value":"Все"}]+
                     [{"label":s,"value":s} for s in sorted(df.Seasons.unique())],
                     value="Все",clearable=False,
                     style={"width":"145px","fontSize":"11px","minHeight":"28px"}),
        html.Div("Обзор · 6 ключевых результатов",style={"fontSize":"10px","color":"#667085","marginLeft":"auto"}),
    ], style={"display":"flex","alignItems":"center","gap":"7px","background":"white",
              "padding":"3px 8px","borderRadius":"7px","marginBottom":"4px"}),
    dcc.Tabs(id="tabs",value="overview",children=[
        dcc.Tab(label="Обзор",value="overview",style={"padding":"7px 5px","fontSize":"12px"}),dcc.Tab(label="Корреляции и ANOVA",value="corr",style={"padding":"7px 5px","fontSize":"12px"}),
        dcc.Tab(label="Регрессия и PCA",value="reg",style={"padding":"7px 5px","fontSize":"12px"}),dcc.Tab(label="Классификация",value="class",style={"padding":"7px 5px","fontSize":"12px"}),
        dcc.Tab(label="Кластеризация",value="cluster",style={"padding":"7px 5px","fontSize":"12px"}),dcc.Tab(label="Ассоциативные правила",value="rules",style={"padding":"7px 5px","fontSize":"12px"}),
        dcc.Tab(label="Временной ряд",value="time",style={"padding":"7px 5px","fontSize":"12px"})]),
    html.Div(id="content",style={"paddingTop":"5px"}),
    html.Div("Источник: Seoul Bike Sharing Dataset · Python, Plotly, Dash",
             style={"textAlign":"center","color":"#667085","fontSize":"11px","padding":"5px"})
],style={"maxWidth":"1800px","margin":"auto","padding":"5px","background":BG,
         "fontFamily":"Arial,sans-serif"})

@app.callback(Output("content","children"),Input("tabs","value"),Input("season","value"))
def update(tab,season):
    d=df if season=="Все" else df[df.Seasons==season]
    if tab=="overview":
        # One-screen executive overview: six compact charts in a 2x3 grid.
        hourly=d.groupby("Hour",as_index=False).Rented_Bike_Count.mean()
        f_hour=px.line(hourly,x="Hour",y="Rented_Bike_Count",markers=True,
                       title="Спрос по часам",labels={"Hour":"Час","Rented_Bike_Count":"Аренды/час"})
        f_hour.update_xaxes(dtick=3)
        seasonal=d.groupby("Seasons",as_index=False).Rented_Bike_Count.mean()
        f_season=px.bar(seasonal,x="Seasons",y="Rented_Bike_Count",title="Средний спрос по сезонам",
                        labels={"Seasons":"Сезон","Rented_Bike_Count":"Аренды/час"})
        corr_cols=["Rented_Bike_Count","Temperature","Humidity","Wind_Speed","Visibility",
                   "Dew_Point_Temperature","Solar_Radiation","Rainfall","Snowfall"]
        corr=d[corr_cols].corr()[["Rented_Bike_Count"]].drop(index="Rented_Bike_Count").sort_values("Rented_Bike_Count")
        f_corr=px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                         zmin=-1,zmax=1,title="Связь факторов со спросом",
                         labels={"x":"Показатель","y":"Фактор","color":"r"})
        f_reg=go.Figure()
        f_reg.add_scatter(x=reg_actual,y=reg_pred,mode="markers",name="Прогноз",marker={"opacity":.25,"size":3})
        lim=[min(reg_actual.min(),reg_pred.min()),max(reg_actual.max(),reg_pred.max())]
        f_reg.add_scatter(x=lim,y=lim,mode="lines",name="Идеальный прогноз",line={"dash":"dash"})
        f_reg.update_layout(title=f"Регрессия · R² = {r2:.2f}",xaxis_title="Факт",yaxis_title="Прогноз")
        f_cluster=px.bar(cluster_profile,x="Cluster",y="Rented_Bike_Count",title=f"Кластеры · средний спрос (k={best_k})",
                         labels={"Cluster":"Кластер","Rented_Bike_Count":"Аренды/час"})
        if not rules_df.empty:
            top_rules=rules_df.head(6).sort_values("Lift")
            f_rules=px.bar(top_rules,x="Lift",y="Правило",orientation="h",title="Ассоциативные правила · топ-6",
                           labels={"Lift":"Lift","Правило":""})
        else:
            f_rules=go.Figure().update_layout(title="Ассоциативные правила: нет найденных правил")
        grid_style={"display":"grid","gridTemplateColumns":"repeat(3,minmax(0,1fr))",
                    "gap":"6px","alignItems":"stretch"}
        return html.Div([
            html.Div([card(f_hour,235),card(f_season,235),card(f_corr,235),
                      card(f_reg,235),card(f_cluster,235),card(f_rules,235)],style=grid_style),
        ])
    if tab=="corr":
        cols=["Rented_Bike_Count","Temperature","Humidity","Wind_Speed","Visibility","Dew_Point_Temperature","Solar_Radiation","Rainfall","Snowfall"]
        heat=px.imshow(d[cols].corr(),text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",
                       title="Корреляционная матрица Пирсона", aspect="auto")
        box=px.box(d,x="Seasons",y="Rented_Bike_Count",color="Seasons",title="Распределение аренд по сезонам")
        means=d.groupby("Seasons",as_index=False).Rented_Bike_Count.mean()
        bar=px.bar(means,x="Seasons",y="Rented_Bike_Count",title="Среднее количество аренд по сезонам")
        # Matrix takes the left half; seasonal distribution and mean are stacked on the right.
        return html.Div([
            html.Div("ANOVA по сезонам: F = 776,47; p < 0,001",
                     style={"fontSize":"11px","color":"#475467","padding":"2px 4px"}),
            html.Div([
                card(heat,455),
                html.Div([card(box,222),card(bar,222)],
                         style={"display":"grid","gridTemplateRows":"1fr 1fr","gap":"7px","minWidth":0})
            ], style={"display":"grid","gridTemplateColumns":"minmax(0,1fr) minmax(0,1fr)",
                      "gap":"7px","alignItems":"stretch"})
        ])
    if tab=="reg":
        f=go.Figure()
        f.add_scatter(x=reg_actual,y=reg_pred,mode="markers",name="Наблюдения",marker={"opacity":.35})
        lim=[min(reg_actual.min(),reg_pred.min()),max(reg_actual.max(),reg_pred.max())]
        f.add_scatter(x=lim,y=lim,mode="lines",name="Идеальное совпадение",line={"dash":"dash"})
        f.update_layout(title="Регрессия: фактические и предсказанные значения",xaxis_title="Фактические",yaxis_title="Предсказанные")
        co=px.bar(x=reg.coef_,y=reg_features,orientation="h",title="Коэффициенты линейной регрессии",labels={"x":"Коэффициент","y":"Признак"})
        return html.Div([
            html.Div([html.B(f"R² = {r2:.3f}"),"  ·  ",html.B(f"RMSE = {rmse:.2f}"),
                      "  ·  тестовая выборка"],style={"fontSize":"11px","color":"#475467","padding":"2px 4px"}),
            chart_grid([card(f,300),card(co,300)],columns=2)
        ])
    if tab=="class":
        c=px.imshow(cm,text_auto=True,x=labels,y=labels,color_continuous_scale="Blues",title="Матрица ошибок Random Forest",
                    labels={"x":"Предсказанный класс","y":"Фактический класс"})
        im=px.bar(importance.sort_values("Важность"),x="Важность",y="Признак",orientation="h",title="Важность 12 признаков")
        return html.Div([
            html.Div(f"Accuracy = {accuracy:.1%}  ·  Границы: низкий ≤ {q1:.0f}; средний ≤ {q2:.0f}; высокий > {q2:.0f}",
                     style={"fontSize":"11px","color":"#475467","padding":"2px 4px"}),
            chart_grid([card(c,300),card(im,300)],columns=2)
        ])
    if tab=="cluster":
        sc=px.scatter(cluster_plot,x="PC1",y="PC2",color="Кластер",hover_data=["Аренды"],title=f"K-Means, проекция PCA (k={best_k})")
        prof=px.bar(cluster_profile,x="Cluster",y="Rented_Bike_Count",title="Среднее количество аренд по кластерам")
        ss=px.line(x=list(sil.keys()),y=list(sil.values()),markers=True,title="Выбор числа кластеров по коэффициенту силуэта",
                   labels={"x":"Число кластеров","y":"Silhouette"})
        return html.Div([
            html.Div(f"Кластеров: {best_k}  ·  Silhouette = {sil[best_k]:.4f}",
                     style={"fontSize":"11px","color":"#475467","padding":"2px 4px"}),
            html.Div([
                card(sc,455),
                html.Div([card(prof,222),card(ss,222)],
                         style={"display":"grid","gridTemplateRows":"1fr 1fr","gap":"7px","minWidth":0})
            ], style={"display":"grid","gridTemplateColumns":"minmax(0,1.15fr) minmax(0,0.85fr)",
                      "gap":"7px","alignItems":"stretch"})
        ])
    if tab=="rules":
        if rules_df.empty: return html.P("Правила не найдены при заданных порогах.")
        top=rules_df.head(15)
        b=px.bar(top.sort_values("Lift"),x="Lift",y="Правило",orientation="h",title="Топ-15 ассоциативных правил по Lift")
        s=px.scatter(rules_df,x="Support",y="Confidence",color="Lift",size="Support",hover_name="Правило",
                     title="Support, Confidence и Lift")
        return html.Div([
            html.Div(f"Правил: {len(rules_df)}  ·  min Support = 0,05  ·  min Confidence = 0,35",
                     style={"fontSize":"11px","color":"#475467","padding":"2px 4px"}),
            chart_grid([card(b,330),card(s,330)],columns=2),
            html.Div("Support — доля наблюдений с правилом; Confidence — вероятность следствия при условии; Lift > 1 — положительная ассоциация, но не причинность.",
                     style={"fontSize":"10px","color":"#667085","padding":"2px 4px"})
        ])
    if tab=="time":
        daily=d.groupby("Date",as_index=False).Rented_Bike_Count.sum().sort_values("Date")
        daily["Среднее за 7 дней"]=daily.Rented_Bike_Count.rolling(7,min_periods=1).mean()
        f=go.Figure()
        f.add_scatter(x=daily.Date,y=daily.Rented_Bike_Count,mode="lines",name="Сумма за день",opacity=.4)
        f.add_scatter(x=daily.Date,y=daily["Среднее за 7 дней"],mode="lines",name="Скользящее среднее за 7 дней")
        f.update_layout(title="Динамика ежедневного количества аренд",xaxis_title="Дата",yaxis_title="Количество аренд")
        return html.Div([
            html.Div(f"Дней в периоде: {len(daily)}  ·  Сглаживание: скользящее среднее за 7 дней",
                     style={"fontSize":"11px","color":"#475467","padding":"2px 4px"}),
            card(f,330)
        ])
    return html.P("Выберите раздел.")

if __name__=="__main__":
    print("Дашборд запущен: http://127.0.0.1:8050")
    app.run(debug=False,host="127.0.0.1",port=8050)
