from dash import dcc, html
import plotly.express as px
import plotly.graph_objects as go

from analytics import WEATHER_COLS


def card(fig, height=260):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=38, r=12, t=34, b=32),
        title_font_size=13,
        font=dict(size=9),
        legend=dict(font=dict(size=9)),
    )
    return html.Div(
        dcc.Graph(figure=fig, config={"displayModeBar": False, "responsive": True}),
        style={
            "background": "white",
            "padding": "2px",
            "borderRadius": "7px",
            "border": "1px solid #e3e7ef",
            "minWidth": 0,
            "overflow": "hidden",
        },
    )


def chart_grid(children, columns=2):
    return html.Div(
        children,
        style={
            "display": "grid",
            "gridTemplateColumns": f"repeat({columns},minmax(0,1fr))",
            "gap": "7px",
            "alignItems": "stretch",
        },
    )


def render_overview(d, res):
    hourly = d.groupby("Hour", as_index=False).Rented_Bike_Count.mean()
    f_hour = px.line(
        hourly, x="Hour", y="Rented_Bike_Count", markers=True,
        title="Спрос по часам", labels={"Hour": "Час", "Rented_Bike_Count": "Аренды/час"}
    )
    f_hour.update_xaxes(dtick=3)

    seasonal = d.groupby("Seasons", as_index=False).Rented_Bike_Count.mean()
    f_season = px.bar(
        seasonal, x="Seasons", y="Rented_Bike_Count",
        title="Средний спрос по сезонам", labels={"Seasons": "Сезон", "Rented_Bike_Count": "Аренды/час"}
    )

    corr = d[WEATHER_COLS].corr()[["Rented_Bike_Count"]].drop(index="Rented_Bike_Count").sort_values("Rented_Bike_Count")
    f_corr = px.imshow(
        corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, title="Связь факторов со спросом",
        labels={"x": "Показатель", "y": "Фактор", "color": "r"}
    )

    reg = res["reg"]
    f_reg = go.Figure()
    f_reg.add_scatter(x=reg["actual"], y=reg["pred"], mode="markers", name="Прогноз", marker={"opacity": 0.25, "size": 3})
    lim = [min(reg["actual"].min(), reg["pred"].min()), max(reg["actual"].max(), reg["pred"].max())]
    f_reg.add_scatter(x=lim, y=lim, mode="lines", name="Идеальный прогноз", line={"dash": "dash"})
    f_reg.update_layout(title=f"Регрессия · R² = {reg['r2']:.2f}", xaxis_title="Факт", yaxis_title="Прогноз")

    cl = res["cluster"]
    f_cluster = px.bar(
        cl["profile"], x="Cluster", y="Rented_Bike_Count",
        title=f"Кластеры · средний спрос (k={cl['best_k']})",
        labels={"Cluster": "Кластер", "Rented_Bike_Count": "Аренды/час"}
    )

    rules_df = res["rules"]
    if not rules_df.empty:
        top_rules = rules_df.head(6).sort_values("Lift")
        f_rules = px.bar(
            top_rules, x="Lift", y="Правило", orientation="h",
            title="Ассоциативные правила · топ-6", labels={"Lift": "Lift", "Правило": ""}
        )
    else:
        f_rules = go.Figure().update_layout(title="Ассоциативные правила: нет найденных правил")

    grid_style = {
        "display": "grid",
        "gridTemplateColumns": "repeat(3,minmax(0,1fr))",
        "gap": "6px",
        "alignItems": "stretch",
    }
    return html.Div([
        html.Div(
            [card(f_hour, 235), card(f_season, 235), card(f_corr, 235),
             card(f_reg, 235), card(f_cluster, 235), card(f_rules, 235)],
            style=grid_style,
        )
    ])


def render_corr(d, res):
    heat = px.imshow(
        d[WEATHER_COLS].corr(), text_auto=".2f", zmin=-1, zmax=1,
        color_continuous_scale="RdBu_r", title="Корреляционная матрица Пирсона", aspect="auto"
    )
    box = px.box(d, x="Seasons", y="Rented_Bike_Count", color="Seasons", title="Распределение аренд по сезонам")
    means = d.groupby("Seasons", as_index=False).Rented_Bike_Count.mean()
    bar = px.bar(means, x="Seasons", y="Rented_Bike_Count", title="Среднее количество аренд по сезонам")

    return html.Div([
        html.Div(
            "ANOVA по сезонам: F = 776,47; p < 0,001",
            style={"fontSize": "11px", "color": "#475467", "padding": "2px 4px"},
        ),
        html.Div(
            [
                card(heat, 455),
                html.Div(
                    [card(box, 222), card(bar, 222)],
                    style={"display": "grid", "gridTemplateRows": "1fr 1fr", "gap": "7px", "minWidth": 0},
                ),
            ],
            style={
                "display": "grid",
                "gridTemplateColumns": "minmax(0,1fr) minmax(0,1fr)",
                "gap": "7px",
                "alignItems": "stretch",
            },
        ),
    ])


def render_reg(d, res):
    reg = res["reg"]
    f = go.Figure()
    f.add_scatter(x=reg["actual"], y=reg["pred"], mode="markers", name="Наблюдения", marker={"opacity": 0.35})
    lim = [min(reg["actual"].min(), reg["pred"].min()), max(reg["actual"].max(), reg["pred"].max())]
    f.add_scatter(x=lim, y=lim, mode="lines", name="Идеальное совпадение", line={"dash": "dash"})
    f.update_layout(
        title="Регрессия: фактические и предсказанные значения",
        xaxis_title="Фактические",
        yaxis_title="Предсказанные",
    )
    co = px.bar(
        x=reg["model"].coef_, y=reg["features"], orientation="h",
        title="Коэффициенты линейной регрессии", labels={"x": "Коэффициент", "y": "Признак"}
    )
    return html.Div([
        html.Div(
            [html.B(f"R² = {reg['r2']:.3f}"), "  ·  ", html.B(f"RMSE = {reg['rmse']:.2f}"), "  ·  тестовая выборка"],
            style={"fontSize": "11px", "color": "#475467", "padding": "2px 4px"},
        ),
        chart_grid([card(f, 300), card(co, 300)], columns=2),
    ])


def render_class(d, res):
    clf = res["clf"]
    c = px.imshow(
        clf["cm"], text_auto=True, x=clf["labels"], y=clf["labels"],
        color_continuous_scale="Blues", title="Матрица ошибок Random Forest",
        labels={"x": "Предсказанный класс", "y": "Фактический класс"}
    )
    im = px.bar(
        clf["importance"].sort_values("Важность"), x="Важность", y="Признак",
        orientation="h", title="Важность 12 признаков"
    )
    return html.Div([
        html.Div(
            f"Accuracy = {clf['accuracy']:.1%}  ·  Границы: низкий ≤ {clf['q1']:.0f}; средний ≤ {clf['q2']:.0f}; высокий > {clf['q2']:.0f}",
            style={"fontSize": "11px", "color": "#475467", "padding": "2px 4px"},
        ),
        chart_grid([card(c, 300), card(im, 300)], columns=2),
    ])


def render_cluster(d, res):
    cl = res["cluster"]
    best_k = cl["best_k"]
    sc = px.scatter(
        cl["plot"], x="PC1", y="PC2", color="Кластер",
        hover_data=["Аренды"], title=f"K-Means, проекция PCA (k={best_k})"
    )
    prof = px.bar(cl["profile"], x="Cluster", y="Rented_Bike_Count", title="Среднее количество аренд по кластерам")
    ss = px.line(
        x=list(cl["sil"].keys()), y=list(cl["sil"].values()), markers=True,
        title="Выбор числа кластеров по коэффициенту силуэта",
        labels={"x": "Число кластеров", "y": "Silhouette"}
    )
    return html.Div([
        html.Div(
            f"Кластеров: {best_k}  ·  Silhouette = {cl['sil'][best_k]:.4f}",
            style={"fontSize": "11px", "color": "#475467", "padding": "2px 4px"},
        ),
        html.Div(
            [
                card(sc, 455),
                html.Div(
                    [card(prof, 222), card(ss, 222)],
                    style={"display": "grid", "gridTemplateRows": "1fr 1fr", "gap": "7px", "minWidth": 0},
                ),
            ],
            style={
                "display": "grid",
                "gridTemplateColumns": "minmax(0,1.15fr) minmax(0,0.85fr)",
                "gap": "7px",
                "alignItems": "stretch",
            },
        ),
    ])


def render_rules(d, res):
    rules_df = res["rules"]
    if rules_df.empty:
        return html.P("Правила не найдены при заданных порогах.")

    top = rules_df.head(15)
    b = px.bar(top.sort_values("Lift"), x="Lift", y="Правило", orientation="h", title="Топ-15 ассоциативных правил по Lift")
    s = px.scatter(
        rules_df, x="Support", y="Confidence", color="Lift", size="Support",
        hover_name="Правило", title="Support, Confidence и Lift"
    )
    return html.Div([
        html.Div(
            f"Правил: {len(rules_df)}  ·  min Support = 0,05  ·  min Confidence = 0,35",
            style={"fontSize": "11px", "color": "#475467", "padding": "2px 4px"},
        ),
        chart_grid([card(b, 330), card(s, 330)], columns=2),
        html.Div(
            "Support — доля наблюдений с правилом; Confidence — вероятность следствия при условии; Lift > 1 — положительная ассоциация, но не причинность.",
            style={"fontSize": "10px", "color": "#667085", "padding": "2px 4px"},
        ),
    ])


def render_time(d, res):
    daily = d.groupby("Date", as_index=False).Rented_Bike_Count.sum().sort_values("Date")
    daily["Среднее за 7 дней"] = daily.Rented_Bike_Count.rolling(7, min_periods=1).mean()
    f = go.Figure()
    f.add_scatter(x=daily.Date, y=daily.Rented_Bike_Count, mode="lines", name="Сумма за день", opacity=0.4)
    f.add_scatter(x=daily.Date, y=daily["Среднее за 7 дней"], mode="lines", name="Скользящее среднее за 7 дней")
    f.update_layout(title="Динамика ежедневного количества аренд", xaxis_title="Дата", yaxis_title="Количество аренд")
    return html.Div([
        html.Div(
            f"Дней в периоде: {len(daily)}  ·  Сглаживание: скользящее среднее за 7 дней",
            style={"fontSize": "11px", "color": "#475467", "padding": "2px 4px"},
        ),
        card(f, 330),
    ])


TAB_BUILDERS = {
    "overview": render_overview,
    "corr": render_corr,
    "reg": render_reg,
    "class": render_class,
    "cluster": render_cluster,
    "rules": render_rules,
    "time": render_time,
}
