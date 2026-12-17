from dash import Dash, Input, Output, dcc, html

from analytics import RESULTS
from charts import TAB_BUILDERS

df = RESULTS["df"]
kpi = RESULTS["kpi"]
accuracy = RESULTS["clf"]["accuracy"]

app = Dash(__name__)
app.title = "МАД — ЛР7"

BG = "#f3f5fa"
BLUE = "#203b70"
TAB_STYLE = {"padding": "7px 5px", "fontSize": "12px"}

app.layout = html.Div(
    [
        # Шапка
        html.Div(
            [
                html.Div(
                    [
                        html.Div("МАД · ЛР №7", style={"color": "#cbd8f5", "fontSize": "10px", "whiteSpace": "nowrap"}),
                        html.H1("Seoul Bike Sharing", style={"color": "white", "fontSize": "20px", "margin": "0", "whiteSpace": "nowrap"}),
                        html.Div(
                            f"{df.Date.min():%d.%m.%Y} — {df.Date.max():%d.%m.%Y} · {len(df):,} наблюдений".replace(",", " "),
                            style={"color": "#dbe4f5", "fontSize": "10px", "whiteSpace": "nowrap"},
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center", "gap": "11px", "flexWrap": "wrap", "minWidth": "260px"},
                ),
                html.Div(
                    [
                        html.Div([html.Span("Всего аренд ", style={"color": "#dbe4f5"}), html.B(f"{kpi['total']:,}".replace(",", " "))]),
                        html.Div([html.Span("Среднее ", style={"color": "#dbe4f5"}), html.B(f"{kpi['mean_hour']:.1f}/ч")]),
                        html.Div([html.Span("Пик ", style={"color": "#dbe4f5"}), html.B(f"{kpi['peak_hour']:02d}:00")]),
                        html.Div([html.Span("Лучший сезон ", style={"color": "#dbe4f5"}), html.B(str(kpi["best_season"]))]),
                        html.Div([html.Span("Accuracy ", style={"color": "#dbe4f5"}), html.B(f"{accuracy:.1%}")]),
                    ],
                    style={
                        "display": "flex",
                        "alignItems": "center",
                        "justifyContent": "flex-end",
                        "gap": "clamp(8px,1.3vw,20px)",
                        "flexWrap": "wrap",
                        "fontSize": "11px",
                        "color": "white",
                        "flex": "1",
                        "minWidth": "350px",
                    },
                ),
            ],
            style={
                "background": BLUE,
                "padding": "8px 14px",
                "borderRadius": "9px",
                "marginBottom": "5px",
                "display": "flex",
                "alignItems": "center",
                "justifyContent": "space-between",
                "gap": "12px",
                "flexWrap": "wrap",
            },
        ),
        # Панель фильтра
        html.Div(
            [
                html.Label("Сезон", style={"fontSize": "11px", "fontWeight": "bold", "whiteSpace": "nowrap"}),
                dcc.Dropdown(
                    id="season",
                    options=[{"label": "Все сезоны", "value": "Все"}]
                    + [{"label": s, "value": s} for s in sorted(df.Seasons.unique())],
                    value="Все",
                    clearable=False,
                    style={"width": "145px", "fontSize": "11px", "minHeight": "28px"},
                ),
                html.Div("Обзор · 6 ключевых результатов", style={"fontSize": "10px", "color": "#667085", "marginLeft": "auto"}),
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "gap": "7px",
                "background": "white",
                "padding": "3px 8px",
                "borderRadius": "7px",
                "marginBottom": "4px",
            },
        ),
        # Вкладки
        dcc.Tabs(
            id="tabs",
            value="overview",
            children=[
                dcc.Tab(label="Обзор", value="overview", style=TAB_STYLE),
                dcc.Tab(label="Корреляции и ANOVA", value="corr", style=TAB_STYLE),
                dcc.Tab(label="Регрессия и PCA", value="reg", style=TAB_STYLE),
                dcc.Tab(label="Классификация", value="class", style=TAB_STYLE),
                dcc.Tab(label="Кластеризация", value="cluster", style=TAB_STYLE),
                dcc.Tab(label="Ассоциативные правила", value="rules", style=TAB_STYLE),
                dcc.Tab(label="Временной ряд", value="time", style=TAB_STYLE),
            ],
        ),
        html.Div(id="content", style={"paddingTop": "5px"}),
        html.Div(
            "Источник: Seoul Bike Sharing Dataset · Python, Plotly, Dash",
            style={"textAlign": "center", "color": "#667085", "fontSize": "11px", "padding": "5px"},
        ),
    ],
    style={"maxWidth": "1800px", "margin": "auto", "padding": "5px", "background": BG, "fontFamily": "Arial,sans-serif"},
)


@app.callback(Output("content", "children"), Input("tabs", "value"), Input("season", "value"))
def update(tab, season):
    d = df if season == "Все" else df[df.Seasons == season]
    builder = TAB_BUILDERS.get(tab)
    if builder:
        return builder(d, RESULTS)
    return html.P("Выберите раздел.")


if __name__ == "__main__":
    print("Дашборд запущен: http://127.0.0.2:8050")
    app.run(debug=False, host="127.0.0.2", port=8050)
