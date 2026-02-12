# dashboard/layout.py
from typing import List, Optional
from dash import html, dcc

def create_layout(models: Optional[List[str]] = None):
    models = models or []
    return html.Div(
        [
            html.H2("RL Portfolio Dashboard — Base Skeleton"),

            html.Label("Select Model"),
            dcc.Dropdown(
                id="model-selector",
                options=[],   # populated from backend
                value=None,
                placeholder="Choose a model",
                clearable=False,
                style={"width": "80%"}
            ),

            html.Br(),

html.Label("Select Strategy"),
dcc.Dropdown(
    id="strategy-selector",
    options=[
        {"label": "RL Model", "value": "rl"},
        {"label": "Equal Weight", "value": "equal_weight"},
        {"label": "Buy & Hold", "value": "buy_hold"},
    ],
    value="rl",  # default
    clearable=False,
),


            html.Br(),

            html.Button("Load Data", id="load-btn", n_clicks=0),
            html.Button("Run Inference", id="run-inference-btn", n_clicks=0, style={"marginLeft": "10px"}),

            html.Br(), html.Br(),

            # text output
            html.Div(id="output-area", children="Awaiting interaction...", style={"whiteSpace": "pre-wrap", "fontFamily": "monospace"}),

            html.Br(),

            # metric chart
            dcc.Graph(
            id="metric-graph",
            style={"height": "70vh"},
            config={"displayModeBar": False}
            ),

            # allocation stacked area chart (new)
            dcc.Graph(id="alloc-chart",  style={"height": "100vh"}),

            dcc.Graph(id="benchmark-graph", style={"height": "100vh"}),


            # one-shot interval to populate dropdown
            dcc.Interval(id="init-interval", interval=500, n_intervals=0, max_intervals=1),

        ],
        style={"padding": "20px"}
    )
