"""Comparative analysis tab: helpers and callbacks for the X-Y metric comparison view."""

import hashlib
import re
from typing import Any, Optional

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dcc, html

from backend.formatting import (
    format_metric_choice_label,
    get_bytes_tickvals_ticktext,
    shared_xy_axis_dtick,
    shared_xy_axis_range,
)
from backend.metrics import (
    base_metric_from_id,
    derived_metric_ids,
    filter_process_metric_ids,
    get_metric_unit,
    is_cumulative_xy_pair,
    is_memory_metric,
    same_physical_xy_unit,
)
from backend.transforms import (
    comparative_download_table,
    comparative_metric_ids,
    comparative_xy_frame,
    filter_to_time_range,
)
from frontend.app import app
from frontend.cache import df_from_store
from frontend.figures import build_metric_trace_configs
from frontend.helpers import ensure_timestamp_datetime, parse_process_time_range_store
from frontend.layout import (
    PLOT_PREPARING_HIDDEN,
    PLOT_PREPARING_VISIBLE,
    empty_comparative_content,
    plot_preparing_overlay,
    tab_body_action,
)
from frontend.style import (
    CARD_STYLE,
    DROPDOWN_STYLE,
    apply_figure_theme,
    device_class_chip,
    device_class_inline_name,
    device_class_key,
    device_class_tag_html,
    empty_theme_figure,
)
from palette import plot_pair_colors

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_metric_ids(processed_df_data: Any, process_time_range: Any) -> list[str]:
    """Reconstruct dataframe and call backend to get metric IDs."""
    if not processed_df_data or not process_time_range:
        return []
    df_processed = df_from_store(processed_df_data)
    ensure_timestamp_datetime(df_processed)
    proc_start, proc_end = parse_process_time_range_store(process_time_range)
    return comparative_metric_ids(df_processed, proc_start, proc_end)


# Dash 4 dropdowns index every substring of each option's value and text label.
# With ~2000 long metric ids that froze the page for seconds, so options carry a
# short key, a display-only label, and search text split into words.
_METRIC_BY_KEY: dict[str, str] = {}
_SEARCH_SEPARATORS = re.compile(r"[\s_=,:;()\[\]/]+")


def metric_key(metric_id: str) -> str:
    """Short stable dropdown value for a metric id (Braille cells, which nobody types in a search)."""
    digest = hashlib.blake2s(str(metric_id).encode(), digest_size=6).digest()
    key = "".join(chr(0x2800 + byte) for byte in digest)
    _METRIC_BY_KEY[key] = str(metric_id)
    return key


def metric_from_key(key: Any) -> Optional[str]:
    """Metric id for a dropdown value, or None when the key is unknown."""
    return _METRIC_BY_KEY.get(key) if isinstance(key, str) else None


def comparative_metric_option(metric_id: str, *, derived: bool = False) -> dict:
    label = format_metric_choice_label(metric_id, derived=derived)
    return {
        "label": html.Span(label),
        "value": metric_key(metric_id),
        "search": _SEARCH_SEPARATORS.sub(" ", label).strip(),
    }


def pick_xy_values(filtered: list[str], cur_x: Any, cur_y: Any) -> tuple[Any, Any]:
    """Pick valid X/Y dropdown values, preserving current selection when possible."""
    if not filtered:
        return None, None
    if len(filtered) == 1:
        return filtered[0], filtered[0]
    x_val = cur_x if cur_x in filtered else filtered[0]
    others = [m for m in filtered if m != x_val]
    y_val = cur_y if cur_y in others else others[0]
    return x_val, y_val


def comparative_timeseries_trace_configs(
    df_series: pd.DataFrame,
    metric_id: str,
    name: str,
    color: str,
    yaxis: str,
    line_dash: str = "solid",
) -> list[dict]:
    """Build dual-axis traces using the shared metric rendering policy."""
    return build_metric_trace_configs(
        df_series,
        metric_id,
        color=color,
        name=name,
        show_default_markers=False,
        fill_to_zero=False,
        yaxis=yaxis,
        line_dash=line_dash,
    )


COMPARATIVE_PLOT_AREA_CLASS = "comparative-plot-area"
EQUAL_XY_PLOT_AREA_CLASS = f"{COMPARATIVE_PLOT_AREA_CLASS} equal-xy"


def comparative_plot_area_class(equal_xy: bool) -> str:
    """Square the graph widget when X-Y must stay 1:1; otherwise fill the card."""
    return EQUAL_XY_PLOT_AREA_CLASS if equal_xy else COMPARATIVE_PLOT_AREA_CLASS


def comparative_series_legend(items: list[dict] | None):
    """Line swatch in the curve color, then the tagged metric name."""
    if not items:
        return None
    rows = []
    for item in items:
        rows.append(
            html.Span(
                [
                    html.Span(
                        className="comparative-legend-swatch",
                        style={"background": item["line"]},
                    ),
                    html.Span(item["name"], className="comparative-legend-label"),
                ],
                className="comparative-legend-item",
            )
        )
    return html.Div(rows, className="comparative-series-legend")


def comparative_plot_title(prefix: str, left_name, right_name):
    """One centered line for ``#ps-xy-title``. Double spaces stay inside the wrapper."""
    return html.Span(
        [html.Span(f"{prefix}:  "), *left_name, html.Span("  vs  "), *right_name],
        className="comparative-plot-title-text",
    )


def comparative_plot_message(text: str) -> str:
    """Status line in the same slot as the plot heading."""
    return text


def apply_equal_xy_scale(
    fig: go.Figure,
    dfxy: pd.DataFrame,
    x_metric_id: str,
    y_metric_id: str,
    *,
    include_zero: bool,
) -> bool:
    """Share numeric limits and tick steps when X and Y are the same physical unit.

    The dashboard sizes the graph as the largest square that fits the card, so
    one unit is the same length on both axes without Plotly letterboxing the
    plot inside a wide figure.
    """
    if not same_physical_xy_unit(x_metric_id, y_metric_id):
        return False
    shared = shared_xy_axis_range(dfxy["x"], dfxy["y"], include_zero=include_zero)
    if shared is None:
        return False
    lo, hi = shared
    axis_lock: dict[str, Any] = {"range": [lo, hi], "autorange": False}
    if is_memory_metric(x_metric_id) or is_memory_metric(y_metric_id):
        tickvals, ticktext = get_bytes_tickvals_ticktext(lo, hi, num_ticks=5)
        axis_lock["tickvals"] = tickvals
        axis_lock["ticktext"] = ticktext
    else:
        axis_lock["dtick"] = shared_xy_axis_dtick(lo, hi)
    fig.update_xaxes(**axis_lock)
    fig.update_yaxes(**axis_lock)
    fig.update_layout(margin=dict(l=56, r=16, t=16, b=52))
    return True


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


# Build comparative tab
@app.callback(
    Output("comparative-content", "children"),
    Input("results-tabs", "value"),
    Input("processed-df-store", "data"),
    Input("process-time-range-store", "data"),
    Input("tab-prefetch-store", "data"),
    State("comparative-content", "children"),
    State("theme-switch", "value"),
)
def build_comparative_tab(
    tab_value, processed_df_data, process_time_range, _prefetch, current_children, use_light_mode
):
    action = tab_body_action(ctx.triggered_id, tab_value, "comparative-tab", current_children)
    if action == "keep":
        return dash.no_update
    if not processed_df_data or not process_time_range:
        return empty_comparative_content(settled=True)
    if action == "empty":
        return empty_comparative_content()

    metric_ids = _resolve_metric_ids(processed_df_data, process_time_range)
    if len(metric_ids) < 2:
        return empty_comparative_content(
            "Need at least 2 metrics inside process window.",
            settled=True,
        )

    derived_ids = derived_metric_ids(df_from_store(processed_df_data))
    metric_options = [comparative_metric_option(m, derived=m in derived_ids) for m in metric_ids]

    return dbc.Card(
        [
            dbc.CardBody(
                [
                    html.Div(
                        [
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Div(
                                                [
                                                    html.Label(
                                                        "Metric 1 (X-axis / Left Y-axis):",
                                                        style={
                                                            "color": "var(--app-text)",
                                                            "fontWeight": "600",
                                                            "fontSize": "1rem",
                                                        },
                                                    ),
                                                    html.Span(
                                                        id="ps-xmetric-device-chip", className="device-class-chip"
                                                    ),
                                                ],
                                                style={"display": "flex", "alignItems": "center", "gap": "8px"},
                                            ),
                                            html.Div(
                                                dcc.Dropdown(
                                                    id="ps-xmetric-dropdown",
                                                    options=metric_options,
                                                    value=metric_key(metric_ids[0]),
                                                    clearable=False,
                                                    persistence=True,
                                                    className="dark-dropdown",
                                                    style=DROPDOWN_STYLE,
                                                ),
                                                id="ps-xmetric-dropdown-wrap",
                                                className="comparative-metric-dropdown-wrap",
                                                title=str(metric_ids[0]),
                                            ),
                                        ],
                                        width=12,
                                        lg=6,
                                        className="mb-3",
                                    ),
                                    dbc.Col(
                                        [
                                            html.Div(
                                                [
                                                    html.Label(
                                                        "Metric 2 (Y-axis / Right Y-axis):",
                                                        style={
                                                            "color": "var(--app-text)",
                                                            "fontWeight": "600",
                                                            "fontSize": "1rem",
                                                        },
                                                    ),
                                                    html.Span(
                                                        id="ps-ymetric-device-chip", className="device-class-chip"
                                                    ),
                                                ],
                                                style={"display": "flex", "alignItems": "center", "gap": "8px"},
                                            ),
                                            html.Div(
                                                dcc.Dropdown(
                                                    id="ps-ymetric-dropdown",
                                                    options=metric_options,
                                                    value=metric_key(metric_ids[1]),
                                                    clearable=False,
                                                    persistence=True,
                                                    className="dark-dropdown",
                                                    style=DROPDOWN_STYLE,
                                                ),
                                                id="ps-ymetric-dropdown-wrap",
                                                className="comparative-metric-dropdown-wrap",
                                                title=str(metric_ids[1]),
                                            ),
                                        ],
                                        width=12,
                                        lg=6,
                                        className="mb-3",
                                    ),
                                ]
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            dbc.Checklist(
                                                id="comparative-process-only-toggle",
                                                options=[{"label": " Process metrics only", "value": "process_only"}],
                                                value=[],
                                                inline=True,
                                                style={"color": "var(--app-text)", "fontSize": "0.9rem"},
                                                inputStyle={"marginRight": "8px"},
                                            ),
                                        ],
                                        width=12,
                                        className="mb-2",
                                    ),
                                ],
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [html.Div(id="comparative-mode-info", style={"marginBottom": "10px"})],
                                        width=12,
                                        lg=8,
                                        className="mb-2",
                                    ),
                                    dbc.Col(
                                        [
                                            dbc.Checklist(
                                                id="scatter-toggle",
                                                options=[
                                                    {
                                                        "label": " Show Scatter Plot (X-Y relationship)",
                                                        "value": "scatter",
                                                    }
                                                ],
                                                value=[],
                                                inline=True,
                                                style={"color": "var(--app-text)", "fontSize": "0.9rem"},
                                                inputStyle={"marginRight": "8px"},
                                            ),
                                        ],
                                        width=12,
                                        lg=4,
                                        className="mb-2",
                                        style={"textAlign": "right"},
                                    ),
                                ],
                            ),
                        ],
                        className="comparative-controls",
                    ),
                    html.Div(
                        device_class_key(use_light_mode=bool(use_light_mode)),
                        id="comparative-device-key",
                        className="device-class-key comparative-device-key",
                    ),
                    html.Div(id="ps-xy-title", className="comparative-plot-title"),
                    html.Div(
                        [
                            html.Div(
                                dcc.Graph(
                                    id="ps-xy-graph",
                                    figure=empty_theme_figure(bool(use_light_mode)),
                                    style={"height": "100%", "width": "100%"},
                                    config={"responsive": True, "displaylogo": False},
                                ),
                                id="comparative-plot-area",
                                className=COMPARATIVE_PLOT_AREA_CLASS,
                            ),
                            plot_preparing_overlay("comparative-plot-preparing"),
                        ],
                        className="plot-area-with-preparing comparative-plot-shell",
                    ),
                    html.Div(id="comparative-series-legend"),
                    html.Div(
                        [
                            dbc.Button(
                                "\U0001f4e5 Download CSV",
                                id="xy-download-btn",
                                n_clicks=0,
                                color="primary",
                                size="sm",
                            ),
                            dcc.Download(id="xy-download"),
                        ],
                        className="comparative-download",
                    ),
                ],
                style={"backgroundColor": "var(--app-card-bg)"},
                className="viewport-card-body comparative-card-body",
            )
        ],
        style=CARD_STYLE,
        className="viewport-card comparative-card",
    )


@app.callback(
    Output("ps-xmetric-device-chip", "children"),
    Output("ps-xmetric-device-chip", "className"),
    Output("ps-xmetric-device-chip", "style"),
    Output("ps-ymetric-device-chip", "children"),
    Output("ps-ymetric-device-chip", "className"),
    Output("ps-ymetric-device-chip", "style"),
    Output("ps-xmetric-dropdown-wrap", "title"),
    Output("ps-ymetric-dropdown-wrap", "title"),
    Input("ps-xmetric-dropdown", "value"),
    Input("ps-ymetric-dropdown", "value"),
    Input("theme-switch", "value"),
)
def update_comparative_device_chips(x_key, y_key, use_light_mode):
    x_metric_id, y_metric_id = metric_from_key(x_key), metric_from_key(y_key)
    x_chip = device_class_chip(x_metric_id, use_light_mode=bool(use_light_mode))
    y_chip = device_class_chip(y_metric_id, use_light_mode=bool(use_light_mode))
    x_title = str(x_metric_id) if x_metric_id else ""
    y_title = str(y_metric_id) if y_metric_id else ""
    return (
        x_chip.children,
        x_chip.className,
        x_chip.style,
        y_chip.children,
        y_chip.className,
        y_chip.style,
        x_title,
        y_title,
    )


@app.callback(
    Output("comparative-device-key", "children"),
    Input("theme-switch", "value"),
    prevent_initial_call=True,
)
def update_comparative_device_key(use_light_mode):
    return device_class_key(use_light_mode=bool(use_light_mode))


# Mode info
@app.callback(
    Output("comparative-mode-info", "children"),
    Input("ps-xmetric-dropdown", "value"),
    Input("ps-ymetric-dropdown", "value"),
    prevent_initial_call=True,
)
def update_comparative_mode_info(x_key, y_key):
    """Show info about which visualization mode will be used."""
    x_metric_id, y_metric_id = metric_from_key(x_key), metric_from_key(y_key)
    if not x_metric_id or not y_metric_id:
        return html.Span("")

    mode = "Cumulative X-Y Plot" if is_cumulative_xy_pair(x_metric_id, y_metric_id) else "Dual Y-Axis Time Series"
    return html.Div(
        [
            html.Span("Visualization Mode: ", style={"fontWeight": "600"}),
            html.Span(mode, style={"fontWeight": "600"}),
        ],
        style={"color": "var(--app-text)"},
    )


# Metric dropdowns
@app.callback(
    Output("ps-xmetric-dropdown", "options"),
    Output("ps-xmetric-dropdown", "value"),
    Output("ps-ymetric-dropdown", "options"),
    Output("ps-ymetric-dropdown", "value"),
    Input("comparative-process-only-toggle", "value"),
    Input("results-tabs", "value"),
    Input("processed-df-store", "data"),
    Input("process-time-range-store", "data"),
    State("ps-xmetric-dropdown", "value"),
    State("ps-ymetric-dropdown", "value"),
)
def update_comparative_metric_dropdowns(
    process_only_toggle, tab_value, processed_df_data, process_time_range, cur_x, cur_y
):
    """Filter comparative X/Y metric lists to process-attributed series when requested."""
    if tab_value != "comparative-tab":
        raise dash.exceptions.PreventUpdate

    all_ids = _resolve_metric_ids(processed_df_data, process_time_range)
    if len(all_ids) < 2:
        raise dash.exceptions.PreventUpdate

    process_only = bool(process_only_toggle and "process_only" in process_only_toggle)
    filtered = filter_process_metric_ids(all_ids, process_only)

    dfp = df_from_store(processed_df_data)
    derived_ids = derived_metric_ids(dfp)
    opts = [comparative_metric_option(m, derived=m in derived_ids) for m in filtered]
    x_val, y_val = pick_xy_values(filtered, metric_from_key(cur_x), metric_from_key(cur_y))
    return opts, metric_key(x_val), opts, metric_key(y_val)


# X-Y plot
@app.callback(
    Output("ps-xy-graph", "figure"),
    Output("comparative-plot-area", "className"),
    Output("ps-xy-title", "children"),
    Output("comparative-series-legend", "children"),
    Input("ps-xmetric-dropdown", "value"),
    Input("ps-ymetric-dropdown", "value"),
    Input("scatter-toggle", "value"),
    State("theme-switch", "value"),
    State("processed-df-store", "data"),
    State("process-time-range-store", "data"),
    running=[
        (
            Output("comparative-plot-preparing", "style"),
            PLOT_PREPARING_VISIBLE,
            PLOT_PREPARING_HIDDEN,
        ),
    ],
    prevent_initial_call=True,
)
def render_comparative_xy_plot(x_key, y_key, scatter_toggle, use_light_mode, processed_df_data, process_time_range):
    fig, title = update_process_xy_plot(
        metric_from_key(x_key),
        metric_from_key(y_key),
        scatter_toggle,
        use_light_mode,
        processed_df_data,
        process_time_range,
    )
    meta = fig.layout.meta or {}
    equal_xy = bool(meta.get("equal_xy") if isinstance(meta, dict) else getattr(meta, "equal_xy", False))
    legend_items = meta.get("series_legend") if isinstance(meta, dict) else getattr(meta, "series_legend", None)
    return fig, comparative_plot_area_class(equal_xy), title, comparative_series_legend(legend_items)


def update_process_xy_plot(
    x_metric_id, y_metric_id, scatter_toggle, use_light_mode, processed_df_data, process_time_range
):
    fig = go.Figure()
    fig.update_layout(margin=dict(l=70, r=70, t=16, b=60), autosize=True, title=None)
    apply_figure_theme(fig, use_light_mode)

    if not processed_df_data or not process_time_range or not x_metric_id or not y_metric_id:
        return fig, comparative_plot_message("Select both metrics")

    dfp = df_from_store(processed_df_data)
    ensure_timestamp_datetime(dfp)

    proc_start, proc_end = parse_process_time_range_store(process_time_range)
    if proc_start is None or proc_end is None:
        return fig, comparative_plot_message("Process time range not available")

    x_abbrev = base_metric_from_id(x_metric_id)
    y_abbrev = base_metric_from_id(y_metric_id)
    derived_ids = derived_metric_ids(dfp)
    x_named = device_class_inline_name(
        x_metric_id, x_abbrev, derived=x_metric_id in derived_ids, use_light_mode=use_light_mode
    )
    y_named = device_class_inline_name(
        y_metric_id, y_abbrev, derived=y_metric_id in derived_ids, use_light_mode=use_light_mode
    )

    x_unit = get_metric_unit(x_metric_id)
    y_unit = get_metric_unit(y_metric_id)
    x_tag = device_class_tag_html(x_metric_id, use_light_mode)
    x_axis = f"{x_abbrev} ({x_unit})" if x_unit else x_abbrev
    x_label = f"{x_tag} {x_axis}"
    y_tag = device_class_tag_html(y_metric_id, use_light_mode)
    y_axis = f"{y_abbrev} ({y_unit})" if y_unit else y_abbrev
    y_label = f"{y_tag} {y_axis}"

    both_cumulative = is_cumulative_xy_pair(x_metric_id, y_metric_id)

    show_scatter = scatter_toggle and "scatter" in scatter_toggle

    accents = plot_pair_colors(use_light_mode)
    line_x, line_y = accents["x"], accents["y"]
    dfxy = None

    if show_scatter:
        dfxy = comparative_xy_frame(
            dfp,
            x_metric_id,
            y_metric_id,
            proc_start,
            proc_end,
            scatter=True,
        )
        if dfxy.empty:
            return fig, comparative_plot_message("Could not align metrics in time (no matches within tolerance)")
        hover_times = dfxy["timestamp"].dt.strftime("%H:%M:%S.%f").str[:-3]
        fig.add_trace(
            go.Scatter(
                x=dfxy["x"],
                y=dfxy["y"],
                mode="markers",
                name="Data Points",
                marker=dict(
                    color=accents["scatter"],
                    size=10,
                    opacity=0.85,
                    line=dict(width=1, color=accents["marker_line"]),
                ),
                hovertemplate=(
                    "<b>Time:</b> %{customdata}<br>"
                    f"<b>{x_abbrev}:</b> %{{x:.4f}}<br>"
                    f"<b>{y_abbrev}:</b> %{{y:.4f}}"
                    "<extra></extra>"
                ),
                customdata=hover_times,
            )
        )

        xaxis_config = dict(
            title=dict(text=x_label, font=dict(size=11)),
            gridcolor="rgba(76, 86, 106, 0.2)",
        )
        yaxis_config = dict(
            title=dict(text=y_label, font=dict(size=11)),
            gridcolor="rgba(76, 86, 106, 0.2)",
        )
        if is_memory_metric(x_metric_id):
            x_tickvals, x_ticktext = get_bytes_tickvals_ticktext(dfxy["x"].min(), dfxy["x"].max(), num_ticks=5)
            xaxis_config["tickvals"] = x_tickvals
            xaxis_config["ticktext"] = x_ticktext
        if is_memory_metric(y_metric_id):
            y_tickvals, y_ticktext = get_bytes_tickvals_ticktext(dfxy["y"].min(), dfxy["y"].max(), num_ticks=5)
            yaxis_config["tickvals"] = y_tickvals
            yaxis_config["ticktext"] = y_ticktext

        fig.update_layout(
            xaxis=xaxis_config,
            yaxis=yaxis_config,
            hovermode="closest",
        )
        heading = comparative_plot_title("Scatter", x_named, y_named)

    elif both_cumulative:
        dfxy = comparative_xy_frame(dfp, x_metric_id, y_metric_id, proc_start, proc_end)
        if dfxy.empty:
            return fig, comparative_plot_message("Could not compute running totals (one or both series empty)")
        hover_times = dfxy["timestamp"].dt.strftime("%H:%M:%S.%f").str[:-3]

        path_color = accents["cumulative"]
        fig.add_trace(
            go.Scatter(
                x=dfxy["x"],
                y=dfxy["y"],
                mode="lines+markers",
                line=dict(color=path_color, width=2),
                marker=dict(color=path_color, size=6),
                hovertemplate=(
                    "<b>Time:</b> %{customdata}<br>"
                    f"<b>Cumulative {x_abbrev}:</b> %{{x:.4f}}<br>"
                    f"<b>Cumulative {y_abbrev}:</b> %{{y:.4f}}"
                    "<extra></extra>"
                ),
                customdata=hover_times,
            )
        )

        x_cum_label = f"{x_tag} Cumulative {x_axis}"
        y_cum_label = f"{y_tag} Cumulative {y_axis}"

        xaxis_config = dict(
            title=dict(text=x_cum_label, font=dict(size=11)),
            gridcolor="rgba(76, 86, 106, 0.2)",
        )
        yaxis_config = dict(
            title=dict(text=y_cum_label, font=dict(size=11)),
            gridcolor="rgba(76, 86, 106, 0.2)",
        )

        if is_memory_metric(x_metric_id):
            x_tickvals, x_ticktext = get_bytes_tickvals_ticktext(dfxy["x"].min(), dfxy["x"].max(), num_ticks=5)
            xaxis_config["tickvals"] = x_tickvals
            xaxis_config["ticktext"] = x_ticktext
        if is_memory_metric(y_metric_id):
            y_tickvals, y_ticktext = get_bytes_tickvals_ticktext(dfxy["y"].min(), dfxy["y"].max(), num_ticks=5)
            yaxis_config["tickvals"] = y_tickvals
            yaxis_config["ticktext"] = y_ticktext

        fig.update_layout(
            xaxis=xaxis_config,
            yaxis=yaxis_config,
            hovermode="closest",
        )
        heading = comparative_plot_title("Cumulative", x_named, y_named)

    else:
        df_window = filter_to_time_range(dfp, proc_start, proc_end)
        x_series = df_window[df_window["metric_id"].astype(str) == str(x_metric_id)].copy()
        y_series = df_window[df_window["metric_id"].astype(str) == str(y_metric_id)].copy()

        for trace_config in comparative_timeseries_trace_configs(
            x_series,
            x_metric_id,
            x_abbrev,
            line_x,
            "y1",
        ):
            trace_config["showlegend"] = False
            fig.add_trace(go.Scatter(**trace_config))

        for trace_config in comparative_timeseries_trace_configs(
            y_series,
            y_metric_id,
            y_abbrev,
            line_y,
            "y2",
        ):
            trace_config["showlegend"] = False
            fig.add_trace(go.Scatter(**trace_config))

        yaxis_config = dict(
            title=dict(text=x_label, font=dict(size=11)),
            tickfont=dict(color=line_x),
            gridcolor="rgba(76, 86, 106, 0.2)",
            side="left",
            fixedrange=True,
        )
        yaxis2_config = dict(
            title=dict(text=y_label, font=dict(size=11)),
            tickfont=dict(color=line_y),
            overlaying="y",
            side="right",
            showgrid=False,
            fixedrange=True,
        )

        if is_memory_metric(x_metric_id):
            x_tickvals, x_ticktext = get_bytes_tickvals_ticktext(
                x_series["value"].min(),
                x_series["value"].max(),
                num_ticks=5,
            )
            yaxis_config["tickvals"] = x_tickvals
            yaxis_config["ticktext"] = x_ticktext
        if is_memory_metric(y_metric_id):
            y_tickvals, y_ticktext = get_bytes_tickvals_ticktext(
                y_series["value"].min(),
                y_series["value"].max(),
                num_ticks=5,
            )
            yaxis2_config["tickvals"] = y_tickvals
            yaxis2_config["ticktext"] = y_ticktext

        fig.update_layout(
            xaxis=dict(
                title=dict(text="Time", font=dict(size=12), standoff=10),
                gridcolor="rgba(76, 86, 106, 0.2)",
                domain=[0.05, 0.95],
                range=[proc_start, proc_end],
            ),
            yaxis=yaxis_config,
            yaxis2=yaxis2_config,
            showlegend=False,
            margin=dict(t=16, b=48),
            hovermode="x unified",
        )
        heading = comparative_plot_title("Time Series", x_named, y_named)

    apply_figure_theme(fig, use_light_mode)
    equal_xy = False
    if dfxy is not None:
        equal_xy = apply_equal_xy_scale(
            fig,
            dfxy,
            x_metric_id,
            y_metric_id,
            include_zero=both_cumulative and not show_scatter,
        )
    meta = {"equal_xy": equal_xy}
    if dfxy is None and not show_scatter and not both_cumulative:
        meta["series_legend"] = [
            {"name": x_named, "line": line_x},
            {"name": y_named, "line": line_y},
        ]
    fig.update_layout(meta=meta)
    return fig, heading


# CSV download for X-Y plot
@app.callback(
    Output("xy-download", "data"),
    Input("xy-download-btn", "n_clicks"),
    State("ps-xmetric-dropdown", "value"),
    State("ps-ymetric-dropdown", "value"),
    State("processed-df-store", "data"),
    State("process-time-range-store", "data"),
    State("scatter-toggle", "value"),
    prevent_initial_call=True,
)
def download_xy_csv(n_clicks, x_key, y_key, processed_df_data, process_time_range, scatter_toggle):
    """Generate and download CSV for the X-Y comparative plot."""
    x_metric_id, y_metric_id = metric_from_key(x_key), metric_from_key(y_key)
    if not n_clicks or not processed_df_data or not x_metric_id or not y_metric_id:
        return None

    dfp = df_from_store(processed_df_data)
    ensure_timestamp_datetime(dfp)

    proc_start, proc_end = parse_process_time_range_store(process_time_range)
    if proc_start is None or proc_end is None:
        return None

    df_out, filename = comparative_download_table(
        dfp,
        x_metric_id,
        y_metric_id,
        proc_start,
        proc_end,
        scatter=bool(scatter_toggle and "scatter" in scatter_toggle),
    )
    if df_out.empty:
        return None
    return dcc.send_data_frame(df_out.to_csv, filename, index=False)
