"""Frontend style constants and component theming helpers."""

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import html

from backend.formatting import format_metric_title, split_metric_title
from backend.metrics import DeviceClass, device_class, device_class_label


# ---------------------------------------------------------------------------
# Color constants (Nord palette)
# ---------------------------------------------------------------------------

COLOR_PRIMARY = "#5E81AC"   # primary action button (Visualize)
COLOR_DANGER  = "#BF616A"   # destructive action button (Reset)
COLOR_LOADING = "#88C0D0"   # loading spinner


# ---------------------------------------------------------------------------
# Component style dicts
# ---------------------------------------------------------------------------

DROPDOWN_STYLE = {"backgroundColor": "var(--app-control-bg)", "color": "var(--app-text)"}
COMPACT_DROPDOWN_STYLE = {**DROPDOWN_STYLE, "fontSize": "0.75rem"}
CARD_STYLE = {"backgroundColor": "var(--app-card-bg)", "border": "1px solid var(--app-border)"}


# ---------------------------------------------------------------------------
# Process-specific 2x2 grid layout constants
# ---------------------------------------------------------------------------

GRID_SIZE = 2

FILTER_KEYS = ("rk", "rid", "ck", "cid", "la")

FILTER_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("rk", "R.Kind", "resource-kind-dropdown", "rk-container"),
    ("rid", "R.ID", "resource-id-dropdown", "rid-container"),
    ("ck", "C.Kind", "consumer-kind-dropdown", "ck-container"),
    ("cid", "C.ID", "consumer-id-dropdown", "cid-container"),
    ("la", "Attr", "late-attr-dropdown", "la-container"),
)

FILTER_LABEL_MAP = {
    "rk": "Resource Kind",
    "rid": "Resource ID",
    "ck": "Consumer Kind",
    "cid": "Consumer ID",
    "la": "Late Attributes",
}

STYLE_HIDDEN = {"display": "none"}
STYLE_VISIBLE = {"display": "flex"}
STYLE_FILTER_SLOT_VISIBLE = {
    "display": "flex",
    "flexDirection": "column",
    "flex": "1 1 0",
    "minWidth": 0,
}

GRID_GRAPH_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "responsive": True,
    "doubleClick": "autosize",
}

# Same left margin on every grid cell so mixed metrics cannot shift the time axis.
# Non-memory axes use a few plain decimal ticks; memory keeps "928.6 GB" labels.
GRID_YAXIS_LEFT_MARGIN = 88
GRID_PLACEHOLDER_MARGIN = {"l": GRID_YAXIS_LEFT_MARGIN, "r": 12, "t": 28, "b": 36}
GRID_DATA_MARGIN = {"l": GRID_YAXIS_LEFT_MARGIN, "r": 12, "t": 8, "b": 36}

# ---------------------------------------------------------------------------
# Alert helpers
# ---------------------------------------------------------------------------

def status_alert_class(color: str) -> str:
    """Return CSS classes for the muted sidebar status panel."""
    return f"status-alert status-alert-{color}"


def status_alert(
    color: str,
    title,
    detail=None,
    *,
    icon: str | None = None,
):
    """Build a sidebar status alert."""
    line = []
    if icon:
        line.append(icon)
    if isinstance(title, str):
        line.append(html.Strong(title))
    else:
        line.extend(title)
    if detail is not None:
        if line:
            line.append(" ")
        line.append(html.Span(detail, className="status-alert-detail"))
    return dbc.Alert(
        html.Div(line, className="status-alert-line"),
        color=color,
        className=status_alert_class(color),
    )


# ---------------------------------------------------------------------------
# Figure theming
# ---------------------------------------------------------------------------

def plot_pair_colors(use_light_mode: bool = False) -> dict[str, str]:
    """Accents for comparative dual-axis, scatter, and cumulative traces."""
    if use_light_mode:
        return {
            "x": "#785EF0",  # indigo
            "y": "#CC78BC",  # seaborn colorblind reddish purple
            "scatter": "#7A5294",
            "cumulative": "#000000",
            "marker_line": "#000000",
        }
    return {
        "x": "#BA96FF",
        "y": "#DEA7D3",
        "scatter": "#D7B3E6",
        "cumulative": "#FFFFFF",
        "marker_line": "#FFFFFF",
    }


DEVICE_CLASS_COLORS_DARK: dict[DeviceClass, str] = {
    DeviceClass.CPU: "#88C0D0",
    DeviceClass.GPU: "#EBCB8B",
    DeviceClass.TOTAL: "#A3BE8C",
    DeviceClass.OTHER: "#A4AEBC",
}

# Light mode uses the seaborn "colorblind" qualitative palette. 
DEVICE_CLASS_COLORS_LIGHT: dict[DeviceClass, str] = {
    DeviceClass.CPU: "#0173B2",  # blue
    DeviceClass.GPU: "#D55E00",  # orange
    DeviceClass.TOTAL: "#029E73",  # green
    DeviceClass.OTHER: "#949494",  # gray
}


def device_class_color(metric_id: str | DeviceClass, use_light_mode: bool = False) -> str:
    """Theme-aware color of a device class, for its tag and for single-series lines."""
    cls = metric_id if isinstance(metric_id, DeviceClass) else device_class(metric_id)
    palette = DEVICE_CLASS_COLORS_LIGHT if use_light_mode else DEVICE_CLASS_COLORS_DARK
    return palette[cls]


def device_class_text_style(metric_id: str | DeviceClass | None, use_light_mode: bool = False) -> dict:
    """Dash style dict so chips and keys use the same colors as Plotly traces."""
    if not metric_id:
        return {}
    return {"color": device_class_color(metric_id, use_light_mode)}


def device_class_tag_html(metric_id: str, use_light_mode: bool = False) -> str:
    """Colored ``[CPU]`` / ``[GPU]`` / ``[Total]`` / ``[Other]`` for text drawn by Plotly."""
    color = device_class_color(metric_id, use_light_mode)
    return f'<span style="color:{color}">[{device_class_label(device_class(metric_id))}]</span>'


def format_device_class_title_html(
    metric_id: str,
    *,
    derived: bool = False,
    use_light_mode: bool = False,
) -> str:
    """Device-class tag, then the metric name in theme text.

    Long titles put the name (and optional derived mark) on the first line and
    R/C/A metadata on the second so subplot titles are not clipped.
    """
    name, meta = split_metric_title(format_metric_title(metric_id, derived=False))
    if derived:
        name = f"{name} (derived)"
    title = f'{device_class_tag_html(metric_id, use_light_mode)} {name}'
    return f'{title}<br><span style="font-size:11px">{meta}</span>' if meta else title


def device_class_inline_name(
    metric_id: str,
    name: str,
    *,
    derived: bool = False,
    use_light_mode: bool = False,
) -> list:
    """Device-class tag, then the metric name in theme text, for headings outside Plotly."""
    label = device_class_label(device_class(metric_id))
    children = [
        html.Span(f"[{label}]", style=device_class_text_style(metric_id, use_light_mode)),
        html.Span(f" {name}"),
    ]
    if derived:
        children.append(html.Span(" (derived)"))
    return children


def device_class_chip(metric_id: str | None = None, use_light_mode: bool = False) -> html.Span:
    """Colored class token next to a dropdown. Empty when no metric is selected."""
    if not metric_id:
        return html.Span("", className="device-class-chip", style={})
    cls = device_class(metric_id)
    return html.Span(
        device_class_label(cls),
        className=f"device-class-chip device-class-{cls.value}",
        style=device_class_text_style(cls, use_light_mode),
    )


def device_class_selection_caption(metric_id: str | None = None, use_light_mode: bool = False) -> html.Span:
    """Process-Specific cell header: colored ``[CPU]`` / ``[GPU]`` / ``[Total]`` / ``[Other]``."""
    if not metric_id:
        return html.Span("", className="process-grid-selection-caption", style={})
    cls = device_class(metric_id)
    return html.Span(
        f"[{device_class_label(cls)}]",
        className=f"process-grid-selection-caption device-class-{cls.value}",
        style=device_class_text_style(cls, use_light_mode),
    )


def device_class_key(*, include_process_active: bool = False, use_light_mode: bool = False) -> list:
    """Display the hint of each metric classification coloring in Time Series tab stacked under the Process Active row."""
    class_items = [
        html.Span(
            device_class_label(cls),
            className=f"device-class-key-item device-class-{cls.value}",
            style=device_class_text_style(cls, use_light_mode),
        )
        for cls in DeviceClass
    ]
    if not include_process_active:
        return class_items
    return [
        html.Div(
            [
                html.Span(className="timeseries-process-legend-swatch"),
                html.Span("Process Active", className="timeseries-process-legend-label"),
            ],
            className="timeseries-process-legend-row",
        ),
        html.Div(class_items, className="device-class-key"),
    ]


def process_active_fill(use_light_mode: bool = False) -> str:
    """Shaded process-window fill that stays visible on both backgrounds."""
    return "rgba(107, 114, 128, 0.07)" if use_light_mode else "rgba(209, 213, 219, 0.09)"


def figure_color_theme(use_light_mode: bool = False) -> dict[str, str]:
    """Plotly paper, plot, font, grid, and legend colors for the active theme."""
    if use_light_mode:
        return {
            "paper": "#ffffff",
            "plot": "#f7f8fa",
            "font": "#1f2937",
            "grid": "rgba(31, 41, 55, 0.12)",
            "legend": "rgba(255, 255, 255, 0.92)",
            "legend_font": "#000000",
        }
    return {
        "paper": "#252c3e",
        "plot": "#1e2433",
        "font": "#ECEFF4",
        "grid": "rgba(216, 222, 233, 0.15)",
        "legend": "rgba(37, 44, 62, 0.88)",
        "legend_font": "#ffffff",
    }


def apply_figure_theme(fig: go.Figure, use_light_mode: bool = False) -> go.Figure:
    """Apply the dashboard theme colors to Plotly figures."""
    theme = figure_color_theme(use_light_mode)
    fig.update_layout(
        paper_bgcolor=theme["paper"],
        plot_bgcolor=theme["plot"],
        font=dict(color=theme["font"]),
    )
    fig.update_xaxes(gridcolor=theme["grid"], zerolinecolor=theme["grid"])
    fig.update_yaxes(gridcolor=theme["grid"], zerolinecolor=theme["grid"])
    if fig.layout.legend:
        fig.update_layout(legend=dict(bgcolor=theme["legend"], font=dict(color=theme["legend_font"])))
    return fig


def empty_theme_figure(use_light_mode: bool = False, title: str = "") -> go.Figure:
    """Placeholder figure that matches the dashboard instead of Plotly's white default."""
    fig = go.Figure()
    fig.update_layout(margin=dict(l=70, r=70, t=60, b=60), autosize=True)
    if title:
        fig.update_layout(title=dict(text=title, x=0.5))
    return apply_figure_theme(fig, use_light_mode)

def set_plotly_rgba(color: str, alpha: float = 0.15) -> str:
    """Convert a Plotly color string to an rgba fill with the given alpha."""
    if color.startswith("#"):
        h = color.lstrip("#")
        r, g, b = (int(h[k : k + 2], 16) for k in (0, 2, 4))
        return f"rgba({r}, {g}, {b}, {alpha})"
    if color.startswith("rgba"):
        return color.rsplit(",", 1)[0] + f", {alpha})"
    if color.startswith("rgb"):
        return color.replace("rgb", "rgba").replace(")", f", {alpha})")
    return f"rgba(136, 192, 208, {alpha})"
