"""Shared color values for the dashboard and static exports.

Plain data only: this module imports nothing from ``backend`` or ``frontend``
so both layers can use it without depending on each other.
"""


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


# Keyed by ``backend.metrics.DeviceClass`` values. DeviceClass is a StrEnum, so
# lookups with its members hit these string keys.
DEVICE_CLASS_COLORS_DARK: dict[str, str] = {
    "cpu": "#88C0D0",
    "gpu": "#EBCB8B",
    "total": "#A3BE8C",
    "other": "#A4AEBC",
}

# Light mode uses the seaborn "colorblind" qualitative palette.
DEVICE_CLASS_COLORS_LIGHT: dict[str, str] = {
    "cpu": "#0173B2",  # blue
    "gpu": "#D55E00",  # orange
    "total": "#029E73",  # green
    "other": "#949494",  # gray
}


def process_band_rgba(use_light_mode: bool = False) -> tuple[tuple[int, int, int], float]:
    """Shaded process-window color as ``((r, g, b), alpha)``, visible on both backgrounds."""
    return ((107, 114, 128), 0.07) if use_light_mode else ((209, 213, 219), 0.09)
