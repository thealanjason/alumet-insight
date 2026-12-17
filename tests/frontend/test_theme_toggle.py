"""Switch themes in a real browser and compare with plots built in the target theme.

Each plot is switched by assets/figure_theme.js, then every SVG element is compared
with the same figure built natively in that theme. Skipped when Firefox is missing.
"""

import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from backend.metrics import MetricOrigin
from frontend.figures import create_all_timeseries_plots
from frontend.style import apply_figure_theme, device_class_color, plot_pair_colors

ROOT = Path(__file__).resolve().parents[2]
FIREFOX = shutil.which("firefox")
CPU = "attributed_energy_cpu_J_R_local_machine__C_process_1_A_"
GPU = "nvml_temperature_gpu_°C_R_gpu_0_C_local_machine__A_"

PAGE_JS = r"""
const FIGS = __FIGS__, ROOT = document.documentElement;
const other = t => t === "light" ? "dark" : "light";
const clone = v => JSON.parse(JSON.stringify(v));
const post = v => fetch("/result", {method: "POST", body: JSON.stringify(v)});
const frames = () => new Promise(d => requestAnimationFrame(() => requestAnimationFrame(d)));

function setTheme(t) {
  ROOT.setAttribute("data-bs-theme", t);
  window.restylePlotlyTheme(t === "light");
}
async function draw(fig) {
  const gd = document.createElement("div");
  gd.style.width = "700px";
  document.body.appendChild(gd);
  await Plotly.newPlot(gd, clone(fig.data), clone(fig.layout));
  return gd;
}
async function resize(gd) { gd.style.width = "600px"; await Plotly.Plots.resize(gd); }
async function zoom(gd) {
  const r = gd._fullLayout.xaxis.range.map(v => +gd._fullLayout.xaxis.r2l(v)), w = r[1] - r[0];
  await Plotly.relayout(gd, {"xaxis.range": [r[0] + w * .2, r[0] + w * .8].map(gd._fullLayout.xaxis.l2r)});
}
async function hover(gd) {
  const drag = gd.querySelector(".nsewdrag"), b = drag.getBoundingClientRect();
  const at = {bubbles: true, clientX: b.left + b.width * .5, clientY: b.top + b.height * .5, view: window};
  ["mouseover", "mousemove"].forEach(k => drag.dispatchEvent(new MouseEvent(k, at)));
  await new Promise(d => setTimeout(d, 150));
}
function paint(gd) {
  const out = [];
  gd.querySelectorAll(".main-svg, .main-svg *").forEach(e => {
    const c = getComputedStyle(e), name = e.tagName + "." + (e.getAttribute("class") || "").replace(/ trace\w{6}$/, "");
    const fill = c.fill === "none" || +c.fillOpacity === 0 ? "-" : c.fill + "/" + c.fillOpacity;
    const line = c.stroke === "none" || +c.strokeOpacity === 0 || parseFloat(c.strokeWidth) === 0
      ? "-" : c.stroke + "/" + c.strokeOpacity;
    out.push(name + " fill " + fill + " stroke " + line + " bg " + c.backgroundColor);
  });
  return out;
}
// Plotly may order tick labels differently after a zoom, so compare counts of each look.
function differences(got, want) {
  const count = {};
  got.forEach(g => { count[g] = (count[g] || 0) + 1; });
  want.forEach(w => { count[w] = (count[w] || 0) - 1; });
  return Object.entries(count).filter(([, n]) => n).slice(0, 12)
    .map(([look, n]) => (n > 0 ? "extra " : "missing ") + Math.abs(n) + ": " + look);
}

// "T" switches the theme. The other steps run on both plots. "stale" is Dash
// applying a figure whose layout still has the colors of the starting theme.
const PLANS = {
  toggle: ["T"],
  back: ["T", "T"],
  resize: ["T", resize],
  "resize, toggle": ["T", resize, "T"],
  zoom: ["T", zoom],
  "zoom, toggle": ["T", zoom, "T"],
  "zoom, resize, toggle": ["T", zoom, resize, "T"],
  hover: ["T", hover],
  "stale layout": ["T", "stale"],
  "stale layout, toggle": ["T", "stale", "T"],
};
window.onerror = m => { post({error: String(m)}); };
window.onunhandledrejection = e => { post({error: String(e.reason && e.reason.stack || e.reason)}); };
(async () => {
  const failures = {};
  for (const [name, pair] of Object.entries(FIGS)) for (const start of ["dark", "light"])
    for (const [plan, steps] of Object.entries(PLANS)) {
      window._plotlyPageTheme = undefined;
      setTheme(start);
      const gd = await draw(pair[start]);
      let theme = start;
      for (const s of steps) {
        if (s === "T") setTheme(theme = other(theme));
        else if (s === "stale") await Plotly.react(gd, gd.data, clone(pair[start].layout));
        else await s(gd);
      }
      await frames();
      const got = paint(gd);
      gd.remove();
      const want = await draw(pair[theme]);
      for (const s of steps) if (typeof s === "function") await s(want);
      await frames();
      const diff = differences(got, paint(want));
      want.remove();
      if (diff.length) failures[name + ", " + start + ": " + plan] = diff;
    }
  post({failures});
})();
"""


def _timeseries(light: bool) -> go.Figure:
    times = pd.date_range("2026-01-01", periods=12, freq="100ms", tz="UTC")
    frames = [
        pd.DataFrame(
            {
                "metric_id": metric_id,
                "timestamp": times,
                "value": [float(i % 5 + n) for i in range(12)],
                "metric_origin": (MetricOrigin.DERIVED if n % 2 else MetricOrigin.MEASURED).value,
            }
        )
        # Enough metrics to use every palette color.
        for n, metric_id in enumerate([CPU, GPU] + [f"metric_{i}_R_cpu_{i}_C_local_machine__A_" for i in range(13)])
    ]
    fig = create_all_timeseries_plots(
        pd.concat(frames, ignore_index=True), times[2], times[9], (times[0], times[-1]), use_light_mode=light
    )
    return apply_figure_theme(fig, light)


def _comparative(kind: str, light: bool) -> go.Figure:
    """The trace and axis colors that update_process_xy_plot sets for each mode."""
    colors = plot_pair_colors(light)
    class_x, class_y = device_class_color(CPU, light), device_class_color(GPU, light)
    values = [1, 3, 4, 8]
    fig = go.Figure()
    if kind == "dual":
        fig.add_scatter(x=values, y=values, mode="lines", line=dict(color=colors["x"]), yaxis="y")
        fig.add_scatter(x=values, y=values[::-1], mode="lines", line=dict(color=colors["y"]), yaxis="y2")
        fig.update_layout(
            yaxis=dict(title=dict(text="x", font=dict(color=class_x)), tickfont=dict(color=colors["x"])),
            yaxis2=dict(
                title=dict(text="y", font=dict(color=class_y)),
                tickfont=dict(color=colors["y"]),
                overlaying="y",
                side="right",
            ),
            showlegend=False,
            meta={"dual_y_line_ticks": True, "axis_title_colors": {"yaxis": class_x, "yaxis2": class_y}},
        )
        return apply_figure_theme(fig, light)
    if kind == "scatter":
        line = dict(width=1, color=colors["marker_line"])
        fig.add_scatter(x=values, y=values, mode="markers", marker=dict(color=colors["scatter"], size=10, line=line))
    else:
        color = colors["cumulative"]
        fig.add_scatter(x=values, y=values, mode="lines+markers", line=dict(color=color), marker=dict(color=color))
    fig.update_layout(
        xaxis=dict(title=dict(text="x", font=dict(color=class_x))),
        yaxis=dict(title=dict(text="y", font=dict(color=class_y))),
    )
    return apply_figure_theme(fig, light)


def _figures() -> dict:
    builders = {"time series": _timeseries}
    for kind in ("dual", "scatter", "cumulative"):
        builders[kind] = lambda light, kind=kind: _comparative(kind, light)
    return {
        name: {theme: json.loads(build(theme == "light").to_json()) for theme in ("light", "dark")}
        for name, build in builders.items()
    }


def run_in_firefox(figures: dict, script: str, page_js: str = PAGE_JS, timeout: int = 180) -> dict:
    """Open one page with the given theme script and return the JSON it posts back."""
    plotly_js = get_plotlyjs().encode()
    css = (ROOT / "assets" / "custom.css").read_text(encoding="utf-8")
    page = (
        f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style>'
        '<style>html, body {height: auto !important; overflow: auto !important}</style>'
        f'<script src="/plotly.js"></script><script>{script}</script></head>'
        f"<body><script>{page_js.replace('__FIGS__', json.dumps(figures))}</script></body></html>"
    ).encode()
    result: dict = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"/": page, "/plotly.js": plotly_js}.get(self.path)
            self.send_response(200 if body else 404)
            self.end_headers()
            self.wfile.write(body or b"")

        def do_POST(self):
            result.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = subprocess.Popen(
            [FIREFOX, "--headless", "--no-remote", "--profile", profile, f"http://127.0.0.1:{server.server_port}/"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not done.wait(timeout):
                result["error"] = f"no result from Firefox after {timeout}s"
        finally:
            browser.terminate()
            browser.wait(timeout=20)
            server.shutdown()
            server.server_close()
    return result


@unittest.skipUnless(FIREFOX, "Firefox is not installed")
class TestThemeToggle(unittest.TestCase):
    def test_switched_plots_match_native_plots(self):
        script = (ROOT / "assets" / "figure_theme.js").read_text(encoding="utf-8")
        result = run_in_firefox(_figures(), script)
        self.assertIsNone(result.get("error"))
        self.assertEqual(result["failures"], {}, json.dumps(result["failures"], indent=1, ensure_ascii=False))
