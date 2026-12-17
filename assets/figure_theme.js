/** Restyle existing Plotly figures when the dashboard theme toggles.

Keep in sync with frontend/style.py (figure_color_theme, palettes, pair colors).

A toggle updates the colors stored in each figure, then writes the same colors onto
the SVG already on screen, which is much faster than a Plotly redraw. WebGL canvases
cannot be recolored that way; only the visible one is redrawn, after the page has painted.
*/

var FIGURE_THEME = {
  light: {
    paper: "#ffffff",
    plot: "#f7f8fa",
    font: "#1f2937",
    grid: "rgba(31, 41, 55, 0.12)",
    legend: "rgba(255, 255, 255, 0.92)",
    legend_font: "#000000",
    process_fill: "rgba(107, 114, 128, 0.07)",
    derived_title: "#7E5693",
    spike: "#1f2937",
  },
  dark: {
    paper: "#252c3e",
    plot: "#1e2433",
    font: "#ECEFF4",
    grid: "rgba(216, 222, 233, 0.15)",
    legend: "rgba(37, 44, 62, 0.88)",
    legend_font: "#ffffff",
    process_fill: "rgba(136, 192, 208, 0.12)",
    derived_title: "#B48EAD",
    spike: "white",
  },
};

var PLOT_COLORS_DARK = [
  "#636EFA",
  "#EF553B",
  "#00CC96",
  "#AB63FA",
  "#FFA15A",
  "#19D3F3",
  "#FF6692",
  "#B6E880",
  "#FF97FF",
  "#FECB52",
  "#88C0D0",
  "#EBCB8B",
  "#D08770",
  "#B48EAD",
];
var PLOT_COLORS_LIGHT = [
  "#3D4ED8",
  "#C73E2A",
  "#0A8F6C",
  "#7B3FD4",
  "#D97706",
  "#0E8AAA",
  "#C43D6E",
  "#4F7D3B",
  "#A21CAF",
  "#B45309",
  "#3E6B8F",
  "#A36A00",
  "#B85C38",
  "#7E5693",
];
var PAIR_DARK = ["#BA96FF", "#DEA7D3", "#D7B3E6", "#FFFFFF", "#FFFFFF"];
var PAIR_LIGHT = ["#785EF0", "#CC78BC", "#7A5294", "#000000", "#000000"];
var DEVICE_DARK = ["#88C0D0", "#EBCB8B", "#A3BE8C", "#A4AEBC"];
var DEVICE_LIGHT = ["#0173B2", "#D55E00", "#029E73", "#949494"];

function _normHex(color) {
  if (typeof color !== "string") {
    return "";
  }
  return color.trim().toUpperCase();
}

function _colorMap(toLight) {
  var from = toLight
    ? PLOT_COLORS_DARK.concat(PAIR_DARK)
    : PLOT_COLORS_LIGHT.concat(PAIR_LIGHT);
  var to = toLight
    ? PLOT_COLORS_LIGHT.concat(PAIR_LIGHT)
    : PLOT_COLORS_DARK.concat(PAIR_DARK);
  var map = {};
  for (var i = 0; i < from.length; i++) {
    map[_normHex(from[i])] = to[i];
  }
  var srcTheme = toLight ? FIGURE_THEME.dark : FIGURE_THEME.light;
  var dstTheme = toLight ? FIGURE_THEME.light : FIGURE_THEME.dark;
  map[_normHex(srcTheme.derived_title)] = dstTheme.derived_title;
  map[_normHex(srcTheme.font)] = dstTheme.font;
  return map;
}

function _hexToRgb(hex) {
  var h = hex.replace("#", "");
  if (h.length !== 6) {
    return null;
  }
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function _rgbKey(color) {
  var hex = /^#[0-9a-f]{6}$/i.test(color) ? _hexToRgb(color) : null;
  var match = hex || /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(color || "");
  return match ? match.slice(-3).map(Number).join(", ") : "";
}

function _alpha(color) {
  var match = /^rgba\(.*,\s*([0-9.]+)\s*\)$/i.exec(color);
  return match ? match[1] : null;
}

function _mapColor(color, map) {
  var key = _rgbKey(color);
  var alpha = _alpha(color);
  // The translucent white outline on time-series markers is the same in both themes.
  if (!key || (key === "255, 255, 255" && Number(alpha || 1) < 1)) {
    return color;
  }
  for (var hex in map) {
    if (_rgbKey(hex) === key) {
      return alpha === null ? map[hex] : "rgba(" + _rgbKey(map[hex]) + ", " + alpha + ")";
    }
  }
  return color;
}

function _deviceColorMap(toLight) {
  var from = toLight ? DEVICE_DARK : DEVICE_LIGHT;
  var to = toLight ? DEVICE_LIGHT : DEVICE_DARK;
  var map = {};
  for (var i = 0; i < from.length; i++) {
    map[_normHex(from[i])] = to[i];
  }
  return map;
}

function _replaceDeviceColors(text, toLight) {
  if (typeof text !== "string" || !text) {
    return text;
  }
  var from = toLight ? DEVICE_DARK : DEVICE_LIGHT;
  var to = toLight ? DEVICE_LIGHT : DEVICE_DARK;
  var out = text;
  for (var i = 0; i < from.length; i++) {
    out = out.replace(new RegExp(from[i], "ig"), to[i]);
  }
  // Browsers report an inline color as rgb(), so a hex-only replace misses it.
  return _mapColor(out, _deviceColorMap(toLight));
}

function _isDeviceColor(color) {
  return DEVICE_DARK.concat(DEVICE_LIGHT).indexOf(_normHex(color)) !== -1;
}

function _plotlyAxisId(axisKey) {
  if (axisKey === "yaxis") {
    return "y";
  }
  var numbered = /^yaxis(\d+)$/.exec(axisKey);
  if (!numbered || numbered[1] === "1") {
    return "y";
  }
  return "y" + numbered[1];
}

function _traceOnAxis(trace, axisKey) {
  var want = _plotlyAxisId(axisKey);
  var got = (trace && trace.yaxis) || "y";
  if (got === "y1") {
    got = "y";
  }
  return got === want;
}

function _traceColorForAxis(data, axisKey) {
  for (var i = 0; i < data.length; i++) {
    var trace = data[i] || {};
    if (!_traceOnAxis(trace, axisKey)) {
      continue;
    }
    if (trace.line && typeof trace.line.color === "string") {
      return trace.line.color;
    }
    if (trace.marker && typeof trace.marker.color === "string") {
      return trace.marker.color;
    }
  }
  return "";
}

function _ensureFont(container, key) {
  if (!container[key] || typeof container[key] !== "object") {
    container[key] = {};
  }
  return container[key];
}

function _applyThemeToLayout(layout, light, map) {
  if (!layout) {
    return;
  }
  var theme = light ? FIGURE_THEME.light : FIGURE_THEME.dark;
  layout.paper_bgcolor = theme.paper;
  layout.plot_bgcolor = theme.plot;
  _ensureFont(layout, "font").color = theme.font;
  if (layout.title && typeof layout.title === "object") {
    _ensureFont(layout.title, "font").color = theme.font;
  }
  if (layout.legend) {
    layout.legend.bgcolor = theme.legend;
    _ensureFont(layout.legend, "font").color = theme.legend_font;
  }
  Object.keys(layout).forEach(function (key) {
    if (key.indexOf("xaxis") !== 0 && key.indexOf("yaxis") !== 0) {
      return;
    }
    var axis = layout[key];
    if (!axis || typeof axis !== "object") {
      return;
    }
    axis.gridcolor = theme.grid;
    axis.zerolinecolor = theme.grid;
    if (axis.spikecolor) {
      axis.spikecolor = theme.spike;
    }
    _ensureFont(axis, "tickfont").color = theme.font;
    if (axis.title && typeof axis.title === "object") {
      var titleFont = _ensureFont(axis.title, "font");
      titleFont.color = _isDeviceColor(titleFont.color)
        ? _replaceDeviceColors(titleFont.color, light)
        : theme.font;
    }
  });
  var shapes = layout.shapes || [];
  for (var i = 0; i < shapes.length; i++) {
    if (shapes[i]) {
      shapes[i].fillcolor = theme.process_fill;
    }
  }
  var meta = layout.meta || {};
  if (meta.dual_y_line_ticks) {
    var titleColors = meta.axis_title_colors || {};
    ["yaxis", "yaxis2"].forEach(function (axisKey) {
      var axis = layout[axisKey];
      if (!axis) {
        return;
      }
      var lineColor = _traceColorForAxis(layout._traceData || [], axisKey);
      if (lineColor) {
        _ensureFont(axis, "tickfont").color = _mapColor(lineColor, map);
      }
      if (
        titleColors[axisKey] &&
        axis.title &&
        typeof axis.title === "object"
      ) {
        _ensureFont(axis.title, "font").color = _replaceDeviceColors(
          titleColors[axisKey],
          light,
        );
      }
    });
  }
  var annotations = layout.annotations || [];
  for (var a = 0; a < annotations.length; a++) {
    var ann = annotations[a];
    if (!ann) {
      continue;
    }
    var annColor = ann.font && ann.font.color;
    _ensureFont(ann, "font").color = annColor
      ? _mapColor(annColor, map)
      : theme.font;
    if (typeof ann.text === "string") {
      ann.text = _replaceDeviceColors(ann.text, light);
    }
  }
}

function _applyThemeToTraces(data, map) {
  if (!data) {
    return;
  }
  for (var i = 0; i < data.length; i++) {
    var trace = data[i];
    if (!trace) {
      continue;
    }
    if (trace.line && typeof trace.line.color === "string") {
      trace.line.color = _mapColor(trace.line.color, map);
    }
    if (trace.marker && typeof trace.marker.color === "string") {
      trace.marker.color = _mapColor(trace.marker.color, map);
    }
    if (
      trace.marker &&
      trace.marker.line &&
      typeof trace.marker.line.color === "string"
    ) {
      trace.marker.line.color = _mapColor(trace.marker.line.color, map);
    }
    if (typeof trace.fillcolor === "string") {
      trace.fillcolor = _mapColor(trace.fillcolor, map);
    }
  }
}

function _syncFigureModel(gd, light, map) {
  var data = gd.data || [];
  if (gd.layout) {
    gd.layout._traceData = data;
    _applyThemeToLayout(gd.layout, light, map);
    delete gd.layout._traceData;
  }
  if (gd._fullLayout) {
    gd._fullLayout._traceData = data;
    _applyThemeToLayout(gd._fullLayout, light, map);
    delete gd._fullLayout._traceData;
  }
  _applyThemeToTraces(data, map);
  _applyThemeToTraces(gd._fullData, map);
}

function _hasGlTraces(gd) {
  var data = gd.data || [];
  for (var i = 0; i < data.length; i++) {
    var kind = data[i] && data[i].type;
    if (kind === "scattergl" || kind === "heatmapgl" || kind === "pointcloud") {
      return true;
    }
  }
  return false;
}

function _plotIsHidden(gd) {
  var panel = gd.closest ? gd.closest(".tab-panel-idle") : null;
  return !!panel;
}

/** Color lookups for drawn elements, by role: one color can mean different things in
different places. White is the page background in light mode and a line color in dark. */
function _svgColorMaps(toLight) {
  var src = toLight ? FIGURE_THEME.dark : FIGURE_THEME.light;
  var dst = toLight ? FIGURE_THEME.light : FIGURE_THEME.dark;
  function byRgb(map) {
    var out = {};
    Object.keys(map).forEach(function (key) {
      out[_rgbKey(key)] = map[key];
    });
    return out;
  }
  function theme(keys) {
    var map = {};
    keys.forEach(function (key) {
      map[src[key]] = dst[key];
    });
    return byRgb(map);
  }
  return {
    trace: byRgb(_colorMap(toLight)),
    text: byRgb(_deviceColorMap(toLight)),
    background: theme(["paper", "plot"]),
    legend: theme(["legend"]),
    grid: theme(["grid"]),
    process: theme(["process_fill"]),
  };
}

function _svgRole(node) {
  if (node.tagName === "text" || node.tagName === "tspan") {
    return "text";
  }
  if (node.classList.contains("bg") || node.classList.contains("main-svg")) {
    return node.closest(".legend") ? "legend" : "background";
  }
  if (node.closest(".gridlayer, .zerolinelayer")) {
    return "grid";
  }
  return node.closest(".shapelayer") ? "process" : "trace";
}

function _recolorSvg(gd, maps) {
  var nodes = gd.querySelectorAll(".main-svg[style], .main-svg [style]");
  for (var i = 0; i < nodes.length; i++) {
    var node = nodes[i];
    // Plotly draws a new hover box each time, already in the current theme.
    if (node.closest(".hoverlayer")) {
      continue;
    }
    var roleMap = maps[_svgRole(node)];
    ["fill", "stroke", "background-color"].forEach(function (prop) {
      var key = _rgbKey(node.style.getPropertyValue(prop));
      if (
        prop === "stroke" &&
        key === "255, 255, 255" &&
        Number(node.style.strokeOpacity || 1) < 1
      ) {
        return; // Same exception as in _mapColor.
      }
      var color = key && (roleMap[key] || maps.trace[key]);
      if (!color) {
        return;
      }
      var alpha = _alpha(color);
      if (alpha === null || prop === "background-color") {
        node.style.setProperty(prop, color);
        return;
      }
      node.style.setProperty(prop, "rgb(" + _rgbKey(color) + ")");
      node.style.setProperty(prop + "-opacity", alpha);
    });
  }
}

function _switchFigure(gd, light) {
  _syncFigureModel(gd, light, _colorMap(light));
  _recolorSvg(gd, _svgColorMaps(light));
}

/** Dash keeps its own copy of the layout, so its next update can bring back the
previous theme's colors. Plotly emits this event on the graph, not as a DOM event. */
function _watchForStaleLayout(gd) {
  if (typeof gd.on !== "function" || (gd._ev && gd._themeEv === gd._ev)) {
    return;
  }
  gd._themeEv = gd._ev;
  gd.on("plotly_afterplot", function () {
    var light = window._plotlyPageTheme === "light";
    var stale = light ? FIGURE_THEME.dark : FIGURE_THEME.light;
    if (gd.layout && _normHex(gd.layout.paper_bgcolor) === _normHex(stale.paper)) {
      _switchFigure(gd, light);
    }
  });
}

function _recolorLegendSwatches(map) {
  var swatches = document.querySelectorAll(".comparative-legend-swatch");
  for (var i = 0; i < swatches.length; i++) {
    var swatch = swatches[i];
    var bg =
      swatch.style && (swatch.style.backgroundColor || swatch.style.background);
    if (!bg) {
      continue;
    }
    swatch.style.background = _mapColor(bg, map);
  }
}

function _recolorLabels(light) {
  var deviceMap = _deviceColorMap(light);
  var labeled = document.querySelectorAll(
    ".device-class-chip, .process-grid-selection-caption, .comparative-plot-title, .comparative-legend-label, .device-class-key, .comparative-plot-title-text",
  );
  for (var j = 0; j < labeled.length; j++) {
    var root = labeled[j];
    var styled = [root].concat(
      Array.prototype.slice.call(root.querySelectorAll("[style]")),
    );
    for (var k = 0; k < styled.length; k++) {
      var node = styled[k];
      if (!node.style || !node.style.color) {
        continue;
      }
      node.style.color = _mapColor(node.style.color, deviceMap);
    }
  }
  _recolorLegendSwatches(_colorMap(light));
}

var _glGeneration = 0;

function _scheduleVisibleGlRedraw() {
  if (!window.Plotly || !window.Plotly.redraw) {
    return;
  }
  var generation = ++_glGeneration;
  var nodes = document.querySelectorAll(".js-plotly-plot");
  var pending = [];
  for (var i = 0; i < nodes.length; i++) {
    var gd = nodes[i];
    if (gd._glStale && !_plotIsHidden(gd)) {
      pending.push(gd);
    }
  }
  function step() {
    if (generation !== _glGeneration || !pending.length) {
      return;
    }
    var gd = pending.shift();
    gd._glStale = false;
    try {
      window.Plotly.redraw(gd);
    } catch (err) {
      /* An empty WebGL view can reject a redraw. */
    }
    if (pending.length) {
      window.requestAnimationFrame(step);
    }
  }
  if (pending.length) {
    window.requestAnimationFrame(step);
  }
}

window.flushPlotlyThemeGl = _scheduleVisibleGlRedraw;

window.restylePlotlyTheme = function (useLightMode) {
  var light = !!useLightMode;
  var next = light ? "light" : "dark";
  var prev = window._plotlyPageTheme;
  window._plotlyPageTheme = next;
  if (prev === undefined || prev === next) {
    return;
  }
  var nodes = document.querySelectorAll(".js-plotly-plot");
  for (var i = 0; i < nodes.length; i++) {
    try {
      _watchForStaleLayout(nodes[i]);
      _switchFigure(nodes[i], light);
      nodes[i]._glStale = _hasGlTraces(nodes[i]);
    } catch (err) {
      /* Skip this graph and keep going. */
    }
  }
  _recolorLabels(light);
  _scheduleVisibleGlRedraw();
};
