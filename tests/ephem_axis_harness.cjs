const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const assetPath = process.argv[2];
assert.ok(assetPath, "pass the axis editor asset path");

const axisState = [
  { axis_id: "y", layout_key: "yaxis", label: "Degrees", visible: true, position: 0.1, side: "left", movable: true, range_min: -180, range_max: 180, autorange: false, scale_type: "linear", reversed: false },
  { axis_id: "y2", layout_key: "yaxis2", label: "Degrees 2", visible: true, position: 0.82, side: "right", movable: true, range_min: 0, range_max: 360, autorange: false, scale_type: "linear", reversed: false },
  { axis_id: "y3", layout_key: "yaxis3", label: "Kilometers", visible: true, position: 0.89, side: "right", movable: true, range_min: 1, range_max: 5, autorange: false, scale_type: "linear", reversed: false },
  { axis_id: "y4", layout_key: "yaxis4", label: "Kilometers 2", visible: false, position: 0.96, side: "right", movable: true, range_min: 0, range_max: 10, autorange: false, scale_type: "linear", reversed: false },
  { axis_id: "y5", layout_key: "yaxis5", label: "Unknown", visible: true, position: 0.7, side: "right", movable: true, range_min: 0, range_max: 1, autorange: false, scale_type: "linear", reversed: false },
];
const traceState = [
  { index: 0, unitKey: "deg", axis: "y", defaultAxis: "y", name: "a", column: "a", visible: true, showlegend: true, autoExtra: false },
  { index: 2, unitKey: "deg", axis: "y", defaultAxis: "y", name: "b", column: "b", visible: false, showlegend: true, autoExtra: false },
  { index: 5, unitKey: "deg", axis: "y2", defaultAxis: "y2", name: "c", column: "c", visible: true, showlegend: true, autoExtra: true },
  { index: 8, unitKey: "km", axis: "y3", defaultAxis: "y3", name: "d", column: "d", visible: true, showlegend: true, autoExtra: false },
  { index: 11, unitKey: "km", axis: "y3", defaultAxis: "y3", name: "e", column: "e", visible: true, showlegend: true, autoExtra: false },
  { index: 14, unitKey: null, axis: "y5", defaultAxis: "y5", name: "unknown", column: "unknown", visible: true, showlegend: true, autoExtra: false },
];
const plot = {
  data: Array.from({ length: 15 }, (_, index) => ({
    y: [index + 0.25, index + 0.75], yaxis: "y", visible: true,
    showlegend: false, line: { color: `#00000${index}`, width: index + 1 },
  })),
  layout: {
    xaxis: { domain: [0.18, 0.78], range: [100, 200] },
    yaxis: { domain: [0, 0.78], position: 0.1, range: [-180, 180], title: { text: "Degrees" } },
    yaxis2: { position: 0.82, range: [0, 360], title: { text: "Degrees 2" } },
    yaxis3: { position: 0.89, range: [1, 5], title: { text: "Kilometers" } },
    yaxis4: { position: 0.96, range: [0, 10], title: { text: "Kilometers 2" } },
    yaxis5: { position: 0.7, range: [0, 1], title: { text: "Unknown" } },
  },
};
axisState.forEach((axis) => {
  plot.layout[axis.layout_key].visible = axis.visible;
});
traceState.forEach((trace) => Object.assign(plot.data[trace.index], {
  yaxis: trace.axis,
  visible: trace.visible,
  showlegend: trace.showlegend,
}));

function setPath(target, key, value) {
  const parts = key.split(".");
  let current = target;
  while (parts.length > 1) current = current[parts.shift()];
  current[parts[0]] = value;
}

const Plotly = {
  calls: [],
  ignoreNextYAxisUpdate: false,
  async update(target, dataUpdate, layoutUpdate, indices) {
    this.calls.push({type: "update", dataUpdate, layoutUpdate, indices});
    for (const [key, value] of Object.entries(dataUpdate || {})) {
      if (key === "yaxis" && this.ignoreNextYAxisUpdate) {
        this.ignoreNextYAxisUpdate = false;
        continue;
      }
      const selected = indices || target.data.map((_, index) => index);
      selected.forEach((index, offset) => {
        const item = Array.isArray(value) ? value[offset] : value;
        setPath(target.data[index], key, item);
      });
    }
    for (const [key, value] of Object.entries(layoutUpdate || {})) setPath(target.layout, key, value);
    plotEvents.get(target)?.get("plotly_afterplot")?.();
    return target;
  },
  async relayout(target, update) {
    this.calls.push({type: "relayout", update});
    for (const [key, value] of Object.entries(update || {})) setPath(target.layout, key, value);
    plotEvents.get(target)?.get("plotly_afterplot")?.();
    return target;
  },
  async restyle(target, update, indices) {
    return this.update(target, update, {}, indices);
  },
};
function element() {
  return {
    children: [],
    options: [],
    style: {},
    classList: { toggle() {} },
    appendChild(child) { this.children.push(child); if (child.value !== undefined) this.options.push(child); return child; },
    replaceChildren(...children) { this.children = children; this.options = children.filter(child => child.value !== undefined); },
    setAttribute() {},
    addEventListener() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 0, height: 0 }; },
  };
}
const host = element();
const document = {
  head: element(),
  getElementById(id) { return id === "axis-editor-host" ? host : null; },
  createElement() { return element(); },
  createTextNode(text) { return { textContent: text }; },
  addEventListener() {},
};
const plotEvents = new WeakMap();
function attachPlotApi(target) {
  const events = new Map();
  plotEvents.set(target, events);
  Object.defineProperties(target, {
    parentElement: { value: element() },
    querySelector: { value: () => null },
    on: { value: (name, callback) => events.set(name, callback) },
  });
  return target;
}
attachPlotApi(plot);
const context = {
  ADD_AXIS_CONTROLS: false,
  AXES: [],
  PLOT_ID: "plot",
  TRACE: [],
  Plotly,
  document,
  console,
  Promise,
  structuredClone,
};
vm.runInNewContext(fs.readFileSync(assetPath, "utf8"), context, { filename: assetPath });
assert.equal(typeof context.createEphemAxisEditor, "function", "asset exports the editor factory");

async function main() {
  const failedMergePlot = attachPlotApi(structuredClone(plot));
  const failedMergeTraces = structuredClone(traceState);
  const failedMergeAxes = structuredClone(axisState);
  const failedMergeEditor = context.createEphemAxisEditor(
    failedMergePlot, failedMergeTraces, failedMergeAxes,
  );
  const failedMergeBefore = {
    data: structuredClone(failedMergePlot.data),
    layout: structuredClone(failedMergePlot.layout),
    traces: structuredClone(failedMergeTraces),
    axes: structuredClone(failedMergeAxes),
  };
  Plotly.ignoreNextYAxisUpdate = true;
  assert.equal(await failedMergeEditor.mergeAxes("y2", "y"), false,
    "a silent plot assignment failure rejects the merge");
  assert.deepEqual(failedMergePlot.data, failedMergeBefore.data,
    "rollback restores plotted trace assignments");
  for (const axis of failedMergeAxes) {
    const key = axis.layout_key;
    assert.equal(failedMergePlot.layout[key].title.text,
      failedMergeBefore.layout[key].title.text, `${key} title is restored`);
    assert.equal(failedMergePlot.layout[key].visible, axis.visible,
      `${key} visibility is restored`);
  }
  assert.deepEqual(failedMergeTraces, failedMergeBefore.traces,
    "rollback restores trace axis labels and bindings");
  failedMergeAxes.forEach((axis, index) => {
    assert.equal(axis.label, failedMergeBefore.axes[index].label,
      `${axis.axis_id} label is restored`);
    assert.equal(axis.visible, failedMergeBefore.axes[index].visible,
      `${axis.axis_id} metadata visibility is restored`);
  });
  assert.equal(await failedMergeEditor.undo(), false,
    "a failed merge does not add an undo success entry");

  const traces = structuredClone(traceState);
  const axes = structuredClone(axisState);
  const yValues = plot.data.map((trace) => [...trace.y]);
  const editor = context.createEphemAxisEditor(plot, traces, axes);
  assert.equal(typeof editor.moveAxis, "function");
  assert.equal(typeof editor.mergeAxes, "function");
  assert.equal(typeof editor.assignTrace, "function");
  assert.equal(typeof editor.splitTrace, "function");
  assert.equal(typeof editor.undo, "function");
  assert.equal(typeof editor.reset, "function");
  assert.equal(typeof editor.compatible, "function");
  assert.equal(typeof editor.refresh, "function");
  assert.equal(typeof plotEvents.get(plot).get("plotly_afterplot"), "function", "editor subscribes to Plotly afterplot");

  assert.equal(editor.compatible("y2", "y"), true, "same canonical units are compatible");
  assert.equal(editor.compatible("y5", "y"), false, "unknown units cannot be shared");
  const opposite = structuredClone(axisState);
  const oppositePlot = attachPlotApi(structuredClone(plot));
  oppositePlot.layout.yaxis2.range = [360, 0];
  const oppositeTraces = structuredClone(traceState);
  const oppositeEditor = context.createEphemAxisEditor(oppositePlot, oppositeTraces, opposite);
  assert.equal(oppositeEditor.compatible("y2", "y"), false, "opposite directions cannot be shared");
  assert.equal(editor.compatible("y3", "y"), false, "different units cannot be shared");
  const radians = structuredClone(traceState);
  radians[2].unitKey = "rad";
  const radiansPlot = attachPlotApi(structuredClone(plot));
  const radiansEditor = context.createEphemAxisEditor(radiansPlot, radians, structuredClone(axisState));
  assert.equal(radiansEditor.compatible("y2", "y"), false, "convertible units with different scales stay separate");
  const logarithmic = structuredClone(axisState);
  const logarithmicPlot = attachPlotApi(structuredClone(plot));
  logarithmicPlot.layout.yaxis2.type = "log";
  const logarithmicEditor = context.createEphemAxisEditor(logarithmicPlot, structuredClone(traceState), logarithmic);
  assert.equal(logarithmicEditor.compatible("y2", "y"), false, "different axis scales cannot be shared");

  const originalDomain = [...plot.layout.xaxis.domain];
  let afterplotCount = 0;
  const afterplot = plotEvents.get(plot).get("plotly_afterplot");
  plotEvents.get(plot).set("plotly_afterplot", () => {
    afterplotCount += 1;
    afterplot();
  });
  const callsBeforeMove = Plotly.calls.length;
  const otherAxesBeforeMove = structuredClone(Object.fromEntries(
    Object.entries(plot.layout).filter(([key]) => key !== "yaxis")));
  const dataBeforeMove = structuredClone(plot.data);
  assert.equal(await editor.moveAxis("y", 0.42), true);
  const moveCalls = Plotly.calls.slice(callsBeforeMove);
  assert.equal(moveCalls.length, 1, "moving an axis performs one layout-only update");
  assert.equal(moveCalls[0].type, "relayout", "moving does not restyle curve assignments");
  assert.ok(Object.keys(moveCalls[0].update).every((key) => key.startsWith("yaxis.")),
    "moving the primary axis writes only its own placement fields");
  assert.deepEqual(Object.fromEntries(Object.entries(plot.layout).filter(([key]) => key !== "yaxis")),
    otherAxesBeforeMove, "other axes keep every range, tick, and position setting");
  assert.deepEqual(plot.data, dataBeforeMove, "moving leaves trace data and assignments untouched");
  assert.equal(afterplotCount, 1, "update emits afterplot before its promise resolves");
  assert.equal(axes[0].position, 0.42, "afterplot callback refreshes axis metadata after update");
  assert.equal(await editor.moveAxis("y", 0.42), false, "unchanged placement is a no-op");
  assert.equal(plot.layout.yaxis.position, 0.42);
  assert.deepEqual(plot.layout.xaxis.domain, originalDomain, "moving an axis keeps the horizontal plot domain");
  assert.equal(await editor.undo(), true);
  assert.equal(plot.layout.yaxis.position, 0.1, "undo restores axis placement");

  const assignmentsBeforeRejectedMerges = traces.map((trace) => trace.axis);
  const layoutBeforeRejectedMerges = JSON.stringify(plot.layout);
  assert.equal(await editor.mergeAxes("y3", "y"), false, "different units cannot be merged");
  assert.equal(await editor.mergeAxes("y5", "y"), false, "an unknown-unit source cannot be merged");
  assert.equal(await editor.assignTrace(14, "y"), false, "an unknown-unit trace cannot be assigned");
  assert.deepEqual(traces.map((trace) => trace.axis), assignmentsBeforeRejectedMerges);
  assert.equal(JSON.stringify(plot.layout), layoutBeforeRejectedMerges, "rejected merges leave layout unchanged");
  assert.equal(await editor.undo(), false, "rejected merges add no undo history");

  assert.equal(await editor.mergeAxes("y2", "y"), true);
  assert.equal(traces[2].axis, "y");
  assert.deepEqual(plot.layout.yaxis.range, [-180, 180], "the target keeps its existing manual range");
  assert.equal(plot.layout.yaxis2.visible, false, "merged source axis becomes empty and hidden");
  assert.equal(plot.layout.yaxis.title.text, "a, b, c [deg]");
  assert.equal(axes.find((axis) => axis.axis_id === "y").label, "a, b, c [deg]");
  assert.equal(axes.find((axis) => axis.axis_id === "y").visible, true);
  assert.equal(axes.find((axis) => axis.axis_id === "y2").visible, false);
  assert.equal(plot.data[5].yaxis, "y", "sparse real trace index receives its new axis assignment");
  assert.equal(plot.data[1].yaxis, "y", "unselected traces between sparse indices are untouched");
  assert.equal(await editor.mergeAxes("y", "y"), false, "merging an axis into itself is a no-op");
  assert.equal(await editor.assignTrace(5, "y2"), true, "an emptied axis can be reused");
  assert.equal(traces[2].axis, "y2");
  assert.equal(plot.layout.yaxis2.visible, true);
  assert.equal(plot.layout.yaxis.title.text, "Degrees", "restoring the original group restores its default label");
  assert.equal(plot.layout.yaxis2.title.text, "Degrees 2");
  assert.equal(plot.data[5].yaxis, "y2");

  assert.equal(await editor.splitTrace(8), true, "a trace can split from its original group");
  assert.notEqual(traces[3].axis, "y3");
  assert.equal(traces[4].axis, "y3");
  assert.deepEqual(plot.data.map((trace) => trace.y), yValues, "editing axes never changes plotted values");
  assert.equal(await editor.undo(), true, "undo reverses the split");
  assert.equal(traces[3].axis, "y3");
  assert.equal(traces[4].axis, "y3");
  assert.equal(plot.layout.yaxis3.visible, true);
  assert.equal(plot.layout.yaxis3.title.text, "Kilometers");
  assert.equal(plot.data[8].yaxis, "y3");
  assert.equal(plot.data[11].yaxis, "y3");
  assert.equal(plot.layout.yaxis6.visible, false, "undo hides the axis introduced by split");
  assert.equal(axes.find((axis) => axis.axis_id === "y6").visible, false);
  assert.equal(await editor.splitTrace(8), true, "the grouped trace can be split again");

  const priorPosition = axes[0].position;
  plot.layout.yaxis.position = 0.37;
  assert.equal(axes[0].position, priorPosition, "layout edits do not refresh axis metadata before afterplot");
  plotEvents.get(plot).get("plotly_afterplot")();
  assert.equal(axes[0].position, 0.37, "afterplot refresh synchronizes axis metadata after rendering");
  assert.equal(axes[0].side, "left");

  plot.data[0].line.color = "#abcdef";
  plot.data[0].line.width = 7;
  plot.data[0].visible = "legendonly";
  plot.layout.xaxis.range = [130, 170];
  assert.equal(await editor.reset(), true);
  assert.equal(traces[2].axis, "y2");
  assert.equal(traces[3].axis, "y3");
  assert.equal(traces[4].axis, "y3");
  assert.equal(plot.layout.yaxis.position, 0.1);
  assert.deepEqual(plot.layout.xaxis.range, [130, 170], "reset preserves later time zoom");
  assert.equal(plot.data[0].line.color, "#abcdef", "reset preserves later styles");
  assert.equal(plot.data[0].line.width, 7);
  assert.equal(plot.data[0].visible, "legendonly", "reset preserves later visibility");
  assert.deepEqual(plot.data.map((trace) => trace.y), yValues);
  assert.equal(plot.data[5].yaxis, "y2", "reset restores assignments at sparse trace indices");
  assert.equal(plot.data[8].yaxis, "y3");
  assert.equal(plot.data[11].yaxis, "y3");
  assert.equal(plot.layout.yaxis.title.text, "Degrees");
  assert.equal(plot.layout.yaxis2.title.text, "Degrees 2");
  assert.equal(plot.layout.yaxis2.visible, true);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
