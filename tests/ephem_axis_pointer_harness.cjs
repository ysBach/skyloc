const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const assetPath = process.argv[2];
assert.ok(assetPath, "pass the axis editor asset path");

const axesSeed = [
  { axis_id: "y", layout_key: "yaxis", label: "Degrees", visible: true, position: 0.2, side: "left", scale_type: "linear" },
  { axis_id: "y2", layout_key: "yaxis2", label: "Degrees 2", visible: true, position: 0.8, side: "right", scale_type: "linear" },
  { axis_id: "y3", layout_key: "yaxis3", label: "Kilometers", visible: true, position: 0.5, side: "right", scale_type: "linear" },
];
const tracesSeed = [
  { index: 0, unitKey: "deg", axis: "y", name: "ra", visible: true },
  { index: 1, unitKey: "deg", axis: "y2", name: "dec", visible: true },
  { index: 2, unitKey: "km", axis: "y3", name: "distance", visible: true },
];

function makeElement(rect = { left: 0, top: 0, width: 0, height: 0 }) {
  const listeners = new Map();
  const classes = new Set();
  const element = {
    children: [], options: [], style: {}, dataset: {}, className: "", textContent: "",
    classList: {
      add(name) { classes.add(name); },
      contains(name) { return classes.has(name); },
      toggle(name, force) {
        if (force) classes.add(name);
        else classes.delete(name);
        return !!force;
      },
    },
    appendChild(child) {
      this.children.push(child);
      if (child.value !== undefined) this.options.push(child);
      child.parentNode = this;
      return child;
    },
    replaceChildren(...children) {
      this.children = [];
      this.options = [];
      children.forEach((child) => this.appendChild(child));
    },
    addEventListener(type, callback) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(callback);
    },
    fire(type, event) {
      for (const callback of listeners.get(type) || []) callback(event);
    },
    setAttribute() {},
    getBoundingClientRect() {
      const left = this.style.left === undefined ? rect.left : parseFloat(this.style.left);
      const top = this.style.top === undefined ? rect.top : parseFloat(this.style.top);
      const width = this.style.width === undefined ? rect.width : parseFloat(this.style.width);
      const height = this.style.height === undefined ? rect.height : parseFloat(this.style.height);
      return { left, top, width, height, right: left + width, bottom: top + height };
    },
    setPointerCapture(pointerId) { this.capturedPointer = pointerId; },
    hasPointerCapture(pointerId) { return this.capturedPointer === pointerId; },
    releasePointerCapture(pointerId) {
      if (this.capturedPointer === pointerId) this.capturedPointer = null;
    },
    closest(selector) {
      if (selector === "[data-ephem-axis]" && this.dataset.ephemAxis) return this;
      return null;
    },
  };
  return element;
}

function makeScenario() {
  const axes = structuredClone(axesSeed);
  const traces = structuredClone(tracesSeed);
  const plot = {
    data: traces.map((trace) => ({ yaxis: trace.axis, visible: true })),
    layout: {
      xaxis: { domain: [0, 1] },
      yaxis: { position: 0.2, title: { text: "Degrees" }, visible: true },
      yaxis2: { position: 0.8, title: { text: "Degrees 2" }, visible: true },
      yaxis3: { position: 0.5, title: { text: "Kilometers" }, visible: true },
    },
  };
  const paper = makeElement({ left: 100, top: 100, width: 400, height: 300 });
  const lines = new Map([
    ["y", makeElement({ left: 145, top: 100, width: 1, height: 300 })],
    ["y2", makeElement({ left: 480, top: 100, width: 1, height: 300 })],
    ["y3", makeElement({ left: 300, top: 100, width: 1, height: 300 })],
  ]);
  const tickText = new Map(axes.map((axis, index) => [
    axis.axis_id,
    makeElement({ left: 130 + index * 120, top: 115, width: 50, height: 18 }),
  ]));
  plot.querySelector = (selector) => {
    if (selector === ".nsewdrag") return paper;
    const match = selector.match(/\.overlines-above \.x(y\d*)-y/);
    return match ? lines.get(match[1]) || null : null;
  };
  plot.querySelectorAll = (selector) => {
    const match = selector.match(/\.(y\d*)tick text/);
    return match && tickText.has(match[1]) ? [tickText.get(match[1])] : [];
  };
  const events = new Map();
  plot.on = (name, callback) => events.set(name, callback);
  const parent = makeElement({ left: 0, top: 0, width: 600, height: 450 });
  plot.parentElement = parent;
  const host = makeElement();
  const keyListeners = [];
  const document = {
    head: makeElement(),
    getElementById(id) { return id === "axis-editor-host" ? host : null; },
    createElement() { return makeElement(); },
    createTextNode(text) { return { textContent: text }; },
    addEventListener(type, callback) {
      if (type === "keydown") keyListeners.push(callback);
    },
    fireKey(event) { keyListeners.forEach((callback) => callback(event)); },
  };
  const plotly = {
    async relayout(target, layoutUpdate) {
      return this.update(target, {}, layoutUpdate, []);
    },
    async update(target, dataUpdate, layoutUpdate, indices) {
      for (const [key, values] of Object.entries(dataUpdate || {})) {
        indices.forEach((index, offset) => { target.data[index][key] = values[offset]; });
      }
      for (const [path, value] of Object.entries(layoutUpdate || {})) {
        const parts = path.split(".");
        let current = target.layout;
        while (parts.length > 1) current = current[parts.shift()];
        current[parts[0]] = value;
      }
      events.get("plotly_afterplot")?.();
      return target;
    },
  };
  const context = {
    ADD_AXIS_CONTROLS: false, AXES: [], PLOT_ID: "plot", TRACE: [],
    Plotly: plotly, document, console, Promise, structuredClone,
  };
  vm.runInNewContext(fs.readFileSync(assetPath, "utf8"), context, { filename: assetPath });
  const editor = context.createEphemAxisEditor(plot, traces, axes);
  const toolbar = host.children[0];
  const arrange = toolbar.children[0].children[0];
  arrange.checked = true;
  arrange.fire("change", { target: arrange });
  const overlay = parent.children.find((child) => child.className === "ephem-axis-handles");
  assert.ok(overlay, "arranging creates the pointer overlay");
  function target(axisId, className) {
    return overlay.children.find((child) =>
      child.dataset.ephemAxis === axisId && child.className === className);
  }
  function pointer(type, element, x, y, pointerId = 7) {
    overlay.fire(type, {
      target: element, pointerId, button: 0, clientX: x, clientY: y,
      preventDefault() {}, stopPropagation() {},
    });
  }
  return { axes, traces, plot, editor, document, overlay, target, pointer };
}

async function settle() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

async function main() {
  const merge = makeScenario();
  const sourceTick = merge.target("y", "ephem-axis-text-target");
  const targetRail = merge.target("y2", "ephem-axis-rail");
  assert.equal(parseFloat(merge.target("y", "ephem-axis-rail").style.left), 145,
    "source overlay uses its measured SVG line x instead of layout.position");
  assert.equal(parseFloat(targetRail.style.left), 480,
    "target rail follows its measured SVG line instead of layout.position");
  assert.equal(parseFloat(merge.target("y2", "ephem-axis-handle").style.left), 480,
    "target handle follows its measured SVG line instead of layout.position");
  merge.pointer("pointerdown", sourceTick, 150, 120);
  merge.pointer("pointermove", sourceTick, 480, 150);
  const ghost = merge.overlay.children.find((child) => child.className === "ephem-axis-ghost");
  assert.ok(ghost, "drag preview creates a ghost");
  assert.equal(parseFloat(ghost.style.left), 480,
    "compatible preview snaps the ghost to the rendered target line");
  assert.deepEqual(merge.traces.map((trace) => trace.axis), ["y", "y2", "y3"],
    "preview leaves trace metadata unchanged");
  assert.deepEqual(merge.plot.data.map((trace) => trace.yaxis), ["y", "y2", "y3"],
    "preview leaves plotted bindings unchanged");
  assert.equal(merge.plot.layout.yaxis2.visible, true, "preview leaves target visible");
  merge.pointer("pointerup", sourceTick, 480, 150);
  await settle();
  assert.deepEqual(merge.traces.map((trace) => trace.axis), ["y2", "y2", "y3"]);
  assert.deepEqual(merge.plot.data.map((trace) => trace.yaxis), ["y2", "y2", "y3"]);
  assert.equal(merge.plot.layout.yaxis.visible, false, "merged source axis becomes hidden");

  const incompatible = makeScenario();
  const incompatibleSource = incompatible.target("y", "ephem-axis-rail");
  incompatible.pointer("pointerdown", incompatibleSource, 145, 180);
  incompatible.pointer("pointermove", incompatibleSource, 300, 180);
  const blockedGhost = incompatible.overlay.children.find((child) => child.className === "ephem-axis-ghost");
  assert.equal(blockedGhost.dataset.label, "Cannot share this scale");
  incompatible.pointer("pointerup", incompatibleSource, 300, 180);
  await settle();
  assert.deepEqual(incompatible.traces.map((trace) => trace.axis), ["y", "y2", "y3"]);
  assert.deepEqual(incompatible.plot.data.map((trace) => trace.yaxis), ["y", "y2", "y3"]);
  assert.equal(incompatible.plot.layout.yaxis.position, 0.2);

  for (const cancel of ["pointercancel", "escape"]) {
    const scenario = makeScenario();
    const source = scenario.target("y", "ephem-axis-rail");
    scenario.pointer("pointerdown", source, 145, 180);
    scenario.pointer("pointermove", source, 220, 180);
    if (cancel === "pointercancel") {
      scenario.pointer("pointercancel", source, 220, 180);
    } else {
      scenario.document.fireKey({ key: "Escape", preventDefault() {} });
    }
    await settle();
    assert.deepEqual(scenario.traces.map((trace) => trace.axis), ["y", "y2", "y3"],
      `${cancel} leaves trace metadata unchanged`);
    assert.deepEqual(scenario.plot.data.map((trace) => trace.yaxis), ["y", "y2", "y3"],
      `${cancel} leaves plotted bindings unchanged`);
    assert.equal(scenario.plot.layout.yaxis.position, 0.2,
      `${cancel} leaves axis placement unchanged`);
  }

  const moveAxis = makeScenario();
  const sourceTitle = moveAxis.target("y", "ephem-axis-text-target");
  moveAxis.pointer("pointerdown", sourceTitle, 150, 120);
  moveAxis.pointer("pointermove", sourceTitle, 220, 120);
  assert.equal(moveAxis.overlay.children.find((child) =>
    child.className === "ephem-axis-ghost").dataset.label, "Move y",
  "off-axis preview remains a move target");
  assert.equal(moveAxis.plot.layout.yaxis.position, 0.2,
    "off-axis drag previews without changing layout");
  moveAxis.pointer("pointerup", sourceTitle, 220, 120);
  await settle();
  assert.equal(moveAxis.plot.layout.yaxis.position, 0.2875,
    "off-axis release moves the axis from its rendered line position");
  assert.deepEqual(moveAxis.traces.map((trace) => trace.axis), ["y", "y2", "y3"]);
  assert.deepEqual(moveAxis.plot.data.map((trace) => trace.yaxis), ["y", "y2", "y3"]);

  const click = makeScenario();
  const sourceHandle = click.target("y", "ephem-axis-handle");
  click.pointer("pointerdown", sourceHandle, 145, 80);
  click.pointer("pointerup", sourceHandle, 145, 80);
  await settle();
  assert.deepEqual(click.traces.map((trace) => trace.axis), ["y", "y2", "y3"],
    "click does not merge or move traces");
  assert.deepEqual(click.plot.data.map((trace) => trace.yaxis), ["y", "y2", "y3"]);
  assert.equal(click.plot.layout.yaxis.position, 0.2, "click does not move the axis");

  // Use the rail as a second pointer origin and verify its release also commits.
  const railMove = makeScenario();
  const sourceRail = railMove.target("y", "ephem-axis-rail");
  railMove.pointer("pointerdown", sourceRail, 145, 180);
  railMove.pointer("pointermove", sourceRail, 185, 180);
  railMove.pointer("pointerup", sourceRail, 185, 180);
  await settle();
  assert.equal(railMove.plot.layout.yaxis.position, 0.2125,
    "rail drag moves the axis on release");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
