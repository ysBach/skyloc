/* Axis arrangement changes display geometry and assignments, never samples. */
function createEphemAxisEditor(plot, traces, axes) {
  const placementKeys = ["anchor", "position", "side", "autoshift", "shift"];
  const history = [];
  const originalMembers = new Map(axes.map(axis => [axis.axis_id,
    traces.filter(t => t.axis === axis.axis_id).map(t => t.index)]));
  const originalLayouts = new Map(axes.map(axis => [axis.axis_id,
    JSON.parse(JSON.stringify(plot.layout[axis.layout_key] || {}))]));
  let busy = false;
  let arranging = false;
  let toolbar = null;
  let handles = null;
  let status = null;
  let undoButton = null;
  let drag = null;
  let draggedAxis = null;
  const renderedAxes = new Map();
  const findAxis = id => axes.find(axis => axis.axis_id === id);
  const members = id => traces.filter(t => t.axis === id);
  const copy = value => JSON.parse(JSON.stringify(value));

  traces.forEach(t => { t.defaultAxis = t.defaultAxis || t.axis; });
  axes.forEach(axis => {
    const keys = new Set(members(axis.axis_id).map(t => t.unitKey));
    axis.unitKey = keys.size === 1 && !keys.has(null) && !keys.has(undefined)
      ? keys.values().next().value : null;
    axis.defaultLabel = axis.label;
  });

  function capture() {
    return {
      assignments: traces.map(t => t.axis),
      placements: Object.fromEntries(axes.map(axis => {
        const spec = plot.layout[axis.layout_key] || {};
        return [axis.axis_id, Object.fromEntries(placementKeys.map(key =>
          [key, spec[key] === undefined ? null : spec[key]]))];
      }))
    };
  }
  const initial = capture();

  function message(text) {
    if (status) status.textContent = text;
  }

  function signature(axisId, selected) {
    const axis = findAxis(axisId);
    if (!axis) return null;
    const selectedTraces = selected || members(axisId);
    const units = new Set(selectedTraces.map(t => t.unitKey));
    if (!selectedTraces.length && axis.unitKey) units.add(axis.unitKey);
    if (units.size !== 1 || units.has(null) || units.has(undefined) || units.has("")) return null;
    const spec = plot.layout[axis.layout_key] || {};
    const range = spec.range;
    const reversed = spec.autorange === "reversed" ||
      (Array.isArray(range) && range.length === 2 && Number(range[0]) > Number(range[1]));
    return {unit: units.values().next().value,
      type: spec.type && spec.type !== "-" ? spec.type : (axis.scale_type || "linear"),
      reversed: spec.autorange === undefined && !range ? !!axis.reversed : reversed};
  }

  function compatible(sourceId, targetId, selected) {
    if (sourceId === targetId) return true;
    const source = signature(sourceId, selected);
    const target = signature(targetId);
    return !!(source && target && source.unit === target.unit &&
      source.type === target.type && source.reversed === target.reversed);
  }

  function axisTitle(axis) {
    const assigned = members(axis.axis_id);
    const original = originalMembers.get(axis.axis_id) || [];
    if (!assigned.length || (assigned.length === original.length &&
        assigned.every(t => original.includes(t.index)))) return axis.defaultLabel;
    const unit = assigned[0].unit || assigned[0].unitKey;
    return assigned.map(t => t.name).join(", ") + (unit ? " [" + unit + "]" : "");
  }

  async function apply(snapshot) {
    const layoutUpdate = {};
    const assignmentsChanged = traces.some((t, i) => t.axis !== snapshot.assignments[i]);
    if (!assignmentsChanged) {
      axes.forEach(axis => {
        const placement = snapshot.placements[axis.axis_id];
        if (!placement) return;
        const spec = plot.layout[axis.layout_key] || {};
        placementKeys.forEach(key => {
          const current = spec[key] === undefined ? null : spec[key];
          if (current !== placement[key]) layoutUpdate[axis.layout_key + "." + key] = placement[key];
        });
      });
      if (Object.keys(layoutUpdate).length) await Plotly.relayout(plot, layoutUpdate);
      refresh();
      return;
    }
    traces.forEach((t, i) => { t.axis = snapshot.assignments[i]; });
    axes.forEach(axis => {
      const placement = snapshot.placements[axis.axis_id];
      if (placement) placementKeys.forEach(key => {
        layoutUpdate[axis.layout_key + "." + key] = placement[key];
      });
      axis.visible = members(axis.axis_id).some(t => t.visible);
      axis.label = axisTitle(axis);
      layoutUpdate[axis.layout_key + ".visible"] = axis.visible;
      layoutUpdate[axis.layout_key + ".title.text"] = axis.label;
      if (axis._axisInput) axis._axisInput.checked = axis.visible;
      if (typeof setTraceControlBlockAxisState === "function") {
        setTraceControlBlockAxisState(axis.axis_id, axis.visible);
      }
    });
    await Plotly.update(plot, {yaxis: traces.map(t => t.axis)}, layoutUpdate,
      traces.map(t => t.index));
    if (traces.some(t => (plot.data[t.index].yaxis || "y") !== t.axis)) {
      throw new Error("The plot did not apply the curve assignments.");
    }
    if (typeof buildQuantityControls === "function") buildQuantityControls();
    refresh();
  }

  async function commit(snapshot, text) {
    if (busy) return false;
    const before = capture();
    busy = true;
    try {
      await apply(snapshot);
      history.push(before);
      message(text);
      return true;
    } catch (error) {
      await apply(before);
      message("Axis change failed: " + error.message);
      return false;
    } finally {
      busy = false;
      refresh();
    }
  }

  async function moveAxis(axisId, position) {
    const axis = findAxis(axisId);
    const value = Number(position);
    if (!axis || !Number.isFinite(value)) return false;
    const next = capture();
    const placement = next.placements[axisId];
    placement.anchor = "free";
    placement.position = Math.min(1, Math.max(0, value));
    placement.autoshift = false;
    placement.shift = 0;
    if (JSON.stringify(next) === JSON.stringify(capture())) return false;
    return commit(next, "Moved " + axis.label + ". Use Undo to restore its position.");
  }

  async function assignTrace(index, targetId) {
    const trace = traces.find(t => t.index === index);
    if (!trace || !findAxis(targetId) || trace.axis === targetId) return false;
    if (!compatible(trace.axis, targetId, [trace])) {
      message("Sharing requires known matching units, scale type, and axis direction.");
      return false;
    }
    const next = capture();
    next.assignments[traces.indexOf(trace)] = targetId;
    return commit(next, "Shared " + trace.name + ". The destination range stays in effect.");
  }

  async function mergeAxes(sourceId, targetId) {
    if (sourceId === targetId || !members(sourceId).length || !findAxis(targetId)) return false;
    if (!compatible(sourceId, targetId)) {
      message("Sharing requires known matching units, scale type, and axis direction.");
      return false;
    }
    const next = capture();
    next.assignments = next.assignments.map(id => id === sourceId ? targetId : id);
    return commit(next, "Shared axes. The destination range stays in effect. Use Undo to separate them.");
  }

  async function splitTrace(index) {
    const trace = traces.find(t => t.index === index);
    if (!trace || busy || members(trace.axis).length < 2) return false;
    const before = capture();
    const source = findAxis(trace.axis);
    const number = Math.max(...axes.map(axis => Number(axis.axis_id.slice(1)) || 1)) + 1;
    const id = "y" + number;
    const key = "yaxis" + number;
    const base = copy(originalLayouts.get(trace.defaultAxis) || plot.layout[source.layout_key]);
    base.overlaying = "y";
    base.anchor = "free";
    base.side = source.side;
    base.position = source.position === null ? (source.side === "left" ? 0 : 1) : source.position;
    base.autoshift = true;
    base.title = {text: trace.name + (trace.unit ? " [" + trace.unit + "]" : "")};
    const newAxis = {...source, axis_id: id, layout_key: key, label: base.title.text,
      defaultLabel: base.title.text, unitKey: trace.unitKey, movable: true};
    Object.keys(newAxis).filter(key => key.startsWith("_")).forEach(key => delete newAxis[key]);
    axes.push(newAxis);
    originalLayouts.set(id, copy(base));
    originalMembers.set(id, [index]);
    busy = true;
    try {
      await Plotly.relayout(plot, {[key]: base});
      const next = capture();
      next.assignments[traces.indexOf(trace)] = id;
      await apply(next);
      history.push(before);
      message("Separated " + trace.name + " onto its own axis.");
      return true;
    } catch (error) {
      await apply(before);
      message("Axis split failed: " + error.message);
      return false;
    } finally {
      busy = false;
      refresh();
    }
  }

  async function undo() {
    if (busy || !history.length) return false;
    busy = true;
    const previous = history.pop();
    try {
      await apply(previous);
      message("Restored the previous axis arrangement.");
      return true;
    } finally { busy = false; refresh(); }
  }

  async function reset() {
    if (JSON.stringify(capture()) === JSON.stringify(initial)) return false;
    return commit(copy(initial), "Restored the original axes. Curve visibility and zoom stay as selected.");
  }

  function paperGeometry() {
    const region = plot.querySelector(".nsewdrag");
    if (!region) return null;
    const rect = region.getBoundingClientRect();
    const domain = (plot.layout.xaxis || {}).domain || [0, 1];
    const span = domain[1] - domain[0];
    if (!(rect.width > 0 && span > 0)) return null;
    const width = rect.width / span;
    return {left: rect.left - domain[0] * width, width, top: rect.top, bottom: rect.bottom};
  }

  function positionFromClientX(clientX) {
    const paper = paperGeometry();
    return paper ? Math.min(1, Math.max(0, (clientX - paper.left) / paper.width)) : null;
  }

  function renderHandles() {
    if (!handles || drag) return;
    handles.replaceChildren();
    renderedAxes.clear();
    if (!arranging) return;
    const paper = paperGeometry();
    if (!paper) return;
    const parent = handles.getBoundingClientRect();
    axes.filter(axis => axis.visible).forEach(axis => {
      const spec = plot.layout[axis.layout_key] || {};
      const line = plot.querySelector(".overlines-above .x" + axis.axis_id + "-y") ||
        plot.querySelector("." + axis.axis_id + "lines-above");
      const lineRect = line ? line.getBoundingClientRect() : null;
      const domain = (plot.layout.xaxis || {}).domain || [0, 1];
      const position = spec.position === undefined
        ? domain[axis.side === "left" ? 0 : 1] : spec.position;
      const x = lineRect && lineRect.height > 0 ? lineRect.left : paper.left + position * paper.width;
      const handle = document.createElement("button");
      handle.type = "button";
      handle.className = "ephem-axis-handle";
      handle.dataset.ephemAxis = axis.axis_id;
      handle.textContent = "↔ " + axis.axis_id;
      handle.title = "Drag to move, or drop on another axis to share: " + axis.label;
      handle.setAttribute("aria-label", "Move axis " + axis.axis_id + ": " + axis.label);
      handle.style.left = (x - parent.left) + "px";
      handle.style.top = Math.max(0, paper.top - parent.top - 26) + "px";
      handle.addEventListener("keydown", event => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const step = axis._positionInput ? Number(axis._positionInput.step) : 0.01;
        moveAxis(axis.axis_id, positionFromClientX(x) + (event.key === "ArrowRight" ? step : -step));
      });
      handles.appendChild(handle);
      const rail = document.createElement("div");
      rail.className = "ephem-axis-rail";
      rail.dataset.ephemAxis = axis.axis_id;
      rail.title = handle.title;
      rail.style.left = (x - parent.left) + "px";
      rail.style.top = (paper.top - parent.top) + "px";
      rail.style.height = (paper.bottom - paper.top) + "px";
      handles.appendChild(rail);
      const targets = [handle, rail];
      plot.querySelectorAll("." + axis.axis_id + "tick text, ." + axis.axis_id + "title")
        .forEach(text => {
          const rect = text.getBoundingClientRect();
          if (!(rect.width > 0 && rect.height > 0)) return;
          const target = document.createElement("div");
          target.className = "ephem-axis-text-target";
          target.dataset.ephemAxis = axis.axis_id;
          target.title = handle.title;
          target.style.left = (rect.left - parent.left) + "px";
          target.style.top = (rect.top - parent.top) + "px";
          target.style.width = rect.width + "px";
          target.style.height = rect.height + "px";
          handles.appendChild(target);
          targets.push(target);
        });
      renderedAxes.set(axis.axis_id, {x, handle, rail, targets});
    });
  }

  function dropTarget(clientX, clientY, sourceId) {
    const candidates = [];
    renderedAxes.forEach((geometry, id) => {
      if (id === sourceId) return;
      if (geometry.targets.some(element => {
        const rect = element.getBoundingClientRect();
        return clientX >= rect.left && clientX <= rect.right &&
          clientY >= rect.top && clientY <= rect.bottom;
      })) candidates.push({id, distance: Math.abs(clientX - geometry.x)});
    });
    candidates.sort((a, b) => a.distance - b.distance);
    // Coincident axes need an explicit destination from the sharing menu.
    if (candidates.length > 1 && candidates[0].distance === candidates[1].distance) return null;
    return candidates.length ? candidates[0].id : null;
  }

  function previewDrag(event) {
    if (!drag || drag.pointer !== event.pointerId) return;
    const paper = paperGeometry();
    if (!paper) return;
    drag.target = dropTarget(event.clientX, event.clientY, drag.axis);
    const compatibleTarget = drag.target && compatible(drag.axis, drag.target);
    renderedAxes.forEach((geometry, id) => {
      geometry.targets.forEach(element => {
        element.classList.toggle("can-share", id !== drag.axis && compatible(drag.axis, id));
        element.classList.toggle("merge-target", id === drag.target && !!compatibleTarget);
        element.classList.toggle("merge-blocked", id === drag.target && !compatibleTarget);
      });
    });
    const x = compatibleTarget ? renderedAxes.get(drag.target).x
      : Math.min(paper.left + paper.width, Math.max(paper.left, drag.x + event.clientX - drag.startX));
    drag.ghost.style.left = (x - handles.getBoundingClientRect().left) + "px";
    drag.ghost.dataset.label = compatibleTarget ? "Release to merge → " + drag.target
      : drag.target ? "Cannot share this scale" : "Move " + drag.axis;
    message(compatibleTarget ? "Release to merge with " + findAxis(drag.target).label +
      ". Destination range stays. Escape cancels." : drag.target
      ? "Cannot merge: units, scale type, and direction must match."
      : "Drag onto a highlighted axis to merge, or release here to move. Escape cancels.");
  }

  function finishDrag(event, cancelled = false) {
    if (!drag || (event && event.pointerId !== drag.pointer)) return;
    const current = drag;
    if (event && !cancelled) previewDrag(event);
    drag = null;
    if (current.element.hasPointerCapture(current.pointer)) {
      current.element.releasePointerCapture(current.pointer);
    }
    if (cancelled) {
      message("Axis drag cancelled.");
      renderHandles();
    } else if (event.clientX === current.startX && event.clientY === current.startY) {
      message("Drag the axis to move or merge it.");
      renderHandles();
    } else if (current.target) {
      mergeAxes(current.axis, current.target).then(renderHandles);
    } else if (event.clientX !== current.startX) {
      moveAxis(current.axis, positionFromClientX(current.x + event.clientX - current.startX))
        .then(renderHandles);
    } else renderHandles();
  }

  function decorate(axis) {
    const block = axis._block;
    if (!block || axis._sharePanel) return;
    const panel = document.createElement("div");
    panel.className = "ephem-axis-sharing";
    const grip = document.createElement("button");
    grip.type = "button";
    grip.textContent = "↔ Drag axis card";
    grip.className = "ephem-axis-card-grip";
    grip.setAttribute("aria-label", "Drag axis card " + axis.axis_id);
    grip.addEventListener("pointerdown", event => {
      if (!arranging || busy || event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      grip.setPointerCapture(event.pointerId);
      draggedAxis = axis.axis_id;
      message("Drag " + axis.label + " onto a highlighted sharing target.");
      refreshDropTargets();
    });
    grip.addEventListener("pointerup", event => {
      if (draggedAxis !== axis.axis_id) return;
      const source = draggedAxis;
      draggedAxis = null;
      grip.releasePointerCapture(event.pointerId);
      const element = document.elementFromPoint(event.clientX, event.clientY);
      const target = element ? element.closest(".ephem-axis-drop") : null;
      if (target && target.dataset.axisId !== source) {
        mergeAxes(source, target.dataset.axisId);
      } else {
        message("Axis was not shared. Drop on a highlighted sharing target.");
      }
      refreshDropTargets();
    });
    grip.addEventListener("pointercancel", () => {
      draggedAxis = null;
      message("Axis sharing cancelled.");
      refreshDropTargets();
    });
    axis._dragGrip = grip;
    panel.appendChild(grip);
    const drop = document.createElement("div");
    drop.className = "ephem-axis-drop";
    drop.dataset.axisId = axis.axis_id;
    drop.textContent = "Drop axis here to share this scale";
    axis._dropTarget = drop;
    panel.appendChild(drop);
    const sharing = document.createElement("select");
    sharing.setAttribute("aria-label", "Share all quantities from " + axis.axis_id);
    sharing.addEventListener("change", () => {
      const target = sharing.value;
      if (target) mergeAxes(axis.axis_id, target);
    });
    axis._shareSelect = sharing;
    panel.appendChild(sharing);
    const list = document.createElement("div");
    axis._memberList = list;
    panel.appendChild(list);
    block.appendChild(panel);
    axis._sharePanel = panel;
  }

  function addOption(select, value, label) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    select.appendChild(option);
  }

  function refreshDropTargets() {
    axes.forEach(axis => {
      if (!axis._dropTarget) return;
      axis._dropTarget.hidden = !arranging;
      axis._dropTarget.classList.toggle("can-share", !!draggedAxis &&
        draggedAxis !== axis.axis_id && compatible(draggedAxis, axis.axis_id));
    });
  }

  function refresh() {
    if (!toolbar) return;
    if (axes.some(axis => !axis._block) && typeof buildAxisControls === "function") {
      axes.forEach(axis => {
        axis._sharePanel = null;
      });
      buildAxisControls();
    }
    axes.forEach(axis => {
      const spec = plot.layout[axis.layout_key] || {};
      axis.position = spec.position === undefined ? null : spec.position;
      axis.side = spec.side || "left";
      const assigned = members(axis.axis_id);
      if (axis._block) axis._block.hidden = assigned.length === 0;
      if (axis._labelElement) axis._labelElement.textContent = axis.label + " (" + axis.axis_id + ", " + axis.side + ")";
      if (axis._positionInput) axis._positionInput.value = axis.position === null ? "" : axis.position;
      decorate(axis);
      if (!axis._sharePanel) return;
      axis._dragGrip.hidden = !arranging;
      axis._dragGrip.draggable = false;
      axis._shareSelect.replaceChildren();
      addOption(axis._shareSelect, "", "Share all with…");
      axes.filter(target => target.axis_id !== axis.axis_id && compatible(axis.axis_id, target.axis_id))
        .forEach(target => addOption(axis._shareSelect, target.axis_id, target.label + " (" + target.axis_id + ")"));
      axis._shareSelect.disabled = busy || axis._shareSelect.options.length < 2;
      axis._shareSelect.title = signature(axis.axis_id)
        ? "Destination range and direction stay in effect."
        : "Known matching units are required to share axes.";
      axis._memberList.replaceChildren();
      assigned.forEach(trace => {
        const row = document.createElement("div");
        row.className = "ephem-axis-member";
        const label = document.createElement("span");
        label.textContent = trace.name;
        row.appendChild(label);
        const select = document.createElement("select");
        select.setAttribute("aria-label", "Axis for " + trace.name);
        addOption(select, axis.axis_id, axis.axis_id + " (current)");
        axes.filter(target => target.axis_id !== axis.axis_id && compatible(axis.axis_id, target.axis_id, [trace]))
          .forEach(target => addOption(select, target.axis_id, target.label + " (" + target.axis_id + ")"));
        select.disabled = busy || select.options.length < 2;
        select.addEventListener("change", () => assignTrace(trace.index, select.value));
        row.appendChild(select);
        if (assigned.length > 1) {
          const split = document.createElement("button");
          split.type = "button";
          split.textContent = "Separate";
          split.setAttribute("aria-label", "Separate " + trace.name + " axis");
          split.disabled = busy;
          split.addEventListener("click", () => splitTrace(trace.index));
          row.appendChild(split);
        }
        axis._memberList.appendChild(row);
      });
    });
    undoButton.disabled = busy || !history.length;
    refreshDropTargets();
    renderHandles();
  }

  const wrapper = document.getElementById("axis-editor-host");
  if (wrapper) {
    toolbar = document.createElement("div");
    toolbar.className = "ephem-axis-toolbar";
    const mode = document.createElement("label");
    const check = document.createElement("input");
    check.type = "checkbox";
    check.id = "arrange-axes";
    check.addEventListener("change", () => {
      if (drag) finishDrag(null, true);
      arranging = check.checked;
      refresh();
    });
    mode.appendChild(check);
    mode.appendChild(document.createTextNode(" Arrange axes"));
    toolbar.appendChild(mode);
    undoButton = document.createElement("button");
    undoButton.type = "button";
    undoButton.textContent = "Undo axis change";
    undoButton.addEventListener("click", undo);
    toolbar.appendChild(undoButton);
    const resetButton = document.createElement("button");
    resetButton.type = "button";
    resetButton.textContent = "Reset arrangement";
    resetButton.addEventListener("click", reset);
    toolbar.appendChild(resetButton);
    const hint = document.createElement("div");
    hint.className = "small";
    hint.textContent = "Enable Arrange axes. Drag an axis line, tick, label, or handle to move it. Drop on a highlighted axis to merge. Escape cancels. Matching units are required.";
    toolbar.appendChild(hint);
    status = document.createElement("div");
    status.id = "axis-editor-status";
    status.className = "small";
    status.setAttribute("role", "status");
    toolbar.appendChild(status);
    wrapper.appendChild(toolbar);
    handles = document.createElement("div");
    handles.className = "ephem-axis-handles";
    plot.parentElement.appendChild(handles);
    handles.addEventListener("pointerdown", event => {
      const element = event.target.closest("[data-ephem-axis]");
      if (!element || !arranging || busy || drag || event.button !== 0) return;
      const id = element.dataset.ephemAxis;
      const geometry = renderedAxes.get(id);
      if (!geometry) return;
      event.preventDefault();
      event.stopPropagation();
      element.setPointerCapture(event.pointerId);
      const ghost = document.createElement("div");
      ghost.className = "ephem-axis-ghost";
      ghost.style.top = geometry.rail.style.top;
      ghost.style.height = geometry.rail.style.height;
      handles.appendChild(ghost);
      drag = {axis: id, pointer: event.pointerId, startX: event.clientX, startY: event.clientY,
        x: geometry.x, element, ghost, target: null};
      previewDrag(event);
    });
    handles.addEventListener("pointermove", previewDrag);
    handles.addEventListener("pointerup", event => finishDrag(event));
    handles.addEventListener("pointercancel", event => finishDrag(event, true));
    handles.addEventListener("lostpointercapture", event => finishDrag(event, true));
    document.addEventListener("keydown", event => {
      if (event.key === "Escape" && drag) {
        event.preventDefault();
        finishDrag(null, true);
      }
    });
    const style = document.createElement("style");
    style.textContent = `
      .ephem-axis-toolbar { padding:8px; border:1px solid #ddd; border-radius:6px; margin-bottom:8px; }
      .ephem-axis-toolbar button { margin:0 4px; }
      .ephem-axis-toolbar .small { margin:6px 0 0; }
      .axis-block { padding:6px 8px; margin:4px 0; }
      .axis-block > summary > .row { display:inline-flex; vertical-align:middle; margin:0; }
      .ephem-axis-handles { position:absolute; inset:0; pointer-events:none; z-index:20; }
      .ephem-axis-handle { position:absolute; transform:translateX(-50%); pointer-events:auto;
        touch-action:none; cursor:ew-resize; border:1px solid #777; background:#fff7dc; border-radius:4px; }
      .ephem-axis-rail { position:absolute; width:1em; transform:translateX(-50%);
        background:#266da51a; border-inline:1px solid #266da557; }
      .ephem-axis-rail, .ephem-axis-text-target { pointer-events:auto; touch-action:none; cursor:ew-resize; }
      .ephem-axis-text-target { position:absolute; }
      .ephem-axis-text-target:hover { outline:1px solid #266da5; background:#266da51a; }
      .ephem-axis-rail.can-share, .ephem-axis-handle.can-share { background:#d9f2e3; border-color:#187044; }
      .ephem-axis-rail.merge-target, .ephem-axis-text-target.merge-target,
      .ephem-axis-handle.merge-target { outline:2px solid #187044; background:#28a36333; }
      .ephem-axis-rail.merge-blocked, .ephem-axis-text-target.merge-blocked,
      .ephem-axis-handle.merge-blocked { outline:2px solid #a32424; background:#a3242422; }
      .ephem-axis-ghost { position:absolute; transform:translateX(-50%); pointer-events:none;
        border-left:2px dashed #187044; width:0; color:#174c31; }
      .ephem-axis-ghost::after { content:attr(data-label); position:absolute; top:0; left:4px;
        background:#fff; border:1px solid #187044; border-radius:4px;
        font-size:12px; padding:4px; white-space:nowrap; }
      .ephem-axis-sharing { border-top:1px solid #ddd; padding-top:5px; margin-top:5px; }
      .ephem-axis-sharing > select { width:100%; margin:4px 0; }
      .ephem-axis-member { display:flex; flex-wrap:wrap; gap:4px; align-items:center; font-size:12px; margin:4px 0; }
      .ephem-axis-member select { min-width:0; max-width:100%; flex:1; }
      .ephem-axis-card-grip { cursor:grab; touch-action:none; }
      .ephem-axis-drop { padding:7px; border:1px dashed #888; font-size:12px; margin-top:4px; }
      .ephem-axis-drop.can-share { background:#e0f2e9; border-color:#187044; }
    `;
    document.head.appendChild(style);
    plot.on("plotly_afterplot", refresh);
    refresh();
  }
  return {moveAxis, mergeAxes, assignTrace, splitTrace, undo, reset, compatible, refresh};
}

if (ADD_AXIS_CONTROLS) {
  axisEditor = createEphemAxisEditor(document.getElementById(PLOT_ID), TRACE, AXES);
}
