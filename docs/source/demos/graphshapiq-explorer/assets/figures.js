// The figures of the GraphSHAP-IQ explorer's page (demos/graphshapiq-explorer/index.rst, the
// shapiq-demo-figure directive), in the system of the FIxLIP page's figures (fixlip/assets).
//
// Every figure explains one step of the write-up on the molecule that the explorer shows, for the
// question it asks. Choosing another molecule in the explorer, or in the selector of any figure,
// changes it in all of them: the event EVENT ({molecule, task, source}), which the explorer sends
// with source null and follows when a figure sends it with itself as the source. A figure that
// starts after the explorer reads ShapiqGraph.current. On a narrow page a figure has dots in place
// of the thumbnails, and on a touch screen a swipe sideways goes to the next molecule. The fixed
// figures (`fixed: true`) have no selector and do not follow the molecule.
//
// The figures read the explorer's data (data.js, window.SHAPIQ_GRAPHSHAPIQ_EXPLORER: the folded
// GNNs, the molecules, the explanations) and what ../compute/ wrote beyond it (figures-data.js,
// window.SHAPIQ_GRAPHSHAPIQ_EXPLORER_FIGURES, one part per script). They draw molecules with the
// shared library of the GraphSHAP-IQ demos (../../graphshapiq-common/assets/demo.js, ShapiqGraph)
// and can run the GNNs in the page (ShapiqGraph.predict). A figure is drawn at the width it has on
// the page, so its text keeps its size on a phone, and its colors are those of figures.css, so it
// follows the theme. Without JavaScript, a figure shows its description.
//
// A figure is an entry of FIGURES, in a marked section of its own below (one agent edits one
// section): `FIGURES.<name> = { fixed, reserve, draw(layer, c, state) }`. See the note above
// FIGURES for what `c` holds, and /mnt/project-files/graphshapiq-writeup/FRAME.md.
(() => {
  const figures = [...document.querySelectorAll("figure.graphshapiq-explorer-figure")];
  if (!figures.length) return;

  const G = window.ShapiqGraph; // the shared library, loaded before the demo's scripts
  const SVG = "http://www.w3.org/2000/svg";
  const EVENT = "graphshapiq-demo-molecule"; // as in demo.js
  const RED = [255, 13, 87]; // #FF0D57, raises the log-odds (as the demo and shapiq's plots)
  const BLUE = [30, 136, 229]; // #1E88E5, lowers them
  const RED_HEX = "#ff0d57";
  const BLUE_HEX = "#1e88e5";
  // the molecules in the explorer's order: by question, those with the question's pattern first
  // (MOLS in demo.js)
  const TASK_ORDER = ["mutagenic", "indole", "PAINS"];
  const root = figures[0].dataset.root;

  // -- helpers -------------------------------------------------------------------------------------

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const add = (parent, ...children) => {
    parent.append(...children.filter((child) => child != null));
    return parent;
  };
  const svgEl = (tag, attributes = {}, text) => {
    const node = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const range = (n) => [...Array(n).keys()];
  const sum = (values) => values.reduce((total, value) => total + value, 0);
  const mean = (values) => sum(values) / Math.max(1, values.length);
  const fmt = (value, digits = 2) => value.toFixed(digits).replace("-", "−");
  const signed = (value, digits = 2) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(digits)}`;
  const percent = (p) => (p > 0.995 ? ">99%" : p < 0.005 ? "<1%" : `${Math.round(100 * p)}%`);
  const sig = (x) => 1 / (1 + Math.exp(-x));
  const thousands = (value) => Math.round(value).toLocaleString("en-US");
  // a value as a color: red raises, blue lowers, the strength is the opacity
  const rgba = (value, top, strength = 0.85) => {
    const [r, g, b] = value >= 0 ? RED : BLUE;
    const alpha = top > 0 ? Math.min(Math.abs(value) / top, 1) * strength : 0;
    return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
  };
  const colorOf = (value) => (value >= 0 ? RED_HEX : BLUE_HEX);
  const largest = (values) => Math.max(1e-12, ...[...values].map(Math.abs));
  // a text with *emphasis* as nodes
  const rich = (text) =>
    text.split("*").map((part, k) => (k % 2 ? el("em", "", part) : document.createTextNode(part)));
  const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // a small generator of numbers that look random, the same for the same seed
  const noise = (seed) => {
    let state = [...String(seed)].reduce((hash, char) => (hash * 31 + char.charCodeAt(0)) >>> 0, 7);
    return () => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 2 ** 32;
    };
  };
  // a coalition as a bitmask of atoms (data.js) and back
  const bits = (mask) => {
    const atoms = [];
    for (let k = 0; mask; k++, mask = Math.floor(mask / 2)) if (mask % 2) atoms.push(k);
    return atoms;
  };
  const maskOf = (atoms) => atoms.reduce((mask, k) => mask + 2 ** k, 0);

  // A slider with its label and its value, in the page's style. `format` writes the value (e.g.
  // "n" for the last order), `values` lists the values the steps stand for (then the input runs
  // over their indices). A drag on it is not a swipe of the figure. `node.set(value)` moves it.
  const slider = (text, [min, max], value, onInput, { format = String, values = null } = {}) => {
    const node = el("label", "gsqf-slider");
    const input = el("input");
    const of = (v) => (values ? values.indexOf(v) : v);
    const at = (i) => (values ? values[i] : i);
    const [low, high] = values ? [0, values.length - 1] : [min, max];
    Object.assign(input, { type: "range", min: low, max: high, step: 1, value: of(value) });
    const output = el("output", "", format(value));
    // the part of the track left of the thumb, which the style sheet fills
    const fill = () => input.style.setProperty("--gsqf-part", (input.value - low) / (high - low || 1));
    node.set = (now) => {
      input.value = of(now);
      output.textContent = format(now);
      fill();
    };
    node.input = input;
    input.addEventListener("input", () => {
      const now = at(Number(input.value));
      output.textContent = format(now);
      fill();
      onInput(now);
    });
    fill();
    for (const type of ["touchstart", "touchmove"])
      node.addEventListener(type, (event) => event.stopPropagation(), { passive: true });
    return add(node, el("span", "", text), input, output);
  };

  // -- the data ------------------------------------------------------------------------------------

  let data = null; // the explorer's (data.js)
  let extra = null; // the figures' (figures-data.js): {<part>: ...}
  let MOLS = []; // the molecules, in the explorer's order
  let current = null; // {molecule, task}: the ids of the molecule and the question shown
  const explanations = new Map();

  const taskOf = (id) => data.tasks.find((t) => t.id === id);
  const moleculeOf = (id) => data.molecules.find((m) => m.id === id);
  // An explanation of the explorer (data.js, explanations["<molecule>/<task>"]: logOdds, p, empty,
  // budget, nAtoms, truth, kSII {"1".."4": [[mask, value]]}, moebius [[mask, value]],
  // moebiusCount), with its terms as lists. Only the strongest terms are in data.js (all singletons,
  // the 24 strongest groups and the 8 strongest of every atom, per order): a figure that needs all
  // of them computes them in ../compute/ (gnn.py).
  const explanationOf = (molecule, task) => {
    const key = `${molecule}/${task}`;
    if (!explanations.has(key)) {
      const e = data.explanations[key];
      if (!e) return null;
      // order: 1 to 4 (k-SII) or "M" (Möbius)
      const rows = (order) => (order === "M" || order === "n" ? e.moebius : e.kSII[String(order)] ?? []);
      const terms = (order) => rows(order).map(([mask, v]) => ({ atoms: bits(mask), v }));
      explanations.set(key, {
        ...e,
        key,
        rows,
        terms,
        // the values of single atoms: {atom: value}
        singles: (order) => Object.fromEntries(terms(order).filter((t) => t.atoms.length === 1).map((t) => [t.atoms[0], t.v])),
        // the groups of two atoms or more, the strongest first
        groups: (order) => terms(order).filter((t) => t.atoms.length > 1).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)),
      });
    }
    return explanations.get(key);
  };
  // The GNN of a question on a molecule whose `masked` atoms (a Set or a list) take the question's
  // baseline features: its log-odds, in the page (ShapiqGraph.predict, float64 on the float32 weights).
  const predict = (m, task, masked = []) => G.predict(data.symbols, m, task, masked instanceof Set ? masked : new Set(masked));
  const decodeFloats = (base64) => {
    const bin = atob(base64);
    const buf = new ArrayBuffer(bin.length);
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(buf);
  };
  const gnnSteps = (task) =>
    task._traceSteps ||
    (task._traceSteps = task.gnn.steps.map((s) => ({
      shape: s.shape,
      w: decodeFloats(s.w),
      b: decodeFloats(s.b),
      relu: s.relu,
      gather: s.gather,
      sum: s.sum,
    })));
  const gnnTraces = new Map();
  // Exact forward pass on the unmasked molecule `m`, cached per molecule and task: returns input
  // features `x` (n x 11), per-layer node embeddings `layers` ([h1, h2, h3], each n x 32), the
  // summed 32-dim graph embedding `pooled`, and the exact `logOdds` and probability `p`.
  function traceGNN(symbols, m, task) {
    const key = `${m.id}/${task.id}`;
    if (gnnTraces.has(key)) return gnnTraces.get(key);
    const nb = G.neighbors(m);
    const steps = gnnSteps(task);
    const x0 = m.atoms.map((a) => {
      const v = new Array(symbols.length).fill(0);
      let e = symbols.indexOf(a[0]);
      if (e < 0) e = symbols.length - 1;
      v[e] = 1;
      return v;
    });
    let cur = x0;
    let dim = symbols.length;
    const layers = [];
    let pooled = null;
    for (let idx = 0; idx < steps.length; idx++) {
      const s = steps[idx];
      if (idx > 0 && (s.gather || s.sum)) layers.push(cur);
      const [out, inp] = s.shape;
      if (s.gather) {
        cur = cur.map((row_, k) => {
          const r = row_.slice();
          for (const j of nb[k]) {
            const xj = cur[j];
            for (let d = 0; d < dim; d++) r[d] += xj[d];
          }
          return r;
        });
      }
      if (s.sum) {
        const z = new Array(dim).fill(0);
        for (const row_ of cur) for (let d = 0; d < dim; d++) z[d] += row_[d];
        pooled = z;
        cur = [z];
      }
      cur = cur.map((row_) => {
        const o = new Array(out);
        for (let r = 0; r < out; r++) {
          let acc = s.b[r];
          const at = r * inp;
          for (let d = 0; d < inp; d++) acc += s.w[at + d] * row_[d];
          o[r] = s.relu ? Math.max(0, acc) : acc;
        }
        return o;
      });
      dim = out;
    }
    const logOdds = cur[0][0];
    const result = { x: x0, layers, pooled, logOdds, p: sig(logOdds) };
    gnnTraces.set(key, result);
    return result;
  }

  // -- the motif: a molecule as shapiq's si_graph_plot draws it -------------------------------------

  // the hub of a hyperedge: the centre of its atoms, moved off any atom that sits there (as
  // createScene's hubOf in graphshapiq-common/assets/demo.js, which is not exported)
  function hubOf(g, group) {
    const { s, pos } = g;
    const P = group.map((k) => pos[k]);
    const x = mean(P.map((p) => p[0]));
    const y = mean(P.map((p) => p[1]));
    const clear = (cx, cy) => pos.every((p) => Math.hypot(p[0] - cx, p[1] - cy) >= 0.42 * s);
    if (clear(x, y)) return [x, y];
    const mx = mean(pos.map((p) => p[0]));
    const my = mean(pos.map((p) => p[1]));
    let [a, b] = [P[0], P[1]];
    let far = 0;
    for (const p of P)
      for (const q of P) {
        const d = Math.hypot(p[0] - q[0], p[1] - q[1]);
        if (d > far) [far, a, b] = [d, p, q];
      }
    let nx = -(b[1] - a[1]) / (far || 1);
    let ny = (b[0] - a[0]) / (far || 1);
    if (nx * (x - mx) + ny * (y - my) < 0) [nx, ny] = [-nx, -ny];
    for (const step of [0.5, 0.75, 1])
      for (const side of [1, -1]) {
        const cx = x + side * nx * step * s;
        const cy = y + side * ny * step * s;
        if (clear(cx, cy)) return [cx, cy];
      }
    return [x + nx * 0.5 * s, y + ny * 0.5 * s];
  }
  // a hyperedge of width w as two paths: the round ends, and the bands that narrow halfway (as
  // shapiq's _draw_fancy_hyper_edges, and the demo's edgePaths)
  function edgePaths(g, group, w) {
    const { pos } = g;
    const r = Math.max(0, w) / 2;
    const f = (v) => v.toFixed(2);
    const hub = group.length === 2 ? pos[group[1]] : hubOf(g, group);
    const from = group.length === 2 ? [group[0]] : group;
    const disc = ([x, y]) => `M${f(x - r)} ${f(y)}a${f(r)} ${f(r)} 0 1 1 ${f(2 * r)} 0a${f(r)} ${f(r)} 0 1 1 ${f(-2 * r)} 0Z`;
    let ends = disc(hub);
    let bands = "";
    for (const k of from) {
      const [px, py] = pos[k];
      const dx = hub[0] - px;
      const dy = hub[1] - py;
      const L = Math.hypot(dx, dy);
      ends += disc(pos[k]);
      if (L < 1e-6) continue;
      const nx = (-dy / L) * r;
      const ny = (dx / L) * r;
      const mx = px + dx / 2;
      const my = py + dy / 2;
      bands += `M${f(px - nx)} ${f(py - ny)}Q${f(mx)} ${f(my)} ${f(hub[0] - nx)} ${f(hub[1] - ny)}L${f(hub[0] + nx)} ${f(hub[1] + ny)}Q${f(mx)} ${f(my)} ${f(px + nx)} ${f(py + ny)}Z`;
    }
    return [ends, bands];
  }
  // the connected parts of a set of atoms
  function components(m, atoms) {
    const inside = new Set(atoms);
    const seen = new Set();
    const nb = G.neighbors(m);
    const parts = [];
    for (const a of atoms) {
      if (seen.has(a)) continue;
      const part = [];
      const todo = [a];
      seen.add(a);
      while (todo.length) {
        const k = todo.pop();
        part.push(k);
        for (const j of nb[k])
          if (inside.has(j) && !seen.has(j)) {
            seen.add(j);
            todo.push(j);
          }
      }
      parts.push(part);
    }
    return parts;
  }
  const asMap = (values) => (values instanceof Map ? Object.fromEntries(values) : Array.isArray(values) ? Object.fromEntries(values.map((v, k) => [k, v])) : values ?? {});

  // A molecule as the explorer draws it: bonds, an atom as a disc with the letter of its element
  // (carbons without), in a square of 100 x 100 that the SVG fills (its width is the CSS width, or
  // `size` pixels). Options, all optional:
  //   halos   {atom: value}       a halo around the atom, as the demo's Shapley values and
  //                               si_graph_plot's nodes: its size is the strength, red or blue
  //   tints   {atom: value}       the disc filled red or blue, the strength as the opacity
  //   groups  [{atoms, v, emph}]  hyperedges as si_graph_plot draws them (a band between two atoms,
  //                               bands to a hub for more); `emph` (0 to 1) fades one
  //   largest number              the scale of halos, tints and groups (default: the largest of
  //                               them, one scale for all as si_graph_plot)
  //   masked  Set                 masked atoms: gray, with a faint letter
  //   framed  Set                 atoms in an amber frame (what the figure points at)
  //   dim     Set                 the atoms that stay bright; the others step back
  //   truth   [atoms]             the outline of the question's pattern (light amber, as the demo)
  //   letters "hetero" | "all" | false   which atoms carry their letter (default "hetero")
  //   numbers boolean             the atom's index (from 1) beside it
  //   room, cap                   the share of the square the molecule fills, the longest bond
  //                               (ShapiqGraph.geom; defaults 72 and 14, as the demo)
  //   box     [x, y, w, h]        the part of the square shown (viewBox)
  //   label   string              the description for screen readers (default: the name)
  // It returns the <svg>, with `.geom` ({s, pos}: the bond length and the atoms' places in the
  // square), `.at(k)` (an atom's place) and `.layers` (truth, edges, halos, bonds, atoms, over: <g>
  // elements to draw into, e.g. svgEl("circle", ...) into `.layers.over`).
  function molecule(m, options = {}) {
    const { masked, framed, dim, truth, numbers = false, letters = "hetero", room = 72, cap = 14, box, size } = options;
    const g = G.geom(m, room, cap);
    const { s, pos } = g;
    const r = 0.27 * s;
    const halos = asMap(options.halos);
    const tints = asMap(options.tints);
    const groups = options.groups ?? [];
    const top = options.largest ?? largest([...Object.values(halos), ...Object.values(tints), ...groups.map((group) => group.v), 0]);
    const node = svgEl("svg", { class: "gsqf-molecule", viewBox: (box ?? [0, 0, 100, 100]).join(" "), role: "img", "aria-label": options.label ?? m.name });
    if (size) node.style.width = `${size}px`;
    const layers = {};
    for (const name of ["truth", "edges", "halos", "bonds", "atoms", "over"]) layers[name] = node.appendChild(svgEl("g", { class: `gsqf-${name}` }));
    // the pattern of the question: one outline around each match
    if (truth?.length) {
      const R = 0.54 * s;
      const w = 0.3 * s;
      for (const [cls, rad] of [["gsqf-lasso-out", R], ["gsqf-lasso-in", R - w]])
        for (const part of components(m, truth)) {
          const inside = new Set(part);
          for (const k of part) layers.truth.append(svgEl("circle", { class: cls, cx: pos[k][0], cy: pos[k][1], r: rad }));
          for (const [i, j] of m.bonds)
            if (inside.has(i) && inside.has(j)) layers.truth.append(svgEl("line", { class: cls, x1: pos[i][0], y1: pos[i][1], x2: pos[j][0], y2: pos[j][1], "stroke-width": 2 * rad }));
          for (const ring of m.rings ?? [])
            if (ring.every((k) => inside.has(k))) layers.truth.append(svgEl("polygon", { class: cls, points: ring.map((k) => pos[k].join(",")).join(" ") }));
        }
    }
    // the hyperedges, the weakest first so that the strongest lie on top
    for (const group of [...groups].sort((a, b) => Math.abs(a.v) - Math.abs(b.v))) {
      const strength = Math.min(1, Math.abs(group.v) / top);
      const emph = group.emph ?? 1;
      const [ends, bands] = edgePaths(g, group.atoms, (0.06 + 0.3 * strength) * s);
      const edge = svgEl("g", { class: "gsqf-edge", fill: colorOf(group.v), opacity: ((0.3 + 0.55 * strength) * emph).toFixed(3) });
      edge.append(svgEl("path", { d: ends }), svgEl("path", { d: bands }));
      layers.edges.append(edge);
    }
    for (const [k, v] of Object.entries(halos)) {
      const strength = Math.abs(v) / top;
      if (!(strength > 0.02)) continue;
      const [x, y] = pos[k];
      layers.halos.append(svgEl("circle", { class: "gsqf-halo", cx: x, cy: y, r: (r + (0.035 + 0.165 * strength) * s).toFixed(2), fill: colorOf(v) }));
    }
    G.skeleton(layers.bonds, m, 0.15, "gsqf-bond", g);
    m.atoms.forEach((atom, k) => {
      const [x, y] = pos[k];
      const faded = dim && !dim.has(k);
      const hidden = masked?.has(k);
      const cls = `gsqf-atom${hidden ? " gsqf-masked" : ""}${faded ? " gsqf-faded" : ""}`;
      const group = svgEl("g", { class: cls });
      group.append(svgEl("circle", { class: "gsqf-disc", cx: x, cy: y, r: r.toFixed(2) }));
      if (tints[k] != null && !hidden) group.append(svgEl("circle", { class: "gsqf-tint", cx: x, cy: y, r: r.toFixed(2), fill: rgba(tints[k], top) }));
      if (letters === "all" || (letters && atom[0] !== "C"))
        group.append(svgEl("text", { class: "gsqf-letter", x, y, "font-size": ((atom[0].length > 1 ? 0.26 : 0.32) * s).toFixed(2) }, atom[0]));
      if (numbers) group.append(svgEl("text", { class: "gsqf-number", x: x + 0.3 * s, y: y - 0.3 * s, "font-size": (0.22 * s).toFixed(2) }, String(k + 1)));
      if (framed?.has(k)) group.append(svgEl("circle", { class: "gsqf-frame", cx: x, cy: y, r: (r + 0.11 * s).toFixed(2) }));
      layers.atoms.append(group);
    });
    node.geom = g;
    node.at = (k) => pos[k];
    node.layers = layers;
    return node;
  }
  // a molecule's tile in a selector: its bonds, and a dot for every atom that is not carbon
  const tile = (m) => G.tile(m);

  // -- parts of a figure ---------------------------------------------------------------------------

  // a panel with a title over it
  const panel = (title, ...content) => {
    const node = el("div", "gsqf-panel");
    if (title != null) {
      const head = el("p", "gsqf-title");
      head.append(...(typeof title === "string" ? rich(title) : [title]));
      node.append(head);
    }
    return add(node, ...content);
  };
  // a labelled value, e.g. reading("log-odds", signed(3.98)); `className` "gsqf-up" or "gsqf-down"
  // colors the value
  const reading = (label, value, className = "") => {
    const node = el("p", "gsqf-reading");
    const strong = el("strong", className, value);
    return add(node, el("span", "", label), strong);
  };
  // panels side by side, which stack on a narrow figure: className "gsqf-two" ... "gsqf-five"
  const columns = (className, ...panels) => add(el("div", `gsqf-columns ${className}`.trim()), ...panels);
  // a legend: [[swatch class, text], ...], swatch classes gsqf-amber, gsqf-gray, gsqf-ink, gsqf-red,
  // gsqf-blue, gsqf-round, gsqf-solid, gsqf-dashed (combine them)
  const legend = (items) =>
    add(el("p", "gsqf-legend"), ...items.map(([swatch, text]) => add(el("span"), el("i", `gsqf-swatch ${swatch}`), text)));
  // a compact segmented toggle pill: options = [[value, label], ...]
  const toggle = (options, active, onChange, ariaLabel) => {
    const group = el("div", "gsqf-toggle");
    group.setAttribute("role", "group");
    if (ariaLabel) group.setAttribute("aria-label", ariaLabel);
    const buttons = options.map(([value, label]) => {
      const btn = el("button", "gsqf-toggle-btn", label);
      btn.type = "button";
      btn.setAttribute("aria-pressed", String(value === active));
      btn.addEventListener("click", () => {
        if (value === active) return;
        active = value;
        buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(options[i][0] === active)));
        onChange(value);
      });
      return btn;
    });
    for (const type of ["touchstart", "touchmove"])
      group.addEventListener(type, (event) => event.stopPropagation(), { passive: true });
    return add(group, ...buttons);
  };
  // subtle inline pill shown when a small molecule's receptive fields cover all atoms
  const indigoNudge = (n, hops, onChoose) => {
    const wrap = el("div", "gsqf-nudge");
    const btn = el(
      "button",
      "gsqf-nudge-btn",
      `All ${n} atoms fit in ${hops} ${hops === 1 ? "hop" : "hops"}. View Indigo (20 atoms) →`,
    );
    btn.type = "button";
    btn.addEventListener("click", () => onChoose("indigo"));
    return add(wrap, btn);
  };

  // A part that keeps the height of its highest form, so that nothing moves when the molecule or a
  // slider changes it. `forms` fill a probe of the part (a function each, given the empty probe);
  // the part gets their highest height as its min-height. Call it once the part is on the page
  // (the layer is, while a figure draws).
  const reserve = (part, forms) => {
    if (!part.isConnected) return;
    const width = part.getBoundingClientRect().width;
    if (!width) return;
    const probe = part.cloneNode(false);
    Object.assign(probe.style, { position: "absolute", visibility: "hidden", left: "0", top: "0", width: `${width}px`, minHeight: "0" });
    part.after(probe);
    let high = 0;
    for (const form of forms) {
      probe.replaceChildren();
      form(probe);
      high = Math.max(high, probe.getBoundingClientRect().height);
    }
    probe.remove();
    part.style.minHeight = `${Math.ceil(high)}px`;
  };

  // -- charts --------------------------------------------------------------------------------------

  // A chart as wide as its place on the page, in pixels, with its plot inside the margins. Its
  // height is a number, or a function of its margins and its width. Scales: `linear(domain,
  // pixels)` and `log(domain, pixels)` (base 10, domain > 0). Axes: `xAxis(x, ticks, label,
  // format)`, `yAxis(y, ticks, label, format)`, with `logTicks(low, high)` for a log axis and
  // `power` as its format (10², 10³, ...). `path(points, attributes)`, `draw(tag, attributes,
  // text)`, and `inset(...nodes)` centres a legend or title over the plot, not over the drawing.
  function chart(parent, height, margins = {}) {
    // where the texts of the figure are larger (figures.css, on a narrow page), so is their room
    const type = parseFloat(getComputedStyle(parent).getPropertyValue("--gsqf-type")) || 1;
    const m = { left: 44, right: 12, top: 12, bottom: 30, ...margins };
    for (const side of Object.keys(m)) m[side] = Math.round(m[side] * type);
    const width = Math.max(120, Math.floor(parent.getBoundingClientRect().width));
    if (typeof height === "function") height = height(m, width); // a height that follows the plot
    const svg = svgEl("svg", { class: "gsqf-chart", width, height, viewBox: `0 0 ${width} ${height}` });
    parent.append(svg);
    const box = { x0: m.left, x1: width - m.right, y0: m.top, y1: height - m.bottom };
    const draw = (tag, attributes, text) => svg.appendChild(svgEl(tag, attributes, text));
    const linear = (domain, pixels) => (value) =>
      pixels[0] + ((value - domain[0]) / (domain[1] - domain[0])) * (pixels[1] - pixels[0]);
    const log = (domain, pixels) => {
      const scale = linear(domain.map(Math.log10), pixels);
      return (value) => scale(Math.log10(value));
    };
    // a tick label: a string, or a list of [text, superscript] parts (power)
    const label = (attributes, text) => {
      if (typeof text === "string") return draw("text", attributes, text);
      const node = draw("text", attributes, text[0]);
      node.append(svgEl("tspan", { dy: -5 * type, "font-size": 9 * type }, text[1]));
      return node;
    };
    const xAxis = (x, ticks, text, format = (t) => fmt(t, 1)) => {
      draw("line", { class: "gsqf-axis", x1: box.x0, x2: box.x1, y1: box.y1, y2: box.y1 });
      for (const tick of ticks) label({ x: x(tick), y: box.y1 + 15 * type, "text-anchor": "middle" }, format(tick));
      if (text) draw("text", { x: (box.x0 + box.x1) / 2, y: height - 2, "text-anchor": "middle" }, text);
    };
    const yAxis = (y, ticks, text, format = (t) => fmt(t, 1)) => {
      for (const tick of ticks) {
        draw("line", { class: "gsqf-grid", x1: box.x0, x2: box.x1, y1: y(tick), y2: y(tick) });
        label({ x: box.x0 - 6, y: y(tick) + 4 * type, "text-anchor": "end" }, format(tick));
      }
      if (text)
        draw(
          "text",
          { x: 11 * type, y: (box.y0 + box.y1) / 2, "text-anchor": "middle", transform: `rotate(-90 ${11 * type} ${(box.y0 + box.y1) / 2})` },
          text,
        );
    };
    const path = (points, attributes) =>
      draw("path", { d: points.map(([x, y], k) => `${k ? "L" : "M"} ${x.toFixed(1)} ${y.toFixed(1)}`).join(" "), fill: "none", ...attributes });
    // A legend, a title or a reading of the chart lies over the middle of its plot, and not of the
    // drawing with its margins. Where this would break its line, it stays where it is.
    const inset = (...nodes) => {
      for (const node of nodes) {
        node.style.paddingInline = "";
        const high = node.getBoundingClientRect().height;
        node.style.paddingInline = `${m.left}px ${m.right}px`;
        if (node.getBoundingClientRect().height > high + 1) node.style.paddingInline = "";
      }
    };
    return { svg, width, height, box, margins: m, draw, linear, log, xAxis, yAxis, path, inset, type };
  }
  // whether a part lies at the right of another one, and not under it as on a narrow page
  const beside = (left, right) => right.getBoundingClientRect().left >= left.getBoundingClientRect().right;
  // a step that gives a handful of ticks for a range
  const stepOf = (low, high) => [0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100].find((step) => (high - low) / step <= 6) ?? 10 ** Math.ceil(Math.log10((high - low) / 6));
  const ticksOf = (low, high, step = stepOf(low, high)) => {
    const ticks = [];
    for (let t = Math.ceil(low / step - 1e-9) * step; t <= high + 1e-9; t += step) ticks.push(Math.round(t * 1e6) / 1e6);
    return ticks;
  };
  // the powers of ten from low to high (every `every`-th), for a log axis
  const logTicks = (low, high, every = 1) => {
    const ticks = [];
    for (let p = Math.ceil(Math.log10(low) - 1e-9); p <= Math.log10(high) + 1e-9; p += every) ticks.push(10 ** p);
    return ticks;
  };
  // a power of ten as a tick label: 1, 10, then 10² ... (pass as the format of an axis)
  const power = (value) => {
    const p = Math.round(Math.log10(value));
    return p === 0 ? "1" : p === 1 ? "10" : ["10", String(p).replace("-", "−")];
  };

  // A placeholder: the molecule shown with its Shapley values and the figure's name, until the
  // figure's agent draws the figure. (Remove once every figure is drawn.)
  const placeholder = (layer, c, name) => {
    const ex = c.ex;
    const art = c.molecule ? molecule(c.molecule, { halos: ex?.singles(1), truth: ex?.truth }) : null;
    if (art) art.classList.add("gsqf-placeholder-art");
    layer.append(
      panel(
        name,
        art,
        c.molecule ? reading(`log-odds of “${c.task.yes}”`, signed(ex.logOdds), ex.logOdds >= 0 ? "gsqf-up" : "gsqf-down") : null,
      ),
    );
  };

  // -- the figures ----------------------------------------------------------------------------------
  //
  // FIGURES.<name> = { fixed, reserve, draw(layer, c, state) } (or only the draw function):
  //   fixed    true for a figure that does not follow the molecule: no selector (arrangement,
  //            paper-approximation); its `c` has molecule, task and ex null
  //   reserve  false to keep the frame from reserving the stage's height (see below)
  //   draw     draws the figure into `layer`, an empty <div> that is already on the page, so that
  //            its width can be measured (charts do). It must add listeners only to what it draws.
  //   c        molecule  the molecule shown (data.js molecules[]: id, name, short, task, atoms
  //                      [[element, x, y, hydrogens, charge]], bonds [[i, j, order]], rings, ...)
  //            task      the question shown (data.js tasks[]: id, label, yes, no, gnn, baseline, ...):
  //                      the one the explorer asks, which is the molecule's own (`own`) unless the
  //                      reader asked another one in the explorer
  //            own       the molecule's own question (molecule.task as a task)
  //            ex        explanationOf(molecule.id, task.id)
  //            data      the explorer's data, extra: figures-data.js, part: extra[<name>]
  //            molecules the molecules in the explorer's order, tasks: data.tasks
  //            name      the figure's name, figure: its <figure>, width: the stage's width
  //            redraw()  draws the figure again (as a change, part by part: morph)
  //   state    an object of the figure that lasts while the page is open (a slider's place)
  // For a figure that follows the molecule, the frame draws it once more for every molecule into
  // a hidden probe, at every new width, and gives the stage the highest height (reserve), so that
  // the page does not move when the molecule changes. A probe gets a copy of `state`.
  const FIGURES = {};

  // ===== figure: pipeline =====
  // From a molecule to a prediction: Stage 1 traces one atom's expanding receptive field and live
  // embedding vector across Input -> Layer 1 -> Layer 2 -> Layer 3 (click/tap or Enter/Space on
  // any atom or matrix row to trace it); a visual connector links Layer 3's final embeddings into
  // Stage 2, where the real n x 32 atom-embedding matrix passes through Sum pooling into a 32d
  // graph embedding vector and a Linear readout maps it to the scalar log-odds and probability.
  FIGURES.pipeline = {
    draw(layer, c, state = {}) {
      const { molecule: m, task } = c;
      const d = c.part?.[`${m.id}/${task.id}`];
      if (!d) return placeholder(layer, c, "pipeline");
      const n = m.atoms.length;
      const dIn = data.symbols.length;
      const dHid = 32;
      const isProbe = layer.classList.contains("gsqf-probe");
      const trace = traceGNN(data.symbols, m, task);
      let focus = d.focus;
      if (!isProbe) {
        if (state.molId !== m.id || state.focus == null || state.focus < 0 || state.focus >= n) {
          state.molId = m.id;
          state.focus = d.focus;
        }
        focus = state.focus;
      }

      // BFS shortest-path bond distances from any focus atom
      const nb = G.neighbors(m);
      const computeHops = (src) => {
        const dist = Array(n).fill(Infinity);
        dist[src] = 0;
        for (let todo = [src]; todo.length; ) {
          const k = todo.shift();
          for (const j of nb[k]) {
            if (dist[j] === Infinity) {
              dist[j] = dist[k] + 1;
              todo.push(j);
            }
          }
        }
        return dist;
      };

      // Single-SVG crisp arrows (shaft + tip in the exact same coordinate system, centered on y = 6 or x = 6)
      const hArrowSvg = (cls, width = 56, tipLen = 7.5, halfH = 3.5) => {
        const y = 6;
        const xEnd = width - 1.5;
        const xBase = xEnd - tipLen;
        const svg = svgEl("svg", {
          class: cls,
          viewBox: `0 0 ${width} 12`,
          width: String(width),
          height: "12",
          "aria-hidden": "true",
        });
        svg.append(
          svgEl("line", { class: "gsqf-pl-arrow-shaft", x1: "1.5", y1: String(y), x2: (xBase + 1.2).toFixed(1), y2: String(y) }),
          svgEl("polygon", {
            class: "gsqf-pl-arrow-tip",
            points: `${xBase.toFixed(1)},${(y - halfH).toFixed(1)} ${xEnd.toFixed(1)},${y} ${xBase.toFixed(1)},${(y + halfH).toFixed(1)}`,
          }),
        );
        return svg;
      };

      const vArrowSvg = (cls, height = 20, tipLen = 6.5, halfW = 3.4) => {
        const x = 6;
        const yEnd = height - 1;
        const yBase = yEnd - tipLen;
        const svg = svgEl("svg", {
          class: cls,
          viewBox: `0 0 12 ${height}`,
          width: "12",
          height: String(height),
          "aria-hidden": "true",
        });
        svg.append(
          svgEl("line", { class: "gsqf-pl-arrow-shaft", x1: String(x), y1: "1.5", x2: String(x), y2: (yBase + 1.2).toFixed(1) }),
          svgEl("polygon", {
            class: "gsqf-pl-arrow-tip",
            points: `${(x - halfW).toFixed(1)},${yBase.toFixed(1)} ${x},${yEnd.toFixed(1)} ${(x + halfW).toFixed(1)},${yBase.toFixed(1)}`,
          }),
        );
        return svg;
      };

      const fmtEntry = (v, digits) => {
        const clean = Math.abs(v) < 0.5 * 10 ** -digits ? 0 : v;
        return fmt(clean, digits);
      };
      const vecPreview = (values, isInput) =>
        isInput
          ? `[${values.slice(0, 4).map((v) => fmtEntry(v, 1)).join(", ")}, …]`
          : `[${values.slice(0, 3).map((v) => fmtEntry(v, 2)).join(", ")}, …]`;

      // Crisp vector barcode SVG:
      //   mode === "onehot" : 0..1 baseline at bottom with subtle y=1 reference
      //   mode === "relu"   : 0..+ baseline at bottom
      //   mode === "signed" : -/0/+ centered zero baseline
      const fillBarcode = (svgNode, values, { mode = "relu" } = {}) => {
        const D = values.length;
        const step = D <= 16 ? 10 : 4;
        const pad = D <= 16 ? 1.3 : 0.6;
        const W = D * step;
        const H = 32;
        svgNode.setAttribute("viewBox", `0 0 ${W} ${H}`);
        const isSigned = mode === "signed";
        const isOneHot = mode === "onehot";
        const top = isOneHot ? 1 : Math.max(isSigned ? 0.25 : 0.5, largest(values));
        const parts = [];
        if (!isSigned) {
          const base = 29;
          const topY = 3;
          const maxH = base - topY;
          if (isOneHot) {
            parts.push(svgEl("line", { class: "gsqf-pl-bar-ref", x1: 0, x2: W, y1: topY, y2: topY }));
          }
          parts.push(svgEl("line", { class: "gsqf-pl-bar-axis", x1: 0, x2: W, y1: base, y2: base }));
          for (let k = 0; k < D; k++) {
            const v = values[k];
            const x = (k * step + pad).toFixed(1);
            const bw = (step - 2 * pad).toFixed(1);
            if (v <= 1e-6) {
              parts.push(svgEl("rect", { class: "gsqf-pl-bar-zero", x, y: base - 1.8, width: bw, height: 1.8, rx: 0.4 }));
            } else {
              const mag = Math.min(1, v / top);
              const bh = isOneHot ? mag * maxH : Math.max(2.6, Math.pow(mag, 0.78) * (maxH - 0.5));
              parts.push(
                svgEl("rect", {
                  class: "gsqf-pl-bar-pos",
                  x,
                  y: (base - bh).toFixed(2),
                  width: bw,
                  height: bh.toFixed(2),
                  rx: D <= 16 ? 1.1 : 0.6,
                  "fill-opacity": (isOneHot ? 0.96 : 0.44 + 0.56 * mag).toFixed(2),
                }),
              );
            }
          }
        } else {
          const mid = 16;
          const maxH = 13.2;
          parts.push(svgEl("line", { class: "gsqf-pl-bar-axis", x1: 0, x2: W, y1: mid, y2: mid }));
          for (let k = 0; k < D; k++) {
            const v = values[k];
            const x = (k * step + pad).toFixed(1);
            const bw = (step - 2 * pad).toFixed(1);
            const mag = Math.min(1, Math.abs(v) / top);
            if (mag < 0.015) {
              parts.push(svgEl("rect", { class: "gsqf-pl-bar-zero", x, y: mid - 0.85, width: bw, height: 1.7, rx: 0.4 }));
            } else {
              const bh = Math.max(2.0, Math.pow(mag, 0.72) * maxH);
              const pos = v >= 0;
              parts.push(
                svgEl("rect", {
                  class: pos ? "gsqf-pl-bar-pos" : "gsqf-pl-bar-neg",
                  x,
                  y: (pos ? mid - bh : mid).toFixed(2),
                  width: bw,
                  height: bh.toFixed(2),
                  rx: 0.5,
                  "fill-opacity": (pos ? 0.46 + 0.54 * mag : 0.44 + 0.52 * mag).toFixed(2),
                }),
              );
            }
          }
        }
        svgNode.replaceChildren(...parts);
      };

      // Annotated barcode widget with crisp HTML y-axis (0/1, 0/+, or +/0/−) and bottom x-axis (1 … D)
      const makeBarcodeWidget = ({ mode, dimCount, xUnit }) => {
        const yTicks =
          mode === "onehot" ? ["1", "0"] : mode === "relu" ? ["+", "0"] : ["+", "0", "−"];
        const yCol = el("div", `gsqf-pl-bc-y gsqf-pl-bc-y-${mode}`);
        yCol.setAttribute("aria-hidden", "true");
        for (const t of yTicks) yCol.append(el("span", "", t));

        const svg = svgEl("svg", { class: "gsqf-pl-barcode", preserveAspectRatio: "none", "aria-hidden": "true" });
        const plot = add(el("div", "gsqf-pl-bc-plot"), svg);

        const xAxis = add(
          el("div", "gsqf-pl-bc-x"),
          el("div", "gsqf-pl-bc-xrule"),
          add(
            el("div", "gsqf-pl-bc-xlabels"),
            el("span", "gsqf-pl-bc-xend", "1"),
            el("span", "gsqf-pl-bc-xunit", xUnit),
            el("span", "gsqf-pl-bc-xend", String(dimCount)),
          ),
        );
        xAxis.setAttribute("aria-hidden", "true");

        const corner = el("span", "gsqf-pl-bc-corner");
        corner.setAttribute("aria-hidden", "true");
        const node = add(el("div", "gsqf-pl-bc"), yCol, plot, corner, xAxis);
        return { node, svg };
      };

      const focusBadgeText = el("span", "gsqf-pl-focus-name");
      const focusDot = el("i", "gsqf-pl-dot");
      focusDot.setAttribute("aria-hidden", "true");

      // Real n x 32 embedding matrix rendered from trace.layers[2] (Stage 2, Step A)
      const matValues = trace.layers[2];
      const matTop = Math.max(0.15, largest(matValues.flat()));
      const cw = 4;
      const rh = 6;
      const matW = dHid * cw;
      const matH = n * rh;
      const matSvg = svgEl("svg", {
        class: "gsqf-pl-mat-svg",
        viewBox: `0 0 ${matW} ${matH}`,
        preserveAspectRatio: "none",
        role: "group",
        "aria-label": `${n} by ${dHid} matrix of final atom embeddings`,
      });
      const matRowGroups = [];
      const matRowHits = [];
      for (let r = 0; r < n; r++) {
        const rowG = svgEl("g", { class: "gsqf-pl-mat-row" });
        const y = r * rh;
        const vals = matValues[r];
        for (let col = 0; col < dHid; col++) {
          const v = vals[col];
          const mag = Math.min(1, Math.abs(v) / matTop);
          const cellAttrs = {
            x: (col * cw + 0.3).toFixed(2),
            y: (y + 0.45).toFixed(2),
            width: (cw - 0.6).toFixed(2),
            height: (rh - 0.9).toFixed(2),
            rx: "0.35",
          };
          if (mag < 0.025) {
            cellAttrs.class = "gsqf-pl-mat-zero";
          } else {
            const pos = v >= 0;
            cellAttrs.class = pos ? "gsqf-pl-bar-pos" : "gsqf-pl-bar-neg";
            cellAttrs["fill-opacity"] = (pos ? 0.24 + 0.76 * Math.pow(mag, 0.72) : 0.24 + 0.7 * Math.pow(mag, 0.72)).toFixed(2);
          }
          rowG.append(svgEl("rect", cellAttrs));
        }
        matSvg.append(rowG);
        matRowGroups.push(rowG);
      }
      const matFocusFrame = svgEl("rect", {
        class: "gsqf-pl-mat-focus-rect",
        x: "0.35",
        y: "0.35",
        width: (matW - 0.7).toFixed(2),
        height: (rh - 0.7).toFixed(2),
        rx: "0.6",
      });
      const matHoverFrame = svgEl("rect", {
        class: "gsqf-pl-mat-hover-rect",
        x: "0.35",
        y: "0.35",
        width: (matW - 0.7).toFixed(2),
        height: (rh - 0.7).toFixed(2),
        rx: "0.6",
      });
      matHoverFrame.style.display = "none";
      matSvg.append(matHoverFrame, matFocusFrame);

      // Left row indicator (e.g. "N7 ▸") dynamically positioned on the focused row
      const matMarkerText = el("span", "gsqf-pl-mat-tag-text");
      const matMarkerTip = svgEl("svg", {
        class: "gsqf-pl-mat-tag-tip",
        viewBox: "0 0 5 6",
        width: "5",
        height: "6",
        "aria-hidden": "true",
      });
      matMarkerTip.append(svgEl("polygon", { points: "0,0.4 4.8,3 0,5.6" }));
      const matMarker = add(el("span", "gsqf-pl-mat-tag"), matMarkerText, matMarkerTip);

      let panels = [];
      const setHovered = (idx, on) => {
        for (const p of panels) p.atomNodes[idx]?.classList.toggle("gsqf-pl-hover", on);
        if (on && idx !== focus) {
          matHoverFrame.setAttribute("y", (idx * rh + 0.35).toFixed(2));
          matHoverFrame.style.display = "";
        } else {
          matHoverFrame.style.display = "none";
        }
        matRowGroups[idx]?.classList.toggle("gsqf-pl-mat-row-hover", on);
      };

      const applyFocus = (active) => {
        const hops = computeHops(active);
        const atomWord = G.atomName(m, active).toLowerCase();
        const activeLabel = `${atomWord} ${active + 1}`;
        const shortTag = `${m.atoms[active][0]}${active + 1}`;
        focusBadgeText.textContent = activeLabel;
        matMarkerText.textContent = shortTag;
        matMarker.style.top = `${(((active + 0.5) / n) * 100).toFixed(2)}%`;
        matFocusFrame.setAttribute("y", (active * rh + 0.35).toFixed(2));
        matHoverFrame.style.display = "none";
        matRowGroups.forEach((rowG, r) => rowG.classList.toggle("gsqf-pl-mat-row-active", r === active));
        matRowHits.forEach((hit, r) => hit.setAttribute("aria-pressed", String(r === active)));

        const vecs = [trace.x[active], trace.layers[0][active], trace.layers[1][active], trace.layers[2][active]];
        const modes = ["onehot", "relu", "relu", "signed"];
        for (const p of panels) {
          const { l, art, glow, bondGroups, atomNodes, hits, countEl, barcodeSvg, numsEl } = p;
          const { s, pos } = art.geom;
          const glowParts = [];
          let count = 0;
          for (let k = 0; k < n; k++) {
            if (hops[k] <= l) {
              count += 1;
              glowParts.push(svgEl("circle", { cx: pos[k][0].toFixed(2), cy: pos[k][1].toFixed(2), r: (0.56 * s).toFixed(2) }));
            }
          }
          for (const [i, j] of m.bonds) {
            if (hops[i] <= l && hops[j] <= l) {
              glowParts.push(
                svgEl("line", {
                  x1: pos[i][0].toFixed(2),
                  y1: pos[i][1].toFixed(2),
                  x2: pos[j][0].toFixed(2),
                  y2: pos[j][1].toFixed(2),
                  "stroke-width": (0.7 * s).toFixed(2),
                }),
              );
            }
          }
          glow.replaceChildren(...glowParts);
          for (const bg of bondGroups) {
            const outside = !(hops[bg.i] <= l && hops[bg.j] <= l);
            for (const line of bg.lines) line.classList.toggle("gsqf-faded", outside);
          }
          atomNodes.forEach((node, k) => {
            const inField = hops[k] <= l;
            node.classList.toggle("gsqf-faded", !inField);
            node.classList.toggle("gsqf-pl-source", k === active);
            node.classList.toggle("gsqf-pl-in", k !== active && inField);
          });
          hits.forEach((hit, k) => hit.setAttribute("aria-pressed", String(k === active)));
          const countText = l > 0 && count === n ? `all ${n} atoms` : `${count} ${count === 1 ? "atom" : "atoms"}`;
          countEl.textContent = countText;
          fillBarcode(barcodeSvg, vecs[l], { mode: modes[l] });
          numsEl.textContent = vecPreview(vecs[l], l === 0);
          const stepLabel = l === 0 ? "at input" : `after ${l} ${l === 1 ? "layer" : "layers"}`;
          art.setAttribute("aria-label", `${m.name}: receptive field of ${activeLabel} ${stepLabel} (${countText})`);
        }
      };

      const selectFocus = (idx) => {
        if (idx === focus) return;
        focus = idx;
        if (!isProbe) {
          state.molId = m.id;
          state.focus = idx;
        }
        applyFocus(focus);
      };

      // Interactive row hits on the n x 32 matrix (syncs hover and click with top molecule panels)
      if (!isProbe) {
        for (let r = 0; r < n; r++) {
          const hit = svgEl("rect", {
            class: "gsqf-pl-mat-hit",
            x: "0",
            y: String(r * rh),
            width: String(matW),
            height: String(rh),
            role: "button",
            tabindex: "0",
            "aria-pressed": "false",
            "aria-label": `Trace ${G.atomName(m, r).toLowerCase()} (atom ${r + 1}, row ${r + 1} of ${n})`,
          });
          hit.addEventListener("click", (event) => {
            event.stopPropagation();
            selectFocus(r);
          });
          hit.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              selectFocus(r);
            }
          });
          hit.addEventListener("pointerenter", () => setHovered(r, true));
          hit.addEventListener("pointerleave", () => setHovered(r, false));
          matSvg.append(hit);
          matRowHits.push(hit);
        }
      }

      const STEP_SPECS = [
        { title: "Input", mode: "onehot", dimCount: dIn, dimBadge: `${dIn}d`, xUnit: "elem dims" },
        { title: "Layer 1", mode: "relu", dimCount: dHid, dimBadge: `${dHid}d`, xUnit: "dims" },
        { title: "Layer 2", mode: "relu", dimCount: dHid, dimBadge: `${dHid}d`, xUnit: "dims" },
        { title: "Layer 3", mode: "signed", dimCount: dHid, dimBadge: `${dHid}d`, xUnit: "dims" },
      ];
      panels = STEP_SPECS.map((spec, l) => {
        const art = molecule(m, { room: 84, cap: 16, label: "" });
        art.classList.add("gsqf-pl-interactive");
        const glow = svgEl("g", { class: "gsqf-pl-glow" });
        art.layers.truth.append(glow);
        // map each bond to its SVG line elements (1, 2, or 3 lines by bond order)
        const rawLines = [...art.layers.bonds.children];
        const bondGroups = [];
        let at = 0;
        for (const [i, j, order] of m.bonds) {
          const count = order >= 3 ? 3 : order === 2 ? 2 : 1;
          bondGroups.push({ i, j, lines: rawLines.slice(at, at + count) });
          at += count;
        }
        const atomNodes = [...art.layers.atoms.children];
        const { s, pos } = art.geom;
        const hits = [];
        if (!isProbe) {
          m.atoms.forEach((_, idx) => {
            const [x, y] = pos[idx];
            const hit = svgEl("circle", {
              class: "gsqf-pl-hit",
              cx: x.toFixed(2),
              cy: y.toFixed(2),
              r: (0.48 * s).toFixed(2),
              role: "button",
              tabindex: "0",
              "aria-pressed": "false",
              "aria-label": `Trace ${G.atomName(m, idx).toLowerCase()} (atom ${idx + 1})`,
            });
            hit.addEventListener("click", (event) => {
              event.stopPropagation();
              selectFocus(idx);
            });
            hit.addEventListener("keydown", (event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                selectFocus(idx);
              }
            });
            hit.addEventListener("pointerenter", () => setHovered(idx, true));
            hit.addEventListener("pointerleave", () => setHovered(idx, false));
            art.layers.over.append(hit);
            hits.push(hit);
          });
        }
        const hopsLabel = l === 0 ? "0 hops" : l === 1 ? "1 hop" : `${l} hops`;
        const countEl = el("strong", "gsqf-pl-count");
        const meta = add(
          el("p", "gsqf-pl-meta"),
          el("span", "gsqf-pl-hops", hopsLabel),
          el("span", "gsqf-pl-sep", "·"),
          countEl,
        );
        const cardHead = add(
          el("div", "gsqf-pl-card-head"),
          el("p", "gsqf-title", spec.title),
          el("span", `gsqf-pl-dim${l === 0 ? " gsqf-pl-dim-in" : ""}`, spec.dimBadge),
        );
        const bc = makeBarcodeWidget({ mode: spec.mode, dimCount: spec.dimCount, xUnit: spec.xUnit });
        const numsEl = el("code", "gsqf-pl-nums");
        const vecBox = add(el("div", "gsqf-pl-vec"), bc.node, numsEl);
        const card = add(
          el("div", "gsqf-pl-card"),
          cardHead,
          add(el("div", "gsqf-pl-art"), art),
          meta,
          vecBox,
        );
        return { l, art, glow, bondGroups, atomNodes, hits, countEl, barcodeSvg: bc.svg, numsEl, card };
      });

      applyFocus(focus);

      const head = add(
        el("div", "gsqf-pl-head"),
        add(
          el("div", "gsqf-pl-head-left"),
          el("span", "gsqf-pl-stage", "Message passing"),
          add(el("span", "gsqf-pl-focus-pill"), focusDot, focusBadgeText),
        ),
        el("span", "gsqf-pl-hint", "Click any atom or matrix row to trace it"),
      );

      const stepsWrap = el("div", "gsqf-pl-steps");
      panels.forEach((p, idx) => {
        if (idx > 0) stepsWrap.append(add(el("span", "gsqf-pl-arrow"), hArrowSvg("gsqf-pl-step-svg", 14, 5.2, 3.0)));
        stepsWrap.append(p.card);
      });

      // Physical connector from Layer 3's final embeddings into Stage 2's n x 32 embedding matrix
      const bridgeSvg = svgEl("svg", { class: "gsqf-pl-bridge-svg", "aria-hidden": "true" });
      const bridgeLabel = el("span", "gsqf-pl-bridge-label", `final embeddings of all ${n} atoms`);
      const bridgeWide = add(el("div", "gsqf-pl-bridge-wide"), bridgeSvg, bridgeLabel);
      const bridgeNarrow = add(
        el("div", "gsqf-pl-bridge-narrow"),
        vArrowSvg("gsqf-pl-bridge-down", 18, 5.8, 3.2),
        el("span", "", `final embeddings of all ${n} atoms`),
      );
      const bridge = add(el("div", "gsqf-pl-bridge"), bridgeWide, bridgeNarrow);
      bridge.setAttribute("aria-hidden", "true");

      // Stage 2: Tensor shape progression (n x 32 matrix -> 32 vector -> 1 scalar)
      const pct = (p) => (p > 0.999 ? ">99.9%" : p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(1)}%`);
      const tone = trace.logOdds >= 0 ? "gsqf-up" : "gsqf-down";

      const shapePill = (dims, kind) =>
        add(el("span", "gsqf-pl-shape"), el("code", "gsqf-pl-shape-dims", dims), document.createTextNode(` ${kind}`));

      // Step A: Real n x 32 embedding matrix with brackets, left n-atoms label, focused-row tag, and 32-dims axis
      const matYLabel = el("span", "gsqf-pl-mat-ylabel", `${n} atoms`);
      matYLabel.setAttribute("aria-hidden", "true");
      const matTagRail = add(el("div", "gsqf-pl-mat-rail"), matMarker);
      matTagRail.setAttribute("aria-hidden", "true");
      const matFrame = add(el("div", "gsqf-pl-mat-frame"), matSvg);
      const matXAxis = add(
        el("div", "gsqf-pl-mat-x"),
        el("div", "gsqf-pl-bc-xrule"),
        el("span", "gsqf-pl-mat-xlabel", `${dHid} dims`),
      );
      matXAxis.setAttribute("aria-hidden", "true");
      const matSpacers = [el("span", "gsqf-pl-mat-sp"), el("span", "gsqf-pl-mat-sp")];
      matSpacers.forEach((sp) => sp.setAttribute("aria-hidden", "true"));
      const matBlock = add(
        el("div", "gsqf-pl-mat"),
        matYLabel,
        matTagRail,
        matFrame,
        matSpacers[0],
        matSpacers[1],
        matXAxis,
      );
      const stepA = add(
        el("div", "gsqf-pl-vec-box gsqf-pl-mat-box"),
        add(el("div", "gsqf-pl-box-head"), el("strong", "gsqf-pl-box-title", "Atom embeddings"), shapePill(`${n} × ${dHid}`, "matrix")),
        matBlock,
      );

      // Operator connector helper: single crisp inline SVG (horizontal on desktop, vertical downward on mobile)
      const opStep = (label, subtitleNodes) => {
        const sub = el("span", "gsqf-pl-op-sub");
        sub.append(...(Array.isArray(subtitleNodes) ? subtitleNodes : [document.createTextNode(subtitleNodes)]));
        const hSvg = hArrowSvg("gsqf-pl-op-svg gsqf-pl-op-svg-h", 54, 7.5, 3.6);
        const vSvg = vArrowSvg("gsqf-pl-op-svg gsqf-pl-op-svg-v", 22, 6.2, 3.4);
        return add(el("div", "gsqf-pl-op-step"), el("span", "gsqf-pl-op-label", label), hSvg, vSvg, sub);
      };

      // Step B: Pooled 32-dim signed graph embedding barcode + numeric preview
      const pooledBc = makeBarcodeWidget({ mode: "signed", dimCount: dHid, xUnit: "dims" });
      fillBarcode(pooledBc.svg, trace.pooled, { mode: "signed" });
      const stepB = add(
        el("div", "gsqf-pl-vec-box gsqf-pl-pool-box"),
        add(el("div", "gsqf-pl-box-head"), el("strong", "gsqf-pl-box-title", "Graph embedding"), shapePill(String(dHid), "vector")),
        add(el("div", "gsqf-pl-pool-bar"), pooledBc.node),
        el("code", "gsqf-pl-nums gsqf-pl-pool-nums", vecPreview(trace.pooled, false)),
      );

      // Step C: Prediction scalar box
      const predBody = add(
        el("div", "gsqf-pl-pred-body"),
        el("span", "gsqf-pl-pred-label", "log-odds"),
        el("strong", "gsqf-pl-pred-score", signed(trace.logOdds)),
        el("span", "gsqf-pl-pred-prob", `${pct(trace.p)} ${task.yes}`),
      );
      const pred = add(
        el("div", `gsqf-pl-vec-box gsqf-pl-pred ${tone}`),
        add(el("div", "gsqf-pl-box-head"), el("strong", "gsqf-pl-box-title", "Prediction"), shapePill("1", "scalar")),
        predBody,
      );

      const readout = add(
        el("div", "gsqf-pl-readout"),
        add(
          el("div", "gsqf-pl-flow"),
          stepA,
          opStep("Sum pooling", `sum over ${n} atoms`),
          stepB,
          opStep("Linear readout", rich("*w* · *h* + *b*")),
          pred,
        ),
        el(
          "p",
          "gsqf-pl-note",
          `Each atom’s 32-value embedding blends everything within 3 bonds. Sum pooling adds all ${n} rows into one graph embedding, and a linear layer maps it to the log-odds.`,
        ),
      );

      layer.append(head, stepsWrap, bridge, readout);

      // Align the desktop S-connector directly from Layer 3's bottom center to Step A's top center
      const layerRect = layer.getBoundingClientRect();
      const l3Rect = panels[3].card.getBoundingClientRect();
      const stepARect = stepA.getBoundingClientRect();
      const W = Math.max(200, layerRect.width || c.width || 600);
      const H = 38;
      const x1 = l3Rect.width ? l3Rect.left + l3Rect.width / 2 - layerRect.left : W * 0.885;
      const x2 = stepARect.width ? stepARect.left + stepARect.width / 2 - layerRect.left : W * 0.16;
      const ym = 17;
      const rad = Math.min(9, Math.abs(x1 - x2) / 4);
      bridgeSvg.setAttribute("viewBox", `0 0 ${W.toFixed(1)} ${H}`);
      const dPath =
        x1 > x2 + 20
          ? `M ${x1.toFixed(1)} 0 L ${x1.toFixed(1)} ${(ym - rad).toFixed(1)} Q ${x1.toFixed(1)} ${ym} ${(x1 - rad).toFixed(1)} ${ym} L ${(x2 + rad).toFixed(1)} ${ym} Q ${x2.toFixed(1)} ${ym} ${x2.toFixed(1)} ${(ym + rad).toFixed(1)} L ${x2.toFixed(1)} ${H - 6}`
          : `M ${x2.toFixed(1)} 0 L ${x2.toFixed(1)} ${H - 6}`;
      bridgeSvg.replaceChildren(
        svgEl("path", { class: "gsqf-pl-bridge-path", d: dPath }),
        svgEl("polygon", {
          class: "gsqf-pl-bridge-tip",
          points: `${(x2 - 4).toFixed(1)},${H - 7} ${(x2 + 4).toFixed(1)},${H - 7} ${x2.toFixed(1)},${H - 0.5}`,
        }),
      );
      bridgeLabel.style.left = `${(((x1 + x2) / 2 / W) * 100).toFixed(2)}%`;
    },
  };
  // ===== end: pipeline =====

  // ===== figure: nitro =====
  // An interaction measured on the model: the pair of atoms with the strongest 2-SII, added alone and
  // together, first to the molecule with all other atoms masked (the discrete derivative there is
  // the pair's Möbius interaction), then to random maskings of the other atoms (its average estimates
  // the pair's 2-SII). Bars as the FIxLIP page's `interaction`. Data: compute/nitro.py.
  FIGURES.nitro = {
    draw(layer, c) {
      const { molecule: m, task } = c;
      const d = c.part?.[`${m.id}/${task.id}`];
      if (!d) return placeholder(layer, c, "nitro");
      const [i, j] = d.pair;
      // the molecule with the two atoms framed, and i and j beside them, away from their bonds
      const art = molecule(m, { framed: new Set([i, j]), label: `${m.name}: the two atoms of the pair` });
      const { s, pos } = art.geom;
      // the place around the atom farthest from every atom, bond and the other name
      const taken = [...pos, ...m.bonds.map(([a, b]) => [(pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2])];
      for (const [k, letter] of [[i, "i"], [j, "j"]]) {
        const [x, y] = pos[k];
        let best = null;
        for (let step = 0; step < 16; step++) {
          const angle = (step / 16) * 2 * Math.PI - Math.PI / 2; // from above, clockwise
          const p = [x + 0.68 * s * Math.cos(angle), y + 0.68 * s * Math.sin(angle)];
          const room = Math.min(...taken.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1])));
          if (!best || room > best.room + 1e-6) best = { p, room };
        }
        taken.push(best.p);
        art.layers.over.append(svgEl("text", { class: "gsqf-nt-name", x: best.p[0].toFixed(2), y: best.p[1].toFixed(2), "font-size": (0.46 * s).toFixed(2) }, letter));
      }
      const { alone, random } = d;
      const groups = [
        ["All other atoms masked", alone, "Surplus", ["GraphSHAP-IQ (exact)", d.moebius]],
        [`Random maskings of the other atoms (mean of ${d.samples})`, random, "Avg. surplus", ["GraphSHAP-IQ (exact)", d.sii]],
      ];
      const all = groups.flatMap(([, g, , [, v]]) => [g.i, g.j, g.both, g.interaction, v]);
      const step = stepOf(Math.min(0, ...all), Math.max(0, ...all));
      const low = Math.floor(Math.min(0, ...all) / step - 1e-9) * step;
      const high = Math.ceil(Math.max(0, ...all) / step - 1e-9) * step;
      const ticks = ticksOf(low, high, step);
      const at = (v) => ((v - low) / (high - low)) * 100;
      const bars = el("div", "gsqf-nt-bars");
      const bar = (label, value, kind) => {
        const track = el("span", "gsqf-nt-track");
        const tone = kind === "sign" ? (value >= 0 ? "up" : "down") : kind;
        const fill = el("span", `gsqf-nt-fill gsqf-nt-${tone}`);
        const [a, b] = [at(Math.min(0, value)), at(Math.max(0, value))];
        fill.style.left = `${a}%`;
        fill.style.width = `${Math.max(b - a, 0.6)}%`;
        const origin = el("span", "gsqf-nt-origin");
        origin.style.left = `${at(0)}%`;
        const number = el("span", `gsqf-nt-number${kind === "sign" ? (value >= 0 ? " gsqf-up" : " gsqf-down") : ""}`, signed(value));
        add(bars, add(el("span", "gsqf-nt-label"), ...rich(label)), add(track, fill, origin), number);
      };
      for (const [title, g, surplusLabel, [name, value]] of groups) {
        bars.append(el("p", "gsqf-nt-group", title));
        bar("Atom *i* added", g.i, "gray");
        bar("Atom *j* added", g.j, "gray");
        bar("Both added", g.both, "ink");
        bar(surplusLabel, g.interaction, "sign");
        bar(name, value, "amber");
      }
      // the axis under the bars: ticks of the log-odds
      const axis = el("span", "gsqf-nt-axis");
      // the shortest form of a tick (0.5, not 0.50)
      const short = (t) => String(Math.round(t * 100) / 100).replace("-", "−");
      const labels = ticks.map((t) => {
        const tick = el("span", "", short(t));
        tick.style.left = `${at(t)}%`;
        axis.append(tick);
        return tick;
      });
      add(bars, el("span"), axis, el("span"), el("span"), el("span", "gsqf-nt-unit", "change of the log-odds"), el("span"));
      layer.append(
        add(
          el("div", "gsqf-nt"),
          panel(`Atoms *i* (${m.atoms[i][0]}) and *j* (${m.atoms[j][0]})`, add(el("div", "gsqf-nt-art"), art)),
          bars,
        ),
      );
      // on a narrow track, every other tick keeps its label (zero always)
      const room = axis.getBoundingClientRect().width / Math.max(1, ticks.length - 1);
      const widest = Math.max(...labels.map((label) => label.getBoundingClientRect().width));
      if (room && room < widest + 10) {
        const zero = ticks.findIndex((t) => Math.abs(t) < 1e-9);
        labels.forEach((label, k) => (k - zero) % 2 && (label.style.visibility = "hidden"));
      }
    },
  };
  // ===== end: nitro =====

  // ===== figure: maskings =====
  // Four maskings of the graph game: all atoms, all masked, a substructure masked (amber frames),
  // and a live interactive card ("Try masking", initialized to the random masking) where clicking
  // or pressing Enter/Space on any atom toggles its mask and recomputes the GNN prediction live.
  // Data: compute/maskings.py (the substructure of every molecule is chosen there).
  FIGURES.maskings = {
    draw(layer, c, state) {
      const { molecule: m, task } = c;
      const rows = c.part?.[`${m.id}/${task.id}`];
      if (!rows) return placeholder(layer, c, "maskings");
      const pct = (p) => (p > 0.999 ? ">99.9%" : p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(1)}%`);
      const key = `${m.id}/${task.id}`;
      const isProbe = layer.classList.contains("gsqf-probe");
      const panels = rows.map((row, k) => {
        if (k < 3) {
          const masked = new Set(row.masked);
          const title = k === 1 ? "All masked" : row.title;
          const art = molecule(m, { room: 84, cap: 16, masked, framed: k === 2 ? masked : null, label: `${m.name}: ${title.toLowerCase()}` });
          return panel(
            title,
            add(el("div", "gsqf-ms-art"), art),
            add(
              el("div", "gsqf-ms-readings"),
              reading("probability", pct(row.p)),
              reading("log-odds", signed(row.logOdds), row.logOdds >= 0 ? "gsqf-up" : "gsqf-down"),
            ),
          );
        }
        // 4th card: live click-to-mask initialized to the preset random masking
        const initial = row.masked;
        const initialSet = new Set(initial);
        const live = new Set(!isProbe && state.maskings?.key === key ? state.maskings.atoms : initial);
        const sameAsInitial = () => live.size === initialSet.size && [...live].every((a) => initialSet.has(a));
        const initLogOdds = sameAsInitial() ? row.logOdds : predict(m, task, live);
        const initP = sameAsInitial() ? row.p : sig(initLogOdds);
        const art = molecule(m, { room: 84, cap: 16, masked: live, label: `${m.name}: interactive masking. Click or press Enter on atoms to toggle` });
        art.classList.add("gsqf-ms-interactive");
        const { s, pos } = art.geom;
        const atomNodes = [...art.layers.atoms.children];
        const probRow = reading("probability", pct(initP));
        const probVal = probRow.querySelector("strong");
        const oddsRow = reading("log-odds", signed(initLogOdds), initLogOdds >= 0 ? "gsqf-up" : "gsqf-down");
        const oddsVal = oddsRow.querySelector("strong");
        const resetBtn = el("button", "gsqf-ms-reset", "Reset");
        resetBtn.type = "button";
        const hits = [];
        const updateLive = () => {
          if (!isProbe) state.maskings = { key, atoms: [...live] };
          const atDefault = sameAsInitial();
          const logOdds = atDefault ? row.logOdds : predict(m, task, live);
          const p = atDefault ? row.p : sig(logOdds);
          probVal.textContent = pct(p);
          oddsVal.textContent = signed(logOdds);
          oddsVal.className = logOdds >= 0 ? "gsqf-up" : "gsqf-down";
          resetBtn.disabled = atDefault;
          atomNodes.forEach((node, idx) => node.classList.toggle("gsqf-masked", live.has(idx)));
          hits.forEach((hit, idx) => {
            const isMasked = live.has(idx);
            hit.setAttribute("aria-pressed", String(isMasked));
            hit.setAttribute("aria-label", `${G.atomName(m, idx)} ${idx + 1}: ${isMasked ? "masked, activate to unmask" : "present, activate to mask"}`);
          });
        };
        m.atoms.forEach((_, idx) => {
          const [x, y] = pos[idx];
          const isMasked = live.has(idx);
          const hit = svgEl("circle", {
            class: "gsqf-ms-hit",
            cx: x.toFixed(2),
            cy: y.toFixed(2),
            r: (0.48 * s).toFixed(2),
            role: "button",
            tabindex: "0",
            "aria-pressed": String(isMasked),
            "aria-label": `${G.atomName(m, idx)} ${idx + 1}: ${isMasked ? "masked, activate to unmask" : "present, activate to mask"}`,
          });
          const toggleAtom = () => {
            if (live.has(idx)) live.delete(idx);
            else live.add(idx);
            updateLive();
          };
          hit.addEventListener("click", (event) => {
            event.stopPropagation();
            toggleAtom();
          });
          hit.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              toggleAtom();
            }
          });
          hit.addEventListener("pointerenter", () => atomNodes[idx].classList.add("gsqf-ms-hover"));
          hit.addEventListener("pointerleave", () => atomNodes[idx].classList.remove("gsqf-ms-hover"));
          art.layers.over.append(hit);
          hits.push(hit);
        });
        resetBtn.disabled = sameAsInitial();
        resetBtn.addEventListener("click", () => {
          live.clear();
          for (const a of initial) live.add(a);
          updateLive();
        });
        const controls = add(el("div", "gsqf-ms-controls"), el("span", "gsqf-ms-hint", "Click atoms to mask"), resetBtn);
        const card = panel("Try masking", add(el("div", "gsqf-ms-art"), art), add(el("div", "gsqf-ms-readings"), probRow, oddsRow), controls);
        card.classList.add("gsqf-ms-try");
        return card;
      });
      layer.append(columns("gsqf-four", ...panels));
    },
  };
  // ===== end: maskings =====

  // ===== figure: order =====
  // The SI-Graph of the molecule at the explanation order the slider sets (k = 1 to 4, and n for the
  // Möbius interactions), drawn as the explorer draws it: every atom's own value as a halo, the
  // strongest groups as hyperedges (data.js keeps only those), one scale per order. Beside it, a
  // table of all five orders from the complete explanations (../compute/order.py): how many
  // non-zero contributions each has, and their sum, which is the same for every order (efficiency).
  // The slider changes the drawing and the column in place (no redraw: the drag goes on).
  {
    const ORDERS = [1, 2, 3, 4, "n"];
    const NAMES = { 1: "SV", 2: "2-SII", 3: "3-SII", 4: "4-SII", n: "MI" };
    const TITLES = { 1: "Shapley values, *k* = 1", 2: "2-SII, *k* = 2", 3: "3-SII, *k* = 3", 4: "4-SII, *k* = 4", n: "Möbius interactions, *k* = *n*" };
    const rowsKey = (k) => (k === "n" ? "M" : k);
    // the SI-Graph of an order, as the explorer chooses what it shows (demo.js, the scene's update):
    // the strongest groups (7, or 10 at order 2, and every other one of 8% of the strongest), and one
    // scale for the order, the largest value of all
    const siGraph = (m, ex, k) => {
      const all = ex.groups(rowsKey(k));
      const top = Math.abs(all[0]?.v ?? 0);
      const limit = k === 2 ? 10 : 7;
      let shown = k === 1 ? [] : all.filter((g, i) => i < 7 || Math.abs(g.v) >= 0.08 * top);
      let count = Math.min(limit, shown.length);
      while (count > 0 && count < shown.length && Math.abs(Math.abs(shown[count].v) - Math.abs(shown[count - 1].v)) < 1e-4) count++;
      shown = shown.slice(0, count);
      const scale = largest(ex.rows(rowsKey(k)).map(([, v]) => v));
      return {
        svg: molecule(m, { halos: ex.singles(rowsKey(k)), groups: shown, largest: scale, label: `${m.name}: SI-Graph of the ${NAMES[k]}` }),
        shownCount: shown.length,
      };
    };
    // a part replaced by the next one in the same place: the old fades out, the new one in
    const swap = (holder, next, fade) => {
      for (const old of [...holder.children]) {
        if (!fade || reducedMotion() || old.classList.contains("gsqf-out")) {
          old.remove();
          continue;
        }
        old.classList.add("gsqf-out");
        old.setAttribute("aria-hidden", "true");
        setTimeout(() => old.remove(), 140);
      }
      if (fade && !reducedMotion()) next.classList.add("gsqf-in");
      holder.append(next);
    };
    FIGURES.order = {
      draw(layer, c, state) {
        const { molecule: m, ex } = c;
        const part = c.part?.[`${m.id}/${c.task.id}`];
        if (!part) return placeholder(layer, c, "order");
        const order = () => (ORDERS.includes(state.order) ? state.order : 2);
        const title = el("div", "gsqf-order-title");
        const art = el("div", "gsqf-order-art");
        const capNote = el("div", "gsqf-order-cap");
        const table = el("div", "gsqf-order-table");
        table.setAttribute("role", "group");
        table.setAttribute("aria-label", "Contributions of the SI-Graph by explanation order");
        const cells = {}; // the cells of an order's column
        const cell = (k, className, text) => {
          const node = el("span", `gsqf-order-cell ${className}`.trim(), text);
          (cells[k] ??= []).push(node);
          return node;
        };
        const control = slider("explanation order", [0, 4], order(), (k) => {
          state.order = k;
          show(true);
        }, { values: ORDERS });
        control.classList.add("gsqf-order-slider");
        // the rows: the slider, the order (a click on a column sets it), the index, the
        // contributions, their sum
        add(table, el("span", "gsqf-order-label"), control);
        add(table, add(el("span", "gsqf-order-label"), "order ", el("em", "", "k")));
        for (const k of ORDERS) {
          const head = cell(k, "gsqf-order-k", String(k));
          if (k === "n") head.replaceChildren(el("em", "", "n"));
          head.addEventListener("click", () => {
            state.order = k;
            control.set(k);
            show(true);
          });
          table.append(head);
        }
        add(table, el("span", "gsqf-order-label", "index"), ...ORDERS.map((k) => cell(k, "gsqf-order-name", NAMES[k])));
        add(table, el("span", "gsqf-order-label", "contributions"), ...ORDERS.map((k) => cell(k, "", thousands(part.orders[k].count))));
        add(
          table,
          el("span", "gsqf-order-label", "their sum"),
          ...ORDERS.map((k) => cell(k, part.orders[k].sum >= 0 ? "gsqf-up" : "gsqf-down", signed(part.orders[k].sum))),
        );
        const check = el("p", "gsqf-order-check");
        add(
          check,
          el("span", "", "log-odds "),
          // four decimals (as the text: 3.9826 − 0.1774 = 3.8052), the difference rounded from the
          // unrounded values (../compute/order.py)
          el("strong", "", signed(part.logOdds, 4)),
          el("span", "", " − no atoms "),
          el("strong", "", signed(part.empty, 4)),
          el("span", "", " = "),
          el("strong", part.difference >= 0 ? "gsqf-up" : "gsqf-down", signed(part.difference, 4)),
        );
        layer.append(add(el("div", "gsqf-order"), add(el("div", "gsqf-order-left"), title, art, capNote), add(el("div", "gsqf-order-right"), table, check)));
        const show = (fade) => {
          const k = order();
          const { svg, shownCount } = siGraph(m, ex, k);
          const total = part.orders[k].count;
          const noteText = k !== 1 && shownCount < total ? `showing top ${shownCount} of ${thousands(total)}` : "\u00a0";
          swap(title, add(el("p", "gsqf-title"), ...rich(TITLES[k])), fade);
          swap(art, svg, fade);
          swap(capNote, el("p", "gsqf-order-note", noteText), fade);
          for (const [key, nodes] of Object.entries(cells)) for (const node of nodes) node.classList.toggle("gsqf-order-on", key === String(k));
        };
        show(false);
      },
    };
  }
  // ===== end: order =====

  // ===== figure: arrangement =====
  // Catechol, resorcinol and hydroquinone (../compute/arrangement.py: from their SMILES, turned so
  // that the ring lies in the same place, the first OH at the upper left): the PAINS GNN's
  // probability for each, and its 2-SII as an SI-Graph, the three on one scale so that their
  // strengths compare. The groups shown are those the explorer would show, and always the pair of
  // the two oxygen atoms, whose value the panel reads.
  FIGURES.arrangement = {
    fixed: true,
    draw(layer, c) {
      const part = c.part;
      if (!part) return placeholder(layer, { ...c, molecule: moleculeOf("dopamine"), task: taskOf("PAINS"), ex: explanationOf("dopamine", "PAINS") }, "arrangement");
      const task = taskOf(part.task);
      const all = part.molecules.flatMap((m) => m.kSII2.map(([, v]) => v));
      const scale = largest(all);
      const panels = part.molecules.map((m) => {
        const terms = m.kSII2.map(([atoms, v]) => ({ atoms, v }));
        const halos = Object.fromEntries(terms.filter((t) => t.atoms.length === 1).map((t) => [t.atoms[0], t.v]));
        const pairs = terms.filter((t) => t.atoms.length === 2).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
        const oo = pairs.find((t) => t.atoms.join() === m.oxygens.join());
        // as the explorer at order 2: the 7 strongest, and others of 8% of the strongest, up to 10
        const top = Math.abs(pairs[0].v);
        const shown = pairs.filter((t, i) => i < 7 || Math.abs(t.v) >= 0.08 * top).slice(0, 10);
        if (!shown.includes(oo)) shown.push(oo);
        // the pair the panel reads stands out, the others step back
        const groups = shown.map((t) => ({ ...t, emph: t === oo ? 1 : 0.4 }));
        const art = molecule(m, { halos, groups, largest: scale, framed: new Set(m.oxygens), label: `${m.name}: SI-Graph of the 2-SII for ${task.label}` });
        // the same square around the ring in all three (the bonds have one length, ShapiqGraph.geom's cap)
        const { s, pos } = art.geom;
        const ring = m.rings[0];
        const cx = mean(ring.map((k) => pos[k][0]));
        const cy = mean(ring.map((k) => pos[k][1]));
        art.setAttribute("viewBox", [cx - 2.3 * s, cy - 2.55 * s, 4.6 * s, 4.1 * s].map((v) => v.toFixed(2)).join(" "));
        const head = add(el("p", "gsqf-title"), m.name, el("span", "gsqf-arr-iupac", m.iupac));
        return add(
          el("div", "gsqf-panel gsqf-arr-panel"),
          head,
          art,
          add(
            el("div", "gsqf-arr-readings"),
            reading(`${task.label}?`, `${(100 * m.p).toFixed(1)}%`),
            reading("O–O", signed(oo.v), oo.v >= 0 ? "gsqf-up" : "gsqf-down"),
          ),
        );
      });
      layer.append(add(el("div", "gsqf-arr"), ...panels));
    },
  };
  // ===== end: arrangement =====

  // ===== figure: stories =====
  // Three signature explorer molecules side by side (1,3-Dinitrobenzene, Benzimidazole, Indigo),
  // with a top toggle between Shapley values (order 1) and 2-SII (order 2, default) so readers can
  // immediately see what pairwise interactions uncover across all three molecules at once.
  {
    const STORIES = [
      { id: "dinitrobenzene", task: "mutagenic", pair: [6, 7], pairLabel: "N–O", singleRows: [[6, "N"], [7, "O"]] },
      { id: "benzimidazole", task: "indole", pair: [4, 6], pairLabel: "N–N veto", singleRows: [[4, "Each N"]] },
      { id: "indigo", task: "indole", pair: [0, 13], pairLabel: "O–N", singleRows: [[13, "N"], [0, "O"]] },
    ];
    FIGURES.stories = {
      fixed: true,
      draw(layer, c, state) {
        state.order ??= 2;
        const order = state.order;
        const switcher = toggle(
          [
            [1, "Shapley values (order 1)"],
            [2, "Order 2 (2-SII)"],
          ],
          order,
          (next) => {
            state.order = next;
            c.redraw();
          },
          "Explanation order",
        );
        const panels = STORIES.map((spec) => {
          const m = moleculeOf(spec.id);
          const task = taskOf(spec.task);
          const ex = explanationOf(spec.id, spec.task);
          if (!m || !task || !ex) return null;
          const s1 = ex.singles(1);
          const s2 = ex.singles(2);
          const pairs2 = ex.groups(2);
          const pairKey = spec.pair.join();
          const highlight = pairs2.find((g) => g.atoms.length === 2 && g.atoms.join() === pairKey);
          let groups = [];
          if (order === 2 && pairs2.length) {
            const top = Math.abs(pairs2[0].v);
            const shown = pairs2.filter((g, i) => i < 7 || Math.abs(g.v) >= 0.08 * top).slice(0, 10);
            if (highlight && !shown.includes(highlight)) shown.push(highlight);
            groups = shown.map((g) => ({ ...g, emph: g === highlight ? 1 : 0.35 }));
          }
          const scale = largest(ex.rows(order).map(([, v]) => v));
          const art = molecule(m, {
            halos: order === 1 ? s1 : s2,
            groups,
            largest: scale,
            framed: new Set(spec.pair),
            room: 80,
            cap: 15,
            label: `${m.name}: ${order === 1 ? "Shapley values" : "2-SII"} for ${task.label}`,
          });
          const head = add(
            el("p", "gsqf-title"),
            m.name,
            el("span", "gsqf-st-sub", `${task.label}? · ${(100 * ex.p).toFixed(1)}%`),
          );
          const readings = el("div", "gsqf-st-readings");
          for (const [idx, lbl] of spec.singleRows) {
            const v1 = s1[idx] ?? 0;
            const v2 = s2[idx] ?? 0;
            if (order === 1) {
              readings.append(reading(lbl, signed(v1), v1 >= 0 ? "gsqf-up" : "gsqf-down"));
            } else {
              const row = el("p", "gsqf-reading");
              const shift = add(
                el("span", "gsqf-st-shift"),
                el("span", "gsqf-st-from", signed(v1)),
                " → ",
                el("strong", v2 >= 0 ? "gsqf-up" : "gsqf-down", signed(v2)),
              );
              readings.append(add(row, el("span", "", lbl), shift));
            }
          }
          if (order === 1 || !highlight) {
            readings.append(reading(spec.pairLabel, "—", "gsqf-st-none"));
          } else {
            const pairRow = reading(spec.pairLabel, signed(highlight.v), highlight.v >= 0 ? "gsqf-up" : "gsqf-down");
            pairRow.classList.add("gsqf-st-pair");
            readings.append(pairRow);
          }
          return add(el("div", "gsqf-panel gsqf-st-panel"), head, add(el("div", "gsqf-st-art"), art), readings);
        }).filter(Boolean);
        const key = legend([
          ["gsqf-red gsqf-round", "raises log-odds"],
          ["gsqf-blue gsqf-round", "lowers log-odds"],
          ["gsqf-st-ring", "highlighted pair"],
        ]);
        layer.append(add(el("div", "gsqf-st"), add(el("div", "gsqf-st-bar"), switcher), add(el("div", "gsqf-st-grid"), ...panels), key));
      },
    };
  }
  // ===== end: stories =====

  // ===== figure: mechanism =====
  // Three-step visual schematic on a 6-node chain (1–2–3–4–5–6) with a 1-layer GNN (l = 1)
  // explaining why Möbius interactions vanish outside receptive fields under linear sum pooling
  // and why a non-linear MLP readout breaks that locality.
  {
    const NODES = [1, 2, 3, 4, 5, 6];
    const XS = [18, 54, 90, 126, 162, 198];
    const R = 10.5;
    const capsule = (from, to, y, cls) =>
      svgEl("rect", {
        class: cls,
        x: (XS[from] - 16).toFixed(1),
        y: (y - 16).toFixed(1),
        width: (XS[to] - XS[from] + 32).toFixed(1),
        height: "32",
        rx: "16",
      });
    const chainSvg = (y, label) => {
      const svg = svgEl("svg", { class: "gsqf-mech-svg", viewBox: "0 0 216 120", role: "img", "aria-label": label });
      const bg = svg.appendChild(svgEl("g"));
      const arcs = svg.appendChild(svgEl("g"));
      const bonds = svg.appendChild(svgEl("g"));
      const nodes = svg.appendChild(svgEl("g"));
      const bondEls = [];
      for (let i = 0; i < NODES.length - 1; i++) {
        bondEls.push(bonds.appendChild(svgEl("line", { class: "gsqf-mech-bond", x1: XS[i], y1: y, x2: XS[i + 1], y2: y })));
      }
      const nodeEls = NODES.map((num, i) => {
        const g = svgEl("g", { class: "gsqf-mech-node" });
        g.append(
          svgEl("circle", { class: "gsqf-mech-disc", cx: XS[i], cy: y, r: R }),
          svgEl("text", { class: "gsqf-mech-num", x: XS[i], y }, String(num)),
        );
        nodes.append(g);
        return g;
      });
      return { svg, bg, arcs, bondEls, nodeEls };
    };
    FIGURES.mechanism = {
      fixed: true,
      draw(layer, c, state) {
        state.focus ??= 1; // 0-indexed node 1 -> label "2"
        const Y = 58;

        // Card 1: Local node games (interactive focus on any node 1..6)
        const c1 = chainSvg(Y, "6-node chain with 1-layer receptive field around node 2");
        const c1Glow = c1.bg.appendChild(capsule(0, 2, Y, "gsqf-mech-field"));
        const c1Tag = c1.arcs.appendChild(svgEl("text", { class: "gsqf-mech-tag gsqf-mech-amber-text", x: XS[1], y: 24, "text-anchor": "middle" }));
        const c1OutTag = c1.arcs.appendChild(svgEl("text", { class: "gsqf-mech-tag gsqf-mech-muted-text", x: XS[4], y: 94, "text-anchor": "middle" }));
        const c1Desc = el("p", "gsqf-mech-desc");
        const hits = NODES.map((num, i) => {
          const hit = svgEl("circle", {
            class: "gsqf-mech-hit",
            cx: XS[i],
            cy: Y,
            r: 15,
            role: "button",
            tabindex: "0",
            "aria-label": `Inspect 1-hop receptive field of node ${num}`,
          });
          const pick = () => {
            state.focus = i;
            updateCard1();
          };
          hit.addEventListener("click", pick);
          hit.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              pick();
            }
          });
          c1.svg.append(hit);
          return hit;
        });
        const updateCard1 = () => {
          const f = state.focus;
          const lo = Math.max(0, f - 1);
          const hi = Math.min(NODES.length - 1, f + 1);
          c1Glow.setAttribute("x", (XS[lo] - 16).toFixed(1));
          c1Glow.setAttribute("width", (XS[hi] - XS[lo] + 32).toFixed(1));
          const inList = NODES.slice(lo, hi + 1);
          const outList = NODES.filter((_, idx) => idx < lo || idx > hi);
          const midX = (XS[lo] + XS[hi]) / 2;
          c1Tag.setAttribute("x", Math.max(48, Math.min(168, midX)).toFixed(1));
          c1Tag.textContent = `1-hop field {${inList.join(",")}}`;
          const outX = f <= 2 ? (XS[hi + 1] + XS[NODES.length - 1]) / 2 : (XS[0] + XS[lo - 1]) / 2;
          c1OutTag.setAttribute("x", Math.max(44, Math.min(172, outX)).toFixed(1));
          c1OutTag.textContent = `unseen: {${outList.join(",")}}`;
          c1.nodeEls.forEach((node, idx) => {
            const inside = idx >= lo && idx <= hi;
            node.classList.toggle("gsqf-mech-src", idx === f);
            node.classList.toggle("gsqf-mech-in", inside && idx !== f);
            node.classList.toggle("gsqf-mech-dim", !inside);
          });
          c1.bondEls.forEach((bond, idx) => {
            const inside = idx >= lo && idx + 1 <= hi;
            bond.classList.toggle("gsqf-mech-dim", !inside);
          });
          hits.forEach((hit, idx) => hit.setAttribute("aria-pressed", String(idx === f)));
          c1Desc.replaceChildren(
            "Node ",
            el("strong", "", String(f + 1)),
            ` sees only {${inList.join(", ")}}. Its embedding cannot depend on {${outList.join(", ")}}, so its interactions stay local.`,
          );
          c1.svg.setAttribute("aria-label", `6-node chain: node ${f + 1} has 1-hop receptive field {${inList.join(", ")}}`);
        };
        updateCard1();
        const card1 = add(
          el("div", "gsqf-mech-card"),
          add(el("p", "gsqf-mech-head"), el("span", "gsqf-mech-step", "1"), "Local node games"),
          c1.svg,
          c1Desc,
          el("p", "gsqf-mech-hint", "Click any node to move its 1-hop field"),
        );

        // Card 2: Linear pooling keeps locality
        const c2 = chainSvg(Y, "Linear sum pooling: nodes 1 and 3 interact inside node 2's field; nodes 1 and 5 share no field so their interaction is 0");
        c2.bg.append(capsule(0, 2, Y, "gsqf-mech-field"));
        // 1 <-> 3 solid arc above (dist 2 = 2l, can interact)
        c2.arcs.append(
          svgEl("path", { class: "gsqf-mech-arc-ok", d: `M ${XS[0]} ${Y - R - 2} Q ${(XS[0] + XS[2]) / 2} 18 ${XS[2]} ${Y - R - 2}` }),
          svgEl("text", { class: "gsqf-mech-tag gsqf-mech-amber-text", x: (XS[0] + XS[2]) / 2, y: 15, "text-anchor": "middle" }, "dist 2 = 2ℓ · can interact"),
          // 1 ... 5 dashed arc below (dist 4 > 2l, MI = 0)
          svgEl("path", { class: "gsqf-mech-arc-zero", d: `M ${XS[0]} ${Y + R + 2} Q ${(XS[0] + XS[4]) / 2} 102 ${XS[4]} ${Y + R + 2}` }),
          svgEl("text", { class: "gsqf-mech-tag gsqf-mech-muted-text", x: (XS[0] + XS[4]) / 2, y: 112, "text-anchor": "middle" }, "dist 4 > 2ℓ · MI = 0"),
        );
        c2.nodeEls[0].classList.add("gsqf-mech-hi");
        c2.nodeEls[1].classList.add("gsqf-mech-in");
        c2.nodeEls[2].classList.add("gsqf-mech-hi");
        c2.nodeEls[4].classList.add("gsqf-mech-far");
        const card2 = add(
          el("div", "gsqf-mech-card"),
          add(el("p", "gsqf-mech-head"), el("span", "gsqf-mech-step", "2"), "Linear pooling keeps locality"),
          c2.svg,
          add(
            el("p", "gsqf-mech-desc"),
            "Sum pooling adds node games. ",
            el("strong", "", "1 & 3"),
            " share node 2's field; no node sees both ",
            el("strong", "", "1 & 5"),
            ", so their MI is ",
            el("strong", "", "0"),
            ".",
          ),
        );

        // Card 3: Non-linear readout breaks it
        const Y3 = 48;
        const c3 = chainSvg(Y3, "Non-linear MLP readout mixes node 2 and node 5 embeddings, creating non-zero interactions between distant nodes 1 and 5");
        c3.bg.append(
          capsule(0, 2, Y3, "gsqf-mech-field"),
          capsule(3, 5, Y3, "gsqf-mech-field-alt"),
        );
        // arrows from node 2 and node 5 into MLP box, plus red coupling arc 1 <-> 5 over top
        c3.arcs.append(
          svgEl("path", { class: "gsqf-mech-arc-break", d: `M ${XS[0]} ${Y3 - R - 2} Q ${(XS[0] + XS[4]) / 2} 6 ${XS[4]} ${Y3 - R - 2}` }),
          svgEl("text", { class: "gsqf-mech-tag gsqf-mech-red-text", x: (XS[0] + XS[4]) / 2, y: 12, "text-anchor": "middle" }, "1 ↔ 5 coupled · MI ≠ 0"),
          svgEl("path", { class: "gsqf-mech-wire", d: `M ${XS[1]} ${Y3 + R + 3} Q ${XS[1]} 92 84 92` }),
          svgEl("path", { class: "gsqf-mech-wire", d: `M ${XS[4]} ${Y3 + R + 3} Q ${XS[4]} 92 132 92` }),
          svgEl("rect", { class: "gsqf-mech-mlp", x: "84", y: "81", width: "48", height: "22", rx: "6" }),
          svgEl("text", { class: "gsqf-mech-mlp-txt", x: "108", y: "92", "text-anchor": "middle" }, "MLP"),
        );
        c3.nodeEls[0].classList.add("gsqf-mech-break");
        c3.nodeEls[1].classList.add("gsqf-mech-in");
        c3.nodeEls[4].classList.add("gsqf-mech-break");
        const card3 = add(
          el("div", "gsqf-mech-card"),
          add(el("p", "gsqf-mech-head"), el("span", "gsqf-mech-step", "3"), "Non-linear readout breaks it"),
          c3.svg,
          add(
            el("p", "gsqf-mech-desc"),
            "An ",
            el("strong", "", "MLP"),
            " after pooling mixes embeddings from nodes 2 and 5, coupling distant nodes (",
            el("strong", "", "1 & 5"),
            ") across the whole graph.",
          ),
        );

        layer.append(add(el("div", "gsqf-mech"), add(el("div", "gsqf-mech-cards"), card1, card2, card3)));
      },
    };
  }
  // ===== end: mechanism =====

  // ===== figure: sparsity =====
  // All 2^n Möbius interactions of the molecule for the question shown, by brute force over all
  // 2^n maskings (../compute/sparsity.py, the GNN in float64), by the size of their set against
  // their absolute value. With up to 2^20 sets, each size is a column of bins of a quarter of a
  // decade; a bin's width grows with the logarithm of its number of sets, amber for the sets
  // inside I (Proposition 3.6), gray for those outside. The dashed line is the rounding of float32:
  // the largest difference between an MI in float32 (as the demo computes the GNN) and in float64.
  {
    const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    const sup = (k) => String(k).replace(/\d/g, (d) => SUP[d]);
    // a small positive number as "6 × 10⁻¹³", a larger one with two decimals
    const tiny = (v) => {
      if (v >= 0.01) return fmt(v, 2);
      const p = Math.floor(Math.log10(v));
      return `${Math.round(v / 10 ** p)} × 10⁻${sup(-p)}`;
    };
    const LOW = -16; // values below 10^LOW (and exact zeros) lie in the lowest bin
    FIGURES.sparsity = {
      defaultMolecule: "indigo",
      draw(layer, c) {
        const d = c.part?.cases?.[`${c.molecule.id}/${c.task.id}`];
        if (!d) return placeholder(layer, c, "sparsity");
        const { bins } = c.part;
        const f = d.f64;
        const total = d.inside + d.outside;
        const legendNode = legend([
          ["gsqf-amber", "inside 𝓘"],
          ["gsqf-gray", "outside 𝓘"],
          ["gsqf-dashed", "rounding of float32"],
        ]);
        const holder = el("div", "gsqf-plot");
        const readings = add(
          el("div", "gsqf-sp-readings"),
          reading(`sets outside 𝓘, of ${thousands(total)}`, d.outside ? thousands(d.outside) : "none"),
          reading("largest |MI| outside 𝓘", d.outside ? tiny(f.max_out) : "–"),
          reading("largest |MI| inside 𝓘", fmt(f.max_in, 2)),
        );
        const nudge = !d.outside ? indigoNudge(d.n, 3, c.choose) : null;
        layer.append(add(el("div", "gsqf-sp"), legendNode, holder, readings, nudge));
        const plot = chart(holder, 250, { left: 64, right: 14, top: 10, bottom: 36 });
        const { draw, box } = plot;
        plot.inset(legendNode);
        plot.svg.setAttribute("role", "img");
        plot.svg.setAttribute(
          "aria-label",
          `Absolute values of all ${thousands(total)} Möbius interactions of ${c.molecule.name} by the size of their set: ${thousands(d.inside)} inside I, ${thousands(d.outside)} outside`,
        );
        const x = plot.linear([-0.6, d.n + 0.6], [box.x0, box.x1]);
        const y = plot.log([10 ** (LOW - 0.5), 10 ** 1.5], [box.y1, box.y0]);
        const ticks = [1e-16, 1e-12, 1e-8, 1e-4, 1];
        plot.yAxis(y, ticks, "|Möbius interaction|", (t) => (t === 1e-16 ? ["≤10", "−16"] : power(t)));
        const step = d.n > 14 ? 4 : 2;
        plot.xAxis(x, range(d.n + 1).filter((k) => k % step === 0), "size of the set |S|", String);
        // the columns: a bin's half-width grows with log(1 + its sets), on one scale for the figure
        const all = [...f.in, ...f.out];
        const top = Math.log10(1 + Math.max(1, ...all.map(([, , count]) => count)));
        const half = Math.min(14, (0.44 * (box.x1 - box.x0)) / (d.n + 1.2));
        const bin = (b) => Math.max(LOW * bins, b); // the zeros and the smallest values: the lowest bin
        const pixels = y(10 ** (LOW + 1 / bins)) - y(10 ** LOW); // the height of a bin (negative)
        for (const [side, kind] of [
          ["out", "gsqf-gray"],
          ["in", "gsqf-amber"],
        ]) {
          // the counts of every size and bin (the exact zeros are in the lowest bin)
          const counts = new Map();
          for (const [size, b, count] of f[side]) {
            const at = `${size} ${bin(b)}`;
            counts.set(at, (counts.get(at) ?? 0) + count);
          }
          // one path for all bins of a side, so that no seam shows between two bins
          const bars = [];
          for (const [at, count] of counts) {
            const [size, b] = at.split(" ").map(Number);
            const w = Math.max(1, (half * Math.log10(1 + count)) / top);
            const y0 = y(10 ** (b / bins));
            bars.push(`M${(x(size) - w).toFixed(2)} ${y0.toFixed(2)}h${(2 * w).toFixed(2)}V${(y0 + pixels).toFixed(2)}h${(-2 * w).toFixed(2)}Z`);
          }
          if (bars.length) draw("path", { class: `${kind} gsqf-sp-bins`, d: bars.join("") });
        }
        // a molecule whose receptive fields cover it: nothing lies outside I
        if (!d.outside)
          draw("text", { class: "gsqf-sp-all", x: (box.x0 + box.x1) / 2, y: y(1e-12), "text-anchor": "middle" }, `All ${thousands(total)} sets lie inside 𝓘.`);
        // the rounding of float32
        const noise = y(d.noise);
        draw("line", { class: "gsqf-mark", x1: box.x0, x2: box.x1, y1: noise, y2: noise });
        draw("text", { class: "gsqf-sp-note", x: box.x1 - 2, y: noise - 5, "text-anchor": "end" }, `float32: ${tiny(d.noise)}`);
      },
    };
  }
  // ===== end: sparsity =====

  // ===== figure: complexity =====
  // The model calls of exact GraphSHAP-IQ, |I|, against the number of atoms, for the explorer's
  // seven molecules (filled) and the four of the receptive-field figure (rings), for a GNN with the
  // layers of the slider (../compute/complexity.py); the dashed line is all 2^n maskings. The
  // molecule shown is amber and named; the dots slide when the layers change.
  {
    const share = (part) => {
      if (part >= 0.9995) return "100%";
      const digits = part >= 0.1 ? 0 : part >= 0.01 ? 1 : Math.max(1, 1 - Math.floor(Math.log10(100 * part)));
      return `${(100 * part).toFixed(digits)}%`;
    };
    FIGURES.complexity = {
      defaultMolecule: "indigo",
      topologyOnly: true,
      draw(layer, c, state) {
        const part = c.part;
        if (!part) return placeholder(layer, c, "complexity");
        state.layers ??= 3; // the demo's GNNs
        const k = state.layers - 1;
        const rows = part.molecules;
        const shown = rows.find((row) => row.id === c.molecule.id);
        const legendNode = legend([
          ["gsqf-round gsqf-cx-filled", "demo molecules"],
          ["gsqf-round gsqf-cx-ring", "receptive-field figure"],
          ["gsqf-dashed", "all 2ⁿ maskings"],
        ]);
        const holder = el("div", "gsqf-plot");
        const control = slider("layers", [1, 4], state.layers, (value) => {
          state.layers = value;
          c.redraw();
        });
        const calls = shown.budgets[k];
        const readings = add(
          el("div", "gsqf-cx-readings"),
          reading("model calls of GraphSHAP-IQ", thousands(calls)),
          reading("all maskings, 2ⁿ", thousands(2 ** shown.n)),
          reading("share", share(calls / 2 ** shown.n)),
        );
        const nudge = calls >= 2 ** shown.n && shown.id !== "indigo" ? indigoNudge(shown.n, state.layers, c.choose) : null;
        layer.append(add(el("div", "gsqf-cx"), legendNode, holder, control, readings, nudge));
        const plot = chart(holder, 250, { left: 52, right: 14, top: 10, bottom: 36 });
        const { draw, box } = plot;
        plot.inset(legendNode, control);
        plot.svg.setAttribute("role", "img");
        plot.svg.setAttribute("aria-label", `Model calls of GraphSHAP-IQ for ${state.layers} layers against the number of atoms, for eleven molecules, and all 2 to the n maskings`);
        const x = plot.linear([4, 30], [box.x0, box.x1]);
        const y = plot.log([10, 1e9], [box.y1, box.y0]);
        plot.yAxis(y, [10, 1e3, 1e5, 1e7, 1e9], "model calls", power);
        plot.xAxis(x, [5, 10, 15, 20, 25, 30], "atoms n", String);
        const full = range(27).map((j) => [x(4 + j), y(2 ** (4 + j))]);
        plot.path(full, { class: "gsqf-mark" });
        draw("text", { class: "gsqf-cx-note", x: x(29.4) - 4, y: y(2 ** 29.4) + 14, "text-anchor": "end" }, "2ⁿ");
        // the molecule shown: a line from its dot to all 2^n maskings
        draw("line", { class: "gsqf-cx-gap", x1: x(shown.n), x2: x(shown.n), y1: y(2 ** shown.n), y2: y(calls) });
        // in one order for every molecule and every layer, so that each dot slides to its new place
        for (const row of rows) {
          const on = row === shown;
          const kind = on ? "gsqf-cx-shown" : row.explorer ? "gsqf-cx-filled" : "gsqf-cx-ring";
          const dot = draw("circle", { class: `gsqf-dot gsqf-cx-dot ${kind}`, cx: x(row.n).toFixed(1), cy: y(row.budgets[k]).toFixed(1), r: on ? 5.5 : 4 });
          dot.append(svgEl("title", {}, `${row.name}: ${thousands(row.budgets[k])} of ${thousands(2 ** row.n)} maskings (${row.n} atoms)`));
        }
        // names: the molecule shown, and cholesterol (the largest, which the text names). A name
        // goes right of its dot, left, above or below: where it covers the fewest other dots
        const points = rows.map((row) => [x(row.n), y(row.budgets[k])]);
        const taken = [];
        for (const row of [shown, rows.find((r) => r.id === "cholesterol")]) {
          if (!row || (row !== shown && row.id === shown.id)) continue;
          const name = moleculeOf(row.id)?.short ?? row.name;
          const [px, py] = [x(row.n), y(row.budgets[k])];
          const wide = name.length * 6.9 * plot.type;
          const high = 13 * plot.type;
          const places = [
            [px + 10, py + 4, "start", px + 8, px + 12 + wide],
            [px - 10, py + 4, "end", px - 12 - wide, px - 8],
            [px, py - 13, "middle", px - wide / 2, px + wide / 2],
            [px, py + 20 * plot.type, "middle", px - wide / 2, px + wide / 2],
          ];
          const cost = ([, ty, , x0, x1]) => {
            const [y0, y1] = [ty - high + 2, ty + 3];
            const near = (qx, qy, r) => qx > x0 - r && qx < x1 + r && qy > y0 - r && qy < y1 + r;
            const covered = points.filter(([qx, qy]) => !(qx === px && qy === py) && near(qx, qy, 4)).length;
            const clash = taken.some(([a0, a1, b0, b1]) => x0 < a1 && x1 > a0 && y0 < b1 && y1 > b0);
            const out = x0 < box.x0 || x1 > box.x1 || y0 < box.y0 || y1 > box.y1;
            return covered + 10 * clash + 10 * out;
          };
          const best = places.reduce((a, b) => (cost(b) < cost(a) ? b : a));
          taken.push([best[3], best[4], best[1] - high + 2, best[1] + 3]);
          draw("text", { class: row === shown ? "gsqf-strong" : "", x: best[0], y: best[1], "text-anchor": best[2] }, name);
        }
      },
    };
  }
  // ===== end: complexity =====

  // ===== figure: approximation =====
  // The MSE of 2-SII estimates against GraphSHAP-IQ's exact values, against the model calls, on the
  // molecule's graph game (../compute/approximation.py): GraphSHAP-IQ's approximation variant with
  // lambda = 1, 2, ... (one budget each, amber, exact at the last) and four approximators of shapiq
  // at the same budgets (cool colors; the mean of three seeds, with their range as a band). An MSE
  // of zero, or below 10^-10, lies on the lane "exact" under the axis. The pointer (or a finger)
  // shows the values at a budget.
  {
    const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"; // for 10⁻⁵
    const sup = (k) => String(k).replace(/\d/g, (d) => SUP[d]);
    const METHODS = ["GraphSHAP-IQ", "KernelSHAP-IQ", "SVARM-IQ", "SHAP-IQ", "Permutation Sampling"];
    const COLORS = { "GraphSHAP-IQ": "gsqf-ap-m0", "KernelSHAP-IQ": "gsqf-ap-m1", "SVARM-IQ": "gsqf-ap-m3", "SHAP-IQ": "gsqf-ap-m4", "Permutation Sampling": "gsqf-ap-m5" };
    const EXACT = 1e-10; // an MSE below this is exact up to rounding
    // an MSE as the text writes it: 113, 0.42, 0.0022, else 3.2 × 10⁻⁵
    const mse = (v) => {
      if (v < EXACT) return "exact";
      if (v >= 10) return thousands(v);
      if (v >= 1e-4) return v.toPrecision(2).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
      const [m, e] = v.toExponential(1).split("e");
      return `${m} × 10⁻${sup(-Number(e))}`;
    };
    const share = (part) => `${(100 * part).toFixed(part >= 0.1 ? 0 : 1)}%`;
    // the case of the molecule and the question shown, else the molecule's own question
    const caseOf = (c) => c.part?.cases?.[`${c.molecule.id}/${c.task.id}`] ?? c.part?.cases?.[`${c.molecule.id}/${c.own.id}`];
    FIGURES.approximation = {
      defaultMolecule: "indigo",
      draw(layer, c) {
        const d = caseOf(c);
        if (!d) return placeholder(layer, c, "approximation");
        const series = METHODS.map((method) => {
          if (method === "GraphSHAP-IQ") return { method, mean: d.graphshapiq, low: d.graphshapiq, high: d.graphshapiq };
          const runs = d[method];
          return { method, mean: runs.map(mean), low: runs.map((r) => Math.min(...r)), high: runs.map((r) => Math.max(...r)) };
        });
        const last = d.budgets.length - 1;
        const legendNode = legend(METHODS.map((method) => [`gsqf-ap-swatch ${COLORS[method]}`, method]));
        const holder = el("div", "gsqf-plot gsqf-ap-holder");
        const tip = el("div", "gsqf-ap-tip");
        tip.hidden = true;
        // the best approximator at the exact budget
        const [best] = series.slice(1).sort((a, b) => a.mean[last] - b.mean[last]);
        const trivial = d.exact >= d.full;
        const readings = add(
          el("div", "gsqf-ap-readings"),
          reading("GraphSHAP-IQ exact at", `${thousands(d.exact)} calls`),
          reading("share of all 2ⁿ maskings", trivial ? "100%" : share(d.exact / d.full)),
          trivial
            ? reading("approximators exact there too", `${series.slice(1).filter((s) => s.mean[last] < EXACT).length} of ${series.length - 1}`)
            : reading("best approximator there", `${best.method}, ${mse(best.mean[last])}`),
        );
        const nudge = trivial ? indigoNudge(c.molecule.atoms.length, 3, c.choose) : null;
        layer.append(add(el("div", "gsqf-ap"), legendNode, holder, readings, nudge));
        holder.append(tip);
        const plot = chart(holder, 260, { left: 52, right: 14, top: 10, bottom: 36 });
        const { draw, box } = plot;
        plot.inset(legendNode);
        plot.svg.setAttribute("role", "img");
        plot.svg.setAttribute("aria-label", `MSE of 2-SII estimates against model calls for ${c.molecule.name}: GraphSHAP-IQ is exact with ${thousands(d.exact)} model calls`);
        const lane = box.y1 - 7; // the lane "exact"
        const x = plot.log([d.budgets[0] / 1.35, d.budgets[last] * 1.35], [box.x0, box.x1]);
        const yLog = plot.log([1e-6, 1e3], [lane - 22, box.y0]);
        const y = (v) => (v < EXACT ? lane : yLog(Math.max(v, 1e-6)));
        plot.yAxis(yLog, [1e-6, 1e-4, 1e-2, 1, 1e2], "MSE of 2-SII", power);
        draw("text", { x: box.x0 - 6, y: lane + 4, "text-anchor": "end" }, "exact");
        // ticks of the model calls: the powers of ten, with 2 and 5 times them where there are few
        const lowest = d.budgets[0] / 1.35;
        const highest = d.budgets[last] * 1.35;
        let ticks = logTicks(lowest, highest);
        if (ticks.length < 4) ticks = ticks.flatMap((t) => [t, 3 * t]).concat([ticks[0] / 10 * 3]).filter((t) => t >= lowest && t <= highest).sort((a, b) => a - b);
        plot.xAxis(x, ticks, "model calls", thousands);
        // the bands, then the lines of the approximators, then GraphSHAP-IQ with a dot per lambda
        // the curves stay inside the plot (KernelSHAP-IQ starts far above it with fewer calls than terms)
        const clip = `gsqf-ap-clip-${plot.width}`;
        draw("defs", {}).append(add(svgEl("clipPath", { id: clip }), svgEl("rect", { x: box.x0, y: box.y0 - 2, width: box.x1 - box.x0, height: box.y1 - box.y0 + 2 })));
        const curves = draw("g", { "clip-path": `url(#${clip})` });
        const pathOf = (points) => points.map(([px, py], j) => `${j ? "L" : "M"} ${px.toFixed(1)} ${py.toFixed(1)}`).join(" ");
        for (const s of series.slice(1)) {
          const edge = [...d.budgets.map((b, j) => [x(b), y(s.low[j])]), ...d.budgets.map((b, j) => [x(b), y(s.high[j])]).reverse()];
          curves.append(svgEl("path", { class: `gsqf-ap-band ${COLORS[s.method]}`, d: `${pathOf(edge)} Z` }));
        }
        for (const s of [...series.slice(1), series[0]]) {
          const line = svgEl("path", { class: `gsqf-line gsqf-ap-line ${COLORS[s.method]}`, d: pathOf(d.budgets.map((b, j) => [x(b), y(s.mean[j])])) });
          line.append(svgEl("title", {}, s.method));
          curves.append(line);
        }
        for (const [j, b] of d.budgets.entries()) draw("circle", { class: `gsqf-ap-point ${COLORS["GraphSHAP-IQ"]}`, cx: x(b).toFixed(1), cy: y(d.graphshapiq[j]).toFixed(1), r: j === last ? 4.5 : 3 });
        // the values at a budget, where the pointer is
        const guide = draw("line", { class: "gsqf-guide", y1: box.y0, y2: box.y1, visibility: "hidden" });
        const point = (event) => {
          const rect = plot.svg.getBoundingClientRect();
          const px = ((event.clientX - rect.left) / rect.width) * plot.width;
          const j = d.budgets.reduce((at, b, k) => (Math.abs(x(b) - px) < Math.abs(x(d.budgets[at]) - px) ? k : at), 0);
          const bx = x(d.budgets[j]);
          guide.setAttribute("x1", bx);
          guide.setAttribute("x2", bx);
          guide.setAttribute("visibility", "visible");
          const head = add(el("tr"), el("th", "", `λ = ${d.lambdas[j]}, ${thousands(d.budgets[j])} calls`), el("td", "", "MSE"));
          const rows = series.map((s) => add(el("tr"), add(el("th"), el("i", `gsqf-swatch gsqf-ap-swatch ${COLORS[s.method]}`), s.method), el("td", "", mse(s.mean[j]))));
          tip.replaceChildren(add(el("table"), add(el("thead"), head), add(el("tbody"), ...rows)));
          tip.hidden = false;
          const wide = tip.offsetWidth;
          const at = bx < (box.x0 + box.x1) / 2 ? bx + 10 : bx - 10 - wide;
          tip.style.left = `${Math.max(0, Math.min(plot.width - wide, at))}px`;
        };
        plot.svg.addEventListener("pointermove", point);
        plot.svg.addEventListener("pointerdown", point);
        plot.svg.addEventListener("pointerleave", (event) => {
          if (event.pointerType === "touch") return; // a finger that lifts leaves the values
          guide.setAttribute("visibility", "hidden");
          tip.hidden = true;
        });
      },
    };
  }
  // ===== end: approximation =====

  // ===== figure: paper-approximation =====
  // Figure 4 (left) of the paper: the MSE of 2-SII estimates for a 2-layer GIN on 10 molecules of
  // Mutagenicity against the model evaluations, for GraphSHAP-IQ (amber) and five model-agnostic
  // baselines (cool colors), each as a baseline (solid) and as its interaction-informed variant
  // (dashed), with the paper's bands (the standard error). The coordinates are those of the
  // paper's vector graphic (../compute/paper_approximation.py). A method of the legend that the
  // pointer is over (or that is clicked/focused) is drawn alone.
  {
    const METHODS = ["GraphSHAP-IQ", "KernelSHAP-IQ", "Inc. KernelSHAP-IQ", "SVARM-IQ", "SHAP-IQ", "Permutation Sampling"];
    const colorOf = (method) => `gsqf-pa-m${METHODS.indexOf(method)}`;
    FIGURES["paper-approximation"] = {
      fixed: true,
      draw(layer, c) {
        const part = c.extra?.["paper-approximation"];
        if (!part) return;
        const keys = add(
          el("p", "gsqf-legend gsqf-pa-methods"),
          ...METHODS.map((method) => {
            const item = add(el("span", "gsqf-pa-key"), el("i", `gsqf-swatch gsqf-pa-swatch ${colorOf(method)}`), method);
            item.tabIndex = 0;
            item.setAttribute("role", "button");
            item.setAttribute("aria-pressed", "false");
            item.dataset.method = method;
            return item;
          }),
        );
        const hint = el("p", "gsqf-pa-hint", "Hover or click a method to isolate");
        const variants = legend([
          ["gsqf-solid", "baseline"],
          ["gsqf-dashed", "interaction-informed"],
        ]);
        variants.classList.add("gsqf-pa-variants");
        const holder = el("div", "gsqf-plot");
        layer.append(add(el("div", "gsqf-pa"), keys, hint, holder, variants));
        const plot = chart(holder, 270, { left: 52, right: 14, top: 10, bottom: 36 });
        const { draw, box } = plot;
        plot.inset(keys, hint, variants);
        plot.svg.setAttribute("role", "img");
        plot.svg.setAttribute("aria-label", "The paper's MSE of 2-SII estimates against model evaluations for GraphSHAP-IQ and five baselines, with and without their interaction-informed variants");
        const x = plot.linear([0, 8200], [box.x0, box.x1]);
        const y = plot.log([3e-11, 0.3], [box.y1, box.y0]);
        plot.yAxis(y, [1e-10, 1e-8, 1e-6, 1e-4, 1e-2], "MSE", power);
        plot.xAxis(x, [0, 2000, 4000, 6000, 8000], "model evaluations", thousands);
        // the curves stay inside the plot, as in the paper (KernelSHAP-IQ starts far above it)
        const clip = `gsqf-pa-clip-${plot.width}`;
        const defs = draw("defs", {});
        defs.append(add(svgEl("clipPath", { id: clip }), svgEl("rect", { x: box.x0, y: box.y0 - 2, width: box.x1 - box.x0, height: box.y1 - box.y0 + 2 })));
        const groups = new Map();
        const order = [...part.series].sort((a, b) => (a.method === "GraphSHAP-IQ") - (b.method === "GraphSHAP-IQ")); // GraphSHAP-IQ on top
        for (const s of order) {
          if (!groups.has(s.method)) groups.set(s.method, draw("g", { class: `gsqf-pa-series ${colorOf(s.method)}`, "clip-path": `url(#${clip})` }));
          const group = groups.get(s.method);
          if (s.band) {
            const edge = [...s.band.map(([bx, low]) => [x(bx), y(low)]), ...s.band.map(([bx, , high]) => [x(bx), y(high)]).reverse()];
            group.append(svgEl("path", { class: "gsqf-pa-band", d: `${edge.map(([px, py], j) => `${j ? "L" : "M"} ${px.toFixed(1)} ${py.toFixed(1)}`).join(" ")} Z` }));
          }
          const line = svgEl("path", {
            class: `gsqf-line gsqf-pa-line${s.variant === "interaction-informed" ? " gsqf-pa-dashed" : ""}`,
            d: s.points.map(([px, py], j) => `${j ? "L" : "M"} ${x(px).toFixed(1)} ${y(py).toFixed(1)}`).join(" "),
          });
          line.append(svgEl("title", {}, `${s.method}${s.variant === "interaction-informed" ? " (interaction-informed)" : ""}: MSE ${s.points.at(-1)[1].toExponential(1)} at ${thousands(s.points.at(-1)[0])} evaluations`));
          group.append(line);
          for (const [px, py] of s.points) group.append(svgEl("circle", { class: "gsqf-pa-point", cx: x(px).toFixed(1), cy: y(py).toFixed(1), r: 2.4 }));
        }
        // GraphSHAP-IQ named at its curve, under the knee at 10^-7, where no curve runs
        const [sx, sy] = part.series.find((s) => s.method === "GraphSHAP-IQ").points[2];
        draw("text", { class: "gsqf-strong", x: x(sx) - 6, y: y(sy) + 18, "text-anchor": "end" }, "GraphSHAP-IQ");
        // the legend points at or pins a method
        let pinned = null;
        const focus = (method) => {
          for (const [key, group] of groups) group.classList.toggle("gsqf-pa-dimmed", method !== null && key !== method);
          for (const item of keys.children) {
            item.classList.toggle("gsqf-pa-off", method !== null && item.dataset.method !== method);
            item.classList.toggle("gsqf-pa-pinned", pinned !== null && item.dataset.method === pinned);
            item.setAttribute("aria-pressed", String(pinned !== null && item.dataset.method === pinned));
          }
        };
        for (const item of keys.children) {
          const method = item.dataset.method;
          item.addEventListener("pointerenter", () => focus(method));
          item.addEventListener("pointerleave", () => focus(pinned));
          item.addEventListener("focus", () => focus(method));
          item.addEventListener("blur", () => focus(pinned));
          const togglePin = () => {
            pinned = pinned === method ? null : method;
            focus(pinned);
          };
          item.addEventListener("click", togglePin);
          item.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              togglePin();
            }
          });
        }
      },
    };
  }
  // ===== end: paper-approximation =====

  // ===== figure: orders =====
  // For each of the seven molecules (its own question), the sums of its positive and of its negative
  // contributions of 1, 2, 3 and 4 (or ≥4) atoms (../compute/orders.py, from the complete MIs and
  // 4-SII), as bars to the right and to the left of zero, on a symmetric log scale (sign · log10(1 +
  // |x|)), so that sums of 3 and of 5,000 can be read on one axis. An ink line marks what all of a
  // molecule's terms sum to: its log-odds minus the prediction with all atoms masked.
  {
    const SIZES = ["1", "2", "3", "4"];
    const symlog = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v));
    // a tick of the symmetric log axis: 0, ±10, ±10², ...
    const tickLabel = (v) => {
      if (v === 0) return "0";
      const p = Math.round(Math.log10(Math.abs(v)));
      const sign = v < 0 ? "−" : "";
      return p === 1 ? `${sign}10` : [`${sign}10`, String(p)];
    };
    FIGURES.orders = {
      fixed: true,
      draw(layer, c, state) {
        const part = c.part;
        if (!part) return placeholder(layer, c, "orders");
        state.mode ??= "moebius";
        const mode = state.mode === "kSII4" ? "kSII4" : "moebius";
        const isMI = mode === "moebius";
        const sizeLabels = isMI ? { 1: "1", 2: "2", 3: "3", 4: "≥4" } : { 1: "1", 2: "2", 3: "3", 4: "4" };
        const mols = c.molecules.filter((m) => part[m.id]);
        const switcher = toggle(
          [
            ["moebius", "Möbius (all orders)"],
            ["kSII4", "4-SII"],
          ],
          mode,
          (next) => {
            state.mode = next;
            c.redraw();
          },
          "Interaction representation",
        );
        const legendNode = legend([
          ["gsqf-red", isMI ? "positive MIs" : "positive 4-SII"],
          ["gsqf-blue", isMI ? "negative MIs" : "negative 4-SII"],
          ["gsqf-ords-net", "net sum: log-odds − all masked"],
          ["gsqf-dashed", "±100"],
        ]);
        const holder = el("div", "gsqf-plot");
        layer.append(add(el("div", "gsqf-ords"), add(el("div", "gsqf-ords-bar"), switcher), legendNode, holder));
        // a size's row, and the room between two molecules (larger where the texts are, on a phone)
        const type = parseFloat(getComputedStyle(holder).getPropertyValue("--gsqf-type")) || 1;
        const ROW = Math.round(10 * type);
        const GAP = Math.round(9 * type);
        const group = SIZES.length * ROW;
        const plot = chart(holder, (mg) => mg.top + mols.length * group + (mols.length - 1) * GAP + mg.bottom, { left: 116, right: 52, top: 16, bottom: 36 });
        const { draw, box, width } = plot;
        plot.inset(legendNode);
        plot.svg.setAttribute("role", "img");
        plot.svg.setAttribute(
          "aria-label",
          isMI
            ? "Sums of the positive and of the negative Möbius interactions of 1, 2, 3 and 4 or more atoms, for the seven molecules"
            : "Sums of the positive and of the negative 4-SII interactions of 1, 2, 3 and 4 atoms, for the seven molecules",
        );
        const narrow = box.x1 - box.x0 < 300;
        const x = plot.linear([-4.05, 4.05], [box.x0, box.x1]);
        const X = (v) => x(symlog(v));
        const ticks = [-1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4];
        const y0 = (k) => box.y0 + k * (group + GAP); // the top of a molecule's rows
        for (const t of ticks) draw("line", { class: t === 0 ? "gsqf-axis" : "gsqf-grid", x1: X(t), x2: X(t), y1: box.y0 - 4, y2: box.y1 });
        for (const t of [-100, 100]) draw("line", { class: "gsqf-mark", x1: X(t), x2: X(t), y1: box.y0 - 4, y2: box.y1 });
        const labelled = narrow ? ticks.filter((t) => t === 0 || Math.abs(t) === 1e2 || Math.abs(t) === 1e4) : ticks;
        const xLabel = isMI
          ? narrow
            ? "sum of the MIs (symmetric log scale)"
            : "sum of the Möbius interactions of each size (symmetric log scale)"
          : narrow
            ? "sum of 4-SII (symmetric log scale)"
            : "sum of the 4-SII terms of each size (symmetric log scale)";
        plot.xAxis(X, labelled, xLabel, tickLabel);
        // the heads of the columns at the left and the right
        draw("text", { x: box.x0 - 8, y: box.y0 - 6, "text-anchor": "end", class: "gsqf-ords-head" }, "atoms");
        draw("text", { x: width - 2, y: box.y0 - 6, "text-anchor": "end", class: "gsqf-ords-head" }, "sum");
        mols.forEach((m, k) => {
          const d = part[m.id];
          const series = d[mode] ?? d.moebius;
          const at = y0(k);
          draw("text", { x: 4, y: at + group / 2, "dominant-baseline": "central" }, m.short ?? m.name);
          SIZES.forEach((size, j) => {
            const { positive, negative } = series[size];
            const yy = at + j * ROW + 1.5;
            const h = ROW - 3;
            draw("text", { x: box.x0 - 8, y: yy + h / 2, "dominant-baseline": "central", "text-anchor": "end", class: "gsqf-ords-size" }, sizeLabels[size]);
            draw("rect", { class: "gsqf-red gsqf-ords-bar", x: X(0), y: yy, width: Math.max(0, X(positive) - X(0)), height: h });
            draw("rect", { class: "gsqf-blue gsqf-ords-bar", x: X(negative), y: yy, width: Math.max(0, X(0) - X(negative)), height: h });
          });
          draw("line", { class: "gsqf-ords-net", x1: X(d.difference), x2: X(d.difference), y1: at - 1, y2: at + group + 1 });
          draw("text", { x: width - 2, y: at + group / 2, "dominant-baseline": "central", "text-anchor": "end" }, signed(d.difference));
        });
      },
    };
  }
  // ===== end: orders =====

  // ===== figure: algorithm =====
  // Algorithm 1 of the paper as a diff against the model-agnostic exact computation: line 1 as the
  // model-agnostic computation has it (struck, rose-tinted diff) over GraphSHAP-IQ's line 1 (amber),
  // then the shared lines 2 to 4. Beside every line, a clearly separated two-column ledger compares
  // what each step produces for the molecule shown: sets, model calls, MIs and SIs
  // (../compute/algorithm.py; they depend on the graph only, so l = 1, 2 and 4 need no GNN). The
  // inputs of the Require line are the controls: the molecule (the frame's selector), l and k
  // (sliders). The molecule shows what line 1 takes from the graph: the largest receptive field
  // (amber), or all of N while line 1 (-) is hovered or toggled. The sliders change the numbers and
  // the field in place (no redraw: the drag goes on); the numbers fade out and in, as morph does.
  // The lines are HTML with the paper's symbols, and become the page's MathJax once it has typeset
  // them (fixed heights, so nothing moves).
  {
    const KEY = "algorithm";
    // the lines: TeX, for MathJax, and the same in HTML, until MathJax is there (constants)
    const C = (tex, html) => ({ tex, html });
    const SS = (sup, sub) => `<span class="gsqf-al-ss"><sup>${sup}</sup><sub>${sub}</sub></span>`;
    const I = '<span class="gsqf-al-cal">ℐ</span>';
    const FIELD = `<span class="gsqf-al-cal">𝒩</span>${SS("(<i>ℓ</i>)", "<i>i</i>")}`;
    const MATH = {
      g: C("g = (V, E, \\mathbf{X})", "<i>g</i> = (<i>V</i>, <i>E</i>, <b>X</b>)"),
      l: C("\\ell", "<i>ℓ</i>"),
      fg: C("f_g", "<i>f</i><sub><i>g</i></sub>"),
      k: C("k", "<i>k</i>"),
      minus: C("\\mathcal{I} \\leftarrow \\mathcal{P}(N)", `${I} ← <span class="gsqf-al-cal">𝒫</span>(<i>N</i>)`),
      plus: C(
        "\\mathcal{I} \\leftarrow \\bigcup_{i \\in N} \\mathcal{P}(\\mathcal{N}_i^{(\\ell)})",
        `${I} ← <span class="gsqf-al-big">⋃</span><sub><i>i</i>∈<i>N</i></sub> <span class="gsqf-al-cal">𝒫</span>(${FIELD})`,
      ),
      calls: C("\\nu_g \\leftarrow [f_g(\\mathbf{X}^{(T)})]_{T \\in \\mathcal{I}}", `<i>ν</i><sub><i>g</i></sub> ← [<i>f</i><sub><i>g</i></sub>(<b>X</b><sup>(<i>T</i>)</sup>)]<sub><i>T</i>∈${I}</sub>`),
      mis: C("m_g \\leftarrow [\\texttt{MI}(\\nu_g, S)]_{S \\in \\mathcal{I}}", `<i>m</i><sub><i>g</i></sub> ← [<code>MI</code>(<i>ν</i><sub><i>g</i></sub>, <i>S</i>)]<sub><i>S</i>∈${I}</sub>`),
      sis: C("\\Phi_k \\leftarrow \\texttt{MItoSI}(m_g, k)", "Φ<sub><i>k</i></sub> ← <code>MItoSI</code>(<i>m</i><sub><i>g</i></sub>, <i>k</i>)"),
      mg: C("m_g", "<i>m</i><sub><i>g</i></sub>"),
      phi: C("\\Phi_k", "Φ<sub><i>k</i></sub>"),
      field: C("\\mathcal{N}_i^{(\\ell)}", FIELD),
      N: C("N", "<i>N</i>"),
    };
    // MathJax's rendering of every line, once the page's MathJax has typeset them (tex: node)
    const typeset = new Map();
    let asked = false;
    const upgrade = (node) => {
      const done = typeset.get(node.dataset.tex);
      if (done && !node.classList.contains("gsqf-al-tex")) {
        node.replaceChildren(done.cloneNode(true));
        node.classList.add("gsqf-al-tex");
      }
    };
    // typeset the lines once, off the page's flow, then show them in every drawing of the figure
    const askMathJax = () => {
      if (asked) return;
      const mj = window.MathJax;
      if (!mj?.typesetPromise) {
        // MathJax comes later (it loads without blocking the page): ask again once it is there
        if (document.readyState !== "complete") {
          asked = true;
          window.addEventListener("load", () => { asked = false; askMathJax(); }, { once: true });
        }
        return;
      }
      asked = true;
      const box = el("div", "gsqf-al-typeset");
      box.setAttribute("aria-hidden", "true");
      const sources = Object.values(MATH).map(({ tex }) => add(el("span"), `\\(${tex}\\)`));
      sources.forEach((span, k) => (span.dataset.tex = Object.values(MATH)[k].tex));
      add(document.body, add(box, ...sources));
      (mj.startup?.promise ?? Promise.resolve())
        .then(() => mj.typesetPromise([box]))
        .then(() => {
          for (const span of sources) {
            const out = span.querySelector("mjx-container");
            if (out) typeset.set(span.dataset.tex, out);
          }
          box.remove();
          for (const node of document.querySelectorAll(`figure[data-figure="${KEY}"] [data-tex]`)) upgrade(node);
        })
        .catch(() => box.remove()); // the HTML lines stay
    };
    const math = (name) => {
      const node = el("span", "gsqf-al-math");
      node.dataset.tex = MATH[name].tex;
      node.innerHTML = MATH[name].html; // a constant of this section
      upgrade(node);
      return node;
    };
    // a number that changes: the old fades out, the new one fades in (as morph)
    const setText = (node, text, fade) => {
      if (node.dataset.text === text) return;
      node.dataset.text = text;
      clearTimeout(node.fading);
      node.classList.remove("gsqf-out", "gsqf-al-in");
      if (!fade || reducedMotion()) {
        node.textContent = text;
        return;
      }
      node.classList.add("gsqf-out");
      node.fading = setTimeout(() => {
        node.textContent = text;
        node.classList.remove("gsqf-out");
        node.classList.add("gsqf-al-in");
        node.fading = setTimeout(() => node.classList.remove("gsqf-al-in"), 220);
      }, 140);
    };
    const share = (part) => {
      if (part >= 0.9995) return "100%";
      const digits = part >= 0.1 ? 0 : part >= 0.01 ? 1 : Math.max(1, 1 - Math.floor(Math.log10(100 * part)));
      return `${(100 * part).toFixed(digits)}%`;
    };
    const speedup = (all, calls) => {
      const factor = all / calls;
      if (factor >= 100) return `${thousands(Math.round(factor))}×`;
      return `${factor.toFixed(1).replace(/\.0$/, "")}×`;
    };
    FIGURES.algorithm = {
      defaultMolecule: "indigo",
      topologyOnly: true,
      draw(layer, c, state) {
        const part = c.part?.molecules?.[c.molecule.id];
        if (!part) return placeholder(layer, c, KEY);
        if (!layer.classList.contains("gsqf-probe")) askMathJax();
        state.layers ??= 3; // the demo's GNNs
        state.order ??= 2;
        const m = c.molecule;
        const n = part.n;
        const all = 2 ** n;
        let hovered = null; // null | true (hovering minus) | false (hovering plus)
        let pinned = false; // toggled by clicking or pressing Enter/Space on line 1
        const showingAll = () => (hovered !== null ? hovered : pinned);

        // the molecule with the glow of the pipeline figure over the atoms of line 1
        // as large as it fits a box of 84 x 60 in the middle of the square, so that the box has one
        // height for every molecule
        const xs = m.atoms.map((a) => a[1]);
        const ys = m.atoms.map((a) => a[2]);
        const [w, h] = [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)];
        const room = Math.min(84, (60 * Math.max(w, h, 1e-6)) / Math.max(h, 1e-6));
        const art = molecule(m, { room, cap: 16, box: [0, 15, 100, 70], label: `${m.name}: the largest receptive field` });
        const { s, pos } = art.geom;
        const glow = svgEl("g", { class: "gsqf-al-glow" });
        const glowAtoms = pos.map(([x, y]) => glow.appendChild(svgEl("circle", { cx: x, cy: y, r: (0.56 * s).toFixed(2) })));
        const glowBonds = m.bonds.map(([i, j]) => glow.appendChild(svgEl("line", { x1: pos[i][0], y1: pos[i][1], x2: pos[j][0], y2: pos[j][1], "stroke-width": (0.7 * s).toFixed(2) })));
        art.layers.truth.append(glow);
        const lines = [...art.layers.bonds.children]; // one line per bond order, in the bonds' order
        const bondLines = [];
        let at = 0;
        for (const [, , order] of m.bonds) {
          const count = order >= 3 ? 3 : order === 2 ? 2 : 1;
          bondLines.push(lines.slice(at, at + count));
          at += count;
        }
        const atoms = [...art.layers.atoms.children];
        const frame = art.layers.over.appendChild(svgEl("circle", { class: "gsqf-al-frame", r: (0.38 * s).toFixed(2), cx: 0, cy: 0 }));
        const fieldLabel = add(el("span", "gsqf-al-label"), "largest ", math("field"), ": ", el("strong"), " of ", el("strong", "", String(n)));
        const allLabel = add(el("span", "gsqf-al-label"), math("N"), ": all ", el("strong", "", String(n)), " atoms");
        const hint = add(el("p", "gsqf-al-hint"), "Hover or click line 1 to compare all ", math("N"), " vs receptive field");

        // the sliders: l and k of the Require line
        const symbol = (control, name, word) => {
          const label = control.firstChild;
          label.className = "gsqf-al-sym";
          label.replaceChildren(math(name));
          label.after(el("span", "gsqf-al-word", word));
          return control;
        };
        const layersControl = symbol(slider("l", [1, 4], state.layers, (v) => { state.layers = v; show(true); }), "l", "layers");
        const orderControl = symbol(slider("k", [1, 4], state.order, (v) => { state.order = v; show(true); }), "k", "SI order");
        layersControl.input.setAttribute("aria-label", "Number of layers");
        orderControl.input.setAttribute("aria-label", "SI order");

        // the lines: marker, number, code + plain-language label, model-agnostic, GraphSHAP-IQ
        const value = (className = "") => el("span", className);
        const cells = { all: [], calls: [], zero: null, sis: [] };
        const number = (key, gsq, note = "") => {
          const node = add(el("span", `gsqf-al-num ${gsq ? "gsqf-al-gsq" : "gsqf-al-agn"}`), value("gsqf-al-value"));
          if (key) cells[key].push(node.firstChild);
          if (note) node.append(el("small", "", note));
          return node;
        };
        const emptyCell = (gsq) => {
          const dash = el("span", "gsqf-al-dash", "–");
          dash.setAttribute("aria-hidden", "true");
          const node = add(el("span", `gsqf-al-num gsqf-al-empty ${gsq ? "gsqf-al-gsq" : "gsqf-al-agn"}`), dash);
          node.setAttribute("aria-label", "not used");
          return node;
        };
        const makeRow = (className, markNode, no, lineNode, subText, agn, gsq) => {
          const codeCell = add(el("span", "gsqf-al-code"), lineNode, el("span", "gsqf-al-sub", subText));
          const rowEl = add(
            el("div", `gsqf-al-row ${className}`.trim()),
            add(el("span", "gsqf-al-mark"), ...(markNode ? [markNode] : [])),
            el("span", "gsqf-al-no", no),
            codeCell,
            agn,
            gsq,
          );
          return { row: rowEl, code: codeCell };
        };

        const zero = value("gsqf-al-zero");
        cells.zero = zero;
        const zeroWrap = add(el("small", "gsqf-al-zero-note"), zero);
        const misAgn = number("all", false);
        misAgn.append(zeroWrap);

        const sisGsq = number("sis", true);
        sisGsq.append(el("small", "gsqf-al-exact", "exact, 0 extra calls"));

        const fill = el("span", "gsqf-al-fill");
        const pct = el("span", "gsqf-al-pct");

        const minusEntry = makeRow(
          "gsqf-al-minus",
          el("span", "gsqf-al-diff-badge gsqf-al-diff-minus", "−"),
          "1:",
          math("minus"),
          "all subsets of N",
          number("all", false, "sets"),
          emptyCell(true),
        );
        const plusEntry = makeRow(
          "gsqf-al-plus",
          el("span", "gsqf-al-diff-badge gsqf-al-diff-plus", "+"),
          "1:",
          math("plus"),
          "only within receptive fields",
          emptyCell(false),
          number("calls", true, "sets"),
        );
        const minus = minusEntry.row;
        const plus = plusEntry.row;

        const step2 = makeRow("gsqf-al-step2", null, "2:", math("calls"), "model calls", number("all", false), number("calls", true));
        const step3 = makeRow("gsqf-al-step3", null, "3:", math("mis"), "Möbius interactions (MIs)", misAgn, number("calls", true));
        const step4 = makeRow("gsqf-al-step4", null, "4:", math("sis"), "Shapley interactions (SIs)", number("sis", false), sisGsq);

        // structural background rails & vertical divider (hidden on narrow stacked layout)
        const divider = el("div", "gsqf-al-divider");
        const railAgn = el("div", "gsqf-al-rail gsqf-al-rail-agn");
        const railGsq = el("div", "gsqf-al-rail gsqf-al-rail-gsq");
        for (const chrome of [divider, railAgn, railGsq]) chrome.setAttribute("aria-hidden", "true");

        const headAgn = add(
          el("span", "gsqf-al-num gsqf-al-agn gsqf-al-colhead"),
          el("span", "gsqf-al-badge gsqf-al-badge-agn", "Model-agnostic"),
          add(el("small", "gsqf-al-colsub"), "2", el("sup", "", "n"), " brute force"),
        );
        const headGsq = add(
          el("span", "gsqf-al-num gsqf-al-gsq gsqf-al-colhead"),
          el("span", "gsqf-al-badge gsqf-al-badge-gsq", "GraphSHAP-IQ"),
          el("small", "gsqf-al-colsub", "receptive fields"),
        );

        const barBox = add(
          el("div", "gsqf-al-bar-box"),
          add(el("span", "gsqf-al-track"), fill),
          pct,
        );

        const table = add(
          el("div", "gsqf-al-lines"),
          divider,
          railAgn,
          railGsq,
          add(el("div", "gsqf-al-row gsqf-al-head"), el("span", "gsqf-al-head-code", "Algorithm step"), headAgn, headGsq),
          minus,
          plus,
          step2.row,
          add(el("div", "gsqf-al-row gsqf-al-bar"), barBox),
          step3.row,
          step4.row,
        );
        table.setAttribute("role", "group");
        table.setAttribute("aria-label", "Algorithm 1 against the model-agnostic computation, with what each line produces");

        // hover + click + keyboard toggle on line 1 (- vs +)
        const bindLine1 = (rowEl, codeEl, isMinus) => {
          codeEl.setAttribute("role", "button");
          codeEl.setAttribute("tabindex", "0");
          codeEl.setAttribute(
            "aria-label",
            isMinus
              ? "Line 1, model-agnostic: all subsets of N. Click to toggle showing all N atoms on the molecule."
              : "Line 1, GraphSHAP-IQ: union of receptive-field power sets. Click to show the largest receptive field on the molecule.",
          );
          const trigger = () => {
            pinned = isMinus ? !pinned : false;
            hovered = null;
            show(false);
          };
          for (const child of rowEl.children) {
            child.addEventListener("pointerenter", (ev) => {
              if (ev.pointerType === "touch") return;
              hovered = isMinus;
              show(false);
            });
            child.addEventListener("pointerleave", (ev) => {
              if (ev.pointerType === "touch") return;
              hovered = null;
              show(false);
            });
            child.addEventListener("click", trigger);
          }
          codeEl.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter" || ev.key === " ") {
              ev.preventDefault();
              trigger();
            }
          });
        };
        bindLine1(minus, minusEntry.code, true);
        bindLine1(plus, plusEntry.code, false);

        const box = add(
          el("div", "gsqf-al"),
          add(el("p", "gsqf-al-title"), el("strong", "", "Algorithm 1"), " (GraphSHAP-IQ)"),
          add(
            el("div", "gsqf-al-require"),
            add(
              el("p", "gsqf-al-req"),
              add(el("span", "gsqf-al-chunk"), el("strong", "", "Require:"), " Graph ", math("g"), ","),
              " ",
              add(el("span", "gsqf-al-chunk"), math("l"), "-Layer GNN ", math("fg"), ", SI order ", math("k"), "."),
            ),
            add(el("div", "gsqf-al-sliders"), layersControl, orderControl, add(el("div", "gsqf-al-labels"), fieldLabel, allLabel)),
            add(el("div", "gsqf-al-art"), art),
            hint,
          ),
          table,
          add(el("p", "gsqf-al-return"), el("strong", "", "Return:"), " MIs ", math("mg"), ", SIs ", math("phi"), "."),
        );
        const nudge = indigoNudge(n, state.layers, c.choose);
        layer.append(box, nudge);

        // the numbers and the field for l and k
        const show = (fade) => {
          const d = { calls: part.calls[state.layers - 1], largest: part.largest[state.layers - 1], focus: part.focus[state.layers - 1], field: new Set(part.field[state.layers - 1]) };
          const allShown = showingAll();
          const hasSavings = all > d.calls;
          for (const node of cells.all) setText(node, thousands(all), fade);
          for (const node of cells.calls) setText(node, thousands(d.calls), fade);
          setText(cells.zero, hasSavings ? `${thousands(all - d.calls)} are 0` : "none zero", fade);
          zeroWrap.classList.toggle("gsqf-al-has-zero", hasSavings);
          for (const node of cells.sis) setText(node, thousands(part.sis[state.order - 1]), fade);
          setText(fieldLabel.querySelector("strong"), String(d.largest), fade);
          const pctText = hasSavings
            ? `${share(d.calls / all)} (${speedup(all, d.calls)} fewer calls)`
            : "100% (no reduction at this depth)";
          setText(pct, pctText, fade);
          pct.classList.toggle("gsqf-al-pct-full", !hasSavings);
          fill.style.width = `${(100 * d.calls) / all}%`;
          const fullCover = d.calls >= all && m.id !== "indigo";
          nudge.hidden = !fullCover;
          if (fullCover) {
            nudge.firstChild.textContent = `All ${n} atoms fit in ${state.layers} ${state.layers === 1 ? "hop" : "hops"}. View Indigo (20 atoms) →`;
          }
          const inside = allShown ? new Set(range(n)) : d.field;
          glowAtoms.forEach((node, k) => node.classList.toggle("gsqf-al-on", inside.has(k)));
          m.bonds.forEach(([i, j], b) => {
            const on = inside.has(i) && inside.has(j);
            glowBonds[b].classList.toggle("gsqf-al-on", on);
            for (const line of bondLines[b]) line.classList.toggle("gsqf-faded", !on);
          });
          atoms.forEach((node, k) => node.classList.toggle("gsqf-faded", !inside.has(k)));
          frame.setAttribute("cx", pos[d.focus][0]);
          frame.setAttribute("cy", pos[d.focus][1]);
          frame.classList.toggle("gsqf-al-off", allShown);
          fieldLabel.classList.toggle("gsqf-al-off", allShown);
          allLabel.classList.toggle("gsqf-al-off", !allShown);
          minus.classList.toggle("gsqf-al-pointed", allShown);
          plus.classList.toggle("gsqf-al-dim", allShown);
          minusEntry.code.setAttribute("aria-pressed", String(allShown));
          plusEntry.code.setAttribute("aria-pressed", String(!allShown));
          art.setAttribute("aria-label", allShown ? `${m.name}: all ${n} atoms` : `${m.name}: the largest receptive field of ${state.layers} layers, ${d.largest} of ${n} atoms`);
        };
        show(false);
      },
    };
  }
  // ===== end: algorithm =====

  // -- the frame of a figure: its selector, its stage, and its dots ----------------------------------

  const specOf = (name) => {
    const spec = FIGURES[name];
    return typeof spec === "function" ? { draw: spec } : spec;
  };
  const frames = figures.map((figure) => {
    const name = figure.dataset.figure;
    const stage = figure.querySelector(".graphshapiq-explorer-figure-stage");
    const spec = specOf(name);
    return { figure, name, stage, spec, follows: !!spec && !spec.fixed, width: -1, buttons: [], dots: [], state: {} };
  });

  const hints = []; // the hints at the swipe that are on the page
  let userSynced = false; // becomes true once the reader explicitly picks a molecule or question

  // the molecule and question currently shown by `frame`: uses `spec.defaultMolecule` (e.g. Indigo
  // for sparsity/budget figures) before the reader has explicitly chosen another molecule
  function shownOf(frame) {
    if (!userSynced && frame.spec?.defaultMolecule) {
      const def = moleculeOf(frame.spec.defaultMolecule);
      if (def) return { molecule: def.id, task: def.task };
    }
    return current;
  }

  // a molecule chosen in a figure: the figure tells the page, with its molecule's own question
  function choose(id, frame) {
    if (id === shownOf(frame)?.molecule) return;
    const task = moleculeOf(id).task;
    document.dispatchEvent(new CustomEvent(EVENT, { detail: { molecule: id, task, source: frame.figure } }));
  }

  function buildSelector(frame) {
    const bar = el("div", "gsqf-bar");
    const label = el("span", "gsqf-shown");
    // the molecule, where the thumbnails are not shown (a narrow page, and in print)
    const shown = el("span", "gsqf-shown-tile");
    const tiles = el("div", "gsqf-tiles");
    tiles.setAttribute("role", "group");
    tiles.setAttribute("aria-label", "Molecule of the figures");
    const dots = el("div", "gsqf-dots");
    dots.setAttribute("role", "group");
    dots.setAttribute("aria-label", "Molecule of the figures");
    for (const m of MOLS) {
      const button = el("button", "gsqf-tile-button");
      button.type = "button";
      button.title = m.name;
      button.setAttribute("aria-label", m.name);
      button.append(tile(m));
      button.addEventListener("click", () => choose(m.id, frame));
      tiles.append(button);
      frame.buttons.push(button);
      const dot = el("button", "gsqf-dot-button");
      dot.type = "button";
      dot.setAttribute("aria-label", m.name);
      dot.addEventListener("click", () => choose(m.id, frame));
      dots.append(dot);
      frame.dots.push(dot);
    }
    add(bar, shown, label, tiles);
    frame.stage.before(bar);
    frame.stage.after(dots);
    if (!hints.length) {
      // only the first figure says that it can be swiped, and only until it was
      const hint = el("p", "gsqf-hint", "Swipe for another molecule");
      dots.after(hint);
      hints.push(hint);
    }
    frame.label = label;
    frame.shown = shown;
    swipeable(frame);
  }

  // on a touch screen, a swipe sideways across a figure goes to the next molecule or the previous
  // one (as the FIxLIP page's figures): the figure follows the finger, and past a fifth of its
  // width, or flicked, the next molecule comes in from the other side. A swipe up or down scrolls.
  function swipeable(frame) {
    const { stage } = frame;
    let swipe = null;
    const shift = (dx) => {
      stage.style.transform = dx ? `translateX(${dx}px)` : "";
      stage.style.opacity = dx ? String(1 - Math.min(0.6, Math.abs(dx) / stage.clientWidth)) : "";
    };
    const at = () => MOLS.findIndex((m) => m.id === shownOf(frame).molecule);
    stage.addEventListener(
      "touchstart",
      (event) => {
        const zoomed = (window.visualViewport?.scale ?? 1) > 1.01; // then a drag pans the page
        const [touch] = event.touches;
        swipe = event.touches.length === 1 && !zoomed ? { x: touch.clientX, y: touch.clientY, dx: 0, sideways: null, moves: [[event.timeStamp, 0]] } : null;
      },
      { passive: true },
    );
    stage.addEventListener(
      "touchmove",
      (event) => {
        if (!swipe) return;
        const [touch] = event.touches;
        const [dx, dy] = [touch.clientX - swipe.x, touch.clientY - swipe.y];
        if (swipe.sideways === null) {
          if (Math.abs(dx) < 4 && Math.abs(dy) < 4) return;
          swipe.sideways = event.touches.length === 1 && Math.abs(dx) > Math.abs(dy);
          if (!swipe.sideways) {
            swipe = null; // the page scrolls
            return;
          }
          stage.classList.add("gsqf-swiping");
        }
        event.preventDefault(); // the drag is the figure's
        const end = (dx > 0 && at() === 0) || (dx < 0 && at() === MOLS.length - 1);
        swipe.dx = end ? dx / 4 : dx; // nothing beyond the first and the last molecule
        swipe.end = end;
        swipe.moves.push([event.timeStamp, dx]);
        shift(swipe.dx);
      },
      { passive: false },
    );
    const endSwipe = (event, cancelled) => {
      if (!swipe) return;
      const { dx, sideways, moves, end } = swipe;
      swipe = null;
      if (!sideways) return;
      stage.classList.remove("gsqf-swiping");
      const [time, from] = moves.find(([t]) => event.timeStamp - t <= 100) ?? moves.at(-1);
      const speed = (moves.at(-1)[1] - from) / Math.max(16, event.timeStamp - time);
      const flick = Math.abs(dx) > 20 && Math.abs(speed) > 0.3 && Math.sign(speed) === Math.sign(dx);
      shift(0);
      if (cancelled || end || !(Math.abs(dx) > stage.clientWidth / 5 || flick)) return;
      frame.entering = dx < 0 ? 1 : -1; // the side the next molecule comes in from
      for (const hint of hints.splice(0)) hint.style.visibility = "hidden"; // its room stays: nothing moves
      choose(MOLS[at() + (dx < 0 ? 1 : -1)].id, frame);
    };
    stage.addEventListener("touchend", (event) => endSwipe(event, false));
    stage.addEventListener("touchcancel", (event) => endSwipe(event, true));
  }

  // From one drawing of a figure to the next, part by part. A part that is the same in both stays as
  // it is, so nothing that is still flickers. The dot of a chart (circle.gsqf-dot) moves to its new
  // place. Every other part fades out before the part in its place fades in, so two texts are never
  // seen in one place.
  const OUT = 140; // milliseconds for the parts that leave, then IN for the parts that come
  const IN = 220;
  const MANY = 48; // more parts than this change as one
  function morph(last, layer) {
    const ownText = (node) => [...node.childNodes].some((child) => child.nodeType === 3 && child.data.trim());
    const isDot = (node) => node.localName === "circle" && node.classList.contains("gsqf-dot");
    // the marks of a part of the old layer (a) and of the new one (b)
    const walk = (a, b) => {
      if (a.isEqualNode(b)) return [[a, "gone"]];
      if (isDot(a) && isDot(b)) {
        const by = ["cx", "cy"].map((at) => Number(a.getAttribute(at)) - Number(b.getAttribute(at)));
        return [[a, "gone"], [b, "slide", by]];
      }
      // the same element with other content: its parts one by one. Otherwise it changes as a whole,
      // and so does an element with many parts that change, such as the points of a scatter plot
      const alike = a.cloneNode(false).isEqualNode(b.cloneNode(false));
      if (alike && b.children.length && a.children.length === b.children.length && !ownText(a) && !ownText(b)) {
        const marks = [...b.children].flatMap((child, k) => walk(a.children[k], child));
        if (marks.filter(([, name]) => name === "in").length <= MANY) return marks;
      }
      return [[a, "out"], [b, "in"]];
    };
    const same = last.children.length === layer.children.length;
    const marks = same ? [...layer.children].flatMap((child, k) => walk(last.children[k], child)) : walk(last, layer);
    for (const [node, name, by] of marks) {
      if (name === "slide") {
        const steps = [{ transform: `translate(${by[0]}px, ${by[1]}px)` }, { transform: "none" }];
        node.animate(steps, { duration: OUT + IN, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" });
      } else node.classList.add(`gsqf-${name}`);
    }
    return () => {
      for (const [node, name] of marks) node.classList.remove(`gsqf-${name}`);
    };
  }

  // what a figure reads for the molecule and the question shown
  function contextOf(frame, shown = shownOf(frame)) {
    const base = {
      data,
      extra,
      part: extra?.[frame.name],
      molecules: MOLS,
      tasks: data.tasks,
      name: frame.name,
      figure: frame.figure,
      width: frame.width,
      redraw: () => render(frame, true),
      choose: (id) => choose(id, frame),
    };
    if (!frame.follows || !shown) return { ...base, molecule: null, task: null, own: null, ex: null };
    const m = moleculeOf(shown.molecule);
    const task = taskOf(shown.task) ?? taskOf(m.task);
    return { ...base, molecule: m, task, own: taskOf(m.task), ex: explanationOf(m.id, task.id) };
  }

  // The highest drawing of a figure that follows the molecule, over all molecules (with their own
  // questions, and the question shown for the molecule shown), at the stage's width: its height is
  // the stage's min-height.
  function reserveStage(frame) {
    if (!frame.follows || frame.spec.reserve === false) return;
    const probe = el("div", "gsqf-layer gsqf-probe");
    probe.setAttribute("aria-hidden", "true");
    probe.inert = true;
    frame.stage.append(probe);
    let high = 0;
    const active = shownOf(frame);
    for (const m of MOLS) {
      const shown = m.id === active.molecule ? active : { molecule: m.id, task: m.task };
      probe.replaceChildren();
      try {
        frame.spec.draw(probe, contextOf(frame, shown), { ...frame.state });
      } catch {
        continue; // the figure itself reports it when it is drawn
      }
      high = Math.max(high, probe.getBoundingClientRect().height);
    }
    probe.remove();
    frame.stage.style.minHeight = high ? `${Math.ceil(high)}px` : "";
  }

  // A figure is drawn into a layer of its stage. With `fade`, the layer before stays under the new
  // one until the new one has taken its place (morph). Both lie in one cell of the stage, and the
  // stage keeps the height of the highest molecule, so nothing around the figure moves.
  function render(frame, fade = false) {
    const { stage, name, spec } = frame;
    if (!spec) return;
    frame.finish?.(); // a change that is still under way ends here
    const before = [...stage.querySelectorAll(":scope > .gsqf-layer")];
    const layer = el("div", "gsqf-layer");
    stage.append(layer);
    try {
      spec.draw(layer, contextOf(frame), frame.state);
    } catch (error) {
      console.error(`The figure "${name}" could not be drawn:`, error);
      layer.replaceChildren(el("p", "graphshapiq-explorer-figure-missing", stage.getAttribute("aria-label") ?? ""));
    }
    if (frame.follows) {
      const active = shownOf(frame);
      const m = moleculeOf(active.molecule);
      const task = taskOf(active.task) ?? taskOf(m.task);
      if (frame.spec.topologyOnly) {
        frame.label.replaceChildren(el("strong", "", m.name));
      } else {
        frame.label.replaceChildren(el("strong", "", m.name), el("span", "gsqf-question", `${task.label}?`));
      }
      if (frame.shown.dataset.molecule !== m.id) {
        frame.shown.replaceChildren(tile(m));
        frame.shown.dataset.molecule = m.id;
      }
      MOLS.forEach((x, k) => {
        frame.buttons[k].setAttribute("aria-pressed", String(x.id === m.id));
        frame.dots[k].setAttribute("aria-pressed", String(x.id === m.id));
      });
    }
    frame.figure.classList.add("gsqf-ready");
    const entering = frame.entering;
    frame.entering = 0;
    const last = before.pop();
    for (const node of before) node.remove();
    if (!fade || !last || reducedMotion()) {
      last?.remove();
      return;
    }
    // after a swipe, the new molecule comes in from the side that the finger came from
    if (entering) {
      last.remove();
      layer.animate([{ opacity: 0, transform: `translateX(${entering * 32}px)` }, { opacity: 1, transform: "none" }], { duration: OUT + IN, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" });
      return;
    }
    last.inert = true;
    let timer = 0;
    const clean = morph(last, layer);
    frame.finish = () => {
      frame.finish = null;
      clearTimeout(timer);
      last.remove();
      clean();
      for (const animation of layer.getAnimations({ subtree: true })) animation.cancel();
    };
    timer = setTimeout(frame.finish, OUT + IN + 40);
  }

  // a figure at a new width: its room for every molecule, then the figure
  function layout(frame, width) {
    frame.width = width;
    reserveStage(frame);
    render(frame);
  }

  function start() {
    data = window.SHAPIQ_GRAPHSHAPIQ_EXPLORER;
    extra = window.SHAPIQ_GRAPHSHAPIQ_EXPLORER_FIGURES ?? {};
    const hasPattern = (m) => (data.explanations[`${m.id}/${m.task}`]?.truth.length ? 0 : 1);
    MOLS = data.molecules.slice().sort((a, b) => TASK_ORDER.indexOf(a.task) - TASK_ORDER.indexOf(b.task) || hasPattern(a) - hasPattern(b));
    // the molecule the explorer shows (not the reader's own, "build"), or the explorer's first
    const known = (shown) => (shown && moleculeOf(shown.molecule) ? { molecule: shown.molecule, task: taskOf(shown.task) ? shown.task : moleculeOf(shown.molecule).task } : null);
    current = known(G.current) ?? { molecule: MOLS[0].id, task: MOLS[0].task };
    for (const frame of frames) {
      if (!frame.spec) {
        console.error(`The figure "${frame.name}" is not in figures.js.`);
        frame.stage.replaceChildren(el("p", "graphshapiq-explorer-figure-missing", frame.stage.getAttribute("aria-label") ?? ""));
        continue;
      }
      if (frame.follows) buildSelector(frame);
      // drawn at once, before the page is painted; a new width draws the figure again (in the next
      // frame, outside the observer's callback)
      layout(frame, Math.round(frame.stage.getBoundingClientRect().width));
      new ResizeObserver(([entry]) => {
        const now = Math.round(entry.contentRect.width);
        if (now === frame.width) return;
        requestAnimationFrame(() => layout(frame, now));
      }).observe(frame.stage);
    }
    // texts measured in a fallback font: again once the page's fonts are there
    if (document.fonts && document.fonts.status !== "loaded")
      document.fonts.ready.then(() => {
        for (const frame of frames) if (frame.spec) layout(frame, frame.width);
      });
    // another molecule or question, chosen in the explorer or in a figure: all figures show it, and
    // the figure it was chosen in keeps its place on the screen, whatever the figures above it do
    document.addEventListener(EVENT, (event) => {
      const shown = known(event.detail);
      if (!shown) return;
      const sameAsCurrent = shown.molecule === current.molecule && shown.task === current.task;
      // Ignore the explorer's initial auto-broadcast on load when it matches the initial default,
      // so figures with defaultMolecule stay on Indigo until the reader picks a molecule.
      if (sameAsCurrent && (event.detail?.source == null || userSynced)) return;
      const prev = new Map(frames.filter((f) => f.follows).map((f) => [f, shownOf(f)]));
      userSynced = true;
      current = shown;
      const source = event.detail.source instanceof Element ? event.detail.source : null;
      const before = source?.getBoundingClientRect().top;
      for (const frame of frames) {
        if (!frame.follows) continue;
        const was = prev.get(frame);
        const now = shownOf(frame);
        const changed = frame.spec.topologyOnly ? was.molecule !== now.molecule : was.molecule !== now.molecule || was.task !== now.task;
        if (changed) render(frame, true);
      }
      if (source) window.scrollBy({ top: source.getBoundingClientRect().top - before, behavior: "instant" });
    });
  }

  // the helpers, for trying a drawing in the browser's console (not for the figures, which have
  // them in scope): e.g. document.body.append(ShapiqGraphFigures.molecule(...))
  window.ShapiqGraphFigures = { FIGURES, molecule, chart, slider, panel, reading, columns, legend, reserve, explanationOf, predict, taskOf, moleculeOf, frames, get data() { return data; }, get extra() { return extra; }, get current() { return current; } };

  const missing = (error) => {
    console.error("The figures could not start:", error);
    // the description of every figure, as without JavaScript
    for (const { stage } of frames) stage.replaceChildren(el("p", "graphshapiq-explorer-figure-missing", stage.getAttribute("aria-label") ?? ""));
  };
  if (!G) {
    missing(new Error("ShapiqGraph (graphshapiq-common/assets/demo.js) is not on the page"));
    return;
  }
  const load = (name, file) =>
    window[name]
      ? Promise.resolve()
      : new Promise((resolve, reject) => {
          const loader = document.createElement("script");
          loader.src = `${root}${file}`;
          loader.onload = resolve;
          loader.onerror = reject;
          document.head.appendChild(loader);
        });
  // both are on the page (the directive adds them before this script): then at once
  if (window.SHAPIQ_GRAPHSHAPIQ_EXPLORER && window.SHAPIQ_GRAPHSHAPIQ_EXPLORER_FIGURES) {
    try {
      start();
    } catch (error) {
      missing(error);
    }
  } else
    Promise.all([load("SHAPIQ_GRAPHSHAPIQ_EXPLORER", "data.js"), load("SHAPIQ_GRAPHSHAPIQ_EXPLORER_FIGURES", "figures-data.js")])
      .then(start)
      .catch(missing);
})();
