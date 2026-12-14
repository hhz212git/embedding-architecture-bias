// The move study story: loads data/move.json (written by scripts/export_site.py) and draws
// every chart on the page. Scroll-driven figures redraw for each step; the rest are static
// charts with hover tooltips and a table view.
import { scrolly, fillStats, progressBar, onResize, reducedMotion, chapterBar } from "../assets/scrolly.js";
import { spaceChart } from "./space3d.js";

const data = await d3.json("data/move.json");
const [G, Q] = data.models; // EmbeddingGemma (bidirectional), Qwen3 (causal)
const ex = data.example;

const INK = "#1b1b1f", MUTED = "#5f6068", GRID = "#ececf1", AXIS = "#c9c9d2", BAR = "#a3a3ae";
const WORD = "#6d28d9", WORD_BG = "#ede9fe", EMPTY = "#f2f2f5", SEEN = "#cfd0d8";

const DUR = () => (reducedMotion() ? 0 : 700);
const tr = (sel, animate) =>
  animate && DUR() ? sel.interrupt().transition().duration(DUR()).ease(d3.easeCubicInOut) : sel.interrupt();

// 0.0063 -> "0.6%", 0.0459 -> "4.6%", 0.39 -> "39%"
const pct = (v) => {
  const p = v * 100;
  return (p >= 9.95 ? d3.format(".0f")(p) : d3.format(".1f")(p)) + "%";
};
const axisPct = (v) => d3.format(v < 0.01 ? ".1%" : ".0%")(v);
const trunc = (s, n) => (s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s);
const keyDot = (c) => `<span class="key-dot" style="background:${c}"></span>`;
const isNarrow = () => window.innerWidth < 900;

// ---------- page text
Object.assign(data.stats, {
  ex_title: ex.title,
  ex_word: ex.word,
  ex_g_pct: pct(ex.g),
  ex_q_pct: pct(ex.q),
  ex_ratio: `${d3.format(".1f")(ex.q / ex.g)}×`,
  len_short_q_pct: pct(data.length[0].q),
  len_long_q_pct: pct(data.length[data.length.length - 1].q),
});
fillStats(data.stats);
progressBar();
chapterBar();

// ---------- tooltip
const tip = d3.select("body").append("div").attr("class", "tooltip").attr("aria-hidden", "true");
function showTip(event, html) {
  tip.html(html).classed("on", true);
  const node = tip.node();
  const w = node.offsetWidth, h = node.offsetHeight;
  let x = event.clientX + 14, y = event.clientY + 14;
  if (x + w > window.innerWidth - 8) x = event.clientX - w - 14;
  if (y + h > window.innerHeight - 8) y = event.clientY - h - 14;
  tip.style("left", `${x}px`).style("top", `${y}px`);
}
const hideTip = () => tip.classed("on", false);
const titleTip = (t) =>
  `<b>${trunc(t.title, 110)}</b><div class="muted">${t.category}</div>` +
  `<div class="row">${keyDot(G.color)}${G.name} ${pct(t.g)}</div>` +
  `<div class="row">${keyDot(Q.color)}${Q.name} ${pct(t.q)}</div>`;

// ---------- helpers
function figSize(el, { maxH = 640, minH = 380 } = {}) {
  const w = el.clientWidth;
  const h = Math.max(minH, Math.min(maxH, window.innerHeight - 112));
  return { w, h };
}
const SANS = getComputedStyle(document.body).fontFamily;
const ctx2d = document.createElement("canvas").getContext("2d");
function measurer() {
  return (str, size, { weight = 400, family = null } = {}) => {
    ctx2d.font = `${weight} ${size}px ${family || SANS}`;
    return ctx2d.measureText(str).width;
  };
}
function tableView(container, columns, rows) {
  const d = container.append("details").attr("class", "table-view");
  d.append("summary").text("Show the numbers");
  const t = d.append("table");
  t.append("thead").append("tr").selectAll("th").data(columns).join("th").text((c) => c.label);
  t.append("tbody").selectAll("tr").data(rows).join("tr")
    .selectAll("td").data((r) => columns.map((c) => c.value(r))).join("td").text((v) => v);
}
function modelLabel(g, m, x, y, text) {
  g.append("circle").attr("cx", x + 5).attr("cy", y - 4).attr("r", 5).attr("fill", m.color);
  g.append("text").attr("x", x + 15).attr("y", y).attr("font-size", 14).attr("font-weight", 650).text(text);
}

// ======================================================================================
// Chapter 1: the example title, moved, and an illustration of the two measures (no results)
// ======================================================================================
const SERIF = "Georgia, 'Times New Roman', serif";
function titleTokens() {
  const i0 = ex.title.indexOf(ex.word);
  const split = (s) => s.trim().split(/\s+/).filter(Boolean);
  const before = split(ex.title.slice(0, i0)), after = split(ex.title.slice(i0 + ex.word.length));
  const others = [...before, ...after].map((text, i) => ({ key: `o${i}`, text }));
  const W = { key: "W", text: ex.word, word: true };
  return {
    tokens: [W, ...others],
    orders: {
      orig: [...others.slice(0, before.length), W, ...others.slice(before.length)],
      front: [W, ...others],
      end: [...others, W],
    },
  };
}
// Small seeded generator, so the illustration looks the same on every visit.
function seeded(a) {
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const halo = (t) => t.attr("stroke", "#fff").attr("stroke-width", 4).attr("paint-order", "stroke").attr("stroke-linejoin", "round");

function titleChart(el) {
  const root = d3.select(el);
  const { tokens, orders } = titleTokens();
  let svg, L, state = 0;

  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 640 });
    const small = w < 560;
    svg = root.append("svg").attr("width", w).attr("height", h).attr("role", "img")
      .attr("aria-label", `The title "${ex.title}" with "${ex.word}" moved to the front and to the end, ` +
        "and an illustration of how the shift and the nearest products are measured.");
    const measure = measurer();
    const base = 26;
    const space = measure("a b", base, { family: SERIF }) - measure("ab", base, { family: SERIF });
    const total = d3.sum(tokens, (t) => measure(t.text, base, { family: SERIF, weight: t.word ? 700 : 400 })) +
      space * (tokens.length - 1);
    const fs = Math.max(12, Math.min(base, (base * (w - 16)) / total));
    const k = fs / base;
    tokens.forEach((t) => (t.w = k * measure(t.text, base, { family: SERIF, weight: t.word ? 700 : 400 })));
    const xs = (order) => {
      let x = 6;
      const out = {};
      order.forEach((t) => { out[t.key] = x; x += t.w + space * k; });
      return out;
    };
    const line1 = 34 + fs, line2 = line1 + fs * 2.6;

    svg.append("text").attr("class", "lab1 note").attr("x", 6).attr("y", line1 - fs - 8);
    svg.append("text").attr("class", "lab2 note").attr("x", 6).attr("y", line2 - fs - 8)
      .text(`${ex.word} at the end`).attr("opacity", 0);
    const makeLine = (cls) => {
      const g = svg.append("g").attr("class", cls);
      const tok = g.selectAll("g.tok").data(tokens, (d) => d.key).join("g").attr("class", "tok");
      tok.filter((d) => d.word).append("rect")
        .attr("x", -4).attr("y", -fs * 0.95).attr("width", (d) => d.w + 8).attr("height", fs * 1.3)
        .attr("rx", 4).attr("fill", WORD_BG);
      tok.append("text").text((d) => d.text).attr("font-size", fs).style("font-family", SERIF)
        .attr("font-weight", (d) => (d.word ? 700 : 400)).attr("fill", (d) => (d.word ? WORD : INK));
    };
    makeLine("line1");
    makeLine("line2");

    // ---- the embedding space, drawn as an illustration
    const top = line2 + fs + 26;
    const ph = Math.max(280, h - top - 4);
    svg.attr("height", top + ph + 4);
    const R = Math.min(w * 0.15, ph * 0.24);
    const P1 = [w * (small ? 0.36 : 0.3), ph * (small ? 0.44 : 0.58)];
    const P2 = [P1[0] + R * 0.62, P1[1] + R * 0.22];
    const U = [w * 0.86, ph * (small ? 0.16 : 0.22)];
    const sp = svg.append("g").attr("class", "space").attr("transform", `translate(0,${top})`).attr("opacity", 0);
    sp.append("rect").attr("width", w).attr("height", ph).attr("rx", 10).attr("fill", "#f6f6f8");
    sp.append("text").attr("class", "note").attr("x", 14).attr("y", 24)
      .text(small ? "Embedding space (illustration)" : "Embedding space · an illustration, not real data");

    // other products, for the neighborhood step
    const rnd = seeded(11);
    const C = [(P1[0] + P2[0]) / 2, (P1[1] + P2[1]) / 2];
    const prods = [];
    // most products sit near the two versions (shared neighbors), a few farther out
    for (let tries = 0; prods.length < 34 && tries < 6000; tries++) {
      const near = prods.length < 20;
      const a = rnd() * 2 * Math.PI;
      const r = near ? R * 1.15 * Math.sqrt(rnd()) : R * (1.4 + 0.9 * rnd());
      const p = [C[0] + Math.cos(a) * r * (near ? 1 : 1.3), C[1] + Math.sin(a) * r];
      if (p[1] < 40 || p[1] > ph - 44 || p[0] < 12 || p[0] > w - 12) continue;
      const d1 = Math.hypot(p[0] - P1[0], p[1] - P1[1]), d2 = Math.hypot(p[0] - P2[0], p[1] - P2[1]);
      if (d1 < 18 || d2 < 18) continue;
      if (prods.some((q) => Math.hypot(q.x - p[0], q.y - p[1]) < 14)) continue;
      prods.push({ x: p[0], y: p[1], a: d1 < R, b: d2 < R });
    }
    const nb = sp.append("g").attr("class", "nbhd").attr("opacity", 0);
    [P1, P2].forEach((P) => nb.append("circle").attr("cx", P[0]).attr("cy", P[1]).attr("r", R).attr("fill", "none")
      .attr("stroke", MUTED).attr("stroke-width", 1.5).attr("stroke-dasharray", "6 4"));
    nb.selectAll(null).data(prods).join("circle").attr("cx", (d) => d.x).attr("cy", (d) => d.y)
      .attr("r", (d) => (d.a || d.b ? 5 : 3.5))
      .attr("fill", (d) => (d.a && d.b ? BAR : d.a || d.b ? WORD : "#c9c9d2"))
      .attr("stroke", "#fff").attr("stroke-width", 2);
    const lg = nb.append("g").attr("transform", `translate(14,${ph - 16})`);
    lg.append("circle").attr("cx", 5).attr("cy", -4).attr("r", 5).attr("fill", BAR);
    lg.append("text").attr("class", "note").attr("x", 15).text("near both versions: kept");
    const lx = measure("near both versions: kept", 13) + 40;
    lg.append("circle").attr("cx", lx + 5).attr("cy", -4).attr("r", 5).attr("fill", WORD);
    lg.append("text").attr("class", "note").attr("x", lx + 15).text("near only one: changed");

    // typical distance to an unrelated product
    const typ = sp.append("g").attr("class", "typ").attr("opacity", 0);
    typ.append("line").attr("x1", P1[0]).attr("y1", P1[1]).attr("x2", U[0]).attr("y2", U[1])
      .attr("stroke", MUTED).attr("stroke-width", 1.5).attr("stroke-dasharray", "6 4");
    typ.append("circle").attr("cx", U[0]).attr("cy", U[1]).attr("r", 8).attr("fill", BAR).attr("stroke", "#fff").attr("stroke-width", 2);
    typ.append("text").attr("x", U[0] + 8).attr("y", U[1] - 16).attr("text-anchor", "end").attr("font-size", 13)
      .attr("font-weight", 650).text("An unrelated product").call(halo);
    const ang = (Math.atan2(U[1] - P1[1], U[0] - P1[0]) * 180) / Math.PI;
    typ.append("text").attr("class", "note").attr("text-anchor", "middle")
      .attr("transform", `translate(${(P1[0] + U[0]) / 2},${(P1[1] + U[1]) / 2}) rotate(${ang}) translate(0,-9)`)
      .text(small ? "typical distance = 100%" : "typical distance between unrelated products = 100%").call(halo);

    // the shift between the two versions
    sp.append("line").attr("class", "shift-line").attr("x1", P1[0]).attr("y1", P1[1])
      .attr("stroke", WORD).attr("stroke-width", 2.5).attr("stroke-linecap", "round");
    sp.append("text").attr("class", "shift-lab").attr("font-size", 14).attr("font-weight", 700).attr("fill", WORD)
      .attr("text-anchor", "middle").text("shift").call(halo);
    sp.append("circle").attr("class", "p1").attr("cx", P1[0]).attr("cy", P1[1]).attr("r", 8).attr("fill", INK)
      .attr("stroke", "#fff").attr("stroke-width", 2);
    sp.append("circle").attr("class", "p2").attr("r", 8).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 2);
    sp.append("text").attr("x", P1[0] + 4).attr("y", P1[1] - 16).attr("text-anchor", "end").attr("font-size", 13)
      .attr("font-weight", 650).text(`${ex.word} at the front`).call(halo);
    sp.append("text").attr("class", "p2-lab").attr("text-anchor", "start").attr("font-size", 13)
      .attr("font-weight", 650).text(`${ex.word} at the end`).call(halo);
    sp.append("text").attr("class", "cap note").attr("x", 14).attr("y", ph - 16);

    L = { fs, line1, line2, P1, P2, small, pos: { orig: xs(orders.orig), front: xs(orders.front), end: xs(orders.end) } };
    update(state, false);
  }

  function update(s, animate) {
    state = s;
    const { line1, line2, pos, P1, P2 } = L;
    const order1 = s === 0 ? "orig" : "front";
    svg.select(".lab1").text(s === 0 ? "The original title" : `${ex.word} at the front`);
    tr(svg.selectAll(".line1 g.tok"), animate).attr("transform", (d) => `translate(${pos[order1][d.key]},${line1})`);
    const l2 = svg.selectAll(".line2 g.tok");
    if (s >= 2) {
      if (animate && +svg.select(".lab2").attr("opacity") === 0) {
        l2.attr("transform", (d) => `translate(${pos.front[d.key]},${line1})`).attr("opacity", 0);
      }
      tr(l2, animate).attr("transform", (d) => `translate(${pos.end[d.key]},${line2})`).attr("opacity", 1);
      tr(svg.select(".lab2"), animate).attr("opacity", 1);
    } else {
      tr(l2, animate).attr("opacity", 0);
      tr(svg.select(".lab2"), animate).attr("opacity", 0);
    }

    const apart = s >= 3;
    const Q2 = apart ? P2 : P1;
    tr(svg.select(".space"), animate).attr("opacity", apart ? 1 : 0);
    tr(svg.select(".p2"), animate).attr("cx", Q2[0]).attr("cy", Q2[1]);
    tr(svg.select(".p2-lab"), animate).attr("x", Q2[0] - 4).attr("y", Q2[1] + 26).attr("opacity", apart ? 1 : 0);
    tr(svg.select(".shift-line"), animate).attr("x2", Q2[0]).attr("y2", Q2[1]);
    tr(svg.select(".shift-lab"), animate).attr("x", (P1[0] + Q2[0]) / 2 + 30).attr("y", (P1[1] + Q2[1]) / 2 - 2)
      .attr("opacity", apart ? 1 : 0);
    tr(svg.select(".typ"), animate).attr("opacity", s === 4 ? 1 : s >= 5 ? 0.25 : 0);
    tr(svg.select(".nbhd"), animate).attr("opacity", s >= 5 ? 1 : 0);
    svg.select(".cap").text(
      s === 3 ? (L.small ? "Farther apart: the model reacted more." : "The farther apart the two points, the more the model reacted to the move.")
        : s === 4 ? (L.small ? "Shift = gap ÷ typical distance" : "Shift = the gap between the two versions ÷ the typical distance.")
          : "",
    );
  }
  return { render, update };
}

// ======================================================================================
// Chapter 3: the example's coordinates, first as a point on a two-coordinate map, then as
// bars, one per coordinate, for both versions and both models
// ======================================================================================
function vectorChart(el) {
  const root = d3.select(el);
  const vec = ex.vectors;
  const dims = d3.range(vec[G.key].front.length);
  const diffs = Object.fromEntries(
    [G, Q].map((m) => [m.key, vec[m.key].end.map((v, i) => v - vec[m.key].front[i])]),
  );
  const ZOOM = 8;
  const DIMS = { [G.key]: "768", [Q.key]: "1,024" };
  const yMax = Math.max(
    d3.max([G, Q].flatMap((m) => [...vec[m.key].front, ...vec[m.key].end].map(Math.abs))),
    ZOOM * d3.max([G, Q].flatMap((m) => diffs[m.key].map(Math.abs))),
  );
  const num = d3.format("+.3f");
  const numTip = d3.format("+.4f");
  let svg, L, state = 0;

  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 680 });
    const small = w < 560;
    svg = root.append("svg").attr("width", w).attr("role", "img")
      .attr("aria-label", `The bindings title placed by ${G.name}'s first two coordinates, then the first ` +
        `${dims.length} coordinates of each model's embedding for both versions of "${ex.title}", drawn as bars, ` +
        `and the difference between them. Shift: ${G.name} ${pct(ex.g)}, ${Q.name} ${pct(ex.q)}.`);
    const labW = small ? 6 : 176;
    [[`${ex.word} first`, ex.front], [`${ex.word} last`, ex.end]].forEach(([lab, t], i) => {
      const y = 18 + i * 24;
      svg.append("text").attr("class", "note").attr("x", 6).attr("y", y).text(lab);
      svg.append("text").attr("x", small ? 86 : labW).attr("y", y).attr("font-size", small ? 13 : 15)
        .style("font-family", SERIF).text(trunc(t, small ? 34 : 64));
    });
    const top = 62;
    const ph = Math.max(190, Math.min(280, (h - top - 8) / 2));
    svg.attr("height", top + 2 * ph + 8);
    const x = d3.scaleBand(dims, [labW, w - 4]).paddingInner(0.3);
    const rowsTop = 30, axisH = 8;
    const rh = (ph - rowsTop - axisH) / 3;

    [G, Q].forEach((m, mi) => {
      const g = svg.append("g").attr("class", `panel panel-${mi}`).attr("transform", `translate(0,${top + mi * ph})`);
      modelLabel(g, m, 6, 16, `${m.name} · ${m.family}`);
      g.append("text").attr("class", "shift-lab").attr("x", w - 4).attr("y", 16).attr("text-anchor", "end")
        .attr("font-size", 15).attr("font-weight", 700).attr("opacity", 0)
        .text(`shift ${pct(m === G ? ex.g : ex.q)}`);
      // column highlight, drawn behind the bars
      const hl = g.append("rect").attr("class", "hl").attr("y", rowsTop).attr("height", 3 * rh)
        .attr("width", x.step()).attr("rx", 3).attr("fill", GRID).attr("opacity", 0);
      const rows = [
        { name: `${ex.word} first`, vals: vec[m.key].front, color: BAR, z: 1 },
        { name: `${ex.word} last`, vals: vec[m.key].end, color: BAR, z: 1 },
        { name: `The difference, scaled ${ZOOM}×`, vals: diffs[m.key], color: m.color, z: ZOOM },
      ];
      rows.forEach((r, ri) => {
        const rg = g.append("g").attr("class", `row row-${ri}`);
        const mid = rowsTop + rh * ri + rh / 2;
        const s = (rh / 2 - 2) / yMax;
        const deco = rg.append("g").attr("class", "deco");
        deco.append("line").attr("x1", labW).attr("x2", w - 4).attr("y1", mid).attr("y2", mid).attr("stroke", AXIS);
        rg.selectAll("rect.bar").data(r.vals.map((v, i) => ({
          i, v, w: x.bandwidth(),
          x: x(i), y: v * r.z > 0 ? mid - v * r.z * s : mid, h: Math.max(0.5, Math.abs(v * r.z * s)),
        }))).join("rect").attr("class", "bar")
          .attr("x", (d) => d.x).attr("width", x.bandwidth()).attr("y", (d) => d.y).attr("height", (d) => d.h)
          .attr("fill", r.color);
        deco.append("text").attr("class", "note").attr("x", 6).attr("y", small ? mid - rh / 2 + 11 : mid + 4)
          .attr("font-size", small ? 11 : 12).text(r.name).call(halo);
      });
      // hover (or tap) a column to read that coordinate's values
      const gap = (x.step() - x.bandwidth()) / 2;
      g.append("g").attr("class", "hits").selectAll("rect").data(dims).join("rect")
        .attr("x", (i) => x(i) - gap).attr("width", x.step()).attr("y", rowsTop).attr("height", 3 * rh)
        .attr("fill", "transparent")
        .on("pointermove pointerdown", (event, i) => {
          hl.attr("x", x(i) - gap).attr("opacity", 1);
          const f = vec[m.key].front[i], e = vec[m.key].end[i];
          showTip(event, `<b>${m.name}, coordinate ${i + 1} of ${DIMS[m.key]}</b>` +
            `<div class="row">${ex.word} first: ${numTip(f)}</div>` +
            `<div class="row">${ex.word} last: ${numTip(e)}</div>` +
            `<div class="row muted">Difference (last − first): ${numTip(e - f)}</div>`);
        })
        .on("pointerleave", () => { hl.attr("opacity", 0); hideTip(); });
    });

    // ---- the map: the same title placed by its first two coordinates
    const c = vec[G.key].front.slice(0, 2);
    const lim = Math.max(Math.abs(c[0]), Math.abs(c[1])) * 1.8;
    const areaTop = top + 34, areaH = 2 * ph - 60;
    // on phones the step cards cover the middle of the figure, so the map sits at the top
    const S = small ? Math.min(w * 0.58, areaH * 0.5) : Math.min(areaH, (w - 40) * 0.5);
    const mx0 = small ? 6 : 24, my0 = small ? areaTop + 4 : areaTop + (areaH - S) / 2;
    const sx = d3.scaleLinear([-lim, lim], [mx0, mx0 + S]);
    const sy = d3.scaleLinear([-lim, lim], [my0 + S, my0]);
    const map = svg.append("g").attr("class", "map").attr("opacity", 0).attr("pointer-events", "none");
    map.append("rect").attr("x", mx0).attr("y", my0).attr("width", S).attr("height", S).attr("rx", 8).attr("fill", "#f6f6f8");
    map.append("line").attr("x1", mx0).attr("x2", mx0 + S).attr("y1", sy(0)).attr("y2", sy(0)).attr("stroke", AXIS);
    map.append("line").attr("x1", sx(0)).attr("x2", sx(0)).attr("y1", my0).attr("y2", my0 + S).attr("stroke", AXIS);
    map.append("text").attr("class", "note").attr("x", mx0 + S - 6).attr("y", sy(0) - 8).attr("text-anchor", "end").text("Coordinate 1 →");
    map.append("text").attr("class", "note").attr("x", sx(0) + 8).attr("y", my0 + 16).text("↑ Coordinate 2");
    const P = [sx(c[0]), sy(c[1])];
    map.append("line").attr("x1", P[0]).attr("x2", P[0]).attr("y1", P[1]).attr("y2", sy(0))
      .attr("stroke", MUTED).attr("stroke-width", 1.5).attr("stroke-dasharray", "4 3");
    map.append("line").attr("x1", P[0]).attr("x2", sx(0)).attr("y1", P[1]).attr("y2", P[1])
      .attr("stroke", MUTED).attr("stroke-width", 1.5).attr("stroke-dasharray", "4 3");
    map.append("line").attr("x1", sx(0)).attr("x2", P[0]).attr("y1", sy(0)).attr("y2", sy(0)).attr("stroke", INK).attr("stroke-width", 4);
    map.append("line").attr("x1", sx(0)).attr("x2", sx(0)).attr("y1", sy(0)).attr("y2", P[1]).attr("stroke", INK).attr("stroke-width", 4);
    map.append("text").attr("x", (sx(0) + P[0]) / 2).attr("y", sy(0) - 8).attr("text-anchor", "middle").attr("font-size", 12)
      .attr("font-weight", 650).text(`1: ${num(c[0])}`).call(halo);
    map.append("text").attr("x", sx(0) + 8).attr("y", (sy(0) + P[1]) / 2 + 4).attr("font-size", 12)
      .attr("font-weight", 650).text(`2: ${num(c[1])}`).call(halo);
    map.append("circle").attr("cx", P[0]).attr("cy", P[1]).attr("r", 7).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 2);
    map.append("text").attr("x", P[0]).attr("y", P[1] + 22).attr("text-anchor", "middle").attr("font-size", 13)
      .attr("font-weight", 650).text(`${ex.word} first`).call(halo);
    map.append("text").attr("class", "note").attr("x", mx0).attr("y", my0 + S + 18)
      .text(`${G.name}, coordinates 1 and 2 only`);

    // the same two coordinates as bars, on the map's scale, beside it
    const bx = mx0 + S + (small ? 22 : 56), bw = 28, base = sy(0), k = (S / 2) / lim;
    const mapBars = c.map((v, i) => ({
      x: bx + i * (bw + 16), w: bw, y: (v > 0 ? base - v * k : base) - top, h: Math.max(1, Math.abs(v * k)),
    }));
    map.append("line").attr("x1", bx - 8).attr("x2", bx + 2 * bw + 24).attr("y1", base).attr("y2", base).attr("stroke", AXIS);
    c.forEach((_, i) => map.append("text").attr("class", "note").attr("x", mapBars[i].x + bw / 2).attr("y", base - 8)
      .attr("text-anchor", "middle").text(i + 1));
    map.append("text").attr("class", "note").attr("x", bx - 8).attr("y", base - 30).text(small ? "As bars" : "The same two, as bars");

    L = { mapBars };
    update(state, false);
  }

  function update(s, animate) {
    state = s;
    const s0 = s === 0;
    const p0 = svg.select(".panel-0");
    tr(svg.select(".map"), animate).attr("opacity", s0 ? 1 : 0);
    tr(p0.selectAll(".row-1, .row-2, .xax, .row-0 .deco"), animate).attr("opacity", s0 ? 0 : 1);
    tr(p0.selectAll(".row-0 rect.bar"), animate)
      .attr("x", (d) => (s0 && d.i < 2 ? L.mapBars[d.i].x : d.x))
      .attr("width", (d) => (s0 && d.i < 2 ? L.mapBars[d.i].w : d.w))
      .attr("y", (d) => (s0 && d.i < 2 ? L.mapBars[d.i].y : d.y))
      .attr("height", (d) => (s0 && d.i < 2 ? L.mapBars[d.i].h : d.h))
      .attr("opacity", (d) => (s0 && d.i >= 2 ? 0 : 1))
      .attr("fill", (d) => (d.i < 2 && s <= 1 ? INK : BAR));
    tr(svg.select(".panel-1"), animate).attr("opacity", s >= 2 ? 1 : 0);
    tr(svg.selectAll(".shift-lab"), animate).attr("opacity", s >= 3 ? 1 : 0);
    // only visible bars answer the pointer
    svg.select(".panel-0 .hits").style("pointer-events", s0 ? "none" : null);
    svg.select(".panel-1 .hits").style("pointer-events", s >= 2 ? null : "none");
    svg.selectAll(".hl").attr("opacity", 0);
    hideTip();
  }
  return { render, update };
}

// ======================================================================================
// Chapter 2: who can see whom (attention masks)
// ======================================================================================
function attentionChart(el) {
  const root = d3.select(el);
  const i0 = ex.title.indexOf(ex.word);
  const split = (s) => s.trim().split(/\s+/).filter(Boolean);
  const others = [...split(ex.title.slice(0, i0)), ...split(ex.title.slice(i0 + ex.word.length))]
    .map((text, i) => ({ key: `o${i}`, text }));
  const W = { key: "W", text: ex.word, word: true };
  const orders = { front: [W, ...others], end: [...others, W] };
  const tokens = [W, ...others];
  const n = tokens.length;
  const cells = tokens.flatMap((r) => tokens.map((c) => ({ id: `${r.key}|${c.key}`, r, c })));
  let svg, L, state = 0;

  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 600 });
    svg = root.append("svg").attr("width", w).attr("height", h).attr("role", "img")
      .attr("aria-label", "A grid of which words each word can see, for a bidirectional and a causal model.");
    const measure = measurer();
    const fsz = w < 520 ? 12 : 14;
    const labW = d3.max(tokens, (t) => measure(t.text, fsz, { weight: 650 })) + 14;
    const topLab = 84 + labW * 0.75;
    const cell = Math.floor(Math.min((w - labW - 16) / n, (h - topLab - 90) / n, 62));
    const ox = Math.max(0, (w - labW - n * cell) / 2 - 20);
    svg.attr("height", topLab + n * cell + 60);
    const gx = labW + ox, gy = topLab;
    L = { cell, gx, gy, fsz, narrow: w < 560 };

    svg.append("text").attr("class", "head").attr("x", ox).attr("y", 20).attr("font-size", 17).attr("font-weight", 700);
    svg.append("circle").attr("class", "head-dot").attr("cx", ox + 6).attr("cy", 40).attr("r", 5);
    svg.append("text").attr("class", "head-sub note").attr("x", ox + 16).attr("y", 44);

    svg.append("g").attr("class", "cells").selectAll("rect").data(cells, (d) => d.id).join("rect")
      .attr("width", cell - 2).attr("height", cell - 2).attr("rx", 3);
    svg.append("g").attr("class", "rowlabs").selectAll("text").data(tokens, (d) => d.key).join("text")
      .attr("text-anchor", "end").attr("font-size", fsz).attr("dy", "0.35em")
      .attr("font-weight", (d) => (d.word ? 700 : 400)).attr("fill", (d) => (d.word ? WORD : INK)).text((d) => d.text);
    svg.append("g").attr("class", "collabs").selectAll("text").data(tokens, (d) => d.key).join("text")
      .attr("font-size", fsz).attr("font-weight", (d) => (d.word ? 700 : 400))
      .attr("fill", (d) => (d.word ? WORD : INK)).text((d) => d.text);
    svg.append("text").attr("class", "note").attr("x", ox).attr("y", 64)
      .text(w < 560 ? "Rows: the word being read. Shaded: words it can see." : "Each row is a word being read; shaded squares are the words it can see.");
    svg.append("rect").attr("class", "pool").attr("fill", "none").attr("stroke", INK).attr("stroke-width", 1.5)
      .attr("rx", 5).attr("opacity", 0);
    svg.append("text").attr("class", "caption note").attr("x", gx).attr("y", gy + n * cell + 44).attr("font-size", 13);
    update(state, false);
  }

  function update(s, animate) {
    state = s;
    const { cell, gx, gy } = L;
    const causal = s >= 1;
    const order = s >= 2 ? orders.end : orders.front;
    const idx = Object.fromEntries(order.map((t, i) => [t.key, i]));
    svg.select(".head").text(causal ? "Causal: Qwen3" : "Bidirectional: EmbeddingGemma");
    svg.select(".head-dot").attr("fill", causal ? Q.color : G.color);
    svg.select(".head-sub").text(causal ? (L.narrow ? "Sees itself and earlier words" : "Each word sees only itself and the words before it") : "Each word sees every word");
    tr(svg.selectAll(".cells rect"), animate)
      .attr("x", (d) => gx + idx[d.c.key] * cell)
      .attr("y", (d) => gy + idx[d.r.key] * cell)
      .attr("fill", (d) => {
        const seen = !causal || idx[d.c.key] <= idx[d.r.key];
        return !seen ? EMPTY : d.c.word ? WORD : SEEN;
      });
    tr(svg.selectAll(".rowlabs text"), animate).attr("x", gx - 8).attr("y", (d) => gy + idx[d.key] * cell + cell / 2 - 1);
    tr(svg.selectAll(".collabs text"), animate)
      .attr("transform", (d) => `translate(${gx + idx[d.key] * cell + cell / 2},${gy - 8}) rotate(-45)`);
    const pool = svg.select(".pool");
    if (s === 0) {
      pool.attr("x", gx - 4).attr("y", gy - 4).attr("width", n * cell + 6).attr("height", n * cell + 6);
    } else {
      pool.attr("x", gx - 4).attr("y", gy + (n - 1) * cell - 4).attr("width", n * cell + 6).attr("height", cell + 6);
    }
    tr(pool, animate).attr("opacity", s === 0 || s === 3 ? 1 : 0);
    svg.select(".caption").text(
      s === 0 ? "EmbeddingGemma's embedding is the average of all the rows."
        : s === 3 ? "Qwen3's embedding comes from the last row only."
          : "",
    );
  }
  return { render, update };
}

// ======================================================================================
// Chapter 4: 404 titles, as two swarms and then as a paired scatter
// ======================================================================================
function swarmChart(el) {
  const root = d3.select(el);
  const T = data.titles;
  const domain = [0.002, 0.5];
  const ticks = [0.003, 0.01, 0.03, 0.1, 0.3];
  const nQ = T.filter((t) => t.q > t.g).length, nG = T.length - nQ;
  let svg, P, state = 0, delaunay = null, pts = [];

  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 660, minH: 420 });
    const m = { top: 28, right: 16, bottom: 58, left: 56 };
    const r = w < 520 ? 2.6 : 3.6;
    const xS = d3.scaleLog(domain, [m.left, w - m.right]).clamp(true);
    const ih = h - m.top - m.bottom;
    const rowY = { g: m.top + ih * 0.27, q: m.top + ih * 0.72 };
    const swarm = (key) => {
      const nodes = T.map((t) => ({ t, x: xS(t[key]), y: rowY[key] }));
      const sim = d3.forceSimulation(nodes)
        .force("x", d3.forceX((d) => xS(d.t[key])).strength(1))
        .force("y", d3.forceY(rowY[key]).strength(0.05))
        .force("c", d3.forceCollide(r + 0.7)).stop();
      for (let i = 0; i < 180; i++) sim.tick();
      return new Map(nodes.map((d) => [d.t.id, [d.x, d.y]]));
    };
    const S = Math.min(w - m.left - m.right, ih);
    const ox = m.left + (w - m.left - m.right - S) / 2;
    const sx = d3.scaleLog(domain, [ox, ox + S]).clamp(true);
    const sy = d3.scaleLog(domain, [m.top + S, m.top]).clamp(true);
    P = { w, h, m, r, xS, sx, sy, S, ox, ih, rowY, sw: { g: swarm("g"), q: swarm("q") } };
    P.ext = Object.fromEntries(["g", "q"].map((k) => [k, d3.extent([...P.sw[k].values()], (p) => p[1])]));

    svg = root.append("svg").attr("width", w).attr("height", h).attr("role", "img")
      .attr("aria-label", `Shift for each of ${T.length} titles under ${G.name} and ${Q.name}. ` +
        `${Q.name} moved ${nQ} of them more.`);
    svg.append("g").attr("class", "axis xaxis");
    svg.append("g").attr("class", "axis yaxis").attr("opacity", 0);
    svg.append("text").attr("class", "axis-title xtitle").attr("text-anchor", "middle");
    svg.append("text").attr("class", "axis-title ytitle").attr("text-anchor", "middle").attr("opacity", 0);

    // swarm annotations
    const ann = svg.append("g").attr("class", "swarm-ann");
    [["g", G], ["q", Q]].forEach(([k, mdl]) => {
      const a = ann.append("g").attr("class", `ann-${k}`).attr("opacity", 0);
      const [y0, y1] = P.ext[k];
      modelLabel(a, mdl, m.left - 4, y0 - 16, `${mdl.name} · ${mdl.family}`);
      const med = d3.median(T, (t) => t[k]);
      a.append("line").attr("x1", xS(med)).attr("x2", xS(med)).attr("y1", y0 - 6).attr("y2", y1 + 6)
        .attr("stroke", MUTED).attr("stroke-width", 1.5).attr("stroke-dasharray", "6 4");
      a.append("text").attr("class", "note").attr("x", xS(med) + 6).attr("y", y1 + 18).text(`median ${pct(med)}`);
    });

    // scatter annotations
    const sc = svg.append("g").attr("class", "scatter-ann").attr("opacity", 0);
    sc.append("line").attr("x1", sx(domain[0])).attr("y1", sy(domain[0])).attr("x2", sx(domain[1])).attr("y2", sy(domain[1]))
      .attr("stroke", MUTED).attr("stroke-width", 1.5).attr("stroke-dasharray", "6 4");
    sc.append("text").attr("class", "note").attr("text-anchor", "middle")
      .attr("transform", `translate(${sx(0.12)},${sy(0.12)}) rotate(-45) translate(0,14)`).text("equal shift");
    const measure = measurer();
    const tl = `${Q.name} moved it more: ${nQ}`, br = `${G.name} moved it more: ${nG}`;
    sc.append("circle").attr("cx", ox + 14).attr("cy", m.top + 13).attr("r", 5).attr("fill", Q.color);
    sc.append("text").attr("x", ox + 24).attr("y", m.top + 18).attr("font-size", 14).attr("font-weight", 650).text(tl).call(halo);
    sc.append("circle").attr("cx", ox + S - 18 - measure(br, 14, { weight: 650 })).attr("cy", m.top + S - 17).attr("r", 5)
      .attr("fill", G.color);
    sc.append("text").attr("x", ox + S - 8).attr("y", m.top + S - 12).attr("text-anchor", "end")
      .attr("font-size", 14).attr("font-weight", 650).text(br).call(halo);

    const dots = svg.append("g").attr("class", "dots");
    dots.selectAll("circle.g").data(T, (d) => d.id).join("circle").attr("class", "g")
      .attr("r", r).attr("fill", G.color).attr("stroke", "#fff").attr("stroke-width", 1);
    dots.selectAll("circle.q").data(T, (d) => d.id).join("circle").attr("class", "q")
      .attr("r", r).attr("stroke", "#fff").attr("stroke-width", 1);

    ann.raise();
    // the Wilcoxon signed-rank results, shown on the last step over a faded scatter
    const st = data.stats;
    const card = root.append("div").attr("class", "stat-card").attr("aria-hidden", "true");
    card.append("h4").text("Wilcoxon signed-rank test");
    card.append("p").attr("class", "sub").text(`${Q.name} against ${G.name}, paired by title, two-sided`);
    const tb = card.append("table").attr("class", "spec").append("tbody");
    [
      ["Titles (pairs)", st.wil_n],
      [`${Q.name} moved the title more`, `${st.n_q_larger} of ${st.n_titles} (${st.share_q_larger})`],
      ["Median shift", `${G.name} ${st.median_g_pct}, ${Q.name} ${st.median_q_pct}`],
      ["Median of the paired differences", st.wil_med_diff],
      ["Test statistic W", st.wil_W],
      ["p-value", st.wilcoxon_p.replace(/^p\s*/, "")],
      ["Effect size (rank-biserial r)", st.wil_r],
    ].forEach(([k, v]) => { const tr_ = tb.append("tr"); tr_.append("th").text(k); tr_.append("td").text(v); });
    card.append("p").attr("class", "fig-caption")
      .text("r runs from −1 to +1; +1 would mean Qwen3 moved every title more. Shifts are shares of the distance to an unrelated product.");
    const exA = svg.append("g").attr("class", "ex-ann").attr("opacity", 0);
    exA.append("line").attr("stroke", INK).attr("stroke-width", 1);
    exA.append("text").attr("font-size", 13).attr("font-weight", 650)
      .attr("stroke", "#fff").attr("stroke-width", 4).attr("paint-order", "stroke").attr("stroke-linejoin", "round");

    svg.append("rect").attr("class", "hit").attr("width", w).attr("height", h).attr("fill", "transparent")
      .on("pointermove", (event) => {
        if (!delaunay) return;
        const [mx, my] = d3.pointer(event);
        const i = delaunay.find(mx, my);
        const p = pts[i];
        if (!p || Math.hypot(p[0] - mx, p[1] - my) > 24) return hideTip();
        showTip(event, titleTip(p[2]));
      })
      .on("pointerleave", hideTip);
    update(state, false);
  }

  function update(s, animate) {
    state = s;
    const { w, h, m, r, xS, sx, sy, S, ox, sw } = P;
    const scatter = s >= 2;
    const xa = d3.axisBottom(scatter ? sx : xS).tickValues(ticks).tickFormat(axisPct)
      .tickSize(-(scatter ? S : h - m.top - m.bottom)).tickPadding(8);
    tr(svg.select(".xaxis"), animate).attr("transform", `translate(0,${scatter ? m.top + S : h - m.bottom})`).call(xa);
    svg.select(".xaxis").call((g) => {
      g.select(".domain").remove();
      g.selectAll(".tick line").attr("stroke", GRID);
    });
    svg.select(".xtitle").attr("x", scatter ? ox + S / 2 : (m.left + w - m.right) / 2)
      .attr("y", (scatter ? m.top + S : h - m.bottom) + 42)
      .text(scatter ? `${G.name} shift (log scale)`
        : w < 560 ? "Shift (log scale)" : "Shift, as a share of the distance to an unrelated product (log scale)");
    const ya = d3.axisLeft(sy).tickValues(ticks).tickFormat(axisPct).tickSize(-S).tickPadding(8);
    svg.select(".yaxis").attr("transform", `translate(${ox},0)`).call(ya)
      .call((g) => { g.select(".domain").remove(); g.selectAll(".tick line").attr("stroke", GRID); });
    tr(svg.select(".yaxis"), animate).attr("opacity", scatter ? 1 : 0);
    svg.select(".ytitle").attr("transform", `translate(${Math.max(14, ox - 44)},${m.top + S / 2}) rotate(-90)`)
      .text(`${Q.name} shift (log scale)`);
    tr(svg.select(".ytitle"), animate).attr("opacity", scatter ? 1 : 0);

    tr(svg.select(".ann-g"), animate).attr("opacity", scatter ? 0 : 1);
    tr(svg.select(".ann-q"), animate).attr("opacity", s === 1 ? 1 : 0);
    tr(svg.select(".scatter-ann"), animate).attr("opacity", scatter ? 1 : 0);

    const hi = s === 3 ? ex.id : null;
    const gd = svg.selectAll("circle.g"), qd = svg.selectAll("circle.q");
    if (!scatter) {
      tr(gd, animate).attr("cx", (d) => sw.g.get(d.id)[0]).attr("cy", (d) => sw.g.get(d.id)[1]).attr("opacity", 1).attr("r", r);
      tr(qd, animate).attr("cx", (d) => sw.q.get(d.id)[0]).attr("cy", (d) => sw.q.get(d.id)[1])
        .attr("opacity", s >= 1 ? 1 : 0).attr("fill", Q.color).attr("r", r).attr("stroke", "#fff").attr("stroke-width", 1);
    } else {
      tr(gd, animate).attr("cx", (d) => sx(d.g)).attr("cy", (d) => sy(d.q)).attr("opacity", 0);
      tr(qd, animate).attr("cx", (d) => sx(d.g)).attr("cy", (d) => sy(d.q))
        .attr("fill", (d) => (d.q > d.g ? Q.color : G.color))
        .attr("opacity", (d) => (hi && d.id !== hi ? 0.3 : 1))
        .attr("r", (d) => (d.id === hi ? r * 2.2 : r))
        .attr("stroke", (d) => (d.id === hi ? INK : "#fff"))
        .attr("stroke-width", (d) => (d.id === hi ? 2 : 1));
      qd.filter((d) => d.id === hi).raise();
    }
    const exA = svg.select(".ex-ann");
    if (s === 3) {
      const px = sx(ex.g), py = sy(ex.q);
      const left = px > ox + S * 0.55;
      const lx = left ? px - 30 : px + 30, ly = py - 30;
      exA.select("line").attr("x1", px + (left ? -8 : 8)).attr("y1", py - 8).attr("x2", lx).attr("y2", ly + 4);
      exA.select("text").attr("x", lx + (left ? -4 : 4)).attr("y", ly).attr("text-anchor", left ? "end" : "start")
        .text(trunc(ex.title, 52));
    }
    tr(exA, animate).attr("opacity", s === 3 ? 1 : 0);
    const table = s === 4;
    root.select(".stat-card").classed("on", table).attr("aria-hidden", table ? null : "true");
    tr(svg, animate).style("opacity", table ? 0.15 : 1);
    svg.select(".hit").style("pointer-events", table ? "none" : null);
    if (table) hideTip();

    pts = scatter
      ? data.titles.map((t) => [sx(t.g), sy(t.q), t])
      : [
        ...data.titles.map((t) => [...sw.g.get(t.id), t]),
        ...(s >= 1 ? data.titles.map((t) => [...sw.q.get(t.id), t]) : []),
      ];
    delaunay = d3.Delaunay.from(pts, (p) => p[0], (p) => p[1]);
  }
  return { render, update };
}

// ======================================================================================
// Chapter 4, inline: medians per category
// ======================================================================================
function categoryChart(container) {
  const root = d3.select(container);
  const rows = d3.rollups(data.titles, (v) => ({
    n: v.length, g: d3.median(v, (t) => t.g), q: d3.median(v, (t) => t.q),
  }), (t) => t.category).map(([category, v]) => ({ category, ...v })).sort((a, b) => b.q - a.q);
  const nLarger = rows.filter((d) => d.q > d.g).length;

  root.select(".chart")?.remove();
  root.selectAll(".legend, .fig-caption, .table-view").remove();
  const legend = root.append("div").attr("class", "legend");
  legend.html(`<span>${keyDot(G.color)}${G.name}</span><span>${keyDot(Q.color)}${Q.name}</span>`);
  const box = root.append("div").attr("class", "chart");
  const w = box.node().clientWidth;
  const rh = 28, m = { top: 8, right: 18, bottom: 40, left: w < 560 ? 140 : 262 };
  const h = m.top + rows.length * rh + m.bottom;
  const x = d3.scaleLog([0.005, 0.12], [m.left, w - m.right]).clamp(true);
  const y = (i) => m.top + i * rh + rh / 2;
  const svg = box.append("svg").attr("width", w).attr("height", h).attr("role", "img")
    .attr("aria-label", `Median shift per category. ${Q.name}'s median is larger in ${nLarger} of ${rows.length} categories.`);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.bottom})`)
    .call(d3.axisBottom(x).tickValues([0.005, 0.01, 0.02, 0.05, 0.1]).tickFormat(axisPct)
      .tickSize(-(h - m.top - m.bottom)).tickPadding(8))
    .call((g) => { g.select(".domain").remove(); g.selectAll(".tick line").attr("stroke", GRID); });
  svg.append("text").attr("class", "axis-title").attr("x", (m.left + w - m.right) / 2).attr("y", h - 6)
    .attr("text-anchor", "middle").text("Median shift (log scale)");
  const maxChars = Math.floor((m.left - 44) / 6.6);
  const row = svg.append("g").selectAll("g").data(rows).join("g").attr("transform", (_, i) => `translate(0,${y(i)})`);
  row.append("rect").attr("x", 0).attr("y", -rh / 2).attr("width", w).attr("height", rh).attr("fill", "transparent");
  const lab = row.append("text").attr("x", m.left - 12).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13);
  lab.append("tspan").text((d) => trunc(d.category, maxChars));
  lab.append("tspan").attr("fill", MUTED).text((d) => `  ${d.n}`);
  row.append("line").attr("x1", (d) => x(d.g)).attr("x2", (d) => x(d.q)).attr("stroke", AXIS).attr("stroke-width", 2);
  row.append("circle").attr("cx", (d) => x(d.g)).attr("r", 5).attr("fill", G.color).attr("stroke", "#fff").attr("stroke-width", 2);
  row.append("circle").attr("cx", (d) => x(d.q)).attr("r", 5).attr("fill", Q.color).attr("stroke", "#fff").attr("stroke-width", 2);
  row.on("pointermove", (event, d) => showTip(event,
    `<b>${d.category}</b><div class="muted">${d.n} title${d.n === 1 ? "" : "s"}</div>` +
    `<div class="row">${keyDot(G.color)}${G.name} ${pct(d.g)}</div><div class="row">${keyDot(Q.color)}${Q.name} ${pct(d.q)}</div>`))
    .on("pointerleave", hideTip);
  root.append("p").attr("class", "fig-caption").text(
    `${Q.name}'s median is larger in ${nLarger} of ${rows.length} categories. The number after each name is how many titles it has; ` +
    `${rows.filter((d) => d.n < 3).length} categories have fewer than three, so their medians are rough.`);
  tableView(root, [
    { label: "Category", value: (d) => d.category },
    { label: "Titles", value: (d) => d.n },
    { label: G.name, value: (d) => pct(d.g) },
    { label: Q.name, value: (d) => pct(d.q) },
  ], rows);
}

// ======================================================================================
// Chapter 5: nearest products for the example
// ======================================================================================
function neighborsChart(el) {
  const root = d3.select(el);
  let state = 0;

  function render() {
    root.selectAll("*").remove();
    const lists = root.append("div").attr("class", "nb-lists");
    const head = lists.append("div").attr("class", "nb-head");
    head.append("span").attr("class", "nb-model");
    head.append("span").attr("class", "nb-count");
    const cols = lists.append("div").attr("class", "nb-cols");
    cols.append("div").attr("class", "nb-col front").call((c) => { c.append("h4").text(`${ex.word} at the front`); c.append("ol"); });
    cols.append("div").attr("class", "nb-col end").call((c) => { c.append("h4").text(`${ex.word} at the end`); c.append("ol"); });
    lists.append("p").attr("class", "fig-caption").text(`The ten closest products to "${ex.title}" among ${data.stats.n_products} listings.`);

    update(state, false);
  }

  function update(s) {
    state = s;
    const mdl = s <= 1 ? Q : G;
    const nb = ex.neighbors[mdl.key];
    root.select(".nb-model").html(`${keyDot(mdl.color)}${mdl.name}`);
    root.select(".nb-count").text(s === 0 ? "" : `${nb.changed} of 10 neighbors changed`);
    const mark = s >= 1;
    const newCls = mdl === Q ? "new" : "new-g";
    root.select(".nb-col.front ol").selectAll("li").data(nb.front).join("li")
      .attr("title", (d) => d.title).text((d) => d.title).attr("class", (d) => (mark && !d.kept ? "left" : null));
    root.select(".nb-col.end ol").selectAll("li").data(nb.end).join("li")
      .attr("title", (d) => d.title).text((d) => d.title).attr("class", (d) => (mark && !d.kept ? newCls : null));
    root.select(".nb-col.end").style("opacity", s === 0 ? 0.12 : 1);
  }
  return { render, update };
}

// ======================================================================================
// Chapter 6: title length
// ======================================================================================
function lengthChart(container) {
  const root = d3.select(container);
  root.selectAll(".chart, .legend, .fig-caption, .table-view").remove();
  const rows = data.length;
  const box = root.append("div").attr("class", "chart");
  const w = box.node().clientWidth, h = 300;
  const m = { top: 14, right: w < 520 ? 92 : 124, bottom: 48, left: 46 };
  const x = d3.scalePoint(rows.map((d) => d.bin), [m.left, w - m.right]).padding(0.3);
  const y = d3.scaleLinear([0, d3.max(rows, (d) => d.q) * 1.12], [h - m.bottom, m.top]).nice();
  const svg = box.append("svg").attr("width", w).attr("height", h).attr("role", "img")
    .attr("aria-label", `Median shift by title length. ${Q.name} falls from ${pct(rows[0].q)} to ${pct(rows[rows.length - 1].q)}; ${G.name} stays near ${pct(d3.median(rows, (d) => d.g))}.`);
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.left},0)`)
    .call(d3.axisLeft(y).ticks(5).tickFormat(d3.format(".0%")).tickSize(-(w - m.left - m.right)).tickPadding(8))
    .call((g) => { g.select(".domain").remove(); g.selectAll(".tick line").attr("stroke", GRID); });
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.bottom})`)
    .call(d3.axisBottom(x).tickSize(0).tickPadding(10).tickFormat((b) => (w < 520 ? b.replace(" words", "") : b)))
    .call((g) => g.select(".domain").attr("stroke", AXIS));
  svg.append("text").attr("class", "axis-title").attr("x", (m.left + w - m.right) / 2).attr("y", h - 6)
    .attr("text-anchor", "middle").text("Title length (words)");
  const focus = svg.append("line").attr("y1", m.top).attr("y2", h - m.bottom).attr("stroke", AXIS).attr("opacity", 0);
  [[G, "g"], [Q, "q"]].forEach(([mdl, k]) => {
    svg.append("path").datum(rows).attr("fill", "none").attr("stroke", mdl.color).attr("stroke-width", 2)
      .attr("stroke-linejoin", "round").attr("stroke-linecap", "round")
      .attr("d", d3.line((d) => x(d.bin), (d) => y(d[k])));
    svg.append("g").selectAll("circle").data(rows).join("circle").attr("cx", (d) => x(d.bin)).attr("cy", (d) => y(d[k]))
      .attr("r", 4.5).attr("fill", mdl.color).attr("stroke", "#fff").attr("stroke-width", 2);
    const last = rows[rows.length - 1];
    const lg = svg.append("g").attr("transform", `translate(${x(last.bin) + 14},${y(last[k]) + 4})`);
    lg.append("line").attr("x1", 0).attr("x2", 12).attr("y1", -4).attr("y2", -4).attr("stroke", mdl.color).attr("stroke-width", 2);
    lg.append("text").attr("x", 17).attr("font-size", 13).attr("font-weight", 650).text(mdl.name);
  });
  const step = x.step();
  svg.append("g").selectAll("rect").data(rows).join("rect")
    .attr("x", (d) => x(d.bin) - step / 2).attr("width", step).attr("y", m.top).attr("height", h - m.top - m.bottom)
    .attr("fill", "transparent")
    .on("pointermove", (event, d) => {
      focus.attr("x1", x(d.bin)).attr("x2", x(d.bin)).attr("opacity", 1);
      showTip(event, `<b>${d.bin}</b><div class="muted">${d.titles} titles</div>` +
        `<div class="row">${keyDot(G.color)}${G.name} ${pct(d.g)}</div><div class="row">${keyDot(Q.color)}${Q.name} ${pct(d.q)}</div>`);
    })
    .on("pointerleave", () => { focus.attr("opacity", 0); hideTip(); });
  tableView(root, [
    { label: "Title length", value: (d) => d.bin },
    { label: "Titles", value: (d) => d.titles },
    { label: G.name, value: (d) => pct(d.g) },
    { label: Q.name, value: (d) => pct(d.q) },
  ], rows);
}

// ======================================================================================
// Wire it up
// ======================================================================================
function story(id, makeChart, figId) {
  const chart = makeChart(document.getElementById(figId));
  let current = 0;
  chart.render();
  const scroller = scrolly(document.getElementById(id), (i) => {
    if (i === current) return;
    current = i;
    chart.update(i, true);
  });
  return {
    chart,
    resize() {
      chart.render();
      chart.update(current, false);
      scroller.resize();
    },
  };
}

const stories = [
  story("ch-title", titleChart, "fig-title"),
  story("ch-attn", attentionChart, "fig-attn"),
  story("ch-umap", (el) => spaceChart(el, { models: [G, Q], ex, showTip, hideTip, reducedMotion }), "fig-umap"),
  story("ch-vec", vectorChart, "fig-vec"),
  story("ch-swarm", swarmChart, "fig-swarm"),
  story("ch-nbrs", neighborsChart, "fig-nbrs"),
];
// The 3D view's layout file is larger, so it loads after everything else has drawn.
d3.json("data/space.json")
  .then((space) => { fillStats(space.stats); stories[2].chart.setData(space); })
  .catch((err) => { console.error(err); stories[2].chart.fail(); });

const inline = () => {
  categoryChart(document.getElementById("fig-cats"));
  lengthChart(document.getElementById("fig-length"));
};
inline();

let lastWidth = window.innerWidth;
onResize(() => {
  if (Math.abs(window.innerWidth - lastWidth) < 2 && isNarrow()) return; // ignore mobile URL-bar height changes
  lastWidth = window.innerWidth;
  hideTip();
  stories.forEach((s) => s.resize());
  inline();
});
