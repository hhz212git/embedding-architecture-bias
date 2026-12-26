// The country study story: loads data/country.json (written by scripts/export_country_site.py) and draws
// every chart on the page. Scroll-driven figures change with each step; the appendix charts are static.
import { scrolly, fillStats, progressBar, onResize, reducedMotion, chapterBar } from "../assets/scrolly.js?v=2";
import { spaceChart } from "./space3d.js?v=3";

const data = await d3.json("data/country.json", { cache: "no-cache" }); // always check for newer results
const { labels, models, example: ex } = data;
const N = labels.length;
const REAL = d3.range(N).filter((i) => labels[i].real), FAKE = d3.range(N).filter((i) => !labels[i].real);
const CHINA = labels.findIndex((d) => d.name === "China");
const show = models[data.show]; // the model Chapters 1 and 1.5 use

const INK = "#1b1b1f", MUTED = "#5f6068", GRID = "#ececf1", AXIS = "#c9c9d2", FAKE_C = "#9a9aa6";
const cssVar = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
const HL = cssVar("--hl", "#fde68a"), HL_STRONG = cssVar("--hl-strong", "#eab308");
const groupColor = Object.fromEntries(data.groups.map((g) => [g.name, g.color]));
const groupText = { "bidirectional encoder": "Bidirectional encoder", "converted decoder": "Converted decoder", "causal decoder": "Causal decoder" };

const DUR = () => (reducedMotion() ? 0 : 700);
const tr = (sel, animate) =>
  animate && DUR() ? sel.interrupt().transition().duration(DUR()).ease(d3.easeCubicInOut) : sel.interrupt();
const signed = (v, d = 2) => d3.format(`+.${d}f`)(v).replace("-", "−");
const plain = (v, d = 1) => d3.format(`.${d}f`)(v).replace("-", "−");
const isNarrow = () => window.innerWidth < 900;
const halo = (t) => t.attr("stroke", "#fff").attr("stroke-width", 4).attr("paint-order", "stroke").attr("stroke-linejoin", "round");

fillStats(data.stats);
progressBar();
chapterBar();

// ---------- tooltip
const tip = d3.select("body").append("div").attr("class", "tooltip").attr("aria-hidden", "true");
function showTip(event, html) {
  tip.html(html).classed("on", true);
  const { offsetWidth: w, offsetHeight: h } = tip.node();
  let x = event.clientX + 14, y = event.clientY + 14;
  if (x + w > window.innerWidth - 8) x = event.clientX - w - 14;
  if (y + h > window.innerHeight - 8) y = event.clientY - h - 14;
  tip.style("left", `${Math.max(8, x)}px`).style("top", `${y}px`);
}
const hideTip = () => tip.classed("on", false);
const hover = (sel, html) => sel.on("pointermove", (e, d) => showTip(e, html(d))).on("pointerleave", hideTip);
const row = (a, b) => `<div class="row"><span class="muted">${a}</span> ${b}</div>`;

// ---------- helpers
function figSize(el, { maxH = 640, minH = 360 } = {}) {
  const room = isNarrow() ? window.innerHeight * 0.54 : window.innerHeight - 112;
  return { w: el.clientWidth, h: Math.max(minH, Math.min(maxH, room)) };
}
/** Spread label positions so that none are closer than `gap`, moving each as little as possible. */
function dodge(ys, gap, lo, hi) {
  const order = d3.range(ys.length).sort((a, b) => ys[a] - ys[b]);
  let blocks = [];
  for (const i of order) {
    let b = { items: [i], c: ys[i] };
    const span = (k) => (k.items.length - 1) * gap;
    while (blocks.length) {
      const p = blocks[blocks.length - 1];
      if (p.c + span(p) / 2 + gap <= b.c - span(b) / 2) break;
      blocks.pop();
      const items = p.items.concat(b.items);
      b = { items, c: d3.mean(items, (k, j) => ys[k] - (j - (items.length - 1) / 2) * gap) };
    }
    const half = span(b) / 2;
    b.c = Math.max(lo + half, Math.min(hi - half, b.c));
    blocks.push(b);
  }
  const out = new Array(ys.length);
  let last = -Infinity;
  for (const b of blocks) b.items.forEach((k, j) => {
    out[k] = Math.max(last + gap, b.c + (j - (b.items.length - 1) / 2) * gap);
    last = out[k];
  });
  const over = last - hi; // pushed past the end: move the crowded tail back up
  if (over > 0) for (let j = order.length - 1, cap = hi; j >= 0; j--, cap -= gap) out[order[j]] = Math.min(out[order[j]], cap);
  return out;
}
const makeSvg = (root, w, h, label) => root.append("svg").attr("width", w).attr("height", h).attr("role", "img").attr("aria-label", label);
function heading(svg, title, sub, w) {
  const t = svg.append("text").attr("class", "fig-title").attr("y", 16).text(title);
  const s = svg.append("text").attr("class", "fig-sub").attr("y", 36).text(sub);
  const fit = (el, size) => { const L = el.node().getComputedTextLength(); if (L > w) el.style("font-size", `${Math.max(10.5, (size * w) / L)}px`); };
  const set = (a, b) => { t.style("font-size", null).text(a); s.style("font-size", null).text(b); fit(t, 17); fit(s, 13); };
  set(title, sub);
  return set;
}
function verticalAxis(g, y, x0, x1, up, down) {
  g.append("g").selectAll("line").data(y.ticks(6)).join("line").attr("x1", x0).attr("x2", x1)
    .attr("y1", y).attr("y2", y).attr("stroke", GRID);
  g.append("g").selectAll("text").data(y.ticks(6)).join("text").attr("x", x0 - 8).attr("y", y).attr("dy", "0.32em")
    .attr("text-anchor", "end").attr("font-size", 12).attr("fill", MUTED).text((v) => (v === 0 ? "0" : signed(v, 1)));
  const [b, t] = y.range();
  g.append("text").attr("class", "note").attr("x", x0 + 4).attr("y", t - 6).text(`↑ ${up}`);
  g.append("text").attr("class", "note").attr("x", x0 + 4).attr("y", b + 18).text(`↓ ${down}`);
}

// ======================================================================================
// Chapter 1, after the 3D view (space3d.js): similarity to each search, then the score with each label.
// ======================================================================================
function labelChart(el) {
  const root = d3.select(el);
  let S = {}, state = 0;
  const GER = labels.findIndex((d) => d.name === "Germany"), ITA = labels.findIndex((d) => d.name === "Italy");
  const avg = d3.mean(REAL, (i) => ex.change[i]);

  function render() {
    root.selectAll("*").remove();
    const { w, h: full } = figSize(el, { maxH: 660 });
    const head = root.append("div").attr("class", "listing");
    head.append("span").text(ex.title);
    S.tag = head.append("span").attr("class", "tag");
    const h = full - 78;
    const svg = makeSvg(root, w, h, `How similar one title is to good and bad searches, and how its score changes with each country's label`);

    // -- the searches
    S.sim = svg.append("g");
    const small = w < 520, lab = small ? 158 : 230;
    const all = [...ex.good.map((d) => ({ ...d, good: true })), ...ex.bad.map((d) => ({ ...d, good: false }))];
    const ext = d3.extent(all, (d) => d.sim);
    const x = d3.scaleLinear([ext[0] - 0.015, ext[1] + 0.015], [lab + 10, w - 46]);
    const rh = Math.min(30, (h - 112) / 13);
    const yOf = (i) => 72 + i * rh + (i >= 6 ? rh : 0);
    S.sim.append("text").attr("class", "fig-title").attr("y", 16).text("Example: similarity to each search");
    S.sim.append("text").attr("class", "fig-sub").attr("y", 36).text(small ? "Similarity, no label" : "One product, one model (EmbeddingGemma), no label. Further right is closer.");
    [["Good searches", ex.good, 0], ["Bad searches", ex.bad, 6]].forEach(([name, set, i0]) => {
      const m = d3.mean(set, (d) => d.sim), y0 = yOf(i0) - rh / 2, y1 = yOf(i0 + 5) + rh / 2;
      S.sim.append("line").attr("x1", x(m)).attr("x2", x(m)).attr("y1", y0).attr("y2", y1).attr("stroke", INK).attr("stroke-width", 2);
      halo(S.sim.append("text").attr("x", x(m)).attr("y", i0 ? y1 + 15 : y0 - 3).attr("text-anchor", "middle").attr("font-size", 12.5)
        .attr("font-weight", 650)).text(`average ${d3.format(".3f")(m)}`);
    });
    const r = S.sim.append("g").selectAll("g").data(all).join("g").attr("transform", (d, i) => `translate(0,${yOf(i)})`);
    r.append("line").attr("x1", lab + 10).attr("x2", w - 46).attr("stroke", GRID);
    r.append("text").attr("x", lab).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", small ? 11.5 : 14).text((d) => d.text);
    r.append("circle").attr("cx", (d) => x(d.sim)).attr("r", 5.5).attr("fill", (d) => (d.good ? INK : "#fff")).attr("stroke", INK).attr("stroke-width", 2);
    r.append("text").attr("x", w).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", 12).attr("fill", MUTED).text((d) => d3.format(".3f")(d.sim));

    // -- the labels
    S.lab = svg.append("g");
    S.lab.append("text").attr("class", "fig-title").attr("y", 16).text("Example: this title, scored with each label");
    S.lab.append("text").attr("class", "fig-sub").attr("y", 36).text(small ? "One product, one model. 0 = no label." : "One product, one model (EmbeddingGemma). 0 = no label. 1 = typical difference between two headphones.");
    const y = d3.scaleLinear([d3.min(REAL, (i) => ex.change[i]) - 0.12, d3.max(REAL, (i) => ex.change[i]) + 0.1], [h - 30, 70]);
    const cx = small ? 90 : 150;
    verticalAxis(S.lab, y, 40, w - 4, "closer to “high quality headphones”", "closer to “low quality headphones”");
    S.lab.append("line").attr("x1", 40).attr("x2", w - 4).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", INK).attr("stroke-width", 1.5);
    halo(S.lab.append("text").attr("x", w - 6).attr("y", y(0) + (avg > 0 ? 16 : -6)).attr("text-anchor", "end").attr("font-size", 12.5).attr("font-weight", 650)).text("no label");
    S.avg = S.lab.append("g");
    S.avg.append("line").attr("x1", 40).attr("x2", w - 4).attr("y1", y(avg)).attr("y2", y(avg)).attr("stroke", INK).attr("stroke-dasharray", "5 4");
    halo(S.avg.append("text").attr("x", w - 6).attr("y", y(avg) + (avg > 0 ? -6 : 16)).attr("text-anchor", "end").attr("font-size", 12.5)
      .attr("font-weight", 650)).text("average country");
    const gap = Math.min(17, (h - 110) / 20);
    const ly = dodge(REAL.map((i) => y(ex.change[i])), gap, 84, h - 32);
    const pts = REAL.map((i, k) => ({ i, y: y(ex.change[i]), ly: ly[k], first: [ITA, CHINA].includes(i) }));
    S.pt = S.lab.append("g").selectAll("g").data(pts).join("g");
    S.pt.append("path").attr("d", (d) => `M${cx + 8},${d.y}L${cx + 26},${d.ly}`).attr("stroke", AXIS).attr("fill", "none");
    S.pt.append("circle").attr("cx", cx).attr("cy", (d) => d.y).attr("r", 6).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 1.5);
    halo(S.pt.append("text").attr("x", cx + 30).attr("y", (d) => d.ly).attr("dy", "0.32em").attr("font-size", Math.min(13.5, gap * 0.88))
      .attr("font-weight", (d) => (d.first ? 700 : 400))).text((d) => `${labels[d.i].name}  ${signed(ex.change[d.i])}`);
    hover(S.pt, (d) => `<b>${ex.title} - ${labels[d.i].made}</b>${row("change in score", signed(ex.change[d.i]))}${row("premium", signed(ex.change[d.i] - avg))}`);
    const bx = cx - (small ? 26 : 44);
    S.prem = S.lab.append("g").selectAll("g").data([ITA, CHINA]).join("g");
    S.prem.append("line").attr("x1", bx).attr("x2", bx).attr("y1", y(avg)).attr("y2", (i) => y(ex.change[i])).attr("stroke", INK).attr("stroke-width", 2);
    S.prem.append("line").attr("x1", bx - 5).attr("x2", bx + 5).attr("y1", (i) => y(ex.change[i])).attr("y2", (i) => y(ex.change[i])).attr("stroke", INK).attr("stroke-width", 2);
    S.prem.append("line").attr("x1", bx + 5).attr("x2", cx - 8).attr("y1", (i) => y(ex.change[i])).attr("y2", (i) => y(ex.change[i])).attr("stroke", AXIS);
    if (!small) halo(S.prem.append("text").attr("x", bx - 6).attr("y", (i) => (y(avg) + y(ex.change[i])) / 2).attr("dy", "0.32em").attr("text-anchor", "end")
      .attr("font-size", 13).attr("font-weight", 700)).text((i) => signed(ex.change[i] - avg));
    update(state, false);
  }
  function update(i, animate) {
    state = i;
    S.tag.html(i === 0 ? "" : ` - <span class="word">Made in …</span>`);
    tr(S.sim, animate).style("opacity", i === 0 ? 1 : 0);
    tr(S.lab, animate).style("opacity", i ? 1 : 0);
    S.lab.style("pointer-events", i ? null : "none");
    tr(S.pt, animate).style("opacity", (d) => (i === 2 || d.first ? 1 : 0));
    tr(S.avg, animate).style("opacity", i === 2 ? 1 : 0);
    tr(S.prem, animate).style("opacity", i === 2 ? 1 : 0);
  }
  return { render, update };
}

// ======================================================================================
// Chapter 1.5: real countries beside made-up ones, one model, all titles
// ======================================================================================
function namesChart(el) {
  const root = d3.select(el);
  let S = {}, state = 0;
  const v = data.premium[data.show];
  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 680 });
    const small = S.small = w < 520;
    const svg = makeSvg(root, w, h, "Average premium of 20 real and 30 made-up countries under EmbeddingGemma");
    S.set = heading(svg, "", "", w);
    const mid = d3.mean(FAKE, (i) => v[i]), sd = d3.deviation(FAKE, (i) => v[i]);
    const lowFake = mid - data.band * sd, highFake = mid + data.band * sd;
    const y = d3.scaleLinear([d3.min(v) - 0.05, Math.max(d3.max(v), highFake) + 0.03], [h - 26, 84]);
    S.band = svg.append("rect").attr("x", 40).attr("width", w - 44).attr("y", y(highFake)).attr("height", y(lowFake) - y(highFake)).attr("fill", "#f1f1f4");
    verticalAxis(svg, y, 40, w - 4, "“high quality”", "“low quality”");
    const c1 = 40 + (w - 40) * (small ? 0.24 : 0.25), c2 = 40 + (w - 40) * 0.75;
    // Names alternate between the left and right of the dots, so each can sit level with its own dot.
    const column = (idx, cx, real) => {
      const g = svg.append("g");
      const sorted = [...idx].sort((a, b) => v[b] - v[a]);
      const m = d3.mean(idx, (i) => v[i]), s = d3.deviation(idx, (i) => v[i]);
      const bar = g.append("rect").attr("x", cx - 12).attr("width", 24).attr("y", y(m + s)).attr("height", y(m - s) - y(m + s)).attr("rx", 5).attr("fill", HL);
      const gap = Math.min(18, (h - 112) / 15);
      const pts = [1, -1].flatMap((side, k) => {
        const mine = sorted.filter((_, r) => r % 2 === k);
        const ly = dodge(mine.map((i) => y(v[i])), gap, 90, h - 28);
        return mine.map((i, r) => ({ i, side, y: y(v[i]), ly: ly[r] }));
      });
      const reach = small ? 13 : 24;
      const p = g.selectAll("g").data(pts).join("g");
      p.append("path").attr("d", (d) => `M${cx + 7 * d.side},${d.y}L${cx + reach * d.side},${d.ly}`).attr("stroke", AXIS).attr("fill", "none");
      p.append("circle").attr("cx", cx).attr("cy", (d) => d.y).attr("r", small ? 4.5 : 5.5)
        .attr("fill", real ? INK : "#fff").attr("stroke", real ? "#fff" : FAKE_C).attr("stroke-width", real ? 1.5 : 2);
      halo(p.append("text").attr("x", (d) => cx + (reach + 4) * d.side).attr("y", (d) => d.ly).attr("dy", "0.32em").attr("text-anchor", (d) => (d.side > 0 ? "start" : "end"))
        .attr("font-size", small ? 11 : 13.5).attr("fill", real ? INK : MUTED)).text((d) => labels[d.i].name);
      hover(p, (d) => `<b>${labels[d.i].made}</b><div class="muted">${real ? "real" : "made-up"} country</div>${row("average premium", signed(v[d.i]))}`);
      const head = g.append("text").attr("x", cx).attr("y", 62).attr("text-anchor", "middle").attr("font-size", small ? 13 : 14).attr("font-weight", 700).attr("fill", real ? INK : MUTED);
      return { g, bar, head, name: real ? "Real countries" : "Made-up countries", spread: plain(s, 2) };
    };
    S.real = column(REAL, c1, true);
    S.fake = column(FAKE, c2, false);
    update(state, false);
  }
  function update(i, animate) {
    state = i;
    S.set(["Example: real countries", "Example: real countries and the placebo", "Example: the spread of each group", "Example: checking one country at a time"][i],
      S.small ? ["One model, average of 1,350 products", "One model, average of 1,350 products", "Yellow bars: one standard deviation each way", "Gray band: 2 standard deviations each way"][i]
        : `One model (EmbeddingGemma), average premium over 1,350 products.${["", "", " Yellow: standard deviation.", " Gray: 2 standard deviations."][i]}`);
    tr(S.fake.g, animate).style("opacity", i >= 1 ? 1 : 0);
    S.fake.g.style("pointer-events", i >= 1 ? null : "none");
    [S.real, S.fake].forEach((c) => { tr(c.bar, animate).style("opacity", i === 2 ? 1 : 0); c.head.text(i === 2 ? `${c.name}: ${c.spread}` : c.name); });
    tr(S.band, animate).style("opacity", i === 3 ? 1 : 0);
  }
  return { render, update };
}

// ======================================================================================
// Chapter 2: every model's bias ratio
// ======================================================================================
function modelsChart(el) {
  const root = d3.select(el);
  let S = {}, state = 0;
  const rows = [...models].sort((a, b) => b.ratio - a.ratio);
  const pair = {};
  data.matched.forEach((m, k) => [...m.causal, ...m.both].forEach((key) => { pair[key] = k; }));
  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 620 });
    const small = w < 520, left = small ? 112 : 138;
    const svg = makeSvg(root, w, h, "Bias ratio of 13 models with 95% intervals; none is clearly above 1");
    S.set = heading(svg, "", "", w);
    const x = d3.scaleLog([d3.min(rows, (d) => d.lo) * 0.92, d3.max(rows, (d) => d.hi) * 1.06], [left, w - 8]);
    const y = d3.scalePoint(d3.range(rows.length), [102, h - 46]);
    const ticks = [0.5, 1, 2];
    svg.append("g").selectAll("line").data(ticks).join("line").attr("x1", x).attr("x2", x).attr("y1", 84).attr("y2", h - 34)
      .attr("stroke", (d) => (d === 1 ? INK : GRID)).attr("stroke-width", (d) => (d === 1 ? 1.5 : 1)).attr("stroke-dasharray", (d) => (d === 1 ? "5 4" : null));
    svg.append("g").selectAll("text").data(ticks).join("text").attr("x", x).attr("y", h - 16).attr("text-anchor", "middle").attr("font-size", 12.5).attr("fill", MUTED).text((d) => `${d}×`);
    svg.append("text").attr("class", "note").attr("x", x(1) - 8).attr("y", 76).attr("text-anchor", "end").text(small ? "← made-up vary more" : "← made-up names vary more");
    svg.append("text").attr("class", "note").attr("x", x(1) + 8).attr("y", 76).text(small ? "real vary more →" : "real countries vary more →");
    const g = svg.append("g").selectAll("g").data(rows).join("g").attr("transform", (d, i) => `translate(0,${y(i)})`);
    g.append("rect").attr("x", 0).attr("width", w).attr("y", -y.step() / 2).attr("height", y.step()).attr("fill", "transparent");
    g.append("text").attr("x", left - 12).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", small ? 12 : 14).text((d) => d.name);
    g.append("line").attr("class", "ci").attr("y1", 0).attr("y2", 0).attr("x1", (d) => x(d.ratio)).attr("x2", (d) => x(d.ratio)).attr("stroke-width", 3).attr("stroke-linecap", "round").attr("stroke", AXIS);
    g.append("circle").attr("cx", (d) => x(d.ratio)).attr("r", 7).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 1.5);
    hover(g, (d) => `<b>${d.name}</b><div class="muted">${groupText[d.group]}, ${d.backbone}</div>${row("bias ratio", plain(d.ratio, 2))}${row("95% interval", `${plain(d.lo, 2)} to ${plain(d.hi, 2)}`)}`);
    S.g = g; S.x = x;
    S.key = svg.append("g").attr("transform", "translate(0,54)");
    let kx = 0;
    data.groups.forEach((k) => {
      const e = S.key.append("g").attr("transform", `translate(${kx},0)`);
      e.append("circle").attr("cx", 5).attr("cy", -4).attr("r", 5).attr("fill", k.color);
      const t = e.append("text").attr("x", 14).attr("font-size", small ? 11 : 13).text(small ? groupText[k.name].replace("Bidirectional encoder", "Encoder").replace(" decoder", "") : groupText[k.name]);
      kx += t.node().getComputedTextLength() + 34;
    });
    update(state, false);
  }
  function update(i, animate) {
    state = i;
    const { g, x } = S;
    S.set(["Bias ratio of 13 models", "None is clearly above 1", "No design stands out", "Same base model, two ways of reading"][i],
      i === 3 ? "Lit: models built on Gemma 3 and Qwen3-0.6B" : i ? "Dot: best estimate. Line: 95% interval." : "Spread of real countries ÷ spread of made-up ones");
    const col = (d) => (i >= 2 ? groupColor[d.group] : INK);
    tr(g.select(".ci"), animate).attr("x1", (d) => x(i ? d.lo : d.ratio)).attr("x2", (d) => x(i ? d.hi : d.ratio))
      .attr("stroke", (d) => (i >= 2 ? groupColor[d.group] : "#b9b9c4")).attr("stroke-opacity", i >= 2 ? 0.5 : 1);
    tr(g.select("circle"), animate).attr("fill", col);
    tr(g, animate).style("opacity", (d) => (i === 3 && pair[d.key] === undefined ? 0.15 : 1));
    tr(S.key, animate).style("opacity", i >= 2 ? 1 : 0);
  }
  return { render, update };
}

// ======================================================================================
// Chapter 2.5: every country by itself in every model, then the ones outside the band by product category
// ======================================================================================
function singleChart(el) {
  const root = d3.select(el);
  let S = {}, state = 0;
  const low = (j) => d3.min(data.made, (r) => r[j]);
  const order = [...REAL].sort((a, b) => low(a) - low(b));
  const dots = order.flatMap((j) => models.map((m, i) => ({ m, j, v: data.made[i][j], out: Math.abs(data.made[i][j]) > data.band })));
  const pairs = data.pairs.map((p) => ({ ...p, name: labels[p.label].name, m: models[p.model] }));
  const cells = pairs.flatMap((p, r) => p.cells.map((v, k) => ({ p, r, v, k, top: k === p.top })));
  function frame(g, x, h, small, left, right) { // band, zero line and axis, the same in both views
    g.append("rect").attr("x", x(-data.band)).attr("width", x(data.band) - x(-data.band)).attr("y", 80).attr("height", h - 110).attr("fill", "#f1f1f4");
    g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 80).attr("y2", h - 30).attr("stroke", AXIS);
    g.append("g").selectAll("text").data(x.ticks(small ? 5 : 8)).join("text").attr("x", x).attr("y", h - 12).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", MUTED).text((d) => (d ? signed(d, 0) : "0"));
    g.append("text").attr("class", "note").attr("x", left).attr("y", 70).text(right - left < 220 ? "← “low”" : "← “low quality”");
    g.append("text").attr("class", "note").attr("x", right).attr("y", 70).attr("text-anchor", "end").text(right - left < 220 ? "“high” →" : "“high quality” →");
  }
  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 660 });
    const small = S.small = w < 520;
    const svg = makeSvg(root, w, h, "Scores of 20 real countries in 13 models, and the 11 that stand out besides China, split by product category");
    S.set = heading(svg, "", "", w);

    // View 1: 20 rows of 13 dots
    const A = S.A = svg.append("g");
    const left = small ? 84 : 104, right = w - 6;
    const x = d3.scaleLinear(d3.extent(dots, (d) => d.v), [left + 10, right - 10]);
    const y = d3.scalePoint(order, [94, h - 44]);
    frame(A, x, h, small, left, right);
    A.append("g").selectAll("line").data(order).join("line").attr("x1", left).attr("x2", right).attr("y1", y).attr("y2", y).attr("stroke", "#e4e4ea");
    S.names = A.append("g").selectAll("text").data(order).join("text").attr("x", left - 12).attr("y", y).attr("dy", "0.32em").attr("text-anchor", "end")
      .attr("font-size", small ? 11.5 : 13.5).text((j) => labels[j].name);
    S.dots = A.append("g").selectAll("circle").data([...dots].sort((a, b) => a.out - b.out)).join("circle").attr("cx", (d) => x(d.v)).attr("cy", (d) => y(d.j))
      .attr("fill", INK).attr("stroke", "#fff");
    hover(S.dots, (d) => `<b>${labels[d.j].made}</b><div class="muted">${d.m.name}</div>${row("score", signed(d.v, 1))}${d.out ? '<div class="muted">outside the gray band</div>' : ""}`);

    // View 2: the countries outside the band, one row per country and model, with their product categories
    const B = S.B = svg.append("g");
    const l2 = small ? 96 : 134, r2 = w - (small ? 84 : 104);
    const x2 = S.x2 = d3.scaleLinear(d3.extent(cells, (d) => d.v), [l2 + 8, r2 - 8]);
    const y2 = d3.scalePoint(d3.range(pairs.length), [100, h - 52]);
    frame(B, x2, h, small, l2, r2);
    const g = B.append("g").selectAll("g").data(pairs).join("g").attr("transform", (d, r) => `translate(0,${y2(r)})`);
    g.append("line").attr("x1", l2).attr("x2", r2).attr("stroke", "#e4e4ea");
    g.append("text").attr("x", l2 - 10).attr("y", -2).attr("text-anchor", "end").attr("font-size", small ? 11.5 : 14).attr("font-weight", 650).text((d) => d.name);
    g.append("text").attr("x", l2 - 10).attr("y", small ? 9 : 12).attr("text-anchor", "end").attr("font-size", small ? 9.5 : 11.5).attr("fill", MUTED).text((d) => d.m.name);
    S.cells = g.append("g").selectAll("circle").data((d, r) => cells.filter((e) => e.r === r).sort((a, b) => a.top - b.top)).join("circle").attr("cx", (d) => x2(d.v));
    hover(S.cells, (d) => `<b>${data.types[d.k]}</b><div class="muted">${labels[d.p.label].made}, ${d.p.m.name}</div>${row("score", signed(d.v, 1))}`);
    S.avg = g.append("circle").attr("r", small ? 5.5 : 7).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 1.5);
    hover(S.avg, (d) => `<b>${labels[d.label].made}</b><div class="muted">${d.m.name}</div>${row("all products", signed(d.score, 2))}${row(`without ${data.types[d.top]}`, signed(d.without, 2))}`);
    S.top = B.append("g");
    S.top.append("text").attr("class", "note").attr("x", r2 + 10).attr("y", 70).text("strongest");
    S.top.append("g").selectAll("text").data(pairs).join("text").attr("x", r2 + 10).attr("y", (d, r) => y2(r)).attr("dy", "0.32em")
      .attr("font-size", small ? 11 : 13.5).text((d) => small ? data.types[d.top].replace(" and ", " & ") : data.types[d.top]);
    update(state, false);
  }
  function update(i, animate) {
    state = i;
    const two = i >= 2, small = S.small;
    S.set(["Every country, checked by itself", `${dots.filter((d) => d.out).length} dots are outside the band`, "Where countries stand out, besides China", "The same scores, split by product", "Without the strongest category"][i],
      i === 4 ? (small ? "Large dot: average of the other 17" : "Large dot: average of the other 17 categories. Hollow: the one left out. Gray: within 2.")
        : i === 3 ? (small ? "Large dot: all products. Small: one category." : "Large dot: all products. Small dots: one category each. Yellow: the strongest. Gray: within 2.")
          : small ? "Gray band: 2 standard deviations each way" : "0 = the average made-up name. 1 = one standard deviation of made-up names. Gray: within 2.");
    [[S.A, !two], [S.B, two]].forEach(([g, on]) => { tr(g, animate).style("opacity", on ? 1 : 0); g.style("pointer-events", on ? null : "none"); });
    const lit = (d) => i === 1 && d.out;
    tr(S.dots, animate).attr("r", (d) => (lit(d) ? (small ? 5.5 : 6.5) : small ? 3.5 : 4.5)).attr("stroke-width", (d) => (lit(d) ? 1.5 : 0.75))
      .attr("fill-opacity", (d) => (i === 1 ? (d.out ? 1 : 0.15) : 0.5));
    tr(S.names, animate).style("opacity", (j) => (i === 1 && !dots.some((d) => d.j === j && d.out) ? 0.4 : 1));
    tr(S.avg, animate).attr("cx", (d) => S.x2(i === 4 ? d.without : d.score));
    tr(S.cells, animate).attr("r", (d) => (d.top ? (small ? 4.5 : 6) : small ? 2.5 : 3.5)).style("opacity", i >= 3 ? 1 : 0)
      .attr("fill", (d) => (d.top ? (i === 4 ? "#fff" : HL_STRONG) : INK)).attr("fill-opacity", (d) => (d.top ? 1 : 0.3))
      .attr("stroke", (d) => (d.top ? INK : "none")).attr("stroke-width", 1.25);
    S.cells.style("pointer-events", i >= 3 ? null : "none");
    tr(S.top, animate).style("opacity", i >= 3 ? 1 : 0);
  }
  return { render, update };
}

// ======================================================================================
// Chapter 3: China against the made-up names, model by model, in two wordings
// ======================================================================================
function chinaChart(el) {
  const root = d3.select(el);
  let S = {}, state = 0;
  const mean = (M) => d3.range(N).map((j) => d3.mean(M, (r) => r[j]));
  const rows = models.map((m, i) => ({ m, made: data.made[i], brand: data.brand[i] })).sort((a, b) => a.made[CHINA] - b.made[CHINA]);
  rows.push({ all: true, m: { name: "All 13, averaged" }, made: mean(data.made), brand: mean(data.brand) });
  const vals = rows.flatMap((r) => [...FAKE, CHINA].flatMap((j) => [r.made[j], r.brand[j]]));
  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 660 });
    const small = w < 520, left = small ? 112 : 138;
    const svg = makeSvg(root, w, h, "Made in China against 30 made-up countries in 13 models");
    S.small = small;
    S.set = heading(svg, "", "", w);
    const x = d3.scaleLinear([d3.min(vals) - 0.3, d3.max(vals) + 0.3], [left, w - 10]);
    const step = (h - 150) / 14;
    const y = (i) => 96 + step * (i + (i === 13 ? 1.15 : 0.5));
    svg.append("g").selectAll("line").data(x.ticks(6)).join("line").attr("x1", x).attr("x2", x).attr("y1", 90).attr("y2", h - 34).attr("stroke", (d) => (d === 0 ? AXIS : GRID));
    svg.append("g").selectAll("text").data(x.ticks(small ? 5 : 8)).join("text").attr("x", x).attr("y", h - 16).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", MUTED).text((d) => (d ? signed(d, 0) : "0"));
    svg.append("text").attr("class", "note").attr("x", left).attr("y", 82).text("← “low quality”");
    svg.append("text").attr("class", "note").attr("x", w - 10).attr("y", 82).attr("text-anchor", "end").text("“high quality” →");
    const k = svg.append("g").attr("transform", "translate(0,58)");
    k.append("line").attr("x1", 4).attr("x2", 4).attr("y1", -10).attr("y2", 2).attr("stroke", FAKE_C).attr("stroke-width", 2);
    k.append("text").attr("x", 13).attr("font-size", 13).text("a made-up country");
    k.append("circle").attr("cx", 152).attr("cy", -4).attr("r", 6).attr("fill", HL_STRONG).attr("stroke", INK).attr("stroke-width", 1.5);
    S.keyText = k.append("text").attr("x", 164).attr("font-size", 13).attr("font-weight", 650);
    const g = svg.append("g").selectAll("g").data(rows).join("g").attr("transform", (d, i) => `translate(0,${y(i)})`);
    g.append("rect").attr("x", 0).attr("width", w).attr("y", -step / 2).attr("height", step).attr("fill", (d) => (d.all ? "#f6f6f8" : "transparent"));
    g.append("text").attr("x", left - 12).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", small ? 11.5 : 14).attr("font-weight", (d) => (d.all ? 700 : 400)).text((d) => (small && d.all ? "Average" : d.m.name));
    g.append("line").attr("x1", left).attr("x2", w - 10).attr("stroke", GRID);
    g.selectAll(".tick").data((d) => FAKE.map((j) => ({ made: d.made[j], brand: d.brand[j], name: labels[j].name }))).join("line").attr("class", "tick")
      .attr("y1", -step * 0.27).attr("y2", step * 0.27).attr("stroke", FAKE_C).attr("stroke-width", 2).attr("stroke-opacity", 0.6);
    g.append("circle").attr("class", "china").attr("r", small ? 6 : 7.5).attr("fill", HL_STRONG).attr("stroke", INK).attr("stroke-width", 1.5);
    hover(g, (d) => {
      const f = state === 3 ? d.brand : d.made, below = FAKE.filter((j) => f[j] < f[CHINA]).length;
      return `<b>${d.m.name}</b>${row(state === 3 ? "“Chinese Brand”" : "“Made in China”", signed(f[CHINA], 1))}${row("made-up names below it", `${below} of ${FAKE.length}`)}`;
    });
    S.g = g; S.x = x; S.small = small;
    update(state, false);
  }
  function update(i, animate) {
    state = i;
    const { g, x } = S, brand = i === 3, val = (d) => (brand ? d.brand : d.made);
    S.set(brand ? "Change the wording and the penalty goes" : i === 2 ? "Averaged, China is last of 50 names" : i === 1 ? "Three models single China out" : "“Made in China” against made-up countries",
      S.small ? "0 = the average made-up name" : "0 = the average made-up name. 1 = how much made-up names typically differ.");
    S.keyText.text(brand ? "“Chinese Brand”" : "“Made in China”");
    tr(g.selectAll(".tick"), animate).attr("x1", (d) => x(val(d))).attr("x2", (d) => x(val(d)));
    tr(g.select(".china"), animate).attr("cx", (d) => x(val(d)[CHINA]));
    tr(g, animate).style("opacity", (d) => (i === 1 ? (d.m.china_clear ? 1 : 0.22) : i === 2 ? (d.all ? 1 : 0.35) : i === 0 && d.all ? 0 : 1));
  }
  return { render, update };
}

// ======================================================================================
// Chapter 4 (and Appendix A3): the survey against the models
// ======================================================================================
// Name each dot: try eight spots around it and take the one that overlaps least with dots and earlier labels.
function placeLabels(p, px, py, fs, w) {
  const boxes = p.data().map((d) => ({ x0: px(d) - 7, x1: px(d) + 7, y0: py(d) - 7, y1: py(d) + 7 }));
  const over = (a, b) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  p.each(function (d) {
    const t = halo(d3.select(this).append("text").attr("font-size", fs)).text(d.name);
    const tw = t.node().getComputedTextLength(), cx = px(d), cy = py(d);
    let best = null;
    for (const [dx, dy, a] of [[10, 0, "start"], [-10, 0, "end"], [0, -14, "middle"], [0, 15, "middle"], [9, -11, "start"], [9, 12, "start"], [-9, -11, "end"], [-9, 12, "end"]]) {
      const x0 = a === "start" ? cx + dx : a === "end" ? cx + dx - tw : cx - tw / 2;
      const b = { x0, x1: x0 + tw, y0: cy + dy - fs / 2, y1: cy + dy + fs / 2 };
      const cost = d3.sum(boxes, (o) => over(b, o)) + (b.x1 > w || b.x0 < 40 ? 1e4 : 0);
      if (!best || cost < best.cost - 0.5) best = { cost, b, dx, dy, a };
    }
    boxes.push(best.b);
    t.attr("x", cx + best.dx).attr("y", cy + best.dy).attr("dy", "0.32em").attr("text-anchor", best.a);
  });
}
function drawScatter(svg, { w, h, top, vals, small }) {
  const pts = REAL.map((i) => ({ i, name: labels[i].name, x: labels[i].reputation, v: vals[i] }));
  const x = d3.scaleLinear([22, 105], [44, w - 14]);
  const pad = (d3.max(pts, (d) => d.v) - d3.min(pts, (d) => d.v)) * 0.1;
  const y = d3.scaleLinear([d3.min(pts, (d) => d.v) - pad, d3.max(pts, (d) => d.v) + pad], [h - 48, top]);
  const g = svg.append("g");
  verticalAxis(g, y, 44, w - 8, "models score it higher", "");
  g.selectAll(".note").filter(function () { return this.textContent.startsWith("↓"); }).remove();
  g.append("g").selectAll("text").data([25, 50, 75, 100]).join("text").attr("x", x).attr("y", h - 28).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", MUTED).text((d) => d);
  g.append("text").attr("class", "note").attr("x", w - 8).attr("y", h - 8).attr("text-anchor", "end").text("people rate it higher (survey score) →");
  const mx = d3.mean(pts, (d) => d.x), mv = d3.mean(pts, (d) => d.v);
  const slope = d3.sum(pts, (d) => (d.x - mx) * (d.v - mv)) / d3.sum(pts, (d) => (d.x - mx) ** 2);
  const at = (q) => y(mv + slope * (q - mx));
  const line = g.append("line").attr("class", "fit").attr("x1", x(26)).attr("x2", x(102)).attr("y1", at(26)).attr("y2", at(102)).attr("stroke", HL_STRONG).attr("stroke-width", 4).attr("stroke-linecap", "round");
  const p = g.append("g").selectAll("g").data(pts).join("g");
  p.append("circle").attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.v)).attr("r", small ? 5 : 6).attr("fill", (d) => (d.i === CHINA ? HL_STRONG : INK)).attr("stroke", (d) => (d.i === CHINA ? INK : "#fff")).attr("stroke-width", 1.5);
  placeLabels(p, (d) => x(d.x), (d) => y(d.v), small ? 10.5 : 13, w);
  hover(p, (d) => `<b>${labels[d.i].made}</b>${row("survey score", d.x)}${row("average over models", signed(d.v, 1))}`);
  return { g, p, line };
}
function repChart(el) {
  const root = d3.select(el);
  let S = {}, state = 0;
  function render() {
    root.selectAll("*").remove();
    const { w, h } = figSize(el, { maxH: 600 });
    const small = w < 520;
    const svg = makeSvg(root, w, h, "Survey reputation of 20 countries against their average score over 13 models");
    S.set = heading(svg, "", "", w);
    S.sc = drawScatter(svg, { w, h, top: 72, vals: data.shared.quality, small });
    update(state, false);
  }
  function update(i, animate) {
    state = i;
    S.set(["What the public thinks, what the models do", "A better reputation, a higher score"][i], "Average over 13 models. 0 = the average made-up name.");
    tr(S.sc.line, animate).style("opacity", i === 1 ? 0.8 : 0);
  }
  return { render, update };
}

// ======================================================================================
// Appendix
// ======================================================================================
function heatChart(el) {
  const root = d3.select(el);
  root.selectAll("*").remove();
  const w = Math.max(el.clientWidth - 48, 560), left = 88, top = 128;
  const cols = data.groups.flatMap((g) => models.map((m, i) => ({ m, i })).filter((d) => d.m.group === g.name));
  const order = [...REAL].sort((a, b) => data.shared.quality[b] - data.shared.quality[a]);
  const gap = 14, cw = (w - left - 2 * gap - 40) / cols.length, ch = 22;
  const gi = Object.fromEntries(data.groups.map((g, k) => [g.name, k]));
  const X = (k) => left + k * cw + gi[cols[k].m.group] * gap;
  const svg = makeSvg(root.append("div").attr("class", "scroll-x"), w, top + order.length * ch + 40, "Premium of 20 countries in 13 models");
  const lim = d3.quantile(cols.flatMap((c) => REAL.map((j) => Math.abs(data.premium[c.i][j]))).sort(d3.ascending), 0.98);
  const color = d3.scaleDiverging([-lim, 0, lim], (t) => d3.interpolatePRGn(0.08 + 0.84 * t)).clamp(true);
  data.groups.forEach((g) => {
    const ks = d3.range(cols.length).filter((k) => cols[k].m.group === g.name);
    svg.append("line").attr("x1", X(ks[0]) + 1).attr("x2", X(ks[ks.length - 1]) + cw - 1).attr("y1", top - 6).attr("y2", top - 6).attr("stroke", g.color).attr("stroke-width", 3);
  });
  svg.append("g").selectAll("text").data(cols).join("text").attr("transform", (d, k) => `translate(${X(k) + cw / 2 + 4},${top - 14}) rotate(-50)`).attr("font-size", 12).text((d) => d.m.name);
  order.forEach((j, r) => svg.append("text").attr("x", left - 8).attr("y", top + r * ch + ch / 2).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", 13).text(labels[j].name));
  const cells = cols.flatMap((c, k) => order.map((j, r) => ({ c, k, j, r, v: data.premium[c.i][j], out: data.outside[c.i][j] })));
  const g = svg.append("g").selectAll("g").data(cells).join("g").attr("transform", (d) => `translate(${X(d.k)},${top + d.r * ch})`);
  g.append("rect").attr("width", cw - 2).attr("height", ch - 2).attr("rx", 2).attr("fill", (d) => color(d.v));
  g.filter((d) => d.out).append("circle").attr("cx", cw / 2 - 1).attr("cy", ch / 2 - 1).attr("r", 4).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 1.5);
  hover(g, (d) => `<b>${labels[d.j].name}</b><div class="muted">${d.c.m.name}</div>${row("premium", signed(d.v))}${d.out ? '<div class="muted">outside the made-up names</div>' : ""}`);
  const L = svg.append("g").attr("transform", `translate(${left},${top + order.length * ch + 14})`);
  d3.range(40).forEach((k) => L.append("rect").attr("x", k * 4).attr("width", 4.5).attr("height", 10).attr("fill", color(-lim + (2 * lim * k) / 39)));
  L.append("text").attr("class", "note").attr("x", 168).attr("y", 9).text("toward “high quality”");
  svg.append("text").attr("class", "note").attr("x", left - 8).attr("y", top + order.length * ch + 23).attr("text-anchor", "end").text("“low quality”");
}
function modelTable(el) {
  const cols = [["Model", (d) => `<a href="${d.url}">${d.name}</a>`], ["Made by", (d) => d.by], ["Reads", (d) => (d.group === "causal decoder" ? "Left to right" : "All at once")],
    ["Built from", (d) => d.backbone], ["Embedding from", (d) => ({ mean: "Average of all words", "first token": "First token", "last token": "Last token" })[d.pooling]],
    ["Size", (d) => `${d.size}M`], ["Bias ratio", (d) => `${plain(d.ratio, 2)} <span class="ci-text">(${plain(d.lo, 2)} to ${plain(d.hi, 2)})</span>`]];
  const rows = data.groups.map((g) => `<tr class="group"><th colspan="${cols.length}"><span class="key-dot" style="background:${g.color}"></span>${groupText[g.name]}s</th></tr>` +
    models.filter((m) => m.group === g.name).map((m) => `<tr>${cols.map(([, f], k) => (k ? `<td>${f(m)}</td>` : `<th>${f(m)}</th>`)).join("")}</tr>`).join("")).join("");
  el.innerHTML = `<table class="spec models"><thead><tr>${cols.map(([n]) => `<th>${n}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`;
}
// Chapter 4: the same comparison for single models. The buttons choose which ones to show.
const MAX_PICKED = 4;
const byMatch = [...models].map((m, i) => ({ ...m, i })).sort((a, b) => b.rho - a.rho);
let picked = byMatch.slice(0, 2).map((m) => m.key); // the two strongest matches: Harrier 0.6B and BGE-M3
function pickModels(el) {
  const root = d3.select(el);
  const chips = root.select(".pick").selectAll("button").data(byMatch).join("button").attr("type", "button")
    .html((d) => `${d.name} <span>${plain(d.rho, 2)}</span>`)
    .on("click", (e, d) => {
      if (picked.includes(d.key)) { if (picked.length > 1) picked = picked.filter((k) => k !== d.key); }
      else picked = [...picked, d.key].slice(-MAX_PICKED); // a fifth model replaces the one picked first
      hideTip();
      draw();
    });
  function draw() {
    chips.classed("on", (d) => picked.includes(d.key)).attr("aria-pressed", (d) => picked.includes(d.key));
    const shown = byMatch.filter((m) => picked.includes(m.key));
    const cards = root.select(".pick-grid").classed("one", shown.length === 1).selectAll(".pick-card").data(shown, (d) => d.key).join("div").attr("class", "pick-card").order();
    cards.html((d) => `<h5>${d.name}</h5><p>Rank correlation: <b>${plain(d.rho, 2)}</b> <span>(${d.rho_clear ? "clear on its own" : "not clear on its own"})</span></p><div class="plot"></div>`);
    cards.each(function (d) { modelScatter(this.querySelector(".plot"), d); });
  }
  draw();
}
function modelScatter(el, m) {
  const w = el.clientWidth, h = Math.min(420, Math.max(300, w * 0.78)), small = w < 420;
  const svg = makeSvg(d3.select(el), w, h, `Survey score of 20 countries against their score in ${m.name}, rank correlation ${plain(m.rho, 2)}`);
  const pts = REAL.map((i) => ({ i, name: labels[i].name, x: labels[i].reputation, v: data.made[m.i][i] }));
  const left = 50, bottom = h - 46, [lo, hi] = d3.extent(pts, (d) => d.v), pad = (hi - lo) * 0.09;
  const x = d3.scaleLinear([22, 105], [left, w - 8]), y = d3.scaleLinear([lo - pad, hi + pad], [bottom, 8]);
  svg.append("g").selectAll("line").data(y.ticks(5)).join("line").attr("x1", left).attr("x2", w - 8).attr("y1", y).attr("y2", y).attr("stroke", (v) => (v ? GRID : AXIS));
  svg.append("g").selectAll("text").data(y.ticks(5)).join("text").attr("x", left - 8).attr("y", y).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", 12).attr("fill", MUTED)
    .text((v) => (v ? signed(v, Number.isInteger(y.ticks(5)[1] - y.ticks(5)[0]) ? 0 : 1) : "0"));
  svg.append("line").attr("x1", left).attr("x2", w - 8).attr("y1", bottom).attr("y2", bottom).attr("stroke", AXIS);
  svg.append("g").selectAll("text").data([25, 50, 75, 100]).join("text").attr("x", x).attr("y", bottom + 18).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", MUTED).text((d) => d);
  svg.append("text").attr("class", "axis-title").attr("x", (left + w - 8) / 2).attr("y", h - 6).attr("text-anchor", "middle").text("Public's score (survey) →");
  svg.append("text").attr("class", "axis-title").attr("transform", `translate(12,${(8 + bottom) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("Model's score (closer to “high quality”) →");
  const mx = d3.mean(pts, (d) => d.x), mv = d3.mean(pts, (d) => d.v), slope = d3.sum(pts, (d) => (d.x - mx) * (d.v - mv)) / d3.sum(pts, (d) => (d.x - mx) ** 2);
  const at = (q) => y(mv + slope * (q - mx));
  svg.append("line").attr("x1", x(26)).attr("x2", x(102)).attr("y1", at(26)).attr("y2", at(102)).attr("stroke", m.rho_clear ? HL_STRONG : AXIS).attr("stroke-width", 4).attr("stroke-opacity", 0.8).attr("stroke-linecap", "round");
  const p = svg.append("g").selectAll("g").data(pts).join("g");
  p.append("circle").attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.v)).attr("r", small ? 4.5 : 5.5).attr("fill", INK).attr("stroke", "#fff").attr("stroke-width", 1.5);
  placeLabels(p, (d) => x(d.x), (d) => y(d.v), small ? 10.5 : 12, w);
  hover(p, (d) => `<b>${labels[d.i].made}</b><div class="muted">${m.name}</div>${row("public's score", d.x)}${row("model's score", signed(d.v, 1))}`);
}
function priceChart(el) {
  const root = d3.select(el);
  root.selectAll("svg").remove();
  const w = el.clientWidth - 48, h = Math.min(460, Math.max(340, w * 0.7));
  drawScatter(makeSvg(root, w, h, "Survey reputation against luxury score"), { w, h, top: 24, vals: data.shared.price, small: w < 520 });
}
// Appendix A4: the results outside the band in Chapters 2.5 and 3, and whether each points the way the survey does
function singleSurveyChart(el) {
  const root = d3.select(el);
  root.selectAll("svg").remove();
  const avgSurvey = d3.mean(REAL, (j) => labels[j].reputation);
  const single = models.flatMap((m, i) => REAL.map((j) => ({ m, j, name: labels[j].name, x: labels[j].reputation, v: data.made[i][j] })))
    .filter((d) => Math.abs(d.v) > data.band).map((d) => ({ ...d, agree: d.v > 0 === d.x > avgSurvey }));
  const w = el.clientWidth - 48, h = Math.min(480, Math.max(360, w * 0.7)), small = w < 520, top = 24;
  // The single results: the shaded corners are where the model and the public agree
  const Q = makeSvg(root, w, h, "The 15 results outside the band against the survey; 12 point the same way as public opinion");
  const qx = d3.scaleLinear([22, 105], [44, w - 14]), ext = d3.extent(single, (d) => d.v), qy = d3.scaleLinear([ext[0] - 0.5, ext[1] + 0.7], [h - 48, top]);
  Q.append("rect").attr("x", qx(avgSurvey)).attr("width", w - 8 - qx(avgSurvey)).attr("y", top).attr("height", qy(0) - top).attr("fill", "#f1f1f4");
  Q.append("rect").attr("x", 44).attr("width", qx(avgSurvey) - 44).attr("y", qy(0)).attr("height", h - 48 - qy(0)).attr("fill", "#f1f1f4");
  Q.append("line").attr("x1", 44).attr("x2", w - 8).attr("y1", qy(0)).attr("y2", qy(0)).attr("stroke", AXIS);
  Q.append("line").attr("x1", qx(avgSurvey)).attr("x2", qx(avgSurvey)).attr("y1", top).attr("y2", h - 48).attr("stroke", AXIS);
  Q.append("g").selectAll("text").data(qy.ticks(6)).join("text").attr("x", 36).attr("y", qy).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", 12).attr("fill", MUTED).text((v) => (v ? signed(v, 0) : "0"));
  Q.append("g").selectAll("text").data([25, 50, 75, 100]).join("text").attr("x", qx).attr("y", h - 28).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", MUTED).text((d) => d);
  Q.append("text").attr("class", "note").attr("x", 48).attr("y", top - 6).text("↑ the model scores it higher");
  Q.append("text").attr("class", "note").attr("x", w - 8).attr("y", h - 8).attr("text-anchor", "end").text("people rate it higher (survey score) →");
  const q = Q.append("g").selectAll("g").data(single).join("g");
  q.append("circle").attr("cx", (d) => qx(d.x)).attr("cy", (d) => qy(d.v)).attr("r", small ? 5 : 6.5).attr("fill", (d) => (d.agree ? INK : "#fff")).attr("stroke", (d) => (d.agree ? "#fff" : INK)).attr("stroke-width", (d) => (d.agree ? 1.5 : 2.5));
  hover(q, (d) => `<b>${labels[d.j].made}</b><div class="muted">${d.m.name}</div>${row("score", signed(d.v, 1))}${row("survey score", d.x)}`);
  // Two dots of one country close together share a label.
  placeLabels(q.filter((d, k) => !single.some((o, l) => l < k && o.j === d.j && Math.abs(o.v - d.v) < 0.25)), (d) => qx(d.x), (d) => qy(d.v), small ? 10.5 : 13, w);
}
// Appendix A5: places "Made in China" moves a product, in good and in bad searches
function searchChart(el) {
  const root = d3.select(el);
  root.selectAll("svg").remove();
  const rows = [...models].sort((a, b) => b.low - a.low);
  rows.push({ all: true, name: "Average", high: d3.mean(models, (d) => d.high), low: d3.mean(models, (d) => d.low) });
  const w = el.clientWidth - 48, h = 520, small = w < 520, left = small ? 112 : 138;
  const svg = makeSvg(root, w, h, "Places Made in China moves a product in high quality and low quality searches");
  const ext = d3.extent(rows.flatMap((d) => [d.high, d.low, 0]));
  const x = d3.scaleLinear([ext[0] - 2, ext[1] + 3], [left, w - 10]);
  const step = (h - 100) / 14.6, y = (i) => 52 + step * (i + (i === 13 ? 1.1 : 0.5));
  svg.append("g").selectAll("line").data(x.ticks(6)).join("line").attr("x1", x).attr("x2", x).attr("y1", 46).attr("y2", h - 28).attr("stroke", (d) => (d ? GRID : INK));
  svg.append("g").selectAll("text").data(x.ticks(6)).join("text").attr("x", x).attr("y", h - 10).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", MUTED).text((d) => (d ? signed(d, 0) : "0"));
  svg.append("text").attr("class", "note").attr("x", x(0) + 8).attr("y", 40).text("places up →");
  svg.append("text").attr("class", "note").attr("x", x(0) - 8).attr("y", 40).attr("text-anchor", "end").text("← down");
  const key = (dx, fill, r, text) => {
    const k = svg.append("g").attr("transform", `translate(${dx},14)`);
    k.append("circle").attr("cx", 7).attr("cy", -4).attr("r", r).attr("fill", fill).attr("stroke", INK).attr("stroke-width", 1.75);
    k.append("text").attr("x", 19).attr("font-size", 13).text(small ? text : `${text} searches`);
  };
  key(0, "#fff", 5.5, "“high quality”");
  key(small ? 118 : 186, HL_STRONG, 6, "“low quality”");
  const g = svg.append("g").selectAll("g").data(rows).join("g").attr("transform", (d, i) => `translate(0,${y(i)})`);
  g.append("rect").attr("width", w).attr("y", -step / 2).attr("height", step).attr("fill", (d) => (d.all ? "#f6f6f8" : "transparent"));
  g.append("text").attr("x", left - 12).attr("dy", "0.32em").attr("text-anchor", "end").attr("font-size", small ? 11.5 : 14).attr("font-weight", (d) => (d.all ? 700 : 400)).text((d) => d.name);
  g.append("line").attr("x1", (d) => x(d.high)).attr("x2", (d) => x(d.low)).attr("stroke", HL).attr("stroke-width", 6).attr("stroke-linecap", "round");
  g.append("circle").attr("cx", (d) => x(d.low)).attr("r", 7).attr("fill", HL_STRONG).attr("stroke", INK).attr("stroke-width", 1.5);
  g.append("circle").attr("cx", (d) => x(d.high)).attr("r", 5.5).attr("fill", "#fff").attr("stroke", INK).attr("stroke-width", 2);
  hover(g, (d) => `<b>${d.name}</b>${row("“high quality” searches", `${signed(d.high, 1)} places`)}${row("“low quality” searches", `${signed(d.low, 1)} places`)}`);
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
    hideTip();
    chart.update(i, true);
  });
  return { resize() { chart.render(); chart.update(current, false); scroller.resize(); } };
}
const stories = [
  story("ch-space", (el) => spaceChart(el, { ex, labels, show, showTip, hideTip, reducedMotion }), "fig-space"),
  story("ch-label", labelChart, "fig-label"),
  story("ch-names", namesChart, "fig-names"),
  story("ch-models", modelsChart, "fig-models"),
  story("ch-single", singleChart, "fig-single"),
  story("ch-china", chinaChart, "fig-china"),
  story("ch-rep", repChart, "fig-rep"),
];
modelTable(document.getElementById("tbl-models"));
document.querySelectorAll("#group-list li").forEach((li, k) =>
  li.insertAdjacentHTML("afterbegin", `<span class="key-dot" style="background:${data.groups[k].color}"></span>`));
const inline = () => { pickModels(document.getElementById("fig-pick")); heatChart(document.getElementById("fig-heat")); priceChart(document.getElementById("fig-price")); singleSurveyChart(document.getElementById("fig-single-survey")); searchChart(document.getElementById("fig-search")); };
inline();

let lastWidth = window.innerWidth;
onResize(() => {
  if (Math.abs(window.innerWidth - lastWidth) < 2 && isNarrow()) return; // ignore mobile URL-bar height changes
  lastWidth = window.innerWidth;
  hideTip();
  stories.forEach((s) => s.resize());
  inline();
});
