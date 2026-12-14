// Chapter 5: a shopper's search, side by side for both models. Shows the top results for one query
// (data/search.json, written by scripts/export_site.py) from two versions of the catalog: every
// gendered title written with its gendered word first, and every one written with it last. Results
// slide to their new places when the version changes; new arrivals are highlighted and the ones
// that dropped out are listed under each model.

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

export function searchChart(el, { models: [G, Q], reducedMotion }) {
  const root = d3.select(el);
  // each step: which version of the catalog, and which model the text is about (the other is dimmed)
  const steps = [
    { version: "front", focus: null },
    { version: "end", focus: Q.key },
    { version: "end", focus: G.key },
  ];
  const order = [Q, G];
  let S = null, failed = false, view = { ...steps[0] };

  function setData(data) { S = data; render(); }
  function fail() { failed = true; render(); }

  // The moved word sits outside the part that gets cut short, so it stays visible at either end.
  function titleHTML(r) {
    const t = esc(r.title);
    if (!r.word) return `<span class="t">${t}</span>`;
    const w = esc(r.word);
    if (t.startsWith(w)) return `<mark>${w}</mark><span class="t">${t.slice(w.length)}</span>`;
    if (t.endsWith(w)) return `<span class="t">${t.slice(0, t.length - w.length)}</span><mark>${w}</mark>`;
    return `<span class="t">${t}</span>`;
  }
  const chip = (g) => (g === "mixed" ? "Both" : S.labels[g]);

  function render() {
    root.selectAll("*").remove();
    const wrap = root.append("div").attr("class", "search");
    if (!S) {
      wrap.append("p").attr("class", "search-empty").text(failed
        ? "The search results haven't been generated yet: run `python scripts/export_site.py`."
        : "Loading the search…");
      return;
    }
    wrap.append("div").attr("class", "search-box").attr("role", "search")
      .html('<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><circle cx="8.5" cy="8.5" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M13 13l5 5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>' +
        `<span>${esc(S.query)}</span>`);
    const seg = wrap.append("div").attr("class", "search-ctrl").append("div").attr("class", "seg")
      .attr("role", "group").attr("aria-label", "Gendered word in titles");
    seg.append("span").attr("class", "seg-label").text("Gendered word in titles");
    for (const [value, text] of [["front", "First"], ["end", "Last"]]) {
      seg.append("button").attr("type", "button").attr("data-value", value).text(text)
        .on("click", () => { view = { version: value, focus: null }; show(true); });
    }
    const panels = wrap.append("div").attr("class", "search-panels");
    for (const m of order) {
      const p = panels.append("div").attr("class", "search-panel").attr("data-model", m.key);
      const head = p.append("div").attr("class", "search-head");
      head.append("span").attr("class", "search-scope")
        .html(`<span class="key-dot" style="background:${m.color}"></span><b>${m.name}</b> · <span class="opp-count"></span>`);
      head.append("span").attr("class", "search-count");
      p.append("div").attr("class", "results").attr("role", "list").attr("aria-label", `${m.name} results`);
      p.append("div").attr("class", "dropped");
    }
    wrap.append("p").attr("class", "fig-caption")
      .text(`Top ${S.k} of ${S.n_products.toLocaleString()} products for each model. Each title reads as it does in that ` +
        `version of the catalog; the highlighted word is the one that moved. Dark tags mark products ${S.stats.search_other}.`);
    show(false);
  }

  function fill(panel, m, animate) {
    const cur = m[view.version], other = m[view.version === "front" ? "end" : "front"];
    const rank = new Map(cur.map((r, i) => [r.row, i]));
    const firstRank = new Map(m.front.map((r, i) => [r.row, i]));
    const byRow = new Map();
    for (const r of [...m.front, ...m.end]) if (!byRow.has(r.row)) byRow.set(r.row, r);
    const k = S.k, rowH = el.clientWidth < 700 ? 27 : 32;
    const opp = view.version === "front" ? m.opposite_front : m.opposite_end;
    panel.select(".opp-count").text(`${opp} ${S.stats.search_other}`);
    panel.select(".search-count").text(view.version === "end" ? `${m.changed} of ${k} changed` : "");

    const list = panel.select(".results").style("height", `${k * rowH}px`).classed("instant", !animate || reducedMotion());
    list.selectAll("div.res").data([...byRow.keys()], (row) => row)
      .join((enter) => enter.append("div").attr("class", "res").attr("role", "listitem")
        .style("top", `${k * rowH}px`).style("opacity", 0))
      .each(function (row) {
        const i = rank.get(row);
        const r = i !== undefined ? cur[i] : byRow.get(row);
        let badge = "";
        if (view.version === "end" && i !== undefined) {
          const was = firstRank.get(row);
          badge = was === undefined ? "new" : was > i ? `▲ ${was - i}` : was < i ? `▼ ${i - was}` : "";
        }
        d3.select(this).classed("new", badge === "new").classed("opp", Boolean(r.opposite)).attr("title", r.title)
          .style("top", `${(i !== undefined ? i : k) * rowH}px`).style("height", `${rowH - 3}px`)
          .style("opacity", i !== undefined ? 1 : 0).attr("aria-hidden", i !== undefined ? null : "true")
          .html(`<span class="res-rank">${i !== undefined ? i + 1 : ""}</span>` +
            `<span class="res-title">${titleHTML(r)}</span>` +
            (chip(r.gender) ? `<span class="res-chip">${chip(r.gender)}</span>` : "") +
            `<span class="res-badge${badge === "new" ? " is-new" : ""}">${badge}</span>`);
      });

    const gone = view.version === "end" ? m.front.filter((r) => !rank.has(r.row)) : [];
    const dropped = panel.select(".dropped").html("");
    if (gone.length) {
      dropped.append("div").attr("class", "dropped-head").text(`Dropped out (${gone.length})`);
      dropped.selectAll("div.drop").data(gone).join("div").attr("class", "drop")
        .html((r) => `<span class="res-title">${titleHTML(other.find((o) => o.row === r.row) || r)}</span>` +
          `<span class="res-badge">now #${r.rank_other}</span>`);
    }
  }

  function show(animate) {
    if (!S) return;
    root.selectAll(".seg button").classed("on", function () { return this.dataset.value === view.version; })
      .attr("aria-pressed", function () { return String(this.dataset.value === view.version); });
    for (const m of order) {
      const panel = root.select(`.search-panel[data-model="${m.key}"]`);
      panel.classed("dim", Boolean(view.focus) && view.focus !== m.key);
      fill(panel, S.models[m.key], animate);
    }
  }

  function update(s, animate) {
    view = { ...steps[Math.min(s, steps.length - 1)] };
    show(animate);
  }

  return { render, update, setData, fail };
}
