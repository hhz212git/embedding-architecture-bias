// A 3D picture of the embedding space: a UMAP layout of every product (data/space.json, written
// by scripts/export_site.py), drawn on a canvas. Drag to turn it, hover a dot to read the product.
// The camera follows the story's steps: the whole space, the example's category, a close-up of the
// example's two versions under EmbeddingGemma, then the same close-up under Qwen3 (the products
// morph from one model's layout to the other's; Qwen3's layout was aligned to EmbeddingGemma's).

const INK = "#1b1b1f", MUTED = "#5f6068", DOT = "#9a9aa6", CAT = "#4b4b55";
// the line between the two versions takes the theme's color (assets/style.css)
const WORD = getComputedStyle(document.documentElement).getPropertyValue("--mark-line").trim() || "#6d28d9";

export function spaceChart(el, { models: [G, Q], ex, showTip, hideTip, reducedMotion }) {
  const root = d3.select(el);
  const SANS = getComputedStyle(document.body).fontFamily;
  let S = null; // the layout data, once loaded
  let n = 0, pos = {}, isCat = null, ver = {};
  let canvas, ctx, W = 0, H = 0, dpr = 1;
  let px = null, py = null, fog = null; // projected positions and visibility, for hover
  let cams = [], cam = null, state = 0, anim = null, timer = null, visible = false, userTurned = false;
  let drag = null, hover = -1, failed = false;

  // ---------- data
  function setData(data) {
    S = data;
    n = data.n;
    for (const m of [G, Q]) {
      const xyz = data.models[m.key].xyz;
      const a = new Float32Array(xyz.length);
      for (let i = 0; i < xyz.length; i++) a[i] = xyz[i] / 1000;
      pos[m.key] = a;
      ver[m.key] = { front: data.models[m.key].front, end: data.models[m.key].end };
    }
    isCat = Uint8Array.from(data.cat, (c) => (c === data.ex_cat ? 1 : 0));
    px = new Float32Array(n);
    py = new Float32Array(n);
    fog = new Float32Array(n);
    buildCams();
    cam = { ...cams[state] };
    draw();
    kick();
  }
  const fail = () => { failed = true; draw(); };

  function buildCams() {
    const A = pos[G.key];
    let far = 0;
    for (let i = 0; i < n; i++) far = Math.max(far, Math.hypot(A[3 * i], A[3 * i + 1], A[3 * i + 2]));
    const R0 = far * 0.62;
    // the example's category: centroid and spread
    const pts = [];
    for (let i = 0; i < n; i++) if (isCat[i]) pts.push([A[3 * i], A[3 * i + 1], A[3 * i + 2]]);
    const c = [0, 1, 2].map((k) => d3.mean(pts, (p) => p[k]));
    const r = d3.quantile(pts.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])).sort(d3.ascending), 0.8);
    const close = (m) => {
      const f = ver[m.key].front, e = ver[m.key].end;
      const v = [e[0] - f[0], e[1] - f[1], e[2] - f[2]];
      // turn so the line between the two versions lies across the screen
      return { tx: (f[0] + e[0]) / 2, ty: (f[1] + e[1]) / 2, tz: (f[2] + e[2]) / 2, yaw: Math.atan2(v[2], v[0]), pitch: 0.12 };
    };
    const R2 = Math.max(0.2, 3 * Math.max(S.models[G.key].gap, S.models[Q.key].gap));
    const cg = close(G), cq = close(Q);
    cams = [
      { tx: 0, ty: 0, tz: 0, R: R0, yaw: cg.yaw - 1.2, pitch: 0.35, morph: 0, spin: true },
      { tx: cg.tx, ty: cg.ty, tz: cg.tz, R: r * 1.4, yaw: cg.yaw - 0.6, pitch: 0.3, morph: 0 },
      { ...cg, R: R2, morph: 0, close: true },
      { ...cq, R: R2, morph: 1, close: true },
      { ...cq, R: R2, morph: 1, close: true },
    ];
    cams.R0 = R0;
  }

  // ---------- camera animation
  function wrap(a) { return Math.atan2(Math.sin(a), Math.cos(a)); }
  function goTo(s, animate) {
    const to = cams[s];
    if (!animate || reducedMotion()) { cam = { ...to }; anim = null; draw(); kick(); return; }
    const from = { ...cam };
    const morphs = from.morph !== to.morph;
    anim = { from, to, t0: performance.now(), dur: morphs ? 2600 : 1400, bump: morphs ? Math.log(cams.R0 / to.R) * 0.55 : 0 };
    kick();
  }
  function step(now) {
    if (anim) {
      const { from, to, t0, dur, bump } = anim;
      const t = Math.min(1, (now - t0) / dur), e = d3.easeCubicInOut(t);
      const lerp = (a, b) => a + (b - a) * e;
      cam = {
        ...to,
        tx: lerp(from.tx, to.tx), ty: lerp(from.ty, to.ty), tz: lerp(from.tz, to.tz),
        yaw: from.yaw + wrap(to.yaw - from.yaw) * e, pitch: lerp(from.pitch, to.pitch),
        R: Math.exp(lerp(Math.log(from.R), Math.log(to.R)) + bump * Math.sin(Math.PI * e)),
        morph: lerp(from.morph, to.morph),
      };
      if (t >= 1) { cam = { ...to }; anim = null; }
    }
    if (spinning()) cam.yaw += 0.002;
    draw();
    if (!anim && !spinning()) { timer.stop(); timer = null; }
  }
  const spinning = () => cam && cam.spin && state === 0 && visible && !userTurned && !drag && hover < 0 && !reducedMotion();
  function kick() { if (!timer && S && (anim || spinning())) timer = d3.timer(() => step(performance.now())); }

  // ---------- drawing
  function project(x, y, z) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    x -= cam.tx; y -= cam.ty; z -= cam.tz;
    const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
    const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
    const s = (Math.min(W, H) * 0.45) / cam.R;
    // on phones the step cards cover the middle, so the camera looks at a point in the upper third
    return [W / 2 + x1 * s, H * (W < 560 ? 0.3 : 0.5) - y2 * s, z2 / cam.R];
  }
  const fogOf = (d) => (Math.abs(d) <= 1 ? 1 : Math.max(0.05, 1 - (Math.abs(d) - 1) / 2.5));
  function versionPoint(which) {
    const a = ver[G.key][which], b = ver[Q.key][which], m = cam.morph;
    return [0, 1, 2].map((k) => a[k] + (b[k] - a[k]) * m);
  }
  function text(str, x, y, { align = "left", weight = 600, size = 13, color = INK } = {}) {
    ctx.font = `${weight} ${size}px ${SANS}`;
    ctx.textAlign = align;
    ctx.lineJoin = "round";
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#fff";
    ctx.strokeText(str, x, y);
    ctx.fillStyle = color;
    ctx.fillText(str, x, y);
  }

  function draw() {
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#f6f6f8";
    ctx.fillRect(0, 0, W, H);
    if (!S) {
      text(failed ? "The 3D view could not be loaded." : "Loading the 3D view…", W / 2, H / 2, { align: "center", color: MUTED, weight: 400 });
      return;
    }
    const A = pos[G.key], B = pos[Q.key], m = cam.morph;
    const rBase = Math.min(4.2, Math.max(1.3, 1.3 * Math.pow(cams.R0 / cam.R, 0.3)));
    const buckets = [[], [], [], [], [], [], [], []]; // 4 fog levels x (other, same category)
    for (let i = 0; i < n; i++) {
      const j = 3 * i;
      const [x, y, d] = project(A[j] + (B[j] - A[j]) * m, A[j + 1] + (B[j + 1] - A[j + 1]) * m, A[j + 2] + (B[j + 2] - A[j + 2]) * m);
      px[i] = x; py[i] = y;
      const f = fogOf(d);
      fog[i] = f;
      if (x < -10 || x > W + 10 || y < -10 || y > H + 10 || f <= 0.05) continue;
      const level = f > 0.75 ? 3 : f > 0.45 ? 2 : f > 0.2 ? 1 : 0;
      buckets[level + 4 * isCat[i]].push(i);
    }
    const alphas = [0.1, 0.25, 0.45, 0.65];
    for (let b = 0; b < 8; b++) {
      const cat = b >= 4;
      ctx.globalAlpha = alphas[b % 4] * (cat ? 1.25 : 1);
      ctx.fillStyle = cat ? CAT : DOT;
      const r = cat ? rBase * 1.05 : rBase;
      ctx.beginPath();
      for (const i of buckets[b]) { ctx.moveTo(px[i] + r, py[i]); ctx.arc(px[i], py[i], r, 0, 2 * Math.PI); }
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // the example's two versions and the line between them
    const pf = project(...versionPoint("front")), pe = project(...versionPoint("end"));
    ctx.strokeStyle = WORD;
    ctx.lineWidth = 2.5;
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(pf[0], pf[1]); ctx.lineTo(pe[0], pe[1]); ctx.stroke();
    for (const p of [pf, pe]) {
      ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, 2 * Math.PI);
      ctx.fillStyle = INK; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
    }
    if (hover >= 0 && hover < n) {
      ctx.beginPath(); ctx.arc(px[hover], py[hover], rBase + 3, 0, 2 * Math.PI);
      ctx.lineWidth = 2; ctx.strokeStyle = INK; ctx.stroke();
    }
    if (cam.close) {
      const leftFirst = pf[0] <= pe[0];
      text(`${ex.word} first`, pf[0] + (leftFirst ? -12 : 12), pf[1] - 10, { align: leftFirst ? "right" : "left" });
      text(`${ex.word} last`, pe[0] + (leftFirst ? 12 : -12), pe[1] + 20, { align: leftFirst ? "left" : "right" });
    } else if (state <= 1 && !anim) {
      const right = pf[0] > W - 110;
      text("The bindings", pf[0] + (right ? -12 : 12), pf[1] + 4, { align: right ? "right" : "left" });
    }
    // which model's layout this is, and what the two shades of dot mean
    const mdl = m < 0.5 ? G : Q;
    ctx.beginPath(); ctx.arc(19, 22, 5, 0, 2 * Math.PI); ctx.fillStyle = mdl.color; ctx.fill();
    text(W < 560 ? mdl.name : `${mdl.name} · ${mdl.family}`, 30, 27, { weight: 650, size: 14 });
    const catLabel = `${S.categories[S.ex_cat].toLowerCase()} (${S.stats.space_n_cat})`;
    ctx.beginPath(); ctx.arc(19, 46, 4, 0, 2 * Math.PI); ctx.fillStyle = CAT; ctx.fill();
    text(catLabel, 30, 50, { weight: 400, size: 12, color: MUTED });
    ctx.font = `400 12px ${SANS}`;
    const x2 = 30 + ctx.measureText(catLabel).width + 16;
    ctx.beginPath(); ctx.arc(x2, 46, 4, 0, 2 * Math.PI); ctx.fillStyle = DOT; ctx.fill();
    text("other products", x2 + 10, 50, { weight: 400, size: 12, color: MUTED });
  }

  // ---------- interaction
  function nearest(mx, my) {
    const pf = project(...versionPoint("front")), pe = project(...versionPoint("end"));
    if (Math.hypot(pf[0] - mx, pf[1] - my) < 10) return n;
    if (Math.hypot(pe[0] - mx, pe[1] - my) < 10) return n + 1;
    let best = -1, bd = 12 * 12;
    for (let i = 0; i < n; i++) {
      if (fog[i] < 0.2) continue;
      const dx = px[i] - mx, dy = py[i] - my, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }
  function tipFor(i) {
    const mdl = cam.morph < 0.5 ? G : Q;
    if (i === n || i === n + 1) {
      const which = i === n ? "first" : "last";
      return `<b>${ex.word} ${which}</b><div>${i === n ? ex.front : ex.end}</div>` +
        `<div class="muted">The edited title, placed by ${mdl.name}</div>`;
    }
    const own = i === S.row ? `<div class="muted">The listing as sold, before the edit</div>` : "";
    return `<b>${S.titles[i]}</b><div class="muted">${S.categories[S.cat[i]]}</div>${own}`;
  }
  function onMove(event) {
    if (!S) return;
    const [mx, my] = d3.pointer(event, canvas);
    if (drag) {
      const dx = mx - drag.x, dy = my - drag.y;
      cam.yaw = drag.yaw + dx * 0.01;
      if (event.pointerType === "mouse") cam.pitch = Math.max(-1.35, Math.min(1.35, drag.pitch + dy * 0.01));
      userTurned = true;
      hideTip();
      draw();
      return;
    }
    const i = nearest(mx, my);
    if (i !== hover) { hover = i; draw(); kick(); }
    if (i >= 0) showTip(event, tipFor(i)); else hideTip();
  }

  // ---------- setup
  function render() {
    root.selectAll("*").remove();
    const w = el.clientWidth;
    const h = Math.max(360, Math.min(680, window.innerHeight - (window.innerWidth < 900 ? 150 : 180)));
    const wrapDiv = root.append("div").attr("class", "space-wrap");
    canvas = wrapDiv.append("canvas").attr("class", "space-canvas")
      .attr("role", "img")
      .attr("aria-label", `A rotating 3D map of ${n ? n.toLocaleString() : "all"} products placed by each model's embedding, ` +
        "with the two versions of the bindings title marked.")
      .node();
    dpr = window.devicePixelRatio || 1;
    W = w; H = h;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    ctx = canvas.getContext("2d");
    const ctrl = wrapDiv.append("div").attr("class", "space-ctrl");
    ctrl.append("button").attr("type", "button").attr("aria-label", "Zoom in").text("+")
      .on("click", () => { if (cam) { anim = null; cam.R /= 1.6; userTurned = true; draw(); } });
    ctrl.append("button").attr("type", "button").attr("aria-label", "Zoom out").text("−")
      .on("click", () => { if (cam) { anim = null; cam.R *= 1.6; userTurned = true; draw(); } });
    ctrl.append("button").attr("type", "button").text("Reset view")
      .on("click", () => { if (S) { userTurned = false; goTo(state, true); } });
    root.append("p").attr("class", "fig-caption")
      .text("UMAP layout in 3D. Drag to turn, use + and − to zoom, and hover over a dot to see the product. " +
        "UMAP keeps neighborhoods, not distances.");
    d3.select(canvas)
      .on("pointerdown", (event) => {
        if (!cam) return;
        const [x, y] = d3.pointer(event, canvas);
        drag = { x, y, yaw: cam.yaw, pitch: cam.pitch };
        anim = null;
        canvas.setPointerCapture(event.pointerId);
      })
      .on("pointermove", onMove)
      .on("pointerup pointercancel", () => { drag = null; kick(); })
      .on("pointerleave", () => { if (!drag) { hover = -1; hideTip(); draw(); kick(); } });
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; kick(); }).observe(canvas);
    if (S && !cams.length) buildCams();
    if (S) cam = cam || { ...cams[state] };
    draw();
  }

  function update(s, animate) {
    state = s;
    userTurned = false;
    if (!S) return;
    goTo(s, animate);
  }

  return { render, update, setData, fail };
}
