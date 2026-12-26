// Chapter 1's 3D view: the example title, the other products of its kind, and the searches, all in one
// embedding space. Left to right is the quality score itself (scripts/export_country_site.py, three_d), so
// moving toward the good searches is exactly what raises the score. Up-down and depth are the two directions
// along which the products differ most. Drag to turn it; hover a dot to read it.

const INK = "#1b1b1f", MUTED = "#5f6068", DOT = "#85858f";

export function spaceChart(el, { ex, labels, show, showTip, hideTip, reducedMotion }) {
  const S = ex.space;
  const root = d3.select(el), SANS = getComputedStyle(document.body).fontFamily;
  const at = (name) => S.versions[1 + labels.findIndex((d) => d.name === name)];
  const plain = S.versions[0], italy = at("Italy"), china = at("China");
  const mean = (good) => [0, 1, 2].map((k) => d3.mean(S.searches.filter((_, i) => S.queries[i].good === good), (p) => p[k]));
  const good = mean(true), bad = mean(false);
  // The point on the line between the two averages that has the same score as p.
  const onLine = (p) => { const t = (p[0] - bad[0]) / (good[0] - bad[0]); return [0, 1, 2].map((k) => bad[k] + (good[k] - bad[k]) * t); };
  const mid = [0, 1, 2].map((k) => (italy[k] + china[k] + plain[k] + onLine(plain)[k]) / 4);
  const cams = [
    { t: [plain[0] * 0.6, 0.04, -0.02], R: 0.4, yaw: 0.95, pitch: 0.3, search: 0, line: 0, moved: 0, spin: true },
    { t: [0, 0.08, -0.05], R: 0.46, yaw: 0.42, pitch: 0.26, search: 1, line: 0, moved: 0 },
    { t: [0, 0.08, -0.05], R: 0.46, yaw: 0, pitch: 0.16, search: 1, line: 1, moved: 0 },
    { t: mid, R: 0.088, yaw: 0, pitch: 0.1, search: 1, line: 1, moved: 1 },
  ];
  const nums = ["R", "yaw", "pitch", "search", "line", "moved"];
  let cam = copy(cams[0]), state = 0, anim = null, timer = null, visible = false, turned = false, drag = null, hover = null;
  let canvas, ctx, W = 0, H = 0, dpr = 1, spots = [];
  function copy(c) { return { ...c, t: [...c.t] }; }
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

  function goTo(s, animate) {
    if (!animate || reducedMotion()) { cam = copy(cams[s]); anim = null; draw(); kick(); return; }
    const from = copy(cam), to = copy(cams[s]);
    to.yaw = from.yaw + wrap(to.yaw - from.yaw);
    anim = { from, to, s, t0: performance.now() };
    kick();
  }
  const spinning = () => cam.spin && !anim && visible && !turned && !drag && !hover && !reducedMotion();
  function tick(now) {
    if (anim) {
      const { from, to, s, t0 } = anim, t = Math.min(1, (now - t0) / 1500), e = d3.easeCubicInOut(t);
      nums.forEach((k) => { cam[k] = k === "R" ? Math.exp(Math.log(from.R) + (Math.log(to.R) - Math.log(from.R)) * e) : from[k] + (to[k] - from[k]) * e; });
      cam.t = from.t.map((v, k) => v + (to.t[k] - v) * e);
      cam.spin = false;
      if (t >= 1) { cam = copy(cams[s]); anim = null; }
    }
    if (spinning()) cam.yaw += 0.002;
    draw();
    if (!anim && !spinning()) { timer.stop(); timer = null; }
  }
  function kick() { if (!timer && ctx && (anim || spinning())) timer = d3.timer(() => tick(performance.now())); }

  // ---------- drawing
  const small = () => W < 560;
  function project([x, y, z]) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    x -= cam.t[0]; y -= cam.t[1]; z -= cam.t[2];
    const x1 = x * cy + z * sy, z1 = -x * sy + z * cy, y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
    const s = (Math.min(W, H * 1.25) * 0.45) / cam.R;
    return [W / 2 + x1 * s, H * (small() ? 0.36 : 0.52) - y2 * s, z2 / cam.R];
  }
  function text(str, x, y, { align = "left", weight = 600, size = 13, color = INK, alpha = 1 } = {}) {
    if (alpha < 0.02) return;
    ctx.globalAlpha = alpha;
    ctx.font = `${weight} ${size}px ${SANS}`;
    ctx.textAlign = align; ctx.lineJoin = "round"; ctx.lineWidth = 4; ctx.strokeStyle = "#f6f6f8";
    ctx.strokeText(str, x, y);
    ctx.fillStyle = color;
    ctx.fillText(str, x, y);
    ctx.globalAlpha = 1;
  }
  function dot(p, r, fill, stroke, lw = 2, alpha = 1) {
    if (alpha < 0.02) return;
    ctx.globalAlpha = alpha;
    ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 2 * Math.PI);
    ctx.fillStyle = fill; ctx.fill();
    if (stroke) { ctx.lineWidth = lw; ctx.strokeStyle = stroke; ctx.stroke(); }
    ctx.globalAlpha = 1;
  }
  function seg(a, b, color, lw, alpha = 1, dash = []) {
    if (alpha < 0.02) return;
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = "round"; ctx.setLineDash(dash);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
  }
  function arrow(a, b, color, alpha) {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L;
    const s = [a[0] + ux * 9, a[1] + uy * 9], e = [b[0] - ux * 11, b[1] - uy * 11];
    seg(s, e, color, 2.5, alpha);
    [0.5, -0.5].forEach((t) => seg(e, [e[0] - 9 * Math.cos(Math.atan2(uy, ux) + t), e[1] - 9 * Math.sin(Math.atan2(uy, ux) + t)], color, 2.5, alpha));
  }

  function draw() {
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#f6f6f8"; ctx.fillRect(0, 0, W, H);
    spots = [];
    const { search, line, moved } = cam;

    // the other products, far ones first and paler
    S.products.map((p, i) => ({ q: project(p), i })).sort((a, b) => b.q[2] - a.q[2]).forEach(({ q, i }) => {
      if (q[0] < -8 || q[0] > W + 8 || q[1] < -8 || q[1] > H + 8) return;
      const near = Math.max(0, Math.min(1, 0.5 - q[2] / 2.6));
      dot(q, 2.6 + 1.6 * near, DOT, null, 0, (0.22 + 0.5 * near) * (1 - 0.45 * moved));
      spots.push({ q, r: 9, html: `<b>${S.titles[i]}</b><div class="muted">another product in the same store</div>` });
    });

    // the line between the average bad and the average good search
    const G = project(good), B = project(bad);
    seg(B, G, INK, 1.5, line * 0.8);

    // searches
    S.searches.forEach((p, i) => {
      const q = project(p), g = S.queries[i].good;
      dot(q, 6, g ? INK : "#fff", INK, 2, search);
      if (search > 0.5) spots.push({ q, r: 12, html: `<b>“${S.queries[i].text}”</b><div class="muted">a ${g ? "good" : "bad"} search</div>` });
    });
    const edge = (isGood, f) => f(S.searches.filter((_, i) => S.queries[i].good === isGood), (p) => project(p)[1]);
    const lab = (isGood) => {
      const c = isGood ? G : B, alpha = search * (1 - moved) ** 4;
      if (small()) { // no room above: the title's own label is there
        text(isGood ? "Good searches" : "Bad searches", Math.max(56, Math.min(W - 58, c[0])), edge(isGood, d3.max) + 24, { align: "center", weight: 700, alpha });
        return;
      }
      text(isGood ? "Good searches" : "Bad searches", Math.max(56, Math.min(W - 58, c[0])), edge(isGood, d3.min) - 32, { align: "center", weight: 700, size: 14.5, alpha });
      text(isGood ? `“high quality ${ex.noun}”…` : `“low quality ${ex.noun}”…`, Math.max(96, Math.min(W - 96, c[0])), edge(isGood, d3.min) - 15, { align: "center", weight: 400, size: 12.5, color: MUTED, alpha });
    };
    lab(false); lab(true);

    // the title, dropped onto the line; then its two labeled versions
    const P = project(plain), F = project(onLine(plain));
    const label = moved > 0.5;
    [[italy, "Made in Italy", INK], [china, "Made in China", INK]].forEach(([p, name, color]) => {
      const q = project(p), f = project(onLine(p));
      seg(q, f, MUTED, 1.5, moved * 0.8, [3, 4]);
      dot(f, 4, color, INK, 1.5, moved);
      arrow(P, q, INK, moved);
      dot(q, 8, color, "#fff", 1.5, moved);
      const left = q[0] < P[0];
      text(name, q[0] + (left ? -14 : 14), q[1] + 4, { align: left ? "right" : "left", weight: 700, alpha: moved });
      if (label) spots.push({ q, r: 14, html: `<b>${ex.title} - ${name}</b>` });
    });
    seg(P, F, MUTED, 1.5, line, [3, 4]);
    dot(F, 4, "#fff", INK, 1.5, line);
    dot(P, 8, "#fff", INK, 3);
    text(moved > 0.5 ? "No label" : "Our headphones", P[0], P[1] - 16, { align: "center", weight: 700 });
    spots.push({ q: P, r: 14, html: `<b>${ex.title}</b><div class="muted">no label</div>` });

    // what left and right mean, once the line is level
    const flat = Math.max(0, 1 - Math.abs(wrap(cam.yaw)) * 4) * line;
    text("← lower quality score", 14, H - 16, { weight: 400, size: 12.5, color: MUTED, alpha: flat });
    text("higher quality score →", W - 14, H - 16, { align: "right", weight: 400, size: 12.5, color: MUTED, alpha: flat });

    text(small() ? show.name : `The embedding space of ${show.name}`, 14, 26, { weight: 650, size: 14 });
    dot([19, 44], 4, DOT); text(`${S.products.length} other ${ex.noun} from the same store`, 30, 48, { weight: 400, size: 12, color: MUTED });
    if (hover) dot(hover.q, hover.r === 9 ? 7 : hover.r - 2, "rgba(0,0,0,0)", INK, 2);
  }

  // ---------- interaction
  function onMove(event) {
    const [mx, my] = d3.pointer(event, canvas);
    if (drag) {
      cam.yaw = drag.yaw + (mx - drag.x) * 0.01;
      if (event.pointerType === "mouse") cam.pitch = Math.max(-1.35, Math.min(1.35, drag.pitch + (my - drag.y) * 0.01));
      turned = true; hover = null; hideTip(); draw();
      return;
    }
    let best = null, bd = Infinity;
    spots.forEach((s) => { const d = Math.hypot(s.q[0] - mx, s.q[1] - my) / s.r; if (d < 1.2 && d <= bd) { bd = d; best = s; } });
    hover = best;
    draw(); kick();
    if (best) showTip(event, best.html); else hideTip();
  }

  function render() {
    root.selectAll("*").remove();
    W = el.clientWidth;
    H = window.innerWidth < 900 ? Math.max(340, window.innerHeight * 0.54) : Math.max(380, Math.min(640, window.innerHeight - 190));
    const box = root.append("div").attr("class", "space-wrap");
    canvas = box.append("canvas").attr("class", "space-canvas").attr("role", "img")
      .attr("aria-label", `A 3D view of one title among ${S.products.length} other products. Good searches lie to the right and bad ones to the left. ` +
        "Two labels, Made in Italy and Made in China, are shown as examples of how a label moves the title.").node();
    dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    ctx = canvas.getContext("2d");
    const ctrl = box.append("div").attr("class", "space-ctrl");
    const zoom = (k) => () => { anim = null; cam.R *= k; turned = true; draw(); };
    ctrl.append("button").attr("type", "button").attr("aria-label", "Zoom in").text("+").on("click", zoom(1 / 1.5));
    ctrl.append("button").attr("type", "button").attr("aria-label", "Zoom out").text("−").on("click", zoom(1.5));
    ctrl.append("button").attr("type", "button").text("Reset view").on("click", () => { turned = false; goTo(state, true); });
    root.append("p").attr("class", "fig-caption").text("Drag to turn, use + and − to zoom, hover over a dot to read it. " +
      `Left to right is the exact quality score. The other two directions show ${d3.format(".0%")(S.kept)} of the remaining differences between products, so distances in the picture are rough.`);
    d3.select(canvas)
      .on("pointerdown", (event) => { const [x, y] = d3.pointer(event, canvas); drag = { x, y, yaw: cam.yaw, pitch: cam.pitch }; anim = null; canvas.setPointerCapture(event.pointerId); })
      .on("pointermove", onMove)
      .on("pointerup pointercancel", () => { drag = null; kick(); })
      .on("pointerleave", () => { if (!drag) { hover = null; hideTip(); draw(); kick(); } });
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; kick(); }).observe(canvas);
    draw();
  }
  function update(s, animate) { state = s; turned = false; hover = null; goTo(s, animate); }
  return { render, update };
}
