// Shared helpers for the story pages: scroll-driven steps, stats in the text, reading progress.
// Needs the global `scrollama` (loaded from a <script> tag before this module).

export const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Call onStep(index, direction) whenever a .step in `section` reaches the middle of the screen. */
export function scrolly(section, onStep, { offset = 0.6 } = {}) {
  const steps = [...section.querySelectorAll(".step")];
  const scroller = scrollama();
  let active = -1;
  const activate = (index, direction) => {
    active = index;
    steps.forEach((s, i) => s.classList.toggle("is-active", i === index));
    onStep(index, direction);
  };
  scroller.setup({ step: steps, offset }).onStepEnter(({ index, direction }) => activate(index, direction));
  // A quick scroll can jump a card past the trigger line without setting it off. Once scrolling stops, if the
  // active card is off screen and another is on it, switch to that one.
  let timer;
  window.addEventListener("scroll", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      const H = window.innerHeight, box = steps.map((s) => s.getBoundingClientRect());
      const seen = (b) => b && b.bottom > 90 && b.top < H * offset;
      if (seen(box[active])) return;
      const next = box.findIndex(seen);
      if (next >= 0 && next !== active) activate(next, next > active ? "down" : "up");
    }, 120);
  }, { passive: true });
  return scroller;
}

/** Replace every <span data-stat="key"> in `root` with stats[key]. */
export function fillStats(stats, root = document) {
  root.querySelectorAll("[data-stat]").forEach((el) => {
    const v = stats[el.dataset.stat];
    if (v !== undefined) el.textContent = v;
  });
}

/** A thin bar at the top of the page that fills as the reader scrolls. */
export function progressBar() {
  const bar = document.querySelector(".progress");
  if (!bar) return;
  const update = () => {
    const h = document.documentElement;
    bar.style.width = `${(100 * h.scrollTop) / Math.max(1, h.scrollHeight - h.clientHeight)}%`;
  };
  window.addEventListener("scroll", update, { passive: true });
  update();
}

/** Run fn after the window stops resizing. */
export function onResize(fn, wait = 200) {
  let t;
  window.addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(fn, wait);
  });
}

/** Keep the current chapter's number and title (and its latest subheading) in the .chapter-bar. */
export function chapterBar() {
  const bar = document.querySelector(".chapter-bar");
  if (!bar) return;
  const [num, title, sub] = ["cb-num", "cb-title", "cb-sub"].map((c) => bar.querySelector(`.${c}`));
  const heads = [...document.querySelectorAll("main h2")].filter((h) => h.querySelector(".chapter-num"));
  const subs = [...document.querySelectorAll("main h3")];
  const after = (a, b) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
  let current = null, shown = "";
  const update = () => {
    const line = (document.querySelector(".topbar")?.offsetHeight || 46) + 12;
    current = null;
    for (const h of heads) if (h.getBoundingClientRect().top < line) current = h;
    let s = null;
    if (current) {
      const next = heads[heads.indexOf(current) + 1];
      for (const h of subs) if (after(current, h) && (!next || after(h, next)) && h.getBoundingClientRect().top < line) s = h;
    }
    const key = current ? current.textContent + "|" + (s ? s.textContent : "") : "";
    if (key === shown) return;
    shown = key;
    bar.classList.toggle("on", Boolean(current));
    if (!current) return;
    const n = current.querySelector(".chapter-num").textContent;
    num.textContent = n;
    title.textContent = current.textContent.replace(n, "").trim();
    sub.textContent = s ? s.textContent : "";
  };
  bar.addEventListener("click", () => current && current.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth" }));
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", update);
  update();
}
