// Shared helpers for the story pages: scroll-driven steps, stats in the text, reading progress.
// Needs the global `scrollama` (loaded from a <script> tag before this module).

export const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Call onStep(index, direction) whenever a .step in `section` reaches the middle of the screen. */
export function scrolly(section, onStep, { offset = 0.6 } = {}) {
  const steps = [...section.querySelectorAll(".step")];
  const scroller = scrollama();
  scroller.setup({ step: steps, offset }).onStepEnter(({ index, direction }) => {
    steps.forEach((s, i) => s.classList.toggle("is-active", i === index));
    onStep(index, direction);
  });
  return scroller;
}

/** Replace every <span data-stat="key"> with stats[key]. */
export function fillStats(stats) {
  document.querySelectorAll("[data-stat]").forEach((el) => {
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
