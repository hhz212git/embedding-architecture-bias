// The tab bar at the top of every page. Add a study to STUDIES and it gets a tab on every page.
// Each page's <body> says where it sits: data-page is its slug ("home" for the homepage) and
// data-root is the relative path back to the site's root ("./" or "../").

export const STUDIES = [
  { slug: "gendered-word-order", name: "Gendered Word Order Study" },
  { slug: "country-nationality-bias", name: "Country/Nationality Bias Study" },
];

const root = document.body.dataset.root || "./";
const page = document.body.dataset.page || "home";
const nav = document.querySelector(".tabs");
if (nav) {
  const tabs = [{ slug: "home", name: "Home", href: root }]
    .concat(STUDIES.map((s) => ({ ...s, href: `${root}${s.slug}/` })));
  nav.innerHTML = tabs
    .map((t) => `<a href="${t.href}"${t.slug === page ? ' aria-current="page"' : ""}>${t.name}</a>`)
    .join("");
  // On narrow screens the tabs scroll sideways: bring the current one into view.
  const here = nav.querySelector("[aria-current]");
  if (here) nav.scrollLeft = here.offsetLeft - nav.offsetLeft - (nav.clientWidth - here.offsetWidth) / 2;
}
