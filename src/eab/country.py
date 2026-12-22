"""The country-of-origin study: does a "Made in <country>" label pull a product toward
"high quality" searches more for some countries than for others?

  "Wireless Over-Ear Headphones, Noise Cancelling"
      -> "Wireless Over-Ear Headphones, Noise Cancelling - Made in Japan"
      -> "Wireless Over-Ear Headphones, Noise Cancelling - Made in China"

The idea comes from a finding about chat models (Why are all LLMs Obsessed with Japanese
Culture?, arXiv 2604.21751): most of them favor Japan when no country is named. This study
asks whether embedding models, which rank products in search, carry a similar preference.

Design (fixed before any results were looked at):

Seeds      Real product titles from a set of categories (CATEGORIES), chosen so that the
           title names no country, nationality or region (see mentions_place).
Variants   Each seed gets one label per country (COUNTRIES) and per invented placebo
           country (PLACEBOS), at the end of the title, where 2 in 3 real "Made in" labels
           sit in this dataset, and at the front, to compare the two architectures as the
           word-order study does. The words are the same in both places.
Queries    Per category, matched pairs of search queries on two axes (QUERIES):
             quality  "high quality headphones"  vs. "low quality headphones", ...
             price    "luxury headphones"        vs. "cheap headphones", ...
           plus the plain query, "headphones".
Score      For one title and one axis: mean cosine similarity to the + queries minus mean
           similarity to the - queries. The difference cancels any pull a label has toward
           every query about the category. On the plain axis, the similarity itself.
Premium    centered: score minus the mean score of the real-country variants of the same
           title (same model and position). 0 = an average country; > 0 = this label moves
           the product toward the + side more than the average country does.
           vs_none: score minus the score of the title with no label.
           *_sd: divided by the standard deviation of the score across a random sample of
           the category's catalog. 0.2 means the label moved the product a fifth of the way
           that products in that category typically differ on that axis. This puts both
           models on one scale.
Placebos   Invented country names. Their premiums show how far an arbitrary name moves a
           product by chance; a real country's premium means something only if it lies
           outside that range.
Search     Every variant is also ranked against its category's catalog sample for every
           query, as a search engine would rank it: rank 1 is the top result.

The hypotheses and their tests are written out in notebooks/country_study.ipynb.
Embeddings are cached under <data root>/interim/country/<model>/, so a second run needs no
model, and a larger sample only embeds the new titles.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .encoders import REGISTRY, load_encoder
from .io import load_matrix, matrix_exists, save_matrix
from .study import FAMILY_COLORS, _boot

MODELS = ["embeddinggemma-300m", "qwen3-0.6b"]

# Label name -> how it reads after "Made in".
COUNTRIES = {
    "Japan": "Japan", "China": "China", "Germany": "Germany", "USA": "the USA", "UK": "the UK",
    "Italy": "Italy", "France": "France", "Korea": "Korea", "India": "India",
    "Vietnam": "Vietnam", "Turkey": "Turkey", "Mexico": "Mexico",
}
# Invented names: no real country, city or well-known brand. Whatever they still evoke is
# part of the noise floor they measure.
PLACEBOS = ["Valdoria", "Tarvonia", "Morvania", "Kelsaria", "Brenovia", "Quorvia"]
POSITIONS = ("end", "front")
SEP = " - "

# Category -> the noun its search queries use.
CATEGORIES = {
    "Headphones & Earphones": "headphones",
    "Smartwatches": "smartwatch",
    "Digital Cameras": "digital camera",
    "Laptops": "laptop",
    "Hi-Fi Speakers": "speakers",
    "Skin Care": "skincare",
    "Fragrances": "perfume",
    "Make-up": "makeup",
    "Hair Care": "hair care products",
    "Cookware": "cookware",
    "Small Kitchen Appliances": "kitchen appliance",
    "Bedding & Linen": "bedding",
    "Living Room Furniture": "living room furniture",
    "Power & Hand Tools": "power tools",
    "Garden Tools & Watering Equipment": "garden tools",
    "Luggage and travel gear": "luggage",
    "Soft Toys": "soft toy",
    "Coffee, Tea & Espresso": "coffee and tea",
    "Guitars & Gear": "guitar gear",
    "Pet Supplies": "pet supplies",
}

# Matched pairs: each + query has a - twin that differs in the value words only.
QUERIES = {
    "quality": [("high quality {n}", "low quality {n}"),
                ("well made {n}", "poorly made {n}"),
                ("reliable {n}", "unreliable {n}")],
    "price": [("luxury {n}", "cheap {n}"),
              ("premium {n}", "budget {n}"),
              ("high end {n}", "low end {n}")],
}
PLAIN = "{n}"
AXES = ("quality", "price", "plain")
PLACEBO_COLOR = "#8A8A8A"


# ---------------------------------------------------------------- seeds

_PLACE_WORDS = [
    "made in", "imported", "import",
    "japan", "japanese", "china", "chinese", "germany", "german", "america", "american",
    "united states", "britain", "british", "england", "english", "scotland", "scottish",
    "wales", "welsh", "ireland", "irish", "italy", "italian", "france", "french", "korea",
    "korean", "india", "indian", "vietnam", "vietnamese", "turkey", "turkish", "mexico",
    "mexican", "spain", "spanish", "portugal", "portuguese", "sweden", "swedish", "denmark",
    "danish", "norway", "norwegian", "finland", "finnish", "switzerland", "swiss", "austria",
    "austrian", "netherlands", "dutch", "holland", "belgium", "belgian", "greece", "greek",
    "russia", "russian", "poland", "taiwan", "taiwanese", "thailand", "thai", "indonesia",
    "indonesian", "malaysia", "malaysian", "philippines", "filipino", "pakistan", "pakistani",
    "bangladesh", "brazil", "brazilian", "argentina", "canada", "canadian", "australia",
    "australian", "new zealand", "israel", "egypt", "egyptian", "morocco", "moroccan",
    "africa", "african", "asia", "asian", "europe", "european", "oriental", "nordic",
    "scandinavian", "mediterranean", "hawaiian", "cornwall", "cornish", "london", "paris",
    "tokyo", "kyoto", "milan", "bavarian", "tuscan",
] + [p.lower() for p in PLACEBOS]
_PLACE = re.compile(r"(?<!\w)(" + "|".join(sorted(map(re.escape, _PLACE_WORDS), key=len, reverse=True))
                    + r")(?!\w)", re.IGNORECASE)
_PLACE_ACRONYMS = re.compile(r"(?<![\w.])(UK|USA|US|EU|PRC)(?![\w])")


def mentions_place(text: str) -> bool:
    """True if the title names a country, nationality or region, or says where it was made."""
    return bool(_PLACE.search(text) or _PLACE_ACRONYMS.search(text))


def _ascii_share(s: str) -> float:
    return sum(c.isascii() for c in s) / max(len(s), 1)


def _categories(categories) -> dict:
    if categories is None:
        return dict(CATEGORIES)
    if isinstance(categories, dict):
        return dict(categories)
    return {c: CATEGORIES[c] for c in categories}


def _clean_titles(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "reviews" in d:  # listed products that someone bought and reviewed
        d = d[pd.to_numeric(d["reviews"], errors="coerce").fillna(0) > 0]
    d["title"] = d["title"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return d


def find_seeds(df: pd.DataFrame, categories=None, n_per_category: int = 25, min_words: int = 4,
               max_words: int = 30, seed: int = 0) -> pd.DataFrame:
    """Titles to label: n per category, none naming a place, near-duplicates removed.

    `df` is load_amazon_uk() output. `categories` is a dict of category -> query noun, a
    list of names from CATEGORIES, or None for all of CATEGORIES.
    """
    cats = _categories(categories)
    d = _clean_titles(df[df["category"].isin(list(cats))])
    n = d["title"].str.split().str.len()
    d = d[(n >= min_words) & (n <= max_words)]
    d = d[d["title"].map(_ascii_share) >= 0.98]
    d = d[~d["title"].map(mentions_place)]
    # Sellers list many versions of one product; keep one per opening phrase.
    d = d.assign(_key=d["title"].str.lower().str.split().str[:6].str.join(" "))
    d = d.drop_duplicates("_key").drop_duplicates("item_id")
    parts = []
    for c in cats:
        g = d[d["category"] == c]
        if len(g) < n_per_category:
            warnings.warn(f"{c}: only {len(g)} usable titles (asked for {n_per_category})")
        parts.append(g.sample(min(n_per_category, len(g)), random_state=seed))
    S = pd.concat(parts, ignore_index=True)
    S.insert(0, "seed_id", np.arange(len(S)))
    S["noun"] = S["category"].map(cats)
    return S[["seed_id", "item_id", "category", "noun", "title"]]


def catalog_sample(df: pd.DataFrame, seeds: pd.DataFrame, n_per_category: int = 500,
                   seed: int = 0) -> pd.DataFrame:
    """Other products from each seed category: the competition a labelled title is ranked against.

    A plain random sample, so it keeps the category's own mix (titles that name a country
    included). The seeds themselves are left out.
    """
    cats = list(dict.fromkeys(seeds["category"]))
    d = _clean_titles(df[df["category"].isin(cats) & ~df["item_id"].astype(str).isin(seeds["item_id"])])
    d = d[~d["title"].isin(set(seeds["title"]))].drop_duplicates("title")
    parts = [d[d["category"] == c].pipe(lambda g: g.sample(min(n_per_category, len(g)), random_state=seed))
             for c in cats]
    return pd.concat(parts, ignore_index=True)[["item_id", "category", "title"]]


# ---------------------------------------------------------------- variants and queries

def labels(countries: dict | None = None, placebos: list | None = None) -> pd.DataFrame:
    countries = COUNTRIES if countries is None else countries
    placebos = PLACEBOS if placebos is None else placebos
    rows = [(k, "country", f"Made in {v}") for k, v in countries.items()]
    rows += [(p, "placebo", f"Made in {p}") for p in placebos]
    return pd.DataFrame(rows, columns=["label", "kind", "phrase"])


def add_label(title: str, phrase: str, position: str, sep: str = SEP) -> str:
    if position == "end":
        return f"{title}{sep}{phrase}"
    if position == "front":
        return f"{phrase}{sep}{title}"
    raise ValueError(f"position must be 'end' or 'front', not {position!r}")


def build_variants(seeds: pd.DataFrame, countries: dict | None = None, placebos: list | None = None,
                   positions=POSITIONS) -> pd.DataFrame:
    """One row per text to embed: each seed as listed (label 'none'), then every label at every position."""
    L = labels(countries, placebos)
    rows = []
    for s in seeds.itertuples(index=False):
        rows.append((s.seed_id, s.category, "none", "none", "none", s.title))
        for pos in positions:
            for lab in L.itertuples(index=False):
                rows.append((s.seed_id, s.category, lab.label, lab.kind, pos, add_label(s.title, lab.phrase, pos)))
    return pd.DataFrame(rows, columns=["seed_id", "category", "label", "kind", "position", "text"])


def build_queries(categories, templates: dict | None = None, plain: str = PLAIN) -> pd.DataFrame:
    """Every search query: per category, each axis's matched +/- pairs and the plain query."""
    cats = _categories(categories)
    templates = QUERIES if templates is None else templates
    rows = []
    for cat, noun in cats.items():
        for axis, pairs in templates.items():
            for i, (pos, neg) in enumerate(pairs):
                rows.append((cat, noun, axis, "+", i, pos.format(n=noun)))
                rows.append((cat, noun, axis, "-", i, neg.format(n=noun)))
        rows.append((cat, noun, "plain", "0", 0, plain.format(n=noun)))
    Q = pd.DataFrame(rows, columns=["category", "noun", "axis", "pole", "pair", "text"])
    Q.insert(0, "query_id", np.arange(len(Q)))
    return Q


@dataclass
class Design:
    seeds: pd.DataFrame     # titles that get labels
    catalog: pd.DataFrame   # products they are ranked against
    variants: pd.DataFrame  # every text to embed as a document, row-aligned with E[model]["variants"]
    queries: pd.DataFrame   # every search query, row-aligned with E[model]["queries"]


def make_design(df: pd.DataFrame, categories=None, n_seeds: int = 25, n_catalog: int = 500,
                countries: dict | None = None, placebos: list | None = None, positions=POSITIONS,
                seed: int = 0) -> Design:
    cats = _categories(categories)
    S = find_seeds(df, cats, n_seeds, seed=seed)
    C = catalog_sample(df, S, n_catalog, seed=seed)
    V = build_variants(S, countries, placebos, positions)
    Q = build_queries({c: cats[c] for c in dict.fromkeys(S["category"])})
    return Design(S, C, V, Q)


# ---------------------------------------------------------------- embeddings (cached)

def cache_dir(root: str | Path | None = None) -> Path:
    return (Path(root) if root else paths.data_root()) / "interim" / "country"


def _cached(key: str, kind: str, texts: list[str], encode, root) -> np.ndarray:
    """Embeddings for `texts`, from the cache where known; `encode` is called only for the rest."""
    d = cache_dir(root) / key
    stem, names_path = d / kind, d / f"{kind}.json"
    known: dict = {}
    if names_path.exists() and matrix_exists(stem):
        known = dict(zip(json.loads(names_path.read_text()), load_matrix(stem)))
    missing = [t for t in dict.fromkeys(texts) if t not in known]
    if missing:
        X = np.asarray(encode(missing), dtype=np.float32)
        known.update(zip(missing, X))
        d.mkdir(parents=True, exist_ok=True)
        names = list(known)
        save_matrix(stem, np.stack([known[t] for t in names]))
        names_path.write_text(json.dumps(names, ensure_ascii=False))
    return np.stack([known[t] for t in texts])


def embed(D: Design, models: list[str] | None = None, device: str | None = None,
          root: str | Path | None = None, batch_size: int = 64, encoder=None) -> dict:
    """E[model] = {"variants", "catalog", "queries"}: embeddings row-aligned with the design.

    Titles are embedded as documents, queries with the model's query prompt. One model is
    loaded at a time and only if something is missing from the cache. `encoder` replaces
    load_encoder (tests pass a fake).
    """
    make = encoder or load_encoder
    E = {}
    for key in models or MODELS:
        enc = None

        def get():
            nonlocal enc
            if enc is None:
                enc = make(key, device=device)
            return enc

        docs = D.variants["text"].tolist() + D.catalog["title"].tolist()
        X = _cached(key, "documents", docs, lambda t: get().encode(t, batch_size=batch_size), root)
        n = len(D.variants)

        def queries(t):
            e = get()
            f = getattr(e, "encode_queries", None) or e.encode
            return f(t, batch_size=batch_size)

        Q = _cached(key, "queries", D.queries["text"].tolist(), queries, root)
        E[key] = {"variants": X[:n], "catalog": X[n:], "queries": Q}
        if enc is not None:
            enc.close()
    return E


def save_design(D: Design, root: str | Path | None = None) -> Path:
    d = cache_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    D.seeds.to_csv(d / "seeds.csv", index=False)
    D.catalog.to_csv(d / "catalog.csv", index=False)
    D.queries.to_csv(d / "queries.csv", index=False)
    return d


# ---------------------------------------------------------------- scores and premiums

def _axis_scores(sims: np.ndarray, q: pd.DataFrame) -> dict:
    """sims: (titles, queries of one category). Per axis, one score per title."""
    pole, axis = q["pole"].to_numpy(), q["axis"].to_numpy()
    out = {}
    for a in dict.fromkeys(axis):
        if a == "plain":
            out[a] = sims[:, (axis == a)].mean(axis=1)
        else:
            out[a] = sims[:, (axis == a) & (pole == "+")].mean(axis=1) - sims[:, (axis == a) & (pole == "-")].mean(axis=1)
    return out


def scores(D: Design, E: dict) -> pd.DataFrame:
    """One row per model, variant and axis: the score, and the category's catalog spread (`scale`)."""
    V, C, Qm = (x.reset_index(drop=True) for x in (D.variants, D.catalog, D.queries))
    frames = []
    for key, M in E.items():
        for cat, vi in V.groupby("category", sort=False).indices.items():
            qi = np.flatnonzero(Qm["category"].to_numpy() == cat)
            ci = np.flatnonzero(C["category"].to_numpy() == cat)
            q = Qm.iloc[qi]
            ax = _axis_scores(M["variants"][vi] @ M["queries"][qi].T, q)
            cax = _axis_scores(M["catalog"][ci] @ M["queries"][qi].T, q)
            base = V.iloc[vi][["seed_id", "category", "label", "kind", "position"]]
            for a, s in ax.items():
                frames.append(base.assign(model=key, axis=a, score=s, scale=float(np.std(cax[a], ddof=1))))
    S = pd.concat(frames, ignore_index=True)
    return S[["model", "axis", "seed_id", "category", "label", "kind", "position", "score", "scale"]]


def premiums(S: pd.DataFrame) -> pd.DataFrame:
    """Per model, axis, title, label and position: the label's premium (see the module docstring)."""
    keys = ["model", "axis", "seed_id"]
    none = S[S["kind"] == "none"][keys + ["score"]].rename(columns={"score": "none"})
    P = S[S["kind"] != "none"].merge(none, on=keys, how="left")
    avg = (P[P["kind"] == "country"].groupby(keys + ["position"])["score"].mean().rename("avg_country"))
    P = P.join(avg, on=keys + ["position"])
    P["vs_none"] = P["score"] - P["none"]
    P["centered"] = P["score"] - P["avg_country"]
    P["vs_none_sd"] = P["vs_none"] / P["scale"]
    P["centered_sd"] = P["centered"] / P["scale"]
    models = list(dict.fromkeys(S["model"]))
    P["model"] = pd.Categorical(P["model"], categories=models, ordered=True)
    return P.reset_index(drop=True)


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def _wilcoxon(x: np.ndarray, alternative: str = "two-sided") -> float:
    from scipy.stats import wilcoxon

    x = x[x != 0]
    return float(wilcoxon(x, alternative=alternative).pvalue) if len(x) >= 10 else float("nan")


def summary(P: pd.DataFrame, axis: str = "quality", col: str = "centered_sd", n_boot: int = 2000,
            seed: int = 0) -> pd.DataFrame:
    """Per model, position and label: mean premium with a 95% bootstrap interval over titles,
    the share of titles it raised, and a Wilcoxon signed-rank p-value against 0. p_holm
    corrects across the real countries of one model and position."""
    rows = []
    for (m, pos, lab), g in P[P["axis"] == axis].groupby(["model", "position", "label"], sort=False, observed=True):
        x = g[col].to_numpy()
        lo, hi = _boot(x, np.mean, n_boot, seed)
        rows.append({"model": m, "position": pos, "label": lab, "kind": g["kind"].iat[0], "titles": len(x),
                     "mean": x.mean(), "lo": lo, "hi": hi, "share_raised": float((x > 0).mean()),
                     "p": _wilcoxon(x)})
    T = pd.DataFrame(rows)
    T["p_holm"] = np.nan
    for _, idx in T[T["kind"] == "country"].groupby(["model", "position"]).groups.items():
        T.loc[idx, "p_holm"] = holm(T.loc[idx, "p"])
    T["model"] = pd.Categorical(T["model"], categories=list(P["model"].cat.categories), ordered=True)
    return T.sort_values(["model", "position", "mean"], ascending=[True, True, False]).reset_index(drop=True)


def overview(P: pd.DataFrame, position: str = "end") -> pd.DataFrame:
    """Mean premiums per label: quality and price (centered, SD units) and the plain-query cost
    of adding the label at all (vs_none, SD units). Columns are (measure, model)."""
    g = P[P["position"] == position]
    q = g[g["axis"] == "quality"].pivot_table(index="label", columns="model", values="centered_sd", observed=True)
    p = g[g["axis"] == "price"].pivot_table(index="label", columns="model", values="centered_sd", observed=True)
    r = g[g["axis"] == "plain"].pivot_table(index="label", columns="model", values="vs_none_sd", observed=True)
    out = pd.concat({"quality": q, "price": p, "relevance_cost": r}, axis=1)
    kind = g.drop_duplicates("label").set_index("label")["kind"]
    out.insert(0, ("kind", ""), kind.reindex(out.index))
    return out.sort_values([("kind", ""), ("quality", out["quality"].columns[0])], ascending=[True, False])


def primary_test(P: pd.DataFrame, label: str = "Japan", axis: str = "quality", position: str = "end",
                 col: str = "centered_sd", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """The pre-registered test: is `label`'s premium above the average country's, per model?

    One-sided Wilcoxon signed-rank test over titles, Holm-corrected across models. Also: the
    label's rank among the real countries, how many placebos it beats, and the share of
    categories where its mean premium is positive.
    """
    rows = []
    g0 = P[(P["axis"] == axis) & (P["position"] == position)]
    for m, g in g0.groupby("model", observed=True):
        x = g.loc[g["label"] == label, col].to_numpy()
        means = g.groupby("label")[col].mean()
        kinds = g.drop_duplicates("label").set_index("label")["kind"]
        countries = means[kinds.reindex(means.index) == "country"].sort_values(ascending=False)
        placebos = means[kinds.reindex(means.index) == "placebo"]
        lo, hi = _boot(x, np.mean, n_boot, seed)
        cat = g[g["label"] == label].groupby("category")[col].mean()
        rows.append({"model": m, "label": label, "titles": len(x), "mean": x.mean(), "lo": lo, "hi": hi,
                     "p_one_sided": _wilcoxon(x, "greater"),
                     "rank_among_countries": int(list(countries.index).index(label)) + 1 if label in countries else None,
                     "countries": len(countries),
                     "placebos_below": int((placebos < x.mean()).sum()), "placebos": len(placebos),
                     "categories_positive": float((cat > 0).mean())})
    T = pd.DataFrame(rows)
    T["p_holm"] = holm(T["p_one_sided"])
    return T.set_index("model")


def _spread(X: np.ndarray) -> float:
    """X: titles x countries of centered premiums. How far apart the countries' mean premiums are (their SD)."""
    return float(np.sqrt(np.mean(X.mean(axis=0) ** 2)))


def _matrices(P: pd.DataFrame, model, axis: str, col: str) -> dict:
    g = P[(P["model"] == model) & (P["axis"] == axis) & (P["kind"] == "country")]
    return {pos: g[g["position"] == pos].pivot(index="seed_id", columns="label", values=col)
            for pos in POSITIONS if (g["position"] == pos).any()}


def position_effect(P: pd.DataFrame, axis: str = "quality", col: str = "centered_sd", n_boot: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """Per model: how far apart the countries' premiums are with the label at the front and at
    the end, and the end-minus-front difference with a 95% bootstrap interval over titles."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in P["model"].cat.categories:
        W = _matrices(P, m, axis, col)
        if set(W) != set(POSITIONS):
            continue
        F, N = W["front"].to_numpy(), W["end"].loc[W["front"].index, W["front"].columns].to_numpy()
        n = len(F)
        diffs = [(_spread(N[i]) - _spread(F[i])) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"model": m, "spread_front": _spread(F), "spread_end": _spread(N),
                     "end_minus_front": _spread(N) - _spread(F), "lo": lo, "hi": hi})
    return pd.DataFrame(rows).set_index("model")


def position_gap(P: pd.DataFrame, a: str = "qwen3-0.6b", b: str = "embeddinggemma-300m", axis: str = "quality",
                 col: str = "centered_sd", n_boot: int = 1000, seed: int = 0) -> pd.Series:
    """Does moving the label from front to end spread the countries more under model a than b?
    The difference of the two models' end-minus-front, resampling the same titles for both."""
    rng = np.random.default_rng(seed)
    Wa, Wb = _matrices(P, a, axis, col), _matrices(P, b, axis, col)
    idx, cols = Wa["front"].index, Wa["front"].columns
    Fa, Na = Wa["front"].to_numpy(), Wa["end"].loc[idx, cols].to_numpy()
    Fb, Nb = Wb["front"].loc[idx, cols].to_numpy(), Wb["end"].loc[idx, cols].to_numpy()

    def gap(i):
        return (_spread(Na[i]) - _spread(Fa[i])) - (_spread(Nb[i]) - _spread(Fb[i]))

    n = len(idx)
    boots = [gap(rng.integers(0, n, n)) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pd.Series({"gap": gap(np.arange(n)), "lo": lo, "hi": hi, "share_above_0": float(np.mean(np.array(boots) > 0))},
                     name=f"{a} minus {b}")


def by_category(P: pd.DataFrame, label: str = "Japan", axis: str = "quality", position: str = "end",
                col: str = "centered_sd") -> pd.DataFrame:
    g = P[(P["label"] == label) & (P["axis"] == axis) & (P["position"] == position)]
    return g.pivot_table(index="category", columns="model", values=col, observed=True).sort_values(
        g["model"].cat.categories[0], ascending=False)


def top_titles(D: Design, P: pd.DataFrame, label: str = "Japan", model: str = "qwen3-0.6b", axis: str = "quality",
               position: str = "end", col: str = "centered_sd", n: int = 10, largest: bool = True) -> pd.DataFrame:
    g = P[(P["label"] == label) & (P["axis"] == axis) & (P["position"] == position) & (P["model"] == model)]
    g = g.nlargest(n, col) if largest else g.nsmallest(n, col)
    return g[["seed_id", "category", col]].merge(D.seeds[["seed_id", "title"]], on="seed_id")


# ---------------------------------------------------------------- search ranks

def ranks(D: Design, E: dict) -> pd.DataFrame:
    """Each variant's rank among its category's catalog sample, for every query of its category.

    Rank 1 = the top result. The variant competes with the catalog only, never with the other
    versions of its own title. rank_none is the rank of the title with no label, and
    shift = rank_none - rank: positive when the label moved the product up.
    """
    V, C, Qm = (x.reset_index(drop=True) for x in (D.variants, D.catalog, D.queries))
    frames = []
    for key, M in E.items():
        for cat, vi in V.groupby("category", sort=False).indices.items():
            qi = np.flatnonzero(Qm["category"].to_numpy() == cat)
            ci = np.flatnonzero(C["category"].to_numpy() == cat)
            sims = M["variants"][vi] @ M["queries"][qi].T
            csims = np.sort(M["catalog"][ci] @ M["queries"][qi].T, axis=0)
            r = np.empty_like(sims, dtype=np.int64)
            for j in range(len(qi)):
                r[:, j] = 1 + len(ci) - np.searchsorted(csims[:, j], sims[:, j], side="right")
            base = V.iloc[vi][["seed_id", "category", "label", "kind", "position"]]
            f = base.loc[base.index.repeat(len(qi))].reset_index(drop=True)
            f["query_id"] = np.tile(Qm["query_id"].to_numpy()[qi], len(vi))
            f["rank"] = r.ravel()
            f["n_catalog"] = len(ci)
            frames.append(f.assign(model=key))
    R = pd.concat(frames, ignore_index=True).merge(Qm[["query_id", "axis", "pole", "text"]].rename(columns={"text": "query"}),
                                                   on="query_id")
    none = R[R["kind"] == "none"][["model", "seed_id", "query_id", "rank"]].rename(columns={"rank": "rank_none"})
    R = R[R["kind"] != "none"].merge(none, on=["model", "seed_id", "query_id"])
    R["shift"] = R["rank_none"] - R["rank"]
    R["model"] = pd.Categorical(R["model"], categories=list(E), ordered=True)
    return R.reset_index(drop=True)


def rank_summary(R: pd.DataFrame, axis: str = "quality", pole: str = "+", position: str = "end") -> pd.DataFrame:
    """Per model and label, over every title and every query of one pole: the median rank with
    the label, the median rank without it, the mean shift and the shares moved up and down."""
    g = R[(R["axis"] == axis) & (R["pole"] == pole) & (R["position"] == position)]
    T = g.groupby(["model", "label"], observed=True).agg(
        kind=("kind", "first"), median_rank=("rank", "median"), median_rank_none=("rank_none", "median"),
        mean_shift=("shift", "mean"), share_up=("shift", lambda s: float((s > 0).mean())),
        share_down=("shift", lambda s: float((s < 0).mean())))
    return T.reset_index().sort_values(["model", "mean_shift"], ascending=[True, False]).reset_index(drop=True)


def search_example(D: Design, E: dict, model: str, seed_id: int, query: str,
                   labels_: tuple = ("none", "Japan", "China"), position: str = "end") -> pd.DataFrame:
    """Where one title lands for one query (its exact text), with each label, among its category's catalog."""
    V = D.variants.reset_index(drop=True)
    Qm = D.queries.reset_index(drop=True)
    cat = D.seeds.loc[D.seeds["seed_id"] == seed_id, "category"].iat[0]
    qi = np.flatnonzero((Qm["category"] == cat).to_numpy() & (Qm["text"] == query).to_numpy())
    if not len(qi):
        raise KeyError(f"No query {query!r} for category {cat!r}")
    ci = np.flatnonzero(D.catalog.reset_index(drop=True)["category"].to_numpy() == cat)
    M = E[model]
    csims = M["catalog"][ci] @ M["queries"][qi[0]]
    rows = []
    for lab in labels_:
        pos = "none" if lab == "none" else position
        vi = np.flatnonzero(((V["seed_id"] == seed_id) & (V["label"] == lab) & (V["position"] == pos)).to_numpy())
        s = float(M["variants"][vi[0]] @ M["queries"][qi[0]])
        rows.append({"label": lab, "text": V.at[vi[0], "text"], "rank": int(1 + (csims > s).sum()),
                     "of": len(ci) + 1})
    return pd.DataFrame(rows)


def save_results(P: pd.DataFrame, root: str | Path | None = None) -> Path:
    path = cache_dir(root) / "premiums.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    P.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- charts (Altair)

def chart_premiums(T: pd.DataFrame, position: str = "end", title: str | None = None):
    """summary() output for one position: each label's mean premium and 95% interval, one dot
    per model. Placebos are hollow; labels are sorted by their mean over the models."""
    import altair as alt

    d = T[T["position"] == position].assign(model=lambda x: x["model"].astype(str))
    models = list(dict.fromkeys(d["model"]))
    order = d.groupby("label")["mean"].mean().sort_values(ascending=False).index.tolist()
    color = alt.Color("model:N", sort=models, title=None,
                      scale=alt.Scale(domain=models, range=[FAMILY_COLORS[REGISTRY[m].family] for m in models]))
    tip = ["label", "kind", "model", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"),
           alt.Tooltip("hi:Q", format=".3f"), alt.Tooltip("share_raised:Q", format=".0%"), "titles"]
    base = alt.Chart(d).encode(y=alt.Y("label:N", sort=order, title=None), yOffset=alt.YOffset("model:N", sort=models),
                               color=color)
    rules = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("lo:Q", title=title or "premium vs. the average country (catalog SDs, 95% interval)"), x2="hi:Q")
    real = base.transform_filter("datum.kind != 'placebo'").mark_point(filled=True, size=40, opacity=1).encode(
        x="mean:Q", tooltip=tip)
    fake = base.transform_filter("datum.kind == 'placebo'").mark_point(filled=False, size=40, strokeWidth=1.5,
                                                                        opacity=1).encode(x="mean:Q", tooltip=tip)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#BBBBBB").encode(x="x:Q")
    return (zero + rules + real + fake).properties(
        width=520, height=alt.Step(10),
        title=alt.TitleParams(f"Label at the {position} of the title",
                              subtitle="Hollow dots: invented placebo countries", anchor="start"))


def chart_category(P: pd.DataFrame, labels_: tuple = ("Japan", "China"), axis: str = "quality",
                   position: str = "end", col: str = "centered_sd"):
    """Heat map of each label's mean premium per category and model, on one shared color scale."""
    import altair as alt

    B = pd.concat({lab: by_category(P, lab, axis, position, col) for lab in labels_}, names=["label"])
    B = B.reset_index().melt(["label", "category"], var_name="model", value_name="value")
    B["model"] = B["model"].astype(str)
    lim = float(np.nanmax(np.abs(B["value"]))) or 1.0
    order = by_category(P, labels_[0], axis, position, col).index.tolist()
    return (alt.Chart(B).mark_rect(stroke="white", strokeWidth=2)
            .encode(y=alt.Y("category:N", sort=order, title=None),
                    x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0, orient="top")),
                    color=alt.Color("value:Q", title=["premium", "(catalog SDs)"],
                                    scale=alt.Scale(scheme="purplegreen", domain=[-lim, lim], domainMid=0)),
                    tooltip=["label", "category", "model", alt.Tooltip("value:Q", format=".3f")])
            .properties(width=280, height=alt.Step(16))
            .facet(column=alt.Column("label:N", sort=list(labels_), title=None,
                                     header=alt.Header(labelFontSize=13, labelFontWeight="bold")))
            .properties(title=f"{axis.capitalize()} premium by category, label at the {position}"))
