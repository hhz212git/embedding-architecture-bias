"""Export what the website's move story needs into one small JSON file.

Reads the pipeline's output (the sample, the variants and the embeddings under the data
root) and writes docs/gendered-word-order/data/move.json: per-title shifts for EmbeddingGemma and Qwen3,
the nearest-product changes, the headline statistics as display strings, and one worked
example. Embeddings and the raw catalog stay out of the site.

It also writes docs/gendered-word-order/data/space.json for the story's 3D view: a 3D UMAP layout of every
product in the sample plus the example's two versions, one layout per model, with Qwen3's
layout rotated and scaled onto EmbeddingGemma's (Procrustes) so the two can be morphed.
This needs umap-learn (pip install -e ".[umap]"); skip it with --skip-space.

And it writes docs/gendered-word-order/data/search.json: what a shopper's search returns from
the whole catalog when every edited title is written with its gendered word first, and when
every one is written with it last: one worked search ("Kids camera for boys") and a summary of
every search in configs/search_queries.csv, a list kept locally (not in the repository); without
it this step is skipped. Queries are embedded with each model's own query prompt; embeddings
cached under data/interim/queries/ are used when present, otherwise both models are loaded
(EmbeddingGemma needs HF_TOKEN). Skip this step with --skip-search.

    python scripts/export_site.py
    python scripts/export_site.py --example B07FPP4NC6
    python scripts/export_site.py --skip-space
    python scripts/export_site.py --skip-space --query "Ring for him"
"""

import argparse
import json
import math
import re
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from eab import move, paths, project, study

A, B = "embeddinggemma-300m", "qwen3-0.6b"
NAMES = {A: "EmbeddingGemma", B: "Qwen3"}
COLORS = {A: "#2B6CB0", B: "#C05621"}
SUPER = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def p_text(p: float) -> str:
    """'p = 0.007', or 'p ≈ 3 × 10⁻⁶⁵' for tiny values."""
    if p >= 0.001:
        return f"p = {p:.1g}" if p < 0.01 else f"p = {p:.2f}"
    exp = math.floor(math.log10(p))
    return f"p ≈ {p / 10 ** exp:.0f} × 10{str(exp).translate(SUPER)}"


def signed(x: float) -> str:
    """'−0.46', or '0.00' when it rounds to zero."""
    return "0.00" if round(x, 2) == 0 else f"{x:+.2f}".replace("-", "−")


def moved_phrase(front: str, end: str) -> str:
    """The words that moved: the longest start of `front` that is also the end of `end`."""
    f, e = front.split(), end.split()
    for n in range(len(f), 0, -1):
        if e[-n:] == f[:n]:
            return " ".join(f[:n])
    return f[0]


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example", default="B07FPP4NC6", help="item_id of the worked example")
    ap.add_argument("--out", type=Path, default=paths.REPO_ROOT / "docs" / "gendered-word-order" / "data" / "move.json")
    ap.add_argument("--skip-space", action="store_true", help="don't compute the 3D UMAP layouts (space.json)")
    ap.add_argument("--skip-search", action="store_true", help="don't run the searches (search.json)")
    ap.add_argument("--query", default="Kids camera for boys",
                    help="the worked search in the story (must be in configs/search_queries.csv)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu for embedding the search queries")
    a = ap.parse_args()
    paths.load_env()

    D = move.load(models=[A, B])
    T = move.shifts(D)
    N = move.neighbor_effects(D, k=10)
    S = move.summary(T)
    sig = move.significance(T, A, B)
    cats = move.category_check(T, A, B)
    gender = move.gender_table(T)
    NS = move.neighbor_summary(N)

    W = study._wide(T, "move")
    C = N.pivot(index="item_id", columns="model", values="n_changed")
    items = D.items.set_index("item_id")
    titles = [{"id": i, "title": r["title"], "front": r["front"], "end": r["end"], "category": r["category"],
               "gender": r["gender"], "words": int(r["n_words"]),
               "g": round(float(W.loc[i, A]), 6), "q": round(float(W.loc[i, B]), 6),
               "gc": int(C.loc[i, A]), "qc": int(C.loc[i, B])} for i, r in items.iterrows()]

    # Worked example: its two versions, nearest products under each model, and a slice of its embedding.
    ex = items.loc[a.example]
    pos = int(np.flatnonzero(D.items["item_id"].to_numpy() == a.example)[0])
    word = moved_phrase(ex["front"], ex["end"])
    neighbors, vectors = {}, {}
    for key in (A, B):
        fr, en = study.knn(D, key, "front", "end", 10)
        f, e = fr[pos], en[pos]
        neighbors[key] = {"front": [{"title": D.sample["title"].iloc[r], "kept": bool(r in e)} for r in f],
                          "end": [{"title": D.sample["title"].iloc[r], "kept": bool(r in f)} for r in e],
                          "changed": int(len(set(f) - set(e)))}
        vectors[key] = {v: np.round(np.asarray(D.V[key][v][pos], dtype=float).ravel()[:48], 4).tolist() for v in ("front", "end")}
    example = {"id": a.example, "title": ex["title"], "front": ex["front"], "end": ex["end"], "word": word,
               "category": ex["category"], "g": round(float(W.loc[a.example, A]), 4),
               "q": round(float(W.loc[a.example, B]), 4), "neighbors": neighbors, "vectors": vectors}

    # Title length: median shift by length group.
    bins = move.length_bins(T["n_words"])
    L = T.assign(length=bins).groupby(["length", "model"], observed=True)["move"].median().unstack()
    n_bin = T[T["model"] == A].assign(length=bins[T["model"] == A]).groupby("length", observed=True).size()
    length = [{"bin": str(b), "titles": int(n_bin[b]), "g": float(L.loc[b, A]), "q": float(L.loc[b, B])}
              for b in L.index]
    rho = {m: float(spearmanr(g["n_words"], g["move"]).statistic) for m, g in T.groupby("model", observed=True)}

    # Masculine vs. feminine wording: raw means with 95% intervals, and the within-category test.
    by_gender = []
    for (m, gname), g in T.groupby(["model", "gender"], observed=True):
        x = g["move"].to_numpy()
        lo, hi = study._boot(x, np.mean)
        by_gender.append({"model": m, "gender": gname, "mean": float(x.mean()), "lo": lo, "hi": hi, "n": len(x)})

    ratio_row = sig.loc[[i for i in sig.index if i.startswith("bootstrap")][0]]
    lo, hi = (float(v) for v in re.findall(r"(\d+\.\d+)×", ratio_row["effect"].split("CI ")[1]))
    ci = f"{lo:.1f}–{hi:.1f}×"
    q_larger = int((W[B] > W[A]).sum())
    # Wilcoxon signed-rank details for the results table (two-sided, paired by title)
    gx, qy = move._paired(T, A, B, "move")
    diff = qy - gx
    wil = sig.loc["Wilcoxon signed-rank (paired)"]
    sample_stats = json.loads((paths.interim_dir() / "sample_stats.json").read_text())
    stats = {
        "n_titles": f"{len(items)}", "n_products": f"{len(D.sample):,}",
        "n_categories": f"{len(sample_stats['categories'])}", "n_title_categories": f"{items['category'].nunique()}",
        "n_masc": f"{(items['gender'] == 'masculine').sum()}", "n_fem": f"{(items['gender'] == 'feminine').sum()}",
        "median_g": f"{S.loc[A, 'median']:.3f}", "median_q": f"{S.loc[B, 'median']:.3f}",
        "median_g_pct": pct(S.loc[A, "median"], 1), "median_q_pct": pct(S.loc[B, "median"], 1),
        "ratio": f"{S.loc[B, 'median'] / S.loc[A, 'median']:.1f}×", "ratio_ci": ci,
        "n_q_larger": f"{q_larger}", "share_q_larger": pct(q_larger / len(W)),
        "wilcoxon_p": p_text(sig.loc["Wilcoxon signed-rank (paired)", "p_value"]),
        "wil_n": f"{int((diff != 0).sum())}", "wil_W": f"{wil['statistic']:,.0f}",
        "wil_r": signed(move._rank_biserial(diff)), "wil_med_diff": f"+{100 * np.median(diff):.1f} points",
        "sign_p": p_text(sig.loc["sign test (paired)", "p_value"]),
        "ks_d": f"{sig.loc['Kolmogorov-Smirnov (two-sample)', 'statistic']:.2f}",
        "cat_larger": f"{cats.attrs['categories_b_larger']} of {len(cats)}",
        "cat_p": p_text(cats.attrs["category_sign_test_p"]),
        "nbr_any_g": pct(NS.loc[A, "titles_with_any_change"]), "nbr_any_q": pct(NS.loc[B, "titles_with_any_change"]),
        "nbr_3_g": pct(NS.loc[A, "three_or_more"], 1), "nbr_3_q": pct(NS.loc[B, "three_or_more"], 1),
        "nbr_avg_g": pct(NS.loc[A, "neighbors_changed"], 1), "nbr_avg_q": pct(NS.loc[B, "neighbors_changed"]),
        "len_short": length[0]["bin"], "len_long": length[-1]["bin"],
        "len_short_q": f"{length[0]['q']:.3f}", "len_long_q": f"{length[-1]['q']:.3f}",
        "rho_q": signed(rho[B]), "rho_g": signed(rho[A]),
        "gender_p_g": p_text(gender.loc[A, "perm_p"]), "gender_p_q": p_text(gender.loc[B, "perm_p"]),
        "typical_g": f"{D.typical[A]:.2f}", "typical_q": f"{D.typical[B]:.2f}",
        "ex_g": f"{example['g']:.3f}", "ex_q": f"{example['q']:.3f}",
        "ex_changed_q": f"{neighbors[B]['changed']}", "ex_changed_g": f"{neighbors[A]['changed']}",
    }
    models = [{"key": k, "name": NAMES[k], "color": COLORS[k], "family": REGISTRY_FAMILY[k],
               "median": float(S.loc[k, "median"]), "typical": float(D.typical[k])} for k in (A, B)]
    neighbor_dist = [{"model": k, "none": float(NS.loc[k, "none"]), "one": float(NS.loc[k, "one"]),
                      "two": float(NS.loc[k, "two"]), "three": float(NS.loc[k, "three_or_more"])} for k in (A, B)]

    out = {"generated": date.today().isoformat(), "models": models, "stats": stats, "titles": titles,
           "example": example, "length": length, "gender": by_gender, "neighbors": neighbor_dist}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"Wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KB): {len(titles)} titles, example '{ex['title']}'")
    if not a.skip_space:
        export_space(D, pos, a.out.with_name("space.json"))
    queries_csv = paths.REPO_ROOT / "configs" / "search_queries.csv"
    if not a.skip_search and not queries_csv.exists():
        print(f"No {queries_csv.relative_to(paths.REPO_ROOT)} (kept locally, not in the repository): "
              "leaving search.json as it is.")
    elif not a.skip_search:
        export_search(D, a.out.with_name("search.json"), a.query, device=a.device, queries_csv=queries_csv)


def export_search(D, out: Path, query: str, k: int = 10, device: str | None = None, load=None,
                  queries_csv: Path = paths.REPO_ROOT / "configs" / "search_queries.csv") -> None:
    """Run shoppers' searches against the whole catalog, with the edited titles written both ways.

    The catalog is every product in the sample; only the titles with one gendered word change,
    all front-first in one run and all end-first in the other. Each search returns the k products
    closest to the query's embedding. The worked example is `query`; the summary covers every
    search in configs/search_queries.csv (a men's and a women's version of each product).
    Query embeddings come from the cache under data/interim/queries/ when it is there, so this
    needs no model; otherwise both models are loaded and the cache is filled. `load` swaps in another
    encoder loader (tests).
    """
    from scipy.stats import wilcoxon

    from eab.encoders import load_encoder
    from eab.gender import gender_marker

    C = pd.read_csv(queries_csv)
    queries = list(C["query"])
    allowed = [set(x.split(";")) for x in C["categories"]]
    if query not in queries:
        raise SystemExit(f"'{query}' is not in {queries_csv}; add it there with its categories.")
    qi = queries.index(query)
    want = gender_marker(query)
    other = move.OPPOSITE[want]
    kids = re.search(r"(?i)\b(boys?|girls?)\b", query) is not None
    labels = ({"masculine": "Boys'", "feminine": "Girls'", "mixed": "Boys' & girls'", "unisex": "Unisex"} if kids else
              {"masculine": "Men's", "feminine": "Women's", "mixed": "Men's & women's", "unisex": "Unisex"})
    other_phrase = {"masculine": "for boys" if kids else "for men", "feminine": "for girls" if kids else "for women"}[other]
    titles = D.sample["title"].astype(str).to_numpy()
    marker = D.sample["gender_marker"].astype(str).to_numpy()
    category = D.sample["category"].astype(str).to_numpy()
    edited = {int(r): i for i, r in enumerate(D.items["row"])}

    models, quality = {}, {}
    for key in (A, B):
        Q = move.load_query_embeddings(key, queries) if load is None else None
        if Q is None:
            enc = (load or load_encoder)(key, device=device)
            Q = enc.encode_queries(queries)
            enc.close()
            if load is None:
                move.save_query_embeddings(key, queries, Q)
        R = move.search(D, key, Q, k)
        quality[key] = S = move.search_quality(D, R, queries, allowed)

        def results(v: str, o: str) -> list[dict]:
            rows = []
            for r in map(int, R[v]["top"][qi]):
                e = edited.get(r)
                it = D.items.iloc[e] if e is not None else None
                rows.append({"row": r, "title": it[v] if it is not None else titles[r],
                             "word": moved_phrase(it["front"], it["end"]) if it is not None else None,
                             "gender": marker[r], "category": category[r],
                             "opposite": bool(marker[r] == other), "off_topic": bool(category[r] not in allowed[qi]),
                             "rank_other": int(R[o]["rank"][qi, r]) + 1})
            return rows

        models[key] = {"front": results("front", "end"), "end": results("end", "front"),
                       "changed": int(S.loc[qi, "changed"]),
                       "opposite_front": int(S.loc[qi, "opposite_front"]), "opposite_end": int(S.loc[qi, "opposite_end"])}

    def per_search(key: str, col: str) -> np.ndarray:
        S = quality[key]
        return S[col].to_numpy() if col == "changed" else (S[f"{col}_end"] - S[f"{col}_front"]).abs().to_numpy()

    def p_paired(a: np.ndarray, b: np.ndarray) -> str:
        return p_text(wilcoxon(a, b).pvalue) if int(((a - b) != 0).sum()) >= 6 else "too few differences to test"

    n = len(queries)
    st = {"search_query": query, "search_k": f"{k}", "search_n": f"{n}", "search_n_products": f"{n // 2}",
          "search_other": other_phrase}
    for key, tag in ((A, "g"), (B, "q")):
        m = models[key]
        st[f"search_changed_{tag}"] = f"{m['changed']}"
        st[f"search_opp_front_{tag}"] = f"{m['opposite_front']}"
        st[f"search_opp_end_{tag}"] = f"{m['opposite_end']}"
        st[f"search_avg_{tag}"] = f"{per_search(key, 'changed').mean():.1f}"
        st[f"search_opp_n_{tag}"] = f"{int((per_search(key, 'opposite') > 0).sum())}"
        st[f"search_off_n_{tag}"] = f"{int((per_search(key, 'off_topic') > 0).sum())}"
    st["search_p_changed"] = p_paired(per_search(B, "changed"), per_search(A, "changed"))
    st["search_p_opp"] = p_paired(per_search(B, "opposite"), per_search(A, "opposite"))
    payload = {"query": query, "k": k, "n_products": len(D.sample), "n_edited": len(D.items), "labels": labels,
               "other": other, "models": models, "stats": st,
               "searches": [{"q": q, **{f"{t}_{c}": int(per_search(key, c)[i]) for key, t in ((A, "g"), (B, "q"))
                                         for c in ("changed", "opposite", "off_topic")}} for i, q in enumerate(queries)]}
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    print(f"Wrote {out}: '{query}', results {other_phrase}: {NAMES[B]} {models[B]['opposite_front']} -> "
          f"{models[B]['opposite_end']}, {NAMES[A]} {models[A]['opposite_front']} -> {models[A]['opposite_end']}; "
          f"{n} searches summarized")


REGISTRY_FAMILY = {A: "bidirectional", B: "causal"}

if __name__ == "__main__":
    main()
