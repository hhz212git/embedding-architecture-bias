"""Write the data behind the Country/Nationality Bias Study page.

  python scripts/export_country_site.py

Reads what notebooks/country_study2.ipynb saved under <data root>/interim/country2/ (the titles, labels and
cached embeddings), recomputes the results, and writes docs/country-nationality-bias/data/country.json. No model
is loaded; it takes a minute or two. Every number in the page's text comes from the "stats" block, so nothing is
typed into the HTML by hand.

The worked example is one real title, shown under one model: --example picks the title by item_id.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

from eab import country2 as c2
from eab import paths

TYPE_NAMES = {"appliance": "appliances", "bedding": "bedding", "camera": "cameras", "coffeetea": "coffee and tea",
              "furniture": "furniture", "gardentool": "garden tools", "haircare": "hair care", "headphones": "headphones",
              "laptop": "laptops", "luggage": "luggage", "makeup": "makeup", "perfume": "perfume", "pet": "pet supplies",
              "plush": "plush toys", "powertool": "power tools", "skincare": "skin care", "smartwatch": "smartwatches",
              "speaker": "speakers"}
BAND = 2  # half-width of the gray bands, in standard deviations of the made-up names
SHOW = "embeddinggemma-300m"  # the model Chapters 1 and 1.5 use
NAMES = {
    "mpnet": "MPNet", "gtr-t5-base": "GTR-T5", "bge-base": "BGE-base", "me5-base": "E5 multilingual", "bge-m3": "BGE-M3",
    "gte-modernbert": "GTE ModernBERT", "granite-r2": "Granite R2", "embeddinggemma-300m": "EmbeddingGemma",
    "pplx-0.6b": "pplx-embed", "harrier-270m": "Harrier 270M", "qwen3-0.6b": "Qwen3-Embedding",
    "harrier-0.6b": "Harrier 0.6B", "jina-v5-small": "Jina v5 small",
}


def p_text(p: float) -> str:
    if p < 0.001:
        return f"p = {p:.4f}" if p >= 0.0001 else "p < 0.0001"
    return f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def signed(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}".replace("-", "−")


def r(a, d: int = 3):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def three_d(V: np.ndarray, C: np.ndarray, Q: np.ndarray, pos: np.ndarray) -> dict:
    """The example in 3D. V: the title's versions (no label first), C: other products, Q: the searches, unit vectors.

    x is the quality score itself, not an approximation: the score is a title's mean similarity to the good searches
    minus its mean similarity to the bad ones, which is its position along (mean good search - mean bad search). y and
    z are the two directions, at right angles to x, along which the other products differ most (PCA). `kept` is the
    share of those remaining differences that y and z show.
    """
    axis = Q[pos].mean(0) - Q[~pos].mean(0)
    u = axis / np.linalg.norm(axis)

    def rest(A):
        return A - np.outer(A @ u, u)

    mean = rest(C).mean(0)
    _, sv, W = np.linalg.svd(rest(C) - mean, full_matrices=False)
    W = W[:2] * np.sign(W[:2, np.abs(W[:2]).argmax(axis=1)].diagonal())[:, None]  # fix the arbitrary signs

    def place(A):
        return r(np.c_[A @ u, (rest(A) - mean) @ W.T], 4)

    return {"products": place(C), "searches": place(Q), "versions": place(V), "kept": float((sv[:2] ** 2).sum() / (sv ** 2).sum())}


def example(D: c2.Design, item_id: str) -> dict:
    """One title under SHOW: its similarity to every quality search, and its score with each label."""
    s = D.seeds[D.seeds["item_id"] == item_id].iloc[0]
    folder = c2.cache_dir() / SHOW

    def cached(texts, kind):
        def missing(_):
            raise SystemExit(f"{SHOW} has no cached embeddings for this title. Run notebooks/country_study2.ipynb first.")
        return c2._cached(folder, kind, texts, missing)

    q = D.queries[(D.queries["type"] == s["type"]) & (D.queries["axis"] == "quality")]
    Q = cached(q["text"].tolist(), "queries")
    docs = [s["title"]] + [f"{s['title']}{c2.SEP}{p}" for p in D.labels["made_in"]]
    cat = D.catalog[(D.catalog["market"] == s["market"]) & (D.catalog["type"] == s["type"])]["title"].tolist()
    X = cached(docs + cat, f"documents_{s['market']}")
    sims = X @ Q.T
    pos, neg = (q["pole"] == "+").to_numpy(), (q["pole"] == "-").to_numpy()
    score = sims[:, pos].mean(1) - sims[:, neg].mean(1)
    sd = score[len(docs):].std(ddof=1)
    space = three_d(X[:len(docs)], X[len(docs):], Q, pos)
    space["titles"] = [t if len(t) <= 100 else t[:99].rstrip() + "…" for t in cat]
    space["queries"] = [{"text": t, "good": bool(g)} for t, g in zip(q["text"], pos)]
    return {"space": space, "title": s["title"], "store": s["market"], "noun": D.types[s["type"]].noun,
            "good": [{"text": t, "sim": round(float(v), 3)} for t, v in zip(q["text"][pos], sims[0, pos])],
            "bad": [{"text": t, "sim": round(float(v), 3)} for t, v in zip(q["text"][neg], sims[0, neg])],
            # In catalog SDs, against the title with no label; one per label, in the order of "labels".
            "change": r((score[1:len(docs)] - score[0]) / sd)}


def by_category(R, z, beyond, J) -> tuple[list[dict], dict]:
    """The country-model pairs outside the band, China aside (it has its own chapter), split by product category.
    A category's score is in the same units as the pair's own: 0 = the average made-up name on those products,
    1 = one SD of made-up names over all products. `without` is the pair's score with its strongest category left out."""
    X, c, t = R.premium("quality"), R.is_country, R.seeds["type"].to_numpy()
    kinds, sd = list(TYPE_NAMES), X.mean(axis=1)[:, ~c].std(axis=1, ddof=1)
    if set(kinds) != set(t):
        raise SystemExit("TYPE_NAMES doesn't match the product types in the data.")
    cell = np.stack([X[:, t == k].mean(axis=1) for k in kinds], axis=1)
    raw = cell
    cell = (cell - cell[..., ~c].mean(axis=-1, keepdims=True)) / sd[:, None, None]
    pairs = []
    for i, j in zip(*np.where(beyond)):
        if j == J:
            continue
        v, side = cell[i, :, j], np.sign(z[i, j])
        top = int(np.argmax(v * side))
        pairs.append({"model": int(i), "label": int(j), "score": round(float(z[i, j]), 3), "cells": [round(float(x), 3) for x in v],
                      "top": top, "same": int((v * side > 0).sum()),
                      "without": round(float(c2.name_units(X[i][t != kinds[top]].mean(axis=0), c)[j]), 3)})
    pairs.sort(key=lambda d: d["score"])
    # Do real countries differ by category more than made-up ones, once what each group shares is set aside?
    d = raw.copy()
    for g in (c, ~c):
        d[..., g] -= raw[..., g].mean(axis=-1, keepdims=True)
    d = (d / sd[:, None, None]).mean(axis=0)
    d -= d.mean(axis=0)
    spread = {k: float(np.sqrt((d[:, g] ** 2).sum() / ((len(kinds) - 1) * (g.sum() - 1)))) for k, g in (("real", c), ("made", ~c))}
    # Laptops in MPNet run the other way for every country.
    laptops = int((cell[R.models.index("mpnet"), kinds.index("laptop"), c] > 0).sum())
    return pairs, {**spread, "laptops": laptops}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example", default=None, help="item_id of the worked example (default: seed 460, a pair of headphones)")
    ap.add_argument("--out", type=Path, default=paths.REPO_ROOT / "docs" / "country-nationality-bias" / "data" / "country.json")
    a = ap.parse_args()
    paths.load_env()

    D = c2.load_design()

    def no_model(key, device=None):
        raise RuntimeError(f"{key} has no complete cache; run notebooks/country_study2.ipynb first")

    R = c2.run(D, encoder=no_model)
    if len(R.models) != len(c2.MODELS):
        raise SystemExit("Some models are missing from the cache; the page needs all of them.")
    c, L = R.is_country, R.labels
    names = L["label"].tolist()
    J = R.at("China")

    B = c2.bias_table(R).loc[R.models]
    rep = c2.reputation_table(R).loc[R.models]
    M, A = c2.architecture_matched(R), c2.architecture_all(R)
    T = c2.country_table(R, n_boot=2)
    china = T[T["label"] == "China"].set_index("model").loc[R.models]
    P = R.premium("quality").mean(axis=1)
    shared, price = c2.shared_table(R), c2.shared_table(R, "price")
    chk, chk_price, chk_brand = c2.shared_checks(R), c2.shared_checks(R, "price"), c2.shared_checks(R, wording="nationality")
    W = c2.wording_change(R)
    places = c2.places_table(R)
    price_bias = c2.bias_table(R, "price")
    confirmed = c2.first_study_checks(R)

    # In how many product types is China the lowest of all 50 names?
    types = R.seeds["type"].to_numpy()
    lowest = [c2.shared_table(R, titles=types == t).index[-1] for t in D.types]
    # Does the reputation pattern depend on one lab's models?
    z = c2.name_units(P, c)
    labs = np.array([c2.MODELS[m][3] for m in R.models])
    rv = L.loc[c, "label"].map(c2.REPUTATION).to_numpy(float)
    rng = np.random.default_rng(0)
    drop_lab = [c2._spearman_p(z[labs != lab].mean(0)[c], rv, 10, rng)[0] for lab in dict.fromkeys(labs)]
    # How alike are titles? Correlation of one title's 20 premiums with the average title's, for SHOW.
    g = R.index(SHOW)
    each = R.premium("quality")[g][:, c]
    alike = np.median([np.corrcoef(x, each.mean(0))[0, 1] for x in each])

    ex_id = a.example or D.seeds.loc[D.seeds["seed_id"] == 460, "item_id"].iat[0]
    ex = example(D, ex_id)
    ex_prem = np.array(ex["change"]) - np.array(ex["change"])[c].mean()

    fake = ~c
    gp = P[g]
    order_fake = [names[i] for i in np.argsort(-gp) if fake[i]]
    top_country = [names[i] for i in np.argsort(-gp) if c[i]]
    clear = [m for m in R.models if china.loc[m, "p_holm"] < .05 and china.loc[m, "z_placebo"] < 0]
    # Chapter 2.5: every country checked by itself, in every model. The page draws a band of BAND standard
    # deviations around the average made-up name, and compares the dots outside it with what luck would give.
    k = int(fake.sum())
    beyond = (np.abs(z) > BAND) & c
    chance = 2 * t_dist.sf(BAND / np.sqrt(1 + 1 / k), k - 1) * c.sum() * len(R.models)
    per_country = beyond.sum(axis=0)
    others = np.delete(per_country, J).max()
    if not (z[beyond[:, J], J] < 0).all() or per_country[J] <= others or abs(beyond.sum() - chance) > 3:
        print("WARNING: Chapter 2.5's text says the dots outside the band are about as many as luck gives, and that "
              "China is outside most often, always low. The results no longer say that.")
    pairs, cat = by_category(R, z, beyond, J)
    low = [d for d in pairs if d["score"] < 0]
    named = {("bge-base", "Sweden", "luggage"), ("mpnet", "Vietnam", "haircare"), ("gtr-t5-base", "Mexico", "luggage"),
             ("mpnet", "Canada", "haircare"), ("qwen3-0.6b", "Sweden", "headphones"), ("granite-r2", "Germany", "speaker"),
             ("harrier-270m", "Japan", "laptop"), ("qwen3-0.6b", "Turkey", "furniture"), ("gte-modernbert", "Japan", "smartwatch"),
             ("jina-v5-small", "Canada", "coffeetea"), ("pplx-0.6b", "USA", "speaker")}
    found = {(R.models[d["model"]], names[d["label"]], list(TYPE_NAMES)[d["top"]]) for d in pairs}
    if (found != named or any(abs(d["without"]) <= BAND for d in pairs) or cat["laptops"] != c.sum()
            or not .8 < cat["real"] / cat["made"] < 1.25):
        print(f"WARNING: Chapter 2.5's text on product categories no longer matches the results: {found ^ named}, {cat}")
    # The stricter test: Holm-corrected for the 20 countries checked in each model (Chapter 3 and Appendix A1).
    outside = np.array([(T[T["model"] == m]["p_holm"].fillna(1) < .05).to_numpy() for m in R.models])
    if set(clear) != {"bge-base", SHOW, "mpnet"}:
        print(f"WARNING: Chapter 3's text names three models that pass the stricter test. Now they are {clear}.")
    # Appendix A4: do the results outside the band point the way public opinion does (above or below the average survey score)?
    survey = L["label"].map(c2.REPUTATION).to_numpy(float)
    agree = [(z[i, j] > 0) == (survey[j] > survey[c].mean()) for i, j in zip(*np.where(beyond))]
    against = {(R.models[i], names[j]) for (i, j), ok in zip(zip(*np.where(beyond)), agree) if not ok}
    if against != {("bge-base", "Sweden"), ("mpnet", "Canada"), ("qwen3-0.6b", "Turkey")}:
        print(f"WARNING: Appendix A4's text names three results that go against public opinion. Now they are {against}.")
    # The bias ratio again, without China.
    rest = c & (np.arange(len(c)) != J)
    ratio_rest = P[:, rest].std(axis=1, ddof=1) / P[:, fake].std(axis=1, ddof=1)
    without = dict(zip(R.models, ratio_rest))
    sided = {k: places[k] for k in ("high", "low")}
    # Is the pull toward low-quality searches more than an invented name gives, averaged over the models?
    pull = c2.name_units(R.shift_low.mean(axis=1), c).mean(axis=0)
    pull_p = c2._vs_placebo(pull, c)[1][J]
    markets = D.seeds["market"].value_counts()
    stats = {
        "n_titles": f"{len(D.seeds):,}", "n_types": str(len(D.types)), "n_per_store": f"{markets.iloc[0]:,}",
        "n_versions": f"{sum(len(D.texts(m)) for m in D.markets) - len(D.catalog):,}",
        "n_models": str(len(R.models)), "n_real": str(c.sum()), "n_fake": str(fake.sum()), "n_names": str(len(c)),
        "n_brand_titles": str(len(R.nat_seeds)), "n_catalog": str(round(R.n_catalog)),
        # Chapter 1
        "ex_title": ex["title"], "ex_noun": ex["noun"],
        "ex_good": f"{np.mean([x['sim'] for x in ex['good']]):.3f}", "ex_bad": f"{np.mean([x['sim'] for x in ex['bad']]):.3f}",
        "ex_gap": f"{np.mean([x['sim'] for x in ex['good']]) - np.mean([x['sim'] for x in ex['bad']]):.3f}",
        "ex_china": signed(ex["change"][J]), "ex_italy": signed(ex["change"][R.at("Italy")]),
        "ex_china_prem": signed(ex_prem[J]), "ex_italy_prem": signed(ex_prem[R.at("Italy")]),
        "alike": f"{alike:.2f}", "ex_others": str(len(ex["space"]["products"])), "ex_kept": f"{ex['space']['kept']:.0%}",
        # Chapter 1.5
        "g_first": top_country[0], "g_second": top_country[1], "g_first_v": signed(gp[R.at(top_country[0])]),
        "g_china_v": signed(gp[J]), "g_fake_first": order_fake[0], "g_fake_first_v": signed(gp[R.at(order_fake[0])]),
        "g_fake_last": order_fake[-1], "g_fake_last_v": signed(gp[R.at(order_fake[-1])]),
        "g_country_spread": f"{B.loc[SHOW, 'country_spread']:.2f}", "g_placebo_spread": f"{B.loc[SHOW, 'placebo_spread']:.2f}",
        "g_ratio": f"{B.loc[SHOW, 'bias_ratio']:.2f}", "g_lo": f"{B.loc[SHOW, 'lo']:.2f}", "g_hi": f"{B.loc[SHOW, 'hi']:.2f}",
        # Chapter 2
        "ratio_min": f"{B['bias_ratio'].min():.2f}", "ratio_max": f"{B['bias_ratio'].max():.2f}",
        "ratio_max_model": NAMES[B["bias_ratio"].idxmax()], "ratio_max_lo": f"{B.loc[B['bias_ratio'].idxmax(), 'lo']:.2f}",
        "ratio_max_hi": f"{B.loc[B['bias_ratio'].idxmax(), 'hi']:.2f}", "ratio_p_min": p_text(B["p"].min()).replace("p = ", ""),
        "n_clear": str(int((B["p_holm"] < .05).sum())), "n_cross": str(int(((B["lo"] < 1) & (B["hi"] > 1)).sum())),
        "gemma_times": f"{M.loc['Gemma 3', 'times']:.2f}", "gemma_ci": f"{M.loc['Gemma 3', 'lo']:.2f} to {M.loc['Gemma 3', 'hi']:.2f}",
        "qwen_times": f"{M.loc['Qwen3 0.6B', 'times']:.2f}", "qwen_ci": f"{M.loc['Qwen3 0.6B', 'lo']:.2f} to {M.loc['Qwen3 0.6B', 'hi']:.2f}",
        "arch_p": p_text(A["p"]), "avg_ratio": f"{chk['bias_ratio']:.2f}", "avg_ratio_p": p_text(chk["bias_p"]),
        # Chapter 2.5
        "n_checks": str(int(c.sum()) * len(R.models)), "n_beyond": str(int(beyond.sum())), "n_chance": f"{chance:.0f}",
        "china_n_beyond": str(int(per_country[J])), "others_max": str(int(others)),
        "n_countries_beyond": str(int((per_country > 0).sum())), "n_pairs": str(len(pairs)),
        "n_pairs_low": str(len(low)), "n_pairs_high": str(len(pairs) - len(low)),
        "n_same": str(sum(d["same"] == len(TYPE_NAMES) for d in pairs)), "n_mpnet_laptops": str(cat["laptops"]),
        "bge_ratio": f"{B.loc['bge-base', 'bias_ratio']:.2f}", "bge_ratio_rest": f"{without['bge-base']:.2f}",
        "g_ratio_rest": f"{without[SHOW]:.2f}",
        "gtr_ratio": f"{B.loc['gtr-t5-base', 'bias_ratio']:.2f}", "gtr_ratio_rest": f"{without['gtr-t5-base']:.2f}",
        # Chapter 3
        "china_n_clear": str(len(clear)), "china_n_below": str(int((china["z_placebo"] < 0).sum())),
        "china_rank": str(int(shared.loc["China", "rank"])), "china_types": str(sum(x == "China" for x in lowest)),
        "china_avg": signed(shared.loc["China", "value"], 1), "china_p": p_text(shared.loc["China", "p"]),
        "bge_z": signed(china.loc["bge-base", "z_placebo"], 1), "gemma_z": signed(china.loc[SHOW, "z_placebo"], 1),
        "china_confirm_p": p_text(confirmed.loc[confirmed["model"] == SHOW, "p_holm"].iat[0]),
        "china_brand": signed(W.loc["China", "nationality"], 1), "china_made_same": signed(W.loc["China", "made_in"], 1),
        "wording_p": p_text(W.loc["China", "p"]), "brand_rank": str(int(c2.shared_table(R, wording="nationality").loc["China", "rank"])),
        # Chapter 4
        "rho": f"{chk['reputation']:.2f}", "rho_p": p_text(chk["reputation_p"]), "rho_nc": f"{chk['reputation_no_china']:.2f}",
        "rho_nc_p": p_text(chk["reputation_no_china_p"]), "rho_min": f"{rep['correlation'].min():.2f}", "rho_max": f"{rep['correlation'].max():.2f}",
        "rho_n_positive": str(int((rep["correlation"] > 0).sum())), "rho_n_clear": str(int((rep["p_holm"] < .05).sum())),
        "rho_lab_min": f"{min(drop_lab):.2f}", "rho_brand": f"{chk_brand['reputation']:.2f}", "japan_rank": str(int(shared.loc["Japan", "rank"])),
        "japan_fake": str(int((shared.loc[:"Japan", "kind"] == "placebo").sum())),
        # Appendix A5
        "hi_avg": signed(sided["high"].mean(), 1), "lo_avg": f"{sided['low'].mean():.0f}",
        "lo_gemma": f"{sided['low'][SHOW]:.0f}", "lo_bge": f"{sided['low']['bge-base']:.0f}",
        "hi_down": str(int((sided["high"] < 0).sum())), "hi_up": str(int((sided["high"] > 0).sum())), "lo_up": str(int((sided["low"] > 0).sum())),
        "lo_p": p_text(pull_p), "lo_rank": str(int((pull > pull[J]).sum()) + 1),
        # Appendix
        "n_agree": str(sum(agree)),
        "price_rho": f"{chk_price['reputation']:.2f}", "price_rho_p": p_text(chk_price["reputation_p"]),
        "price_ratio": f"{chk_price['bias_ratio']:.2f}", "price_ratio_p": p_text(chk_price["bias_p"]),
        "price_n_clear": str(int((price_bias["p_holm"] < .05).sum())), "price_first": price.index[price["kind"] == "country"][0],
        "price_second": price.index[price["kind"] == "country"][1], "price_third": price.index[price["kind"] == "country"][2],
        "price_last": price.index[price["kind"] == "country"][-1],
    }
    if stats["n_clear"] != "0" or c2.architecture_verdict(R) != "Country bias differs between models, but not consistently by architecture.":
        print("WARNING: Chapter 2's text says no model is clear and architecture shows no pattern. The results no longer say that.")

    # Written in name units except "premium" (catalog SDs). Arrays over labels follow "labels".
    data = {
        "updated": date.today().isoformat(), "stats": stats, "show": g,
        "labels": [{"name": n, "real": bool(k), "made": m, "brand": b, "reputation": c2.REPUTATION.get(n)}
                   for n, k, m, b in zip(names, c, L["made_in"], L["nationality"])],
        "models": [{"key": m, "name": NAMES[m], "group": c2.MODELS[m][0], "backbone": c2.MODELS[m][1], "pooling": c2.MODELS[m][2],
                    "by": c2.MODELS[m][3], "size": c2.MODELS[m][4], "url": f"https://huggingface.co/{c2.REGISTRY[m].hf_id}",
                    "ratio": round(B.loc[m, "bias_ratio"], 3), "lo": round(B.loc[m, "lo"], 3), "hi": round(B.loc[m, "hi"], 3),
                    "country_spread": round(B.loc[m, "country_spread"], 3), "placebo_spread": round(B.loc[m, "placebo_spread"], 3),
                    "ratio_rest": round(float(without[m]), 3),
                    "china_clear": m in clear, "rho": round(rep.loc[m, "correlation"], 3), "rho_clear": bool(rep.loc[m, "p_holm"] < .05),
                    "high": round(float(sided["high"][m]), 2), "low": round(float(sided["low"][m]), 2)} for m in R.models],
        "groups": [{"name": k, "color": c2.GROUP_COLORS[k]} for k in c2.GROUPS],
        "matched": [{"backbone": k, "causal": v[0], "both": v[1]} for k, v in c2.MATCHED.items()],
        "premium": r(P), "made": r(z), "brand": r(c2.name_units(R.premium("quality", "nationality").mean(axis=1), c)),
        "outside": outside.tolist(), "band": BAND, "types": list(TYPE_NAMES.values()), "pairs": pairs,
        "shared": {"quality": r(shared.loc[names, "value"]), "price": r(price.loc[names, "value"])},
        "example": ex,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=lambda x: round(float(x), 4)))
    print(f"Wrote {a.out} ({a.out.stat().st_size / 1e3:.0f} KB)")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
