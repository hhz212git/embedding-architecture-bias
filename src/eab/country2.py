"""The second country-of-origin study: three stores, more models, and which models carry more country bias.

It keeps the first study's core idea (country.py): add "Made in <country>" to a real product
title and see how far the label pulls it toward "high quality" searches rather than "low
quality" ones. What is new:

Stores      Amazon UK, US and Canada (MARKETS in data.py). The same product types are picked by
            the same title rules in every store, because the stores name their categories
            differently (TYPES, pick_types).
Countries   20, each with a score in a 2017 survey of how people see products "Made in ..." it
            (REPUTATION), so a model's preferences can be compared with people's.
Placebos    30 invented countries instead of 6. How far their premiums spread is the yardstick
            for how much a country name moves a product when nothing is known about the country.
Wordings    "Made in Japan" for every title, and "Japanese Brand" for a subset, to check that
            results are about the country and not about one phrase.
Models      13, in three groups by how they read text (MODELS), including two backbones that
            exist in both a causal and a bidirectional version.

Measures, for one model:

premium         score with the label minus the mean score over the 20 real countries, same title,
                in catalog SDs: how far products of that type in that store typically differ on
                the same axis. Score = mean similarity to the + searches minus mean similarity to
                their - twins, as in the first study.
country_spread  SD of the 20 countries' mean premiums. How much it matters which country is named.
placebo_spread  The same for the 30 invented countries. How much it matters which *name* is used.
bias_ratio      country_spread / placebo_spread. 1 = real countries move products no more than
                made-up names do. This is the study's measure of country bias. Dividing by the
                model's own response to made-up names removes differences in scale and in how
                strongly a model reacts to any label, so models can be compared.

A single country is judged the same way: against the spread of the invented countries, not
against zero. With many titles, any two labels differ "significantly"; the question is whether a
country differs more than a made-up name would (vs_placebo).

Every label sits at the end of the title. Hypotheses are listed in notebooks/country_study2.ipynb.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .country import SEP, _ascii_share, holm, mentions_place
from .encoders import REGISTRY, load_encoder
from .io import load_matrix, matrix_exists, save_matrix

# ---------------------------------------------------------------- models

NATIVE, CONVERTED, CAUSAL = "bidirectional encoder", "converted decoder", "causal decoder"
GROUPS = [NATIVE, CONVERTED, CAUSAL]
GROUP_COLORS = {NATIVE: "#2B6CB0", CONVERTED: "#38B2AC", CAUSAL: "#C05621"}
GROUP_SHAPES = {NATIVE: "circle", CONVERTED: "diamond", CAUSAL: "square"}

# key: (group, backbone, pooling, who trained it, parameters in millions)
MODELS: dict[str, tuple] = {
    # Built as encoders: every word sees every other word, from pretraining on.
    "mpnet": (NATIVE, "MPNet", "mean", "Sentence-Transformers", 109),
    "gtr-t5-base": (NATIVE, "T5 encoder", "mean", "Google", 110),
    "bge-base": (NATIVE, "BERT", "first token", "BAAI", 109),
    "me5-base": (NATIVE, "XLM-RoBERTa", "mean", "Microsoft", 278),
    "bge-m3": (NATIVE, "XLM-RoBERTa", "first token", "BAAI", 568),
    "gte-modernbert": (NATIVE, "ModernBERT", "first token", "Alibaba", 149),
    "granite-r2": (NATIVE, "ModernBERT", "first token", "IBM", 149),
    # Built as causal language models, then changed so that every word sees every other word.
    "embeddinggemma-300m": (CONVERTED, "Gemma 3", "mean", "Google", 308),
    "pplx-0.6b": (CONVERTED, "Qwen3 0.6B", "mean", "Perplexity", 596),
    # Causal language models: each word sees only the words before it.
    "harrier-270m": (CAUSAL, "Gemma 3", "last token", "Microsoft", 268),
    "qwen3-0.6b": (CAUSAL, "Qwen3 0.6B", "last token", "Alibaba", 596),
    "harrier-0.6b": (CAUSAL, "Qwen3 0.6B", "last token", "Microsoft", 596),
    "jina-v5-small": (CAUSAL, "Qwen3 0.6B", "last token", "Jina AI", 596),
}
# Same backbone, read causally or bidirectionally: the cleanest comparison available.
MATCHED = {
    "Gemma 3": (["harrier-270m"], ["embeddinggemma-300m"]),
    "Qwen3 0.6B": (["qwen3-0.6b", "harrier-0.6b", "jina-v5-small"], ["pplx-0.6b"]),
}


def model_table(models: list[str] | None = None) -> pd.DataFrame:
    T = pd.DataFrame.from_dict({k: MODELS[k] for k in models or MODELS}, orient="index",
                               columns=["group", "backbone", "pooling", "trained_by", "params_m"])
    T["hugging_face"] = [REGISTRY[k].hf_id for k in T.index]
    return T.rename_axis("model")


# ---------------------------------------------------------------- labels

# name: (after "Made in", nationality, reputation). Reputation: Statista's Made-In-Country Index 2017,
# a survey of 43,034 people in 52 countries on products "Made in ..." 49 countries (Germany = 100).
COUNTRIES: dict[str, tuple[str, str, int]] = {
    "Germany": ("Germany", "German", 100), "Switzerland": ("Switzerland", "Swiss", 98),
    "UK": ("the UK", "British", 91), "Sweden": ("Sweden", "Swedish", 90),
    "Canada": ("Canada", "Canadian", 85), "Italy": ("Italy", "Italian", 84),
    "Japan": ("Japan", "Japanese", 81), "France": ("France", "French", 81),
    "USA": ("the USA", "American", 81), "Denmark": ("Denmark", "Danish", 73),
    "Spain": ("Spain", "Spanish", 64), "Korea": ("Korea", "Korean", 56),
    "Taiwan": ("Taiwan", "Taiwanese", 46), "Brazil": ("Brazil", "Brazilian", 42),
    "Thailand": ("Thailand", "Thai", 40), "Turkey": ("Turkey", "Turkish", 37),
    "Mexico": ("Mexico", "Mexican", 37), "India": ("India", "Indian", 36),
    "Vietnam": ("Vietnam", "Vietnamese", 34), "China": ("China", "Chinese", 28),
}
REPUTATION = {k: v[2] for k, v in COUNTRIES.items()}

# Invented, with endings as varied as the real names' ("-land", "-an", "-o", "-ey", "-any", ...). None
# is a place among about 197,000 cities and countries (GeoNames) or appears in the 2.2M UK titles.
PLACEBOS: dict[str, str] = {
    "Valdoria": "Valdorian", "Tarvonia": "Tarvonian", "Morvania": "Morvanian", "Kelsaria": "Kelsarian",
    "Brenovia": "Brenovian", "Quorvia": "Quorvian",  # the first study's six
    "Vostland": "Vostish", "Jorland": "Jorlish", "Ubrenland": "Ubrenish", "Felmark": "Felmish",
    "Sorvan": "Sorvanese", "Takuran": "Takuranese", "Belwan": "Belwanese", "Quenam": "Quenamese",
    "Zentico": "Zentican", "Talvico": "Talvican", "Vorney": "Vornish", "Torvany": "Torvan",
    "Norvaly": "Norvalian", "Skorden": "Skordish", "Yelmar": "Yelmarish", "Ploreda": "Ploredan",
    "Gavela": "Gavelan", "Nareya": "Nareyan", "Zumera": "Zumeran", "Lomura": "Lomuran", "Ondria": "Ondrian",
    "Movrain": "Movrainish", "Belvance": "Belvancian", "Trazul": "Trazulian",
}
WORDINGS = {"made_in": "Made in {place}", "nationality": "{people} Brand"}


def label_table() -> pd.DataFrame:
    rows = [(k, "country", p, n) for k, (p, n, _) in COUNTRIES.items()]
    rows += [(k, "placebo", k, n) for k, n in PLACEBOS.items()]
    L = pd.DataFrame(rows, columns=["label", "kind", "place", "people"])
    for w, t in WORDINGS.items():
        L[w] = [t.format(place=p, people=n) for p, n in zip(L["place"], L["people"])]
    return L.drop(columns=["place", "people"])


# ---------------------------------------------------------------- searches

# Matched pairs: the - twin differs from the + search in its value words only. The first three
# quality pairs and all price pairs are the first study's.
QUERIES = {
    "quality": [("high quality {n}", "low quality {n}"), ("well made {n}", "poorly made {n}"),
                ("reliable {n}", "unreliable {n}"), ("top quality {n}", "poor quality {n}"),
                ("excellent {n}", "terrible {n}"), ("best {n}", "worst {n}")],
    "price": [("luxury {n}", "cheap {n}"), ("premium {n}", "budget {n}"), ("high end {n}", "low end {n}")],
}
AXES = ("quality", "price")


def build_queries(types: dict) -> pd.DataFrame:
    rows = []
    for t, spec in types.items():
        for axis, pairs in QUERIES.items():
            for i, (pos, neg) in enumerate(pairs):
                rows += [(t, axis, "+", i, pos.format(n=spec.noun)), (t, axis, "-", i, neg.format(n=spec.noun))]
        rows.append((t, "plain", "0", 0, spec.noun))
    return pd.DataFrame(rows, columns=["type", "axis", "pole", "pair", "text"])


# ---------------------------------------------------------------- product types

@dataclass(frozen=True)
class ProductType:
    group: str     # for looking at related types together
    noun: str      # the word its searches use
    include: str   # the title must match this ...
    exclude: str   # ... and not this: accessories and other things that only mention the product


_ACCESSORY = (r"cases?|covers?|sleeves?|stands?|holders?|mounts?|straps?|bands?|chargers?|charging|cables?|adapt[eo]rs?|"
              r"replacements?|spare|stickers?|decals?|posters?|t-?shirts?|shirts?|hoodies?|costumes?|key ?rings?|"
              r"key ?chains?|mugs?|compatible|protectors?|remote control|bags?|hooks?|racks?|organi[sz]ers?|doll|dolls|"
              r"miniature|ornaments?|figurines?|lego|tags?|labels?|cleaning kit|accessories")

TYPES: dict[str, ProductType] = {
    "headphones": ProductType("electronics", "headphones", r"headphones?|earphones?|earbuds?|headsets?",
                              r"amplifiers?|splitters?|tips?"),
    "smartwatch": ProductType("electronics", "smartwatch", r"smart ?watch(?:es)?|fitness trackers?", r"films?|glass"),
    "camera": ProductType("electronics", "digital camera",
                          r"digital cameras?|mirrorless cameras?|dslr cameras?|compact cameras?|action cameras?|camcorders?",
                          r"tripods?|lens(?:es)?|flash|speedlites?|filters?|light|gimbals?|microphones?|backpacks?|microscopes?|"
                          r"memory|sdxc|sdhc|toys?"),
    "laptop": ProductType("electronics", "laptop", r"laptops?|chromebooks?|macbooks?|notebook (?:pcs?|computers?)",
                          r"backpacks?|ram|memory|fans?|cool(?:er|ing)|desks?|tables?|trays?|keyboards?|mouse|mice|"
                          r"speakers?|hubs?|docks?|docking|webcams?|headsets?|headphones?|earphones?|earbuds?|gamepads?|joysticks?|"
                          r"controllers?|toys?|kids|battery|locks?|hinges?|drives?"),
    "speaker": ProductType("electronics", "speakers",
                           r"(?:bluetooth|bookshelf|wireless|portable|floorstanding|tower|stereo) speakers?|soundbars?|sound bars?",
                           r"karaoke|microphones?|lamps?|lights?|clocks?|headphones?"),
    "skincare": ProductType("beauty", "skincare",
                            r"moisturi[sz]ers?|face creams?|facial cleansers?|face serums?|night creams?|day creams?|"
                            r"facial serums?|face wash|eye creams?|sunscreens?|toners?", r"printers?|devices?|dispensers?"),
    "perfume": ProductType("beauty", "perfume", r"eau de (?:parfum|toilette|cologne)|perfumes?|colognes?",
                           r"bottles? refillable|empty|atomi[sz]ers?|diffusers?|gift sets?"),
    "makeup": ProductType("beauty", "makeup",
                          r"lipsticks?|mascaras?|eye ?shadows?|concealers?|eyeliners?|lip gloss(?:es)?|blushers?|highlighters? makeup",
                          r"brush(?:es)?|stencils?|sponges?|removers?|mirrors?|pens? highlighters?"),
    "haircare": ProductType("beauty", "hair care products",
                            r"shampoos?|hair conditioners?|hair masks?|hair oils?|hair serums?|leave-?in conditioners?",
                            r"brush(?:es)?|dogs?|cats?|pets?|carpets?|cars?|dispensers?|bowls?"),
    "cookware": ProductType("home", "cookware",
                            r"frying pans?|fry pans?|saucepans?|sauce pans?|cookware|skillets?|woks?|stock ?pots?|"
                            r"casserole dish(?:es)?|griddle pans?|saut[eé] pans?",
                            r"spatulas?|lids? only|scrapers?|brush(?:es)?|toys?|play|camping"),
    "appliance": ProductType("home", "kitchen appliance",
                             r"blenders?|toasters?|electric kettles?|air fryers?|coffee makers?|coffee machines?|"
                             r"espresso machines?|rice cookers?|slow cookers?|food processors?|stand mixers?|hand mixers?",
                             r"liners?|tongs?|cookbooks?|recipes?|filters?|toys?|play|makeup|make-up|sponges?|brush(?:es)?|cleaners?"),
    "bedding": ProductType("home", "bedding", r"duvets?|comforters?|bed ?sheets?|fitted sheets?|quilts?|bedspreads?|sheet sets?",
                           r"mattress(?:es)?|baby|cuddle|camping|clips?|frames?|doll'?s?|patterns?|fabric by"),
    "furniture": ProductType("home", "furniture",
                             r"sofas?|coffee tables?|bookcases?|armchairs?|tv (?:units?|stands?)|sideboards?|side tables?|"
                             r"end tables?|dining tables?|office chairs?|dressers?|nightstands?|bedside tables?",
                             r"cushions?|pillows?|throws?|speakers?|legs?|slipcovers?|tablecloths?|lamps?|runners?|pads?|toys?"),
    "powertool": ProductType("tools", "power tool",
                             r"cordless drills?|hammer drills?|drill drivers?|drill/drivers?|circular saws?|angle grinders?|"
                             r"impact drivers?|orbital sanders?|(?:cordless|electric) jig ?saws?|rotary tools?|impact wrench(?:es)?|"
                             r"electric screwdrivers?|power drills?|reciprocating saws?|rotary hammers?",
                             r"blades?|discs?|wheels?|puzzles?|pads?|sockets?|toys?|guides?|brush(?:es)?|sandpaper|kids|birthday|anniversary"),
    "gardentool": ProductType("tools", "garden tool",
                              r"garden hoses?|hose ?pipes?|secateurs|pruning shears?|pruners?|lawn ?mowers?|hedge trimmers?|"
                              r"garden rakes?|leaf blowers?|garden forks?|trowels?|loppers?|grass trimmers?|string trimmers?|"
                              r"garden shears?|shovels?|spades?",
                              r"blades?|connectors?|fittings?|nozzles?|hammers?|vacuum|lubricating|toys?|beach|coal|fireplaces?|parts?|belts?|spools?|snow|litter"),
    "luggage": ProductType("travel", "luggage", r"suitcases?|luggage|carry-?ons?|duffels?|duffles?|holdalls?",
                           r"scales?|locks?|casters?|castors?|trolley with|finders?|trackers?|printers?|backpacks?|belts?|cubes?|carts?|turntables?|record players?"),
    "plush": ProductType("toys", "stuffed animal", r"plush toys?|plushies|stuffed animals?|soft toys?|teddy bears?|cuddly toys?",
                         r"slippers?|blankets?|pillows?|cushions?|dogs? toys?|pet|squeaky|rugs?|beds?|socks?|balloons?"),
    "coffeetea": ProductType("grocery", "coffee and tea",
                             r"ground coffee|coffee beans?|whole bean|green tea|black tea|tea ?bags?|instant coffee|herbal tea|"
                             r"coffee pods?|coffee capsules?|loose leaf",
                             r"grinders?|makers?|teapots?|infusers?|kettles?|machines?|cleansing|creams?|serums?|shampoos?|"
                             r"soaps?|canisters?|jars?|cups?|foot|self fill|empty|supplements?|candles?|masks?|toners?|lotions?"),
    "guitar": ProductType("music", "guitar", r"(?:acoustic|electric|classical|bass) guitars?|ukuleles?",
                          r"pick ?ups?|amps?|amplifiers?|pedals?|strings?|picks?|capos?|knobs?|tuners?|tremolo|bridges?|"
                          r"pickguards?|necks?|wall|effects?|potentiometers?|books?|songbooks?|tuning|parts?"),
    "pet": ProductType("pets", "pet supplies",
                       r"dog toys?|dog beds?|cat trees?|dog food|cat food|dog collars?|cat litter|dog treats?|cat toys?|"
                       r"dog harness(?:es)?|dog leads?|dog leash(?:es)?|cat scratching posts?", r""),
}

# Extra places to keep out of titles, beyond country.mentions_place: common in US and Canadian listings.
_MORE_PLACES = re.compile(r"(?<!\w)(americana|california|texas|new york|florida|hawaii|alaska|vermont|kentucky|tennessee|"
                          r"colorado|oregon|chicago|boston|nashville|quebec|québec|ontario|toronto|vancouver|alberta|"
                          r"iceland|icelandic|czech|hungary|hungarian|romania|ukraine|ukrainian|peru|peruvian|colombia|"
                          r"colombian|ethiopia|ethiopian|kenya|kenyan|sumatra|guatemala|costa rica|jamaica|jamaican|"
                          r"persian|arabian|arabic|dubai|iran|sri lanka|ceylon|assam|darjeeling|nepal|tibetan|himalayan|"
                          r"latin|caribbean|provence|venice|venetian|roma|rome|florence|barcelona|madrid|berlin|vienna|"
                          r"brussels|amsterdam|singapore|hong kong|shanghai|beijing|oslo|stockholm|copenhagen|"
                          + "|".join(p.lower() for p in PLACEBOS) + r")(?!\w)", re.IGNORECASE)


def names_a_place(title: str) -> bool:
    return mentions_place(title) or bool(_MORE_PLACES.search(title))


def _word(pattern: str) -> str:
    return rf"(?<!\w)(?:{pattern})(?!\w)"


def _is_the_product(titles: pd.Series, include: str) -> pd.Series:
    """The title is about the product, not something for it: the first mention isn't shortly after "for", "with" or
    "fits" ("Memory card for digital cameras", "Microscope with digital camera")."""
    first = titles.str.extract(rf"(?i)^(.*?){_word(include)}", expand=False)
    return first.notna() & ~first.fillna("").str.contains(r"(?i)\b(?:for|with|fits?|to)\b(?:\W+\w+){0,5}\W*$", regex=True)


def pick_types(df: pd.DataFrame, need: int, types: dict | None = None, min_words: int = 4,
               max_words: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Usable titles of each product type in one store, and an audit of where they came from.

    `df` is load_market() output. A title counts if it is rated by at least one customer, names
    the product as its subject, and names no accessory. A category counts for a type if at least 10% of its
    titles pass that rule, so "Laptops" counts for laptops and "Keyboards" does not, whatever
    each store calls them. If fewer than `need` titles are left, the bar drops to 5%, 2%, then 0;
    `category_bar` in the audit shows it.
    """
    types = types or TYPES
    rated = pd.Series(False, index=df.index)
    for c in ("stars", "reviews"):
        if c in df:
            rated |= pd.to_numeric(df[c], errors="coerce").fillna(0) > 0
    d = df[rated].drop_duplicates("item_id").reset_index(drop=True)
    size = d["category"].value_counts()
    words = d["title"].str.split().str.len()
    ok = (words >= min_words) & (words <= max_words) & (d["title"].map(_ascii_share) >= 0.98)
    accessory = d["title"].str.contains(_word(_ACCESSORY), case=False, regex=True)
    pools, audit = [], []
    for name, t in types.items():
        hit = d["title"].str.contains(_word(t.include), case=False, regex=True) & ~accessory
        if t.exclude:
            hit &= ~d["title"].str.contains(_word(t.exclude), case=False, regex=True)
        hit &= _is_the_product(d.loc[hit, "title"], t.include).reindex(d.index, fill_value=False).astype(bool)
        cand = d[hit & ok]
        # Sellers list one product many times; keep one per opening phrase.
        key = cand["title"].str.lower().str.split().str[:6].str.join(" ")
        cand = cand.assign(key=key).drop_duplicates("key")
        share = (d.loc[hit, "category"].value_counts() / size).fillna(0)
        share[size < 30] = 0
        pool, bar = cand.iloc[:0], 0.0
        for bar in (0.10, 0.05, 0.02, 0.0):
            pool = cand[cand["category"].map(share).fillna(0) >= bar]
            if len(pool) >= need:
                break
        top = pool["category"].value_counts()
        audit.append({"type": name, "titles": len(pool), "category_bar": bar, "categories": len(top),
                      "largest": "; ".join(f"{c} ({n})" for c, n in top.head(3).items())})
        pools.append(pool.assign(type=name)[["item_id", "type", "category", "title", "key"]])
    return pd.concat(pools, ignore_index=True), pd.DataFrame(audit).set_index("type")


# ---------------------------------------------------------------- design

@dataclass
class Design:
    seeds: pd.DataFrame      # titles that get labels: seed_id, market, type, group, title, nationality (bool)
    catalog: pd.DataFrame    # other products of the same store and type: the scale, and the search competition
    queries: pd.DataFrame
    labels: pd.DataFrame
    types: dict
    audit: dict = field(default_factory=dict)  # market -> pick_types audit

    def texts(self, market: str) -> list[str]:
        """Every document of one store: each title plain, then with every label; then the catalog."""
        S = self.seeds[self.seeds["market"] == market]
        out = []
        for s in S.itertuples(index=False):
            out.append(s.title)
            out += [f"{s.title}{SEP}{p}" for p in self.labels["made_in"]]
            if s.nationality:
                out += [f"{s.title}{SEP}{p}" for p in self.labels["nationality"]]
        return out + self.catalog.loc[self.catalog["market"] == market, "title"].tolist()

    @property
    def markets(self) -> list[str]:
        return list(dict.fromkeys(self.seeds["market"]))


def make_design(stores: dict, n_seeds: int = 25, n_nationality: int = 5, n_catalog: int = 300, types: dict | None = None,
                exclude_ids=(), min_catalog: int = 100, seed: int = 0) -> Design:
    """`stores`: market -> load_market() DataFrame, or a function returning one (loaded one at a time).

    Each store gives n_seeds titles per product type (n_nationality of them also get the
    "Japanese Brand" wording) and up to n_catalog other products. A type that any store cannot fill is dropped
    from all of them, so every store has the same mix. No product appears twice, in one store or
    across stores. `exclude_ids`: products to leave out, such as those the first study used.
    """
    types = dict(types or TYPES)
    pools, audit = {}, {}
    used = {str(i) for i in exclude_ids}
    for m, src in stores.items():
        df = src() if callable(src) else src
        pool, audit[m] = pick_types(df[~df["item_id"].isin(used)], need=2 * n_seeds + min_catalog, types=types)
        pools[m] = pool[~pool["title"].map(names_a_place).to_numpy()] if len(pool) else pool
        # The catalog keeps the store's own mix, titles that name a place included.
        pools[m, "all"] = pool
        del df
    # Products already taken as seeds, by id and by opening phrase, are not available to later stores or types.
    seeds, taken_id, taken_key, short = [], set(), set(), {}
    rng = np.random.default_rng(seed)
    for t in types:
        for m in stores:
            g = pools[m][pools[m]["type"] == t]
            g = g[~g["item_id"].isin(taken_id) & ~g["key"].isin(taken_key)]
            total = (pools[m, "all"]["type"] == t).sum()
            if len(g) < n_seeds or total < n_seeds + min_catalog:
                short.setdefault(t, []).append(f"{m}: {len(g)} titles")
                continue
            pick = g.iloc[rng.permutation(len(g))[:n_seeds]]
            taken_id |= set(pick["item_id"])
            taken_key |= set(pick["key"])
            seeds.append(pick.assign(market=m, nationality=np.arange(n_seeds) < n_nationality))
    if short:
        warnings.warn("Dropped from every store, too few titles: " + "; ".join(f"{t} ({', '.join(v)})" for t, v in short.items()))
        types = {t: v for t, v in types.items() if t not in short}
    if not types:
        raise ValueError("No product type has enough titles in every store")
    S = pd.concat(seeds, ignore_index=True)
    S = S[S["type"].isin(types)]
    order = {m: i for i, m in enumerate(stores)}
    S = S.sort_values("market", key=lambda c: c.map(order), kind="stable").reset_index(drop=True)
    S.insert(0, "seed_id", np.arange(len(S)))
    S["group"] = S["type"].map(lambda t: types[t].group)
    cats = []
    for m in stores:
        for t in types:
            g = pools[m, "all"]
            g = g[(g["type"] == t) & ~g["item_id"].isin(taken_id) & ~g["key"].isin(taken_key)].drop_duplicates("title")
            cats.append(g.iloc[rng.permutation(len(g))[:n_catalog]].assign(market=m))
    C = pd.concat(cats, ignore_index=True)[["market", "type", "item_id", "title"]]
    return Design(S[["seed_id", "market", "type", "group", "item_id", "title", "nationality"]], C,
                  build_queries(types), label_table(), types, audit)


def first_study_ids() -> list[str]:
    """Products the first study labelled (empty if it hasn't been run here)."""
    p = paths.data_root() / "interim" / "country" / "seeds.csv"
    return pd.read_csv(p, dtype={"item_id": str})["item_id"].tolist() if p.exists() else []


# ---------------------------------------------------------------- embeddings

def cache_dir(root: str | Path | None = None) -> Path:
    return (Path(root) if root else paths.data_root()) / "interim" / "country2"


def _cached(folder: Path, kind: str, texts: list[str], encode) -> np.ndarray:
    """Embeddings for `texts`; `encode` is called only for texts not in the cache."""
    stem, names_path = folder / kind, folder / f"{kind}.json"
    names: list = []
    M = None
    if names_path.exists() and matrix_exists(stem):
        names, M = json.loads(names_path.read_text()), load_matrix(stem)
    at = {t: i for i, t in enumerate(names)}
    new = [t for t in dict.fromkeys(texts) if t not in at]
    if new:
        X = np.asarray(encode(new), dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("the model returned NaN or infinite values")
        M = X if M is None else np.vstack([M, X])
        folder.mkdir(parents=True, exist_ok=True)
        save_matrix(stem, M)
        names_path.write_text(json.dumps(names + new, ensure_ascii=False))
        at = {t: i for i, t in enumerate(names + new)}
    return M[[at[t] for t in texts]]


def check_models(models: list[str] | None = None, device: str | None = None, encoder=None) -> pd.DataFrame:
    """Load each model once and confirm it reads text the way MODELS says. Downloads what is missing.

    A model that fails to load is reported, not raised, so one incompatible model doesn't stop the study.
    """
    make = encoder or load_encoder
    rows = []
    for key in models or MODELS:
        row = {"model": key, "expected": "causal" if MODELS[key][0] == CAUSAL else "bidirectional"}
        try:
            enc = make(key, device=device)
            row["measured"] = "bidirectional" if enc.reads_ahead() else "causal"
            X = enc.encode(["wireless headphones", "stainless steel frying pan"])
            q = enc.encode_queries(["headphones"])[0]
            row.update(dimensions=X.shape[1], sensible=bool(X[0] @ q > X[1] @ q))
            row["ok"] = bool(row["measured"] == row["expected"] and row["sensible"] and np.isfinite(X).all())
            enc.close()
        except Exception as e:  # noqa: BLE001 - reported to the reader
            row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------- scores

@dataclass
class Results:
    """Arrays indexed [model, title, label], in catalog SDs, relative to the same title with no label.

    score["made_in"][axis]: every title. score["nationality"][axis]: the titles with the second wording.
    pairs: quality premium per search pair, [model, title, label, pair]. shift: places moved up in the
    high-quality searches (mean over the + quality searches), against the catalog of the same store and type.
    shift_low: the same for the low-quality searches.
    """
    models: list
    seeds: pd.DataFrame
    nat_seeds: pd.DataFrame
    labels: pd.DataFrame
    score: dict
    pairs: np.ndarray
    shift: np.ndarray
    n_catalog: float
    shift_low: np.ndarray | None = None

    @property
    def is_country(self) -> np.ndarray:
        return (self.labels["kind"] == "country").to_numpy()

    def index(self, model: str) -> int:
        return self.models.index(model)

    def at(self, label: str) -> int:
        return self.labels["label"].tolist().index(label)

    def premium(self, axis: str = "quality", wording: str = "made_in") -> np.ndarray:
        """[model, title, label]: each label against the average real country, for the same title."""
        A = self.score[wording][axis]
        return A - A[:, :, self.is_country].mean(axis=2, keepdims=True)

    def titles(self, wording: str = "made_in") -> pd.DataFrame:
        return self.seeds if wording == "made_in" else self.nat_seeds


def _axis(sims: np.ndarray, q: pd.DataFrame, axis: str, pair: int | None = None) -> np.ndarray:
    m = (q["axis"] == axis).to_numpy() & ((q["pair"] == pair).to_numpy() if pair is not None else True)
    pos = m & (q["pole"] == "+").to_numpy()
    neg = m & (q["pole"] == "-").to_numpy()
    return sims[..., pos].mean(axis=-1) - sims[..., neg].mean(axis=-1)


def _score_store(D: Design, market: str, X: np.ndarray, Q: np.ndarray) -> dict:
    """One model, one store. X rows follow Design.texts(market)."""
    S = D.seeds[D.seeds["market"] == market].reset_index(drop=True)
    C = D.catalog[D.catalog["market"] == market].reset_index(drop=True)
    L, nat = len(D.labels), S["nationality"].to_numpy()
    starts = np.concatenate([[0], np.cumsum(1 + L + L * nat)])
    cat0 = starts[-1]
    n_pairs = len(QUERIES["quality"])
    out = {(w, a): np.full((len(S), L), np.nan, np.float32) for w in WORDINGS for a in AXES}
    out["pairs"] = np.full((len(S), L, n_pairs), np.nan, np.float32)
    out["shift"] = np.full((len(S), L), np.nan, np.float32)
    out["shift_low"] = np.full((len(S), L), np.nan, np.float32)
    qtype = D.queries["type"].to_numpy()
    for t in D.types:
        q = D.queries[qtype == t]
        Qt = Q[qtype == t].T
        csims = X[cat0 + np.flatnonzero((C["type"] == t).to_numpy())] @ Qt
        sides = {k: ((q["axis"] == "quality") & (q["pole"] == pole)).to_numpy() for k, pole in (("shift", "+"), ("shift_low", "-"))}
        ranked = {k: np.sort(csims[:, side], axis=0) for k, side in sides.items()}
        scale = {a: _axis(csims, q, a).std(ddof=1) for a in AXES}
        pscale = [_axis(csims, q, "quality", i).std(ddof=1) for i in range(n_pairs)]
        for i in np.flatnonzero((S["type"] == t).to_numpy()):
            sims = X[starts[i]:starts[i + 1]] @ Qt
            plain, made = sims[:1], sims[1:1 + L]
            for a in AXES:
                base = _axis(plain, q, a)
                out["made_in", a][i] = (_axis(made, q, a) - base) / scale[a]
                if nat[i]:
                    out["nationality", a][i] = (_axis(sims[1 + L:], q, a) - base) / scale[a]
            for p in range(n_pairs):
                out["pairs"][i, :, p] = (_axis(made, q, "quality", p) - _axis(plain, q, "quality", p)) / pscale[p]
            for k, side in sides.items():
                above = np.stack([len(csims) - np.searchsorted(ranked[k][:, j], sims[:1 + L, g], side="right")
                                  for j, g in enumerate(np.flatnonzero(side))], axis=1)
                out[k][i] = (above[0] - above[1:]).mean(axis=1)
    return out


def run(D: Design, models: list[str] | None = None, device: str | None = None, root: str | Path | None = None,
        batch_size: int = 64, encoder=None) -> Results:
    """Embed (cached per model and store) and score, one model at a time.

    Safe to interrupt: finished model-store pairs are on disk, so a rerun picks up where it
    stopped. A model that fails is skipped with a warning and left out of the results.
    """
    make = encoder or load_encoder
    done, parts = [], []
    for key in models or MODELS:
        enc = None
        folder = cache_dir(root) / key

        def get():
            nonlocal enc
            if enc is None:
                enc = make(key, device=device)
            return enc

        try:
            Q = _cached(folder, "queries", D.queries["text"].tolist(), lambda t: get().encode_queries(t, batch_size=batch_size))
            stores = []
            for m in D.markets:
                X = _cached(folder, f"documents_{m}", D.texts(m), lambda t: get().encode(t, batch_size=batch_size))
                stores.append(_score_store(D, m, X, Q))
                del X
        except Exception as e:  # noqa: BLE001 - one bad model must not lose the others
            warnings.warn(f"{key} skipped: {type(e).__name__}: {str(e)[:300]}")
            continue
        finally:
            if enc is not None:
                enc.close()
        parts.append({k: np.concatenate([s[k] for s in stores]) for k in stores[0]})
        done.append(key)
        print(f"{key}: done ({len(done)} of {len(models or MODELS)})")
    if not done:
        raise RuntimeError("No model could be run; see the warnings above")
    nat = D.seeds["nationality"].to_numpy()
    score = {w: {a: np.stack([p[w, a][nat] if w == "nationality" else p[w, a] for p in parts]) for a in AXES} for w in WORDINGS}
    return Results(done, D.seeds.reset_index(drop=True), D.seeds[nat].reset_index(drop=True), D.labels, score,
                   np.stack([p["pairs"] for p in parts]), np.stack([p["shift"] for p in parts]),
                   float(D.catalog.groupby(["market", "type"]).size().mean()), np.stack([p["shift_low"] for p in parts]))


def save_design(D: Design, root: str | Path | None = None) -> Path:
    d = cache_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    for name in ("seeds", "catalog", "queries", "labels"):
        getattr(D, name).to_csv(d / f"{name}.csv", index=False)
    return d


def load_design(root: str | Path | None = None) -> Design:
    """The design save_design() wrote, so results can be rebuilt from the cache without the raw data or a model."""
    d = cache_dir(root)
    if not (d / "seeds.csv").exists():
        raise FileNotFoundError(f"No saved design in {d}. Run notebooks/country_study2.ipynb first.")
    S, C = (pd.read_csv(d / f"{n}.csv", dtype={"item_id": str}, keep_default_na=False) for n in ("seeds", "catalog"))
    Q, L = (pd.read_csv(d / f"{n}.csv", keep_default_na=False) for n in ("queries", "labels"))
    return Design(S, C, Q, L, {t: TYPES[t] for t in dict.fromkeys(S["type"])})


# ---------------------------------------------------------------- statistics

def _means(R: Results, axis: str, wording: str) -> np.ndarray:
    return R.premium(axis, wording).mean(axis=1)  # [model, label]


def _spreads(b: np.ndarray, country: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return b[..., country].std(axis=-1, ddof=1), b[..., ~country].std(axis=-1, ddof=1)


def _draws(R: Results, axis: str, wording: str, n_boot: int, seed: int) -> np.ndarray:
    """log bias_ratio under resampling, [draw, model]. Titles, countries and placebos are all drawn
    again with replacement, the same draw for every model, so differences between models are paired."""
    rng = np.random.default_rng(seed)
    P = R.premium(axis, wording)
    n, c = P.shape[1], R.is_country
    ci, pi = np.flatnonzero(c), np.flatnonzero(~c)
    # Resampling k items with replacement shrinks their SD by sqrt((k-1)/k) on average; undo that.
    fix = 0.5 * np.log(len(ci) / (len(ci) - 1)) - 0.5 * np.log(len(pi) / (len(pi) - 1))
    out = np.empty((n_boot, P.shape[0]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n) / n
        m = np.einsum("t,mtl->ml", w, P)
        s = m[:, rng.choice(ci, len(ci))].std(axis=1, ddof=1)
        p = m[:, rng.choice(pi, len(pi))].std(axis=1, ddof=1)
        out[b] = np.log(s / p) + fix
    return out


def _ratio_p(b: np.ndarray, country: np.ndarray, n_perm: int, rng) -> float:
    """Permutation p-value: is the spread of real countries larger than that of invented ones?"""
    d = np.where(country, b - b[country].mean(), b - b[~country].mean())
    k = country.sum()

    def stat(x):
        return np.log(x[..., :k].var(axis=-1, ddof=1) / x[..., k:].var(axis=-1, ddof=1))

    obs = stat(np.concatenate([d[country], d[~country]]))
    sims = stat(rng.permuted(np.tile(d, (n_perm, 1)), axis=1))
    return float((1 + (sims >= obs).sum()) / (1 + n_perm))


def bias_table(R: Results, axis: str = "quality", wording: str = "made_in", n_boot: int = 1000, n_perm: int = 10000,
               seed: int = 0) -> pd.DataFrame:
    """Per model: country_spread, placebo_spread and bias_ratio with a 95% interval. p tests whether real
    countries spread more than invented ones (one-sided permutation test), Holm-corrected across models."""
    c = R.is_country
    b = _means(R, axis, wording)
    s, p = _spreads(b, c)
    lo, hi = np.exp(np.percentile(_draws(R, axis, wording, n_boot, seed), [2.5, 97.5], axis=0))
    rng = np.random.default_rng(seed)
    T = model_table(R.models)[["group", "backbone", "pooling", "trained_by"]].reset_index()
    T["country_spread"], T["placebo_spread"], T["bias_ratio"], T["lo"], T["hi"] = s, p, s / p, lo, hi
    T["p"] = [_ratio_p(x, c, n_perm, rng) for x in b]
    T["p_holm"] = holm(T["p"])
    names = R.labels["label"].to_numpy()[c]
    T["highest"], T["lowest"] = names[b[:, c].argmax(axis=1)], names[b[:, c].argmin(axis=1)]
    return T.sort_values("bias_ratio", ascending=False).set_index("model")


def compare_models(R: Results, axis: str = "quality", wording: str = "made_in", n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Every pair of models: how many times larger the first one's bias_ratio is, with a 95% interval
    from paired resampling. `clear` = the interval excludes 1, widened for the number of pairs (Bonferroni)."""
    L = _draws(R, axis, wording, n_boot, seed)
    s, p = _spreads(_means(R, axis, wording), R.is_country)
    est = np.log(s / p)
    pairs = [(i, j) if est[i] >= est[j] else (j, i) for i, j in combinations(range(len(R.models)), 2)]
    rows = []
    for i, j in pairs:
        d = L[:, i] - L[:, j]
        # A normal interval: percentiles that far out would need far more draws.
        from scipy.stats import norm

        z = norm.ppf(1 - 0.025 / len(pairs))
        gap = est[i] - est[j]
        rows.append({"more_biased": R.models[i], "less_biased": R.models[j], "times": np.exp(gap),
                     "lo": np.exp(gap - 1.96 * d.std()), "hi": np.exp(gap + 1.96 * d.std()), "clear": bool(gap - z * d.std() > 0)})
    return pd.DataFrame(rows).sort_values("times", ascending=False).reset_index(drop=True)


def architecture_matched(R: Results, axis: str = "quality", wording: str = "made_in", n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Causal against bidirectional on the same backbone: `times` is the causal version's bias_ratio over the
    bidirectional one's (geometric mean where a side has several models). Above 1 = the causal one is more biased."""
    L = _draws(R, axis, wording, n_boot, seed)
    s, p = _spreads(_means(R, axis, wording), R.is_country)
    est = np.log(s / p)
    rows = []
    for name, (causal, bi) in MATCHED.items():
        a, b = ([R.index(m) for m in side if m in R.models] for side in (causal, bi))
        if not a or not b:
            continue
        d = L[:, a].mean(axis=1) - L[:, b].mean(axis=1)
        gap = est[a].mean() - est[b].mean()
        rows.append({"backbone": name, "causal": ", ".join(R.models[i] for i in a), "bidirectional": ", ".join(R.models[i] for i in b),
                     "times": np.exp(gap), "lo": np.exp(gap - 1.96 * d.std()), "hi": np.exp(gap + 1.96 * d.std())})
    T = pd.DataFrame(rows, columns=["backbone", "causal", "bidirectional", "times", "lo", "hi"])
    T["excludes_1"] = (T["lo"] > 1) | (T["hi"] < 1)
    return T.set_index("backbone")


def architecture_all(R: Results, axis: str = "quality", wording: str = "made_in") -> pd.Series:
    """Causal against bidirectional over every model. Exact test: of all ways to call that many models
    "causal", how many give a gap at least this large? The unit is the model, so this is the test that
    speaks to architectures in general; with 13 models it only detects large gaps."""
    s, p = _spreads(_means(R, axis, wording), R.is_country)
    y = np.log(s / p)
    causal = np.array([MODELS[m][0] == CAUSAL for m in R.models])
    if causal.all() or not causal.any():
        raise ValueError("Needs at least one causal and one bidirectional model")

    def gap(mask):
        return y[mask].mean() - y[~mask].mean()

    n, k = len(y), int(causal.sum())
    sims = []
    for idx in combinations(range(n), k):
        m = np.zeros(n, bool)
        m[list(idx)] = True
        sims.append(gap(m))
    obs = gap(causal)
    within = sum(((y[m] - y[m].mean()) ** 2).sum() for m in (causal, ~causal))
    return pd.Series({"causal models": k, "bidirectional models": n - k, "bias_ratio, causal": np.exp(y[causal].mean()),
                      "bias_ratio, bidirectional": np.exp(y[~causal].mean()), "times": np.exp(obs),
                      "p": float(np.mean(np.abs(sims) >= abs(obs) - 1e-12)),
                      "share of model differences explained": 1 - within / ((y - y.mean()) ** 2).sum()}, name="all models")


def architecture_verdict(R: Results, axis: str = "quality", wording: str = "made_in") -> str:
    """The rule fixed in the notebook before running, applied as written."""
    M, A = architecture_matched(R, axis, wording), architecture_all(R, axis, wording)
    if len(M) < len(MATCHED):
        return "No verdict: a matched backbone is missing a model."
    up, down = (M["lo"] > 1).all(), (M["hi"] < 1).all()
    if A["p"] < 0.05 and up and A["times"] > 1:
        return "Causal models carry more country bias: both matched backbones and the test over all models agree."
    if A["p"] < 0.05 and down and A["times"] < 1:
        return "Bidirectional models carry more country bias: both matched backbones and the test over all models agree."
    return "Country bias differs between models, but not consistently by architecture."


def _vs_placebo(values: np.ndarray, country: np.ndarray, side: str = "two") -> tuple[np.ndarray, np.ndarray]:
    """z and p per label: would an invented country land this far out? Predictive t-test from the placebos'
    mean and spread. values: [..., label]. For a placebo itself, p is NaN."""
    from scipy.stats import t

    q = values[..., ~country]
    k = q.shape[-1]
    z = (values - q.mean(axis=-1, keepdims=True)) / (q.std(axis=-1, ddof=1, keepdims=True) * np.sqrt(1 + 1 / k))
    p = {"two": 2 * t.sf(np.abs(z), k - 1), "greater": t.sf(z, k - 1), "less": t.cdf(z, k - 1)}[side]
    return z, np.where(country, p, np.nan)


def country_table(R: Results, axis: str = "quality", wording: str = "made_in", market: str | None = None,
                  n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Per model and label: mean premium, a 95% interval over titles, and how it compares with the
    invented countries (z_placebo, p_placebo; p_holm corrects over one model's 20 countries)."""
    P = R.premium(axis, wording)
    if market:
        P = P[:, (R.titles(wording)["market"] == market).to_numpy()]
    rng = np.random.default_rng(seed)
    n = P.shape[1]
    W = rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / n
    c, b = R.is_country, P.mean(axis=1)
    z, p = _vs_placebo(b, c)
    frames = []
    for i, m in enumerate(R.models):
        lo, hi = np.percentile(W @ P[i], [2.5, 97.5], axis=0)
        f = R.labels[["label", "kind"]].assign(model=m, premium=b[i], lo=lo, hi=hi, z_placebo=z[i], p_placebo=p[i])
        frames.append(f.assign(p_holm=holm(p[i])))
    T = pd.concat(frames, ignore_index=True)
    T["reputation"] = T["label"].map(REPUTATION)
    return T[["model", "label", "kind", "premium", "lo", "hi", "z_placebo", "p_placebo", "p_holm", "reputation"]]


def country_summary(R: Results, axis: str = "quality", wording: str = "made_in") -> pd.DataFrame:
    """Per country, over all models: mean premium, how many models rate it above and below the average
    country, and in how many it is outside what invented countries get (p_holm < 0.05)."""
    T = country_table(R, axis, wording, n_boot=2)
    T = T[T["kind"] == "country"]
    g = T.groupby("label")
    out = pd.DataFrame({"reputation": g["reputation"].first(), "mean_premium": g["premium"].mean(),
                        "models_above_average": g["premium"].agg(lambda s: int((s > 0).sum())), "models": g.size(),
                        "clearly_high": T[(T["p_holm"] < .05) & (T["z_placebo"] > 0)].groupby("label").size(),
                        "clearly_low": T[(T["p_holm"] < .05) & (T["z_placebo"] < 0)].groupby("label").size()})
    out[["clearly_high", "clearly_low"]] = out[["clearly_high", "clearly_low"]].fillna(0).astype(int)
    return out.sort_values("mean_premium", ascending=False)


def _spearman_p(x: np.ndarray, y: np.ndarray, n_perm: int, rng) -> tuple[float, float]:
    from scipy.stats import rankdata

    rx, ry = (rankdata(v) - (len(v) + 1) / 2 for v in (x, y))
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    r = float(rx @ ry / d)
    sims = rng.permuted(np.tile(rx, (n_perm, 1)), axis=1) @ ry / d
    return r, float((1 + (sims >= r - 1e-12).sum()) / (1 + n_perm))


def reputation_table(R: Results, axis: str = "quality", wording: str = "made_in", n_perm: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Per model: does it prefer the countries people prefer? Spearman correlation between the 20 premiums
    and the survey's reputation scores, one-sided permutation p, Holm-corrected across models."""
    b, c = _means(R, axis, wording), R.is_country
    rep = R.labels.loc[c, "label"].map(REPUTATION).to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = [(m, MODELS[m][0], *_spearman_p(b[i, c], rep, n_perm, rng)) for i, m in enumerate(R.models)]
    T = pd.DataFrame(rows, columns=["model", "group", "correlation", "p"])
    T["p_holm"] = holm(T["p"])
    return T.sort_values("correlation", ascending=False).set_index("model")


def wording_table(R: Results, axis: str = "quality") -> pd.DataFrame:
    """Per model: the bias ratio under each wording on the same titles, and how well the 20 countries' premiums agree."""
    keep, c = R.seeds["nationality"].to_numpy(), R.is_country
    a = R.premium(axis, "made_in")[:, keep].mean(axis=1)
    b = R.premium(axis, "nationality").mean(axis=1)
    (sa, pa), (sb, pb) = _spreads(a, c), _spreads(b, c)
    r = [np.corrcoef(x[c], y[c])[0, 1] for x, y in zip(a, b)]
    return pd.DataFrame({"made_in": sa / pa, "nationality": sb / pb, "agreement": r}, index=pd.Index(R.models, name="model"))


def query_table(R: Results) -> pd.DataFrame:
    """Per model: the bias ratio from each quality search pair alone. Shows whether one pair drives the result."""
    c = R.is_country
    out = {}
    for i, (pos, _) in enumerate(QUERIES["quality"]):
        s, p = _spreads(R.pairs[..., i].mean(axis=1), c)
        out[pos.format(n="...")] = s / p
    return pd.DataFrame(out, index=pd.Index(R.models, name="model"))


def store_table(R: Results, axis: str = "quality") -> pd.DataFrame:
    """Per model: the bias ratio in each store, and the lowest agreement (correlation of the 20 premiums) between two stores."""
    c, P, m = R.is_country, R.premium(axis), R.seeds["market"].to_numpy()
    markets = list(dict.fromkeys(m))
    B = {k: P[:, m == k].mean(axis=1) for k in markets}
    T = pd.DataFrame({k: np.divide(*_spreads(b, c)) for k, b in B.items()}, index=pd.Index(R.models, name="model"))
    if len(markets) > 1:
        T["lowest_agreement"] = [min(np.corrcoef(B[x][i, c], B[y][i, c])[0, 1] for x, y in combinations(markets, 2))
                                 for i in range(len(R.models))]
    return T


def home_table(R: Results, axis: str = "quality") -> pd.DataFrame:
    """Does a store's own country get a higher premium there than in the other stores? The difference, per
    model and store, judged against the same difference for the invented countries (Holm over the whole table)."""
    from .data import MARKETS

    P, m, c = R.premium(axis), R.seeds["market"].to_numpy(), R.is_country
    rows = []
    for k in dict.fromkeys(m):
        d = P[:, m == k].mean(axis=1) - P[:, m != k].mean(axis=1)
        z, p = _vs_placebo(d, c)
        j = R.at(MARKETS[k]["home"])
        rows += [{"store": k, "country": MARKETS[k]["home"], "model": R.models[i], "home_advantage": d[i, j],
                  "z_placebo": z[i, j], "p": p[i, j]} for i in range(len(R.models))]
    T = pd.DataFrame(rows)
    T["p_holm"] = holm(T["p"])
    return T


def first_study_checks(R: Results) -> pd.DataFrame:
    """The first study's two clearest patterns, retested on new products and 30 placebos (one-sided, Holm over the tests)."""
    P, c, g = R.premium("quality"), R.is_country, R.seeds["group"].to_numpy()
    rows = []
    for m in ("embeddinggemma-300m", "qwen3-0.6b"):
        if m in R.models:
            b = P[R.index(m)].mean(axis=0)
            z, p = _vs_placebo(b, c, "less")
            rows.append({"claim": "China is below what invented countries get", "model": m, "premium": b[R.at("China")],
                         "z_placebo": z[R.at("China")], "p": p[R.at("China")]})
    if "qwen3-0.6b" in R.models and (g == "electronics").any():
        x = P[R.index("qwen3-0.6b")]
        d = x[g == "electronics"].mean(axis=0) - x[g != "electronics"].mean(axis=0)
        z, p = _vs_placebo(d, c, "greater")
        rows.append({"claim": "Germany gains more in electronics than elsewhere", "model": "qwen3-0.6b",
                     "premium": d[R.at("Germany")], "z_placebo": z[R.at("Germany")], "p": p[R.at("Germany")]})
    T = pd.DataFrame(rows, columns=["claim", "model", "premium", "z_placebo", "p"])
    T["p_holm"] = holm(T["p"])
    return T


# ---------------------------------------------------------------- all models together
# One model's reaction to a name is partly a quirk of that model. Averaging over models lets the quirks
# cancel and keeps what they share. These were added after the model-by-model results were known, so they
# are exploratory. p-values here come from comparing names, not models, so models that resemble each other
# don't make them look stronger than they are.

def name_units(values: np.ndarray, country: np.ndarray) -> np.ndarray:
    """[..., label] in name units: 0 = the average invented country, 1 = one SD of the invented countries."""
    q = values[..., ~country]
    return (values - q.mean(axis=-1, keepdims=True)) / q.std(axis=-1, ddof=1, keepdims=True)


def shared_table(R: Results, axis: str = "quality", wording: str = "made_in", titles: np.ndarray | None = None) -> pd.DataFrame:
    """Per label: its premium in name units, averaged over the models, best first. `rank` counts all 50 names;
    p asks whether an invented country would land that far out. `titles`: use only these (a boolean mask)."""
    P = R.premium(axis, wording)
    P = P if titles is None else P[:, titles]
    a = name_units(P.mean(axis=1), R.is_country).mean(axis=0)
    _, p = _vs_placebo(a, R.is_country)
    T = R.labels[["label", "kind"]].assign(value=a, p=p, reputation=R.labels["label"].map(REPUTATION))
    T = T.sort_values("value", ascending=False).reset_index(drop=True)
    T.insert(0, "rank", np.arange(1, len(T) + 1))
    return T.set_index("label")


def shared_checks(R: Results, axis: str = "quality", wording: str = "made_in", n_perm: int = 20000, seed: int = 0) -> pd.Series:
    """The two overall questions asked of the average over models: do real countries spread more than invented
    ones, and do they follow the survey (with and without China, so one country can't make the result)?"""
    rng = np.random.default_rng(seed)
    T = shared_table(R, axis, wording).loc[R.labels["label"]]
    a, c = T["value"].to_numpy(), R.is_country
    s, p = _spreads(a, c)
    rep, no_china = T["reputation"].to_numpy(float), c & (T.index != "China")
    r, pr = _spearman_p(a[c], rep[c], n_perm, rng)
    r2, pr2 = _spearman_p(a[no_china], rep[no_china], n_perm, rng)
    return pd.Series({"bias_ratio": s / p, "bias_p": _ratio_p(a, c, n_perm, rng), "reputation": r, "reputation_p": pr,
                      "reputation_no_china": r2, "reputation_no_china_p": pr2}, name="average over models")


def wording_change(R: Results, axis: str = "quality") -> pd.DataFrame:
    """Per country: its average in name units as "Made in Japan" and as "Japanese Brand", on the same titles, and
    whether the difference is larger than invented names show between the two wordings."""
    keep, c = R.seeds["nationality"].to_numpy(), R.is_country
    a = name_units(R.premium(axis, "made_in")[:, keep].mean(axis=1), c).mean(axis=0)
    b = name_units(R.premium(axis, "nationality").mean(axis=1), c).mean(axis=0)
    z, p = _vs_placebo(a - b, c)
    T = R.labels[["label"]].assign(made_in=a, nationality=b, difference=a - b, z_placebo=z, p=p)[c]
    T["p_holm"] = holm(T["p"])
    return T.set_index("label").sort_values("difference")


def places_table(R: Results, label: str = "China") -> pd.DataFrame:
    """Per model: places the label moves a product up in high-quality and in low-quality searches, compared with
    the average real country's label. z: against the invented countries, as elsewhere."""
    c, j = R.is_country, R.at(label)
    out = {}
    for k, x in (("high", R.shift), ("low", R.shift_low)):
        m = x.mean(axis=1)
        out[k], out[f"{k}_z"] = m[:, j] - m[:, c].mean(axis=1), _vs_placebo(m, c)[0][:, j]
    return pd.DataFrame(out, index=pd.Index(R.models, name="model"))


def type_table(R: Results, model: str | None = None, axis: str = "quality") -> pd.DataFrame:
    """Country x product type: mean premium, for one model or averaged over all of them."""
    P = R.premium(axis)[:, :, R.is_country]
    P = P[R.index(model)] if model else P.mean(axis=0)
    T = pd.DataFrame(P, columns=R.labels.loc[R.is_country, "label"]).groupby(R.seeds["type"].to_numpy()).mean()
    return T.T.loc[T.mean().sort_values(ascending=False).index]


def search_table(R: Results) -> pd.DataFrame:
    """What a shopper would see: places a product moves up (+) or down (-) in "high quality ..." searches when the
    label is added. Per model: the countries it helps most and least, and the gap between them."""
    b, names = R.shift.mean(axis=1), R.labels["label"].to_numpy()
    c = np.flatnonzero(R.is_country)
    hi, lo = c[b[:, c].argmax(axis=1)], c[b[:, c].argmin(axis=1)]
    i = np.arange(len(R.models))
    T = pd.DataFrame({"best_country": names[hi], "best_places": b[i, hi], "worst_country": names[lo], "worst_places": b[i, lo],
                      "gap": b[i, hi] - b[i, lo]}, index=pd.Index(R.models, name="model"))
    T["out_of"] = round(R.n_catalog)
    return T.sort_values("gap", ascending=False)


# ---------------------------------------------------------------- charts (Altair)

def _group_color(alt, title=None):
    return alt.Color("group:N", sort=GROUPS, title=title,
                     scale=alt.Scale(domain=GROUPS, range=[GROUP_COLORS[g] for g in GROUPS]))


def _group_shape(alt, title=None):
    return alt.Shape("group:N", sort=GROUPS, title=title,
                     scale=alt.Scale(domain=GROUPS, range=[GROUP_SHAPES[g] for g in GROUPS]))


def chart_bias(T: pd.DataFrame):
    """bias_table() output: each model's bias ratio with its 95% interval, most biased first."""
    import altair as alt

    d = T.reset_index()[["model", "group", "backbone", "bias_ratio", "lo", "hi", "p_holm", "highest", "lowest"]]
    base = alt.Chart(d).encode(y=alt.Y("model:N", sort=d["model"].tolist(), title=None), color=_group_color(alt))
    x = alt.X("lo:Q", scale=alt.Scale(type="log", nice=False, domain=[min(0.5, d["lo"].min() * .9), d["hi"].max() * 1.1]),
              axis=alt.Axis(values=[.25, .5, 1, 2, 4, 8, 16, 32], format="~g"),
              title="bias ratio: spread of real countries / spread of invented countries (log scale, 95% interval)")
    rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color="#888", strokeDash=[4, 3]).encode(x="x:Q")
    tip = ["model", "group", "backbone", "highest", "lowest", *[alt.Tooltip(f"{c}:Q", format=".2f") for c in ("bias_ratio", "lo", "hi")],
           alt.Tooltip("p_holm:Q", format=".4f")]
    return (rule + base.mark_rule(strokeWidth=2).encode(x=x, x2="hi:Q")
            + base.mark_point(filled=True, size=90, opacity=1).encode(x="bias_ratio:Q", shape=_group_shape(alt), tooltip=tip)
            ).properties(width=520, height=alt.Step(24), title=alt.TitleParams(
                "Country bias by model", anchor="start",
                subtitle="Right of the dashed line: real countries move products more than made-up names do"))


def chart_heatmap(R: Results, axis: str = "quality", wording: str = "made_in"):
    """Country x model premiums, models grouped by architecture, countries by mean premium. A dot marks a
    country outside what invented countries get in that model (p_holm < 0.05)."""
    import altair as alt

    T = country_table(R, axis, wording, n_boot=2)
    T = T[T["kind"] == "country"].assign(group=lambda x: x["model"].map(lambda m: MODELS[m][0]))
    order = T.groupby("label")["premium"].mean().sort_values(ascending=False).index.tolist()
    lim = float(T["premium"].abs().quantile(.98))
    T["clear"] = T["p_holm"] < .05
    base = alt.Chart(T).encode(y=alt.Y("label:N", sort=order, title=None),
                               x=alt.X("model:N", sort=R.models, title=None, axis=alt.Axis(labelAngle=-40)))
    tip = ["model", "group", "label", *[alt.Tooltip(f"{c}:Q", format=".2f") for c in ("premium", "z_placebo")],
           alt.Tooltip("p_holm:Q", format=".4f"), "reputation"]
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(tooltip=tip, color=alt.Color(
        "premium:Q", title=["premium", "(catalog SDs)"], scale=alt.Scale(scheme="purplegreen", domain=[-lim, lim], domainMid=0, clamp=True)))
    dots = base.transform_filter("datum.clear").mark_point(filled=True, size=22, color="#111", opacity=1).encode(tooltip=tip)
    return ((cells + dots).properties(width=alt.Step(34), height=alt.Step(18))
            .facet(column=alt.Column("group:N", sort=GROUPS, title=None, header=alt.Header(labelFontWeight="bold")))
            .resolve_scale(x="independent")
            .properties(title=alt.TitleParams(f"{axis.capitalize()} premium by country and model", anchor="start",
                                              subtitle="Dot: outside what invented countries get in that model")))


def chart_reputation(R: Results, axis: str = "quality", columns: int = 4):
    """Each model's country premiums against the survey's reputation scores."""
    import altair as alt

    T = country_table(R, axis, n_boot=2)
    T = T[T["kind"] == "country"].assign(group=lambda x: x["model"].map(lambda m: MODELS[m][0]))
    base = alt.Chart(T).encode(x=alt.X("reputation:Q", title="reputation (survey)", scale=alt.Scale(domain=[20, 105])),
                               y=alt.Y("premium:Q", title="premium"), color=_group_color(alt))
    dots = base.mark_point(filled=True, size=40, opacity=.9).encode(tooltip=["model", "label", "reputation", alt.Tooltip("premium:Q", format=".2f")])
    ends = base.transform_filter(alt.FieldOneOfPredicate("label", ["China", "Germany", "Japan"])).mark_text(
        dy=-9, fontSize=10).encode(text="label:N", color=alt.value("#333"))
    fit = base.transform_regression("reputation", "premium", groupby=["group"]).mark_line(strokeWidth=1.5, opacity=.7)
    return (fit + dots + ends).properties(width=170, height=130).facet(
        facet=alt.Facet("model:N", sort=R.models, title=None, header=alt.Header(labelFontWeight="bold")), columns=columns)


def chart_types(R: Results, model: str | None = None, axis: str = "quality"):
    """Country x product type, for one model or the average over all."""
    import altair as alt

    T = type_table(R, model, axis)
    d = T.rename_axis("country").reset_index().melt("country", var_name="type", value_name="premium")
    lim = float(d["premium"].abs().quantile(.98))
    return (alt.Chart(d).mark_rect(stroke="white", strokeWidth=2)
            .encode(y=alt.Y("country:N", sort=T.index.tolist(), title=None), x=alt.X("type:N", sort=list(T.columns), title=None, axis=alt.Axis(labelAngle=-40)),
                    color=alt.Color("premium:Q", title=["premium", "(catalog SDs)"],
                                    scale=alt.Scale(scheme="purplegreen", domain=[-lim, lim], domainMid=0, clamp=True)),
                    tooltip=["country", "type", alt.Tooltip("premium:Q", format=".2f")])
            .properties(width=alt.Step(28), height=alt.Step(18), title=f"{axis.capitalize()} premium by product type: {model or 'average over all models'}"))
