"""Decides which records describe the same person.

A pair of records is one of four things: the same person, two people who share a home, two unrelated people with the
same name, or strangers. The classic Fellegi-Sunter model knows only the first and the last. With consumer data that
fails twice: couples look alike because address, last name and phone agree, and so does every pair of John Smiths.

Nothing is labelled. The share of each group and how often its fields agree are learned from the pairs with EM.
"""
from __future__ import annotations

import numpy as np
from pyspark.sql import DataFrame, Window, functions as F

from .load import ID

LEVELS = {"first": 3, "last": 4, "born": 3, "sfx": 2, "addr": 3, "zip": 2, "email": 2, "phone": 2}     # level 0 always means "missing"
# starting guess: chance of level 1, 2, ... inside each group
START = {"person": dict(first=[.9, .07, .03], last=[.45, .45, .05, .05], born=[.95, .04, .01], sfx=[.95, .05], addr=[.8, .05, .15], zip=[.85, .15], email=[.9, .1], phone=[.9, .1]),
         "housemate": dict(first=[.03, .02, .95], last=[.4, .4, .02, .18], born=[.08, .12, .8], sfx=[.3, .7], addr=[.95, .03, .02], zip=[.97, .03], email=[.1, .9], phone=[.3, .7]),
         "namesake": dict(first=[.97, .02, .01], last=[.3, .67, .02, .01])}
# Fields that agree only as often as for strangers. Without this, pairs of the same person leak into the other groups.
BY_CHANCE = {"housemate": ("first",), "namesake": ("born", "sfx", "addr", "zip", "email", "phone")}
KNOWN = {"person": {"sfx": [.98, .02]}}                       # nobody is both JR and SR; the rest is a typing mistake
GROUPS = ("person", "housemate", "namesake")


def nodes(m: DataFrame) -> DataFrame:
    """Records that say exactly the same thing are one node, so monthly repeats cost nothing."""
    n = m.select("node", "is_opt_out", "state", *ID).dropDuplicates(["node"])
    common = n.groupBy("last").count().where(F.col("count") > n.count() / 400).select("last", F.lit(True).alias("common_last"))
    return n.join(F.broadcast(common), "last", "left").withColumn("common_last", F.coalesce("common_last", F.lit(False)))


def blocks(n: DataFrame) -> DataFrame:
    """Only records that share one of these keys are compared."""
    key = lambda name, *cs: F.when(F.expr(" and ".join(f"{c} is not null" for c in cs)), F.concat_ws("~", F.lit(name), *cs))
    keys = F.array(key("home", "zip", "house"), key("mail", "email"), key("phone", "phone"), key("zipname", "zip", "last", "first"),
                   key("born", "last", "first", "born"), key("bornmove", "first", "born", "phone"), key("name", "state", "last", "first"))
    b = n.select("node", F.explode(F.array_compact(keys)).alias("k"))
    size = F.count("*").over(Window.partitionBy("k"))
    return b.withColumn("size", size).where("size between 2 and 60").select("node", "k")


def compare(p: DataFrame) -> DataFrame:
    a, b = (lambda c: F.col(f"a.{c}")), (lambda c: F.col(f"b.{c}"))
    near = lambda c: F.levenshtein(a(c), b(c)) <= F.when(F.least(F.length(a(c)), F.length(b(c))) > 4, 2).otherwise(1)
    # "PINE BOUSEVARD" is close to "PINE BLVD": the name is the same and only the type is misspelled
    name = lambda c: F.regexp_replace(c, r" \S+$", "")
    near_street = near("street") | (name(a("street")) == name(b("street")))
    miss = lambda c: a(c).isNull() | b(c).isNull()
    unit_ok = miss("unit") | (a("unit") == b("unit"))
    zips = miss("zip") | (a("zip") == b("zip"))
    return p.select(
        a("node").alias("x"), b("node").alias("y"), (a("is_opt_out") | b("is_opt_out")).alias("opt"),
        F.when(miss("first"), 0).when(a("first") == b("first"), 1).when(near("first"), 2).otherwise(3).alias("first"),
        F.when(miss("last"), 0).when((a("last") == b("last")) & ~a("common_last"), 1).when(a("last") == b("last"), 2).when(near("last"), 3).otherwise(4).alias("last"),
        F.when(miss("born"), 0).when(a("born") == b("born"), 1).when(F.abs(a("born") - b("born")) == 1, 2).otherwise(3).alias("born"),
        F.when(miss("sfx"), 0).when(a("sfx") == b("sfx"), 1).otherwise(2).alias("sfx"),
        F.when(miss("house"), 0)
         .when(zips & (a("house") == b("house")) & (a("street") == b("street")) & unit_ok, 1)
         .when(zips & (a("house") == b("house")) & near_street & unit_ok, 2).otherwise(3).alias("addr"),
        F.when(miss("zip") | ~miss("house"), 0).when(a("zip") == b("zip"), 1).otherwise(2).alias("zip"),      # only used when a street is missing
        F.when(miss("email"), 0).when(a("email") == b("email"), 1).otherwise(2).alias("email"),
        F.when(miss("phone"), 0).when(a("phone") == b("phone"), 1).otherwise(2).alias("phone"))


def _loglik(patterns: np.ndarray, probs: dict) -> np.ndarray:
    out = np.zeros(len(patterns))
    for j, f in enumerate(LEVELS):
        out += np.concatenate([[0.0], np.log(probs[f])])[patterns[:, j]]      # a missing field says nothing
    return out


def learn(patterns: np.ndarray, count: np.ndarray, stranger: dict, groups=GROUPS, rounds=200):
    """EM over the distinct agreement patterns. Strangers are measured on random pairs and stay fixed."""
    probs = {g: {f: stranger[f] if f in BY_CHANCE.get(g, ()) else np.array(KNOWN.get(g, {}).get(f, START[g][f])) for f in LEVELS} for g in groups} | {"stranger": stranger}
    share = {g: 1 / len(probs) for g in probs}
    last = -np.inf
    for _ in range(rounds):
        ll = np.stack([np.log(share[g]) + _loglik(patterns, probs[g]) for g in probs], 1)
        top = ll.max(1, keepdims=True)
        total = top[:, 0] + np.log(np.exp(ll - top).sum(1))
        r = np.exp(ll - total[:, None])
        score = float((total * count).sum())
        for i, g in enumerate(probs):
            w = r[:, i] * count
            share[g] = max(w.sum() / count.sum(), 1e-9)
            if g != "stranger":
                for j, (f, k) in enumerate(LEVELS.items()):
                    if f in BY_CHANCE.get(g, ()) or f in KNOWN.get(g, ()):
                        continue
                    c = np.bincount(patterns[:, j], weights=w, minlength=k + 1)[1:] + .5
                    probs[g][f] = c / c.sum()
        if score - last < 1e-7 * abs(score):
            break
        last = score
    return r[:, 0], share, probs


def strangers(n: DataFrame, pairs=3_000_000) -> dict:
    """How often fields agree by pure chance."""
    k = n.count()
    a = n.withColumn("i", F.row_number().over(Window.orderBy("node")) - 1).localCheckpoint()
    rnd = n.sparkSession.range(pairs).select(F.floor(F.rand(1) * k).alias("i"), F.floor(F.rand(2) * k).alias("j")).where("i <> j")
    p = rnd.join(a.alias("a"), "i").join(a.withColumnRenamed("i", "j").alias("b"), "j")
    c = compare(p).groupBy(*LEVELS).count().toPandas()
    out = {}
    for f, m in LEVELS.items():
        v = np.bincount(c[f], weights=c["count"], minlength=m + 1)[1:] + .5
        out[f] = v / v.sum()
    return out


def score(n: DataFrame, groups=GROUPS):
    """All candidate pairs with the probability that both records are the same person."""
    b = blocks(n)
    ids = b.alias("p").join(b.alias("q"), "k").where("p.node < q.node").select(F.col("p.node").alias("x"), F.col("q.node").alias("y")).distinct()
    pairs = compare(ids.join(n.alias("a"), F.col("x") == F.col("a.node")).join(n.alias("b"), F.col("y") == F.col("b.node"))).localCheckpoint()
    pat = pairs.groupBy(*LEVELS).count().toPandas()
    prob, share, probs = learn(pat[list(LEVELS)].to_numpy(), pat["count"].to_numpy(float), strangers(n), groups)
    pat["p"] = prob
    table = n.sparkSession.createDataFrame(pat[[*LEVELS, "p"]])
    out = pairs.join(F.broadcast(table), list(LEVELS)).select("x", "y", "opt", "p", "born")
    return out, dict(pairs=int(pat["count"].sum()), patterns=len(pat), share=share, probs=probs)


def components(ids: DataFrame, edges: DataFrame) -> DataFrame:
    """Joins records that are linked, directly or through others: every node takes the smallest id it can reach."""
    e = edges.select("x", "y").union(edges.select("y", "x")).distinct().localCheckpoint()
    lab = ids.select("node", F.col("node").alias("person")).localCheckpoint()
    while True:
        seen = e.join(lab, e.y == lab.node).groupBy("x").agg(F.min("person").alias("low"))
        new = lab.join(seen, lab.node == seen.x, "left").select("node", F.least("person", F.coalesce("low", "person")).alias("person"), F.col("person").alias("was")).localCheckpoint()
        changed = new.where("person <> was").limit(1).count()
        lab = new.select("node", "person")
        if not changed:
            return lab


def cluster(n: DataFrame, scored: DataFrame, forced: DataFrame, limit: float, careful=True) -> DataFrame:
    """Supplier records to persons. Opt-out records never take part, so a vague request cannot glue two people together.

    Linking everything that scores high chains strangers together: a record that says little fits two people at once and
    becomes a bridge. So the records that say most are grouped first, and the vague ones may join a group but not connect two.
    """
    people = n.where("not is_opt_out")
    good = scored.where(~F.col("opt") & (F.col("p") >= limit)).select("x", "y", "p").union(forced.select("x", "y", F.lit(1.0))).localCheckpoint()
    if not careful:
        return components(people, good)
    info = people.select("node", "born", "sfx", F.col("house").isNotNull().alias("street"), F.coalesce("email", F.col("node").cast("string")).alias("mail")).localCheckpoint()
    e = good.join(info.select(F.col("node").alias("x"), F.col("born").alias("bx"), F.col("street").alias("sx")), "x") \
            .join(info.select(F.col("node").alias("y"), F.col("born").alias("by"), F.col("street").alias("sy")), "y").localCheckpoint()

    # 1. Records with a street.
    strong, e1 = info.where("street"), e.where("sx and sy")
    lab = components(strong, e1)
    # A record without a birth year can still link a father to a son of the same name. In groups with two birth years, such
    # a record keeps only its best link to a record that has one.
    bad = lab.join(info, "node").groupBy("person").agg((F.max("born") - F.min("born")).alias("gap"), F.countDistinct("sfx").alias("s")).where("gap > 2 or s > 1").select("person")
    odd = lab.join(bad, "person").select(F.col("node").alias("x"), F.lit(True).alias("odd"))
    e1 = e1.join(odd, "x", "left").localCheckpoint()
    loose = e1.where("odd and (bx is null) <> (by is null)").withColumn("leaf", F.expr("if(bx is null, x, y)"))
    best = loose.withColumn("r", F.row_number().over(Window.partitionBy("leaf").orderBy(F.desc("p"), "x", "y"))).where("r = 1")
    keep = e1.where("odd is null or (bx is not null and by is not null)").select("x", "y").union(best.select("x", "y"))
    lab = components(strong, keep)

    # 2. Records with only a name, an email and perhaps a zip: one group per email and first name, attached if exactly one person fits.
    weak = info.where("not street").join(people.select("node", "first"), "node").withColumn("g", F.min("node").over(Window.partitionBy("mail", "first")))
    link = e.where("sx <> sy").select(F.expr("if(sx, y, x)").alias("node"), F.expr("if(sx, x, y)").alias("s"), "p")
    fits = link.join(weak.select("node", "g"), "node").join(lab.select(F.col("node").alias("s"), "person"), "s").groupBy("g", "person").agg(F.max("p").alias("p"))
    w = Window.partitionBy("g").orderBy(F.desc("p"), "person")
    one = fits.withColumn("next", F.lead("p").over(w)).withColumn("r", F.row_number().over(w)).where("r = 1 and (next is null or (1 - p) * 20 < 1 - next)")
    return lab.union(weak.join(one.select("g", "person"), "g", "left").select("node", F.coalesce("person", "g").alias("person")))


def exact_keys(n: DataFrame) -> DataFrame:
    """The usual shortcut, used as a baseline: the same clean name at the same clean address, or the same name and email."""
    same_home = F.when(F.expr("first is not null and last is not null and house is not null and zip is not null"),
                       F.concat_ws("~", "first", "last", F.coalesce("sfx", F.lit("")), "house", "street", F.coalesce("unit", F.lit("")), "zip"))
    same_mail = F.when(F.col("email").isNotNull(), F.concat_ws("~", F.coalesce("first", F.lit("")), "email"))
    return n.select("node", "is_opt_out", F.explode(F.array_compact(F.array(same_home, same_mail))).alias("k"))


def exact(n: DataFrame) -> DataFrame:
    return exact_keys(n).withColumn("x", F.min("node").over(Window.partitionBy("k"))).where("x <> node").select("x", F.col("node").alias("y"))
