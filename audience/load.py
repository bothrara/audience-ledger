"""Raw supplier files to one table with one row per person mentioned (silver.mention)."""
from __future__ import annotations

from functools import reduce

from pyspark.sql import DataFrame, functions as F

from .names import CANON, DIRECTIONS, STREET_TYPES

ID = ["first", "last", "sfx", "born", "house", "street", "unit", "zip", "email", "phone"]    # what the matcher compares
SFX = r"\b(JR|SR|II|III)\b"


def _map(d):
    return F.create_map(*[F.lit(x) for kv in d.items() for x in kv])


def clean(c):
    return F.nullif(F.trim(F.regexp_replace(F.upper(c), r"[^A-Z0-9&@#._ -]", " ")), F.lit(""))


def canon_first(c):
    return F.coalesce(_map(CANON)[c], c)


def address(df: DataFrame, line: str) -> DataFrame:
    """'1388 East Chestnut Boulevard Apt 4' -> house 1388, street 'E CHESTNUT BLVD', unit 4"""
    a = clean(F.regexp_replace(F.col(line), r"[.,]", " "))
    unit = F.regexp_extract(a, r"(?:APT|UNIT|#) ?(\w+)$", 1)
    body = F.regexp_replace(a, r" *(?:APT|UNIT|#) ?\w+$", "")
    words = F.split(F.regexp_replace(body, r"^\d+ ", ""), " +")
    short = _map({**STREET_TYPES, **DIRECTIONS})
    return (df.withColumn("house", F.nullif(F.regexp_extract(body, r"^(\d+) ", 1), F.lit("")))
              .withColumn("street", F.array_join(F.transform(words, lambda w: F.coalesce(short[w], w)), " "))
              .withColumn("unit", F.nullif(unit, F.lit(""))))


def _csv(lake, source):
    """All deliveries of one supplier. A column that was renamed between deliveries is read under both names."""
    out = []
    for f in sorted((lake.raw / source).glob("*.csv")):
        d = lake.spark.read.option("header", True).csv(str(f)).withColumn("delivery", F.lit(f.stem).cast("date"))
        out.append(d.withColumnRenamed("email_address", "email"))
    return reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), out)


def _finish(df, source, seq=None):
    have = set(df.columns)
    text = lambda c: clean(F.col(c)) if c in have else F.lit(None).cast("string")
    sfx = F.nullif(F.regexp_extract(F.coalesce(text("suffix"), F.lit("")), SFX, 1), F.lit(""))
    return df.select(
        F.concat_ws("|", F.lit(source), "delivery", "record_no", seq if seq is not None else F.lit("0")).alias("rec_id"), F.lit(source).alias("source"), "delivery",
        canon_first(text("first")).alias("first"), text("last").alias("last"), sfx.alias("sfx"),
        (F.col("birth_year").cast("int") if "birth_year" in have else F.lit(None).cast("int")).alias("born"),
        *[(F.col(c) if c in have else F.lit(None).cast("string")).alias(c) for c in ("house", "street", "unit")],
        text("zip").alias("zip"), text("state").alias("state"), F.lower(text("email")).alias("email"),
        F.nullif(F.regexp_replace(F.coalesce(text("phone"), F.lit("")), r"\D", ""), F.lit("")).alias("phone"),
        (F.col("opt_in_date").cast("date") if "opt_in_date" in have else F.lit(None).cast("date")).alias("consent"),
        (F.col("home_value").cast("long") if "home_value" in have else F.lit(None).cast("long")).alias("home_value"),
        (F.col("kind") if "kind" in have else F.lit(None).cast("string")).alias("kind"),
        (F.col("current") if "current" in have else F.lit(True)).alias("current"))


def mentions(lake) -> DataFrame:
    at = _csv(lake, "atlas")
    left = clean(F.regexp_replace(F.split("full_name", ",")[0], r"\.", ""))
    at = at.withColumn("last", F.trim(F.regexp_replace(left, SFX, ""))).withColumn("suffix", left).withColumn("first", F.split("full_name", ",")[1])
    parts = [_finish(address(at, "address"), "atlas")]

    ns = _csv(lake, "northstar")                                  # one mover gives two rows: the new home and the old one
    for cur, new in ((True, "new"), (False, "old")):
        parts.append(_finish(address(ns, f"{new}_address").withColumn("zip", F.col(f"{new}_zip")).withColumn("current", F.lit(cur)), "northstar"))

    ks = _csv(lake, "keystone")                                   # "RYAN & SUSAN WILLIAMS" is two people
    ks = ks.withColumn("last", F.element_at(F.split("owners", " "), -1)).withColumn("names", F.split(F.regexp_replace("owners", r" \S+$", ""), " & "))
    ks = ks.select("*", F.posexplode("names").alias("seq", "first"))
    parts.append(_finish(address(ks, "property_address"), "keystone", F.col("seq").cast("string")))

    bl = _csv(lake, "brightlead")
    parts.append(_finish(bl.withColumnsRenamed({"first_name": "first", "last_name": "last"}), "brightlead"))
    parts.append(_finish(address(_csv(lake, "customers"), "address"), "customers"))

    oo = _csv(lake, "opt_outs")
    nm = F.trim(F.regexp_replace(clean(F.coalesce("name", F.lit(""))), SFX, ""))
    oo = oo.withColumn("suffix", F.col("name")).withColumn("first", F.split(nm, " ")[0]).withColumn("last", F.when(F.size(F.split(nm, " ")) > 1, F.element_at(F.split(nm, " "), -1)))
    parts.append(_finish(address(oo, "address"), "opt_outs"))

    m = reduce(DataFrame.unionByName, parts)
    m = m.withColumn("is_opt_out", F.col("source") == "opt_outs")
    return m.withColumn("node", F.xxhash64("is_opt_out", *[F.coalesce(F.col(c).cast("string"), F.lit("~")) for c in ID]))
