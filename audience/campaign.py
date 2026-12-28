"""Builds one campaign list and writes down why every person was contacted or left out."""
from __future__ import annotations

from datetime import date

from pyspark.sql import DataFrame, Window, functions as F

BRIEF = dict(name="home-equity-nov", send=date(2026, 11, 20), states=["GA", "CA", "TX", "FL"], born=(1950, 1995))


def contact_points(lake, m: DataFrame, send: date, enforce=True) -> DataFrame:
    """Each address, email or phone that a supplier gave us, with the contract that says if it may be used on the send date."""
    rows = [(s, u, r["valid_days"], r.get("blocked_states", []), r.get("consent_days")) for s, r in lake.rules["suppliers"].items() for u in ("mail", "email", "phone")
            if u in r["uses"] or not enforce]
    contract = lake.spark.createDataFrame(rows, "source string, channel string, valid_days int, blocked array<string>, consent_days int")
    d = F.lit(send)
    c = m.join(F.broadcast(contract), "source").withColumn("valid_until", F.date_add("delivery", F.col("valid_days")))
    c = c.withColumn("contact", F.when((F.col("channel") == "mail") & F.col("house").isNotNull(), F.concat_ws(" ", "house", "street", F.concat(F.lit("#"), "unit"), "zip"))
                     .when(F.col("channel") == "email", F.col("email")).when(F.col("channel") == "phone", F.col("phone"))).where("contact is not null and current")
    refused = (F.when(d > F.col("valid_until"), "supplier data expired").when(F.array_contains("blocked", F.col("state")), "supplier blocks this state")
               .when(F.col("consent_days").isNotNull() & (F.coalesce(F.date_add("consent", F.col("consent_days")), F.lit(date(1900, 1, 1))) < d), "consent too old"))
    return c.withColumn("refused", refused if enforce else F.lit(None).cast("string"))


def blocked_people(lake, m: DataFrame, lab: DataFrame, links: DataFrame) -> DataFrame:
    """person, channel, and the opt-out request that closed it. links: node of the request, other (supplier node), p."""
    rule = lake.spark.createDataFrame([(k, c) for k, cs in lake.rules["opt_outs"].items() for c in cs], "kind string, channel string")
    asks = m.where("is_opt_out").select(F.col("rec_id").alias("request"), "node", "kind")
    hit = asks.join(links, "node").join(lab.select(F.col("node").alias("other"), "person"), "other")
    w = Window.partitionBy("person", "channel").orderBy(F.desc("p"), "request")
    return hit.join(F.broadcast(rule), "kind").withColumn("r", F.row_number().over(w)).where("r = 1").select("person", "channel", "request", "kind", F.round("p", 4).alias("p"))


def build(lake, m: DataFrame, lab: DataFrame, links: DataFrame, brief=BRIEF, enforce=True) -> DataFrame:
    """One row per person and channel: either the contact used and its source, or the reason for leaving the person out."""
    mp = m.where("not is_opt_out").join(lab, "node")
    who = mp.groupBy("person").agg(F.max(F.col("source") == "customers").alias("customer"), F.expr("percentile(born, 0.5)").cast("int").alias("born"),
                                   F.max_by("state", F.struct("delivery", "rec_id")).alias("state"))
    lo, hi = brief["born"]
    who = who.where(F.col("state").isin(brief["states"]) & (F.col("born").isNull() | F.col("born").between(lo, hi)))
    pts = contact_points(lake, mp.where("source <> 'customers'"), brief["send"], enforce)
    pts = pts.where(F.col("channel").isin("mail", "email"))
    # Newest address first. A mover file beats a property file of the same day, because old owners stay on record for weeks.
    rank = F.when(F.col("source") == "northstar", 3).when(F.col("source") == "atlas", 1).otherwise(2)
    w = Window.partitionBy("person", "channel").orderBy(F.col("refused").isNotNull(), F.desc(rank == 3), F.desc("delivery"), F.desc(rank), "rec_id")
    best = pts.withColumn("r", F.row_number().over(w)).where("r = 1").select("person", "channel", "contact", "source", "rec_id", "valid_until", "refused")
    out = who.select("person", "customer").join(best, "person").join(blocked_people(lake, m, lab, links), ["person", "channel"], "left")
    # An email address on an unsubscribe request is closed for everybody who shares it.
    closed = m.where("is_opt_out and email is not null").select(F.lit("email").alias("channel"), F.col("email").alias("contact"), F.lit(True).alias("closed")).distinct()
    out = out.join(closed, ["channel", "contact"], "left")
    out = out.withColumn("reason", F.when(F.col("request").isNotNull(), F.concat(F.lit("opt-out: "), "kind")).when(F.col("closed"), "opt-out: shared email")
                         .when(F.col("customer"), "already a customer").otherwise(F.col("refused")))
    # one letter per home
    h = Window.partitionBy("channel", "contact", F.col("reason").isNull()).orderBy("person")
    out = out.withColumn("reason", F.when(F.col("reason").isNull() & (F.row_number().over(h) > 1), "address already used").otherwise(F.col("reason")))
    return out.select(F.lit(brief["name"]).alias("campaign"), F.lit(brief["send"]).alias("send"), "person", "channel", F.col("reason").isNull().alias("sent"),
                      "reason", "contact", "source", "rec_id", "valid_until", "request", "p")
