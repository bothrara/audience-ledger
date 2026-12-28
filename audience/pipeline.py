"""load -> match -> campaign. python -m audience.pipeline [--forget] [--why PERSON]"""
from __future__ import annotations

import argparse
import time

from pyspark.sql import DataFrame, functions as F

from . import campaign, match
from .forget import drop_forgotten, forget
from .lake import Lake
from .load import mentions


class CheckFailed(Exception):
    pass


def opt_out_links(scored: DataFrame, n: DataFrame, limit: float) -> DataFrame:
    """Which supplier records an opt-out request may be about. This uses a much lower limit than joining records."""
    opt = n.where("is_opt_out").select(F.col("node").alias("o"))
    s = scored.where(F.col("opt") & (F.col("p") >= limit))
    a = s.join(opt, s.x == opt.o).select(F.col("x").alias("node"), F.col("y").alias("other"), "p")
    b = s.join(opt, s.y == opt.o).select(F.col("y").alias("node"), F.col("x").alias("other"), "p")
    return a.union(b).join(opt, F.col("other") == opt.o, "left_anti")


def moves(m: DataFrame) -> DataFrame:
    """A mover record names the old and the new home of one person, so its two rows belong together."""
    return m.where("source = 'northstar'").groupBy("rec_id").agg(F.min("node").alias("x"), F.max("node").alias("y")).where("x <> y").select("x", "y")


def check(m: DataFrame, c: DataFrame, rules: dict) -> dict:
    """Looks at the finished list again, from the supplier records, before anybody may send it."""
    sent = c.where("sent")
    rec = m.where("current").select("rec_id", "source", "delivery", "state", "consent", "email", "house", "zip").distinct()
    j = sent.select("rec_id", "channel", "contact", "send").join(rec, "rec_id", "left")
    lim = m.sparkSession.createDataFrame([(s, u, r["valid_days"], r.get("blocked_states", []), r.get("consent_days")) for s, r in rules["suppliers"].items() for u in r["uses"]],
                                         "source string, channel string, days int, blocked array<string>, consent_days int")
    k = j.join(F.broadcast(lim), ["source", "channel"], "left")
    asked = m.where("is_opt_out and email is not null").select(F.col("email").alias("contact")).distinct()
    r = {"names without a source record": j.where("source is null").count(),
         "contacts that are not in the source record": j.where("(channel = 'email' and contact <> email) or (channel = 'mail' and not (contact like concat(house, ' %', zip)))").count(),
         "uses a contract does not allow": k.where("days is null or date_add(delivery, days) < send or array_contains(blocked, state) or (consent_days is not null and coalesce(date_add(consent, consent_days) < send, true))").count(),
         "emails that asked to stop": sent.where("channel = 'email'").join(asked, "contact").count(),
         "homes with two letters": sent.where("channel = 'mail'").groupBy("contact").count().where("count > 1").count()}
    if any(r.values()):
        raise CheckFailed("; ".join(f"{k}: {v}" for k, v in r.items() if v))
    return r


def run(lake: Lake, brief=campaign.BRIEF) -> dict:
    t, rules = time.time(), lake.rules["matching"]
    m = lake.write(drop_forgotten(lake, mentions(lake)), "silver.mention")
    n = match.nodes(m).localCheckpoint()
    scored, info = match.score(n)
    scored = scored.localCheckpoint()
    lab = lake.write(match.cluster(n, scored, moves(m), rules["same_person"]), "silver.person")
    links = opt_out_links(scored, n, rules["opt_out"]).localCheckpoint()
    lake.write(campaign.blocked_people(lake, m, lab, links), "gold.opt_out_link")
    c = lake.write(campaign.build(lake, m, lab, links, brief), "gold.campaign")
    return dict(checks=check(m, c, lake.rules), seconds=round(time.time() - t, 1), pairs=info["pairs"], sent={r["channel"]: r["count"] for r in c.where("sent").groupBy("channel").count().collect()})


def why(lake: Lake, person: int) -> list[str]:
    """The audit answer for one person: every record we hold and what was decided."""
    m = lake.read("silver.mention").join(lake.read("silver.person").where(F.col("person") == person), "node")
    out = [f"record {r.rec_id}: {r['first']} {r['last']}, {r.house or ''} {r.street or ''} {r.zip or ''}, born {r.born or 'unknown'}" for r in m.orderBy("delivery", "rec_id").collect()]
    for r in lake.read("gold.campaign").where(F.col("person") == person).collect():
        out.append(f"{r.channel}: " + (f"sent to {r.contact}, from {r.rec_id}, allowed until {r.valid_until}" if r.sent else f"not sent, {r.reason}" + (f" (request {r.request}, match {r.p:.2f})" if r.request else "")))
    return out


if __name__ == "__main__":
    from .spark import session
    a = argparse.ArgumentParser()
    a.add_argument("--forget", action="store_true")
    a.add_argument("--why", type=int)
    x = a.parse_args()
    lake = Lake(session(), "data/raw", "data/lake")
    print("\n".join(why(lake, x.why)) if x.why is not None else forget(lake) if x.forget else run(lake))
