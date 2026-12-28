"""Compares the methods with the truth that the simulator kept. Writes results/results.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from pyspark.sql import functions as F

from . import campaign, match
from .lake import Lake
from .load import mentions
from .pipeline import moves, opt_out_links
from .spark import session


def same_person(m, lab, truth) -> dict:
    """Share of joined record pairs that are right, and share of true pairs that were joined."""
    c = m.where("not is_opt_out and current").join(lab, "node").join(truth, "rec_id").groupBy("person", "pid").count().toPandas()
    pairs = lambda x: float((x * (x - 1) / 2).sum())
    hit = pairs(c["count"])
    return dict(precision=round(hit / pairs(c.groupby("person")["count"].sum()), 4), recall=round(hit / pairs(c.groupby("pid")["count"].sum()), 4),
                persons=int(c.person.nunique()), true_persons=int(c.pid.nunique()))


def harm(c, truth, people, opted) -> dict:
    """What the finished list does to real people."""
    no = opted.select("pid", F.explode(F.expr("if(channel = 'all', array('mail', 'email'), array(channel))")).alias("channel")).distinct().withColumn("said_no", F.lit(True))
    d = c.join(truth, "rec_id").join(people, "pid").join(no, ["pid", "channel"], "left").fillna(False, ["said_no"]).localCheckpoint()
    s = d.where("sent")
    return dict(sent=s.count(), contacted_after_opt_out=s.where("said_no").count(), of_opted_out=d.where("said_no").count(), customers_contacted=s.where("customer").count(),
                blocked_without_reason=d.where("reason like 'opt-out%' and not said_no").count())


def main(raw="data", out="results/results.json", only_final=False):
    spark = session()
    lake = Lake(spark, f"{raw}/raw", f"{raw}/eval")
    m = lake.write(mentions(lake), "silver.mention")
    truth, people, opted = (spark.read.parquet(f"{raw}/truth/{x}.parquet") for x in ("records", "people", "opted"))
    n = match.nodes(m).localCheckpoint()
    sup, forced, rules = n.where("not is_opt_out"), moves(m), lake.rules["matching"]
    res = {"matching": {}, "campaign": {}, "records": m.count(), "different records": n.count()}

    k = match.exact_keys(n)
    lab_exact = match.components(sup, match.exact(sup).union(forced))
    links_exact = k.where("is_opt_out").select("k", "node").join(k.where("not is_opt_out").select("k", F.col("node").alias("other")), "k").select("node", "other", F.lit(1.0).alias("p")).distinct()
    res["matching"]["exact"] = same_person(m, lab_exact, truth)
    res["campaign"]["exact"] = harm(campaign.build(lake, m, lab_exact, links_exact), truth, people, opted)
    print(res, flush=True)

    for name, groups, careful in (("two groups", ("person",), False), ("+ housemates", ("person", "housemate"), False), ("+ namesakes", match.GROUPS, False), ("+ vague records may not connect", match.GROUPS, True))[3 if only_final else 0:]:
        t = time.time()
        scored, info = match.score(n, groups)
        scored = scored.localCheckpoint()
        lab = match.cluster(n, scored, forced, rules["same_person"], careful).localCheckpoint()
        res["matching"][name] = same_person(m, lab, truth) | dict(pairs=info["pairs"], seconds=round(time.time() - t, 1))
        print(name, res["matching"][name], flush=True)
    for limit in (rules["opt_out"],) if only_final else (.02, .05, .1, .2, .5, .9, .99):
        res["campaign"][f"limit {limit}"] = harm(campaign.build(lake, m, lab, opt_out_links(scored, n, limit)), truth, people, opted)
        print(limit, res["campaign"][f"limit {limit}"], flush=True)

    free = campaign.build(lake, m, lab, opt_out_links(scored, n, rules["opt_out"]), enforce=False).where("sent").select("rec_id", "channel")
    pts = campaign.contact_points(lake, m.where("not is_opt_out"), campaign.BRIEF["send"]).where("refused is null").select("rec_id", "channel")
    res["without contract rules"] = dict(sent=free.count(), against_a_contract=free.join(pts, ["rec_id", "channel"], "left_anti").count())
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(res["without contract rules"])


if __name__ == "__main__":
    main()
    if "--fresh" in sys.argv:                                  # the same method on people it was never adjusted to
        from .simulate import write
        write("data_fresh", seed=2027)
        main("data_fresh", "results/fresh.json", only_final=True)
