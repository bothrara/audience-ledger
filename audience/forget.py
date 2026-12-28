"""Carries out privacy deletion requests: remove the person everywhere, and stay able to recognise them next month.

Deleting alone is not enough, because the next supplier file brings the same person back. So the keys that identify them
are kept as keyed hashes. A hash can be compared with a new record but it cannot be read.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, functions as F


def _secret() -> str:
    k = os.environ.get("AUDIENCE_KEY")
    if not k:
        raise RuntimeError("Set AUDIENCE_KEY. Without a secret, a hash of an email address can be guessed.")
    return k


def fingerprints(m: DataFrame) -> DataFrame:
    """rec_id, hash. The last one uses the sound of the last name, so a new spelling mistake does not bring the person back."""
    s = F.lit(_secret())
    h = lambda name, need, *cs: F.when(F.expr(" and ".join(f"{c} is not null" for c in need)), F.sha2(F.concat_ws("|", s, F.sha2(F.concat_ws("|", s, F.lit(name), *cs), 256)), 256))
    keys = F.array(h("email", ["email"], "email"), h("phone", ["phone", "first"], "phone", "first"),
                   h("home", ["first", "last", "house", "zip"], "first", F.soundex("last"), "house", "zip", F.coalesce("sfx", F.lit(""))))
    return m.select("rec_id", F.explode(F.array_compact(keys)).alias("hash"))


def drop_forgotten(lake, m: DataFrame) -> DataFrame:
    """Runs on every load, before anything is stored."""
    if not DeltaTable.isDeltaTable(lake.spark, lake.path("ops.forgotten")):
        return m
    back = fingerprints(m.where("not is_opt_out")).join(F.broadcast(lake.read("ops.forgotten")), "hash", "left_semi").select("rec_id").distinct()
    return m.join(F.broadcast(back), "rec_id", "left_anti")


def forget(lake) -> dict:
    """Deletes everybody with an open deletion request from the tables, their old versions and the raw files."""
    m, lab = lake.read("silver.mention"), lake.read("silver.person")
    asks = lake.read("gold.opt_out_link").where("kind = 'privacy_deletion'").select("person").distinct()
    requests = m.where("kind = 'privacy_deletion'")
    sup = m.where("not is_opt_out")
    # The matched person, plus records with the same email, or the same first name and phone, that the matcher was not sure about.
    same = fingerprints(sup).join(fingerprints(requests).select("hash").distinct(), "hash", "left_semi").select("rec_id")
    hit = sup.join(lab, "node").join(asks, "person").select("rec_id").union(same).distinct()
    theirs = sup.join(hit, "rec_id", "left_semi").join(lab, "node").localCheckpoint()
    # Older requests of the same people hold their email too.
    mails = theirs.select("email").union(requests.select("email")).where("email is not null").distinct()
    requests = requests.unionByName(m.where("is_opt_out and kind <> 'privacy_deletion'").join(F.broadcast(mails), "email", "left_semi").select(m.columns)).localCheckpoint()
    gone = theirs.select("rec_id", "node", "person").localCheckpoint()
    marks = fingerprints(theirs.select(m.columns).unionByName(requests)).select("hash").distinct().localCheckpoint()
    lake.write(marks, "ops.forgotten", "append")
    ids = gone.select("rec_id").union(requests.select("rec_id")).distinct().localCheckpoint()

    for name, key, keys in (("silver.mention", "rec_id", ids), ("silver.person", "node", gone.select("node").distinct()),
                            ("gold.campaign", "person", gone.select("person").distinct()), ("gold.opt_out_link", "person", gone.select("person").distinct())):
        t = DeltaTable.forPath(lake.spark, lake.path(name))
        t.alias("t").merge(F.broadcast(keys).alias("k"), f"t.{key} = k.{key}").whenMatchedDelete().execute()
        t.vacuum(0)                                              # a deleted row stays readable in old versions until this runs

    lines = defaultdict(set)
    for (rec,) in ids.toLocalIterator():
        source, delivery, no, _ = rec.split("|")
        lines[source, delivery].add(no)
    for (source, delivery), nos in lines.items():                # a property record names two people: the whole line goes, the partner stays in the tables
        f = lake.raw / source / f"{delivery}.csv"
        tmp = f.with_suffix(".tmp")
        with f.open(newline="") as a, tmp.open("w", newline="") as b:
            r, w = csv.reader(a), csv.writer(b)
            w.writerow(next(r))
            w.writerows(row for row in r if row[0] not in nos)
        tmp.replace(f)
    return dict(people=gone.select("person").distinct().count(), records=gone.count(), requests=requests.count(), hashes=marks.count())
