import gzip
from datetime import date

import pyarrow.parquet as pq
import pytest
from pyspark.sql import functions as F

from audience.campaign import contact_points
from audience.forget import forget
from audience.pipeline import CheckFailed, check, run, why


def test_every_name_on_the_list_has_a_source_and_a_valid_contract(lake):
    assert set(lake.report["checks"].values()) == {0} and lake.report["sent"]["mail"] > 300


def test_a_broken_list_is_refused(lake):
    m, c = lake.read("silver.mention"), lake.read("gold.campaign")
    with pytest.raises(CheckFailed, match="contract"):
        check(m, c.withColumn("send", F.lit(date(2027, 6, 1))), lake.rules)
    with pytest.raises(CheckFailed, match="source record"):
        check(m, c.withColumn("rec_id", F.lit("atlas|2026-11-01|none|0")), lake.rules)


def test_contract_rules(spark, lake):
    m = lake.read("silver.mention").where("not is_opt_out")
    p = contact_points(lake, m, date(2026, 11, 20)).localCheckpoint()
    assert {(r.source, r.channel) for r in p.select("source", "channel").distinct().collect()} == {("atlas", "mail"), ("atlas", "phone"), ("northstar", "mail"), ("keystone", "mail"), ("brightlead", "email")}
    assert p.where("source = 'keystone' and state = 'CA' and refused is null").count() == 0
    assert p.where("source = 'northstar' and delivery < '2026-10-05' and refused is null").count() == 0
    assert p.where("source = 'northstar'").join(m.where("not current").select("rec_id", F.concat_ws(" ", "house", "street", F.concat(F.lit("#"), "unit"), "zip").alias("contact")), ["rec_id", "contact"]).count() == 0


def test_opted_out_people_are_not_contacted(spark, lake):
    t = spark.read.parquet(str(lake.truth / "records.parquet"))
    o = spark.read.parquet(str(lake.truth / "opted.parquet"))
    c = lake.read("gold.campaign").join(t, "rec_id")
    everybody = c.join(o.where("channel = 'all' or channel = 'mail'").select("pid").distinct(), "pid").where("channel = 'mail'")
    assert everybody.where("sent").count() <= .04 * everybody.count()


def test_why_names_the_request(lake):
    r = lake.read("gold.campaign").where("request is not null").orderBy("person").first()
    text = "\n".join(why(lake, r.person))
    assert "not sent, opt-out" in text and r.request in text


def _all_bytes(lake):
    """Everything that is readable on disk: table files, table logs and supplier files."""
    out = []
    for f in lake.root.rglob("*"):
        if f.suffix == ".parquet":
            out.append(str(pq.ParquetFile(f).read().to_pydict()))
        elif f.is_file() and f.suffix in (".json", ".gz"):
            out.append(gzip.open(f, "rt").read() if f.suffix == ".gz" else f.read_text())
    return "\n".join(out + [f.read_text() for f in lake.raw.rglob("*.csv")]).lower()


def test_forget_leaves_nothing_behind_and_holds_next_month(lake):
    """Last test in the file: it changes the shared lake."""
    m = lake.read("silver.mention")
    mails = [r.email for r in m.where("kind = 'privacy_deletion' and email is not null").select("email").distinct().collect()]
    assert len(mails) > 20 and sum(x in _all_bytes(lake) for x in mails) == len(mails)
    kept = {f: f.read_text() for f in lake.raw.rglob("*.csv") if "opt_outs" not in str(f)}
    done = forget(lake)
    assert done["people"] > 20
    disk = _all_bytes(lake)
    left = [x for x in mails if x in disk]
    assert left == []
    for f, text in kept.items():                                 # the suppliers send the same people again
        f.write_text(text)
    run(lake)
    back = lake.read("silver.mention").where(F.col("email").isin(mails))
    assert back.count() == 0
