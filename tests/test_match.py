import numpy as np
from pyspark.sql import Row
from pyspark.sql import functions as F

from audience import match
from audience.evaluate import same_person
from audience.load import address, canon_first


def test_addresses_typed_differently_become_equal(spark):
    d = spark.createDataFrame([Row(a="1388 East Chestnut Boulevard Apt 4"), Row(a="1388 E CHESTNUT BLVD #4"), Row(a="1388 e. chestnut blvd unit 4")])
    assert {tuple(r) for r in address(d, "a").select("house", "street", "unit").collect()} == {("1388", "E CHESTNUT BLVD", "4")}


def test_nicknames(spark):
    d = spark.createDataFrame([Row(f="BOB"), Row(f="ROBERT"), Row(f="PRIYA")])
    assert [r[0] for r in d.select(canon_first(F.col("f"))).collect()] == ["ROBERT", "ROBERT", "PRIYA"]


def test_people_are_grouped_correctly(spark, lake):
    q = same_person(lake.read("silver.mention"), lake.read("silver.person"), spark.read.parquet(str(lake.truth / "records.parquet")))
    assert q["precision"] > .95 and q["recall"] > .85, q


def _people(spark, rows):
    base = dict(first=None, last="KOVASKI", sfx=None, born=None, house="12", street="OAK ST", unit=None, zip="30100", email=None, phone=None, is_opt_out=False, state="GA", common_last=False)
    s = "node long, first string, last string, sfx string, born int, house string, street string, unit string, zip string, email string, phone string, is_opt_out boolean, state string, common_last boolean"
    return spark.createDataFrame([{**base, **r} for r in rows], s)


def _groups(spark, rows, edges):
    lab = match.cluster(_people(spark, rows), spark.createDataFrame(edges, "x long, y long, opt boolean, p double, born int"), spark.createDataFrame([], "x long, y long"), .9)
    out = {}
    for r in lab.collect():
        out.setdefault(r.person, set()).add(r.node)
    return sorted(map(sorted, out.values()))


def test_a_record_without_birth_year_does_not_join_father_and_son(spark):
    rows = [dict(node=1, first="JOHN", born=1950), dict(node=2, first="JOHN", born=1978), dict(node=3, first="JOHN")]
    assert _groups(spark, rows, [(1, 3, False, .95, 0), (2, 3, False, .97, 0)]) == [[1], [2, 3]]


def test_an_email_that_fits_two_people_joins_neither(spark):
    rows = [dict(node=1, first="JOHN", house="12"), dict(node=2, first="JOHN", house="99"), dict(node=3, first="JOHN", house=None, street=None, email="j@x.com")]
    assert _groups(spark, rows, [(1, 3, False, .95, 0), (2, 3, False, .95, 0)]) == [[1], [2], [3]]
    assert _groups(spark, rows, [(1, 3, False, .95, 0)]) == [[1, 3], [2]]


def test_opt_out_requests_never_join_people(spark):
    rows = [dict(node=1, first="ANN"), dict(node=2, first="SUE"), dict(node=3, is_opt_out=True)]
    assert _groups(spark, rows, [(1, 3, True, .99, 0), (2, 3, True, .99, 0)]) == [[1], [2]]


def test_em_keeps_couples_and_namesakes_apart():
    f = list(match.LEVELS)
    pat = lambda **k: [k.get(x, 0) for x in f]
    couple, same, john = pat(first=3, last=2, addr=1, phone=1), pat(first=1, last=2, addr=1), pat(first=1, last=2, born=3, addr=3)
    patterns = np.array([couple, same, john, pat(first=3, last=4, addr=3), pat(first=1, last=1, born=1, addr=1, phone=1)])
    chance = dict(first=[.012, .008, .98], last=[.0002, .01, .004, .9858], born=[.018, .034, .948], sfx=[.5, .5], addr=[1e-5, 1e-6, .999989], zip=[.007, .993], email=[1e-5, .99999], phone=[1e-5, .99999])
    p, _, _ = match.learn(patterns, np.array([4e4, 5e4, 6e4, 5e3, 5e4]), {k: np.array(v) for k, v in chance.items()})
    assert p[0] < .05 and p[1] > .9 and p[2] < .05
