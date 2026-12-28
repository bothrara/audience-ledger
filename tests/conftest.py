import os

import pytest

os.environ.setdefault("AUDIENCE_KEY", "only-for-tests")

from audience.lake import Lake
from audience.pipeline import run
from audience.simulate import write
from audience.spark import session


@pytest.fixture(scope="session")
def spark():
    return session("2")


@pytest.fixture(scope="session")
def lake(spark, tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    write(out, homes=2500, seed=3)
    x = Lake(spark, out / "raw", out / "lake")
    x.truth = out / "truth"
    x.report = run(x)
    return x
