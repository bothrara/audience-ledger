"""Paths, tables and the two YAML files."""
from __future__ import annotations

from pathlib import Path

import yaml

HERE = Path(__file__).parent


class Lake:
    def __init__(self, spark, raw, root):
        self.spark, self.raw, self.root = spark, Path(raw), Path(root)
        self.rules = yaml.safe_load((HERE / "contracts.yml").read_text())

    def path(self, name):
        return str(self.root / name.replace(".", "/"))

    def read(self, name):
        return self.spark.read.format("delta").load(self.path(name))

    def write(self, df, name, mode="overwrite"):
        # Delta writes the smallest and largest value of every column into its log. For names and emails that would leave
        # personal data in a file that VACUUM never cleans, so statistics are switched off.
        (df.write.format("delta").mode(mode).option("overwriteSchema", "true" if mode == "overwrite" else "false")
           .option("delta.dataSkippingNumIndexedCols", "0").save(self.path(name)))
        return self.read(name)
