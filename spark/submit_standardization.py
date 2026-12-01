"""Submit one channel and business date through the Worker-safe Spark launcher."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import submit_scheduler

BASE_CONFIG = Path(
    "/share/gezhilong/trajfoundry-spark-runtime/production/tokenplan.json"
)
PARQUET_PYTHON = (
    BASE_CONFIG.parents[1] / "python/boyue-deepinfra-20261101-aarch64/bin/python3.11"
)
CHANNELS = {
    "tokenplan": ("token-plan", "v013", 512, 256),
    "boyue": ("boyue-rich", "v005", 256, 128),
    "deepinfra": ("deep-infra", "v005", 256, 128),
    "freerouter": ("free-router", "v010", 256, 128),
}


def channel_config(base, channel, project_root, *, output_version=None):
    dataset, version, shuffle, reads = CHANNELS[channel]
    if output_version is not None:
        if channel != "tokenplan" or output_version != "v012":
            raise ValueError("the v012 output override requires TokenPlan")
        version = output_version
    # argparse takes the last value of these scalar options. Inherit the base
    # cluster settings and append the routing and partition sizes for this node.
    fixed = [arg for arg in base["submit_args"] if arg != "--retain-s3-auxiliary"]
    fixed.extend(
        [
            "--project-root",
            str(project_root),
            "--profile",
            "starter",
            "--input-format",
            channel,
            "--shard-workspace",
            str(Path(base["runs_parent"]) / "daily-shards"),
            "--job-arg=--shuffle-partitions",
            f"--job-arg={shuffle}",
            "--job-arg=--read-parallelism",
            f"--job-arg={reads}",
        ]
    )
    if channel in {"boyue", "deepinfra"}:
        fixed.extend(["--arm-python", str(PARQUET_PYTHON)])
    lakehouse = f"s3://agent-trajectory/lakehouse/{dataset}"
    return {
        "submit_args": fixed,
        "input_base_uri": f"{lakehouse}/masked-raw/v002/",
        "output_base_uri": f"{lakehouse}/normalized/{version}/",
        "runs_parent": base["runs_parent"],
    }


def spark_submit():
    override = os.environ.get("TF_SPARK_SUBMIT")
    if override:
        candidates = [Path(override)]
    else:
        candidates = []
        if os.environ.get("SPARK_HOME"):
            candidates.append(Path(os.environ["SPARK_HOME"]) / "bin/spark-submit")
        candidates.extend(
            [
                Path("/opt/soft/spark/bin/spark-submit"),
                Path("/opt/spark/bin/spark-submit"),
            ]
        )
        if on_path := shutil.which("spark-submit"):
            candidates.append(Path(on_path))
    for candidate in candidates:
        if (
            candidate.is_absolute()
            and candidate.is_file()
            and os.access(candidate, os.X_OK)
        ):
            return str(candidate)
    raise FileNotFoundError(
        "Set TF_SPARK_SUBMIT or SPARK_HOME to an executable spark-submit"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--channel", choices=CHANNELS, required=True)
    parser.add_argument("--biz-date", required=True)
    parser.add_argument("--output-version", choices=("v012",))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.output_version and args.channel != "tokenplan":
        parser.error("--output-version v012 requires --channel tokenplan")
    root = Path(__file__).resolve().parents[1]
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config = channel_config(
        base, args.channel, root, output_version=args.output_version
    )
    with tempfile.TemporaryDirectory(
        prefix="trajfoundry-schedule-", dir="/tmp"
    ) as work:
        path = Path(work) / "config.json"
        path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        command = [
            "--config",
            str(path),
            "--biz-date",
            args.biz_date,
            "--spark-submit",
            spark_submit(),
        ]
        if args.execute:
            command.append("--execute")
        return submit_scheduler.main(command)


if __name__ == "__main__":
    raise SystemExit(main())
