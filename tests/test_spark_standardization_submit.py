import json

import pytest

from tests import test_spark_scheduled_tokenplan as scheduled_fixtures

config = scheduled_fixtures.config
ROOT = scheduled_fixtures.ROOT


@pytest.mark.parametrize(
    "channel,dataset,version,partition,shuffle,reads",
    [
        ("tokenplan", "token-plan", "v013", "dt=2026-09-15", 512, 256),
        ("boyue", "boyue-rich", "v005", "2026-09-15", 256, 128),
        ("deepinfra", "deep-infra", "v005", "dt=2026-09-15", 256, 128),
        ("freerouter", "free-router", "v010", "dt=2026-09-15", 256, 128),
    ],
)
def test_node_plan_uses_active_source_and_channel_routes(
    config, monkeypatch, tmp_path, channel, dataset, version, partition, shuffle, reads
):
    monkeypatch.syspath_prepend(str(ROOT / "spark"))
    import submit_standardization as launcher
    import tokenplan_normalize as normalizer

    monkeypatch.setattr(launcher, "PARQUET_PYTHON", tmp_path / "parquet/bin/python")
    base = json.loads(config.read_text())
    base["submit_args"].extend(
        ["--retain-s3-auxiliary", "--job-arg=--shuffle-partitions", "--job-arg=11"]
    )
    spec = launcher.channel_config(base, channel, ROOT)
    assert "--retain-s3-auxiliary" in base["submit_args"]
    config.write_text(json.dumps(spec))
    options = launcher.submit_scheduler.parser().parse_args(
        ["--config", str(config), "--biz-date", "2026-09-15"]
    )
    args, plan, public = launcher.submit_scheduler.make_plan(options)
    assert (
        args.project_root == ROOT
        and public["profile"] == "starter"
        and not public["s3_access_from_worker"]
    )
    assert (
        args.input_uri
        == f"s3://agent-trajectory/lakehouse/{dataset}/masked-raw/v002/{partition}/"
    )
    assert (
        args.output_uri
        == f"s3://agent-trajectory/lakehouse/{dataset}/normalized/{version}/dt=2026-09-15/"
    )
    job_args = plan["command"][plan["command"].index("--input-uri") :]
    task = normalizer.build_config(job_args)
    assert task.input_format == channel and not task.retain_s3_auxiliary
    assert task.shard_workspace == str(tmp_path / "daily-shards")
    assert (task.shuffle_partitions, task.default_parallelism) == (shuffle, reads)
    if channel in {"boyue", "deepinfra"}:
        assert args.arm_python == launcher.PARQUET_PYTHON


def test_tokenplan_v012_override_uses_sharded_launcher(config, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "spark"))
    import submit_standardization as launcher

    monkeypatch.setattr(launcher, "BASE_CONFIG", config)
    monkeypatch.setattr(launcher, "spark_submit", lambda: "/opt/spark/bin/spark-submit")
    assert (
        launcher.main(
            [
                "--channel",
                "tokenplan",
                "--biz-date",
                "2026-11-16",
                "--output-version",
                "v012",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["output_uri"].endswith("/token-plan/normalized/v012/dt=2026-11-16/")
    assert plan["input_uri"].endswith("/token-plan/masked-raw/v002/dt=2026-11-16/")
    assert plan["profile"] == "starter" and not plan["execute"]
