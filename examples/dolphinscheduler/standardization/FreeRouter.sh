#!/usr/bin/env bash
# DolphinScheduler Shell 节点。自定义参数 biz_date 为 DATE，值为 $[yyyy-MM-dd]。
set -euo pipefail
umask 077
unset PYSPARK_DRIVER_PYTHON PYSPARK_PYTHON
export PYTHONUNBUFFERED=1
tf_project=/share/gezhilong/trajfoundry-spark
exec "$tf_project/.venv/bin/python" -B "$tf_project/spark/submit_standardization.py" \
    --channel freerouter --biz-date '${biz_date}' --execute
