# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Driver prepares environment configuration; workers initialize on SDK use."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path

from rl_lens import TraceConfig, flush, get_runtime_envs, initialize_run, stage


class Worker:
    def run(self, value: int) -> dict:
        with stage("example.compute", role="example_worker") as operation:
            result = value * value
        flush()
        return {
            "value": result,
            "pid": os.getpid(),
            "run_id": TraceConfig.from_env().run_id,
            "recorded": operation.span is not None,
        }


def main() -> None:
    import ray

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    # Only the driver initializes the run; workers receive its environment.
    os.environ["RL_LENS_ENABLED"] = "true"
    os.environ["RL_LENS_EXPORTER"] = "file"
    initialize_run(args.run_id)
    ray.init(
        address="local",
        num_cpus=2,
        include_dashboard=False,
        runtime_env={"env_vars": get_runtime_envs()},
    )
    try:
        worker_class = ray.remote(num_cpus=1)(Worker)
        workers = [worker_class.remote() for _ in range(2)]
        results = ray.get([worker.run.remote(value) for value, worker in enumerate(workers, 2)])
        assert [result["value"] for result in results] == [4, 9]
        assert all(result["run_id"] == os.environ["RL_LENS_RUN_ID"] and result["recorded"] for result in results)
        assert len({result["pid"] for result in results}) == 2
        assert os.getpid() not in {result["pid"] for result in results}
        root = Path(tempfile.gettempdir()) / "rl-lens-traces" / args.run_id
        assert len(list(root.glob("*.jsonl"))) == 2
        logging.getLogger(__name__).info("Verified two worker-local providers; traces: %s", root)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
