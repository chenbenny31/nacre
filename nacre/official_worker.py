"""Runs lcb_runner's own evaluator inside the sandbox and writes what it returned."""

import json
import resource
import sys

import numpy


def main() -> None:
    job_path, output_path, lcb_runner_root = sys.argv[1:4]
    with open(job_path) as handle:
        job = json.load(handle)
    sys.path.insert(0, lcb_runner_root)
    from lcb_runner.evaluation import codegen_metrics, testing_util

    official_guard = testing_util.reliability_guard

    def guard_with_memory_limit(maximum_memory_bytes=None):
        # The one change to the official run: the same address-space limit our own runner sets.
        resource.setrlimit(resource.RLIMIT_AS, (job["memory_bytes"], job["memory_bytes"]))
        official_guard()

    testing_util.reliability_guard = guard_with_memory_limit
    _, results, metadata = codegen_metrics(
        job["samples"],
        job["generations"],
        k_list=[1],
        num_process_evaluate=job["workers"],
        timeout=job["timeout_seconds"],
    )
    graded = [
        [
            {
                # The official pass rule, from pass_k_utils.compute_metrics_from_results.
                "passed": bool(numpy.all(numpy.array(test_results) > 0)),
                "results_length": len(test_results),
                "error_code": json.loads(sample_metadata).get("error_code"),
            }
            for test_results, sample_metadata in zip(results[index], metadata[index])
        ]
        for index in range(len(job["samples"]))
    ]
    with open(output_path, "w") as handle:
        json.dump(graded, handle)


if __name__ == "__main__":
    main()
