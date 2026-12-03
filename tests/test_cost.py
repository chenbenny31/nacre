import json

import pytest

from nacre import cost, gen

TEXT = """# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="base"} 3.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="base",reason="capacity"} 2.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="base",reason="deferred"} 5.0
vllm:inter_token_latency_seconds_bucket{engine="0",le="0.01",model_name="base"} 10.0
vllm:inter_token_latency_seconds_bucket{engine="0",le="+Inf",model_name="base"} 12.0
vllm:cache_config_info{block_size="64",enable_prefix_caching="True",odd="[a, b] {}"} 1.0
process_open_fds 28.0
"""


def test_metric_values_sum_over_labels_and_keep_histogram_bounds():
    values = cost.metric_values(TEXT)
    assert values[("vllm:num_preemptions_total", None)] == 3.0
    assert values[("vllm:num_requests_waiting_by_reason", None)] == 7.0
    assert values[("vllm:inter_token_latency_seconds_bucket", "0.01")] == 10.0
    assert values[("vllm:inter_token_latency_seconds_bucket", "+Inf")] == 12.0
    assert values[("process_open_fds", None)] == 28.0


def test_cache_config_reports_the_servers_prefix_caching_state():
    config = cost.cache_config(TEXT)
    assert config["enable_prefix_caching"] == "True"
    assert config["block_size"] == "64"
    assert config["kv_cache_size_tokens"] is None


def test_quantile_interpolates_inside_the_bucket_that_holds_the_rank():
    buckets = {"0.1": 10.0, "0.2": 30.0, "+Inf": 40.0}
    assert cost.quantile(buckets, 0.25) == pytest.approx(0.1)
    assert cost.quantile(buckets, 0.50) == pytest.approx(0.15)
    # A rank beyond the last finite bound can only be given as that bound.
    assert cost.quantile(buckets, 0.95) == pytest.approx(0.2)
    assert cost.quantile({"0.1": 0.0, "+Inf": 0.0}, 0.5) is None
    assert cost.quantile({}, 0.5) is None


def test_meter_times_the_block_and_records_counter_growth(fake_vllm, tmp_path, monkeypatch):
    readings = {
        "gpu_utilization_percent": 90.0,
        "gpu_memory_mebibytes": 9000.0,
        "gpu_power_watts": 180.0,
    }
    monkeypatch.setattr(cost, "read_gpu", lambda: dict(readings))
    monkeypatch.setattr(cost, "SAMPLE_INTERVAL_SECONDS", 0.05)
    sampling = gen.Sampling(samples=2, temperature=0.2, top_p=0.95, max_tokens=10)
    messages = [{"role": "user", "content": "question"}]
    gen.complete(fake_vllm.base_url, "base", messages, 1, sampling)
    fake_vllm.delay_seconds = 0.2
    with cost.Meter(fake_vllm.base_url, tmp_path / "metrics_ts.jsonl") as meter:
        gen.complete(fake_vllm.base_url, "base", messages, 2, sampling)
    record = meter.record()
    assert 0.2 <= meter.seconds < 2
    # Only the request inside the block counts: two samples of one and two tokens.
    assert record["server_generation_tokens"] == 3
    assert record["prefix_cache_queries"] == 10
    assert record["preemptions"] == 0
    assert record["kv_cache_usage_peak"] == 0.25
    assert record["requests_running_mean"] > 0
    assert record["gpu_memory_peak_mebibytes"] == 9000.0
    assert record["energy_watt_hours"] == pytest.approx(180.0 * meter.seconds / 3600)
    assert record["time_to_first_token_p50_seconds"] == pytest.approx(0.05)
    assert record["missed_samples"] == 0
    rows = [json.loads(line) for line in (tmp_path / "metrics_ts.jsonl").read_text().splitlines()]
    assert len(rows) >= 3 and rows[0]["gpu_power_watts"] == 180.0
    # The token counter is in the rows as a running total; the request before the block made 3.
    assert rows[0]["server_generation_tokens"] == 3


def test_a_failed_reading_is_counted_and_does_not_stop_the_job(fake_vllm, tmp_path, monkeypatch):
    def broken_gpu():
        raise OSError("nvidia-smi is gone")

    monkeypatch.setattr(cost, "read_gpu", broken_gpu)
    monkeypatch.setattr(cost, "SAMPLE_INTERVAL_SECONDS", 0.05)
    with cost.Meter(fake_vllm.base_url, tmp_path / "metrics_ts.jsonl") as meter:
        # Closing the socket makes every later reading fail at once.
        fake_vllm.shutdown()
        fake_vllm.server_close()
    record = meter.record()
    assert record["missed_samples"] >= 1
    assert record["gpu_memory_peak_mebibytes"] is None
    # The server stopped answering before the closing read, so no counter can be given.
    assert record["server_generation_tokens"] is None
