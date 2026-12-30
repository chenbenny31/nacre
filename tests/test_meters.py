import subprocess

import pytest

from nacre.backends import meters


def add_process(proc, pid, group, anonymous_kb=0, file_kb=0, read_bytes=0, name="vllm",
                parent=1):
    folder = proc / str(pid)
    folder.mkdir(parents=True)
    # Fields after the name: state, parent, group.
    (folder / "stat").write_text(f"{pid} ({name}) S {parent} {group} {group} 0 -1\n")
    (folder / "smaps_rollup").write_text(
        f"Rss: 1 kB\nPss_Anon: {anonymous_kb} kB\nPss_File: {file_kb} kB\nPss_Shmem: 0 kB\n")
    (folder / "io").write_text(f"rchar: 5\nread_bytes: {read_bytes}\nwrite_bytes: 0\n")


def test_only_the_leaders_group_counts(tmp_path):
    add_process(tmp_path, 100, 100, anonymous_kb=10, file_kb=4, read_bytes=1000)
    add_process(tmp_path, 101, 100, anonymous_kb=20, read_bytes=500, name="Engine Core) x")
    add_process(tmp_path, 200, 200, anonymous_kb=999, read_bytes=999)
    (tmp_path / "self").mkdir()
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {101: 3 << 30, 200: 1 << 30})
    sampler.sample()
    reading = sampler.meters()
    assert reading.host_peak_bytes == 30 * 1024
    assert reading.mapped_file_peak_bytes == 4 * 1024
    assert reading.gpu_sampled_peak_bytes == 3 << 30
    assert reading.device_read_bytes == 1500
    assert reading.cache_state == "unknown"


def remove_process(proc, pid):
    for name in ("stat", "smaps_rollup", "io"):
        (proc / str(pid) / name).unlink()
    (proc / str(pid)).rmdir()


def test_peaks_hold_and_an_orphan_that_exits_keeps_its_reads(tmp_path):
    add_process(tmp_path, 100, 100, anonymous_kb=10, read_bytes=100)
    add_process(tmp_path, 101, 100, anonymous_kb=50, read_bytes=700)
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {})
    sampler.sample()
    remove_process(tmp_path, 101)
    sampler.sample()
    reading = sampler.meters()
    assert reading.host_peak_bytes == 60 * 1024
    assert reading.device_read_bytes == 800
    assert reading.gpu_sampled_peak_bytes == 0


def test_a_reaped_worker_is_counted_once_through_its_parent(tmp_path):
    add_process(tmp_path, 100, 100, read_bytes=1000)
    add_process(tmp_path, 101, 100, read_bytes=500, parent=100)
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {})
    sampler.sample()
    assert sampler.meters().device_read_bytes == 1500
    remove_process(tmp_path, 101)
    # On reaping, Linux folds the child's reads into the parent's counter.
    (tmp_path / "100" / "io").write_text("read_bytes: 1500\n")
    sampler.sample()
    assert sampler.meters().device_read_bytes == 1500


def test_the_combined_peak_is_simultaneous_and_gaps_are_counted(tmp_path):
    add_process(tmp_path, 100, 100, anonymous_kb=10, file_kb=50)
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {}, cache_state="partial")
    sampler.sample()
    (tmp_path / "100" / "smaps_rollup").write_text(
        "Pss_Anon: 40 kB\nPss_File: 0 kB\nPss_Shmem: 0 kB\n")
    add_process(tmp_path, 101, 100, anonymous_kb=1)
    (tmp_path / "101" / "smaps_rollup").unlink()
    sampler.sample()
    reading = sampler.meters()
    assert (reading.host_peak_bytes, reading.mapped_file_peak_bytes) == (40 * 1024, 50 * 1024)
    assert reading.host_combined_peak_bytes == 60 * 1024
    assert reading.incomplete_samples == 1
    assert reading.host_current_bytes is None
    assert reading.cache_state == "partial"


def test_recent_ram_and_reads_are_distinct_from_lifetime_peaks(tmp_path):
    add_process(tmp_path, 100, 100, anonymous_kb=50, file_kb=20, read_bytes=1000)
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {})
    sampler.sample()
    before = sampler.meters()
    assert before.host_current_bytes == 70 * 1024
    assert sampler.meters().reads_since(before) is None  # No new sample during a short reply.
    (tmp_path / "100" / "io").write_text("read_bytes: 1800\n")
    (tmp_path / "100" / "smaps_rollup").write_text(
        "Pss_Anon: 20 kB\nPss_File: 8 kB\nPss_Shmem: 0 kB\n")
    sampler.sample()
    after = sampler.meters()
    assert after.host_combined_peak_bytes == 70 * 1024
    assert after.host_current_bytes == 28 * 1024
    assert after.reads_since(before) == 800
    sampler.sample()
    assert sampler.meters().reads_since(after) == 0
    (tmp_path / "100" / "io").write_text("read_bytes: 1\n")
    sampler.sample()
    assert sampler.meters().reads_since(after) is None
    (tmp_path / "100" / "io").unlink()
    sampler.sample()
    assert sampler.meters().reads_since(after) is None
    assert sampler.meters().host_current_bytes is None


def test_residency_maps_to_cold_partial_and_warm(monkeypatch):
    def fincore(output):
        return lambda arguments, **options: subprocess.CompletedProcess(arguments, 0, output)

    monkeypatch.setattr(subprocess, "run", fincore("0 100\n4096 100\n"))
    assert meters.resident_share(["a", "b"]) == 0.5
    assert meters.cache_state(["a", "b"]) == "partial"
    monkeypatch.setattr(subprocess, "run", fincore("1 1000\n"))
    assert meters.cache_state(["a"]) == "cold"
    monkeypatch.setattr(subprocess, "run", fincore("1000 1000\n"))
    assert meters.cache_state(["a"]) == "warm"


def test_evict_runs_on_a_plain_file(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"x" * 8192)
    meters.evict([tmp_path / "weights.bin"])


def test_unknown_stays_none_rather_than_zero(tmp_path):
    def fail():
        raise subprocess.CalledProcessError(1, "nvidia-smi")

    sampler = meters.GroupSampler(100, tmp_path, gpu_query=fail)
    sampler.sample()
    reading = sampler.meters()
    assert reading.gpu_sampled_peak_bytes is None
    assert reading.host_peak_bytes is None
    assert reading.device_read_bytes is None


def test_a_per_process_gpu_value_that_is_not_a_number_is_unknown(monkeypatch):
    def query(arguments, **options):
        return subprocess.CompletedProcess(arguments, 0, "100, [N/A]\n")

    monkeypatch.setattr(subprocess, "run", query)
    with pytest.raises(ValueError):
        meters.gpu_memory_by_pid()


def test_the_thread_samples_until_stopped(tmp_path):
    add_process(tmp_path, 100, 100, anonymous_kb=1)
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {}, interval=0.01)
    sampler.start()
    sampler.stop()
    assert sampler.meters().host_peak_bytes == 1024
