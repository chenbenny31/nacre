import subprocess

import pytest

from nacre.backends import meters


def add_process(proc, pid, group, anonymous_kb=0, file_kb=0, read_bytes=0, name="vllm"):
    folder = proc / str(pid)
    folder.mkdir(parents=True)
    # Fields after the name: state, parent, group.
    (folder / "stat").write_text(f"{pid} ({name}) S 1 {group} {group} 0 -1\n")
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


def test_peaks_hold_and_an_exited_worker_keeps_its_reads(tmp_path):
    add_process(tmp_path, 100, 100, anonymous_kb=10, read_bytes=100)
    add_process(tmp_path, 101, 100, anonymous_kb=50, read_bytes=700)
    sampler = meters.GroupSampler(100, tmp_path, gpu_query=lambda: {})
    sampler.sample()
    for name in ("stat", "smaps_rollup", "io"):
        (tmp_path / "101" / name).unlink()
    (tmp_path / "101").rmdir()
    sampler.sample()
    reading = sampler.meters()
    assert reading.host_peak_bytes == 60 * 1024
    assert reading.device_read_bytes == 800
    assert reading.gpu_sampled_peak_bytes == 0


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
