"""One engine server in its own session: start it, wait for health, meter it, stop its group."""

import os
import platform
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from nacre.backends import Meters, meters
from nacre.serve import is_healthy

STARTUP_TIMEOUT_SECONDS = 900
STOP_TIMEOUT_SECONDS = 60


class ManagedServer:
    def __init__(self, engine: str, base_url: str, log_path: Path,
                 startup_timeout: float = STARTUP_TIMEOUT_SECONDS):
        self.engine = engine
        self.base_url = base_url
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self._process = None
        self._log_file = None
        self._sampler = None

    def start(self, arguments: Sequence[str], environment: Mapping[str, str],
              cache_state: str = "unknown") -> None:
        if is_healthy(self.base_url):
            # Its model and settings would be unknown.
            raise RuntimeError(f"another server already answers at {self.base_url}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._log_file = open(self.log_path, "w")
            # Its own session, so stop can reach the engine's worker processes too.
            self._process = subprocess.Popen(list(arguments), stdout=self._log_file,
                                             stderr=subprocess.STDOUT, env=dict(environment),
                                             start_new_session=True)
            # Started before loading, so the peaks include it.
            sampler = meters.MacSampler if platform.system() == "Darwin" else meters.GroupSampler
            self._sampler = sampler(self._process.pid, cache_state=cache_state)
            self._sampler.start()
            self._wait_until_healthy()
        except BaseException:
            self.stop()
            raise

    def _wait_until_healthy(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"{self.engine} exited with code {self._process.returncode}; "
                                   f"see {self.log_path}")
            if is_healthy(self.base_url):
                return
            time.sleep(1)
        raise RuntimeError(f"{self.engine} did not become healthy in time; see {self.log_path}")

    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def healthy(self) -> bool:
        return self.running() and is_healthy(self.base_url)

    def meters(self) -> Meters:
        """Peaks since the last start; still readable after stop."""
        if self._sampler is None:
            return Meters(None, None, None, None, "unknown")
        return self._sampler.meters()

    def stop(self) -> None:
        if self._process is not None:
            # SIGINT to the leader alone is the engines' own shutdown path.
            if self._process.poll() is None:
                self._process.send_signal(signal.SIGINT)
                try:
                    self._process.wait(timeout=STOP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
            # The session's group id is the leader's pid, and workers outlive a dead leader.
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._process.wait()
        if self._sampler is not None:
            self._sampler.stop()
        if self._log_file is not None:
            self._log_file.close()
        self._process = self._log_file = None
