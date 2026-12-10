"""本地多进程分片集群管理器与 HTTP RPC 通信封装。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


class ShardUnavailableError(RuntimeError):
    """当目标分片不可达、超时或返回服务端错误时抛出，禁止静默返回残缺结果。"""

    def __init__(self, shard_id: int, url: str, reason: str) -> None:
        super().__init__(f"Shard {shard_id} ({url}) unavailable: {reason}")
        self.shard_id = shard_id
        self.url = url
        self.reason = reason


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class ShardCluster:
    """管理 N 个本地独立分片进程及其 RPC 调用。"""

    def __init__(
        self,
        num_shards: int,
        host: str = "127.0.0.1",
        project_root: str | None = None,
        rpc_timeout: float = 5.0,
    ) -> None:
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        self.num_shards = num_shards
        self.host = host
        self.project_root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.rpc_timeout = rpc_timeout
        self.ports: dict[int, int] = {}
        self.urls: dict[int, str] = {}
        self.processes: dict[int, subprocess.Popen[bytes]] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(8, num_shards * 4))

    def __enter__(self) -> "ShardCluster":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    def start(self) -> None:
        """启动 N 个独立 OS 分片进程并等待全部健康检查通过。"""
        for shard_id in range(self.num_shards):
            port = _find_free_port(self.host)
            self.ports[shard_id] = port
            self.urls[shard_id] = f"http://{self.host}:{port}"
            self._spawn_shard(shard_id, port)

        for shard_id in range(self.num_shards):
            self._wait_healthy(shard_id, timeout=10.0)

    def _spawn_shard(self, shard_id: int, port: int) -> None:
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = self.project_root if not existing_pp else f"{self.project_root}{os.pathsep}{existing_pp}"
        cmd = [
            sys.executable,
            "-m",
            "ddb_sharding.shard_server",
            "--shard-id",
            str(shard_id),
            "--host",
            self.host,
            "--port",
            str(port),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=self.project_root,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self.processes[shard_id] = proc

    def _wait_healthy(self, shard_id: int, timeout: float = 10.0) -> None:
        deadline = time.perf_counter() + timeout
        last_err = ""
        while time.perf_counter() < deadline:
            proc = self.processes[shard_id]
            if proc.poll() is not None:
                stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                raise RuntimeError(f"Shard {shard_id} exited prematurely (code={proc.returncode}): {stderr_out}")
            try:
                resp = self.get_shard(shard_id, "/health", timeout=0.5)
                if resp.get("ok"):
                    return
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                time.sleep(0.05)
        raise RuntimeError(f"Shard {shard_id} failed to become healthy within {timeout}s: {last_err}")

    def peer_map(self) -> dict[str, str]:
        return {str(sid): url for sid, url in self.urls.items()}

    def get_shard(self, shard_id: int, path: str, timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.urls[shard_id]}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.rpc_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ShardUnavailableError(shard_id, url, str(exc)) from exc

    def post_shard(
        self,
        shard_id: int,
        path: str,
        payload: dict[str, Any],
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], int, int]:
        """向指定分片发送 POST JSON 请求，返回 (响应 dict, 请求字节数, 响应字节数)。"""
        url = f"{self.urls[shard_id]}{path}"
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.rpc_timeout) as resp:
                body = resp.read()
                data = json.loads(body.decode("utf-8"))
                if not data.get("ok", False):
                    raise ShardUnavailableError(shard_id, url, data.get("error", "Unknown shard error"))
                return data, len(raw), len(body)
        except ShardUnavailableError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ShardUnavailableError(shard_id, url, str(exc)) from exc

    def post_all(
        self,
        path: str,
        payload_factory: Any,
        shard_ids: list[int] | None = None,
        timeout: float | None = None,
    ) -> list[tuple[int, dict[str, Any], int, int]]:
        """并发向目标分片发送请求并按 shard_id 顺序回收结果。"""
        targets = shard_ids if shard_ids is not None else list(range(self.num_shards))

        def _call(sid: int) -> tuple[int, dict[str, Any], int, int]:
            payload = payload_factory(sid) if callable(payload_factory) else payload_factory
            res, req_b, resp_b = self.post_shard(sid, path, payload, timeout=timeout)
            return sid, res, req_b, resp_b

        futures = [self._pool.submit(_call, sid) for sid in targets]
        return [f.result() for f in futures]

    def reset_all(self) -> None:
        self.post_all("/reset", {})

    def set_simulated_work_ms(self, work_ms: float) -> None:
        self.post_all("/config", {"simulated_work_ms": work_ms})

    def stats_all(self) -> list[dict[str, Any]]:
        return [self.get_shard(sid, "/stats") for sid in range(self.num_shards)]

    def kill_shard(self, shard_id: int) -> None:
        """破坏实验专用：强杀指定分片进程。"""
        proc = self.processes.get(shard_id)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    def restart_shard(self, shard_id: int) -> None:
        """在原端口重启已终止的分片进程。"""
        self.kill_shard(shard_id)
        port = self.ports[shard_id]
        self._spawn_shard(shard_id, port)
        self._wait_healthy(shard_id, timeout=10.0)

    def add_shard(self) -> int:
        """在线扩容：动态向运行中的集群拉起一个全新分片进程并返回其 shard_id。"""
        new_id = self.num_shards
        port = _find_free_port(self.host)
        self.ports[new_id] = port
        self.urls[new_id] = f"http://{self.host}:{port}"
        self._spawn_shard(new_id, port)
        self._wait_healthy(new_id, timeout=10.0)
        self.num_shards += 1
        return new_id

    def remove_last_shard(self) -> int:
        """在线缩容：在数据已迁出并完成路由切换后，下线最后一个分片进程。"""
        if self.num_shards <= 1:
            raise ValueError("Cannot remove the last remaining shard")
        removed_id = self.num_shards - 1
        proc = self.processes.pop(removed_id, None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        self.ports.pop(removed_id, None)
        self.urls.pop(removed_id, None)
        self.num_shards -= 1
        return removed_id

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
        for proc in self.processes.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in self.processes.values():
            if proc.poll() is None:
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        self.processes.clear()
