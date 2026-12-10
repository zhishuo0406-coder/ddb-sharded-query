"""可选扩展：在线扩缩容（Online Resharding）双写路由与迁移状态机。

核心状态流转：
  STABLE (epoch=e)
    -> MIGRATING (双写开启 + 等待旧单写排空 + 单调版本保护的后台分批回填)
    -> ATOMIC CUTOVER (等待在途双写排空 + 原子切换 active_partitioner, epoch=e+1)
    -> GC (清理旧分片残留键；缩容时安全下线已迁空的分片进程)
"""

from __future__ import annotations

import threading
import time
from typing import Any

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.sharding import Partitioner, build_partitioner


class OnlineReshardManager:
    """支持并发读写零中断的在线扩缩容管理器（支持扩容 N→N+1 与缩容 N→N-1）。"""

    def __init__(
        self,
        cluster: ShardCluster,
        strategy: str = "consistent_hash",
        virtual_nodes: int = 150,
    ) -> None:
        self.cluster = cluster
        self.strategy = strategy
        self.virtual_nodes = virtual_nodes

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self.epoch: int = 1
        self.state: str = "STABLE"  # "STABLE" | "MIGRATING"
        self.active_partitioner: Partitioner = build_partitioner(
            strategy=strategy,
            num_shards=cluster.num_shards,
            virtual_nodes=virtual_nodes,
        )
        self.target_partitioner: Partitioner | None = None

        self._version_counter: int = 0
        self._active_writes: int = 0
        self._active_reads: int = 0
        self._cutover_pending: bool = False
        self.dual_write_count: int = 0
        # 记录迁移窗口内被双写到旧分片的键，确保切换后 GC 一并清理，做到零孤儿重复键
        self._dual_written_old_keys: dict[int, set[str]] = {}

    def bulk_load_initial(self, kv_pairs: dict[str, Any]) -> dict[int, int]:
        """初始化阶段按当前活跃分片策略批量装载数据。"""
        with self._lock:
            part = self.active_partitioner
            buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(self.cluster.num_shards)}
            for k, v in kv_pairs.items():
                self._version_counter += 1
                sid = part.locate(k)
                buckets[sid].append({"key": str(k), "value": v, "version": self._version_counter})

        self.cluster.post_all("/kv/put_batch", lambda sid: {"items": buckets[sid]})
        return {sid: len(buckets[sid]) for sid in range(self.cluster.num_shards)}

    def client_put(self, key: str, value: Any) -> dict[str, Any]:
        """客户端并发写入：MIGRATING 期间自动触发双写，并携带全局单调版本号防止被旧回填覆盖。"""
        with self._cond:
            # 原子切换微秒屏障期间短暂阻塞新写入，保证切换瞬间无遗漏
            while self._cutover_pending:
                self._cond.wait()
            self._version_counter += 1
            ver = self._version_counter
            old_p = self.active_partitioner
            new_p = self.target_partitioner
            self._active_writes += 1

        dual_written = False
        old_sid = old_p.locate(key)
        try:
            self.cluster.post_shard(old_sid, "/kv/put", {"key": str(key), "value": value, "version": ver})
            if new_p is not None:
                new_sid = new_p.locate(key)
                if new_sid != old_sid:
                    self.cluster.post_shard(new_sid, "/kv/put", {"key": str(key), "value": value, "version": ver})
                    dual_written = True
            return {"ok": True, "version": ver, "dual_written": dual_written}
        finally:
            with self._cond:
                if dual_written:
                    self.dual_write_count += 1
                    self._dual_written_old_keys.setdefault(old_sid, set()).add(str(key))
                self._active_writes -= 1
                if self._active_writes == 0:
                    self._cond.notify_all()

    def client_get(self, key: str) -> dict[str, Any]:
        """客户端并发读取：按当前已提交的 active_partitioner 路由，并登记在途读计数供缩容优雅排空。"""
        with self._cond:
            part = self.active_partitioner
            self._active_reads += 1
        try:
            sid = part.locate(key)
            res, _, _ = self.cluster.post_shard(sid, "/kv/get", {"key": str(key)})
            return res
        finally:
            with self._cond:
                self._active_reads -= 1
                if self._active_reads == 0:
                    self._cond.notify_all()

    def _run_online_transition(self, target_num_shards: int, is_scale_out: bool, batch_size: int = 250) -> dict[str, Any]:
        t_total_start = time.perf_counter()
        old_num = self.cluster.num_shards
        dual_before = self.dual_write_count

        # 阶段 1：若是扩容，先动态启动新分片 OS 进程（此时尚未承接读流量）
        added_shard_id: int | None = None
        if is_scale_out:
            added_shard_id = self.cluster.add_shard()

        new_p = build_partitioner(
            strategy=self.strategy,
            num_shards=target_num_shards,
            virtual_nodes=self.virtual_nodes,
        )

        # 阶段 2：开启双写并等待所有“开启前发出的单写”排空，防止回填漏掉在途写入
        with self._cond:
            self._cutover_pending = True
            while self._active_writes > 0:
                self._cond.wait()
            old_p = self.active_partitioner
            self.target_partitioner = new_p
            self.state = "MIGRATING"
            self._dual_written_old_keys.clear()
            self._cutover_pending = False
            self._cond.notify_all()

        # 阶段 3：后台分批回填（按单调版本写入目标分片，新双写版本更高，永不被旧快照覆盖）
        migrated_keys = 0
        skipped_stale_overwrites = 0
        stale_keys_by_old_shard: dict[int, list[str]] = {}
        export_shards = list(range(old_num))

        for sid in export_shards:
            exp_res, _, _ = self.cluster.post_shard(sid, "/kv/export_all", {})
            items = exp_res["items"]
            dest_buckets: dict[int, list[dict[str, Any]]] = {}
            moved_from_sid: list[str] = []

            for item in items:
                k = item["key"]
                dest = new_p.locate(k)
                if dest != sid:
                    dest_buckets.setdefault(dest, []).append(item)
                    moved_from_sid.append(k)

            stale_keys_by_old_shard[sid] = moved_from_sid
            for dest_sid, dest_items in dest_buckets.items():
                for offset in range(0, len(dest_items), batch_size):
                    chunk = dest_items[offset : offset + batch_size]
                    put_res, _, _ = self.cluster.post_shard(dest_sid, "/kv/put_batch", {"items": chunk})
                    migrated_keys += put_res["applied"]
                    skipped_stale_overwrites += put_res["skipped_stale"]
                    # 轻微让出调度片，保证并发客户端请求在迁移窗口内充分穿插执行
                    time.sleep(0.002)

        # 阶段 4：原子切换路由（仅在排空在途双写的极短瞬间阻塞写入）
        t_cut_start = time.perf_counter()
        with self._cond:
            self._cutover_pending = True
            while self._active_writes > 0:
                self._cond.wait()
            self.active_partitioner = new_p
            self.target_partitioner = None
            self.state = "STABLE"
            self.epoch += 1
            new_epoch = self.epoch
            self._cutover_pending = False
            self._cond.notify_all()
        cutover_pause_ms = round((time.perf_counter() - t_cut_start) * 1000.0, 3)

        # 阶段 5：优雅排空切换前发出的在途读请求，避免旧键被提前 GC 或访问已下线分片导致读失败
        with self._cond:
            while self._active_reads > 0:
                self._cond.wait()

        # 清理旧分片上的已迁出残留键（合并回填清单与窗口内双写清单）；若是缩容，安全下线已迁空分片
        gc_removed = 0
        surviving_shards = target_num_shards
        with self._lock:
            dual_stale_snapshot = {sid: set(ks) for sid, ks in self._dual_written_old_keys.items()}
            self._dual_written_old_keys.clear()

        for sid in range(old_num):
            merged_stale = set(stale_keys_by_old_shard.get(sid, [])) | dual_stale_snapshot.get(sid, set())
            stale_list = [k for k in merged_stale if new_p.locate(k) != sid]
            if not stale_list:
                continue
            if sid < surviving_shards:
                del_res, _, _ = self.cluster.post_shard(sid, "/kv/delete_batch", {"keys": stale_list})
                gc_removed += del_res["removed"]
            else:
                gc_removed += len(stale_list)

        removed_shard_id: int | None = None
        if not is_scale_out:
            removed_shard_id = self.cluster.remove_last_shard()

        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        shard_counts = [s["kv_keys"] for s in self.cluster.stats_all()]

        return {
            "action": "scale_out" if is_scale_out else "scale_in",
            "transition": f"{old_num}->{target_num_shards}",
            "strategy": self.strategy,
            "new_epoch": new_epoch,
            "added_shard_id": added_shard_id,
            "removed_shard_id": removed_shard_id,
            "backfill_migrated_keys": migrated_keys,
            "stale_backfill_protected_count": skipped_stale_overwrites,
            "concurrent_dual_writes": self.dual_write_count - dual_before,
            "gc_removed_stale_keys": gc_removed,
            "cutover_pause_ms": cutover_pause_ms,
            "total_elapsed_ms": total_ms,
            "post_shard_key_counts": shard_counts,
        }

    def scale_out(self) -> dict[str, Any]:
        """在线扩容：动态新增 1 个分片进程并零停机迁移。"""
        return self._run_online_transition(self.cluster.num_shards + 1, is_scale_out=True)

    def scale_in(self) -> dict[str, Any]:
        """在线缩容：将最后一个分片的数据零停机迁回剩余分片并安全下线该进程。"""
        if self.cluster.num_shards <= 1:
            raise ValueError("Cannot scale in below 1 shard")
        return self._run_online_transition(self.cluster.num_shards - 1, is_scale_out=False)
