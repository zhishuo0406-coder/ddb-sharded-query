"""独立分片节点 HTTP 服务进程。

每个分片作为独立 OS 进程运行在独立本地端口上，内部维护：
1. KV 存储（支持 put / get / delete 及热点加盐桶计数）；
2. 分区表存储（支持批量写入、谓词下推扫描、本地部分聚合、本地哈希连接）；
3. 分片间直连传输（Peer-to-Peer Broadcast / Repartition Shuffle），精确统计跨分片传输行数与字节数。
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import urllib.request
from typing import Any

from ddb_sharding.protocol import compute_partial_aggs, filter_rows
from ddb_sharding.sharding import stable_hash


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> tuple[dict[str, Any], int]:
    """分片向对等分片发送 JSON POST 请求，返回 (响应 JSON, 发送字节数)。"""
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return json.loads(body.decode("utf-8")), len(raw)


class ShardStorageEngine:
    """单分片节点内存存储与本地执行引擎（线程安全）。"""

    def __init__(self, shard_id: int) -> None:
        self.shard_id = shard_id
        self._lock = threading.RLock()
        # KV 引擎（保存值与可选单调版本号，保证在线扩缩容后台回填不会覆盖更新的双写）
        self.kv: dict[str, Any] = {}
        self.kv_versions: dict[str, int] = {}
        # 关系表分区：table_name -> list[dict]
        self.tables: dict[str, list[dict[str, Any]]] = {}
        # 分片本地主键索引缓存：(table_name, pk_col) -> {pk_val: row_dict}，支持 GSI 回表 O(1) 定位
        self.table_pk_index: dict[tuple[str, str], dict[Any, dict[str, Any]]] = {}
        # 全局二级索引分区：index_name -> {str(sec_key): [{"pk": pk, "data_shard": sid}, ...]}
        self.gsi_indexes: dict[str, dict[str, list[dict[str, Any]]]] = {}
        # 临时缓冲区（用于接收 Broadcast / Repartition 发来的远程分区数据）
        self.temp_buffers: dict[str, list[dict[str, Any]]] = {}
        # 热点负载/请求统计
        self.request_count = 0
        self.kv_op_count = 0
        # 可选：模拟单分片磁盘/CPU 串行处理开销（毫秒），用于在热点实验中高保真观测排队与长尾延迟
        self.kv_work_lock = threading.Lock()
        self.simulated_work_ms: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self.kv.clear()
            self.kv_versions.clear()
            self.tables.clear()
            self.table_pk_index.clear()
            self.gsi_indexes.clear()
            self.temp_buffers.clear()
            self.request_count = 0
            self.kv_op_count = 0
            self.simulated_work_ms = 0.0

    def kv_put(self, key: str, value: Any, version: int | None = None) -> dict[str, Any]:
        with self.kv_work_lock:
            if self.simulated_work_ms > 0:
                time.sleep(self.simulated_work_ms / 1000.0)
            with self._lock:
                cur_ver = self.kv_versions.get(key, -1)
                applied = True
                if version is not None and version < cur_ver:
                    # 忽略过期的旧版本写入（如在线扩缩容中滞后的后台回填）
                    applied = False
                else:
                    self.kv[key] = value
                    self.kv_versions[key] = version if version is not None else (cur_ver + 1)
                self.kv_op_count += 1
                self.request_count += 1
                stored_ver = self.kv_versions.get(key, 0)
        return {"ok": True, "shard_id": self.shard_id, "key": key, "applied": applied, "version": stored_ver}

    def kv_get(self, key: str) -> dict[str, Any]:
        with self.kv_work_lock:
            if self.simulated_work_ms > 0:
                time.sleep(self.simulated_work_ms / 1000.0)
            with self._lock:
                self.kv_op_count += 1
                self.request_count += 1
                found = key in self.kv
                val = self.kv.get(key)
                ver = self.kv_versions.get(key, 0)
        return {"ok": True, "shard_id": self.shard_id, "found": found, "value": val, "version": ver}

    def kv_delete(self, key: str) -> dict[str, Any]:
        with self.kv_work_lock:
            with self._lock:
                self.kv_op_count += 1
                self.request_count += 1
                existed = key in self.kv
                self.kv.pop(key, None)
                self.kv_versions.pop(key, None)
        return {"ok": True, "shard_id": self.shard_id, "deleted": existed}

    def kv_export_all(self) -> dict[str, Any]:
        """导出当前分片全部 KV 记录及版本号（用于在线扩缩容后台回填）。"""
        with self._lock:
            self.request_count += 1
            items = [
                {"key": k, "value": v, "version": self.kv_versions.get(k, 0)}
                for k, v in self.kv.items()
            ]
        return {"ok": True, "shard_id": self.shard_id, "count": len(items), "items": items}

    def kv_put_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """批量写入 KV（按版本号做单调保护，防止旧回填覆盖新双写）。"""
        applied = 0
        skipped_stale = 0
        with self._lock:
            self.request_count += 1
            for item in items:
                k = str(item["key"])
                v = item["value"]
                ver = item.get("version")
                cur_ver = self.kv_versions.get(k, -1)
                if ver is not None and ver < cur_ver:
                    skipped_stale += 1
                    continue
                self.kv[k] = v
                self.kv_versions[k] = int(ver) if ver is not None else (cur_ver + 1)
                applied += 1
        return {
            "ok": True,
            "shard_id": self.shard_id,
            "applied": applied,
            "skipped_stale": skipped_stale,
        }

    def kv_delete_batch(self, keys: list[str]) -> dict[str, Any]:
        """批量清理在线扩缩容切换后不再归属本分片的旧键。"""
        removed = 0
        with self._lock:
            self.request_count += 1
            for k in keys:
                k_str = str(k)
                if k_str in self.kv:
                    del self.kv[k_str]
                    self.kv_versions.pop(k_str, None)
                    removed += 1
        return {"ok": True, "shard_id": self.shard_id, "removed": removed}

    def table_insert_batch(
        self,
        table: str,
        rows: list[dict[str, Any]],
        replace: bool = False,
        pk_col: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.request_count += 1
            if replace or table not in self.tables:
                self.tables[table] = list(rows)
                for k in [key for key in self.table_pk_index if key[0] == table]:
                    del self.table_pk_index[k]
            else:
                self.tables[table].extend(rows)
            if pk_col is not None:
                pk_map = self.table_pk_index.setdefault((table, pk_col), {})
                if replace:
                    pk_map.clear()
                for r in rows:
                    pk_map[r[pk_col]] = r
            total = len(self.tables[table])
        return {"ok": True, "shard_id": self.shard_id, "table": table, "inserted": len(rows), "total_rows": total}

    def table_upsert_row(self, table: str, pk_col: str, row: dict[str, Any]) -> dict[str, Any]:
        """按主键更新或插入单行，同时维护分片本地主键缓存。"""
        with self._lock:
            self.request_count += 1
            rows = self.tables.setdefault(table, [])
            pk_val = row[pk_col]
            pk_map = self.table_pk_index.setdefault((table, pk_col), {})
            if pk_val in pk_map:
                old_row = pk_map[pk_val]
                idx = rows.index(old_row)
                rows[idx] = row
                pk_map[pk_val] = row
                action = "updated"
            else:
                rows.append(row)
                pk_map[pk_val] = row
                action = "inserted"
        return {"ok": True, "shard_id": self.shard_id, "action": action}

    def table_delete_row(self, table: str, pk_col: str, pk_val: Any) -> dict[str, Any]:
        """按主键删除单行并返回被删除的旧行（供协调器同步清理 GSI）。"""
        with self._lock:
            self.request_count += 1
            rows = self.tables.get(table, [])
            pk_map = self.table_pk_index.get((table, pk_col))
            removed_row = None
            if pk_map is not None and pk_val in pk_map:
                removed_row = pk_map.pop(pk_val)
                rows.remove(removed_row)
            else:
                for i, r in enumerate(rows):
                    if r.get(pk_col) == pk_val:
                        removed_row = rows.pop(i)
                        break
        return {"ok": True, "shard_id": self.shard_id, "deleted": removed_row is not None, "old_row": removed_row}

    def table_get_by_keys(
        self,
        table: str,
        pk_col: str,
        keys: list[Any],
        predicates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """GSI 定向回表：仅按给定主键集合通过本地主键索引精确提取目标行（零全表扫描）。"""
        with self._lock:
            self.request_count += 1
            pk_map = self.table_pk_index.get((table, pk_col))
            if pk_map is None:
                # 首次回表时惰性构建本地主键索引
                pk_map = {r[pk_col]: r for r in self.tables.get(table, [])}
                self.table_pk_index[(table, pk_col)] = pk_map
            fetched = [pk_map[k] for k in keys if k in pk_map]
            matched = filter_rows(fetched, predicates)
        return {
            "ok": True,
            "shard_id": self.shard_id,
            "probed_keys": len(keys),
            "scanned_rows": len(fetched),
            "matched_rows": len(matched),
            "rows": matched,
        }

    def gsi_build_batch(self, index_name: str, entries: list[dict[str, Any]], replace: bool = True) -> dict[str, Any]:
        """批量写入本分片负责的全局二级索引条目：[{sec_key, pk, data_shard}]。"""
        with self._lock:
            self.request_count += 1
            idx = self.gsi_indexes.setdefault(index_name, {})
            if replace:
                idx.clear()
            for item in entries:
                sk = str(item["sec_key"])
                idx.setdefault(sk, []).append({"pk": item["pk"], "data_shard": int(item["data_shard"])})
        return {"ok": True, "shard_id": self.shard_id, "index_name": index_name, "entries": len(entries)}

    def gsi_put(self, index_name: str, sec_key: Any, pk: Any, data_shard: int) -> dict[str, Any]:
        with self._lock:
            self.request_count += 1
            idx = self.gsi_indexes.setdefault(index_name, {})
            posting = idx.setdefault(str(sec_key), [])
            # 去重更新同一主键的指针
            posting[:] = [p for p in posting if p["pk"] != pk]
            posting.append({"pk": pk, "data_shard": int(data_shard)})
        return {"ok": True, "shard_id": self.shard_id, "index_name": index_name}

    def gsi_delete(self, index_name: str, sec_key: Any, pk: Any) -> dict[str, Any]:
        with self._lock:
            self.request_count += 1
            idx = self.gsi_indexes.get(index_name, {})
            sk = str(sec_key)
            removed = 0
            if sk in idx:
                before = len(idx[sk])
                idx[sk] = [p for p in idx[sk] if p["pk"] != pk]
                removed = before - len(idx[sk])
                if not idx[sk]:
                    del idx[sk]
        return {"ok": True, "shard_id": self.shard_id, "removed": removed}

    def gsi_lookup(self, index_name: str, sec_key: Any) -> dict[str, Any]:
        with self._lock:
            self.request_count += 1
            idx = self.gsi_indexes.get(index_name, {})
            postings = list(idx.get(str(sec_key), []))
        return {
            "ok": True,
            "shard_id": self.shard_id,
            "index_name": index_name,
            "count": len(postings),
            "postings": postings,
        }

    def table_scan(self, table: str, predicates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """支持谓词下推的本地扫描。"""
        with self._lock:
            self.request_count += 1
            raw_rows = self.tables.get(table, [])
            matched = filter_rows(raw_rows, predicates)
        return {
            "ok": True,
            "shard_id": self.shard_id,
            "scanned_rows": len(raw_rows),
            "matched_rows": len(matched),
            "rows": matched,
        }

    def table_count(self, table: str, predicates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """仅返回过滤后行数统计（用于代价模型采样，无需回传整表数据）。"""
        with self._lock:
            self.request_count += 1
            raw_rows = self.tables.get(table, [])
            matched = filter_rows(raw_rows, predicates)
        return {
            "ok": True,
            "shard_id": self.shard_id,
            "scanned_rows": len(raw_rows),
            "matched_rows": len(matched),
        }

    def table_partial_agg(
        self,
        table: str,
        agg_specs: list[dict[str, Any]],
        predicates: list[dict[str, Any]] | None = None,
        group_by: str | None = None,
    ) -> dict[str, Any]:
        """分片端执行：先谓词下推过滤，再计算部分聚合。"""
        with self._lock:
            self.request_count += 1
            raw_rows = self.tables.get(table, [])
            filtered = filter_rows(raw_rows, predicates)
            partials = compute_partial_aggs(filtered, agg_specs, group_by=group_by)
        return {
            "ok": True,
            "shard_id": self.shard_id,
            "scanned_rows": len(raw_rows),
            "filtered_rows": len(filtered),
            "partials": partials,
        }

    def buffer_receive(self, buffer_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """接收来自其他分片的广播或重分区数据块。"""
        with self._lock:
            self.request_count += 1
            self.temp_buffers.setdefault(buffer_name, []).extend(rows)
            size = len(self.temp_buffers[buffer_name])
        return {"ok": True, "shard_id": self.shard_id, "buffer_name": buffer_name, "received": len(rows), "total": size}

    def buffer_clear(self, prefix: str | None = None) -> dict[str, Any]:
        with self._lock:
            if prefix is None:
                self.temp_buffers.clear()
            else:
                for k in [name for name in self.temp_buffers if name.startswith(prefix)]:
                    del self.temp_buffers[k]
        return {"ok": True, "shard_id": self.shard_id}

    def broadcast_push(
        self,
        table: str,
        predicates: list[dict[str, Any]] | None,
        target_buffer: str,
        peers: dict[str, str],
    ) -> dict[str, Any]:
        """广播阶段：将本分片过滤后的表切片推送给其余 N-1 个分片，自身直接写入本地缓冲。"""
        with self._lock:
            self.request_count += 1
            filtered = filter_rows(self.tables.get(table, []), predicates)
            self.temp_buffers.setdefault(target_buffer, []).extend(filtered)

        sent_rows = 0
        sent_bytes = 0
        rpc_count = 0
        for peer_id_str, peer_url in peers.items():
            peer_id = int(peer_id_str)
            if peer_id == self.shard_id:
                continue
            if filtered:
                _, nbytes = _http_post_json(
                    f"{peer_url}/buffer/receive",
                    {"buffer_name": target_buffer, "rows": filtered},
                )
                sent_rows += len(filtered)
                sent_bytes += nbytes
                rpc_count += 1

        return {
            "ok": True,
            "shard_id": self.shard_id,
            "local_rows": len(filtered),
            "sent_rows": sent_rows,
            "sent_bytes": sent_bytes,
            "rpc_count": rpc_count,
        }

    def shuffle_push(
        self,
        table: str,
        join_key: str,
        predicates: list[dict[str, Any]] | None,
        target_buffer: str,
        peers: dict[str, str],
    ) -> dict[str, Any]:
        """重分区阶段：按 hash(join_key) % N 将本分片过滤后数据重新分发到目标分片。"""
        with self._lock:
            self.request_count += 1
            filtered = filter_rows(self.tables.get(table, []), predicates)

        num_shards = len(peers)
        buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(num_shards)}
        for row in filtered:
            dest = stable_hash(row[join_key]) % num_shards
            buckets[dest].append(row)

        # 目标为本分片的行无需走网络，直接落入本地缓冲
        local_keep = buckets[self.shard_id]
        if local_keep:
            with self._lock:
                self.temp_buffers.setdefault(target_buffer, []).extend(local_keep)

        sent_rows = 0
        sent_bytes = 0
        rpc_count = 0
        for dest_id, rows in buckets.items():
            if dest_id == self.shard_id or not rows:
                continue
            peer_url = peers[str(dest_id)]
            _, nbytes = _http_post_json(
                f"{peer_url}/buffer/receive",
                {"buffer_name": target_buffer, "rows": rows},
            )
            sent_rows += len(rows)
            sent_bytes += nbytes
            rpc_count += 1

        return {
            "ok": True,
            "shard_id": self.shard_id,
            "local_rows": len(local_keep),
            "sent_rows": sent_rows,
            "sent_bytes": sent_bytes,
            "rpc_count": rpc_count,
        }

    def local_hash_join(
        self,
        left_source: str,
        left_is_buffer: bool,
        left_key: str,
        left_predicates: list[dict[str, Any]] | None,
        right_source: str,
        right_is_buffer: bool,
        right_key: str,
        right_predicates: list[dict[str, Any]] | None,
        left_prefix: str,
        right_prefix: str,
    ) -> dict[str, Any]:
        """在分片本地执行内存 Hash Join。"""
        with self._lock:
            self.request_count += 1
            left_raw = self.temp_buffers.get(left_source, []) if left_is_buffer else self.tables.get(left_source, [])
            right_raw = self.temp_buffers.get(right_source, []) if right_is_buffer else self.tables.get(right_source, [])
            left_rows = left_raw if left_is_buffer else filter_rows(left_raw, left_predicates)
            right_rows = right_raw if right_is_buffer else filter_rows(right_raw, right_predicates)

        # 用较小一侧构建哈希表，另一侧探查
        build_left = len(left_rows) <= len(right_rows)
        joined: list[dict[str, Any]] = []

        if build_left:
            index: dict[Any, list[dict[str, Any]]] = {}
            for lrow in left_rows:
                index.setdefault(lrow[left_key], []).append(lrow)
            for rrow in right_rows:
                matches = index.get(rrow[right_key])
                if matches:
                    for lrow in matches:
                        merged = {f"{left_prefix}.{k}": v for k, v in lrow.items()}
                        for k, v in rrow.items():
                            merged[f"{right_prefix}.{k}"] = v
                        joined.append(merged)
        else:
            index = {}
            for rrow in right_rows:
                index.setdefault(rrow[right_key], []).append(rrow)
            for lrow in left_rows:
                matches = index.get(lrow[left_key])
                if matches:
                    for rrow in matches:
                        merged = {f"{left_prefix}.{k}": v for k, v in lrow.items()}
                        for k, v in rrow.items():
                            merged[f"{right_prefix}.{k}"] = v
                        joined.append(merged)

        return {
            "ok": True,
            "shard_id": self.shard_id,
            "left_count": len(left_rows),
            "right_count": len(right_rows),
            "joined_count": len(joined),
            "rows": joined,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "shard_id": self.shard_id,
                "request_count": self.request_count,
                "kv_op_count": self.kv_op_count,
                "kv_keys": len(self.kv),
                "tables": {t: len(rows) for t, rows in self.tables.items()},
                "simulated_work_ms": self.simulated_work_ms,
            }


def make_handler(engine: ShardStorageEngine) -> type[BaseHTTPRequestHandler]:
    class ShardRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # 静默默认 stderr 访问日志，避免干扰实验输出
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"ok": True, "shard_id": engine.shard_id})
            elif self.path == "/stats":
                self._send_json(200, engine.stats())
            else:
                self._send_json(404, {"ok": False, "error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                path = self.path
                if path == "/reset":
                    engine.reset()
                    res = {"ok": True, "shard_id": engine.shard_id}
                elif path == "/config":
                    engine.simulated_work_ms = float(body.get("simulated_work_ms", 0.0))
                    res = {"ok": True, "shard_id": engine.shard_id, "simulated_work_ms": engine.simulated_work_ms}
                elif path == "/kv/put":
                    res = engine.kv_put(str(body["key"]), body["value"], version=body.get("version"))
                elif path == "/kv/get":
                    res = engine.kv_get(str(body["key"]))
                elif path == "/kv/delete":
                    res = engine.kv_delete(str(body["key"]))
                elif path == "/kv/export_all":
                    res = engine.kv_export_all()
                elif path == "/kv/put_batch":
                    res = engine.kv_put_batch(body["items"])
                elif path == "/kv/delete_batch":
                    res = engine.kv_delete_batch(body["keys"])
                elif path == "/table/insert_batch":
                    res = engine.table_insert_batch(
                        body["table"],
                        body["rows"],
                        replace=bool(body.get("replace", False)),
                        pk_col=body.get("pk_col"),
                    )
                elif path == "/table/upsert_row":
                    res = engine.table_upsert_row(body["table"], body["pk_col"], body["row"])
                elif path == "/table/delete_row":
                    res = engine.table_delete_row(body["table"], body["pk_col"], body["pk_val"])
                elif path == "/table/get_by_keys":
                    res = engine.table_get_by_keys(
                        body["table"], body["pk_col"], body["keys"], body.get("predicates")
                    )
                elif path == "/gsi/build_batch":
                    res = engine.gsi_build_batch(
                        body["index_name"], body["entries"], replace=bool(body.get("replace", True))
                    )
                elif path == "/gsi/put":
                    res = engine.gsi_put(body["index_name"], body["sec_key"], body["pk"], int(body["data_shard"]))
                elif path == "/gsi/delete":
                    res = engine.gsi_delete(body["index_name"], body["sec_key"], body["pk"])
                elif path == "/gsi/lookup":
                    res = engine.gsi_lookup(body["index_name"], body["sec_key"])
                elif path == "/table/scan":
                    res = engine.table_scan(body["table"], body.get("predicates"))
                elif path == "/table/count":
                    res = engine.table_count(body["table"], body.get("predicates"))
                elif path == "/table/partial_agg":
                    res = engine.table_partial_agg(
                        body["table"], body["agg_specs"], body.get("predicates"), body.get("group_by")
                    )
                elif path == "/buffer/receive":
                    res = engine.buffer_receive(body["buffer_name"], body["rows"])
                elif path == "/buffer/clear":
                    res = engine.buffer_clear(body.get("prefix"))
                elif path == "/join/broadcast_push":
                    res = engine.broadcast_push(
                        body["table"], body.get("predicates"), body["target_buffer"], body["peers"]
                    )
                elif path == "/join/shuffle_push":
                    res = engine.shuffle_push(
                        body["table"], body["join_key"], body.get("predicates"), body["target_buffer"], body["peers"]
                    )
                elif path == "/join/local_hash_join":
                    res = engine.local_hash_join(
                        left_source=body["left_source"],
                        left_is_buffer=bool(body["left_is_buffer"]),
                        left_key=body["left_key"],
                        left_predicates=body.get("left_predicates"),
                        right_source=body["right_source"],
                        right_is_buffer=bool(body["right_is_buffer"]),
                        right_key=body["right_key"],
                        right_predicates=body.get("right_predicates"),
                        left_prefix=body["left_prefix"],
                        right_prefix=body["right_prefix"],
                    )
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown POST path: {path}"})
                    return
                self._send_json(200, res)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"ok": False, "error": str(exc), "shard_id": engine.shard_id})

    return ShardRequestHandler


class _HighBacklogHTTPServer(ThreadingHTTPServer):
    """增大 TCP listen backlog（标准库默认仅 5），防止高并发热点场景出现 SYN 排队超时。"""

    request_queue_size = 128
    allow_reuse_address = True


def serve_shard(shard_id: int, host: str, port: int) -> None:
    engine = ShardStorageEngine(shard_id=shard_id)
    server = _HighBacklogHTTPServer((host, port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a standalone DDB shard server node.")
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    serve_shard(shard_id=args.shard_id, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
