"""零依赖 Web 交互控制台后端服务（python run.py --ui）。

基于 Python 标准库 ThreadingHTTPServer，为前端单页控制台提供：
1. 实时多进程分片集群监控、Kill/Restart 故障注入与在线扩缩容接口；
2. 交互式跨分片 JOIN、五项部分聚合与 GSI 定向回表实时执行及 SQLite 对拍；
3. 路由定位、一致性哈希环 SVG 数据与热点倾斜/加盐实时压测；
4. 7 组自动化实验触发与 evidence/ 原始证据、高清图在线预览。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import random
import threading
import time
import urllib.parse
from typing import Any

from ddb_sharding.cluster import ShardCluster, ShardUnavailableError
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.oracle import SQLiteOracle
from ddb_sharding.protocol import AggSpec, Predicate
from ddb_sharding.resharder import OnlineReshardManager
from ddb_sharding.sharding import (
    ConsistentHashPartitioner,
    HashPartitioner,
    KeySaltingRouter,
    RangePartitioner,
    stable_hash,
)
from experiments.common import generate_orders, generate_users
from experiments.exp01_correctness import run_exp01
from experiments.exp02_reshard import run_exp02
from experiments.exp03_hotspot import run_exp03
from experiments.exp04_flip import run_exp04
from experiments.exp05_node_fail import run_exp05
from experiments.exp06_gsi import run_exp06
from experiments.exp07_online_scaling import run_exp07

EXPERIMENT_RUNNERS = {
    "exp01_correctness": ("实验 1：CRUD、部分聚合与三种 JOIN SQLite 对拍", run_exp01),
    "exp02_reshard": ("实验 2：再分片 N=3→4 与一致性哈希扩展", run_exp02),
    "exp03_hotspot": ("实验 3（破坏）：热点倾斜注入与加盐治理复测", run_exp03),
    "exp04_flip": ("实验 4：广播 vs 重分区策略翻转临界点", run_exp04),
    "exp05_node_fail": ("实验 5（破坏）：单分片强杀与已知失效边界", run_exp05),
    "exp06_gsi": ("实验 6（扩展）：全局二级索引性能加速与故障边界", run_exp06),
    "exp07_online_scaling": ("实验 7（扩展）：在线扩缩容 N=3→4→3 零中断验证", run_exp07),
}


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


class DashboardController:
    """管理 Web 控制台背后的实时多进程分片集群、SQLite 对拍器与实验调度。"""

    def __init__(self, project_root: str, initial_shards: int = 4) -> None:
        self.project_root = project_root
        self.evidence_root = os.path.join(project_root, "evidence")
        os.makedirs(self.evidence_root, exist_ok=True)
        self.initial_shards = initial_shards

        self._op_lock = threading.RLock()
        self.users = generate_users(800, seed=2026)
        self.orders = generate_orders(4000, max_user_id=800, seed=202601)
        self.kv_seed_data = {f"item_{i:04d}": {"v": i} for i in range(1, 1201)}

        self.oracle = SQLiteOracle()
        self.oracle.load_table("users", self.users)
        self.oracle.load_table("orders", self.orders)
        self.oracle.load_table("orders_by_oid", self.orders)
        self.oracle.load_table("users_by_range", self.users)

        self.cluster = ShardCluster(num_shards=initial_shards, project_root=project_root, rpc_timeout=2.5)
        self.cluster.start()
        self.engine = DistributedQueryEngine(self.cluster)
        self.resharder = OnlineReshardManager(self.cluster, strategy="consistent_hash", virtual_nodes=150)
        self._load_all_tables()
        self.resharder.bulk_load_initial(self.kv_seed_data)

    def shutdown(self) -> None:
        self.cluster.shutdown()
        self.oracle.close()

    def _range_bounds(self, max_val: int, num_shards: int) -> list[int]:
        step = max(1, max_val // num_shards)
        return [step * i for i in range(1, num_shards)]

    def _load_all_tables(self) -> None:
        n = self.cluster.num_shards
        self.engine = DistributedQueryEngine(self.cluster)
        self.engine.register_table("orders", shard_key="user_id", strategy="hash")
        self.engine.register_table("users", shard_key="user_id", strategy="hash")
        self.engine.register_table("orders_by_oid", shard_key="order_id", strategy="hash")
        self.engine.register_table(
            "users_by_range",
            shard_key="user_id",
            strategy="range",
            range_bounds=self._range_bounds(800, n),
        )
        self.engine.load_table("orders", self.orders, replace=True, pk_col="order_id")
        self.engine.load_table("users", self.users, replace=True, pk_col="user_id")
        self.engine.load_table("orders_by_oid", self.orders, replace=True, pk_col="order_id")
        self.engine.load_table("users_by_range", self.users, replace=True, pk_col="user_id")
        self.engine.create_gsi(
            index_name="idx_orders_user_id",
            table="orders_by_oid",
            index_col="user_id",
            pk_col="order_id",
            rows=self.orders,
        )

    def get_status(self) -> dict[str, Any]:
        with self._op_lock:
            shards = []
            for sid in range(self.cluster.num_shards):
                proc = self.cluster.processes.get(sid)
                pid = proc.pid if proc is not None else None
                alive = False
                stats: dict[str, Any] = {}
                try:
                    stats = self.cluster.get_shard(sid, "/stats", timeout=0.6)
                    alive = True
                except Exception:  # noqa: BLE001
                    alive = False
                shards.append(
                    {
                        "shard_id": sid,
                        "port": self.cluster.ports.get(sid),
                        "pid": pid,
                        "alive": alive,
                        "kv_keys": stats.get("kv_keys", 0),
                        "kv_op_count": stats.get("kv_op_count", 0),
                        "request_count": stats.get("request_count", 0),
                        "tables": stats.get("tables", {}),
                    }
                )
            return {
                "ok": True,
                "num_shards": self.cluster.num_shards,
                "epoch": self.resharder.epoch,
                "reshard_strategy": self.resharder.strategy,
                "dataset": {"orders": len(self.orders), "users": len(self.users)},
                "gsi_indexes": list(self.engine.gsi_catalog.keys()),
                "shards": shards,
            }

    def kill_shard(self, shard_id: int) -> dict[str, Any]:
        with self._op_lock:
            if shard_id < 0 or shard_id >= self.cluster.num_shards:
                return {"ok": False, "error": f"无效分片编号: {shard_id}"}
            self.cluster.kill_shard(shard_id)
            return {"ok": True, "message": f"已强杀 Shard {shard_id} 进程", "status": self.get_status()}

    def restart_shard(self, shard_id: int) -> dict[str, Any]:
        with self._op_lock:
            if shard_id < 0 or shard_id >= self.cluster.num_shards:
                return {"ok": False, "error": f"无效分片编号: {shard_id}"}
            self.cluster.restart_shard(shard_id)
            # 若所有分片均在线，则重载表与 GSI 数据确保一致性恢复
            if all(s["alive"] for s in self.get_status()["shards"]):
                self._load_all_tables()
                self.resharder.bulk_load_initial(self.kv_seed_data)
            return {"ok": True, "message": f"已重启 Shard {shard_id} 并恢复分区数据", "status": self.get_status()}

    def reset_cluster(self) -> dict[str, Any]:
        with self._op_lock:
            self.cluster.shutdown()
            self.cluster = ShardCluster(
                num_shards=self.initial_shards, project_root=self.project_root, rpc_timeout=2.5
            )
            self.cluster.start()
            self.resharder = OnlineReshardManager(self.cluster, strategy="consistent_hash", virtual_nodes=150)
            self._load_all_tables()
            self.resharder.bulk_load_initial(self.kv_seed_data)
            return {"ok": True, "message": "集群已重置为 4 分片初始健康态", "status": self.get_status()}

    def scale_out(self) -> dict[str, Any]:
        with self._op_lock:
            if self.cluster.num_shards >= 6:
                return {"ok": False, "error": "演示上限为 6 个分片，请先缩容或重置"}
            if not all(s["alive"] for s in self.get_status()["shards"]):
                return {"ok": False, "error": "存在已宕机分片，请先重启全部节点后再执行在线扩容"}
            res = self.resharder.scale_out()
            self._load_all_tables()
            return {"ok": True, "result": res, "status": self.get_status()}

    def scale_in(self) -> dict[str, Any]:
        with self._op_lock:
            if self.cluster.num_shards <= 2:
                return {"ok": False, "error": "演示下限为 2 个分片"}
            if not all(s["alive"] for s in self.get_status()["shards"]):
                return {"ok": False, "error": "存在已宕机分片，请先重启全部节点后再执行在线缩容"}
            res = self.resharder.scale_in()
            self._load_all_tables()
            return {"ok": True, "result": res, "status": self.get_status()}

    def run_join(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._op_lock:
            layout = params.get("layout", "non_colocated")
            strategy_req = params.get("strategy", "auto")
            order_status = params.get("order_status", "PAID")
            min_amount = float(params.get("min_amount", 0.0))
            min_tier = int(params.get("min_tier", 3))

            if layout == "colocated":
                lt, rt = "orders", "users"
            else:
                lt, rt = "orders_by_oid", "users_by_range"

            left_preds: list[Predicate] = []
            if order_status and order_status != "ALL":
                left_preds.append(Predicate("status", "eq", order_status))
            if min_amount > 0:
                left_preds.append(Predicate("amount", "gte", min_amount))

            right_preds: list[Predicate] = []
            if min_tier > 1:
                right_preds.append(Predicate("tier", "gte", min_tier))

            forced = None if strategy_req == "auto" else strategy_req
            try:
                rows, plan, metrics = self.engine.join(
                    lt,
                    rt,
                    "user_id",
                    "user_id",
                    left_predicates=left_preds,
                    right_predicates=right_preds,
                    forced_strategy=forced,
                )
            except ShardUnavailableError as exc:
                return {
                    "ok": False,
                    "error_type": "ShardUnavailableError",
                    "shard_id": exc.shard_id,
                    "error": str(exc),
                }
            except ValueError as exc:
                return {"ok": False, "error_type": "ValueError", "error": str(exc)}

            sql_rows = self.oracle.query_join(lt, rt, "user_id", "user_id", left_preds, right_preds)
            cmp_res = self.oracle.compare_results(rows, sql_rows)
            return {
                "ok": True,
                "layout": layout,
                "plan": plan.to_dict(),
                "metrics": metrics.to_dict(),
                "sqlite_check": cmp_res,
                "sample_rows": rows[:12],
            }

    def run_aggregate(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._op_lock:
            status = params.get("status", "PAID")
            min_amount = float(params.get("min_amount", 100.0))
            group_by = params.get("group_by") or None

            preds: list[Predicate] = []
            if status and status != "ALL":
                preds.append(Predicate("status", "eq", status))
            if min_amount > 0:
                preds.append(Predicate("amount", "gte", min_amount))

            agg_specs = [
                AggSpec("COUNT", "*", "order_cnt"),
                AggSpec("SUM", "amount", "total_amount"),
                AggSpec("MIN", "amount", "min_amount"),
                AggSpec("MAX", "amount", "max_amount"),
                AggSpec("AVG", "amount", "avg_amount"),
            ]
            try:
                dist_rows, metrics, push_stats = self.engine.aggregate(
                    "orders", agg_specs, predicates=preds, group_by=group_by
                )
            except ShardUnavailableError as exc:
                return {
                    "ok": False,
                    "error_type": "ShardUnavailableError",
                    "shard_id": exc.shard_id,
                    "error": str(exc),
                }

            sql_rows = self.oracle.query_aggregate("orders", agg_specs, predicates=preds, group_by=group_by)
            cmp_res = self.oracle.compare_results(dist_rows, sql_rows)
            return {
                "ok": True,
                "rows": dist_rows,
                "metrics": metrics.to_dict(),
                "pushdown_stats": push_stats,
                "sqlite_check": cmp_res,
            }

    def run_gsi_compare(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._op_lock:
            user_id = int(params.get("user_id", 42))
            status = params.get("status", "PAID")

            preds = [Predicate("user_id", "eq", user_id)]
            extra_preds: list[Predicate] = []
            if status and status != "ALL":
                preds.append(Predicate("status", "eq", status))
                extra_preds.append(Predicate("status", "eq", status))

            try:
                full_rows, full_m, full_shards = self.engine.select("orders_by_oid", preds)
                gsi_rows, gsi_m, gsi_stats = self.engine.select_by_gsi(
                    "idx_orders_user_id", sec_value=user_id, extra_predicates=extra_preds
                )
            except ShardUnavailableError as exc:
                return {
                    "ok": False,
                    "error_type": "ShardUnavailableError",
                    "shard_id": exc.shard_id,
                    "error": str(exc),
                }

            sql_rows = self.oracle.query_select("orders_by_oid", preds)
            full_cmp = self.oracle.compare_results(full_rows, sql_rows)
            gsi_cmp = self.oracle.compare_results(gsi_rows, sql_rows)
            scan_reduction_pct = round((1.0 - gsi_stats["scanned_rows"] / len(self.orders)) * 100.0, 2)
            return {
                "ok": True,
                "user_id": user_id,
                "full_scan": {
                    "scanned_rows": len(self.orders),
                    "matched_rows": len(full_rows),
                    "shards_queried": full_shards,
                    "elapsed_ms": full_m.elapsed_ms,
                    "sqlite_matched": full_cmp["matched"],
                },
                "gsi": {
                    **gsi_stats,
                    "matched_rows": len(gsi_rows),
                    "elapsed_ms": gsi_m.elapsed_ms,
                    "sqlite_matched": gsi_cmp["matched"],
                },
                "scan_reduction_pct": scan_reduction_pct,
                "rows": gsi_rows[:12],
            }

    def inspect_router(self, params: dict[str, Any]) -> dict[str, Any]:
        key = str(params.get("key", "user_1001"))
        n = max(2, min(8, int(params.get("num_shards", 4))))
        vnodes = max(10, min(300, int(params.get("virtual_nodes", 150))))

        hp_old, hp_new = HashPartitioner(n), HashPartitioner(n + 1)
        rp_old = RangePartitioner(n, bounds=self._range_bounds(2000, n))
        rp_new = RangePartitioner(n + 1, bounds=self._range_bounds(2000, n + 1))
        ch_old = ConsistentHashPartitioner(n, virtual_nodes=vnodes)
        ch_new = ConsistentHashPartitioner(n + 1, virtual_nodes=vnodes)

        sample_keys = list(range(1, 2001))
        hash_mig = sum(1 for k in sample_keys if hp_old.locate(k) != hp_new.locate(k)) / len(sample_keys)
        range_mig = sum(1 for k in sample_keys if rp_old.locate(k) != rp_new.locate(k)) / len(sample_keys)
        ch_mig = sum(1 for k in sample_keys if ch_old.locate(k) != ch_new.locate(k)) / len(sample_keys)

        # 生成轻量环节点（每分片取 12 个代表性虚拟点用于 SVG 可视化，清晰不拥挤）
        max_u64 = float((1 << 64) - 1)
        ring_viz = ConsistentHashPartitioner(n, virtual_nodes=12)
        ring_points = [
            {"angle": round((h / max_u64) * 360.0, 2), "shard_id": sid}
            for h, sid in zip(ring_viz._ring_hashes, ring_viz._ring_nodes)
        ]
        key_angle = round((stable_hash(key) / max_u64) * 360.0, 2)

        return {
            "ok": True,
            "key": key,
            "num_shards": n,
            "virtual_nodes": vnodes,
            "routes": {
                "hash": hp_old.locate(key),
                "range": rp_old.locate(key),
                "consistent_hash": ch_old.locate(key),
            },
            "migration_n_to_n_plus_1": {
                "transition": f"{n}->{n + 1}",
                "hash_pct": round(hash_mig * 100.0, 2),
                "hash_theory_pct": round((n / (n + 1)) * 100.0, 2),
                "range_pct": round(range_mig * 100.0, 2),
                "consistent_hash_pct": round(ch_mig * 100.0, 2),
                "consistent_hash_theory_pct": round((1.0 / (n + 1)) * 100.0, 2),
            },
            "ring_visualization": {
                "key_angle": key_angle,
                "key_shard": ring_viz.locate(key),
                "points": ring_points,
            },
        }

    def run_hotspot_lab(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._op_lock:
            if not all(s["alive"] for s in self.get_status()["shards"]):
                return {"ok": False, "error": "存在已宕机分片，请先恢复集群再运行热点压测"}
            enable_salting = bool(params.get("enable_salting", False))
            total_reqs = max(60, min(320, int(params.get("total_requests", 160))))
            hot_ratio = max(0.2, min(0.95, float(params.get("hot_ratio", 0.8))))
            hot_key = "hot_flash_sale_sku_001"
            n = self.cluster.num_shards

            rng = random.Random(2026)
            workload = [
                (seq, hot_key if rng.random() < hot_ratio else f"cold_sku_{rng.randint(1, 200):03d}")
                for seq in range(total_reqs)
            ]
            base_router = HashPartitioner(n)
            hot_shard = base_router.locate(hot_key)
            router: Any = KeySaltingRouter(base_router, hot_keys={hot_key: n}) if enable_salting else base_router

            before_ops = [s["kv_op_count"] for s in self.cluster.stats_all()]
            self.cluster.set_simulated_work_ms(2.5)
            try:
                t0 = time.perf_counter()

                def _exec(item: tuple[int, str]) -> float:
                    seq, k = item
                    ts = time.perf_counter()
                    self.engine.kv_put(k, {"seq": seq}, router=router, seq=seq)
                    return (time.perf_counter() - ts) * 1000.0

                with ThreadPoolExecutor(max_workers=12) as pool:
                    lats = sorted(pool.map(_exec, workload))
                wall_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                self.cluster.set_simulated_work_ms(0.0)

            after_ops = [s["kv_op_count"] for s in self.cluster.stats_all()]
            delta_ops = [a - b for a, b in zip(after_ops, before_ops)]
            avg_ops = sum(delta_ops) / n
            skew_ratio = round(max(delta_ops) / avg_ops, 3) if avg_ops > 0 else 0.0

            return {
                "ok": True,
                "enable_salting": enable_salting,
                "hot_key": hot_key,
                "hot_shard_id": hot_shard,
                "total_requests": total_reqs,
                "per_shard_ops": delta_ops,
                "max_shard_share_pct": round(max(delta_ops) / sum(delta_ops) * 100.0, 2),
                "skew_ratio": skew_ratio,
                "p50_ms": _percentile(lats, 50),
                "p95_ms": _percentile(lats, 95),
                "p99_ms": _percentile(lats, 99),
                "throughput_ops_sec": round(total_reqs / (wall_ms / 1000.0), 2),
            }

    def list_experiments(self) -> dict[str, Any]:
        manifest_path = os.path.join(self.evidence_root, "manifest.json")
        manifest: dict[str, Any] = {"experiments": []}
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

        by_id = {e["exp_id"]: e for e in manifest.get("experiments", [])}
        items = []
        for exp_id, (title, _) in EXPERIMENT_RUNNERS.items():
            entry = by_id.get(exp_id)
            summary_text = ""
            summary_path = os.path.join(self.evidence_root, exp_id, "summary.txt")
            if os.path.exists(summary_path):
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary_text = f.read()
            charts = [
                f"/evidence/{rel}"
                for rel in (entry.get("files", []) if entry else [])
                if rel.endswith(".png")
            ]
            items.append(
                {
                    "exp_id": exp_id,
                    "title": title,
                    "has_evidence": entry is not None,
                    "passed": entry.get("passed") if entry else None,
                    "timestamp": entry.get("timestamp") if entry else None,
                    "charts": charts,
                    "files": entry.get("files", []) if entry else [],
                    "summary": summary_text,
                }
            )
        return {
            "ok": True,
            "generated_at": manifest.get("generated_at"),
            "all_passed": manifest.get("all_passed"),
            "experiments": items,
        }

    def run_experiments(self, exp_id: str) -> dict[str, Any]:
        with self._op_lock:
            targets = list(EXPERIMENT_RUNNERS.keys()) if exp_id == "all" else [exp_id]
            for tid in targets:
                if tid not in EXPERIMENT_RUNNERS:
                    return {"ok": False, "error": f"未知实验编号: {tid}"}

            manifest_path = os.path.join(self.evidence_root, "manifest.json")
            existing: dict[str, Any] = {}
            if os.path.exists(manifest_path):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    for item in json.load(f).get("experiments", []):
                        existing[item["exp_id"]] = item

            cmd_str = f"python run.py --ui (web trigger: {exp_id})"
            for tid in targets:
                _, runner = EXPERIMENT_RUNNERS[tid]
                res = runner(self.evidence_root, cmd_str)
                existing[tid] = res["manifest"]

            manifest_doc = {
                "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "command": cmd_str,
                "all_passed": all(v["passed"] for v in existing.values()),
                "experiments": [existing[k] for k in EXPERIMENT_RUNNERS if k in existing],
            }
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest_doc, f, ensure_ascii=False, indent=2)

            return self.list_experiments()


class _DashboardHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64
    allow_reuse_address = True


def create_web_server(
    project_root: str,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> tuple[_DashboardHTTPServer, DashboardController]:
    controller = DashboardController(project_root=project_root)
    web_dir = os.path.join(project_root, "web")
    evidence_dir = os.path.join(project_root, "evidence")

    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _serve_safe_file(self, base_dir: str, rel_path: str) -> None:
            norm_base = os.path.abspath(base_dir)
            target = os.path.abspath(os.path.join(norm_base, rel_path))
            if not target.startswith(norm_base + os.sep) and target != norm_base:
                self._send_json(403, {"ok": False, "error": "Forbidden path"})
                return
            if not os.path.isfile(target):
                self._send_json(404, {"ok": False, "error": f"File not found: {rel_path}"})
                return
            mime, _ = mimetypes.guess_type(target)
            if target.endswith(".js"):
                mime = "application/javascript; charset=utf-8"
            elif target.endswith(".css"):
                mime = "text/css; charset=utf-8"
            elif target.endswith(".html"):
                mime = "text/html; charset=utf-8"
            elif target.endswith(".json"):
                mime = "application/json; charset=utf-8"
            elif target.endswith(".txt"):
                mime = "text/plain; charset=utf-8"
            with open(target, "rb") as f:
                self._send_bytes(200, f.read(), mime or "application/octet-stream")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._serve_safe_file(web_dir, "index.html")
            elif path.startswith("/static/"):
                self._serve_safe_file(web_dir, path[len("/static/") :])
            elif path.startswith("/evidence/"):
                self._serve_safe_file(evidence_dir, path[len("/evidence/") :])
            elif path == "/api/cluster/status":
                self._send_json(200, controller.get_status())
            elif path == "/api/experiments":
                self._send_json(200, controller.list_experiments())
            else:
                self._send_json(404, {"ok": False, "error": f"Unknown GET endpoint: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
                if path == "/api/cluster/kill":
                    res = controller.kill_shard(int(body["shard_id"]))
                elif path == "/api/cluster/restart":
                    res = controller.restart_shard(int(body["shard_id"]))
                elif path == "/api/cluster/reset":
                    res = controller.reset_cluster()
                elif path == "/api/cluster/scale_out":
                    res = controller.scale_out()
                elif path == "/api/cluster/scale_in":
                    res = controller.scale_in()
                elif path == "/api/query/join":
                    res = controller.run_join(body)
                elif path == "/api/query/aggregate":
                    res = controller.run_aggregate(body)
                elif path == "/api/query/gsi":
                    res = controller.run_gsi_compare(body)
                elif path == "/api/router/inspect":
                    res = controller.inspect_router(body)
                elif path == "/api/hotspot/run":
                    res = controller.run_hotspot_lab(body)
                elif path == "/api/experiments/run":
                    res = controller.run_experiments(str(body.get("exp_id", "all")))
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})
                    return
                self._send_json(200, res)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"ok": False, "error": str(exc)})

    server = _DashboardHTTPServer((host, port), DashboardHandler)
    return server, controller


def run_web_dashboard(project_root: str, host: str = "127.0.0.1", port: int = 8080) -> None:
    server, controller = create_web_server(project_root=project_root, host=host, port=port)
    print("=" * 72)
    print("DDB 方向二交互式 Web 控制台已启动（离线零依赖，内置多进程分片集群）")
    print(f"访问地址: http://{host}:{port}")
    print("按 Ctrl+C 优雅关闭 Web 服务及全部分片子进程")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭 Web 控制台与分片进程...")
    finally:
        server.server_close()
        controller.shutdown()
