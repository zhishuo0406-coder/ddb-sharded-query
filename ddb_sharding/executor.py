"""分布式协调器与查询执行引擎。

负责：
1. 表元数据注册与按分片策略路由写入；
2. KV 读写（支持普通路由与热点加盐路由）；
3. 支持分片剪枝与谓词下推的查询；
4. 支持谓词下推的分布式部分聚合（SUM / COUNT / MIN / MAX / AVG）；
5. 基于代价模型的三种跨分片 JOIN（本地化 / 广播 / 重分区）执行与网络传输指标统计。
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.planner import CostPlanner, JoinPlan
from ddb_sharding.protocol import (
    AggSpec,
    Predicate,
    TableSchema,
    TransferMetrics,
    merge_partial_aggs,
)
from ddb_sharding.sharding import (
    KeySaltingRouter,
    Partitioner,
    RangePartitioner,
    build_partitioner,
)


class DistributedQueryEngine:
    """客户端/协调器门面：串联路由器、代价优化器与分片集群。"""

    def __init__(self, cluster: ShardCluster) -> None:
        self.cluster = cluster
        self.planner = CostPlanner()
        self.schemas: dict[str, TableSchema] = {}
        self.partitioners: dict[str, Partitioner] = {}
        # 全局二级索引元数据：index_name -> {table, index_col, pk_col, partitioner}
        self.gsi_catalog: dict[str, dict[str, Any]] = {}

    def register_table(
        self,
        name: str,
        shard_key: str,
        strategy: str = "hash",
        range_bounds: list[int] | None = None,
        virtual_nodes: int = 150,
    ) -> TableSchema:
        schema = TableSchema(
            name=name,
            shard_key=shard_key,
            strategy=strategy,
            num_shards=self.cluster.num_shards,
            range_bounds=range_bounds,
            virtual_nodes=virtual_nodes,
        )
        self.schemas[name] = schema
        self.partitioners[name] = build_partitioner(
            strategy=strategy,
            num_shards=self.cluster.num_shards,
            range_bounds=range_bounds,
            virtual_nodes=virtual_nodes,
        )
        return schema

    def load_table(
        self,
        table: str,
        rows: list[dict[str, Any]],
        replace: bool = True,
        pk_col: str | None = None,
    ) -> dict[int, int]:
        """按表分片策略将整批数据路由并分发写入各分片，返回每分片写入行数。"""
        schema = self.schemas[table]
        part = self.partitioners[table]
        buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(self.cluster.num_shards)}
        for row in rows:
            sid = part.locate(row[schema.shard_key])
            buckets[sid].append(row)

        def _payload(sid: int) -> dict[str, Any]:
            return {"table": table, "rows": buckets[sid], "replace": replace, "pk_col": pk_col}

        self.cluster.post_all("/table/insert_batch", _payload)
        return {sid: len(buckets[sid]) for sid in range(self.cluster.num_shards)}

    # ------------------------------------------------------------------
    # 可选扩展：全局二级索引（GSI）构建、同步维护与定向回表查询
    # ------------------------------------------------------------------
    def create_gsi(
        self,
        index_name: str,
        table: str,
        index_col: str,
        pk_col: str,
        rows: list[dict[str, Any]],
    ) -> dict[int, int]:
        """在各分片上按索引列哈希构建全局二级索引（GSI）。"""
        schema = self.schemas[table]
        data_part = self.partitioners[table]
        idx_part = build_partitioner("hash", self.cluster.num_shards)
        self.gsi_catalog[index_name] = {
            "table": table,
            "index_col": index_col,
            "pk_col": pk_col,
            "partitioner": idx_part,
        }

        buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(self.cluster.num_shards)}
        for row in rows:
            sec_val = row[index_col]
            idx_shard = idx_part.locate(sec_val)
            data_shard = data_part.locate(row[schema.shard_key])
            buckets[idx_shard].append(
                {"sec_key": sec_val, "pk": row[pk_col], "data_shard": data_shard}
            )

        self.cluster.post_all(
            "/gsi/build_batch",
            lambda sid: {"index_name": index_name, "entries": buckets[sid], "replace": True},
        )
        return {sid: len(buckets[sid]) for sid in range(self.cluster.num_shards)}

    def select_by_gsi(
        self,
        index_name: str,
        sec_value: Any,
        extra_predicates: list[Predicate] | None = None,
    ) -> tuple[list[dict[str, Any]], TransferMetrics, dict[str, Any]]:
        """通过全局二级索引定位目标主键与所属数据分片，并执行定向回表。"""
        t0 = time.perf_counter()
        meta = self.gsi_catalog[index_name]
        table = meta["table"]
        pk_col = meta["pk_col"]
        idx_part: Partitioner = meta["partitioner"]

        # 阶段 1：单次 RPC 访问索引列所属分片，获取倒排指针列表
        idx_shard = idx_part.locate(sec_value)
        lookup_res, _, lookup_bytes = self.cluster.post_shard(
            idx_shard, "/gsi/lookup", {"index_name": index_name, "sec_key": sec_value}
        )
        postings = lookup_res["postings"]
        rpc_count = 1
        total_bytes = lookup_bytes

        # 阶段 2：按 data_shard 分组，仅向命中主键所在的数据分片发定向回表请求
        shard_to_pks: dict[int, list[Any]] = {}
        for p in postings:
            shard_to_pks.setdefault(int(p["data_shard"]), []).append(p["pk"])

        rows: list[dict[str, Any]] = []
        scanned_rows = 0
        pred_dicts = [p.to_dict() for p in extra_predicates] if extra_predicates else []

        if shard_to_pks:
            target_shards = sorted(shard_to_pks.keys())
            fetch_resps = self.cluster.post_all(
                "/table/get_by_keys",
                lambda sid: {
                    "table": table,
                    "pk_col": pk_col,
                    "keys": shard_to_pks[sid],
                    "predicates": pred_dicts,
                },
                shard_ids=target_shards,
            )
            rpc_count += len(fetch_resps)
            for _, res, _, resp_b in fetch_resps:
                rows.extend(res["rows"])
                scanned_rows += res["scanned_rows"]
                total_bytes += resp_b

        metrics = TransferMetrics(
            inter_shard_rows=0,
            inter_shard_bytes=0,
            result_rows_to_coord=len(rows),
            result_bytes_to_coord=total_bytes,
            rpc_count=rpc_count,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        gsi_stats = {
            "index_shard": idx_shard,
            "postings_found": len(postings),
            "data_shards_touched": sorted(shard_to_pks.keys()),
            "scanned_rows": scanned_rows,
            "rpc_count": rpc_count,
        }
        return rows, metrics, gsi_stats

    def upsert_row_with_gsi(self, table: str, pk_col: str, row: dict[str, Any]) -> dict[str, Any]:
        """写入/更新主表行，并同步维护该表关联的所有全局二级索引（含索引列变更时的旧项清理）。"""
        schema = self.schemas[table]
        data_part = self.partitioners[table]
        data_shard = data_part.locate(row[schema.shard_key])
        pk_val = row[pk_col]

        # 先检查旧行以捕获索引列是否变更
        old_res, _, _ = self.cluster.post_shard(
            data_shard,
            "/table/get_by_keys",
            {"table": table, "pk_col": pk_col, "keys": [pk_val]},
        )
        old_row = old_res["rows"][0] if old_res["rows"] else None
        rpc_count = 1

        # 写入主表分片
        self.cluster.post_shard(
            data_shard,
            "/table/upsert_row",
            {"table": table, "pk_col": pk_col, "row": row},
        )
        rpc_count += 1

        # 同步维护每个关联 GSI
        for idx_name, meta in self.gsi_catalog.items():
            if meta["table"] != table:
                continue
            idx_col = meta["index_col"]
            idx_part: Partitioner = meta["partitioner"]
            if old_row is not None and old_row[idx_col] != row[idx_col]:
                old_idx_shard = idx_part.locate(old_row[idx_col])
                self.cluster.post_shard(
                    old_idx_shard,
                    "/gsi/delete",
                    {"index_name": idx_name, "sec_key": old_row[idx_col], "pk": pk_val},
                )
                rpc_count += 1
            new_idx_shard = idx_part.locate(row[idx_col])
            self.cluster.post_shard(
                new_idx_shard,
                "/gsi/put",
                {"index_name": idx_name, "sec_key": row[idx_col], "pk": pk_val, "data_shard": data_shard},
            )
            rpc_count += 1

        return {"ok": True, "data_shard": data_shard, "rpc_count": rpc_count}

    def delete_row_with_gsi(self, table: str, pk_col: str, pk_val: Any, shard_key_val: Any) -> dict[str, Any]:
        """删除主表行并同步删除所有关联 GSI 中的指针条目。"""
        data_part = self.partitioners[table]
        data_shard = data_part.locate(shard_key_val)
        del_res, _, _ = self.cluster.post_shard(
            data_shard,
            "/table/delete_row",
            {"table": table, "pk_col": pk_col, "pk_val": pk_val},
        )
        rpc_count = 1
        old_row = del_res.get("old_row")
        if old_row is not None:
            for idx_name, meta in self.gsi_catalog.items():
                if meta["table"] != table:
                    continue
                idx_col = meta["index_col"]
                idx_part: Partitioner = meta["partitioner"]
                idx_shard = idx_part.locate(old_row[idx_col])
                self.cluster.post_shard(
                    idx_shard,
                    "/gsi/delete",
                    {"index_name": idx_name, "sec_key": old_row[idx_col], "pk": pk_val},
                )
                rpc_count += 1
        return {"ok": True, "deleted": bool(del_res.get("deleted")), "rpc_count": rpc_count}

    # ------------------------------------------------------------------
    # KV 路由与热点加盐接口
    # ------------------------------------------------------------------
    def kv_put(self, key: Any, value: Any, router: Partitioner | KeySaltingRouter, seq: int = 0) -> dict[str, Any]:
        if isinstance(router, KeySaltingRouter):
            shard_id, physical_key = router.route_write(key, seq=seq)
        else:
            shard_id, physical_key = router.locate(key), str(key)
        res, _, _ = self.cluster.post_shard(shard_id, "/kv/put", {"key": physical_key, "value": value})
        return res

    def kv_get(self, key: Any, router: Partitioner | KeySaltingRouter) -> dict[str, Any]:
        if isinstance(router, KeySaltingRouter):
            targets = router.route_read(key)
            if len(targets) == 1:
                sid, pkey = targets[0]
                res, _, _ = self.cluster.post_shard(sid, "/kv/get", {"key": pkey})
                return res
            # 热点加盐键：扇出读取所有盐桶，返回命中值列表
            values = []
            for sid, pkey in targets:
                res, _, _ = self.cluster.post_shard(sid, "/kv/get", {"key": pkey})
                if res.get("found"):
                    values.append(res["value"])
            return {"ok": True, "found": bool(values), "values": values, "fanout": len(targets)}
        shard_id = router.locate(key)
        res, _, _ = self.cluster.post_shard(shard_id, "/kv/get", {"key": str(key)})
        return res

    def kv_delete(self, key: Any, router: Partitioner) -> dict[str, Any]:
        shard_id = router.locate(key)
        res, _, _ = self.cluster.post_shard(shard_id, "/kv/delete", {"key": str(key)})
        return res

    # ------------------------------------------------------------------
    # 分片剪枝、谓词下推扫描与部分聚合
    # ------------------------------------------------------------------
    def _prune_shards(self, table: str, predicates: list[Predicate] | None) -> list[int]:
        """根据谓词与分片策略裁剪无需访问的分片。"""
        all_shards = list(range(self.cluster.num_shards))
        if not predicates:
            return all_shards
        schema = self.schemas[table]
        part = self.partitioners[table]

        # 1. 等值谓词命中分片键 -> 点查单分片剪枝
        for p in predicates:
            if p.column == schema.shard_key and p.op == "eq":
                return [part.locate(p.value)]

        # 2. 范围分片 + 区间谓词 -> 范围分片剪枝
        if isinstance(part, RangePartitioner):
            low: int | None = None
            high: int | None = None
            for p in predicates:
                if p.column == schema.shard_key and isinstance(p.value, int):
                    if p.op in ("gt", "gte"):
                        low = p.value if low is None else max(low, p.value)
                    elif p.op in ("lt", "lte"):
                        high = p.value if high is None else min(high, p.value)
            if low is not None or high is not None:
                return part.candidate_shards_for_range(low=low, high=high)

        return all_shards

    def select(
        self,
        table: str,
        predicates: list[Predicate] | None = None,
    ) -> tuple[list[dict[str, Any]], TransferMetrics, list[int]]:
        """分布式查询：分片剪枝 + 谓词下推。"""
        t0 = time.perf_counter()
        target_shards = self._prune_shards(table, predicates)
        pred_dicts = [p.to_dict() for p in predicates] if predicates else []

        responses = self.cluster.post_all(
            "/table/scan",
            {"table": table, "predicates": pred_dicts},
            shard_ids=target_shards,
        )

        rows: list[dict[str, Any]] = []
        resp_bytes_total = 0
        for _, res, _, resp_b in responses:
            rows.extend(res["rows"])
            resp_bytes_total += resp_b

        metrics = TransferMetrics(
            inter_shard_rows=0,
            inter_shard_bytes=0,
            result_rows_to_coord=len(rows),
            result_bytes_to_coord=resp_bytes_total,
            rpc_count=len(responses),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        return rows, metrics, target_shards

    def aggregate(
        self,
        table: str,
        agg_specs: list[AggSpec],
        predicates: list[Predicate] | None = None,
        group_by: str | None = None,
    ) -> tuple[list[dict[str, Any]], TransferMetrics, dict[str, int]]:
        """分布式聚合：分片端先谓词下推再部分聚合，协调器仅回收中间状态并归并。"""
        t0 = time.perf_counter()
        target_shards = self._prune_shards(table, predicates)
        pred_dicts = [p.to_dict() for p in predicates] if predicates else []
        spec_dicts = [s.to_dict() for s in agg_specs]

        responses = self.cluster.post_all(
            "/table/partial_agg",
            {
                "table": table,
                "agg_specs": spec_dicts,
                "predicates": pred_dicts,
                "group_by": group_by,
            },
            shard_ids=target_shards,
        )

        shard_partials = []
        scanned_total = 0
        filtered_total = 0
        partial_groups_sent = 0
        resp_bytes_total = 0

        for _, res, _, resp_b in responses:
            shard_partials.append(res["partials"])
            scanned_total += res["scanned_rows"]
            filtered_total += res["filtered_rows"]
            partial_groups_sent += len(res["partials"])
            resp_bytes_total += resp_b

        final_rows = merge_partial_aggs(shard_partials, spec_dicts, group_by=group_by)
        metrics = TransferMetrics(
            inter_shard_rows=0,
            inter_shard_bytes=0,
            result_rows_to_coord=partial_groups_sent,
            result_bytes_to_coord=resp_bytes_total,
            rpc_count=len(responses),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        pushdown_stats = {
            "scanned_rows": scanned_total,
            "filtered_rows": filtered_total,
            "partial_groups_to_coord": partial_groups_sent,
            "shards_queried": len(target_shards),
        }
        return final_rows, metrics, pushdown_stats

    # ------------------------------------------------------------------
    # 三种跨分片 JOIN 执行（本地化 / 广播 / 重分区）
    # ------------------------------------------------------------------
    def _count_filtered(self, table: str, pred_dicts: list[dict[str, Any]]) -> tuple[int, int]:
        responses = self.cluster.post_all(
            "/table/count",
            {"table": table, "predicates": pred_dicts},
        )
        return sum(res["matched_rows"] for _, res, _, _ in responses), len(responses)

    def join(
        self,
        left_table: str,
        right_table: str,
        left_key: str,
        right_key: str,
        left_predicates: list[Predicate] | None = None,
        right_predicates: list[Predicate] | None = None,
        forced_strategy: str | None = None,
    ) -> tuple[list[dict[str, Any]], JoinPlan, TransferMetrics]:
        """执行跨分片等值连接并返回 (结果行, 物理执行计划, 传输与耗时统计)。"""
        t0 = time.perf_counter()
        left_preds = [p.to_dict() for p in left_predicates] if left_predicates else []
        right_preds = [p.to_dict() for p in right_predicates] if right_predicates else []

        # 阶段 1：采样下推后的表基数并交由代价模型选型
        left_count, rpc_l = self._count_filtered(left_table, left_preds)
        right_count, rpc_r = self._count_filtered(right_table, right_preds)
        plan = self.planner.choose_join_plan(
            left_schema=self.schemas[left_table],
            right_schema=self.schemas[right_table],
            left_key=left_key,
            right_key=right_key,
            left_rows=left_count,
            right_rows=right_count,
            forced_strategy=forced_strategy,
        )

        inter_shard_rows = 0
        inter_shard_bytes = 0
        rpc_count = rpc_l + rpc_r
        qid = f"q_{uuid.uuid4().hex[:8]}"
        peers = self.cluster.peer_map()

        try:
            if plan.strategy == "colocated":
                # 本地化 JOIN：零跨分片数据移动，各分片直接执行本地 Hash Join
                join_resps = self.cluster.post_all(
                    "/join/local_hash_join",
                    {
                        "left_source": left_table,
                        "left_is_buffer": False,
                        "left_key": left_key,
                        "left_predicates": left_preds,
                        "right_source": right_table,
                        "right_is_buffer": False,
                        "right_key": right_key,
                        "right_predicates": right_preds,
                        "left_prefix": left_table,
                        "right_prefix": right_table,
                    },
                )
                rpc_count += len(join_resps)

            elif plan.strategy == "broadcast_right":
                # 广播右表到其余 N - 1 个分片，再与各分片本地左表做 Hash Join
                buf_right = f"{qid}_bcast_r"
                push_resps = self.cluster.post_all(
                    "/join/broadcast_push",
                    {
                        "table": right_table,
                        "predicates": right_preds,
                        "target_buffer": buf_right,
                        "peers": peers,
                    },
                )
                rpc_count += len(push_resps)
                for _, res, _, _ in push_resps:
                    inter_shard_rows += res["sent_rows"]
                    inter_shard_bytes += res["sent_bytes"]
                    rpc_count += res["rpc_count"]

                join_resps = self.cluster.post_all(
                    "/join/local_hash_join",
                    {
                        "left_source": left_table,
                        "left_is_buffer": False,
                        "left_key": left_key,
                        "left_predicates": left_preds,
                        "right_source": buf_right,
                        "right_is_buffer": True,
                        "right_key": right_key,
                        "right_predicates": None,
                        "left_prefix": left_table,
                        "right_prefix": right_table,
                    },
                )
                rpc_count += len(join_resps)

            elif plan.strategy == "broadcast_left":
                # 广播左表到其余 N - 1 个分片，再与各分片本地右表做 Hash Join
                buf_left = f"{qid}_bcast_l"
                push_resps = self.cluster.post_all(
                    "/join/broadcast_push",
                    {
                        "table": left_table,
                        "predicates": left_preds,
                        "target_buffer": buf_left,
                        "peers": peers,
                    },
                )
                rpc_count += len(push_resps)
                for _, res, _, _ in push_resps:
                    inter_shard_rows += res["sent_rows"]
                    inter_shard_bytes += res["sent_bytes"]
                    rpc_count += res["rpc_count"]

                join_resps = self.cluster.post_all(
                    "/join/local_hash_join",
                    {
                        "left_source": buf_left,
                        "left_is_buffer": True,
                        "left_key": left_key,
                        "left_predicates": None,
                        "right_source": right_table,
                        "right_is_buffer": False,
                        "right_key": right_key,
                        "right_predicates": right_preds,
                        "left_prefix": left_table,
                        "right_prefix": right_table,
                    },
                )
                rpc_count += len(join_resps)

            elif plan.strategy == "repartition":
                # 重分区 JOIN：两表同时按 hash(join_key) % N Shuffle 到对应分片再本地连接
                buf_left = f"{qid}_shuf_l"
                buf_right = f"{qid}_shuf_r"
                push_l = self.cluster.post_all(
                    "/join/shuffle_push",
                    {
                        "table": left_table,
                        "join_key": left_key,
                        "predicates": left_preds,
                        "target_buffer": buf_left,
                        "peers": peers,
                    },
                )
                push_r = self.cluster.post_all(
                    "/join/shuffle_push",
                    {
                        "table": right_table,
                        "join_key": right_key,
                        "predicates": right_preds,
                        "target_buffer": buf_right,
                        "peers": peers,
                    },
                )
                rpc_count += len(push_l) + len(push_r)
                for _, res, _, _ in push_l + push_r:
                    inter_shard_rows += res["sent_rows"]
                    inter_shard_bytes += res["sent_bytes"]
                    rpc_count += res["rpc_count"]

                join_resps = self.cluster.post_all(
                    "/join/local_hash_join",
                    {
                        "left_source": buf_left,
                        "left_is_buffer": True,
                        "left_key": left_key,
                        "left_predicates": None,
                        "right_source": buf_right,
                        "right_is_buffer": True,
                        "right_key": right_key,
                        "right_predicates": None,
                        "left_prefix": left_table,
                        "right_prefix": right_table,
                    },
                )
                rpc_count += len(join_resps)
            else:
                raise ValueError(f"Unexpected plan strategy: {plan.strategy}")

            joined_rows: list[dict[str, Any]] = []
            result_bytes = 0
            for _, res, _, resp_b in join_resps:
                joined_rows.extend(res["rows"])
                result_bytes += resp_b

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            metrics = TransferMetrics(
                inter_shard_rows=inter_shard_rows,
                inter_shard_bytes=inter_shard_bytes,
                result_rows_to_coord=len(joined_rows),
                result_bytes_to_coord=result_bytes,
                rpc_count=rpc_count,
                elapsed_ms=elapsed_ms,
            )
            return joined_rows, plan, metrics
        finally:
            if plan.strategy != "colocated":
                try:
                    self.cluster.post_all("/buffer/clear", {"prefix": qid})
                except Exception:  # noqa: BLE001
                    pass
