"""实验 5（exp05_node_fail，破坏实验）：单分片进程崩溃与已知失效边界验证。

观测项与判定标准：
1. 正常状态：全表聚合与跨分片 JOIN 返回结果与 SQLite 一致；
2. 注入故障：主动强杀 Shard 2 进程；
   - 全表聚合与跨分片 JOIN 必须抛出 ShardUnavailableError（拒绝静默返回 3/4 残缺结果）；
   - 仅命中健康分片的点查（shard != 2）仍可成功返回（体现单分片部分可用性）；
3. 故障恢复：重启 Shard 2 并重加载该分片数据后，全表聚合重新与 SQLite 一致。
"""

from __future__ import annotations

from typing import Any

from ddb_sharding.cluster import ShardCluster, ShardUnavailableError
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.oracle import SQLiteOracle
from ddb_sharding.protocol import AggSpec, Predicate
from experiments.common import EvidenceRecorder, generate_orders, generate_users


def run_exp05(evidence_root: str, command_str: str) -> dict[str, Any]:
    rec = EvidenceRecorder(evidence_root, "exp05_node_fail", command_str, seed=2026)

    num_shards = 4
    killed_shard = 2
    users = generate_users(400, seed=2026)
    orders = generate_orders(1600, max_user_id=400, seed=202605)

    oracle = SQLiteOracle()
    oracle.load_table("users", users)
    oracle.load_table("orders", orders)

    agg_specs = [
        AggSpec("COUNT", "*", "cnt"),
        AggSpec("SUM", "amount", "total_amount"),
    ]
    expected_agg = oracle.query_aggregate("orders", agg_specs)
    expected_join = oracle.query_join("orders", "users", "user_id", "user_id")

    with ShardCluster(num_shards=num_shards, rpc_timeout=2.0) as cluster:
        engine = DistributedQueryEngine(cluster)
        engine.register_table("orders", shard_key="user_id", strategy="hash")
        engine.register_table("users", shard_key="user_id", strategy="hash")
        engine.load_table("orders", orders)
        engine.load_table("users", users)

        # 阶段 1：故障前基线
        pre_agg, _, _ = engine.aggregate("orders", agg_specs)
        pre_ok = oracle.compare_results(pre_agg, expected_agg)["matched"]
        pre_join, _, _ = engine.join("orders", "users", "user_id", "user_id")
        pre_join_check = oracle.compare_results(pre_join, expected_join)

        # 找到一个归属健康分片（非 Shard 2）的 user_id 用于测试局部可用性
        part = engine.partitioners["users"]
        healthy_uid = next(u["user_id"] for u in users if part.locate(u["user_id"]) != killed_shard)
        healthy_shard = part.locate(healthy_uid)

        # 阶段 2：主动强杀 Shard 2 进程
        cluster.kill_shard(killed_shard)

        agg_failed_safely = False
        agg_error_msg = ""
        try:
            engine.aggregate("orders", agg_specs)
        except ShardUnavailableError as exc:
            agg_failed_safely = exc.shard_id == killed_shard
            agg_error_msg = str(exc)

        join_failed_safely = False
        join_error_msg = ""
        try:
            engine.join("orders", "users", "user_id", "user_id")
        except ShardUnavailableError as exc:
            join_failed_safely = exc.shard_id == killed_shard
            join_error_msg = str(exc)

        # 命中健康分片的点查仍应成功
        point_rows, _, queried = engine.select("users", [Predicate("user_id", "eq", healthy_uid)])
        healthy_point_ok = queried == [healthy_shard] and len(point_rows) == 1 and point_rows[0]["user_id"] == healthy_uid

        # 阶段 3：重启 Shard 2 并恢复数据，确认集群恢复一致
        cluster.restart_shard(killed_shard)
        engine.load_table("orders", orders, replace=True)
        engine.load_table("users", users, replace=True)
        post_agg, _, _ = engine.aggregate("orders", agg_specs)
        post_ok = oracle.compare_results(post_agg, expected_agg)["matched"]
        post_join, _, _ = engine.join("orders", "users", "user_id", "user_id")
        post_join_check = oracle.compare_results(post_join, expected_join)

    oracle.close()

    passed = (pre_ok and pre_join_check["matched"] and agg_failed_safely and join_failed_safely
              and healthy_point_ok and post_ok and post_join_check["matched"])
    raw_data = {
        "passed": passed,
        "killed_shard": killed_shard,
        "pre_fault_agg_matched": pre_ok,
        "pre_fault_join": pre_join_check,
        "pre_fault_aggregate": pre_agg,
        "during_fault": {
            "full_agg_rejected_incomplete": agg_failed_safely,
            "full_agg_error": agg_error_msg,
            "cross_shard_join_rejected_incomplete": join_failed_safely,
            "cross_shard_join_error": join_error_msg,
            "healthy_shard_point_read_ok": healthy_point_ok,
            "healthy_point_uid": healthy_uid,
            "healthy_point_shard": healthy_shard,
        },
        "post_recovery_agg_matched": post_ok,
        "post_reload_join": post_join_check,
        "post_reload_aggregate": post_agg,
    }

    summary = "\n".join(
        [
            f"判定结果: {'PASS' if passed else 'FAIL'}",
            f"1) 故障前全表聚合 SQLite 对拍: {'PASS' if pre_ok else 'FAIL'} ({pre_agg})",
            f"2) 主动 kill Shard {killed_shard} 进程后:",
            f"   - 全表聚合拒绝返回残缺结果: {'PASS' if agg_failed_safely else 'FAIL'} ({agg_error_msg})",
            f"   - 跨分片 JOIN 拒绝返回残缺结果: {'PASS' if join_failed_safely else 'FAIL'} ({join_error_msg})",
            f"   - 健康分片点查 (user_id={healthy_uid} -> Shard {healthy_shard}) 仍可用: {'PASS' if healthy_point_ok else 'FAIL'}",
            f"3) 重启 Shard {killed_shard} 并重载数据后全表聚合恢复一致: {'PASS' if post_ok else 'FAIL'}",
            f"4) JOIN 全行对拍（故障前 / 重载后）：{pre_join_check} / {post_join_check}",
        ]
    )
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}
