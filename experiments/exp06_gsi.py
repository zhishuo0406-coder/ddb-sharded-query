"""实验 6（exp06_gsi，可选扩展）：全局二级索引（GSI）构建、性能加速、同步增删改一致性与故障边界。"""

from __future__ import annotations

import statistics
from math import ceil
from typing import Any
import matplotlib.pyplot as plt

from ddb_sharding.cluster import ShardCluster, ShardUnavailableError
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.oracle import SQLiteOracle
from ddb_sharding.protocol import Predicate
from experiments.common import EvidenceRecorder, generate_orders, setup_matplotlib_style


def run_exp06(evidence_root: str, command_str: str) -> dict[str, Any]:
    setup_matplotlib_style()
    rec = EvidenceRecorder(evidence_root, "exp06_gsi", command_str, seed=2026)

    num_shards = 4
    num_orders = 40000
    num_users = 8000
    orders = generate_orders(num_orders, max_user_id=num_users, seed=202606)

    oracle = SQLiteOracle()
    oracle.load_table("orders", orders)

    # 抽样 40 个不同 user_id 作为非分片键查询负载
    query_user_ids = [uid for uid in range(10, 810, 20)]

    with ShardCluster(num_shards=num_shards, rpc_timeout=2.0) as cluster:
        engine = DistributedQueryEngine(cluster)
        # 主表按 order_id 哈希分片，因此按 user_id 查询在无 GSI 时必须全分片散射扫描
        engine.register_table("orders", shard_key="order_id", strategy="hash")
        engine.load_table("orders", orders, replace=True, pk_col="order_id")

        # 构建全局二级索引 idx_orders_user_id
        gsi_dist = engine.create_gsi(
            index_name="idx_orders_user_id",
            table="orders",
            index_col="user_id",
            pk_col="order_id",
            rows=orders,
        )

        # 1. 对比无 GSI（全分片散射扫描）与有 GSI（索引路由 + 定向回表）
        scan_latencies: list[float] = []
        scan_rows_list: list[int] = []
        gsi_latencies: list[float] = []
        gsi_rows_list: list[int] = []
        gsi_shards_touched: list[int] = []
        all_queries_matched = True
        samples = []

        for uid in query_user_ids:
            preds = [Predicate("user_id", "eq", uid), Predicate("status", "eq", "PAID")]
            sql_rows = oracle.query_select("orders", preds)

            # 无 GSI：全分片散射扫描
            full_rows, full_m, queried_shards = engine.select("orders", preds)
            scan_latencies.append(full_m.elapsed_ms)
            scan_rows_list.append(num_orders)

            # 有 GSI：单索引分片查指针 + 定向回表 + 附加谓词过滤
            gsi_rows, gsi_m, gsi_stats = engine.select_by_gsi(
                "idx_orders_user_id",
                sec_value=uid,
                extra_predicates=[Predicate("status", "eq", "PAID")],
            )
            gsi_latencies.append(gsi_m.elapsed_ms)
            gsi_rows_list.append(gsi_stats["scanned_rows"])
            gsi_shards_touched.append(len(gsi_stats["data_shards_touched"]))

            matched = (
                oracle.compare_results(full_rows, sql_rows)["matched"]
                and oracle.compare_results(gsi_rows, sql_rows)["matched"]
            )
            samples.append({"user_id": uid, "scan_ms": full_m.elapsed_ms, "gsi_ms": gsi_m.elapsed_ms,
                            "sqlite_matched": matched})
            if not matched:
                all_queries_matched = False

        # 2. 同步增删改维护一致性验证（INSERT / UPDATE 变更索引列 / DELETE）
        new_order = {"order_id": 90001, "user_id": 42, "region": "east", "amount": 388.5, "status": "PAID"}
        ins_res = engine.upsert_row_with_gsi("orders", "order_id", new_order)

        # 将刚插入的订单从 user_id=42 改为 user_id=99，验证旧索引条目被清理、新索引条目生效
        updated_order = dict(new_order, user_id=99, amount=410.0)
        upd_res = engine.upsert_row_with_gsi("orders", "order_id", updated_order)

        # 删除一条已有订单（order_id = 1），验证 GSI 同步清理
        target_del = next(r for r in orders if r["order_id"] == 1)
        del_uid = target_del["user_id"]
        del_res = engine.delete_row_with_gsi("orders", "order_id", pk_val=1, shard_key_val=1)

        # 在 SQLite 基准中应用完全相同的三次变更并逐行对拍
        mutated_orders = [r for r in orders if r["order_id"] != 1] + [updated_order]
        oracle.load_table("orders", mutated_orders)

        mutation_checks = {}
        for check_uid in sorted({42, 99, del_uid}):
            g_rows, _, _ = engine.select_by_gsi("idx_orders_user_id", sec_value=check_uid)
            s_rows = oracle.query_select("orders", [Predicate("user_id", "eq", check_uid)])
            mutation_checks[str(check_uid)] = oracle.compare_results(g_rows, s_rows)["matched"]
        mutation_sync_ok = all(mutation_checks.values())

        # 3. 破坏验证：强杀 user_id=99 对应的 GSI 索引分片，验证 GSI 查询安全报错而非返回空集
        idx_shard_99 = engine.gsi_catalog["idx_orders_user_id"]["partitioner"].locate(99)
        cluster.kill_shard(idx_shard_99)
        gsi_fault_rejected = False
        gsi_fault_error = ""
        try:
            engine.select_by_gsi("idx_orders_user_id", sec_value=99)
        except ShardUnavailableError as exc:
            gsi_fault_rejected = exc.shard_id == idx_shard_99
            gsi_fault_error = str(exc)

    oracle.close()

    avg_scan_rows = round(statistics.mean(scan_rows_list), 2)
    avg_gsi_rows = round(statistics.mean(gsi_rows_list), 2)
    scan_reduction_pct = round((1.0 - avg_gsi_rows / avg_scan_rows) * 100.0, 3)

    avg_scan_ms = round(statistics.mean(scan_latencies), 3)
    avg_gsi_ms = round(statistics.mean(gsi_latencies), 3)
    latency_speedup = round(avg_scan_ms / avg_gsi_ms, 2) if avg_gsi_ms > 0 else 0.0
    avg_data_shards = round(statistics.mean(gsi_shards_touched), 2)

    passed = (
        all_queries_matched
        and mutation_sync_ok
        and gsi_fault_rejected
        and scan_reduction_pct >= 99.0
    )

    # 绘图：左图单次查询扫描行数对比（对数坐标突出 8000 vs ~4 的量级差），右图平均查询延迟与同步写放大对比
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    bars_scan = axes[0].bar(
        ["无 GSI\n(全分片散射扫描)", "启用 GSI\n(索引路由+定向回表)"],
        [avg_scan_rows, max(avg_gsi_rows, 0.1)],
        width=0.46,
        color=["#C73E1D", "#2E86AB"],
        alpha=0.88,
    )
    axes[0].set_yscale("log")
    axes[0].set_ylim(1, num_orders * 3.5)
    axes[0].set_ylabel("平均扫描行数 (对数刻度)")
    axes[0].set_title(f"非分片键点查扫描量对比（减少 {scan_reduction_pct:.2f}%）")
    for b, v in zip(bars_scan, [avg_scan_rows, avg_gsi_rows]):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.1f} 行", ha="center", va="bottom", fontsize=9.5)

    bars_lat = axes[1].bar(
        ["无 GSI\n(平均查询耗时)", "启用 GSI\n(平均查询耗时)"],
        [avg_scan_ms, avg_gsi_ms],
        width=0.46,
        color=["#C73E1D", "#2E86AB"],
        alpha=0.88,
    )
    axes[1].set_ylim(0, max(avg_scan_ms, avg_gsi_ms) * 1.25)
    axes[1].set_ylabel("平均查询延迟 (ms)")
    axes[1].set_title(f"非分片键查询延迟对比（提速 {latency_speedup:.2f}x，40 次均值）")
    for b, v in zip(bars_lat, [avg_scan_ms, avg_gsi_ms]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(avg_scan_ms, avg_gsi_ms) * 0.03, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(rec.chart_path("chart_exp06_gsi.png"))
    plt.close(fig)

    raw_data = {
        "passed": passed,
        "dataset": {"orders_rows": num_orders, "distinct_users": num_users, "num_shards": num_shards},
        "gsi_partition_counts": gsi_dist,
        "query_benchmark": {
            "num_queries": len(query_user_ids),
            "all_matched_sqlite": all_queries_matched,
            "full_scan_avg_rows": avg_scan_rows,
            "gsi_avg_scanned_rows": avg_gsi_rows,
            "scan_reduction_pct": scan_reduction_pct,
            "full_scan_avg_ms": avg_scan_ms,
            "gsi_avg_ms": avg_gsi_ms,
            "latency_speedup_x": latency_speedup,
            "avg_data_shards_touched_by_gsi": avg_data_shards,
            "samples": samples,
            "percentiles_ms": {
                mode: {f"p{p}": sorted(values)[ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)}
                for mode, values in (("full_scan", scan_latencies), ("gsi", gsi_latencies))
            },
        },
        "live_mutation_sync": {
            "insert_rpcs": ins_res["rpc_count"],
            "update_index_col_rpcs": upd_res["rpc_count"],
            "delete_rpcs": del_res["rpc_count"],
            "per_user_sqlite_checks": mutation_checks,
            "all_consistent": mutation_sync_ok,
        },
        "index_shard_fault": {
            "killed_index_shard": idx_shard_99,
            "rejected_safely": gsi_fault_rejected,
            "error": gsi_fault_error,
        },
    }

    summary = "\n".join(
        [
            f"判定结果: {'PASS' if passed else 'FAIL'}",
            f"1) 40 次非分片键查询 (WHERE user_id=? AND status='PAID', 主表按 order_id 分片, {num_orders:,} 行):",
            f"   - SQLite 逐行对拍: {sum(s['sqlite_matched'] for s in samples)}/{len(samples)} 全等",
            f"   - 平均扫描行数: 无 GSI = {avg_scan_rows:.1f} 行 -> 有 GSI = {avg_gsi_rows:.2f} 行 (扫描量减少 {scan_reduction_pct:.2f}%)",
            f"   - 平均查询耗时: 无 GSI = {avg_scan_ms:.2f} ms -> 有 GSI = {avg_gsi_ms:.2f} ms (提速 {latency_speedup:.2f}x, 平均仅回表 {avg_data_shards} 个数据分片)",
            f"2) 同步增删改维护验证 (INSERT={ins_res['rpc_count']} RPC, UPDATE索引列={upd_res['rpc_count']} RPC, DELETE={del_res['rpc_count']} RPC): "
            f"SQLite 对拍={'PASS' if mutation_sync_ok else 'FAIL'}",
            f"3) 破坏边界（强杀索引分片 Shard {idx_shard_99}）: 拒绝返回伪空结果={'PASS' if gsi_fault_rejected else 'FAIL'}",
        ]
    )
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}
