"""实验 1（exp01_correctness）：基础读写、谓词下推、部分聚合、三种跨分片 JOIN 与 SQLite 逐行对拍。"""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.oracle import SQLiteOracle
from ddb_sharding.protocol import AggSpec, Predicate
from ddb_sharding.sharding import HashPartitioner, RangePartitioner
from experiments.common import (
    EvidenceRecorder,
    generate_orders,
    generate_users,
    setup_matplotlib_style,
)


def check_sum_edges(engine: DistributedQueryEngine, oracle: SQLiteOracle) -> list[dict[str, Any]]:
    """在不同物理分片间合并空局部状态，并以相同输入执行 SQLite 查询。"""
    rows = [
        {"id": 1, "category": "cancel", "amount": 12},
        {"id": 2, "category": "missing", "amount": None},
        {"id": 3, "category": "cancel", "amount": -12},
        {"id": 4, "category": "zero", "amount": 0},
        {"id": 5, "category": "missing", "amount": None},
    ]
    table = "sum_edges"
    engine.register_table(table, shard_key="id", strategy="range", range_bounds=[2, 3, 5])
    engine.load_table(table, rows)
    oracle.load_table(table, rows)
    specs = [AggSpec("SUM", "amount", "total"), AggSpec("COUNT", "amount", "valid_count")]
    cases = []
    for category, group_by in [
        ("absent", None), ("missing", None), ("zero", None), ("cancel", None),
        (None, None), (None, "category"), ("absent", "category"),
    ]:
        predicates = [Predicate("category", "eq", category)] if category else []
        actual, _, _ = engine.aggregate(table, specs, predicates=predicates, group_by=group_by)
        expected = oracle.query_aggregate(table, specs, predicates=predicates, group_by=group_by)
        cases.append({"category": category, "group_by": group_by, "actual": actual,
                      "sqlite": expected, "matched": oracle.compare_results(actual, expected)["matched"]})
    return cases


def run_exp01(evidence_root: str, command_str: str) -> dict[str, Any]:
    setup_matplotlib_style()
    rec = EvidenceRecorder(evidence_root, "exp01_correctness", command_str, seed=2026)

    num_shards = 4
    users = generate_users(800, seed=2026)
    orders = generate_orders(4000, max_user_id=800, seed=202601)

    oracle = SQLiteOracle()
    oracle.load_table("users", users)
    oracle.load_table("orders", orders)

    with ShardCluster(num_shards=num_shards) as cluster:
        engine = DistributedQueryEngine(cluster)

        # 1. KV CRUD 验证（哈希路由与范围路由）
        hash_router = HashPartitioner(num_shards)
        range_router = RangePartitioner(num_shards, bounds=[250, 500, 750])
        engine.kv_put("k_alpha", {"v": 42}, hash_router)
        got_alpha = engine.kv_get("k_alpha", hash_router)
        engine.kv_delete("k_alpha", hash_router)
        after_del = engine.kv_get("k_alpha", hash_router)

        engine.kv_put(600, "in_shard_2", range_router)
        got_range = engine.kv_get(600, range_router)
        kv_ok = (
            got_alpha.get("found") is True
            and got_alpha.get("value") == {"v": 42}
            and after_del.get("found") is False
            and got_range.get("found") is True
            and got_range.get("shard_id") == 2
        )

        # 2. 范围分片表加载 + 范围剪枝与谓词下推验证
        engine.register_table("orders_range", shard_key="order_id", strategy="range", range_bounds=[1000, 2000, 3000])
        engine.load_table("orders_range", orders)
        range_preds = [
            Predicate("order_id", "gte", 1200),
            Predicate("order_id", "lt", 1900),
            Predicate("status", "eq", "PAID"),
        ]
        dist_range_rows, range_metrics, queried_shards = engine.select("orders_range", range_preds)
        oracle.load_table("orders_range", orders)
        sql_range_rows = oracle.query_select("orders_range", range_preds)
        range_cmp = oracle.compare_results(dist_range_rows, sql_range_rows)

        # 3. 谓词下推 + 全部五种部分聚合（SUM / COUNT / MIN / MAX / AVG）与 SQLite 对拍
        engine.register_table("orders", shard_key="user_id", strategy="hash")
        engine.register_table("users", shard_key="user_id", strategy="hash")
        orders_dist = engine.load_table("orders", orders)
        users_dist = engine.load_table("users", users)

        agg_specs = [
            AggSpec("COUNT", "*", "order_cnt"),
            AggSpec("SUM", "amount", "total_amount"),
            AggSpec("MIN", "amount", "min_amount"),
            AggSpec("MAX", "amount", "max_amount"),
            AggSpec("AVG", "amount", "avg_amount"),
        ]
        agg_preds = [Predicate("status", "eq", "PAID"), Predicate("amount", "gte", 100.0)]

        dist_agg_global, agg_global_m, agg_global_push = engine.aggregate("orders", agg_specs, predicates=agg_preds)
        sql_agg_global = oracle.query_aggregate("orders", agg_specs, predicates=agg_preds)
        agg_global_cmp = oracle.compare_results(dist_agg_global, sql_agg_global)

        dist_agg_grp, agg_grp_m, agg_grp_push = engine.aggregate(
            "orders", agg_specs, predicates=agg_preds, group_by="region"
        )
        sql_agg_grp = oracle.query_aggregate("orders", agg_specs, predicates=agg_preds, group_by="region")
        agg_grp_cmp = oracle.compare_results(dist_agg_grp, sql_agg_grp)
        sum_edges = check_sum_edges(engine, oracle)

        # 4. 同一数据集上对比三种 JOIN 策略（本地化 / 广播 / 重分区），逐行与 SQLite 对拍
        # - 本地化：orders & users 均按连接键 user_id 哈希共置分片
        # - 广播 / 重分区：同一份数据按非连接键分布（orders 按 order_id 哈希、users 按 user_id 范围分片），
        #   以真实触发跨分片网络传输并与代价模型严格对照
        engine.register_table("orders_by_oid", shard_key="order_id", strategy="hash")
        engine.load_table("orders_by_oid", orders)
        engine.register_table("users_by_range", shard_key="user_id", strategy="range", range_bounds=[200, 400, 600])
        engine.load_table("users_by_range", users)
        oracle.load_table("orders_by_oid", orders)
        oracle.load_table("users_by_range", users)

        left_preds = [Predicate("status", "eq", "PAID")]
        right_preds = [Predicate("tier", "gte", 3)]
        sql_join_coloc = oracle.query_join("orders", "users", "user_id", "user_id", left_preds, right_preds)
        sql_join_non_coloc = oracle.query_join(
            "orders_by_oid", "users_by_range", "user_id", "user_id", left_preds, right_preds
        )

        strategy_results: list[dict[str, Any]] = []
        join_cases = [
            ("colocated", "orders", "users", sql_join_coloc),
            ("broadcast", "orders_by_oid", "users_by_range", sql_join_non_coloc),
            ("repartition", "orders_by_oid", "users_by_range", sql_join_non_coloc),
        ]
        for strat, lt, rt, expected_sql in join_cases:
            # 每种策略连续运行 3 次取中位耗时以平滑本机线程调度抖动
            runs = [
                engine.join(
                    lt,
                    rt,
                    "user_id",
                    "user_id",
                    left_predicates=left_preds,
                    right_predicates=right_preds,
                    forced_strategy=strat,
                )
                for _ in range(3)
            ]
            j_rows, j_plan, j_metrics = runs[0]
            median_ms = round(sorted(m.elapsed_ms for _, _, m in runs)[1], 3)
            cmp_res = oracle.compare_results(j_rows, expected_sql)
            strategy_results.append(
                {
                    "requested_strategy": strat,
                    "executed_strategy": j_plan.strategy,
                    "estimated_inter_shard_rows": round(j_plan.estimated_inter_shard_rows, 2),
                    "actual_inter_shard_rows": j_metrics.inter_shard_rows,
                    "actual_inter_shard_bytes": j_metrics.inter_shard_bytes,
                    "result_rows": j_metrics.result_rows_to_coord,
                    "rpc_count": j_metrics.rpc_count,
                    "elapsed_ms": median_ms,
                    "sqlite_matched": cmp_res["matched"],
                    "sqlite_row_count": cmp_res["sqlite_row_count"],
                }
            )

        # 5. 非共置表场景：验证代价模型自动选型（orders_by_oid ⋈ users_by_range）
        auto_rows, auto_plan, auto_metrics = engine.join(
            "orders_by_oid",
            "users_by_range",
            "user_id",
            "user_id",
            left_predicates=left_preds,
            right_predicates=right_preds,
            forced_strategy=None,
        )
        auto_cmp = oracle.compare_results(auto_rows, sql_join_non_coloc)

    oracle.close()

    # 绘图：同一数据集三种 JOIN 策略传输行数与耗时对比
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = ["本地化\n(Co-located)", "广播\n(Broadcast)", "重分区\n(Repartition)"]
    rows_vals = [r["actual_inter_shard_rows"] for r in strategy_results]
    est_vals = [r["estimated_inter_shard_rows"] for r in strategy_results]
    ms_vals = [r["elapsed_ms"] for r in strategy_results]
    colors = ["#2E86AB", "#F18F01", "#C73E1D"]

    x = list(range(len(labels)))
    bars1 = axes[0].bar(x, rows_vals, width=0.52, color=colors, alpha=0.88, label="实测跨分片传输行数")
    axes[0].scatter(x, est_vals, color="#1B1B1E", zorder=5, s=48, marker="D", label="代价模型预估值")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, max(rows_vals + est_vals) * 1.18)
    axes[0].set_ylabel("跨分片传输行数 (rows)")
    axes[0].set_title("同数据集三种 JOIN 传输行数对比 (N=4)")
    axes[0].legend()
    for b, v in zip(bars1, rows_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(rows_vals) * 0.03, f"{v}", ha="center", va="bottom", fontsize=9)

    bars2 = axes[1].bar(x, ms_vals, width=0.52, color=colors, alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, max(ms_vals) * 1.18)
    axes[1].set_ylabel("查询中位耗时 (ms)")
    axes[1].set_title("同数据集三种 JOIN 端到端耗时对比 (N=4)")
    for b, v in zip(bars2, ms_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(ms_vals) * 0.025, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    chart_file = rec.chart_path("chart_exp01_join_comparison.png")
    fig.savefig(chart_file)
    plt.close(fig)

    all_passed = (
        kv_ok
        and range_cmp["matched"]
        and queried_shards == [1]
        and agg_global_cmp["matched"]
        and agg_grp_cmp["matched"]
        and all(case["matched"] for case in sum_edges)
        and all(r["sqlite_matched"] for r in strategy_results)
        and auto_cmp["matched"]
        and auto_plan.strategy == "broadcast_right"
    )

    raw_data = {
        "passed": all_passed,
        "dataset": {"orders_rows": len(orders), "users_rows": len(users), "num_shards": num_shards},
        "shard_distribution": {"orders": orders_dist, "users": users_dist},
        "kv_crud_passed": kv_ok,
        "range_pruning": {
            "queried_shards": queried_shards,
            "matched_sqlite": range_cmp["matched"],
            "result_rows": range_cmp["dist_row_count"],
            "elapsed_ms": range_metrics.elapsed_ms,
        },
        "partial_aggregation": {
            "sum_edges": sum_edges,
            "global": {
                "matched_sqlite": agg_global_cmp["matched"],
                "result": dist_agg_global,
                "pushdown_stats": agg_global_push,
                "elapsed_ms": agg_global_m.elapsed_ms,
            },
            "group_by_region": {
                "matched_sqlite": agg_grp_cmp["matched"],
                "result": dist_agg_grp,
                "pushdown_stats": agg_grp_push,
                "elapsed_ms": agg_grp_m.elapsed_ms,
            },
        },
        "same_dataset_join_comparison": strategy_results,
        "non_colocated_auto_plan": {
            "plan": auto_plan.to_dict(),
            "metrics": auto_metrics.to_dict(),
            "sqlite_matched": auto_cmp["matched"],
        },
    }

    lines = [
        f"判定结果: {'PASS' if all_passed else 'FAIL'}",
        f"1) KV CRUD (哈希 & 范围): {'PASS' if kv_ok else 'FAIL'}",
        f"2) 范围分片剪枝 [1200, 1900): 仅访问分片 {queried_shards} (共 {num_shards} 个分片), SQLite 对拍={'PASS' if range_cmp['matched'] else 'FAIL'} ({range_cmp['dist_row_count']} 行)",
        f"3) 谓词下推 + 五项部分聚合 (SUM/COUNT/MIN/MAX/AVG):",
        f"   - 全局聚合: SQLite 对拍={'PASS' if agg_global_cmp['matched'] else 'FAIL'}, 扫描 {agg_global_push['scanned_rows']} -> 过滤 {agg_global_push['filtered_rows']} -> 传回协调器仅 {agg_global_push['partial_groups_to_coord']} 条部分聚合状态",
        f"   - 按 region 分组聚合: SQLite 对拍={'PASS' if agg_grp_cmp['matched'] else 'FAIL'}, 传回 {agg_grp_push['partial_groups_to_coord']} 条部分分组状态",
        f"   - SUM 空输入、全 NULL、真零、相消与分组检查：{sum(c['matched'] for c in sum_edges)}/{len(sum_edges)} 与 SQLite 一致",
        "4) 同数据集三种 JOIN 对比 (orders=4000 过滤后 + users=800 过滤后, N=4):",
        "   策略            | 预估传输行 | 实测传输行 | 传输字节  | 耗时(ms) | 结果行数 | SQLite对拍",
        "   ----------------|------------|------------|-----------|----------|----------|-----------",
    ]
    for r in strategy_results:
        lines.append(
            f"   {r['executed_strategy']:<15} | {r['estimated_inter_shard_rows']:>10.1f} | "
            f"{r['actual_inter_shard_rows']:>10d} | {r['actual_inter_shard_bytes']:>9d} | "
            f"{r['elapsed_ms']:>8.2f} | {r['result_rows']:>8d} | {'PASS' if r['sqlite_matched'] else 'FAIL'}"
        )
    lines.append(
        f"5) 非共置表自动选型 (orders按order_id, users按user_id): 代价模型自动选择 {auto_plan.strategy} "
        f"(实测传输 {auto_metrics.inter_shard_rows} 行, SQLite对拍={'PASS' if auto_cmp['matched'] else 'FAIL'})"
    )
    summary = "\n".join(lines)
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}
