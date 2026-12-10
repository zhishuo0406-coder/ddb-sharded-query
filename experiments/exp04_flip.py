"""实验 4（exp04_flip）：策略翻转临界点实验——固定大表规模、变化小表行数，对照理论公式 |S|* = |R| / (N - 1)。"""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.oracle import SQLiteOracle
from ddb_sharding.planner import CostPlanner
from experiments.common import (
    EvidenceRecorder,
    generate_orders,
    generate_users,
    setup_matplotlib_style,
)


def run_exp04(evidence_root: str, command_str: str) -> dict[str, Any]:
    setup_matplotlib_style()
    rec = EvidenceRecorder(evidence_root, "exp04_flip", command_str, seed=2026)

    num_shards = 4
    large_rows = 6000
    small_sizes = [400, 800, 1200, 1600, 2000, 2400, 3000, 4000, 5000]
    theoretical_flip = CostPlanner.theoretical_flip_point(large_rows, num_shards)  # 6000 / 3 = 2000

    # 固定大表 orders (|R| = 6000)，按 order_id 哈希分片（与连接键 user_id 非对齐）
    orders = generate_orders(large_rows, max_user_id=max(small_sizes), seed=202604)

    points: list[dict[str, Any]] = []
    spot_check_matched = True

    with ShardCluster(num_shards=num_shards) as cluster:
        engine = DistributedQueryEngine(cluster)
        engine.register_table("orders", shard_key="order_id", strategy="hash")
        engine.load_table("orders", orders)

        for s_size in small_sizes:
            users = generate_users(s_size, seed=2026)
            step = max(1, s_size // num_shards)
            bounds = [step * i for i in range(1, num_shards)]
            # 小表按 user_id 范围分片，使其与重分区 hash(user_id)%N 独立，真实反映全量 Shuffle 传输
            engine.register_table("users", shard_key="user_id", strategy="range", range_bounds=bounds)
            engine.load_table("users", users)

            # 每种策略运行 3 次取中位耗时以平滑本机调度抖动，传输行数严格确定
            b_runs = [
                engine.join("orders", "users", "user_id", "user_id", forced_strategy="broadcast")
                for _ in range(3)
            ]
            r_runs = [
                engine.join("orders", "users", "user_id", "user_id", forced_strategy="repartition")
                for _ in range(3)
            ]
            b_rows, b_plan, b_metrics = b_runs[0]
            r_rows, r_plan, r_metrics = r_runs[0]
            b_median_ms = round(sorted(m.elapsed_ms for _, _, m in b_runs)[1], 3)
            r_median_ms = round(sorted(m.elapsed_ms for _, _, m in r_runs)[1], 3)
            _, auto_plan, _ = engine.join("orders", "users", "user_id", "user_id", forced_strategy=None)

            # 在临界点 s_size == 2000 处做 SQLite 全量对拍抽检
            if s_size == int(theoretical_flip):
                oracle = SQLiteOracle()
                oracle.load_table("orders", orders)
                oracle.load_table("users", users)
                sql_res = oracle.query_join("orders", "users", "user_id", "user_id")
                spot_check_matched = (
                    oracle.compare_results(b_rows, sql_res)["matched"]
                    and oracle.compare_results(r_rows, sql_res)["matched"]
                )
                oracle.close()

            same_count = len(b_rows) == len(r_rows)
            b_theory = CostPlanner.estimate_broadcast_rows(s_size, num_shards)
            r_theory = CostPlanner.estimate_repartition_rows(large_rows, s_size, num_shards)

            points.append(
                {
                    "small_rows": s_size,
                    "large_rows": large_rows,
                    "broadcast_actual_rows": b_metrics.inter_shard_rows,
                    "broadcast_theory_rows": round(b_theory, 1),
                    "broadcast_elapsed_ms": b_median_ms,
                    "repartition_actual_rows": r_metrics.inter_shard_rows,
                    "repartition_theory_rows": round(r_theory, 1),
                    "repartition_elapsed_ms": r_median_ms,
                    "auto_chosen_strategy": auto_plan.strategy,
                    "result_count_equal": same_count,
                    "actual_winner_by_rows": (
                        "broadcast"
                        if b_metrics.inter_shard_rows <= r_metrics.inter_shard_rows
                        else "repartition"
                    ),
                }
            )

    # 寻找实测传输行数的翻转点（最后一个 broadcast <= repartition 与第一个 repartition < broadcast 之间）
    empirical_flip_range: list[int] = []
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        diff0 = p0["broadcast_actual_rows"] - p0["repartition_actual_rows"]
        diff1 = p1["broadcast_actual_rows"] - p1["repartition_actual_rows"]
        if diff0 <= 0 and diff1 > 0:
            # 线性插值估算精确翻转点
            frac = (0 - diff0) / (diff1 - diff0) if diff1 != diff0 else 0.0
            interp_flip = round(p0["small_rows"] + frac * (p1["small_rows"] - p0["small_rows"]), 1)
            empirical_flip_range = [p0["small_rows"], p1["small_rows"]]
            break
    else:
        interp_flip = -1.0

    # 判定标准：
    # 1. 所有规模下广播与重分区结果行数一致，且临界点 SQLite 抽检全等；
    # 2. 实测插值翻转点落在理论临界点 |S|* = 2000 的 ±10% 以内；
    # 3. 代价模型在 |S| < 2000 选 broadcast_right，在 |S| > 2000 选 repartition。
    planner_flip_ok = all(
        (p["auto_chosen_strategy"] == "broadcast_right" if p["small_rows"] < theoretical_flip else True)
        and (p["auto_chosen_strategy"] == "repartition" if p["small_rows"] > theoretical_flip else True)
        for p in points
    )
    flip_err_pct = abs(interp_flip - theoretical_flip) / theoretical_flip * 100.0 if interp_flip > 0 else 100.0
    passed = (
        all(p["result_count_equal"] for p in points)
        and spot_check_matched
        and planner_flip_ok
        and flip_err_pct <= 10.0
    )

    # 绘图：双子图（左：跨分片传输行数翻转曲线；右：实测端到端耗时曲线）
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    xs = [p["small_rows"] for p in points]

    axes[0].plot(xs, [p["broadcast_actual_rows"] for p in points], "o-", color="#F18F01", linewidth=2.0, label="广播实测传输行")
    axes[0].plot(xs, [p["broadcast_theory_rows"] for p in points], "--", color="#B86B00", alpha=0.8, label="广播理论 (N-1)|S|")
    axes[0].plot(xs, [p["repartition_actual_rows"] for p in points], "s-", color="#2E86AB", linewidth=2.0, label="重分区实测传输行")
    axes[0].plot(
        xs,
        [p["repartition_theory_rows"] for p in points],
        ":",
        color="#124E66",
        alpha=0.85,
        label="重分区理论 (N-1)/N·(|R|+|S|)",
    )
    axes[0].axvline(theoretical_flip, color="#C73E1D", linestyle="-.", linewidth=1.4, label=f"理论临界点 |S|*={int(theoretical_flip)}")
    axes[0].set_xlabel("小表行数 |S| (固定大表 |R|=6,000, N=4)")
    axes[0].set_ylabel("跨分片传输行数 (rows)")
    axes[0].set_title(f"策略翻转：传输行数实测 vs 理论（实测翻转≈{interp_flip}）")
    axes[0].legend(fontsize=8.0, loc="upper left")

    axes[1].plot(xs, [p["broadcast_elapsed_ms"] for p in points], "o-", color="#F18F01", linewidth=2.0, label="广播实测耗时")
    axes[1].plot(xs, [p["repartition_elapsed_ms"] for p in points], "s-", color="#2E86AB", linewidth=2.0, label="重分区实测耗时")
    axes[1].axvline(theoretical_flip, color="#C73E1D", linestyle="-.", linewidth=1.4, label=f"理论临界点 |S|*={int(theoretical_flip)}")
    axes[1].set_xlabel("小表行数 |S| (固定大表 |R|=6,000, N=4)")
    axes[1].set_ylabel("查询总耗时 (ms)")
    axes[1].set_title("策略翻转：广播 vs 重分区端到端耗时")
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(rec.chart_path("chart_exp04_strategy_flip.png"))
    plt.close(fig)

    raw_data = {
        "passed": passed,
        "num_shards": num_shards,
        "large_rows": large_rows,
        "theoretical_flip_small_rows": theoretical_flip,
        "empirical_interpolated_flip_rows": interp_flip,
        "empirical_flip_bracket": empirical_flip_range,
        "flip_relative_error_pct": round(flip_err_pct, 2),
        "planner_auto_flip_verified": planner_flip_ok,
        "sqlite_spot_check_at_flip": spot_check_matched,
        "sweep_points": points,
    }

    lines = [
        f"判定结果: {'PASS' if passed else 'FAIL'}",
        f"固定大表 |R| = {large_rows}, 分片数 N = {num_shards}, 理论临界点 |S|* = |R|/(N-1) = {theoretical_flip:.1f}",
        f"实测线性插值翻转点 = {interp_flip} 行 (相对理论误差 {flip_err_pct:.2f}%), 临界点 SQLite 抽检={'PASS' if spot_check_matched else 'FAIL'}",
        "",
        "  |S|  | 广播实测行 | 广播理论行 | 重分区实测行 | 重分区理论行 | 广播(ms) | 重分区(ms) | 优化器自动选择",
        "  -----|------------|------------|--------------|--------------|----------|------------|----------------",
    ]
    for p in points:
        lines.append(
            f"  {p['small_rows']:>4d} | {p['broadcast_actual_rows']:>10d} | {p['broadcast_theory_rows']:>10.1f} | "
            f"{p['repartition_actual_rows']:>12d} | {p['repartition_theory_rows']:>12.1f} | "
            f"{p['broadcast_elapsed_ms']:>8.2f} | {p['repartition_elapsed_ms']:>10.2f} | {p['auto_chosen_strategy']}"
        )
    summary = "\n".join(lines)
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}
