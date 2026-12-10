"""实验 3（exp03_hotspot，破坏实验）：热点倾斜故障注入、单分片长尾延迟观测与加盐治理复测。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
import time
from typing import Any
import matplotlib.pyplot as plt

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.sharding import HashPartitioner, KeySaltingRouter
from experiments.common import EvidenceRecorder, setup_matplotlib_style


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def _run_concurrent_workload(
    engine: DistributedQueryEngine,
    workload: list[tuple[int, str]],
    router: Any,
    workers: int = 16,
) -> dict[str, Any]:
    latencies_ms: list[float] = []

    def _exec_one(item: tuple[int, str]) -> float:
        seq, key = item
        t0 = time.perf_counter()
        engine.kv_put(key, {"seq": seq, "key": key}, router=router, seq=seq)
        return (time.perf_counter() - t0) * 1000.0

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        latencies_ms = list(pool.map(_exec_one, workload))
    total_ms = (time.perf_counter() - t_start) * 1000.0

    latencies_ms.sort()
    stats = engine.cluster.stats_all()
    per_shard_ops = [s["kv_op_count"] for s in stats]
    total_ops = sum(per_shard_ops)
    avg_ops = total_ops / len(per_shard_ops)
    max_ops = max(per_shard_ops)
    skew_ratio = max_ops / avg_ops if avg_ops > 0 else 0.0

    return {
        "total_ops": total_ops,
        "total_wall_ms": round(total_ms, 2),
        "throughput_ops_sec": round(total_ops / (total_ms / 1000.0), 2),
        "per_shard_ops": per_shard_ops,
        "max_shard_share_pct": round((max_ops / total_ops) * 100.0, 2),
        "skew_ratio_max_over_avg": round(skew_ratio, 3),
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "p99_ms": _percentile(latencies_ms, 99),
        "max_ms": round(latencies_ms[-1], 3),
    }


def run_exp03(evidence_root: str, command_str: str) -> dict[str, Any]:
    setup_matplotlib_style()
    rec = EvidenceRecorder(evidence_root, "exp03_hotspot", command_str, seed=2026)

    num_shards = 4
    total_requests = 320
    hot_ratio = 0.80
    hot_key = "hot_flash_sale_sku_001"
    work_ms = 4.0

    rng = random.Random(2026)
    workload: list[tuple[int, str]] = []
    for seq in range(total_requests):
        if rng.random() < hot_ratio:
            workload.append((seq, hot_key))
        else:
            workload.append((seq, f"cold_sku_{rng.randint(1, 200):03d}"))

    base_router = HashPartitioner(num_shards)
    hot_shard_id = base_router.locate(hot_key)

    with ShardCluster(num_shards=num_shards) as cluster:
        engine = DistributedQueryEngine(cluster)

        # 阶段 A（破坏注入）：无热点治理，80% 并发流量集中冲击单个热点键
        cluster.reset_all()
        # 模拟单分片磁盘/锁串行处理开销 4.0ms，使排队效应在多进程 HTTP 下真实显现
        cluster.set_simulated_work_ms(work_ms)
        before = _run_concurrent_workload(engine, workload, router=base_router, workers=16)

        # 阶段 B（热点治理）：开启 Key Salting（将该热点键拆分为 N=4 个盐桶）复测同一负载
        cluster.reset_all()
        cluster.set_simulated_work_ms(work_ms)
        salting_router = KeySaltingRouter(base_router, hot_keys={hot_key: num_shards})
        after = _run_concurrent_workload(engine, workload, router=salting_router, workers=16)

        # 验证热点键加盐后的扇出读取正确性
        cluster.set_simulated_work_ms(0.0)
        salted_read = engine.kv_get(hot_key, salting_router)
        salted_read_ok = salted_read.get("found") is True and salted_read.get("fanout") == num_shards and len(
            salted_read.get("values", [])
        ) == num_shards

    p99_reduction_pct = round(((before["p99_ms"] - after["p99_ms"]) / before["p99_ms"]) * 100.0, 2)
    throughput_gain = round(after["throughput_ops_sec"] / before["throughput_ops_sec"], 2)
    skew_triggered = before["max_shard_share_pct"] >= 75.0 and before["skew_ratio_max_over_avg"] >= 3.0
    governance_effective = (
        after["skew_ratio_max_over_avg"] <= 1.25
        and after["p99_ms"] < before["p99_ms"] * 0.70
        and throughput_gain >= 2.0
        and salted_read_ok
    )
    passed = skew_triggered and governance_effective

    # 绘图：左图单分片请求分布对比，右图 P50/P95/P99 长尾延迟对比
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    shard_labels = [f"Shard {i}" for i in range(num_shards)]
    x = list(range(num_shards))
    w = 0.36
    b1 = axes[0].bar([i - w / 2 for i in x], before["per_shard_ops"], width=w, color="#C73E1D", alpha=0.88, label="治理前（热点倾斜）")
    b2 = axes[0].bar([i + w / 2 for i in x], after["per_shard_ops"], width=w, color="#2E86AB", alpha=0.88, label="治理后（加盐打散）")
    axes[0].axhline(total_requests / num_shards, color="#444444", linestyle="--", linewidth=1.1, label=f"理想均分线 ({int(total_requests / num_shards)} ops)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(shard_labels)
    axes[0].set_ylim(0, max(before["per_shard_ops"] + after["per_shard_ops"]) * 1.16)
    axes[0].set_ylabel("分片处理请求数 (ops)")
    axes[0].set_title(f"热点注入 (80% 流量命中 Shard {hot_shard_id}) 与加盐治理对比")
    axes[0].legend(fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 5, f"{int(val)}", ha="center", va="bottom", fontsize=8.5)

    pct_labels = ["P50", "P95", "P99"]
    lat_before = [before["p50_ms"], before["p95_ms"], before["p99_ms"]]
    lat_after = [after["p50_ms"], after["p95_ms"], after["p99_ms"]]
    xp = list(range(len(pct_labels)))
    lb1 = axes[1].bar([i - w / 2 for i in xp], lat_before, width=w, color="#C73E1D", alpha=0.88, label="治理前")
    lb2 = axes[1].bar([i + w / 2 for i in xp], lat_after, width=w, color="#2E86AB", alpha=0.88, label="治理后（Key Salting）")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(pct_labels)
    axes[1].set_ylim(0, max(lat_before + lat_after) * 1.16)
    axes[1].set_ylabel("请求延迟 (ms)")
    axes[1].set_title(f"并发长尾延迟改善（P99 下降 {p99_reduction_pct:.1f}%）")
    axes[1].legend(fontsize=8.5)
    for bars in (lb1, lb2):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(rec.chart_path("chart_exp03_hotspot.png"))
    plt.close(fig)

    raw_data = {
        "passed": passed,
        "fault_config": {
            "num_shards": num_shards,
            "total_requests": total_requests,
            "concurrency": 16,
            "hot_key": hot_key,
            "hot_ratio": hot_ratio,
            "hot_shard_id": hot_shard_id,
            "simulated_work_ms": work_ms,
        },
        "before_governance": before,
        "after_governance": after,
        "p99_reduction_pct": p99_reduction_pct,
        "throughput_gain_x": throughput_gain,
        "salted_fanout_read_verified": salted_read_ok,
        "acceptance_checks": {
            "skew_fault_observed": skew_triggered,
            "governance_balanced_and_faster": governance_effective,
        },
    }

    summary = "\n".join(
        [
            f"判定结果: {'PASS' if passed else 'FAIL'}",
            f"破坏注入条件: {total_requests} 并发请求 (16 线程), 80% 流量命中单热点键 '{hot_key}' (归属 Shard {hot_shard_id})",
            f"1) 治理前（破坏观测）:",
            f"   - 各分片负载: {before['per_shard_ops']} (最大分片占比 {before['max_shard_share_pct']}%, 倾斜比 max/avg = {before['skew_ratio_max_over_avg']}x)",
            f"   - 延迟分布: P50={before['p50_ms']} ms, P95={before['p95_ms']} ms, P99={before['p99_ms']} ms, 吞吐={before['throughput_ops_sec']} ops/s",
            f"2) 治理后（Key Salting 拆分为 {num_shards} 盐桶复测）:",
            f"   - 各分片负载: {after['per_shard_ops']} (最大分片占比 {after['max_shard_share_pct']}%, 倾斜比 max/avg = {after['skew_ratio_max_over_avg']}x)",
            f"   - 延迟分布: P50={after['p50_ms']} ms, P95={after['p95_ms']} ms, P99={after['p99_ms']} ms (P99 下降 {p99_reduction_pct}%), 吞吐={after['throughput_ops_sec']} ops/s",
            f"3) 加盐热点键扇出读校验: {'PASS' if salted_read_ok else 'FAIL'} (fanout={salted_read.get('fanout')})",
        ]
    )
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}
