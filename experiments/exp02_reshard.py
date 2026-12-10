"""实验 2（exp02_reshard）：再分片迁移比例测量（N=3→4 对照 (N-1)/N，并对比一致性哈希扩展）。"""

from __future__ import annotations

import math
from typing import Any
import matplotlib.pyplot as plt

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.executor import DistributedQueryEngine
from ddb_sharding.sharding import (
    ConsistentHashPartitioner,
    HashPartitioner,
    RangePartitioner,
)
from experiments.common import EvidenceRecorder, setup_matplotlib_style


def _measure_migration(keys: list[int], old_part: Any, new_part: Any) -> dict[str, Any]:
    moved = 0
    new_counts = [0] * new_part.num_shards
    for k in keys:
        old_s = old_part.locate(k)
        new_s = new_part.locate(k)
        new_counts[new_s] += 1
        if old_s != new_s:
            moved += 1
    avg = len(keys) / new_part.num_shards
    std = math.sqrt(sum((c - avg) ** 2 for c in new_counts) / new_part.num_shards)
    return {
        "total_keys": len(keys),
        "moved_keys": moved,
        "migration_ratio": round(moved / len(keys), 6),
        "new_shard_counts": new_counts,
        "balance_cv": round(std / avg, 4),
    }


def run_exp02(evidence_root: str, command_str: str) -> dict[str, Any]:
    setup_matplotlib_style()
    rec = EvidenceRecorder(evidence_root, "exp02_reshard", command_str, seed=2026)

    num_keys = 12000
    keys = list(range(1, num_keys + 1))

    # 1. 核心对照：N = 3 -> 4
    hash_3 = HashPartitioner(3)
    hash_4 = HashPartitioner(4)
    hash_3_to_4 = _measure_migration(keys, hash_3, hash_4)

    range_3 = RangePartitioner(3, bounds=[4000, 8000])
    range_4 = RangePartitioner(4, bounds=[3000, 6000, 9000])
    range_3_to_4 = _measure_migration(keys, range_3, range_4)

    ch_3 = ConsistentHashPartitioner(3, virtual_nodes=150)
    ch_4 = ConsistentHashPartitioner(4, virtual_nodes=150)
    ch_3_to_4 = _measure_migration(keys, ch_3, ch_4)

    # 2. 扩展扫描：N_old -> N_new (2->3, 3->4, 4->5, 5->6) 对照理论公式
    scaling_series: list[dict[str, Any]] = []
    for n_old in (2, 3, 4, 5):
        n_new = n_old + 1
        h_res = _measure_migration(keys, HashPartitioner(n_old), HashPartitioner(n_new))
        c_res = _measure_migration(
            keys,
            ConsistentHashPartitioner(n_old, virtual_nodes=150),
            ConsistentHashPartitioner(n_new, virtual_nodes=150),
        )
        scaling_series.append(
            {
                "transition": f"{n_old}->{n_new}",
                "n_new": n_new,
                "hash_measured": h_res["migration_ratio"],
                "hash_theory": round((n_new - 1) / n_new, 6),
                "consistent_hash_measured": c_res["migration_ratio"],
                "consistent_hash_theory": round(1.0 / n_new, 6),
            }
        )

    # 3. 真实多进程集群端到端在线数据迁移验证（3 分片集群 -> 4 分片集群，2000 条样本）
    sample_rows = [{"id": i, "payload": f"val_{i}"} for i in range(1, 2001)]
    with ShardCluster(num_shards=3) as cluster_old:
        eng_old = DistributedQueryEngine(cluster_old)
        eng_old.register_table("items", shard_key="id", strategy="hash")
        eng_old.load_table("items", sample_rows)
        exported_rows, _, _ = eng_old.select("items")

    migrated_live = 0
    for r in exported_rows:
        if hash_3.locate(r["id"]) != hash_4.locate(r["id"]):
            migrated_live += 1

    with ShardCluster(num_shards=4) as cluster_new:
        eng_new = DistributedQueryEngine(cluster_new)
        eng_new.register_table("items", shard_key="id", strategy="hash")
        new_dist = eng_new.load_table("items", exported_rows)
        reloaded_rows, _, _ = eng_new.select("items")

    expected_rows = sorted(sample_rows, key=lambda row: row["id"])
    actual_rows = sorted(reloaded_rows, key=lambda row: row["id"])
    live_migration_ok = actual_rows == expected_rows

    # 判定标准：
    # - 普通哈希 3->4 实测迁移率与理论值 3/4=0.75 绝对误差 < 0.02
    # - 一致性哈希 3->4 实测迁移率与理论值 1/4=0.25 绝对误差 < 0.05 且明显低于普通哈希
    # - 真实集群迁移 0 丢数
    hash_err = abs(hash_3_to_4["migration_ratio"] - 0.75)
    ch_err = abs(ch_3_to_4["migration_ratio"] - 0.25)
    passed = hash_err < 0.02 and ch_err < 0.05 and live_migration_ok

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # 左图：N=3->4 三种分片策略迁移率对照
    labels = ["取模哈希\n(Hash % N)", "范围分片\n(均分切分)", "一致性哈希\n(150 虚拟节点)"]
    measured_vals = [
        hash_3_to_4["migration_ratio"] * 100,
        range_3_to_4["migration_ratio"] * 100,
        ch_3_to_4["migration_ratio"] * 100,
    ]
    colors = ["#C73E1D", "#F18F01", "#2E86AB"]
    bars = axes[0].bar(labels, measured_vals, width=0.5, color=colors, alpha=0.88)
    axes[0].axhline(75.0, color="#C73E1D", linestyle="--", linewidth=1.3, label="理论 (N-1)/N = 75.0%")
    axes[0].axhline(25.0, color="#2E86AB", linestyle=":", linewidth=1.4, label="理论 1/N = 25.0%")
    axes[0].set_ylim(0, 95)
    axes[0].set_ylabel("键迁移比例 (%)")
    axes[0].set_title("再分片 N=3→4 迁移比例对比 (12,000 keys)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    for b, v in zip(bars, measured_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)

    # 右图：不同扩容步长下的实测与理论拟合曲线
    x_labels = [s["transition"] for s in scaling_series]
    x_pos = list(range(len(x_labels)))
    axes[1].plot(x_pos, [s["hash_measured"] * 100 for s in scaling_series], "o-", color="#C73E1D", label="取模哈希实测")
    axes[1].plot(x_pos, [s["hash_theory"] * 100 for s in scaling_series], "--", color="#7A1C0A", label="理论 (N-1)/N")
    axes[1].plot(
        x_pos,
        [s["consistent_hash_measured"] * 100 for s in scaling_series],
        "s-",
        color="#2E86AB",
        label="一致性哈希实测",
    )
    axes[1].plot(
        x_pos,
        [s["consistent_hash_theory"] * 100 for s in scaling_series],
        ":",
        color="#124E66",
        label="理论 1/N",
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("分片扩容变化 (N_old → N_new)")
    axes[1].set_ylabel("键迁移比例 (%)")
    axes[1].set_title("扩容规模与迁移比例：实测 vs 理论公式")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(rec.chart_path("chart_exp02_reshard.png"))
    plt.close(fig)

    raw_data = {
        "passed": passed,
        "num_keys": num_keys,
        "transition_3_to_4": {
            "hash": {**hash_3_to_4, "theoretical_ratio": 0.75, "abs_error": round(hash_err, 6)},
            "range": range_3_to_4,
            "consistent_hash": {**ch_3_to_4, "theoretical_ratio": 0.25, "abs_error": round(ch_err, 6)},
        },
        "scaling_series": scaling_series,
        "live_cluster_migration": {
            "full_rows_matched": live_migration_ok,
            "compared_fields": ["id", "payload"],
            "sample_rows": len(sample_rows),
            "moved_rows": migrated_live,
            "moved_ratio": round(migrated_live / len(sample_rows), 4),
            "new_cluster_distribution": new_dist,
            "zero_data_loss": live_migration_ok,
        },
    }

    summary = "\n".join(
        [
            f"判定结果: {'PASS' if passed else 'FAIL'}",
            f"1) N=3→4 (12,000 keys) 迁移比例对照:",
            f"   - 取模哈希 (Hash % N): 实测 {hash_3_to_4['migration_ratio']*100:.2f}% ({hash_3_to_4['moved_keys']}/{num_keys}), "
            f"理论 (N-1)/N = 75.00%, 绝对误差 = {hash_err*100:.2f}%",
            f"   - 范围分片 (均分切分): 实测 {range_3_to_4['migration_ratio']*100:.2f}% ({range_3_to_4['moved_keys']}/{num_keys})",
            f"   - 一致性哈希 (150 虚拟节点): 实测 {ch_3_to_4['migration_ratio']*100:.2f}% ({ch_3_to_4['moved_keys']}/{num_keys}), "
            f"理论 1/N = 25.00%, 绝对误差 = {ch_err*100:.2f}%, 负载均衡变异系数 CV = {ch_3_to_4['balance_cv']}",
            f"2) 真实 3→4 进程集群端到端迁移 (2,000 行): 迁移 {migrated_live} 行 ({migrated_live/len(sample_rows)*100:.2f}%), "
            f"零丢数校验={'PASS' if live_migration_ok else 'FAIL'}",
        ]
    )
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}
