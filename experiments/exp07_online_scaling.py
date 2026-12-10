"""实验 7（exp07_online_scaling，可选扩展）：在线扩缩容（N=3→4 扩容与 4→3 缩容，并发读写零中断与零丢数校验）。"""

from __future__ import annotations

import multiprocessing
import random
import threading
import time
from typing import Any
from unittest.mock import patch
import matplotlib.pyplot as plt

from ddb_sharding.cluster import ShardCluster
from ddb_sharding.resharder import OnlineReshardManager
from ddb_sharding.sharding import ConsistentHashPartitioner
from experiments.common import EvidenceRecorder, setup_matplotlib_style


def _shrink_until_retirement(urls, keys, checkpoint):
    # The parent owns the storage processes; only the coordinator will be killed.
    cluster = ShardCluster(num_shards=len(urls))
    cluster.urls.update(urls)
    manager = OnlineReshardManager(cluster)
    manager.bulk_load_initial(keys)

    def before_retirement():
        checkpoint.send(manager.epoch)
        checkpoint.recv()
        raise RuntimeError("Expected coordinator termination at this checkpoint")

    with patch.object(cluster, "remove_last_shard", before_retirement):
        manager.scale_in()


def check_coordinator_loss():
    """在目标路由已切换而旧分片尚未下线时终止协调器，并直接核对各节点存储。"""
    expected = {f"probe_{i}": i for i in range(128)}
    context = multiprocessing.get_context("spawn")
    with ShardCluster(num_shards=4) as cluster:
        receiver, sender = context.Pipe()
        worker = context.Process(target=_shrink_until_retirement, args=(cluster.urls, expected, sender))
        worker.start()
        sender.close()
        try:
            if not receiver.poll(40):
                raise RuntimeError("Coordinator did not reach the retirement checkpoint")
            epoch = receiver.recv()
        finally:
            if worker.is_alive():
                worker.terminate()
            worker.join(10)
            receiver.close()
        snapshots = []
        for sid in range(4):
            result, _, _ = cluster.post_shard(sid, "/kv/export_all", {})
            snapshots.append({row["key"]: row["value"] for row in result["items"]})
        route = ConsistentHashPartitioner(3, virtual_nodes=150)
        matches = sum(snapshots[route.locate(k)].get(k) == v for k, v in expected.items())
        physical = sum(map(len, snapshots))
        old_copies = len(snapshots[-1])
        observed = (epoch == 2 and worker.exitcode not in (None, 0) and matches == len(expected)
                    and old_copies > 0 and physical == len(expected) + old_copies)
        return {"cutover_epoch": epoch, "shards_responding": len(snapshots), "logical_keys": len(expected),
                "target_values_matched": matches, "physical_copies": physical, "old_shard_keys": old_copies,
                "coordinator_exitcode": worker.exitcode, "boundary_observed": observed}


def run_exp07(evidence_root: str, command_str: str) -> dict[str, Any]:
    setup_matplotlib_style()
    rec = EvidenceRecorder(evidence_root, "exp07_online_scaling", command_str, seed=2026)

    initial_key_count = 3000
    expected_state: dict[str, Any] = {f"acct_{i:05d}": {"bal": i * 10, "rev": 0} for i in range(1, initial_key_count + 1)}
    state_lock = threading.Lock()

    client_metrics = {
        "reads_ok": 0,
        "reads_failed": 0,
        "writes_ok": 0,
        "writes_failed": 0,
        "updates_existing": 0,
        "inserts_new": 0,
        "read_stale_errors": 0,
    }

    stop_event = threading.Event()

    def _run_live_client(mgr: OnlineReshardManager, phase_tag: str, start_seq: int) -> None:
        rng = random.Random(202607 + start_seq)
        seq = start_seq
        while not stop_event.is_set():
            seq += 1
            op = rng.random()
            try:
                if op < 0.45:
                    # 更新已有键（专门用来检验双写 + 单调版本保护能否防止后台回填覆盖新值）
                    k = f"acct_{rng.randint(1, initial_key_count):05d}"
                    val = {"bal": seq * 100, "rev": seq, "phase": phase_tag}
                    mgr.client_put(k, val)
                    with state_lock:
                        expected_state[k] = val
                        client_metrics["writes_ok"] += 1
                        client_metrics["updates_existing"] += 1
                elif op < 0.70:
                    # 插入全新键
                    k = f"live_{phase_tag}_{seq:05d}"
                    val = {"bal": seq, "rev": 1, "phase": phase_tag}
                    mgr.client_put(k, val)
                    with state_lock:
                        expected_state[k] = val
                        client_metrics["writes_ok"] += 1
                        client_metrics["inserts_new"] += 1
                else:
                    # 并发读取校验
                    k = f"acct_{rng.randint(1, initial_key_count):05d}"
                    res = mgr.client_get(k)
                    if res.get("found"):
                        with state_lock:
                            client_metrics["reads_ok"] += 1
                            if res["value"] != expected_state[k]:
                                client_metrics["read_stale_errors"] += 1
                    else:
                        with state_lock:
                            client_metrics["reads_failed"] += 1
            except Exception:  # noqa: BLE001
                with state_lock:
                    if op < 0.70:
                        client_metrics["writes_failed"] += 1
                    else:
                        client_metrics["reads_failed"] += 1
            time.sleep(0.001)

    with ShardCluster(num_shards=3) as cluster:
        mgr = OnlineReshardManager(cluster, strategy="consistent_hash", virtual_nodes=150)
        initial_dist = mgr.bulk_load_initial(expected_state)
        initial_counts = [initial_dist[i] for i in range(3)]

        # 阶段 1：并发客户端不停服条件下执行在线扩容 N = 3 -> 4
        stop_event.clear()
        worker_out = threading.Thread(target=_run_live_client, args=(mgr, "out", 1000), daemon=True)
        worker_out.start()
        time.sleep(0.03)
        scale_out_res = mgr.scale_out()
        time.sleep(0.03)
        stop_event.set()
        worker_out.join(timeout=5.0)

        # 扩容后立即做一次全量逐键一致性与无孤儿重复键校验
        out_mismatches = 0
        for k, exp_v in expected_state.items():
            got = mgr.client_get(k)
            if not got.get("found") or got.get("value") != exp_v:
                out_mismatches += 1
        out_physical_total = sum(s["kv_keys"] for s in cluster.stats_all())
        out_exact_key_count = out_physical_total == len(expected_state)

        # 阶段 2：并发客户端不停服条件下执行在线缩容 N = 4 -> 3
        stop_event.clear()
        worker_in = threading.Thread(target=_run_live_client, args=(mgr, "in", 5000), daemon=True)
        worker_in.start()
        time.sleep(0.03)
        scale_in_res = mgr.scale_in()
        time.sleep(0.03)
        stop_event.set()
        worker_in.join(timeout=5.0)

        # 缩容后做最终全量逐键一致性与无孤儿重复键校验
        in_mismatches = 0
        for k, exp_v in expected_state.items():
            got = mgr.client_get(k)
            if not got.get("found") or got.get("value") != exp_v:
                in_mismatches += 1
        in_physical_total = sum(s["kv_keys"] for s in cluster.stats_all())
        in_exact_key_count = in_physical_total == len(expected_state)

    zero_client_errors = client_metrics["reads_failed"] == 0 and client_metrics["writes_failed"] == 0
    zero_data_loss = out_mismatches == 0 and in_mismatches == 0 and out_exact_key_count and in_exact_key_count
    traffic_interleaved = client_metrics["writes_ok"] >= 15 and client_metrics["reads_ok"] >= 5
    crash = check_coordinator_loss()
    delayed = check_delayed_backfill()
    passed = (zero_client_errors and zero_data_loss and traffic_interleaved
              and client_metrics["read_stale_errors"] == 0 and crash["boundary_observed"] and delayed["passed"])

    # 绘图：左图 N=3 -> N=4 -> N=3 各分片键数演进，右图扩容与缩容迁移规模及切换停顿对比
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    stages = ["初始态 (N=3)", "在线扩容后 (N=4)", "在线缩容后 (N=3)"]
    s0 = [initial_counts[0], scale_out_res["post_shard_key_counts"][0], scale_in_res["post_shard_key_counts"][0]]
    s1 = [initial_counts[1], scale_out_res["post_shard_key_counts"][1], scale_in_res["post_shard_key_counts"][1]]
    s2 = [initial_counts[2], scale_out_res["post_shard_key_counts"][2], scale_in_res["post_shard_key_counts"][2]]
    s3 = [0, scale_out_res["post_shard_key_counts"][3], 0]

    x = list(range(len(stages)))
    w = 0.18
    axes[0].bar([i - 1.5 * w for i in x], s0, width=w, color="#2E86AB", label="Shard 0")
    axes[0].bar([i - 0.5 * w for i in x], s1, width=w, color="#F18F01", label="Shard 1")
    axes[0].bar([i + 0.5 * w for i in x], s2, width=w, color="#4CB944", label="Shard 2")
    axes[0].bar([i + 1.5 * w for i in x], s3, width=w, color="#C73E1D", label="Shard 3 (动态增删)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages)
    axes[0].set_ylabel("分片持有键数 (keys)")
    axes[0].set_title("在线扩缩容 (一致性哈希 150 虚拟节点) 分片键数演进")
    axes[0].legend(fontsize=8.2, ncol=2)

    ops_labels = ["在线扩容\n(N=3 → 4)", "在线缩容\n(N=4 → 3)"]
    mig_vals = [scale_out_res["backfill_migrated_keys"], scale_in_res["backfill_migrated_keys"]]
    gc_vals = [scale_out_res["gc_removed_stale_keys"], scale_in_res["gc_removed_stale_keys"]]
    xm = list(range(len(ops_labels)))
    w2 = 0.32
    b_mig = axes[1].bar([i - w2 / 2 for i in xm], mig_vals, width=w2, color="#2E86AB", alpha=0.88, label="后台回填迁移键数")
    b_gc = axes[1].bar([i + w2 / 2 for i in xm], gc_vals, width=w2, color="#F18F01", alpha=0.88, label="切换后 GC 清理旧键数")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(ops_labels)
    axes[1].set_ylim(0, max(mig_vals + gc_vals) * 1.25)
    axes[1].set_ylabel("键数量 (keys)")
    axes[1].set_title(
        f"在线迁移与清理规模（切换停顿 {scale_out_res['cutover_pause_ms']:.2f} / {scale_in_res['cutover_pause_ms']:.2f} ms）"
    )
    axes[1].legend(fontsize=8.5)
    for bars in (b_mig, b_gc):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 18, f"{int(val)}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(rec.chart_path("chart_exp07_online_scaling.png"))
    plt.close(fig)

    raw_data = {
        "passed": passed,
        "coordinator_loss_before_retirement": crash,
        "delayed_backfill": delayed,
        "initial_keys": initial_key_count,
        "initial_shard_counts": initial_counts,
        "scale_out_3_to_4": scale_out_res,
        "scale_in_4_to_3": scale_in_res,
        "concurrent_client_metrics": client_metrics,
        "integrity_verification": {
            "final_expected_keys": len(expected_state),
            "post_scale_out_mismatches": out_mismatches,
            "post_scale_out_physical_keys": out_physical_total,
            "post_scale_out_no_orphan_duplicates": out_exact_key_count,
            "post_scale_in_mismatches": in_mismatches,
            "post_scale_in_physical_keys": in_physical_total,
            "post_scale_in_no_orphan_duplicates": in_exact_key_count,
            "zero_client_errors": zero_client_errors,
        },
    }

    summary = "\n".join(
        [
            f"判定结果: {'PASS' if passed else 'FAIL'}",
            f"1) 初始 3 分片集群装载 {initial_key_count} 键 (一致性哈希 150 虚拟节点): 分布={initial_counts}",
            f"2) 在线扩容 N=3→4 (动态拉起 Shard {scale_out_res['added_shard_id']}): "
            f"回填 {scale_out_res['backfill_migrated_keys']} 键, 并发双写 {scale_out_res['concurrent_dual_writes']} 次, "
            f"版本防覆盖拦旧 {scale_out_res['stale_backfill_protected_count']} 次, 原子切换停顿 {scale_out_res['cutover_pause_ms']} ms, "
            f"GC清理 {scale_out_res['gc_removed_stale_keys']} 键, 扩容后分布={scale_out_res['post_shard_key_counts']}",
            f"3) 在线缩容 N=4→3 (安全下线 Shard {scale_in_res['removed_shard_id']}): "
            f"回填 {scale_in_res['backfill_migrated_keys']} 键, 并发双写 {scale_in_res['concurrent_dual_writes']} 次, "
            f"版本防覆盖拦旧 {scale_in_res['stale_backfill_protected_count']} 次, 原子切换停顿 {scale_in_res['cutover_pause_ms']} ms, "
            f"GC清理 {scale_in_res['gc_removed_stale_keys']} 键, 缩容后分布={scale_in_res['post_shard_key_counts']}",
            f"4) 迁移期间并发客户端统计: 读成功={client_metrics['reads_ok']}(失败={client_metrics['reads_failed']}), "
            f"写成功={client_metrics['writes_ok']}(更新={client_metrics['updates_existing']}, 新增={client_metrics['inserts_new']}, 失败={client_metrics['writes_failed']})",
            f"5) 全量逐键一致性与零冗余校验 (最终 {len(expected_state)} 键): "
            f"扩容后差异={out_mismatches}(物理总键={out_physical_total}), 缩容后差异={in_mismatches}(物理总键={in_physical_total}) -> {'PASS' if zero_data_loss else 'FAIL'}",
            f"6) 切流后、旧节点下线前终止协调器：目标路由核对 {crash['target_values_matched']}/{crash['logical_keys']}，"
            f"仍有 {crash['old_shard_keys']} 条旧节点副本。本项验证失效边界，自动接管未实现。",
            f"7) 旧回填延后到新双写完成：拦截 {delayed['skipped_stale']} 次，切流后读到 {delayed['observed_value']}，"
            f"物理副本数 {delayed['physical_copies']}，判定 {delayed['passed']}。",
        ]
    )
    manifest_entry = rec.save(raw_data, summary)
    return {"manifest": manifest_entry, "summary": summary, "data": raw_data}


def check_delayed_backfill() -> dict[str, Any]:
    """在真实迁移路径上固定消息顺序：先导出旧值，再双写新值，最后投递旧回填。"""
    with ShardCluster(num_shards=3) as cluster:
        manager = OnlineReshardManager(cluster)
        target = ConsistentHashPartitioner(4)
        key = next(f"overlap_{i}" for i in range(1000) if target.locate(f"overlap_{i}") == 3)
        old_shard = manager.active_partitioner.locate(key)
        manager.bulk_load_initial({key: "before"})
        send = cluster.post_shard
        trace = {}

        def deliver_after_update(shard_id, path, payload, **kwargs):
            if shard_id == 3 and path == "/kv/put_batch" and not trace:
                snapshot = payload["items"][0]
                trace["snapshot_version"] = snapshot["version"]
                trace["snapshot_value"] = snapshot["value"]
                trace["write"] = manager.client_put(key, "after")
            return send(shard_id, path, payload, **kwargs)

        with patch.object(cluster, "post_shard", deliver_after_update):
            transition = manager.scale_out()
        read = manager.client_get(key)
        physical = sum(s["kv_keys"] for s in cluster.stats_all())
        write = trace["write"]
        skipped = transition["stale_backfill_protected_count"]
        passed = (write["dual_written"] and write["version"] > trace["snapshot_version"]
                  and trace["snapshot_value"] == "before" and skipped == 1 and read["found"]
                  and read["value"] == "after" and read["version"] == write["version"] and physical == 1)
        return {"key": key, "old_shard": old_shard, "target_shard": read["shard_id"], **trace,
                "skipped_stale": skipped, "observed_value": read["value"], "observed_version": read["version"],
                "physical_copies": physical, "passed": passed}
