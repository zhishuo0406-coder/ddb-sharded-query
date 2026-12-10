"""基于“跨分片传输行数”的跨分片 JOIN 代价模型与执行计划选择器。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ddb_sharding.protocol import TableSchema


@dataclass
class JoinPlan:
    """JOIN 物理执行计划及代价估算明细。"""

    strategy: str  # "colocated" | "broadcast_left" | "broadcast_right" | "repartition"
    estimated_inter_shard_rows: float
    left_rows: int
    right_rows: int
    num_shards: int
    colocated_eligible: bool
    candidate_costs: dict[str, float]
    theoretical_flip_small_rows: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CostPlanner:
    """以跨分片网络传输行数为统一度量的代价优化器。

    设分片数为 N，过滤下推后的左表行数为 |R|、右表行数为 |S|：
    1. 本地化 JOIN（Co-located）：
       条件：两表按连接键分片，且使用完全一致的分片策略与分片配置；
       代价：C_colocated = 0。
    2. 广播 JOIN（Broadcast）：
       将较小一侧复制到其余 N - 1 个分片：
       C_broadcast_right = (N - 1) * |S|
       C_broadcast_left  = (N - 1) * |R|
    3. 重分区 JOIN（Repartition / Shuffle）：
       两表各自按 hash(join_key) % N 重新分发，期望有 (N - 1)/N 的行需跨分片发送：
       C_repartition = ((N - 1) / N) * (|R| + |S|)

    当固定大表 |R|、变化小表 |S| 时，广播与重分区的理论翻转临界点满足：
       (N - 1) * |S| = ((N - 1) / N) * (|R| + |S|)
       => |S|* = |R| / (N - 1)
    """

    @staticmethod
    def is_colocated(
        left_schema: TableSchema,
        right_schema: TableSchema,
        left_key: str,
        right_key: str,
    ) -> bool:
        if left_schema.shard_key != left_key or right_schema.shard_key != right_key:
            return False
        if left_schema.strategy != right_schema.strategy:
            return False
        if left_schema.num_shards != right_schema.num_shards:
            return False
        if left_schema.strategy == "range" and left_schema.range_bounds != right_schema.range_bounds:
            return False
        if left_schema.strategy == "consistent_hash" and left_schema.virtual_nodes != right_schema.virtual_nodes:
            return False
        return True

    @staticmethod
    def estimate_broadcast_rows(small_rows: int, num_shards: int) -> float:
        return float((num_shards - 1) * small_rows)

    @staticmethod
    def estimate_repartition_rows(left_rows: int, right_rows: int, num_shards: int) -> float:
        if num_shards <= 1:
            return 0.0
        return ((num_shards - 1) / num_shards) * float(left_rows + right_rows)

    @staticmethod
    def theoretical_flip_point(large_rows: int, num_shards: int) -> float:
        """返回给定大表行数和分片数 N 下，广播与重分区的理论小表翻转临界点 |S|* = |R| / (N - 1)。"""
        if num_shards <= 1:
            return float("inf")
        return float(large_rows) / float(num_shards - 1)

    def choose_join_plan(
        self,
        left_schema: TableSchema,
        right_schema: TableSchema,
        left_key: str,
        right_key: str,
        left_rows: int,
        right_rows: int,
        forced_strategy: str | None = None,
    ) -> JoinPlan:
        n = left_schema.num_shards
        colocated_ok = self.is_colocated(left_schema, right_schema, left_key, right_key)

        candidates: dict[str, float] = {
            "broadcast_right": self.estimate_broadcast_rows(right_rows, n),
            "broadcast_left": self.estimate_broadcast_rows(left_rows, n),
            "repartition": self.estimate_repartition_rows(left_rows, right_rows, n),
        }
        if colocated_ok:
            candidates["colocated"] = 0.0

        large_rows = max(left_rows, right_rows)
        flip_pt = self.theoretical_flip_point(large_rows, n)

        if forced_strategy is not None:
            if forced_strategy == "broadcast":
                chosen = "broadcast_right" if right_rows <= left_rows else "broadcast_left"
            elif forced_strategy == "colocated":
                if not colocated_ok:
                    raise ValueError(
                        f"Cannot force colocated JOIN: tables '{left_schema.name}' and '{right_schema.name}' "
                        f"are not co-located on ({left_key}, {right_key})"
                    )
                chosen = "colocated"
            elif forced_strategy in candidates:
                chosen = forced_strategy
            else:
                raise ValueError(f"Unsupported forced_strategy: {forced_strategy}")
            reason = f"手动指定执行策略 {chosen}（预估跨分片传输 {candidates[chosen]:.1f} 行）"
        else:
            if colocated_ok:
                chosen = "colocated"
                reason = "两表按连接键同策略共置分片，本地化 JOIN 跨分片传输为 0 行"
            else:
                chosen = min(candidates, key=lambda k: candidates[k])
                reason = (
                    f"非共置连接，按最小跨分片传输行数选择 {chosen}"
                    f"（预估 {candidates[chosen]:.1f} 行；广播/重分区理论翻转点 |S|*={flip_pt:.1f} 行）"
                )

        return JoinPlan(
            strategy=chosen,
            estimated_inter_shard_rows=candidates[chosen],
            left_rows=left_rows,
            right_rows=right_rows,
            num_shards=n,
            colocated_eligible=colocated_ok,
            candidate_costs=candidates,
            theoretical_flip_small_rows=flip_pt,
            reason=reason,
        )
