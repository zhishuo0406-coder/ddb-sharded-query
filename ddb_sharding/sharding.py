"""分片路由策略实现：哈希分片、范围分片、一致性哈希（含虚拟节点）与热点加盐。"""

from __future__ import annotations

from abc import ABC, abstractmethod
import bisect
import hashlib
from typing import Any


def stable_hash(key: Any) -> int:
    """使用 SHA-256 构造跨进程确定性的 64 位无符号哈希值。

    Python 内置 hash() 受 PYTHONHASHSEED 影响会在不同进程间变化，
    因此分布式路由必须使用确定性哈希函数。
    """
    digest = hashlib.sha256(str(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


class Partitioner(ABC):
    """分片路由器抽象基类。"""

    def __init__(self, num_shards: int) -> None:
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        self.num_shards = num_shards

    @abstractmethod
    def locate(self, key: Any) -> int:
        """根据分片键返回目标分片编号 [0, num_shards - 1]。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略名称。"""


class HashPartitioner(Partitioner):
    """取模哈希分片：shard_id = stable_hash(key) % N。

    优点：分布均匀、路由 O(1)；
    缺点：当 N 扩容为 N+1 时，理论迁移比例高达约 (N_new - 1) / N_new。
    """

    @property
    def name(self) -> str:
        return "hash"

    def locate(self, key: Any) -> int:
        return stable_hash(key) % self.num_shards


class RangePartitioner(Partitioner):
    """范围分片：根据有序切分边界 bounds 将整数键映射到对应分片。

    bounds 长度为 N - 1，例如 N=4, bounds=[2500, 5000, 7500]：
      key < 2500           -> shard 0
      2500 <= key < 5000   -> shard 1
      5000 <= key < 7500   -> shard 2
      key >= 7500          -> shard 3
    """

    def __init__(self, num_shards: int, bounds: list[int] | None = None) -> None:
        super().__init__(num_shards)
        if bounds is None:
            # 默认按 [0, 10000) 均分，调用方也可显式传入数据范围边界
            step = 10000 // num_shards
            bounds = [step * i for i in range(1, num_shards)]
        if len(bounds) != num_shards - 1:
            raise ValueError(f"Expected {num_shards - 1} range bounds, got {len(bounds)}")
        if bounds != sorted(bounds):
            raise ValueError("Range bounds must be sorted in ascending order")
        self.bounds = list(bounds)

    @property
    def name(self) -> str:
        return "range"

    def locate(self, key: Any) -> int:
        try:
            numeric_key = int(key)
        except (TypeError, ValueError):
            # 非数值键退化为稳定哈希映射，避免范围比较异常
            numeric_key = stable_hash(key) % (self.bounds[-1] + 1000 if self.bounds else 10000)
        return bisect.bisect_right(self.bounds, numeric_key)

    def candidate_shards_for_range(self, low: int | None = None, high: int | None = None) -> list[int]:
        """范围查询剪枝：仅返回与 [low, high] 区间相交的分片列表。"""
        start_shard = 0 if low is None else self.locate(low)
        end_shard = self.num_shards - 1 if high is None else self.locate(high)
        return list(range(start_shard, end_shard + 1))


class ConsistentHashPartitioner(Partitioner):
    """一致性哈希分片（带虚拟节点，作为方向二可选扩展）。

    每个物理分片在哈希环上映射 virtual_nodes 个虚拟节点，
    使用二分查找实现 O(log(N * V)) 路由。
    当 N 从 3 扩至 4 时，仅约 1/N (25%) 的键需要迁移至新分片。
    """

    def __init__(self, num_shards: int, virtual_nodes: int = 150) -> None:
        super().__init__(num_shards)
        self.virtual_nodes = virtual_nodes
        self._ring_hashes: list[int] = []
        self._ring_nodes: list[int] = []
        self._build_ring()

    def _build_ring(self) -> None:
        entries: list[tuple[int, int]] = []
        for shard_id in range(self.num_shards):
            for v in range(self.virtual_nodes):
                token = stable_hash(f"shard-{shard_id}#vnode-{v}")
                entries.append((token, shard_id))
        entries.sort(key=lambda x: x[0])
        self._ring_hashes = [t for t, _ in entries]
        self._ring_nodes = [s for _, s in entries]

    @property
    def name(self) -> str:
        return "consistent_hash"

    def locate(self, key: Any) -> int:
        h = stable_hash(key)
        idx = bisect.bisect_left(self._ring_hashes, h)
        if idx == len(self._ring_hashes):
            idx = 0
        return self._ring_nodes[idx]


def build_partitioner(
    strategy: str,
    num_shards: int,
    range_bounds: list[int] | None = None,
    virtual_nodes: int = 150,
) -> Partitioner:
    """工厂方法：按策略名称构建对应分片路由器。"""
    if strategy == "hash":
        return HashPartitioner(num_shards)
    if strategy == "range":
        return RangePartitioner(num_shards, bounds=range_bounds)
    if strategy == "consistent_hash":
        return ConsistentHashPartitioner(num_shards, virtual_nodes=virtual_nodes)
    raise ValueError(f"Unknown sharding strategy: {strategy}")


class KeySaltingRouter:
    """热点键加盐治理封装器。

    对于被识别为热点的逻辑键 k，在写入时附加盐值后缀（k#salt_0 .. k#salt_{F-1}）
    将单键流量打散到多个分片；读取该热点键时则扇出至所有盐桶合并返回。
    """

    def __init__(self, base_partitioner: Partitioner, hot_keys: dict[str, int] | None = None) -> None:
        self.base = base_partitioner
        # hot_keys: {logical_key_str: salt_buckets}
        self.hot_keys: dict[str, int] = dict(hot_keys or {})

    def register_hot_key(self, key: Any, buckets: int | None = None) -> None:
        self.hot_keys[str(key)] = buckets or self.base.num_shards

    def is_hot(self, key: Any) -> bool:
        return str(key) in self.hot_keys

    def route_write(self, key: Any, seq: int) -> tuple[int, str]:
        """返回 (目标分片编号, 存储用物理键)。"""
        k_str = str(key)
        if k_str not in self.hot_keys:
            return self.base.locate(key), k_str
        buckets = self.hot_keys[k_str]
        salt_idx = seq % buckets
        # 直接按盐桶映射到不同分片，保证热点在 N 个分片间严格均匀分散
        shard_id = (self.base.locate(key) + salt_idx) % self.base.num_shards
        physical_key = f"{k_str}#salt_{salt_idx}"
        return shard_id, physical_key

    def route_read(self, key: Any) -> list[tuple[int, str]]:
        """普通键返回单分片路由；热点键返回所有盐桶所在分片与物理键。"""
        k_str = str(key)
        if k_str not in self.hot_keys:
            return [(self.base.locate(key), k_str)]
        buckets = self.hot_keys[k_str]
        base_shard = self.base.locate(key)
        return [
            ((base_shard + salt_idx) % self.base.num_shards, f"{k_str}#salt_{salt_idx}")
            for salt_idx in range(buckets)
        ]
