"""公共数据结构与查询表达式协议定义。

所有分片节点与协调器之间通过 JSON 交换以下结构，确保消息可序列化且易于在日志中追溯。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TableSchema:
    """分布式表元信息。"""

    name: str
    shard_key: str
    strategy: str  # "hash" | "range" | "consistent_hash"
    num_shards: int
    range_bounds: list[int] | None = None
    virtual_nodes: int = 150
    salted_keys: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Predicate:
    """可下推至分片节点的单列过滤谓词。"""

    column: str
    op: str  # "eq" | "ne" | "gt" | "gte" | "lt" | "lte" | "in"
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "op": self.op, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Predicate":
        return cls(column=data["column"], op=data["op"], value=data["value"])


@dataclass
class AggSpec:
    """聚合算子定义，支持 SUM / COUNT / MIN / MAX / AVG。"""

    func: str  # "SUM" | "COUNT" | "MIN" | "MAX" | "AVG"
    column: str  # "*" 仅用于 COUNT
    alias: str

    def to_dict(self) -> dict[str, Any]:
        return {"func": self.func.upper(), "column": self.column, "alias": self.alias}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AggSpec":
        return cls(func=data["func"].upper(), column=data["column"], alias=data["alias"])


@dataclass
class TransferMetrics:
    """一次查询或实验中的网络传输与耗时统计。"""

    inter_shard_rows: int = 0
    inter_shard_bytes: int = 0
    result_rows_to_coord: int = 0
    result_bytes_to_coord: int = 0
    rpc_count: int = 0
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def eval_predicate(row: dict[str, Any], pred: dict[str, Any]) -> bool:
    """在单行记录上执行过滤谓词（用于分片端谓词下推）。"""
    col = pred["column"]
    op = pred["op"]
    val = pred["value"]
    if col not in row:
        return False
    cell = row[col]
    if cell is None:
        return False
    if op == "eq":
        return cell == val
    if op == "ne":
        return cell != val
    if op == "gt":
        return cell > val
    if op == "gte":
        return cell >= val
    if op == "lt":
        return cell < val
    if op == "lte":
        return cell <= val
    if op == "in":
        return cell in val
    raise ValueError(f"Unsupported predicate operator: {op}")


def filter_rows(rows: list[dict[str, Any]], predicates: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """按合取（AND）方式过滤行列表。"""
    if not predicates:
        return list(rows)
    return [r for r in rows if all(eval_predicate(r, p) for p in predicates)]


def compute_partial_aggs(
    rows: list[dict[str, Any]],
    agg_specs: list[dict[str, Any]],
    group_by: str | None = None,
) -> dict[str, dict[str, Any]]:
    """在分片本地计算部分聚合状态。

    注意 AVG 不可直接对各分片平均值再求平均，必须传递 (sum, count) 二元组，
    由协调器汇总后计算 total_sum / total_count。
    """
    buckets: dict[str, list[dict[str, Any]]] = {}
    if group_by is None:
        buckets["__ALL__"] = rows
    else:
        for row in rows:
            gkey = str(row.get(group_by))
            buckets.setdefault(gkey, []).append(row)

    partials: dict[str, dict[str, Any]] = {}
    for gkey, group_rows in buckets.items():
        state: dict[str, Any] = {}
        for spec in agg_specs:
            func = spec["func"].upper()
            col = spec["column"]
            alias = spec["alias"]
            if func == "COUNT":
                if col == "*":
                    state[alias] = len(group_rows)
                else:
                    state[alias] = sum(1 for r in group_rows if r.get(col) is not None)
            elif func == "SUM":
                vals = [r[col] for r in group_rows if r.get(col) is not None]
                state[alias] = sum(vals) if vals else None
            elif func == "MIN":
                vals = [r[col] for r in group_rows if r.get(col) is not None]
                state[alias] = min(vals) if vals else None
            elif func == "MAX":
                vals = [r[col] for r in group_rows if r.get(col) is not None]
                state[alias] = max(vals) if vals else None
            elif func == "AVG":
                vals = [r[col] for r in group_rows if r.get(col) is not None]
                state[alias] = {"sum": sum(vals), "count": len(vals)}
            else:
                raise ValueError(f"Unsupported aggregation function: {func}")
        partials[gkey] = state
    return partials


def merge_partial_aggs(
    shard_partials: list[dict[str, dict[str, Any]]],
    agg_specs: list[dict[str, Any]],
    group_by: str | None = None,
) -> list[dict[str, Any]]:
    """在协调器端归并所有分片的部分聚合结果。"""
    merged: dict[str, dict[str, Any]] = {}

    for partial_map in shard_partials:
        for gkey, state in partial_map.items():
            if gkey not in merged:
                merged[gkey] = {}
            acc = merged[gkey]
            for spec in agg_specs:
                func = spec["func"].upper()
                alias = spec["alias"]
                val = state[alias]
                if func == "COUNT":
                    acc[alias] = acc.get(alias, 0) + val
                elif func == "SUM":
                    previous = acc.get(alias)
                    if val is not None:
                        acc[alias] = val if previous is None else previous + val
                elif func == "MIN":
                    if val is not None:
                        acc[alias] = val if acc.get(alias) is None else min(acc[alias], val)
                    else:
                        acc.setdefault(alias, None)
                elif func == "MAX":
                    if val is not None:
                        acc[alias] = val if acc.get(alias) is None else max(acc[alias], val)
                    else:
                        acc.setdefault(alias, None)
                elif func == "AVG":
                    prev = acc.get(alias, {"sum": 0, "count": 0})
                    acc[alias] = {
                        "sum": prev["sum"] + val["sum"],
                        "count": prev["count"] + val["count"],
                    }

    results: list[dict[str, Any]] = []
    if not merged and group_by is None:
        empty_row: dict[str, Any] = {}
        for spec in agg_specs:
            func = spec["func"].upper()
            alias = spec["alias"]
            empty_row[alias] = 0 if func == "COUNT" else None
        return [empty_row]

    for gkey in sorted(merged.keys()):
        acc = merged[gkey]
        out: dict[str, Any] = {}
        if group_by is not None:
            out[group_by] = int(gkey) if gkey.lstrip("-").isdigit() else gkey
        for spec in agg_specs:
            func = spec["func"].upper()
            alias = spec["alias"]
            if func == "AVG":
                pair = acc[alias]
                out[alias] = round(pair["sum"] / pair["count"], 6) if pair["count"] > 0 else None
            elif func == "SUM":
                total = acc.get(alias)
                out[alias] = round(total, 6) if isinstance(total, float) else total
            else:
                out[alias] = acc[alias]
        results.append(out)
    return results
