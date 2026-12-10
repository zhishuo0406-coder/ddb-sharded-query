"""单机 SQLite 基准对拍器。

将同一份原始数据导入内存 SQLite 数据库并执行标准 SQL，
用于逐行精确校验分布式跨分片 JOIN 与分布式部分聚合的正确性。
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ddb_sharding.protocol import AggSpec, Predicate


def _infer_sql_type(value: Any) -> str:
    if isinstance(value, bool):
        return "INTEGER"
    if isinstance(value, int):
        return "INTEGER"
    if isinstance(value, float):
        return "REAL"
    return "TEXT"


def _predicates_to_sql(predicates: list[Predicate] | None, table_alias: str | None = None) -> tuple[str, list[Any]]:
    if not predicates:
        return "", []
    clauses: list[str] = []
    params: list[Any] = []
    op_map = {
        "eq": "=",
        "ne": "!=",
        "gt": ">",
        "gte": ">=",
        "lt": "<",
        "lte": "<=",
    }
    for p in predicates:
        col_ref = f"{table_alias}.{p.column}" if table_alias else p.column
        if p.op == "in":
            placeholders = ",".join("?" for _ in p.value)
            clauses.append(f"{col_ref} IN ({placeholders})")
            params.extend(list(p.value))
        elif p.op in op_map:
            clauses.append(f"{col_ref} {op_map[p.op]} ?")
            params.append(p.value)
        else:
            raise ValueError(f"Unsupported SQL predicate op: {p.op}")
    return " AND ".join(clauses), params


def _canonical_value(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 5)
    return v


def _canonical_rows(rows: list[dict[str, Any]]) -> list[tuple[tuple[str, Any], ...]]:
    normalized = [
        tuple((k, _canonical_value(row[k])) for k in sorted(row.keys()))
        for row in rows
    ]
    normalized.sort()
    return normalized


class SQLiteOracle:
    """用于与分布式引擎逐行对拍的单机 SQLite 基准库。"""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.table_columns: dict[str, list[str]] = {}

    def close(self) -> None:
        self.conn.close()

    def load_table(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise ValueError(f"Cannot infer schema for empty table {table}")
        cols = list(rows[0].keys())
        self.table_columns[table] = cols
        col_defs = ", ".join(f"{c} {_infer_sql_type(rows[0][c])}" for c in cols)
        cur = self.conn.cursor()
        cur.execute(f"DROP TABLE IF EXISTS {table}")
        cur.execute(f"CREATE TABLE {table} ({col_defs})")
        placeholders = ", ".join("?" for _ in cols)
        cur.executemany(
            f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})",
            [tuple(r[c] for c in cols) for r in rows],
        )
        self.conn.commit()

    def query_select(self, table: str, predicates: list[Predicate] | None = None) -> list[dict[str, Any]]:
        where_sql, params = _predicates_to_sql(predicates)
        sql = f"SELECT * FROM {table}"
        if where_sql:
            sql += f" WHERE {where_sql}"
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_aggregate(
        self,
        table: str,
        agg_specs: list[AggSpec],
        predicates: list[Predicate] | None = None,
        group_by: str | None = None,
    ) -> list[dict[str, Any]]:
        select_parts: list[str] = []
        if group_by is not None:
            select_parts.append(group_by)
        for s in agg_specs:
            func = s.func.upper()
            select_parts.append(f"{func}({s.column}) AS {s.alias}")
        where_sql, params = _predicates_to_sql(predicates)
        sql = f"SELECT {', '.join(select_parts)} FROM {table}"
        if where_sql:
            sql += f" WHERE {where_sql}"
        if group_by is not None:
            sql += f" GROUP BY {group_by} ORDER BY {group_by}"
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            for s in agg_specs:
                if s.func.upper() in ("AVG", "SUM") and isinstance(d[s.alias], float):
                    d[s.alias] = round(d[s.alias], 6)
            out.append(d)
        return out

    def query_join(
        self,
        left_table: str,
        right_table: str,
        left_key: str,
        right_key: str,
        left_predicates: list[Predicate] | None = None,
        right_predicates: list[Predicate] | None = None,
    ) -> list[dict[str, Any]]:
        l_cols = [f'l.{c} AS "{left_table}.{c}"' for c in self.table_columns[left_table]]
        r_cols = [f'r.{c} AS "{right_table}.{c}"' for c in self.table_columns[right_table]]
        where_parts: list[str] = []
        params: list[Any] = []
        lw, lp = _predicates_to_sql(left_predicates, table_alias="l")
        if lw:
            where_parts.append(lw)
            params.extend(lp)
        rw, rp = _predicates_to_sql(right_predicates, table_alias="r")
        if rw:
            where_parts.append(rw)
            params.extend(rp)

        sql = (
            f"SELECT {', '.join(l_cols + r_cols)} "
            f"FROM {left_table} AS l "
            f"INNER JOIN {right_table} AS r ON l.{left_key} = r.{right_key}"
        )
        if where_parts:
            sql += " WHERE " + " AND ".join(where_parts)
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def compare_results(
        dist_rows: list[dict[str, Any]],
        sqlite_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """严格比对分布式结果与 SQLite 结果是否完全一致。"""
        c_dist = _canonical_rows(dist_rows)
        c_sql = _canonical_rows(sqlite_rows)
        matched = c_dist == c_sql
        diff_sample: dict[str, Any] = {}
        if not matched:
            set_d = set(c_dist)
            set_s = set(c_sql)
            diff_sample = {
                "only_in_dist_count": len(set_d - set_s),
                "only_in_sqlite_count": len(set_s - set_d),
                "only_in_dist_sample": [dict(x) for x in list(set_d - set_s)[:3]],
                "only_in_sqlite_sample": [dict(x) for x in list(set_s - set_d)[:3]],
            }
        return {
            "matched": matched,
            "dist_row_count": len(dist_rows),
            "sqlite_row_count": len(sqlite_rows),
            "diff": diff_sample,
        }
