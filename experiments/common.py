"""实验公共工具：确定性数据生成、evidence/ 归档落盘与中文字体绘图配置。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import platform
import random
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_matplotlib_style() -> None:
    """配置清晰的中文字体与网格样式，兼容 Windows 与 Linux 环境。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.28


def generate_users(num_users: int, seed: int = 2026) -> list[dict[str, Any]]:
    """生成确定性用户表，字段：user_id, region, tier, credit。"""
    rng = random.Random(seed)
    regions = ["east", "west", "north", "south"]
    rows: list[dict[str, Any]] = []
    for uid in range(1, num_users + 1):
        rows.append(
            {
                "user_id": uid,
                "region": regions[uid % len(regions)],
                "tier": rng.randint(1, 5),
                "credit": round(rng.uniform(100.0, 2000.0), 2),
            }
        )
    return rows


def generate_orders(num_orders: int, max_user_id: int, seed: int = 202601) -> list[dict[str, Any]]:
    """生成确定性订单表，字段：order_id, user_id, region, amount, status。"""
    rng = random.Random(seed)
    regions = ["east", "west", "north", "south"]
    statuses = ["PAID", "PAID", "PAID", "PENDING", "CANCELLED"]
    rows: list[dict[str, Any]] = []
    for oid in range(1, num_orders + 1):
        rows.append(
            {
                "order_id": oid,
                "user_id": rng.randint(1, max_user_id),
                "region": regions[rng.randint(0, len(regions) - 1)],
                "amount": round(rng.uniform(10.0, 500.0), 2),
                "status": statuses[rng.randint(0, len(statuses) - 1)],
            }
        )
    return rows


class EvidenceRecorder:
    """按大作业硬要求三（可追溯）将实验命令、时间戳、原始数据、摘要与图表落盘。"""

    def __init__(self, evidence_root: str, exp_id: str, command_str: str, seed: int = 2026) -> None:
        self.exp_id = exp_id
        self.exp_dir = os.path.join(evidence_root, exp_id)
        os.makedirs(self.exp_dir, exist_ok=True)
        self.timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        self.command_str = command_str
        self.seed = seed
        self.files: list[str] = []

    def chart_path(self, filename: str) -> str:
        rel = os.path.join(self.exp_id, filename).replace("\\", "/")
        if rel not in self.files:
            self.files.append(rel)
        return os.path.join(self.exp_dir, filename)

    def save(self, raw_data: dict[str, Any], summary_text: str) -> dict[str, Any]:
        meta = {
            "exp_id": self.exp_id,
            "timestamp": self.timestamp,
            "command": self.command_str,
            "seed": self.seed,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        }
        payload = {"meta": meta, "data": raw_data}

        cmd_file = os.path.join(self.exp_dir, "command.txt")
        with open(cmd_file, "w", encoding="utf-8") as f:
            f.write(f"Experiment : {self.exp_id}\n")
            f.write(f"Timestamp  : {self.timestamp}\n")
            f.write(f"Command    : {self.command_str}\n")
            f.write(f"Seed       : {self.seed}\n")
            f.write(f"Python     : {sys.version.splitlines()[0]}\n")

        raw_file = os.path.join(self.exp_dir, "raw_output.json")
        with open(raw_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        sum_file = os.path.join(self.exp_dir, "summary.txt")
        with open(sum_file, "w", encoding="utf-8") as f:
            f.write(f"[{self.exp_id}] {self.timestamp}\n")
            f.write(summary_text.rstrip() + "\n")

        for fname in ("command.txt", "raw_output.json", "summary.txt"):
            rel = os.path.join(self.exp_id, fname).replace("\\", "/")
            if rel not in self.files:
                self.files.append(rel)

        return {
            "exp_id": self.exp_id,
            "timestamp": self.timestamp,
            "passed": bool(raw_data.get("passed", False)),
            "files": sorted(self.files),
        }
