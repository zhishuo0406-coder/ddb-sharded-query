"""一键启动与全量实验复现入口。

用法：
  python run.py --demo                  # 一键运行全部 7 组实验并生成 evidence/ 证据包与图表
  python run.py --exp exp01_correctness # 单独运行指定编号的实验
  python run.py --ui --port 8080        # 启动交互式 Web 可视化控制台（离线零依赖）
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from typing import Callable

from ddb_sharding.web_server import run_web_dashboard
from experiments.exp01_correctness import run_exp01
from experiments.exp02_reshard import run_exp02
from experiments.exp03_hotspot import run_exp03
from experiments.exp04_flip import run_exp04
from experiments.exp05_node_fail import run_exp05
from experiments.exp06_gsi import run_exp06
from experiments.exp07_online_scaling import run_exp07

EXPERIMENTS: dict[str, tuple[str, Callable[[str, str], dict]]] = {
    "exp01_correctness": ("基础 CRUD、谓词下推、部分聚合与三种 JOIN 的 SQLite 对拍", run_exp01),
    "exp02_reshard": ("再分片 N=3→4 迁移比例对照 (N-1)/N 及一致性哈希扩展", run_exp02),
    "exp03_hotspot": ("破坏实验：热点倾斜注入与加盐打散治理复测", run_exp03),
    "exp04_flip": ("策略翻转：广播 vs 重分区临界点对照 |S|* = |R|/(N-1)", run_exp04),
    "exp05_node_fail": ("破坏实验：单分片强杀与已知失效边界验证", run_exp05),
    "exp06_gsi": ("可选扩展：全局二级索引（GSI）性能加速、增删改同步与故障边界", run_exp06),
    "exp07_online_scaling": ("可选扩展：在线扩缩容（N=3→4→3 并发读写零中断与零丢数校验）", run_exp07),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="DDB 方向二：分片存储与跨分片查询一键复现入口")
    parser.add_argument("--demo", action="store_true", help="一键运行全部 7 组实验并生成 evidence/ 归档")
    parser.add_argument(
        "--exp",
        choices=list(EXPERIMENTS.keys()),
        help="单独运行某一组实验",
    )
    parser.add_argument("--ui", action="store_true", help="启动交互式 Web 可视化控制台（内置实时多进程分片集群）")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web 控制台监听地址（默认 127.0.0.1）")
    parser.add_argument("--evidence-dir", help="另存本轮实验输出，路径相对于项目根目录")
    parser.add_argument("--port", type=int, default=8080, help="Web 控制台端口（默认 8080）")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    if args.ui:
        run_web_dashboard(project_root=project_root, host=args.host, port=args.port)
        return 0

    if not args.demo and not args.exp:
        # 默认行为等同于 --demo，降低评审运行门槛
        args.demo = True

    evidence_root = os.path.join(project_root, args.evidence_dir or "evidence")
    os.makedirs(evidence_root, exist_ok=True)

    cmd_str = "python " + " ".join(sys.argv)
    targets = list(EXPERIMENTS.keys()) if args.demo else [args.exp]

    print("=" * 78)
    print("DDB 课程大作业（方向二）：分片存储与跨分片查询原型系统")
    print(f"执行命令: {cmd_str}")
    print(f"证据目录: {evidence_root}")
    print("=" * 78)

    manifest_entries = []
    all_passed = True

    for exp_id in targets:
        desc, runner = EXPERIMENTS[exp_id]
        print(f"\n>>> 运行 [{exp_id}] {desc}")
        result = runner(evidence_root, cmd_str)
        print(result["summary"])
        entry = result["manifest"]
        manifest_entries.append(entry)
        if not entry["passed"]:
            all_passed = False

    manifest_path = os.path.join(evidence_root, "manifest.json")
    existing_map = {}
    if os.path.exists(manifest_path) and not args.demo:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                old = json.load(f)
                for item in old.get("experiments", []):
                    existing_map[item["exp_id"]] = item
        except Exception:  # noqa: BLE001
            pass

    for entry in manifest_entries:
        existing_map[entry["exp_id"]] = entry

    manifest_doc = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "command": cmd_str,
        "all_passed": all(v["passed"] for v in existing_map.values()),
        "experiments": [existing_map[k] for k in EXPERIMENTS if k in existing_map],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_doc, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"全部实验完成，总判定: {'ALL PASS' if all_passed else 'SOME FAILED'}")
    print(f"证据总索引已写入: {manifest_path}")
    print("=" * 78)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
