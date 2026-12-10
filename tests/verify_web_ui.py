"""Web 控制台全量端到端自动化校验脚本。

在同一进程内拉起本地 Web 控制台（含 4 节点真实多进程分片集群），
逐项探测静态页面、Evidence 静态资源、JOIN/聚合/GSI 对拍、路由环、
热点注入治理、节点强杀 Fail-Fast 与在线扩缩容接口，最后优雅关闭。
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ddb_sharding.web_server import create_web_server


def _get(url: str) -> tuple[int, bytes, str]:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


def _post_json(url: str, payload: dict) -> dict:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    server, controller = create_web_server(project_root=PROJECT_ROOT, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        # 1. 静态前端资源与 evidence 静态资源
        code, html, ctype = _get(f"{base}/")
        assert code == 200 and "text/html" in ctype and "分片查询实验台" in html.decode("utf-8")
        code, css, _ = _get(f"{base}/static/styles.css")
        assert code == 200 and len(css) > 1000
        code, js, _ = _get(f"{base}/static/app.js")
        assert code == 200 and len(js) > 2000
        code, mf, _ = _get(f"{base}/evidence/manifest.json")
        assert code == 200 and json.loads(mf.decode("utf-8"))["all_passed"] is True

        # 2. 集群状态
        st = json.loads(_get(f"{base}/api/cluster/status")[1].decode("utf-8"))
        assert st["ok"] and st["num_shards"] == 4 and all(s["alive"] for s in st["shards"])

        # 3. 交互式 JOIN / 聚合 / GSI 全部通过 SQLite 对拍
        j_res = _post_json(
            f"{base}/api/query/join",
            {"layout": "non_colocated", "strategy": "auto", "order_status": "PAID", "min_amount": 0, "min_tier": 3},
        )
        assert j_res["ok"] and j_res["sqlite_check"]["matched"] is True

        a_res = _post_json(
            f"{base}/api/query/aggregate",
            {"status": "PAID", "min_amount": 100, "group_by": "region"},
        )
        assert a_res["ok"] and a_res["sqlite_check"]["matched"] is True
        empty = _post_json(f"{base}/api/query/aggregate", {"status": "ALL", "min_amount": 1000000})
        assert empty["ok"] and empty["sqlite_check"]["matched"]
        assert empty["rows"] == [{"order_cnt": 0, "total_amount": None, "min_amount": None,
                                  "max_amount": None, "avg_amount": None}]

        g_res = _post_json(f"{base}/api/query/gsi", {"user_id": 42, "status": "PAID"})
        assert g_res["ok"] and g_res["full_scan"]["sqlite_matched"] and g_res["gsi"]["sqlite_matched"]
        assert g_res["scan_reduction_pct"] > 99.0

        # 4. 路由环与热点治理演练
        r_res = _post_json(f"{base}/api/router/inspect", {"key": "user_1001", "num_shards": 4, "virtual_nodes": 150})
        assert r_res["ok"] and len(r_res["ring_visualization"]["points"]) == 48

        h_before = _post_json(f"{base}/api/hotspot/run", {"enable_salting": False, "total_requests": 120})
        h_after = _post_json(f"{base}/api/hotspot/run", {"enable_salting": True, "total_requests": 120})
        assert h_before["ok"] and h_after["ok"]
        assert h_before["skew_ratio"] > 2.5 and h_after["skew_ratio"] < 1.35

        # 5. 强杀分片 -> 验证 JOIN Fail-Fast -> 重启恢复
        k_res = _post_json(f"{base}/api/cluster/kill", {"shard_id": 2})
        assert k_res["ok"] and k_res["status"]["shards"][2]["alive"] is False
        j_fail = _post_json(f"{base}/api/query/join", {"layout": "colocated", "strategy": "auto"})
        assert j_fail["ok"] is False and j_fail["error_type"] == "ShardUnavailableError"
        rs_res = _post_json(f"{base}/api/cluster/restart", {"shard_id": 2})
        assert rs_res["ok"] and all(s["alive"] for s in rs_res["status"]["shards"])

        # 6. 在线扩容 (4->5) 与在线缩容 (5->4)
        so_res = _post_json(f"{base}/api/cluster/scale_out", {})
        assert so_res["ok"] and so_res["status"]["num_shards"] == 5
        si_res = _post_json(f"{base}/api/cluster/scale_in", {})
        assert si_res["ok"] and si_res["status"]["num_shards"] == 4

        # 7. 实验列表接口
        exps = json.loads(_get(f"{base}/api/experiments")[1].decode("utf-8"))
        assert exps["ok"] and len(exps["experiments"]) == 7

        print("WEB UI E2E VERIFICATION: ALL 13 CHECKS PASSED (including empty aggregate)!")
        print(
            f"  JOIN={j_res['plan']['strategy']} ({j_res['metrics']['inter_shard_rows']} rows), "
            f"GSI scan reduction={g_res['scan_reduction_pct']}%, "
            f"Hotspot skew={h_before['skew_ratio']}x -> {h_after['skew_ratio']}x, "
            f"Scale 4->5->4 OK"
        )
        return 0
    finally:
        server.shutdown()
        server.server_close()
        controller.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
