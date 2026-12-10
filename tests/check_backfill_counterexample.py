"""Run the delayed-backfill case with the batch version check disabled in a disposable copy."""

import json
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="ddb-backfill-control-") as temp:
        copy = Path(temp)
        for directory in ("experiments", "ddb_sharding"):
            shutil.copytree(root / directory, copy / directory, ignore=shutil.ignore_patterns("__pycache__"))
        server = copy / "ddb_sharding" / "shard_server.py"
        source = server.read_text(encoding="utf-8")
        guard = "if ver is not None and ver < cur_ver:"
        if source.count(guard) != 1:
            raise RuntimeError("Batch version guard changed. Recheck the control before running.")
        server.write_text(source.replace(guard, "if False:  # negative control in temporary copy"), encoding="utf-8")
        probe = ("import json; from experiments.exp07_online_scaling import check_delayed_backfill; "
                 "print(json.dumps(check_delayed_backfill()))")
        output = subprocess.check_output([sys.executable, "-c", probe], cwd=copy, text=True)
        observed = json.loads(output)
    detected = (not observed["passed"] and observed["write"]["dual_written"]
                and observed["skipped_stale"] == 0 and observed["observed_value"] == "before"
                and observed["observed_version"] < observed["write"]["version"])
    record = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
              "command": "python tests/check_backfill_counterexample.py",
              "change_in_temp_copy": guard + " -> if False:", "observation": observed,
              "counterexample_detected": detected}
    path = root / "evidence" / "recheck" / "exp07_online_scaling" / "counterexample.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))
    return 0 if detected else 1


if __name__ == "__main__":
    raise SystemExit(main())
