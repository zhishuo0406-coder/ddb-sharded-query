"""Compare selected numeric tables in the released Word report with archived experiments."""
import argparse
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "report" / "方向二大作业报告（功能修订版）.docx"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def read_tables(path):
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    tables = []
    for table in root.findall("w:body/w:tbl", NS):
        rows = []
        for row in table.findall("w:tr", NS):
            cells = row.findall("w:tc", NS)
            rows.append(["".join(text.text or "" for text in cell.findall(".//w:t", NS)) for cell in cells])
        tables.append(rows)
    return tables


def expected_tables():
    def evidence(experiment):
        path = ROOT / "evidence" / experiment / "raw_output.json"
        return json.loads(path.read_text(encoding="utf-8"))["data"]

    joins = evidence("exp01_correctness")["same_dataset_join_comparison"]
    yield "4-2", "执行策略", [
        [row["executed_strategy"], f"{row['estimated_inter_shard_rows']:,.1f}",
         f"{row['actual_inter_shard_rows']:,}", f"{row['actual_inter_shard_bytes']:,}",
         f"{row['elapsed_ms']:.2f}", f"{row['result_rows']:,}", "PASS" if row["sqlite_matched"] else "FAIL"]
        for row in joins
    ]
    migration = evidence("exp02_reshard")["transition_3_to_4"]
    values = []
    for key, label in [("hash", "取模哈希"), ("range", "范围分片"), ("consistent_hash", "一致性哈希")]:
        row = migration[key]
        # With the experiment's equal range cuts, half the key space changes ownership.
        theory = 0.5 if key == "range" else row["theoretical_ratio"]
        values.append([label, f"{row['moved_keys']:,}", f"{row['migration_ratio']:.2%}", f"{theory:.2%}",
                       f"{abs(row['migration_ratio'] - theory) * 100:.2f}", f"{row['balance_cv']:.4f}"])
    yield "4-3", "分片策略", values
    sweep = evidence("exp04_flip")["sweep_points"]
    yield "4-5", "小表 |S|", [
        [f"{row['small_rows']:,}", f"{row['broadcast_actual_rows']:,}", f"{row['broadcast_theory_rows']:,.1f}",
         f"{row['repartition_actual_rows']:,}", f"{row['repartition_theory_rows']:,.1f}",
         f"{row['broadcast_elapsed_ms']:.2f}", f"{row['repartition_elapsed_ms']:.2f}", row["auto_chosen_strategy"]]
        for row in sweep
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=DEFAULT_REPORT)
    args = parser.parse_args()
    tables = read_tables(args.report)
    errors = []
    for number, header, expected in expected_tables():
        matches = [table for table in tables if table and table[0][0].startswith(header)]
        if len(matches) != 1 or len(matches[0]) != len(expected) + 1:
            errors.append(f"表 {number} 未唯一匹配或行数不符")
            continue
        for index, (actual, wanted) in enumerate(zip(matches[0][1:], expected), start=1):
            if len(actual) != len(wanted):
                errors.append(f"表 {number} 数据行 {index} 列数不符")
                continue
            if number in ("4-2", "4-3"):
                actual[0] = actual[0].partition("（")[0]
            if number == "4-3":
                actual[3] = re.sub(r"\s+\(.*$", "", actual[3])
            for title, value, target in zip(matches[0][0], actual, wanted):
                if value != target:
                    errors.append(f"表 {number} 数据行 {index}，{title}：报告 {value!r}，归档 {target!r}")
    if errors:
        print("\n".join(errors))
        return 1
    print("PASS：报告表 4-2、4-3、4-5 与归档逐行相符。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
