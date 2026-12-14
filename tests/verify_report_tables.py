"""Compare the public CSV or selected Word report tables with archived experiments."""
import argparse
import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_TABLE = ROOT / "report" / "public" / "table-4-4.csv"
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


def expected_tables(template_layout=False):
    def evidence(experiment):
        path = ROOT / "evidence" / experiment / "raw_output.json"
        return json.loads(path.read_text(encoding="utf-8"))["data"]

    joins = evidence("exp01_correctness")["same_dataset_join_comparison"]
    if template_layout:
        yield "4-4", "策略", [
            [label, f"{row['estimated_inter_shard_rows']:,.1f}",
             f"{row['actual_inter_shard_rows']:,}", f"{row['actual_inter_shard_bytes']:,}",
             f"{row['elapsed_ms']:.2f}", f"{row['result_rows']:,}"]
            for label, row in zip(("colocated（本地化）", "broadcast_right（广播小表）", "repartition（双表重分区）"), joins)
        ]
        return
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
    parser.add_argument("report", type=Path, nargs="?", default=PUBLIC_TABLE)
    args = parser.parse_args()
    is_csv = args.report.suffix.lower() == ".csv"
    if is_csv:
        with args.report.open(encoding="utf-8-sig", newline="") as source:
            tables = [list(csv.reader(source))]
        if not tables[0] or tables[0][0] != ["策略", "估算传输行", "实测传输行", "传输字节", "中位耗时（ms）", "结果行数"]:
            print("表 4-4 的 CSV 表头缺失或列名不符")
            return 1
    else:
        tables = read_tables(args.report)
    errors = []
    template_layout = is_csv or any(table and table[0][:2] == ["用例", "对应功能"] for table in tables)
    for number, header, expected in expected_tables(template_layout):
        matches = [table for table in tables if table and table[0] and table[0][0].startswith(header)]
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
    print("PASS：报告数表与归档逐行相符。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
