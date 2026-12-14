# 分布式分片存储与跨分片查询原型系统（DDB 课程大作业 · 方向二全功能 + 全扩展版）

本项目为《分布式数据库开发》课程大作业**方向二：分片存储与跨分片查询（对应第 4、6 章）**的单人完整实现，不仅覆盖全部必做功能与必做实验，还完整实现了文档列出的**全部三项可选扩展（一致性哈希与虚拟节点、全局二级索引 GSI、在线扩缩容）**。

## 一、环境依赖与一键运行

- **运行环境**：Python 3.10+（实测环境：Python 3.12.7），无需 Docker 或外部数据库。
- **第三方依赖**：仅 `matplotlib`（用于自动生成 6 张实验分析图）；存储、多进程 HTTP 通信与 SQLite 对拍均使用 Python 标准库。

```bash
# 1. 如尚未安装 matplotlib（一般科学计算环境已自带）
python -m pip install -r requirements.txt

# 2. 一键启动多进程分片集群、在 evidence/my-run 下复跑 7 组实验，保留原始归档
python run.py --demo --evidence-dir evidence/my-run

# 3. 一键启动离线交互式 Web 可视化控制台（默认 http://127.0.0.1:8080）
python run.py --ui --port 8080

# 4. 运行 Web 控制台 13 项全量端到端接口校验
python tests/verify_web_ui.py

# 在临时工程副本关闭一个版本判断，检查能否观测到旧值；正式实现不受改动
python tests/check_backfill_counterexample.py

# 核对从 Word 报告提取的表 4-4，也可以传入本地 .docx 路径
python tests/verify_report_tables.py

# 5. 也可按实验编号单独运行任意一项实验
python run.py --exp exp01_correctness --evidence-dir evidence/my-run
python run.py --exp exp02_reshard --evidence-dir evidence/my-run
python run.py --exp exp03_hotspot --evidence-dir evidence/my-run
python run.py --exp exp04_flip --evidence-dir evidence/my-run
python run.py --exp exp05_node_fail --evidence-dir evidence/my-run
python run.py --exp exp06_gsi --evidence-dir evidence/my-run
python run.py --exp exp07_online_scaling --evidence-dir evidence/my-run
```

在首页点「运行查询」，可对照候选 JOIN 的估算传输量与所选计划的实测值。在查询工作台切换到聚合，分别运行全局与分组模式，再提高金额门槛，观察空输入时的计数、求和以及 SQLite 校验结果。详见[课程报告公开版](report/public/report.pdf)。

## 二、目录结构

正式报告第 4.3 节列出故障注入和失败判据。原始批次在 `evidence/manifest.json`；加强断言后的第二批在 `evidence/recheck/manifest.json`。第二批实验五保存 JOIN 故障前后逐行对拍，实验六保存 40 组耗时原样本，实验七同时保存正常实现的旧回填试验及临时副本的反例记录。

```text
ddb-sharded-query/
├── run.py                            # 一键启动与全部 7 组实验复现入口
├── README.md                         # 运行说明、架构与验收对照
├── AI_USAGE.md                       # 原创性与 AI 使用记录（已完成个人复核）
├── ddb_sharding/
│   ├── protocol.py                   # 表元数据、谓词下推、部分聚合计算与合并、传输统计结构
│   ├── sharding.py                   # 哈希分片、范围分片、一致性哈希（虚拟节点扩展）、热点加盐
│   ├── shard_server.py               # 独立分片节点 HTTP 进程（表存储、主键索引、GSI、版本 KV、Shuffle）
│   ├── cluster.py                    # 多进程分片集群生命周期管理、动态增删节点与故障注入
│   ├── planner.py                    # 以“跨分片传输行数”为度量的代价模型与 JOIN 计划选择器
│   ├── executor.py                   # 分布式协调器（路由剪枝、部分聚合、三种 JOIN、GSI 读写维护）
│   ├── resharder.py                  # 在线扩缩容状态机（双写、单调版本回填、原子切换、在途读排空、GC）
│   ├── oracle.py                     # 单机 SQLite 基准对拍器（逐行校验 JOIN、聚合与 GSI 一致性）
│   └── web_server.py                 # 标准库 Web 控制台后端（REST API + 静态资源与 Evidence 托管）
├── web/                              # 离线原生前端单页控制台（无 Node/npm 依赖）
│   ├── index.html                    # 四大功能面板：拓扑扩缩容 / JOIN与GSI对拍 / 路由环与热点 / 实验追溯
│   ├── styles.css                    # 控制台响应式样式表
│   └── app.js                        # 实时集群控制、SVG 拓扑/哈希环绘制、交互查询与图表预览
├── tests/
│   └── verify_web_ui.py              # Web 前后端 13 项端到端自动化校验脚本
├── experiments/
│   ├── common.py                     # 确定性数据生成、evidence/ 落盘与图表样式配置
│   ├── exp01_correctness.py          # 实验 1：CRUD、范围剪枝、五项部分聚合、三种 JOIN 与 SQLite 对拍
│   ├── exp02_reshard.py              # 实验 2：再分片 N=3→4（对照 (N-1)/N 及一致性哈希扩展）
│   ├── exp03_hotspot.py              # 实验 3（破坏实验）：热点倾斜注入与加盐打散治理复测
│   ├── exp04_flip.py                 # 实验 4：策略翻转（实测广播 vs 重分区临界点对照 |S|*=|R|/(N-1)）
│   ├── exp05_node_fail.py            # 实验 5（破坏实验）：主动 kill 分片进程验证已知失效边界
│   ├── exp06_gsi.py                  # 实验 6（可选扩展）：全局二级索引性能加速、增删改同步与故障边界
│   └── exp07_online_scaling.py       # 实验 7（可选扩展）：在线扩缩容 N=3→4→3 并发读写零中断与零丢数
├── evidence/                         # run.py --demo 自动生成的原始证据目录（含 manifest.json）
└── report/
    └── public/                      # 报告正文、表 4-4 和缩容故障时序图
```

## 三、必做功能与全部三项可选扩展验收对照

| 大作业要求 | 类型 | 本项目实现位置 | 验收与证据文件 |
| :--- | :---: | :--- | :--- |
| 哈希 + 范围分片，N 可配置 | 必做 | `ddb_sharding/sharding.py` | `evidence/exp01_correctness/`、`evidence/exp02_reshard/` |
| 路由与分片剪枝 | 必做 | `sharding.py` + `executor.py` | `evidence/exp01_correctness/summary.txt` |
| 本地化 / 广播 / 重分区三种 JOIN | 必做 | `executor.py` + `shard_server.py` | `evidence/exp01_correctness/raw_output.json` |
| 谓词下推 + 五项部分聚合 | 必做 | `protocol.py` + `shard_server.py` | `evidence/exp01_correctness/raw_output.json` |
| 传输行数代价模型与自动选型 | 必做 | `ddb_sharding/planner.py` | `evidence/exp01_correctness/`、`evidence/exp04_flip/` |
| 再分片 `N=3→4` 对照 `(N-1)/N` | 必做实验 | `experiments/exp02_reshard.py` | `evidence/exp02_reshard/chart_exp02_reshard.png` |
| 热点倾斜注入与加盐治理复测 | 破坏实验 | `experiments/exp03_hotspot.py` | `evidence/exp03_hotspot/chart_exp03_hotspot.png` |
| 广播 vs 重分区策略翻转临界点 | 必做实验 | `experiments/exp04_flip.py` | `evidence/exp04_flip/chart_exp04_strategy_flip.png` |
| 单分片强杀与已知失效边界 | 破坏实验 | `experiments/exp05_node_fail.py` | `evidence/exp05_node_fail/raw_output.json` |
| **一致哈希与虚拟节点（150 vnodes）** | **可选扩展 1** | `sharding.py` + `exp02` + `exp07` | `evidence/exp02_reshard/chart_exp02_reshard.png` |
| **全局二级索引（GSI）** | **可选扩展 2** | `shard_server.py` + `executor.py` + `exp06` | `evidence/exp06_gsi/chart_exp06_gsi.png` |
| **在线扩缩容（双写 + 原子切换 + GC）** | **可选扩展 3** | `cluster.py` + `resharder.py` + `exp07` | `evidence/exp07_online_scaling/chart_exp07_online_scaling.png` |

## 交付材料

[课程报告公开版](report/public/report.pdf) 保留摘要、正文、参考文献和附录 A 的原页码，使用 PDF 书签导航。封面、签名及个人信息留在课程提交稿中。[工具使用记录](AI_USAGE.md) 已单独归档。

[表 4-4](report/public/table-4-4.csv) 从课程报告的 Word 原表导出。请先核对原批次数据，复跑时指定新的输出目录。直接执行 python run.py --demo 会覆盖原批次的同名文件。两批结果分别见[原始索引](evidence/manifest.json)和[补测索引](evidence/recheck/manifest.json)。环境验证日志 clean-demo.json 中的临时目录已匿名化。

[图 2-3 补充时序图](report/public/scale-in.png) 展示缩容切换后、旧节点退出前终止协调器的过程。新路由能读取全部 128 个键，但旧节点仍有 31 份副本，详见[实验七补测](evidence/recheck/exp07_online_scaling/summary.txt)。

单人组模块与复现实验对应如下。

| 模块 | 对应实验 |
|---|---|
| 分片、查询、聚合与代价估计 | exp01、exp02、exp04 |
| 倾斜治理与故障处理 | exp03、exp05 |
| 二级索引与在线伸缩 | exp06、exp07 |


爱琴海界面中，点击「运行查询」执行当前 JOIN 配置；底部「参数与结果」可调整筛选和查看真实结果样本。轨迹为分片示意动画，在线状态、执行策略、传输量和 SQLite 判定由本地服务返回。

实验一在四个分片上对拍七组 SUM 边界用例，双方结果位于 raw_output.json 的 data.partial_aggregation.sum_edges。实验七在缩容切流后、旧节点下线前终止独立协调进程，记录目标值及残留副本，见 data.coordinator_loss_before_retirement。该项通过表示复现了失效边界；当前原型没有协调器自动接管。
