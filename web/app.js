const STRATEGY_CN = {
  colocated: "本地化连接 (Co-located)",
  broadcast_right: "广播右表 (Broadcast)",
  broadcast_left: "广播左表 (Broadcast)",
  repartition: "双表重分区 (Repartition)",
};

const stage = {
  startMs: Date.now(),
  cluster: null,
  experiments: null,
  selectedShard: null,
  logs: [],
};

// ---------------- 工具函数 ----------------
function formatMET() {
  const sec = Math.floor((Date.now() - stage.startMs) / 1000);
  const h = String(Math.floor(sec / 3600)).padStart(2, "0");
  const m = String(Math.floor((sec % 3600) / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `T+${h}:${m}:${s}`;
}

setInterval(() => {
  const el = document.getElementById("met-clock");
  if (el) el.textContent = formatMET();
}, 1000);

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  try {
    const resp = await fetch(url, opts);
    return await resp.json();
  } catch {
    return { ok: false, error_type: "连接中断", error: "未能读取本地服务的响应，请稍后重试。" };
  }
}

function addLog(text, cls = "") {
  stage.logs.unshift({ ts: formatMET(), text, cls });
  if (stage.logs.length > 20) stage.logs.pop();
  document.getElementById("mini-log").innerHTML = stage.logs
    .map((l) => `<div class="log-item ${l.cls}"><span class="ts">${l.ts}</span>${esc(l.text)}</div>`)
    .join("");
}

function setTelemetryCard(tag, oracleText, oracleOk, headline, desc, metrics = []) {
  document.getElementById("card-mode-tag").textContent = tag;
  const badge = document.getElementById("card-oracle-badge");
  badge.textContent = oracleText;
  badge.className = oracleOk ? "mono" : "mono err";
  document.getElementById("card-headline").textContent = headline;
  document.getElementById("card-desc").textContent = desc;
  document.getElementById("card-metrics").innerHTML = metrics
    .map(([k, v]) => `<div class="m-cell"><div class="ml">${esc(k)}</div><div class="mv">${esc(v)}</div></div>`)
    .join("");
}

function renderTable(rows) {
  if (!rows || !rows.length) return `<div class="muted">无匹配记录</div>`;
  const cols = Object.keys(rows[0]);
  const thead = cols.map((c) => `<th>${esc(c)}</th>`).join("");
  const tbody = rows
    .map((r) => `<tr>${cols.map((c) => `<td class="mono">${r[c] === null ? '<i class="sql-null">NULL</i>' : esc(r[c])}</td>`).join("")}</tr>`)
    .join("");
  return `<div class="table-wrap"><table><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
}

function renderNodes() {
  const shards = stage.cluster.shards;
  const total = s => (s.tables?.orders || 0) + (s.tables?.users || 0);
  const max = Math.max(1, ...shards.map(total));
  document.getElementById("nodes").innerHTML = shards.map(s => {
    const orders = s.tables?.orders || 0;
    const users = s.tables?.users || 0;
    return `<button class="node" data-shard="${s.shard_id}"><span class="node-id">分片 ${String(s.shard_id).padStart(2,"0")}</span>
      <span class="track"><i style="width:${100*orders/max}%"></i><b style="width:${100*users/max}%"></b></span>
      <span class="count">${s.alive ? total(s).toLocaleString()+" 行" : "离线"}</span><span aria-hidden="true">›</span></button>`;
  }).join("");
}

document.getElementById("nodes").addEventListener("click", event => {
  const button = event.target.closest("[data-shard]");
  if (button) {
    stage.selectedShard = Number(button.dataset.shard);
    renderSatInspector();
  }
});
function renderSatInspector() {
  const panel = document.getElementById("sat-inspector");
  if (stage.selectedShard === null || !stage.cluster) {
    panel.classList.add("hidden");
    return;
  }
  const s = stage.cluster.shards.find((x) => x.shard_id === stage.selectedShard);
  if (!s) {
    panel.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  document.getElementById("insp-id").textContent = `分片 ${String(s.shard_id).padStart(2,"0")} · 进程详情`;
  const stEl = document.getElementById("insp-state");
  stEl.textContent = s.alive ? "进程在线" : "进程已终止 · 离线";
  stEl.className = `insp-state ${s.alive ? "" : "dead"}`;

  const t = s.tables || {};
  document.getElementById("insp-rows").innerHTML = `
    <div class="insp-row"><span>监听端点</span><strong>127.0.0.1:${s.port}</strong></div>
    <div class="insp-row"><span>操作系统 PID</span><strong>${s.pid ?? "-"}</strong></div>
    <div class="insp-row"><span>KV 持有键数</span><strong>${s.kv_keys}</strong></div>
    <div class="insp-row"><span>订单表 (orders)</span><strong>${t.orders ?? 0} 行</strong></div>
    <div class="insp-row"><span>用户表 (users)</span><strong>${t.users ?? 0} 行</strong></div>
    <div class="insp-row"><span>累计 RPC 请求</span><strong>${s.request_count} 次</strong></div>
  `;
  document.getElementById("insp-actions").innerHTML = s.alive
    ? `<button class="dock-btn danger" style="width:100%" onclick="killShard(${s.shard_id})">终止分片进程</button>`
    : `<button class="dock-btn ok" style="width:100%" onclick="restartShard(${s.shard_id})">重启分片并恢复数据</button>`;
}

document.getElementById("btn-close-insp").addEventListener("click", () => {
  stage.selectedShard = null;
  document.getElementById("sat-inspector").classList.add("hidden");
});

// ---------------- 数据刷新与集群控制 ----------------
function updateTopStats() {
  const st = stage.cluster;
  if (!st) return;
  renderNodes();
  exhibitCluster(st.shards);
  const alive = st.shards.filter((s) => s.alive).length;
  const rpcs = st.shards.reduce((a, s) => a + (s.request_count || 0), 0);
  document.getElementById("stat-shards").textContent = `${alive} / ${st.num_shards}`;
  document.getElementById("stat-epoch").textContent = `v${st.epoch}`;
  document.getElementById("stat-rpcs").textContent = rpcs.toLocaleString();
  if (stage.experiments) {
    const pass = stage.experiments.experiments.filter((e) => e.passed === true).length;
    document.getElementById("stat-qa").textContent = `${pass} / ${stage.experiments.experiments.length} PASS`;
  }
  renderSatInspector();
}

async function refreshCluster() {
  const data = await api("/api/cluster/status");
  if (data.ok) {
    stage.cluster = data;
    updateTopStats();
  }
}

window.killShard = async (sid) => {
  const res = await api("/api/cluster/kill", "POST", { shard_id: sid });
  if (!res.ok) { setTelemetryCard("集群操作", "未完成", false, "操作未完成", res.error); addLog(res.error, "err"); return; }
  if (res.status) {
    stage.cluster = res.status;
    updateTopStats();
  }

  setTelemetryCard(
    "故障注入 · 链路失联",
    "Fail-Fast 激活",
    false,
    `分片 Shard-0${sid} 进程已终止`,
    "现在点击底部任意跨分片 JOIN 或两阶段聚合按钮，观察系统如何拒绝返回残缺结果并立即上报失联节点。",
    [["受影响分片", `Shard-0${sid}`], ["在线分片", `${stage.cluster.shards.filter((x) => x.alive).length}/${stage.cluster.num_shards}`]]
  );
  addLog(`已终止 Shard-0${sid} 进程`, "err");
};

window.restartShard = async (sid) => {
  const res = await api("/api/cluster/restart", "POST", { shard_id: sid });
  if (!res.ok) { setTelemetryCard("集群操作", "未完成", false, "操作未完成", res.error); addLog(res.error, "err"); return; }
  if (res.status) {
    stage.cluster = res.status;
    updateTopStats();
  }


  setTelemetryCard(
    "链路恢复 · 节点在线",
    "数据已重同步",
    true,
    `分片 Shard-0${sid} 已重启`,
    "分区表数据与全局二级索引（GSI）均已重新装载，跨分片查询与聚合恢复正常。",
    [["恢复节点", `Shard-0${sid}`], ["在线分片", `${stage.cluster.shards.filter((x) => x.alive).length}/${stage.cluster.num_shards}`]]
  );
  addLog(`Shard-0${sid} 重启并同步完成`);
};

document.getElementById("btn-reset-cluster").addEventListener("click", async () => {
  const res = await api("/api/cluster/reset", "POST", {});


  if (!res.ok) { setTelemetryCard("集群操作", "未完成", false, "操作未完成", res.error); addLog(res.error, "err"); return; }
  if (res.status) {
    stage.cluster = res.status;
    updateTopStats();
  }
  setTelemetryCard("集群重置", "4/4 正常", true, "集群已恢复 4 分片初始健康态", "全部表分区、KV 键空间与全局二级索引均已重置完毕。", [["在线分片", "4 / 4"], ["路由纪元", "v1"]]);
  addLog("重置集群至 4 分片初始态");
});

// ---------------- 底部指令坞一键场景动作 ----------------
async function executeJoin(layout, strategy) {
  if (document.getElementById("run-query").disabled) return;
  exhibitStart(layout, strategy);
  document.getElementById("drawer-detail-out").textContent = "查询执行中…";
  try {
    await runJoinRequest(layout, strategy);
  } catch (error) {
    exhibitFailure("查询连接异常", error.message);
    setTelemetryCard("执行失败", "未校验", false, "查询连接异常", error.message);
    addLog(error.message, "err");
  } finally {
    exhibitStop();
  }
}

async function runJoinRequest(layout, strategy) {
  const status = document.getElementById("join-status").value;
  const minAmt = Number(document.getElementById("join-min-amount").value || 0);
  const minTier = Number(document.getElementById("join-min-tier").value || 3);

  const res = await api("/api/query/join", "POST", {
    layout,
    strategy,
    order_status: status,
    min_amount: minAmt,
    min_tier: minTier,
  });

  if (!res.ok) {
    exhibitFailure(res.error_type || "查询中止", res.error);

    setTelemetryCard(
      "FAIL-FAST 保护触发",
      res.error_type || "ERROR",
      false,
      "跨分片 JOIN 已安全中止",
      `${res.error}。系统拒绝输出缺失分片的伪连接结果；请点击离线分片将其重启恢复。`,
      [["异常类型", res.error_type || "Unavailable"], ["离线分片", `Shard-0${res.shard_id ?? "?"}`]]
    );
    addLog(`JOIN 中止：Shard-0${res.shard_id ?? "?"} 不可达`, "err");
    return;
  }

  exhibitResult(res);
  const p = res.plan;
  const m = res.metrics;
  const ok = res.sqlite_check.matched;



  setTelemetryCard(
    `跨分片 JOIN · ${p.strategy}`,
    ok ? "SQLite 校验一致" : "对拍异常",
    ok,
    STRATEGY_CN[p.strategy] || p.strategy,
    p.reason,
    [
      ["实测跨分片传输", `${m.inter_shard_rows} 行`],
      ["端到端耗时", `${m.elapsed_ms} ms`],
      ["理论翻转点 |S|*", `${p.theoretical_flip_small_rows.toFixed(1)} 行`],
      ["连接输出行数", `${m.result_rows_to_coord} 行`],
    ]
  );

  const plans = Object.entries(p.candidate_costs).sort((a, b) => a[1] - b[1])
    .map(([key, estimate]) => ({
      "候选策略": STRATEGY_CN[key] || key,
      "预估传输（行）": estimate.toFixed(1),
      "本次实测（行）": key === p.strategy ? m.inter_shard_rows : "未执行"
    }));
  document.getElementById("drawer-detail-out").innerHTML = `
    <p>过滤后订单 ${p.left_rows} 行，用户 ${p.right_rows} 行，分片数 ${p.num_shards}。</p>
    ${renderTable(plans)}
    <p>返回 ${m.result_rows_to_coord} 行 · 跨分片 ${m.inter_shard_bytes} B · ${m.elapsed_ms} ms · SQLite ${ok ? "PASS" : "FAIL"}</p>
    ${renderTable(res.sample_rows)}`;

  addLog(`JOIN(${p.strategy}) ${m.inter_shard_rows}行 · ${m.elapsed_ms}ms · SQLite ${ok ? "PASS" : "FAIL"}`);
  refreshCluster();
}

async function executeAgg(params = { status: "PAID", min_amount: 100, group_by: "region" }) {
  const out = document.getElementById("drawer-detail-out");
  out.textContent = "正在汇总分片结果…";
  const res = await api("/api/query/aggregate", "POST", params);
  if (!res.ok) {
    out.textContent = res.error;
    setTelemetryCard("FAIL-FAST 保护", res.error_type, false, "分布式聚合已安全中止", res.error, [["状态", "拒绝残缺汇总"]]);
    addLog(`聚合中止：${res.error_type}`, "err");
    return;
  }

  const ps = res.pushdown_stats;
  setTelemetryCard(
    "两阶段部分聚合",
    res.sqlite_check.matched ? "SQLite 校验一致" : "差异",
    res.sqlite_check.matched,
    `${ps.scanned_rows.toLocaleString()} 行汇总为 ${ps.partial_groups_to_coord} 条状态`,
    "分片端完成谓词下推与局部 SUM/COUNT/MIN/MAX/AVG(sum,count) 汇总，协调器零全表扫描归并最终结果。",
    [
      ["分片扫描", `${ps.scanned_rows} 行`],
      ["下推过滤", `${ps.filtered_rows} 行`],
      ["回传状态", `${ps.partial_groups_to_coord} 条`],
      ["总耗时", `${res.metrics.elapsed_ms} ms`],
    ]
  );
  out.innerHTML = `<p>扫描 ${ps.scanned_rows} 行 → 过滤后 ${ps.filtered_rows} 行 → 回传 ${ps.partial_groups_to_coord} 条状态 · SQLite ${res.sqlite_check.matched ? "PASS" : "FAIL"}</p>${renderTable(res.rows)}`;
  addLog(`部分聚合 ${ps.scanned_rows}→${ps.partial_groups_to_coord}状态 · ${res.metrics.elapsed_ms}ms`);
  refreshCluster();
}

document.getElementById("aggregate-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  await runFromButton(button, () => executeAgg({
    status: document.getElementById("agg-status").value,
    min_amount: Number(document.getElementById("agg-min-amount").value),
    group_by: document.getElementById("agg-group").value || null
  }));
  document.getElementById("drawer-detail-out").scrollIntoView({ block: "nearest" });
});

async function executeGSI() {
  const uid = Number(document.getElementById("gsi-user-id").value || 42);
  const res = await api("/api/query/gsi", "POST", { user_id: uid, status: "PAID" });
  if (!res.ok) {

    document.getElementById("drawer-detail-out").textContent = res.error;
    setTelemetryCard("GSI 检索失败", res.error_type, false, "索引查询安全中止", res.error, [["说明", "拒绝返回伪空结果"]]);
    addLog(`GSI 检索中止`, "err");
    return;
  }

  setTelemetryCard(
    `全局二级索引 · user_id=${uid}`,
    res.gsi.sqlite_matched ? "SQLite 一致" : "差异",
    res.gsi.sqlite_matched,
    `扫描量减少 ${res.scan_reduction_pct}%`,
    `先命中索引分片 Shard-0${res.gsi.index_shard} 取出倒排指针，再仅向数据分片 [${res.gsi.data_shards_touched.join(", ")}] 定向回表。`,
    [
      ["无 GSI 扫描", `${res.full_scan.scanned_rows} 行`],
      ["GSI 回表扫描", `${res.gsi.scanned_rows} 行`],
      ["索引所在分片", `Shard-0${res.gsi.index_shard}`],
      ["回表耗时", `${res.gsi.elapsed_ms} ms`],
    ]
  );
  document.getElementById("drawer-detail-out").innerHTML = renderTable(res.rows);
  addLog(`GSI(u=${uid}) 扫描 ${res.full_scan.scanned_rows}→${res.gsi.scanned_rows}行 (-${res.scan_reduction_pct}%)`);
  refreshCluster();
}

async function executeHotspot(salting) {
  setTelemetryCard(
    salting ? "治理压测中..." : "热点注入中...",
    "160 次写入",
    true,
    salting ? "正在按盐值分散写入…" : "正在向同一键集中写入…",
    "12 并发线程实时压测本机多进程分片集群，稍候返回倾斜比与 P99 延迟。",
    []
  );
  const res = await api("/api/hotspot/run", "POST", { enable_salting: salting, total_requests: 160, hot_ratio: 0.8 });
  if (!res.ok) {
    setTelemetryCard("压测受阻", "节点未就绪", false, "热点压测中止", res.error, []);
    return;
  }

  setTelemetryCard(
    salting ? "热点治理 · Key Salting" : "热点实验 · 80% 写入同一键",
    `倾斜 ${res.skew_ratio}x`,
    salting,
    salting ? "加盐写入已完成" : `Shard-0${res.hot_shard_id} 承受 ${res.max_shard_share_pct}% 的写入`,
    salting
      ? "按盐值拆分热点键后，用最大分片占比、P99 延迟与吞吐量比较两次写入。"
      : "同一键的写入集中在同一个分片。可运行加盐分流，与本次负载作比较。",
    [
      ["负载倾斜比", `${res.skew_ratio}x`],
      ["最忙分片占比", `${res.max_shard_share_pct}%`],
      ["P99 延迟", `${res.p99_ms} ms`],
      ["吞吐量", `${res.throughput_ops_sec} ops/s`],
    ]
  );
  addLog(`${salting ? "加盐分流" : "热点洪峰"}：倾斜${res.skew_ratio}x · P99=${res.p99_ms}ms`, salting ? "" : "warn");
  refreshCluster();
}

async function executeScale(endpoint, verb) {
  setTelemetryCard("在线分片伸缩", "双写迁移中", true, `正在执行${verb}...`, "动态启停分片进程 → 开启双写屏障 → 单调版本回填 → 原子切流与在途读排空 → 旧键 GC。", []);
  const res = await api(endpoint, "POST", {});
  if (!res.ok) {
    setTelemetryCard("分片伸缩中止", "校验未通过", false, `${verb}失败`, res.error, []);
    addLog(`${verb}失败：${res.error}`, "err");
    return;
  }
  const r = res.result;
  stage.cluster = res.status;
  updateTopStats();

  setTelemetryCard(
    `在线${verb} · ${r.transition}`,
    `Epoch → v${r.new_epoch}`,
    true,
    `${verb}零中断完成 (${r.transition})`,
    `一致性哈希仅迁移动态增量键，原子切流停顿仅 ${r.cutover_pause_ms} ms，且已完成旧键 GC 零冗余清理。`,
    [
      ["后台回填键数", `${r.backfill_migrated_keys} 键`],
      ["原子切流停顿", `${r.cutover_pause_ms} ms`],
      ["GC 清理旧键", `${r.gc_removed_stale_keys} 键`],
      ["新分片数", `${res.status.num_shards} 个`],
    ]
  );
  addLog(`在线${verb} ${r.transition} · 回填${r.backfill_migrated_keys}键 · 停顿${r.cutover_pause_ms}ms`);
}

async function runFromButton(button, action) {
  button.disabled = true;
  button.setAttribute("aria-busy","true");
  try { await action(); }
  finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
  }
}

const experimentsByAction = {
  "join-colocated": () => executeJoin("colocated","colocated"),
  "join-broadcast": () => executeJoin("non_colocated","broadcast"),
  "join-repartition": () => executeJoin("non_colocated","repartition"),
  "join-auto": () => executeJoin("non_colocated","auto"),
  agg: executeAgg, gsi: executeGSI,
  "hotspot-raw": () => executeHotspot(false), "hotspot-salt": () => executeHotspot(true),
  "scale-out": () => executeScale("/api/cluster/scale_out","扩容"),
  "scale-in": () => executeScale("/api/cluster/scale_in","缩容")
};
for (const button of document.querySelectorAll("[data-action]")) {
  button.addEventListener("click", () => runFromButton(button,experimentsByAction[button.dataset.action]));
}

// ---------------- 抽屉控制与实验证据加载 ----------------
let drawerTrigger;
function openDrawer(id) {
  drawerTrigger = document.activeElement;
  document.querySelectorAll(".drawer").forEach((d) => d.classList.add("hidden"));
  const drawer = document.getElementById(id);
  drawer.classList.remove("hidden");
  drawer.querySelector("[data-close]").focus();
}
function closeDrawer(id) {
  document.getElementById(id).classList.add("hidden");
  drawerTrigger?.focus();
}

document.getElementById("btn-open-sql").addEventListener("click", () => openDrawer("drawer-sql"));
document.getElementById("result-workbench").addEventListener("click", () => openDrawer("drawer-sql"));
for (const id of ["btn-open-exp", "cluster-archive"]) document.getElementById(id).addEventListener("click", () => {
  openDrawer("drawer-exp");
  if (!archiveBusy) refreshExperiments();
});

document.querySelectorAll("[data-close]").forEach((btn) => {
  btn.addEventListener("click", () => closeDrawer(btn.dataset.close));
});

document.getElementById("btn-drawer-join").addEventListener("click", event => {
  if (!document.getElementById("join-min-amount").reportValidity()) return;
  runFromButton(event.currentTarget, () => executeJoin(document.getElementById("join-layout").value, document.getElementById("join-strategy").value));
});

document.getElementById("btn-drawer-gsi").addEventListener("click", event => {
  if (document.getElementById("gsi-user-id").reportValidity()) runFromButton(event.currentTarget, executeGSI);
});

document.getElementById("btn-drawer-route").addEventListener("click", async () => {
  const key = document.getElementById("router-key").value || "user_1001";
  const n = stage.cluster ? stage.cluster.num_shards : 4;
  const res = await api("/api/router/inspect", "POST", { key, num_shards: n, virtual_nodes: 150 });
  if (!res.ok) { document.getElementById("drawer-detail-out").textContent = res.error; return; }
  const deg = res.ring_visualization.key_angle;

  document.getElementById("drawer-detail-out").innerHTML = renderTable([
    {"路由方式":"取模哈希","键":key,"分片":res.routes.hash},
    {"路由方式":"范围分片","键":key,"分片":res.routes.range},
    {"路由方式":"一致性哈希","键":key,"分片":res.routes.consistent_hash}
  ]);
  setTelemetryCard(
    "分片路由定位",
    `环角度 ${deg}°`,
    true,
    `键「${key}」锁定至 Shard-0${res.routes.consistent_hash}`,
    `取模哈希 → Shard-0${res.routes.hash}；范围分片 → Shard-0${res.routes.range}；一致性哈希 → Shard-0${res.routes.consistent_hash}。`,
    [
      [`哈希扩容 ${res.migration_n_to_n_plus_1.transition}`, `${res.migration_n_to_n_plus_1.hash_pct}%`],
      [`一致哈希扩容`, `${res.migration_n_to_n_plus_1.consistent_hash_pct}%`],
    ]
  );
  addLog(`路由定位 key=${key} → Shard-0${res.routes.consistent_hash} (${deg}°)`);
});

const archiveLabels = {
  exp01_correctness: ["查询正确性", "比较三种连接策略的传输量与耗时，并用 SQLite 核验分布式结果。", "三种连接策略的传输行数与端到端耗时"],
  exp02_reshard: ["扩容时的键迁移", "从三个分片增至四个，比较取模、范围与一致性哈希的迁移比例。", "分片数变化时的实测与理论迁移比例"],
  exp03_hotspot: ["热点写入与分流", "将写入集中到一个键，再观察加盐前后各分片的负载和尾延迟。", "热点写入在加盐前后的分布"],
  exp04_flip: ["连接策略的切换点", "固定大表规模，逐步扩大另一张表，比较广播与重分区的传输代价。", "两种策略的代价曲线与切换点"],
  exp05_node_fail: ["分片故障与恢复", "终止一个分片进程，检查查询是否报告缺失分片，并核验恢复后的结果。", ""],
  exp06_gsi: ["全局二级索引", "按非分片键检索，比较全表扫描与索引回表所读取的行数。", "两种检索路径的扫描量与耗时"],
  exp07_online_scaling: ["在线扩容与缩容", "在并发写入期间增减分片，记录回填、切流和旧键清理。", "在线迁移过程中的实测指标"]
};
const fileLabels = { "command.txt": "复现实验命令", "raw_output.json": "原始数据 · JSON", "summary.txt": "实验摘要 · TXT" };
const modal = document.getElementById("img-modal");
let plateTrigger = null;
function closePlate() {
  modal.classList.add("hidden");
  const target = plateTrigger?.isConnected ? plateTrigger :
    [...document.querySelectorAll(".plate-image")].find(button => button.querySelector("img").alt === document.getElementById("img-modal-src").alt);
  target?.focus();
}
modal.addEventListener("click", closePlate);
modal.addEventListener("keydown", event => {
  if (event.key === "Escape") { event.stopPropagation(); closePlate(); }
  if (event.key === "Tab") event.preventDefault();
});
document.getElementById("exp-list").addEventListener("click", event => {
  const rerun = event.target.closest("[data-rerun]");
  if (rerun) { runSingleExp(rerun.dataset.rerun, rerun); return; }
  const plate = event.target.closest(".plate-image");
  if (!plate) return;
  plateTrigger = plate;
  const img = plate.querySelector("img");
  const full = document.getElementById("img-modal-src");
  full.src = img.src;
  full.alt = img.alt;
  modal.classList.remove("hidden");
  modal.querySelector("button").focus();
});

function renderExperiments(data) {
  stage.experiments = data;
  updateTopStats();
  const pass = data.experiments.filter(e => e.passed === true).length;
  const archived = data.generated_at ? new Date(data.generated_at).toLocaleString("zh-CN", {hour12:false}) : "待归档";
  document.getElementById("exp-meta-line").textContent = `${pass} / ${data.experiments.length} 通过 · 最近归档 ${archived}`;
  const list = document.getElementById("exp-list");
  const expanded = new Set([...list.querySelectorAll("details[open]")].map(el => el.dataset.record));
  list.innerHTML = data.experiments.map(e => {
    const [title,purpose,caption] = archiveLabels[e.exp_id] || [e.title, "", e.title];
    const plates = (e.charts || []).map(src => `
      <figure class="archive-plate">
        <button class="plate-image" aria-label="放大图版 · ${esc(title)}"><img class="exp-chart" src="${encodeURI(src)}?v=${encodeURIComponent(data.generated_at || "")}" alt="${esc(caption)}"></button>
        <figcaption>${esc(caption)} · 选择图版可放大</figcaption>
      </figure>`).join("");
    const links = (e.files || []).map(rel => {
      const name = rel.split("/").pop();
      return `<a href="/evidence/${encodeURI(rel)}" target="_blank" rel="noopener">${esc(fileLabels[name] || (name.endsWith(".png") ? "原始图版 · PNG" : name))}</a>`;
    }).join("");
    const status = e.passed === true ? "PASS" : e.passed === false ? "FAIL" : "待归档";
    return `<article class="exp-card"><header class="exp-card-head"><div>
      <span class="exp-id">${esc(e.exp_id)}</span><h4>${esc(title)}</h4><p class="exp-purpose">${esc(purpose)}</p></div>
      <div class="exp-actions"><span class="${e.passed ? "tag-ok" : "tag-err"}">${status}</span>
      <button data-rerun="${esc(e.exp_id)}">重跑</button></div></header>
      <div class="exp-card-body">${plates}<details class="exp-record" data-record="${esc(e.exp_id)}" ${expanded.has(e.exp_id) || !plates ? "open" : ""}>
      <summary>查看实验记录</summary><pre>${esc(e.summary || "尚无归档记录。")}</pre></details>
      <div class="file-links">${links}</div></div></article>`;
  }).join("");
}

async function refreshExperiments() {
  const data = await api("/api/experiments");
  if (!data.ok) {
    document.getElementById("exp-meta-line").textContent = data.error;
    return;
  }
  if (!stage.experiments || stage.experiments.generated_at !== data.generated_at) renderExperiments(data);
}

let archiveBusy = false;
async function runSingleExp(expId, btn) {
  if (archiveBusy) return;
  archiveBusy = true;
  const label = btn.textContent;
  const controls = () => document.querySelectorAll("#btn-run-all-exps, [data-rerun]");
  for (const control of controls()) control.disabled = true;
  btn.textContent = "运行中…";
  try {
    const data = await api("/api/experiments/run", "POST", { exp_id: expId });
    if (data.ok) renderExperiments(data);
    else document.getElementById("exp-meta-line").textContent = data.error || "复现未完成，请重试。";
  } finally {
    archiveBusy = false;
    btn.textContent = label;
    for (const control of controls()) control.disabled = false;
  }
}

document.getElementById("btn-run-all-exps").addEventListener("click", event => runSingleExp("all", event.currentTarget));

// ---------------- 启动 ----------------
addLog("正在连接本地集群");
refreshCluster();
refreshExperiments();

