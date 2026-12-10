const exhibitEl = id => document.getElementById(id);
const exhibitText = (id, value) => { exhibitEl(id).textContent = value; };
let shardSignature = "";
let hasRunQuery = false;

function exhibitCluster(shards) {
  const signature = shards.map(s => s.shard_id + ":" + s.alive).join(",");
  if (signature === shardSignature) return;
  shardSignature = signature;
  setStarShards(shards);
  if (!hasRunQuery) {
    exhibitText("art-status", "在线分片 " + shards.filter(s => s.alive).length + " / " + shards.length);
  }
  const paths = shards.map((shard, i) => {
    const y = shards.length === 4 ? [88,120,152,184][i] : 30 + 196 * (i + 0.5) / shards.length;
    const arc = "M 74 " + y + " C 295 " + (y+26) + ", 595 " + (y-61) + ", 945 119";
    const color = ["#e6cfad","#b8ccea","#eca678","#c6abc9"][i % 4];
    const id = Number(shard.shard_id);
    const markers = [0.23,0.48,0.70].map(t => {
      const u = 1-t;
      const x = u**3*74 + 3*u*u*t*295 + 3*u*t*t*595 + t**3*945;
      const py = u**3*y + 3*u*u*t*(y+26) + 3*u*t*t*(y-61) + t**3*119;
      return '<circle cx="'+x+'" cy="'+py+'" r="1.3" fill="'+color+'"/>';
    }).join("");
    return '<g class="'+(shard.alive ? "live" : "offline")+'"><text x="33" y="'+(y+4)+'">'+String(id).padStart(2,"0")+'</text><circle cx="74" cy="'+y+'" r="2.1"/><path d="'+arc+'" stroke="'+color+'"/>'+markers+'<circle class="packet" r="2.7" fill="'+color+'"><animateMotion dur="'+(1.05+i*.11)+'s" path="'+arc+'" repeatCount="indefinite"/></circle></g>';
  });
  exhibitEl("flight").innerHTML = paths.join("")+'<circle class="receiver" cx="945" cy="119" r="3.8"/>';
}
function updateSqlPreview() {
  const same = exhibitEl("join-layout").value === "colocated";
  const status = exhibitEl("join-status").value;
  const amount = Number(exhibitEl("join-min-amount").value);
  const tier = Number(exhibitEl("join-min-tier").value);
  const filters = [];
  if (status !== "ALL") filters.push("o.status = '"+status+"'");
  if (amount > 0) filters.push("o.amount ≥ "+amount);
  if (tier > 1) filters.push("u.tier ≥ "+tier);
  const tables = same ? ["orders","users"] : ["orders_by_oid","users_by_range"];
  exhibitText("sql-equivalent","SELECT * FROM "+tables[0]+" o JOIN "+tables[1]+" u USING (user_id)"+(filters.length ? " WHERE "+filters.join(" AND ").replaceAll("≥",">=") : "")+";");
}
function exhibitStart(layout,strategy) {
  hasRunQuery = true;
  exhibitEl("join-layout").value = layout;
  exhibitEl("join-strategy").value = strategy;
  updateSqlPreview();
  exhibitEl("query").dataset.phase = "running";
  exhibitEl("run-query").disabled = true;
  exhibitText("art-title","执行查询");
  exhibitText("art-fr","Exécution");
  exhibitText("art-note","协调器正在执行跨分片查询。");
  exhibitText("art-caption","Exécution de la requête distribuée.");
  exhibitText("art-status","等待执行结果");
  exhibitText("art-oracle","SQLite · 待校验");
}
function exhibitStop() {
  exhibitEl("run-query").disabled = false;
}
function exhibitResult(res) {
  const strategies = {
    broadcast_right:["广播连接","Jointure par diffusion","右表广播至参与连接的分片。"],
    broadcast_left:["广播连接","Jointure par diffusion","左表广播至参与连接的分片。"],
    colocated:["本地化连接","Jointure locale","共置的数据在各分片本地连接。"],
    repartition:["重分区连接","Jointure par repartitionnement","两表按连接键重新分发。"]
  };
  const [title,fr,note] = strategies[res.plan.strategy] || [res.plan.strategy,"Jointure","查询执行完毕。"];
  exhibitText("art-title",title);
  exhibitText("art-fr",fr);
  exhibitText("art-note",note+" 跨分片传输 "+res.metrics.inter_shard_rows.toLocaleString()+" 行。");
  exhibitText("art-caption","Durée d’exécution · "+res.metrics.elapsed_ms+" ms");
  exhibitText("art-status","返回 "+res.metrics.result_rows_to_coord.toLocaleString()+" 行");
  exhibitText("art-oracle","SQLite · "+(res.sqlite_check.matched ? "PASS" : "结果有差异"));
  exhibitEl("query").dataset.phase = "done";
  signalStarReturn();
}
function exhibitFailure(title, detail) {
  exhibitEl("query").dataset.phase = "failed";
  exhibitText("art-title","查询中止");
  exhibitText("art-fr","Requête interrompue");
  exhibitText("art-status",title);
  exhibitText("art-oracle","SQLite · 未校验");
  exhibitText("art-note",detail);
  exhibitText("art-caption","");
  exhibitText("drawer-detail-out",detail);
}
exhibitEl("run-query").addEventListener("click", () => executeJoin(exhibitEl("join-layout").value, exhibitEl("join-strategy").value));
for (const id of ["join-layout","join-status","join-min-amount","join-min-tier"]) {
  exhibitEl(id).addEventListener("input",updateSqlPreview);
}
document.addEventListener("keydown", e => {
  if(e.key === "Escape") {
    const visible = [...document.querySelectorAll(".sat-inspector,.drawer,.modal")].filter(el=>!el.classList.contains("hidden"));
    const top = visible.at(-1);
    if (top?.matches(".drawer")) closeDrawer(top.id);
    else if (top?.matches(".sat-inspector")) exhibitEl("btn-close-insp").click();
  }
});
updateSqlPreview();
