/* Projection on the wall. The ambient rhythm is visual; query completion is
   signalled independently by the response from the coordinator. */
const starCanvas = document.getElementById("starlight");
const starContext = starCanvas.getContext("2d");
const motionPreference = matchMedia("(prefers-reduced-motion: reduce)");
let starShards = [];
let lastReturn = -10000;
let starFrame = 0;
let starVisible = true;
let lastPaint = -100;
let starWidth = 0;
let starHeight = 0;

// Crisp short exposures, projected directly in CSS pixels at device resolution.
const starMetals = [
  { mesh: "88,78,110", edge: "190,183,214", core: "244,242,251" },
  { mesh: "81,68,120", edge: "165,149,214", core: "234,228,255" },
  { mesh: "132,68,28", edge: "255,137,39", core: "255,222,172" },
  { mesh: "101,65,116", edge: "191,144,204", core: "251,226,251" }
];
const pointer = {x:-10000,y:-10000};
const sky = starCanvas.parentElement;
sky.addEventListener("pointermove",e=>{
  const bounds=sky.getBoundingClientRect();
  pointer.x=e.clientX-bounds.left;
  pointer.y=e.clientY-bounds.top;
});
sky.addEventListener("pointerleave",()=>{pointer.x=pointer.y=-10000;});

// A travelling fold changes the projected width of each translucent sheet.
function drawGrains(ctx,w,h,time,active,echo){
  const count=starShards.length;
  const drift=time*.58;
  const start=.072, width=.95;
  starShards.forEach((shard,lane)=>{
    if(!shard.alive)return;
    const metal=starMetals[lane%starMetals.length];
    const source=.12+.76*(lane+.5)/count;
    const phase=lane*1.54;
    function ordinate(t,u){
      const open=Math.max(0,(t-.47)/.53);
      const blend=open*open*(3-2*open);
      const wave=Math.sin(t*15-drift+phase);
      const centre=source*(1-.76*blend)+.50*.76*blend;
      const separation=Math.sin(t*8.4-drift*.66+phase);
      const bend=Math.sin(t*10.8-drift*.72+phase+u*.82);
      return h*(centre + (.012+.015*t)*wave*Math.min(1,8*t)
        + blend*(.21*separation + .17*u*bend + .039*u*u));
    }
    function trace(startT,endT,u,reverse=false){
      const samples=64;
      for(let j=0;j<=samples;j++){
        const t=startT+(endT-startT)*(reverse?1-j/samples:j/samples);
        const x=(start+width*t)*w+u*Math.max(0,t-.48)*w*.024;
        ctx.lineTo(x,ordinate(t,u));
      }
    }
    const bands=24;
    for(let i=0;i<bands;i++){
      const u=2*i/bands-1;
      ctx.beginPath();trace(.47,1,u);trace(.47,1,u+2/bands,true);
      ctx.closePath();
      ctx.fillStyle=`rgba(${metal.mesh},${.035 + .095 * u**4})`;ctx.fill();
      ctx.beginPath();trace(.47,1,u);
      ctx.lineWidth=.42;
      ctx.strokeStyle=`rgba(${metal.edge},${.075 + .12 * u**4})`;
      ctx.stroke();
    }
    // A continuous rim on the fold is luminous even when motion is paused.
    const rim=ctx.createLinearGradient(w*.48,0,w,0);
    // A fixed grazing light catches one short section of each moving edge.
    const glint = [.31,.49,.69,.78][lane%4];
    rim.addColorStop(0,`rgba(${metal.mesh},0)`);
    rim.addColorStop(glint-.19,`rgba(${metal.edge},.34)`);
    rim.addColorStop(glint-.045,`rgba(${metal.edge},.94)`);
    rim.addColorStop(glint,`rgb(${metal.core})`);
    rim.addColorStop(glint+.05,`rgba(${metal.edge},.9)`);
    rim.addColorStop(glint+.16,`rgba(${metal.edge},.4)`);
    rim.addColorStop(1,`rgba(${metal.edge},.25)`);
    ctx.beginPath();trace(.47,1,.96);
    ctx.save();
    ctx.globalCompositeOperation="lighter";
    ctx.strokeStyle=rim;
    ctx.lineWidth=2.6;ctx.globalAlpha=.09;ctx.stroke();
    ctx.lineWidth=.8;ctx.globalAlpha=1;ctx.stroke();
    const reflection=ctx.createLinearGradient(w*.48,0,w,0);
    reflection.addColorStop(glint-.08,`rgba(${metal.edge},0)`);
    reflection.addColorStop(glint,`rgb(${metal.core})`);
    reflection.addColorStop(glint+.08,`rgba(${metal.edge},0)`);
    ctx.strokeStyle=reflection;
    ctx.shadowColor=`rgb(${metal.edge})`;ctx.shadowBlur=3;
    ctx.lineWidth=1.15;ctx.stroke();
    ctx.restore();
    ctx.beginPath();trace(0,1,0);
    ctx.lineWidth=.42;ctx.strokeStyle=`rgba(${metal.edge},.33)`;ctx.stroke();
    const grains=Math.min(210,Math.max(80,Math.round(w/6)));
    for(let j=0;j<grains;j++){
      const seed=Math.abs(Math.sin(j*145.7+phase)*1753.3)%1;
      const t=(j/grains+time*.022)%1;
      let x=(start+width*t)*w,y=ordinate(t,0);
      const dx=x-pointer.x,dy=y-pointer.y,distance=Math.hypot(dx,dy);
      if(distance>0 && distance<65 && !motionPreference.matches){
        const push=(1-distance/65)**2*7;
        x+=dx/distance*push;y+=dy/distance*push;
      }
      const edge=Math.min(1,t*38,(1-t)*32);
      const bright=seed>.84;
      ctx.fillStyle=`rgba(${bright?metal.core:metal.edge},${edge*(.4+.6*seed)})`;
      // Narrow exposures follow the tangent of the strand.
      const tangent=Math.atan2(ordinate(t+.001,0)-ordinate(t-.001,0),.002*width*w);
      ctx.save();
      ctx.translate(x,y);ctx.rotate(tangent);
      const length=.66+seed**5*2.55;
      const radius=.32+seed**3*.36;
      ctx.beginPath();ctx.moveTo(-length,0);
      ctx.lineTo(.12*length,-radius);ctx.lineTo(length,0);
      ctx.lineTo(.12*length,radius);ctx.closePath();ctx.fill();
      ctx.restore();
    }
  });
}
function setStarShards(shards) {
  starShards = shards.map(shard => ({ id: shard.shard_id, alive: shard.alive }));
  scheduleStars();
}
function signalStarReturn() {
  lastReturn = performance.now();
  scheduleStars();
}
function scheduleStars() {
  if (!starFrame && starVisible && !document.hidden) starFrame = requestAnimationFrame(paintStars);
}
function resizeStars() {
  const box = starCanvas.getBoundingClientRect();
  const ratio = Math.min(devicePixelRatio || 1, 3);
  starWidth = box.width;
  starHeight = box.height;
  starCanvas.width = Math.round(box.width * ratio);
  starCanvas.height = Math.round(box.height * ratio);
  starContext.setTransform(ratio, 0, 0, ratio, 0, 0);
  scheduleStars();
}
function paintStars(now) {
  starFrame = 0;
  if (!starVisible || document.hidden) return;
  if (now - lastPaint < 15 && !motionPreference.matches) { scheduleStars(); return; }
  lastPaint = now;
  const ctx = starContext, w = starWidth, h = starHeight;
  ctx.clearRect(0,0,w,h);
  const time = motionPreference.matches ? 0 : now / 1000;
  const active = document.getElementById("query").dataset.phase === "running";
  const echo = motionPreference.matches ? 0 : Math.max(0,1-(now-lastReturn)/1700);
  drawGrains(ctx,w,h,time,active,echo);
  if(!motionPreference.matches)scheduleStars();
}
new ResizeObserver(resizeStars).observe(starCanvas);
new IntersectionObserver(entries => {
  starVisible=entries[0].isIntersecting;
  scheduleStars();
}).observe(starCanvas);
document.addEventListener("visibilitychange",scheduleStars);
motionPreference.addEventListener("change",scheduleStars);
