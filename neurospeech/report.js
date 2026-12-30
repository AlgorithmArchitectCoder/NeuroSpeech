"use strict";
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const {models, words, channels} = DB;
const primary = models.eeg;
const pct = x => Number((x * 100).toFixed(2)) + "%";
const pad = n => String(n).padStart(2, "0");
const angles = [-90, 90, 0, 180];
const english = ["Up", "Down", "Right", "Left"];
const arrow = i => '<svg aria-hidden="true" style="transform:rotate(' + angles[i] + 'deg)"><use href="#arrow"/></svg>';
const bytes = Uint8Array.from(atob(DB.traces), ch => ch.charCodeAt(0));
const signals = new DataView(bytes.buffer);

let source = "eeg", indices = [], pos = 0, pair = null;
let time = 0, playing = false, started = 0, raf = 0;
let geometry, tab = "trials", analysis = "eeg";
const graph = $("wave"), ctx = graph.getContext("2d");
const layer = document.createElement("canvas");
const lineContext = layer.getContext("2d");
let pointer = null;
function activate(name) {
  pause();
  tab = name;
  for (const b of all("[data-tab]")) {
    const active = b.dataset.tab === tab;
    $(b.dataset.tab).hidden = !active;
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  if (tab === "trials") showTrial();
  if (tab === "results") showResults();
}
for (const b of all("[data-tab],[data-goto]")) b.onclick = () => {
  if (b.dataset.goto) analysis = "eeg";
  activate(b.dataset.tab || b.dataset.goto);
  if (b.dataset.goto) window.scrollTo(0,0);
};
$("acc").innerHTML = pct(primary.balanced_accuracy).slice(0,-1) + "<span>%</span>";
$("count").innerHTML = primary.correct + "<span> / " + primary.total + "</span>";
$("pv").textContent = primary.p.toFixed(3);
for (const s of new Set(primary.session)) $("session").add(new Option("Session " + pad(s), s));
words.forEach((w, i) => $("word").add(new Option(w, i)));
$("words").innerHTML = words.map((w,i) => '<div>' + arrow(i) + '<span>' + w + '<small>' + english[i] + '</small></span></div>').join("");

function filter(resetPair=true) {
  if (resetPair) pair = null;
  const r = models[source], s = $("session").value, w = $("word").value, outcome = $("status").value;
  indices = r.actual.map((v,i) => i).filter(i =>
    (!s || r.session[i] === +s) && (!w || r.actual[i] === +w) &&
    (!outcome || (r.actual[i] === r.predicted[i]) === (outcome === "yes")) &&
    (!pair || (r.actual[i] === pair[0] && r.predicted[i] === pair[1])));
  pos = 0;
  $("reset").hidden = !pair && !s && !w && !outcome;
  $("reset").textContent = pair ? words[pair[0]] + " → " + words[pair[1]] + " ×" : "Reset filters";
  showTrial();
}
for (const key of ["session","word","status"]) $(key).onchange = () => filter();
function clearFilters() {
  for (const key of ["session","word","status"]) $(key).value = "";
  pair = null;
}
$("reset").onclick = () => { clearFilters(); filter(); };
function step(delta) {
  if (!indices.length) return;
  pos = (pos + delta + indices.length) % indices.length;
  showTrial();
}
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
document.addEventListener("keydown", e => {
  if (tab !== "trials" || e.altKey || e.metaKey || e.ctrlKey || /INPUT|SELECT|BUTTON/.test(e.target.tagName)) return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault(); step(e.key === "ArrowLeft" ? -1 : 1);
  }
});
for (const b of all("[data-source]")) b.onclick = () => {
  const current = indices[pos];
  source = b.dataset.source;
  $("gain").value = "1";
  filter();
  if (indices.includes(current)) { pos = indices.indexOf(current); showTrial(); }
};
function showTrial() {
  pause(); time = 0; pointer = null;
  const i = indices[pos], r = models[source], isEEG = source === "eeg";
  $("record").hidden = !indices.length;
  $("none").hidden = !!indices.length;
  $("prev").disabled = $("next").disabled = indices.length <= 1;
  $("counter").innerHTML = "Trial " + (indices.length ? pos+1 : 0) + " <span>of " + indices.length + "</span>";
  if (!indices.length) return;
  all("[data-source]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.source === source)));
  $("signalname").textContent = isEEG ? "EEG traces" : "External traces";
  $("modeltitle").textContent = isEEG ? "EEG prediction" : "External control";
  const p = r.predicted[i], y = r.actual[i];
  $("hit").textContent = p === y ? "Correct" : "Missed";
  $("hit").className = p === y ? "tag good" : "tag";
  $("prediction").innerHTML = '<div class="guess">' + arrow(p) + '<div><strong>' + words[p] +
    '</strong><p>Actual prompt &nbsp; <b>' + words[y] + " · " + english[y] + '</b></p></div></div>';
  $("scores").innerHTML = r.scores[i].map((v,j) => {
    const bar = 'left:' + (25 + Math.min(0,v)*100) + '%;width:' + Math.abs(v)*100 + '%';
    return '<div class="score ' + (p === j ? "top" : "") + '"><span>' + words[j] +
      '</span><div class="track"><i style="' + bar + '"></i></div><strong>' + v.toFixed(3) + '</strong></div>';
  }).join("");
  $("trialid").textContent = "Session " + pad(r.session[i]) + "  /  Run " + pad(r.run[i]) + "  /  Epoch " + pad(r.trial[i]);
  traceLayer();
}

function traceLayer() {
  if (tab !== "trials" || !indices.length) return;
  const W=graph.clientWidth, H=graph.clientHeight, dpr=window.devicePixelRatio || 1;
  if (!W || !H) return;
  const c = lineContext, eeg = source === "eeg", gain = Number($("gain").value);
  const left = eeg ? 41 : 61, right = W-20, top=16, bottom=H-32;
  const cols = eeg ? [0,1,2,3,4,5,6,7] : [8,9,10], spacing=(bottom-top)/cols.length;
  const span = (eeg ? 36 : 250) / gain;
  const x = t => left + t/4.5*(right-left);
  geometry = {W,H,dpr,left,right,top,bottom,cols,spacing,x};
  graph.width = layer.width = Math.round(W*dpr);
  graph.height = layer.height = Math.round(H*dpr);
  c.setTransform(dpr,0,0,dpr,0,0);
  c.fillStyle="#faf9f4";c.fillRect(0,0,W,H);
  for (const [a,b,color] of [[.5,1,"#a4b3ca38"],[1.5,3.5,"#e0bb7c38"]]) {
    c.fillStyle = color; c.fillRect(x(a),0,x(b)-x(a),bottom+5);
  }
  c.textAlign="center";c.font="10px ui-monospace, monospace";
  for(let j=0;j<=45;j++){
    const t=j/10, major=j%5===0;
    if (!major) continue;
    c.fillStyle=major?"#54695a20":"#54695a05"; c.fillRect(x(t),0,1,bottom+6);
    if (major && (W>440 || j%10===0 || j===45)) {
      c.fillStyle="#58635a"; c.fillText(t.toFixed(1)+(j===45?"s":""),x(t),H-10);
    }
  }
  for (const a of [1.5,3.5]) {
    c.strokeStyle="#9c611f80"; c.setLineDash([3,4]); c.beginPath(); c.moveTo(x(a),0);
    c.lineTo(x(a),bottom+6); c.stroke(); c.setLineDash([]);
  }
  cols.forEach((ch,j)=>{
    const baseline = top+(j+.5)*spacing;
    c.fillStyle="#54695a20"; c.fillRect(left,baseline,right-left,1);
    c.fillStyle="#35483d"; c.fillText(channels[ch],left/2,baseline+3);
    c.strokeStyle=eeg ? (j%2?"#345b48":"#345b48") : "#9c611f";
    c.lineWidth=1.05;c.lineJoin="round"; c.beginPath();
    for(let k=0;k<576;k++){
      const y=baseline-sample(ch,k)*spacing/(2*span);
      if (!k) c.moveTo(x(0),y); else c.lineTo(x(k/128),y);
    }
    c.stroke();
  });
  $("scale").textContent = (2*span) + " µV / row";
  draw();
}
function sample(ch,k){
  return signals.getInt16(2*((indices[pos]*11+ch)*576+k),true)/10;
}
function draw(){
  if(!geometry) return;
  const {W,H,dpr,left,right,top,bottom,cols,spacing,x} = geometry;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.drawImage(layer,0,0,W,H);
  const cursor = (tx, color) => {
    ctx.fillStyle=color;ctx.fillRect(tx,0,1.4,bottom+6);
    ctx.beginPath();ctx.moveTo(tx-4,0);ctx.lineTo(tx+4,0);ctx.lineTo(tx,6);ctx.fill();
  };
  cursor(x(time),"#9c611f");
  if (pointer && !playing) {
    const tx=pointer[0], row=Math.max(0,Math.min(cols.length-1,Math.floor((pointer[1]-top)/spacing)));
    const ch=cols[row], k=Math.min(575,Math.round(576*(tx-left)/(right-left)));
    cursor(tx,"#52645288");
    const label=channels[ch]+"   "+(k/128).toFixed(2)+" s    "+sample(ch,k).toFixed(1)+" µV";
    ctx.font="11px ui-monospace,monospace";
    const w=ctx.measureText(label).width+20, xx=Math.min(W-w-4,Math.max(4,tx-w/2)), yy=pointer[1]<52?H-63:7;
    ctx.fillStyle="#1b2d25";ctx.fillRect(xx,yy,w,26);ctx.fillStyle="#faf9f4";ctx.fillText(label,xx+10,yy+17);
  }
  $("seek").value=Math.round(time*100);
  $("clock").textContent=time.toFixed(2)+" s";
}
function pause(){
  playing=false; cancelAnimationFrame(raf);
  $("play").textContent="▶"; $("play").setAttribute("aria-label","Play recording");
}
function animate(t){
  if(!playing) return;
  time=Math.min(4.5,Math.max(0,(t-started)/1000));draw();
  if(time>=4.5) pause(); else raf=requestAnimationFrame(animate);
}
$("play").onclick=()=>{
  if(playing) return pause();
  if(time>=4.5) time=0;
  started=performance.now()-time*1000; playing=true;
  $("play").textContent="Ⅱ";$("play").setAttribute("aria-label","Pause recording");
  raf=requestAnimationFrame(animate);
};
$("seek").oninput=()=>{pause(); time=Number($("seek").value)/100;draw();};
$("gain").onchange=traceLayer;
graph.onpointermove=e=>{
  const {left,right}=geometry;
  pointer=e.offsetX>=left && e.offsetX<=right ? [e.offsetX,e.offsetY]:null;draw();
};
graph.onpointerleave=()=>{pointer=null;draw();};
graph.onclick=e=>{
  pause();const {left,right}=geometry;
  time=4.5*Math.max(0,Math.min(1,(e.offsetX-left)/(right-left)));draw();
};
new ResizeObserver(traceLayer).observe($("plot"));

function histogram(r) {
  const bins = Array(201).fill(0);
  r.null.forEach(v => bins[Math.round(v*200)]++);
  const max=Math.max(...bins), X=j=>42+(j-20)*9.25, base=194;
  let svg='<svg viewBox="0 0 620 236" role="img" aria-label="Histogram of shuffled balanced accuracy. Ochre bars match or exceed the measured score.">';
  for(let j=0;j<=max;j+=20){
    const y=base-148*j/max;
    svg+='<line x1="38" x2="604" y1="'+y+'" y2="'+y+'" stroke="#c9cdc1"/><text x="28" y="'+(y+4)+'" text-anchor="end">'+j+'</text>';
  }
  for(let j=20;j<=80;j+=10) svg+='<text x="'+X(j)+'" y="218" text-anchor="middle">'+(j/2)+'%</text>';
  bins.forEach((n,j)=>{
    if(!n) return;
    const h=148*n/max;
    svg+='<rect x="'+(X(j)-3.95)+'" y="'+(base-h)+'" width="7.9" height="'+h+'" fill="'+
      (j>=r.correct?"#bc8c46":"#648574")+'"><title>'+j/2+'% accuracy · '+n+' shuffles</title></rect>';
  });
  for(const [v,label,color,side] of [[50,"Chance","#58635a","end"],[r.correct,"Observed","#9c611f","start"]]){
    svg+='<path d="M'+X(v)+' 30V194" stroke="'+color+'" stroke-dasharray="4 4"/><text x="'+X(v)+'" y="21" text-anchor="'+side+'" fill="'+color+'">'+label+'</text>';
  }
  $("hist").innerHTML=svg+'</svg>';
}
function showResults(){
  const r=models[analysis], visual=analysis==="visual";
  all("[data-analysis]").forEach(b=>b.setAttribute("aria-pressed", String(b.dataset.analysis===analysis)));
  $("kind").textContent=analysis==="eeg"?"PRIMARY ANALYSIS":"DESCRIPTIVE CONTROL";
  $("studytext").textContent={
    eeg:"The model got 54 words right. Random guessing would average 50. Shuffling the word labels often produced a result at least this good.",
    peripheral:"With just the eye and lip signals, the model got 59 words right. This makes movement worth checking in future work, though the five extra hits could be chance.",
    visual:"In a separate task, the participant visualized a direction. The model got 59 directions right, with its strongest performance in session 2 and weakest in session 3."
  }[analysis];
  $("nullStats").innerHTML=[["Balanced accuracy",pct(r.balanced_accuracy)],["Chance","25%"],["Permutation p",r.p.toFixed(3)]].map(([k,v])=>'<div><small>'+k+'</small><strong>'+v+'</strong></div>').join("");
  histogram(r);
  $("testtext").textContent=r.exceedances+" of "+r.null.length+" shuffled runs matched or exceeded the observed "+r.correct+" of "+r.total+" correct. Each bar counts shuffled runs at one accuracy level.";
  let grid='<table aria-label="Counts by actual prompt and prediction"><thead><tr><th>Prompt ↓</th>'+english.map(w=>'<th>'+w+'</th>').join("")+'</tr></thead><tbody>';
  r.matrix.forEach((row,i)=>{
    grid+='<tr><th>'+words[i]+'</th>';
    row.forEach((n,j)=>{
      const color=i===j?"65,110,88":"117,131,118";
      const text=words[i]+" → "+words[j]+": "+n+" trials";
      grid+='<td style="background:rgba('+color+','+(.045+n/55)+')" title="'+text+'">'+(visual?n:'<button data-pair="'+i+','+j+'" aria-label="'+text+'">'+n+'</button>')+'</td>';
    });
    grid+='</tr>';
  });
  $("matrix").innerHTML=grid+'</tbody></table>';
  $("matrixnote").textContent="Rows show prompts. Columns show predictions. The diagonal counts correct guesses."+(visual?"":" Select a cell to inspect those trials.");
  all("[data-pair]").forEach(b=>b.onclick=()=>{
    clearFilters();source=analysis;pair=b.dataset.pair.split(",").map(Number);
    $("gain").value="1";filter(false);activate("trials");window.scrollTo(0,0);
  });
  $("folds").innerHTML=r.folds.map(f=>'<div class="fold"><span>Session '+pad(f.session)+'</span><div class="track" title="Marker at 25% chance"><i style="width:'+pct(f.correct/f.total)+'"></i></div><strong>'+pct(f.correct/f.total)+'</strong><span>'+f.correct+' / '+f.total+'</span></div>').join("");
}
all("[data-analysis]").forEach(b=>b.onclick=()=>{analysis=b.dataset.analysis;showResults();});
$("download").onclick=()=>{
  const rows=[["analysis","session","run","trial","prompt","predicted",...words.map(w=>"score_"+w.toLowerCase())]];
  for(const [name,r] of Object.entries(models)){
    r.actual.forEach((y,i)=>rows.push([name,r.session[i],r.run[i],r.trial[i],words[y],words[r.predicted[i]],...r.scores[i]]));
  }
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(",")).join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
  a.download="NeuroSpeech-predictions.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
};
filter();activate("trials");
