// Unit checks for the generated report's JS and data. Uses test doubles, no browser.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2] || "runs/pilot/NeuroSpeech.html", "utf8");
const src = html.match(/<script>([\s\S]+)<\/script>/)[1];
const elements = {}, actions = [], buttons = [];
const paint = new Proxy({}, {get: (o,k) => k === "measureText" ? () => ({width:90}) :
   (...args) => { if (k === "lineTo") { assert(args.every(Number.isFinite)); actions.push(k); } }});
function element() {
  return {dataset:{}, value:"",hidden:false,innerHTML:"",textContent:"",clientWidth:710,clientHeight:305,
    add(){},setAttribute(){},removeAttribute(){},getContext:()=>paint,click(){this.onclick?.();}};
}
for (const [, id] of html.matchAll(/ id="([^"]+)"/g)) elements[id]=element();
for (const [, key, value] of html.matchAll(/ data-(tab|source|analysis|goto)="([a-z]+)"/g)) {
  const btn=element();btn.dataset[key]=value;buttons.push(btn);
}
elements.gain.value="1";
let csv, next;
const context=vm.createContext({
  atob,Blob,performance,console,assert,window:{devicePixelRatio:1,scrollTo(){}},
  URL:{createObjectURL(b){csv=b;return "blob:test";},revokeObjectURL(){}},
  document:{getElementById(id){assert(elements[id],id);return elements[id];},createElement:element,
    addEventListener(){},querySelectorAll(sel){return buttons.filter(b =>
      Object.keys(b.dataset).some(k=>sel.includes("[data-"+k+"]")));}},
  ResizeObserver:class { observe(){} },Option:class {},
  cancelAnimationFrame(){},requestAnimationFrame(f){next=f;return 1;},setTimeout(){}
});
vm.runInContext(src,context);
const click=(key,val)=>buttons.find(b=>b.dataset[key]===val).click();
assert.equal(elements.pv.textContent,"0.283");
assert.match(elements.prediction.innerHTML,/Izquierda/);
assert.equal(elements.hit.textContent,"Missed");
assert.ok(actions.length >= 575*8);
elements.next.click();
assert.match(elements.trialid.textContent,/Epoch 42/);
elements.prev.click();
elements.play.click();
next(performance.now()+2100);
assert.match(elements.clock.textContent,/^2\./);
next(performance.now()+5000);
assert.equal(elements.clock.textContent,"4.50 s");
elements.seek.value="200"; elements.seek.oninput();
assert.equal(elements.clock.textContent,"2.00 s");
elements.status.value="yes"; elements.status.onchange();
assert.match(elements.counter.innerHTML,/of 54/);
elements.word.value="0"; elements.word.onchange();
assert.match(elements.counter.innerHTML,/of 22/);
elements.reset.click();
click("source","peripheral");
assert.equal(elements.modeltitle.textContent,"External control");
click("tab","results");
assert.match(elements.testtext.textContent,/282 of 999/);
assert.match(elements.matrix.innerHTML,/data-pair="0,1"/);
assert.match(elements.hist.innerHTML,/Observed/);
click("analysis","visual");
assert.match(elements.testtext.textContent,/108 of 999/);
click("tab","method");
assert.equal(elements.method.hidden,false);
elements.download.click();
csv.text().then(s=>{assert.equal(s.trim().split("\n").length,601);console.log("Report script checks passed");});
