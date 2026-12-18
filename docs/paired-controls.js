/* An input is warm only if every condition on that input is warm. */
(() => {
  "use strict";
  const data = window.AirDiveControls;
  const box = document.getElementById("controls-study");
  if (!box || !data) return;
  const el = id => box.querySelector("#pc-" + id);
  const arms = {
    barrier: ["Wait for ranking", "Wait for the model to reply before starting the controller."],
    fixed: ["Fixed order", "Run the model, then ignore its ranking and use a fixed skill order."],
    rule: ["Rules only", "Use the same fixed skill order without a model request."],
    no_prefix: ["No early approach", "Disable the proposed source approach and retain the other controls."],
    pose: ["Pose controller", "Compare against the earlier controller. Several components differ."]
  };
  const median = xs => {
    xs.sort((a,b) => a-b);
    const i = Math.floor(xs.length / 2);
    return xs.length % 2 ? xs[i] : (xs[i-1] + xs[i])/2;
  };
  const arm = el("arm");
  for (const [value, [label]] of Object.entries(arms)) arm.add(new Option(label, value));
  const draw = () => {
    const dataset = el("suite").value, key = el("metric").value;
    const rows = data.filter(r => r.panel === dataset);
    const pairs = Array.from({length:6}, (_, i) => {
      const group = rows.filter(r => r.index === i);
      return {a: group.find(r => r.arm === "live"), b: group.find(r => r.arm === arm.value),
              cold: group.some(r => r.cold)};
    });
    const title = arms[arm.value][0];
    const unit = key === "full_s" ? "s" : "ms";
    const value = n => n == null ? "—" : n.toFixed(2);
    const top = Math.ceil(Math.max(...pairs.flatMap(({a,b}) => [a[key], b[key]])) * 1.05);
    const pct = n => (n/top*100).toFixed(4) + "%";
    const wins = side => pairs.filter(pair => pair[side].success).length;
    const ready = pairs.filter(({a,b,cold}) => !cold && a[key]!=null && b[key]!=null);
    const delta = median(ready.map(({a,b}) => a[key] - b[key]));
    el("delta").textContent = Math.abs(delta).toFixed(2) + " " + unit;
    el("direction").textContent = delta === 0 ? "equal" : key === "full_s" ?
      (delta < 0 ? "shorter" : "longer") : (delta < 0 ? "earlier" : "later");
    el("description").textContent = arms[arm.value][1];
    el("counts").textContent = "Median paired difference · " + ready.length + " of 5 warm pairs";
    el("title").textContent = title;
    el("score").textContent = "Joint " + wins("a") + "/6   ·   " + title + " " + wins("b") + "/6";
    const frag = document.createDocumentFragment();
    pairs.forEach(({a,b,cold}) => {
      const row = document.createElement("div");
      row.className = "pc-row" + (cold ? " pc-cold" : "");
      const x=a[key], y=b[key];
      const name = a.suite.replaceAll("_", " ") + " / " + a.task;
      const cell = (r, key, label) => '<span class="pc-val" aria-label="'+label+' '+(r[key] == null ? 'no event' : value(r[key])+' '+unit)+' '+(r.success?'success':'failure')+'">'+value(r[key]) + (r.success ? ' ✓' : ' ×') + '</span>';
      row.innerHTML = '<span class="pc-task">'+name+(cold?' <small>COLD</small>':'')+'</span>'+
        '<span class="pc-axis" aria-hidden="true">'+
        (x==null||y==null?'':'<i style="left:'+pct(Math.min(x,y))+';width:'+pct(Math.abs(x-y))+'"></i>')+
        (x==null?'':'<b style="left:'+pct(x)+'"></b>')+(y==null?'':'<em style="left:'+pct(y)+'"></em>')+
        '</span>'+cell(a,key,"Joint")+cell(b,key,title);
      frag.append(row);
    });
    el("body").replaceChildren(frag);
    el("scale").textContent = "0 – "+top+" "+unit;
  };
  for (const field of ["arm","suite","metric"]) el(field).addEventListener("change",draw);
  draw();
  box.hidden=false;
})();
