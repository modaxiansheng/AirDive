/* Each cell is one trial, in the task order of the original suite. */
(() => {
  "use strict";
  const root = document.querySelector("#plus-grid");
  if (!root) return;
  const data = window.AIRDIVE_PLUS;
  const good = n => Number.isFinite(n) && n >= 0;
  const trial = r => Array.isArray(r) && r.length === 9 && Number.isInteger(r[0]) && r[0] >= 0 &&
    [0,1,2,3].includes(r[1]) && Number.isInteger(r[2]) && Number.isInteger(r[3]) &&
    r[3] >= 0 && r[3] <= r[2] && (r[4] === null || good(r[4])) &&
    (r[5] === null || good(r[5])) && good(r[6]) && good(r[7]) && /^[0-9a-f]{16}$/.test(r[8]);
  if (!data || !Array.isArray(data.rows) || data.rows.length !== 7 ||
      data.changes?.length !== 7 || data.suites?.length !== 4 ||
      !data.rows.every(row => Array.isArray(row) && row.length === 40 && row.every(trial)) ||
      new Set(data.rows.flat().map(r => r[8])).size !== 280) {
    root.querySelector(".pg-lab").textContent = "The Plus trial table could not be verified.";
    return;
  }

  const names = ["Success","No skill matched","Motion stalled","Goal unmet"];
  const grid = root.querySelector(".pg-board"), key = root.querySelector(".pg-key");
  const details = root.querySelector(".pg-info");
  const rows = data.rows, all = rows.flat(), cells = [], filters = [];
  const pad = n => String(n).padStart(2, "0");
  const ms = n => n === null ? "None" : n.toFixed(1) + " ms";
  const title = i => data.suites[Math.floor(i % 40 / 10)] + " " + pad(i % 10) + " · " + data.changes[Math.floor(i / 40)];
  const create = (tag, cls, parent, label) => {
    const el = document.createElement(tag);
    el.className = cls;
    if (label !== undefined) el.textContent = label;
    parent.append(el);
    return el;
  };
  let selected = -1, highlight = -1;
  function inspect(i, focus) {
    if (selected !== -1) {
      cells[selected].tabIndex = -1;
      cells[selected].setAttribute("aria-pressed", "false");
    }
    selected = i;
    const r = all[i], btn = cells[i];
    btn.tabIndex = 0;
    btn.setAttribute("aria-pressed", "true");
    if (focus) {
      btn.focus({preventScroll:true});
      btn.scrollIntoView({block:"nearest",inline:"center",behavior:"instant"});
    }
    details.replaceChildren();
    const name = create("div", "pg-selected", details);
    create("small", "", name, title(i) + "  /  #" + r[0]);
    create("strong", "pg-o" + r[1], name, names[r[1]]);
    for (const [k,v] of [["First motion",ms(r[4])],["First segment",ms(r[5])],
                         ["Rank request",ms(r[6])],["Holds / steps",r[3]+" / "+r[2]],
                         ["Whole trial",r[7].toFixed(2)+" s"]]) {
      const item = create("div", "", details);
      create("small", "", item, k);
      create("strong", "", item, v);
    }
  }
  function setMode(k) {
    highlight = k;
    filters.forEach((f,i) => f.setAttribute("aria-pressed", String(i-1===k)));
    cells.forEach((btn,i) => btn.classList.toggle("pg-dim",k!==-1 && all[i][1]!==k));
    if (k !== -1 && all[selected][1] !== k) {
      const index = all.findIndex(r => r[1]===k);
      if (index !== -1) {
        inspect(index,false);
        const frame = grid.parentElement;
        frame.scrollLeft = cells[index].offsetLeft - frame.clientWidth / 2;
      }
    }
  }
  ["All outcomes", ...names].forEach((label,i) => {
    const btn = create("button","pg-filter",key);
    btn.type="button";
    if (i) create("span","pg-pip pg-o"+(i-1),btn);
    create("span","",btn,label);
    const count = !i ? all.length : all.filter(r => r[1]===i-1).length;
    create("b","",btn,count);
    btn.addEventListener("click", () => setMode(highlight===i-1 ? -1 : i-1));
    filters.push(btn);
  });
  const top = create("div","pg-row pg-top",grid);
  create("span","pg-name",top,"CHANGE");
  data.suites.forEach(label => create("span","pg-suite",top,label));
  create("span","pg-count",top,"WINS");
  rows.forEach((row,y) => {
    const line = create("div","pg-row",grid);
    create("span","pg-name",line,data.changes[y]);
    row.forEach((r,x) => {
      const i=y*40+x;
      const btn=create("button","pg-cell pg-o"+r[1],line);
      cells.push(btn);
      btn.type="button";
      btn.tabIndex=-1;
      btn.title=title(i)+" · "+names[r[1]];
      btn.setAttribute("aria-label",btn.title);
      btn.setAttribute("aria-pressed","false");
      btn.addEventListener("click",()=>inspect(i,false));
      btn.addEventListener("keydown",event=>{
        const move = {ArrowUp:-40,ArrowDown:40,ArrowLeft:-1,ArrowRight:1,Home:-x,End:39-x};
        if (!Object.hasOwn(move,event.key)) return;
        event.preventDefault();
        inspect(Math.min(279,Math.max(0,i+move[event.key])),true);
      });
    });
    create("span","pg-count",line,row.filter(r=>!r[1]).length+"/40");
  });
  root.querySelector("#pg-next").addEventListener("click",()=>{
    if (highlight !== -1) setMode(-1);
    for (let n=1;n<=all.length;n++) {
      const i=(selected+n)%all.length;
      if (all[i][1]) { inspect(i,true); break; }
    }
  });
  inspect(all.findIndex(r=>r[1]===1),false);
  setMode(-1);
})();
