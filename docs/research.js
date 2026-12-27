/* Plot the archived, paired records. No network requests or simulator calls. */
(() => {
  "use strict";
  const id = key => document.getElementById(key);
  const json = key => JSON.parse(id(key).textContent);
  const redirect = () => {
    const name = location.hash.slice(1);
    if (!name || id(name) || !json("legacy-links").includes(name)) return false;
    const target = new URL("replays.html", location.href);
    target.hash = name;
    location.replace(target.href);
    return true;
  };
  if (redirect()) return;
  window.addEventListener("hashchange", redirect);
  document.documentElement.classList.add("js");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const menu = id("site-menu");
  // Mark the section that actually occupies the top of the reading area.
  const links = [...menu.querySelectorAll("a[href^='#']")];
  const chapters = links.map(a=>id(a.hash.slice(1)));
  function highlight() {
    const edge = Math.max(83, window.innerHeight*.18);
    let current=0;
    chapters.forEach((section,i) => {
      if (section && section.getBoundingClientRect().top<=edge) current=i;
    });
    links.forEach((a,i) => {
      if (i===current) a.setAttribute("aria-current","location");
      else a.removeAttribute("aria-current");
    });
  }
  let pending=false;
  function updateNav() {
    if (pending) return;
    pending=true;
    requestAnimationFrame(()=>{pending=false;highlight()});
  }
  window.addEventListener("scroll",updateNav,{passive:true});
  window.addEventListener("resize",updateNav);
  highlight();
  const toggleMenu = state => {
    menu.classList.toggle("open", state);
    id("toggle-menu").setAttribute("aria-expanded", String(state));
    id("toggle-menu").textContent = state ? "Close" : "Menu";
  };
  id("toggle-menu").addEventListener("click", () => toggleMenu(!menu.classList.contains("open")));
  document.addEventListener("click", event => {
    if (!event.target.closest("#toggle-menu") && menu.classList.contains("open")) toggleMenu(false);
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.classList.contains("open")) {
      toggleMenu(false);
      id("toggle-menu").focus();
    }
  });
  const buttons = (parent, update) => {
    const list = Array.from(id(parent).querySelectorAll("button"));
    const select = button => {
      for (const item of list) item.setAttribute("aria-pressed", String(button === item));
      update(button.dataset);
    };
    list.forEach((button, i) => {
      button.addEventListener("click", () => select(button));
      button.addEventListener("keydown", event => {
        if (!["ArrowRight", "ArrowLeft"].includes(event.key)) return;
        event.preventDefault();
        const next = list[(i + (event.key === "ArrowRight" ? 1 : -1) + list.length) % list.length];
        next.focus();
        select(next);
      });
    });
    select(list[0]);
  };
  window.AirDiveControls = {buttons,motion,json};
  const programs = json("alloc-data");
  buttons("allocations", ({pair}) => {
    const rows = id("assign").tBodies[0];
    const results = {};
    rows.replaceChildren();
    const requests = [..."ABCD"];
    requests.forEach((request,index) => {
      const header = id("assign").tHead.rows[0].cells[index + 1];
      header.classList.toggle("extra", pair.includes(request));
      header.setAttribute("aria-label", request + (pair.includes(request) ? ", overhead" : ", first image"));
    });
    for (const [name, branches] of Object.entries(programs)) {
      const row = rows.insertRow();
      const head = document.createElement("th");
      head.textContent = name;
      head.scope = "row";
      row.appendChild(head);
      let successes = 0;
      requests.forEach((request,index) => {
        const extra = pair.includes(request);
        const success = branches[Number(extra)][index] === "1";
        const cell = row.insertCell();
        const label = request + (extra ? ", overhead" : ", first image") + (success ? ", success" : ", failure");
        cell.title = label;
        cell.setAttribute("aria-label",label);
        cell.textContent = success ? "✓" : "×";
        cell.className = success ? "pass" : "miss";
        if (success) successes++;
      });
      results[name] = successes;
      row.insertCell().textContent = successes + " / 4";
    }
    const comparison = results.Local > results.Green ? "Local leads" : results.Local < results.Green ? "Green leads" : "Local and Green tie";
    id("allocation-desc").textContent = comparison + " with views on " + pair[0] + " and " + pair[1] + "." +
      (pair === "BC" ? " All four policies reach their own maximum." : "");
  });
  const experiments = json("exchange-data");
  const sourceText = {
    pro:["LIBERO-PRO · Look","13.9","6.8 to 21.4",
      "π0.5 and OpenVLA-OFT agree on only two of their seven tasks. Commands that name a different object account for 12.8 points of the loss. Geometry replans a grasp and is excluded from this average.",
      "27 tasks · 12 past and 18 held-out starts per task · at most seven tasks selected",1,2],
    look:["LIBERO-Plus · Look","2.6","0.7 to 4.6",
      "We keep the instruction unchanged and move the arm or change the layout. The mean spans 20 ordered exchanges among five policies. Pooling the other four policies’ gains instead gives a loss of −0.7 (−2.9 to 1.4).",
      "40 groups · 8 past and 10 held-out starts per group · at most ten groups selected",1,0],
    restart:["LIBERO-Plus · Restart","2.9","0.9 to 4.8",
      "We use the same 20 ordered exchanges with episodes up to 1.5 times the usual limit. Pooling the other four policies’ gains gives a loss of 1.0 (−1.2 to 3.4). Restart hurts success at the usual limit.",
      "40 groups · 8 past and 10 held-out starts per group · at most ten groups selected",1,0]
  };
  const format = number => (Math.round((number + 1e-9) * 10) / 10).toFixed(1);
  const label = name => name === "OpenVLA-OFT" ? "OFT" : name === "Geometry" ? "Geom." : name;
  function readCell(dataset, row, column, button) {
    id("matrix").querySelectorAll("button").forEach(item => {
      item.setAttribute("aria-pressed", String(item === button));
    });
    const name = dataset.names[row];
    const source = dataset.names[column];
    const score = dataset.cell[row][column];
    const own = dataset.cell[row][row];
    let text;
    if (row === column) {
      text = name + " scores " + format(score) + " on its own schedule and " +
        format(dataset.never[row]) + " without the step.";
    } else {
      const gap = Math.abs(own - score);
      const delta = gap < 1e-8 ? "a tie" : (gap < .05 ? "less than 0.1" : format(gap)) + (score < own ? " fewer" : " more");
      text = name + " scores " + format(score) + " using the schedule from " + source +
        " and " + format(own) + " using its own, " + delta + " per 100.";
    }
    if (dataset.pooled) text += " Pooling gives " + format(dataset.pooled[row]) + ".";
    id("readout").textContent = text;
  }
  function draw({study}) {
    const dataset = experiments[study];
    const [title,effect,interval,desc,design,i0,j0] = sourceText[study];
    id("effect").textContent = effect;
    id("experiment-title").textContent = title;
    id("uncertainty").textContent = "95% interval · " + interval;
    id("context").textContent = desc;
    id("design").textContent = design;
    const table = document.createElement("table");
    table.setAttribute("aria-label", title + ". Successes per 100. Rows run the policy and columns supply the schedule.");
    function heading(row, name, scope) {
      const head = document.createElement("th");
      head.textContent = label(name);
      head.title = name;
      head.scope = scope;
      row.appendChild(head);
    }
    const first = table.createTHead().insertRow();
    heading(first, "Runs ↓", "col");
    dataset.names.forEach(name => heading(first, name, "col"));
    const body = table.createTBody();
    const cells = [];
    dataset.names.forEach((name, i) => {
      const row = body.insertRow();
      cells.push([]);
      heading(row, name, "row");
      dataset.names.forEach((source, j) => {
        const score = dataset.cell[i][j];
        const gap = dataset.cell[i][i] - score;
        const cell = row.insertCell();
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = format(score);
        button.setAttribute("aria-label", name + " running with the schedule from " + source + ", " + format(score) + " successes per 100");
        if (i === j) button.classList.add("own");
        else {
          const tint = Math.min(1, .23 + Math.abs(gap) / 16);
          button.style.background = Math.abs(gap) < 1e-8 ? "#edf0f8" :
            "rgba(" + (gap > 0 ? "246,179,193," : "177,228,220,") + tint + ")";
        }
        button.addEventListener("click", () => readCell(dataset,i,j,button));
        button.addEventListener("keydown", event => {
          const dir = {ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[event.key];
          if (!dir) return;
          event.preventDefault();
          const next = cells[i+dir[0]]?.[j+dir[1]];
          if (next) {next.focus();next.click()}
        });
        cell.appendChild(button);
        cells[i].push(button);
      });
    });
    id("matrix").replaceChildren(table);
    readCell(dataset,i0,j0,cells[i0][j0]);
  }
  buttons("study-options", draw);
  document.querySelectorAll(".films video").forEach(video => {
    video.addEventListener("play", () => document.querySelectorAll(".films video").forEach(v => {
      if (v !== video && !v.paused) v.pause();
    }));
  });
  document.querySelectorAll("[data-copy]").forEach(button => {
    const old = button.innerHTML;
    let timer;
    button.addEventListener("click", async () => {
      const block = id(button.dataset.copy);
      try {
        await navigator.clipboard.writeText(block.textContent);
        button.textContent = "Copied";
        id("notice").textContent = "Copied to clipboard.";
      } catch {
        const range = new Range();
        range.selectNodeContents(block);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        button.textContent = "Selected";
        id("notice").textContent = "Text selected. Use the copy command.";
      }
      clearTimeout(timer);
      timer = setTimeout(() => {
        button.innerHTML = old;
        id("notice").textContent = "";
      }, 2200);
    });
  });
})();
