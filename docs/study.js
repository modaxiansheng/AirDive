// AirDive development explorer. The anonymized row index joins A, B and P.
(() => {
  "use strict";
  const root = document.getElementById("study");
  if (!root) return;
  const rows = window.airDiveStudyRows;
  if (!rows || rows.length !== 54) {
    root.textContent = "The development records could not be loaded.";
    return;
  }
  const $ = selector => root.querySelector(selector);
  const runs = { A: "Original", B: "Revision", P: "Parallel" };
  const groups = [...new Set(rows.map(d => d.group))];
  const deadline = 5_000_000;
  const early = e => e.motion != null && e.motion < deadline;
  const after = e => e.motion != null && e.motion >= deadline;
  const toSec = value => value == null ? "—" : (value / 1e6).toFixed(3);
  const rowId = row => String(row.id).padStart(2, "0");
  const groupName = g => g === "Long-Horizon" ? "Long horizon" : g;
  const verdict = e => `<span class="sd-mark ${e.success ? 'sd-pass' : 'sd-fail'}">${e.success ? "Pass" : "Fail"}</span>`;
  const mean = values => values.reduce((a,b) => a+b, 0) / values.length;
  function p95(rows, run) {
    const times = rows.map(r => r[run].motion).filter(v => v != null).sort((a,b) => a-b);
    if (!times.length) return null;
    const rank = (times.length - 1) * 95;
    const left = Math.floor(rank / 100);
    const weight = rank % 100;
    return (times[left] * (100-weight) + times[Math.ceil(rank / 100)] * weight) / 100;
  }
  // Task symbols identify the six cases in Table 3. They do not depict simulator frames.
  const belt = `<rect x="9" y="36" width="78" height="13" rx="6.5" />
    <circle cx="16" cy="42.5" r="2.3"/><circle cx="80" cy="42.5" r="2.3"/><path d="M26 42.5H67M63 39l4 3.5-4 3.5"/>`;
  const mug = `<path class="sd-accent" d="M-11 -10h22V5q0 6-6 6H-5q-6 0-6-6Z"/><path d="M11-6h3q5 0 5 5t-5 5h-3M-6-5v8"/>`;
  const box = `<path class="sd-accent" d="M-9-7l9-4 9 4V4l-9 4-9-4Z"/><path d="M-9-7l9 4 9-4M0-3V8"/>`;
  const glyph = (svg, transform) => `<g transform="${transform}">${svg}</g>`;
  const examples = [
    ["Hang mugs, standard", "Hang mugs", "Standard",
      `<path d="M18 49h62M29 49V9h40v9M39 9v9"/>${glyph(mug,"translate(35 30) scale(.8)")}${glyph(mug,"translate(65 30) scale(.8)")}`,
      "In A, the first command came at 0.516 s. Qualifying feedback came 5.540 s later. B and P both moved before five seconds and finished the task."],
    ["Hang mugs, randomized", "Hang mugs", "Randomized",
      `<path d="M12 49h73M26 49V9h41v9M38 9v9"/>${glyph(mug,"translate(32 30) scale(.8) rotate(20)")}${glyph(mug,"translate(65 38) scale(.8) rotate(-24)")}`,
      "B and P both moved before five seconds. Only P succeeded. The separate retest in Figure 3 used a different run and does not enter these totals."],
    ["Sweep blocks", "Sweep blocks", "Generalization",
      `<path d="M9 47h78M55 11l-12 18m-6-4 13 9-6 9-13-9Z"/><path d="M36 38l3-5m1 8 3-5M18 25h12m-4-4 4 4-4 4"/>${glyph(box,"translate(64 36) scale(.9)")}${glyph(box,"translate(78 23) scale(.68)")}`,
      "The robot succeeded in every run. Only A missed the motion deadline, with first feedback at step seven."],
    ["Conveyor pick", "Conveyor pick", "Open",
      `${belt}${glyph(box,"translate(49 24) scale(.95)")}<path d="M45 3v6h8V3M45 9H35v12l3 4M53 9h10v12l-3 4"/>`,
      "A issued a command without a qualifying movement. In B and P the robot moved in under two seconds. All three runs ended in failure."],
    ["Tile game", "Tile game", "Long horizon",
      `<rect x="14" y="20" width="20" height="28" rx="3"/><rect x="38" y="20" width="20" height="28" rx="3"/><g transform="translate(72 22) rotate(14)"><rect class="sd-accent" x="-10" y="-14" width="20" height="28" rx="3"/><path d="M-4-7v14M0-7v14M4-7v14"/></g><circle cx="24" cy="34" r="4"/><circle cx="48" cy="29" r="2.8"/><circle cx="48" cy="39" r="2.8"/>`,
      "In A, the controller waited for a discard. Feedback arrived at step 121. All three runs took over 30 seconds to move and still completed the task."],
    ["Conveyor matching", "Conveyor match", "Memory",
      `${belt}${glyph(box,"translate(66 25) scale(.9)")}<path d="M63 10H31c-14 0-14 18 0 18h11m-5-5 5 5-5 5"/>`,
      "The controller waited for a returning object. Each run issued a command within two seconds, took over 50 seconds to move and ultimately succeeded."]
  ].map(([name, title, sub, icon, note]) => ({ row: rows.find(r => r.name === name), title, sub, icon, note }));
  const icon = body => `<svg viewBox="0 0 96 56" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
  const columns = [
    ["id","Input"], ["group","Dimension"], ["dispatch","Dispatch"], ["target","Target"], ["motion","Motion"], ["success","Verdict"]
  ];
  const fields = Object.entries(runs);
  root.innerHTML = `
    <p class="sd-intro">Three runs share the same 54 RoboDojo inputs, one per configuration. The controller changed between runs. These development episodes are separate from the 6,300-episode evaluation.</p>
    <div class="sd-compare">
      <h3>When motion missed the deadline</h3>
      <p class="sd-caption">Select one of six cases where the original controller missed the five-second cutoff. All times are in seconds.</p>
      <div class="sd-picks" role="group" aria-label="Cases from Table 3">
        ${examples.map(({title, sub, icon: svg}, index) => `<button type="button" data-example="${index}" aria-pressed="false">${icon(svg)}<b>${title}</b><small>${sub}</small></button>`).join("")}
      </div>
      <div class="sd-trace" aria-live="polite" aria-atomic="true"></div>
      <p class="sd-caption sd-scope">Time starts at warm session creation. Motion requires a matching change in the command and measured state on the same coordinate. The simulator assigns the final verdict separately.</p>
    </div>
    <div class="sd-tools">
      <h3>All development inputs</h3>
      <button type="button" class="sd-download"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 2v10m-4-4 4 4 4-4M3 12v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4"/></svg> Export CSV</button>
    </div>
    <div class="sd-filters">
      <div role="group" aria-label="Development run" class="sd-runs">
        ${fields.map(([key,v]) => `<button type="button" data-run="${key}" aria-pressed="${key==='P'}">${key} · ${v}</button>`).join("")}
      </div>
      <label><span class="sd-sr">Dimension</span><select name="group"><option value="">All dimensions</option>${groups.map(g => `<option value="${g}">${groupName(g)} (${rows.filter(d=>d.group===g).length})</option>`).join("")}</select></label>
      <label><span class="sd-sr">First motion</span><select name="timing"><option value="">Any motion time</option><option value="early">Under 5 s</option><option value="late">5 s or later</option><option value="absent">No motion</option></select></label>
      <label><span class="sd-sr">Final verdict</span><select name="outcome"><option value="">All verdicts</option><option value="1">Pass</option><option value="0">Fail</option></select></label>
    </div>
    <div class="sd-counts" role="status" aria-atomic="true"></div>
    <div class="sd-grid" role="region" tabindex="0" aria-label="Timing and outcomes by input">
      <table>
        <caption class="sd-sr">Measured seconds from session start. Select a column heading to sort.</caption>
        <thead><tr>${columns.map(([key,name]) => `<th scope="col"><button type="button" data-sort="${key}">${name} <span aria-hidden="true">↕</span></button></th>`).join("")}</tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="sd-foot">
      <button type="button" class="sd-reset">Reset filters</button>
      <div class="sd-pages"><span></span><button type="button" aria-label="Previous page" data-page="-1">←</button><button type="button" aria-label="Next page" data-page="1">→</button></div>
    </div>
    <details class="sd-notes">
      <summary>How do the counts and percentiles work?</summary>
      <p>Input numbers follow the zero-based rows of the anonymized evidence tables. Each row is one configuration. B used observations from A. P used revised code across two sites. The runs share inputs but do not isolate a hardware or software effect.</p>
      <p>Dispatch marks the first command. Target marks the first qualifying target change. Motion marks the first qualifying feedback. All three times are in seconds. Missing motion fails the strict five-second cutoff and stays in the denominator. P95 uses observed motion times only, interpolating at 0.95 × (n − 1) in the sorted times, starting at index zero.</p>
      <p>Counts and CSV exports use the entire filtered selection across pages. The full-run score gives each of the five dimensions equal weight. Each generalization task has two configurations. The other tasks have one each. A simple total gives every configuration equal weight instead.</p>
    </details>`;

  function showCase(index) {
    root.querySelectorAll("[data-example]").forEach(el => el.setAttribute("aria-pressed", String(+el.dataset.example === index)));
    const {row, note} = examples[index];
    const end = Math.ceil(Math.max(6e6,...fields.map(([key]) => row[key].motion || 0))/1e6);
    const x = us => ((100 * us) / (1e6 * end)).toFixed(4) + "%";
    $(".sd-trace").innerHTML = `<div class="sd-line sd-head">
      <span>Run</span><div class="sd-track sd-axis" aria-hidden="true"><span>0</span><span style="left:${x(deadline)}">5 s</span><span>${end} s</span></div>
      <span class="sd-kd">Dispatch</span><span class="sd-kt">Target</span><span class="sd-km">Motion</span><span>Verdict</span></div>
      ${fields.map(([key,label])=>{
        const e = row[key];
        return `<div class="sd-line">
          <strong>${key}<span> · ${label}</span></strong>
          <div class="sd-track" aria-hidden="true">
            <i class="sd-span" style="left:${x(e.dispatch)};width:${x((e.motion ?? e.dispatch)-e.dispatch)}"></i>
            <i class="sd-deadline" style="left:${x(deadline)}"></i>
            <i class="sd-dispatch" style="left:${x(e.dispatch)}"></i>
            ${e.target == null ? "" : `<i class="sd-target" style="left:${x(e.target)}"></i><i class="sd-motion" style="left:${x(e.motion)}"></i>`}
          </div>
          <span>${toSec(e.dispatch)}</span><span>${toSec(e.target)}</span><span class="sd-fb">${toSec(e.motion)}</span><span>${verdict(e)}</span>
        </div>`;
      }).join("")}
      <p class="sd-note"><strong>${row.name} · #${rowId(row)}</strong> ${note}</p>`;
  }

  const filters = Object.fromEntries(Array.from(root.querySelectorAll("select"), s => [s.name, s]));
  const pageSize = 6;
  let run = "P", field = "id", order = 1, page = 0;
  let filtered = [];
  const current = r => r[run];
  const read = r => field === "group" || field === "id" ? r[field] : current(r)[field];
  function compare(a,b) {
    const aa = read(a), bb = read(b);
    if (aa === bb) return a.id - b.id;
    if (aa == null || bb == null) return aa == null ? 1 : -1;
    return order * (aa < bb ? -1 : 1);
  }
  function update() {
    const group = filters.group.value;
    const timing = filters.timing.value;
    const result = filters.outcome.value;
    const timingTest = {early, late:after, absent:e => e.motion == null}[timing];
    filtered = rows.filter(r => (!group || r.group === group)
      && (!timingTest || timingTest(current(r)))
      && (!result || current(r).success === +result)).sort(compare);
    const n = filtered.length;
    const timely = filtered.filter(r => early(current(r)));
    const won = filtered.filter(r => current(r).success).length;
    const both = timely.filter(r => current(r).success).length;
    const seen = filtered.filter(r => current(r).motion != null).length;
    const macro = mean(groups.map(g => mean(rows.filter(r => r.group === g).map(r => current(r).success))));
    const all = n === rows.length;
    const part = k => n ? `${k}<small> / ${n}</small>` : "—";
    const count = (label, value) => `<div><span>${label}</span><b>${value}</b></div>`;
    $(".sd-counts").innerHTML = [
      count("Task success",part(won)), count("Motion &lt; 5 s",part(timely.length)),
      count("Both",part(both)), count("Motion P95",seen ? `${toSec(p95(filtered,run))}<small> s</small>` : "—"),
      all ? count("Equal-weight success",`${(100*macro).toFixed(2)}%`) : count("Motion observed",part(seen))
    ].join("");
    const from = page * pageSize;
    const subset = filtered.slice(from,from + pageSize);
    $("tbody").innerHTML = subset.map(row => {
      const e = current(row);
      const time = (us, motion=false) => `<td${motion && !early(e) ? ' class="sd-late"' : ""} title="${us == null ? 'No qualifying event' : (us/1e6).toFixed(6)+' s'}">${us == null ? "Missing" : toSec(us) + " s"}</td>`;
      return `<tr><th scope="row">#${rowId(row)}${row.name ? " · "+row.name : ""}</th><td>${groupName(row.group)}</td>
        ${time(e.dispatch)}${time(e.target)}${time(e.motion,true)}<td>${verdict(e)}</td></tr>`;
    }).join("") || '<tr><td class="sd-empty" colspan="6">No matching inputs. Try a different filter.</td></tr>';
    root.querySelectorAll("[data-sort]").forEach(el => {
      const selected = el.dataset.sort === field;
      const header = el.parentElement;
      if (selected) header.setAttribute("aria-sort",order > 0 ? "ascending" : "descending");
      else header.removeAttribute("aria-sort");
      el.querySelector("span").textContent = selected ? (order > 0 ? "↑" : "↓") : "↕";
    });
    root.querySelectorAll("[data-run]").forEach(el => el.setAttribute("aria-pressed",String(el.dataset.run===run)));
    $(".sd-pages span").textContent = n ? `${from+1}–${from+subset.length} of ${n}` : "0 inputs";
    $('[data-page="-1"]').disabled = page === 0;
    $('[data-page="1"]').disabled = from + pageSize >= n;
    $(".sd-download").disabled = !n;
  }
  function exportRows() {
    const lines = [["input_index","case","dimension","run","dispatch_us","target_change_us","motion_us","motion_before_5s","task_success"]];
    filtered.forEach(r => {
      const e = current(r);
      lines.push([r.id,r.name,r.group,run,e.dispatch,e.target,e.motion,Number(early(e)),e.success]);
    });
    const csv = lines.map(line => line.map(v => `"${String(v ?? "").replace(/"/g,'""')}"`).join(",")).join("\r\n") + "\r\n";
    const url = URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = `AirDive-development-${run}-${filtered.length}.csv`;
    root.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  }

  root.addEventListener("change", () => { page = 0; update(); });
  root.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button || button.disabled) return;
    const d = button.dataset;
    if (d.example != null) { showCase(+d.example); return; }
    if (button.classList.contains("sd-download")) { exportRows(); return; }
    if (d.page != null) page += +d.page;
    else {
      page = 0;
      if (d.run) run = d.run;
      if (d.sort) {
        order = d.sort === field ? -order : 1;
        field = d.sort;
      }
      if (button.classList.contains("sd-reset")) {
        field = "id"; order = 1;
        Object.values(filters).forEach(el => { el.value = ""; });
      }
    }
    update();
  });
  showCase(0);
  update();
})();
