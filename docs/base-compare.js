/* Offline Base comparison. Each deadline rate keeps the entire selected input set. */
(() => {
  'use strict';
  const panel = document.getElementById('bc-panel');
  if (!panel) return;
  const get = selector => panel.querySelector(selector);
  const rows = window.AIRDIVE_BASE_PAIRED;
  const versions = ['Original', 'Pose', 'Joint'];
  const suites = ['Spatial', 'Object', 'Goal', 'Long'];
  const colors = ['var(--rust)', 'var(--cool)', 'var(--bright)'];
  const wins = (row, v) => (row[1] >> v) & 1;
  const diff = row => wins(row, 2) - wins(row, 0);
  const n = x => x.toLocaleString('en-US');
  const pad = x => String(x).padStart(2, '0');
  const label = row => suites[Math.floor(row[0] / 500)] + ' ' + pad(Math.floor(row[0] / 50) % 10);
  const valid = (r, i) => Array.isArray(r) && r.length === 13 && r[0] === i &&
    Number.isInteger(r[1]) && r[1] >= 0 && r[1] < 8 &&
    r.slice(2, 7).every(t => t === null || (Number.isFinite(t) && t >= 0)) &&
    r.slice(7, 10).every(t => Number.isFinite(t) && t > 0) &&
    r.slice(10).every(t => Number.isFinite(t) && t >= 0 && (t > 0) === (r[10] > 0));
  if (!Array.isArray(rows) || rows.length !== 2000 || !rows.every(valid) ||
      rows.filter(r => diff(r) === 1).length !== 65 || rows.filter(r => diff(r) === -1).length !== 3 ||
      [1843, 1844, 1905].some((count, i) => rows.filter(r => wins(r, i)).length !== count)) {
    panel.setAttribute('role', 'alert');
    panel.textContent = 'The comparison could not be verified. Check the paired CSV and reload the page.';
    return;
  }
  const clocks = [
    {max:500, step:5, cut:100, time:(r, i) => r[2+i],
      hint:'First motion is 1 mm of displacement from the starting pose. It can include holding drift or clearing the view.'},
    {max:2000, step:5, cut:100, time:(r, i) => i ? r[4+i] : null,
      hint:'Progress requires moving 1 mm closer to a task waypoint. Holds and view clearing are excluded. The original run has no comparable measurement.'},
    {max:25, step:0.1, cut:20, time:(r, i) => r[7+i],
      hint:'Full time includes the environment reset and waiting for the model response, even if the controller moved first. Process startup is separate.'},
    {max:25, step:0.1, cut:20, time:(r, i) => r[7+i] + r[10+i],
      hint:'Full time plus process startup, charged only to the first trial of each shard and stage. Each run had 14 starts across all suites.'}
  ];
  const graph = get('#bc-graph'), cut = get('#bc-cut'), suite = get('#bc-suite');
  const tabs = Array.from(panel.querySelectorAll('.bc-tabs button'));
  const pct = (x, total) => (100 * x / total).toFixed(2) + '%';
  const make = (tag, root, text) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    root.appendChild(el);
    return el;
  };
  const quantile = sorted => {
    if (!sorted.length) return null;
    const x = .95 * (sorted.length - 1), a = Math.floor(x);
    return sorted[a] + (x - a) * (sorted[Math.ceil(x)] - sorted[a]);
  };
  const byValue = (a,b) => a - b;
  let mode = 0, sample, series;
  const unit = () => mode < 2 ? ' ms' : ' s';
  function metric(row, v) {
    const t = clocks[mode].time(row, v);
    if (mode === 1 && v === 0) return 'unrecorded';
    return t === null ? 'missing' : t.toFixed(2) + unit();
  }

  function deadline() {
    const t = Number(cut.value);
    clocks[mode].cut = t;
    const value = t / clocks[mode].max * 100 + '%';
    cut.style.setProperty('--value', value);
    get('.bc-pointer').style.left = value;
    get('#bc-time').textContent = n(t) + unit();
    cut.setAttribute('aria-valuetext', n(t) + unit());
    const body = get('#bc-rows');
    body.replaceChildren();
    series.forEach(({times, solved}, i) => {
      const tr = make('tr', body);
      tr.style.setProperty('--line-color', colors[i]);
      make('th', tr, versions[i]).scope = 'row';
      const q = quantile(times);
      const missing = mode === 1 && i === 0;
      const cell = make('td', tr, q === null ? '—' : q.toFixed(2) + unit());
      make('small', cell, missing ? 'Unrecorded' : n(sample.length - times.length) + ' missing');
      const hits = solved.filter(x => x <= t).length;
      const rate = make('td', tr, missing ? '—' : pct(hits, sample.length));
      make('small', rate, missing ? 'Unavailable' : n(hits) + ' / ' + n(sample.length));
    });
  }

  function draw() {
    const {max, step, cut:initial, time, hint} = clocks[mode];
    const family = Number(suite.value);
    sample = rows.filter(r => family === -1 || Math.floor(r[0] / 500) === family);
    tabs.forEach((el, i) => el.setAttribute('aria-pressed', i === mode));
    get('#bc-help').textContent = hint;
    const svg = get('svg');
    svg.replaceChildren();
    series = versions.map((name, i) => {
      const times = sample.map(r => time(r, i)).filter(t => t !== null).sort(byValue);
      const solved = sample.filter(r => wins(r, i)).map(r => time(r, i)).filter(t => t !== null).sort(byValue);
      if (times.length) {
        let d = 'M0 400';
        solved.forEach((t, k) => {
          if (t <= max) d += 'H' + (1000 * t / max).toFixed(3) + 'V' + (400 - 400 * (k+1) / sample.length).toFixed(3);
        });
        const path = document.createElementNS(svg.namespaceURI, 'path');
        path.style.setProperty('--line-color', colors[i]);
        path.setAttribute('d', d + 'H1000');
        if (i < 2) path.setAttribute('stroke-dasharray', i ? '6 4' : '2 3');
        // Put the dashed traces above the solid line when the results overlap.
        svg.prepend(path);
      }
      return {times, solved};
    });
    const ticks = get('#bc-ticks');
    ticks.replaceChildren();
    for (let i = 0; i <= 5; i++) make('span', ticks, n(i * max / 5) + (i === 5 ? unit() : ''));
    cut.min = 0;
    cut.max = max;
    cut.step = step;
    cut.value = initial;
    deadline();
    inspect(selected);
  }
  function choose(modeIndex) {
    mode = modeIndex;
    draw();
  }

  const entries = [];
  for (let i = 0; i < rows.length; i += 50) {
    const trials = rows.slice(i, i + 50);
    const net = trials.reduce((sum, row) => sum + diff(row), 0);
    if (net > 0) entries.push({trials, net});
  }
  entries.sort((a,b) => b.net - a.net);
  entries.push(...rows.filter(r => diff(r) < 0).map(r => ({trials:[r], net:-1})));
  let selected = 0;
  function inspect(i) {
    selected = i;
    entries.forEach(({button}, k) => button.setAttribute('aria-pressed', k === i));
    const {trials, net} = entries[i];
    const focus = get('#bc-focus');
    const title = label(trials[0]);
    const gain = trials.filter(r => diff(r) === 1).length;
    const loss = trials.filter(r => diff(r) === -1).length;
    focus.replaceChildren();
    if (net > 0) {
      make('b', focus, title + ' · ' + gain + ' gained, ' + loss + ' lost');
      versions.forEach((name, v) => make('span', focus, name + ' ' + trials.filter(r => wins(r, v)).length + '/50'));
    } else {
      const r = trials[0];
      make('b', focus, title + ' · State ' + pad(r[0] % 50) + ' · ' + tabs[mode].textContent);
      versions.forEach((name, v) => make('span', focus,
        name + ' ' + (wins(r,v) ? 'win' : 'loss') + ' · ' + metric(r,v)));
    }
  }
  entries.forEach((entry, i) => {
    const {trials, net} = entry;
    const row = trials[0];
    const b = make('button', get(net > 0 ? '#bc-gains' : '#bc-losses'));
    b.type = 'button';
    b.textContent = label(row);
    if (net > 0) {
      const total = v => trials.filter(r => wins(r,v)).length;
      make('span', b, total(0) + ' → ' + total(2) + ' wins');
      make('b', b, '+' + net);
    } else {
      make('span', b, 'State ' + pad(row[0] % 50));
      make('b', b, 'Win → loss');
    }
    entry.button = b;
    b.addEventListener('click', () => inspect(i));
  });
  tabs.forEach((b, i) => b.addEventListener('click', () => choose(i)));
  suite.addEventListener('change', draw);
  cut.addEventListener('input', deadline);
  graph.addEventListener('click', event => {
    const box = graph.getBoundingClientRect();
    cut.value = clocks[mode].max * (event.clientX - box.left) / box.width;
    deadline();
  });
  draw();
})();
