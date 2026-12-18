/* Show the registered runs in source order. Never pool versions or infer missing timings. */
(() => {
  'use strict';
  const root = document.getElementById('checkpoint');
  const panel = root?.querySelector('#cp-panel');
  const stamp = root?.querySelector('#cp-date');
  if (!panel || !stamp) throw new Error('The checkpoint section is incomplete.');

  function fail(message) {
    panel.setAttribute('role', 'alert');
    panel.textContent = 'The benchmark snapshot could not be displayed. ' + message;
    throw new Error('AirDive checkpoint. ' + message);
  }

  const snapshot = window.AIRDIVE_CHECKPOINT;
  const ids = new Set(['base', 'pro', 'plus', 'libero90', 'robotwin', 'casa', 'dojo']);
  const status = new Map([['met', 'Target met'], ['latency', 'P95 above goal'], ['provisional', 'Provisional'], ['below', 'Below target']]);
  const text = x => typeof x === 'string' && x.trim().length > 0;
  const count = x => Number.isSafeInteger(x) && x >= 0;
  const measurement = x => x === null || (Number.isFinite(x) && x >= 0);

  if (!snapshot || !text(snapshot.as_of) || !Array.isArray(snapshot.rows) || snapshot.rows.length !== ids.size) {
    fail('Expected a dated snapshot with seven runs.');
  }
  for (const [index, r] of snapshot.rows.entries()) {
    if (!r || !ids.delete(r.id) || !status.has(r.status) ||
        ![r.name, r.label, r.version].every(text) || typeof r.note !== 'string' ||
        ![r.wins, r.scored, r.planned].every(count) || r.wins > r.scored || r.scored > r.planned ||
        !measurement(r.target) || r.target > 100 || !measurement(r.p95_ms)) {
      fail('Check the fields and trial counts in row ' + (index + 1) + '.');
    }
  }

  const num = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
  const dec = new Intl.NumberFormat('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
  const fmt = n => num.format(n);
  const ratio = (a, b) => b > 0 ? (100 * a / b) : null;
  const percent = x => x === null ? '—' : dec.format(x) + '%';
  function add(parent, tag, cls, value) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (value !== undefined) el.textContent = value;
    parent.append(el);
    return el;
  }
  function button(parent, cls, value) {
    const el = add(parent, 'button', cls, value);
    el.type = 'button';
    return el;
  }

  panel.replaceChildren();
  stamp.textContent = 'As of ' + snapshot.as_of;
  const toolbar = add(panel, 'div', 'cp-toolbar');
  const modes = add(toolbar, 'div', 'cp-modes');
  modes.setAttribute('role', 'group');
  modes.setAttribute('aria-label', 'Measure shown by the bars');
  const success = button(modes, '', 'Success rate');
  const coverage = button(modes, '', 'Coverage');
  const legend = add(toolbar, 'div', 'cp-legend');
  legend.setAttribute('aria-live', 'polite');
  const all = button(toolbar, 'cp-all', 'Show all notes');
  const head = add(panel, 'div', 'cp-line cp-heading');
  head.setAttribute('aria-hidden', 'true');
  add(head, 'span', '', 'Run / version');
  const axis = add(head, 'span', 'cp-axis');
  for (const value of ['0%', '50%', '100%']) add(axis, 'span', '', value);
  for (const title of ['Wins / scored', 'First motion P95', 'Run status']) add(head, 'span', '', title);

  const charts = snapshot.rows.map(r => {
    const row = add(panel, 'details', 'cp-row');
    row.id = 'cp-' + r.id;
    const summary = add(row, 'summary', 'cp-line');
    const run = add(summary, 'span', 'cp-run');
    add(run, 'b', '', r.name);
    add(run, 'span', 'cp-scope', r.label);
    add(run, 'span', 'cp-version', r.version);

    const metric = add(summary, 'span', 'cp-metric');
    const track = add(metric, 'span', 'cp-track');
    track.setAttribute('aria-hidden', 'true');
    const bar = add(track, 'span', 'cp-fill');
    if (r.target !== null) {
      const mark = add(track, 'span', 'cp-target');
      mark.style.left = r.target + '%';
    }
    const result = add(metric, 'span', 'cp-rate');
    const runs = add(summary, 'span', 'cp-counts');
    add(runs, 'b', '', fmt(r.wins) + ' / ' + fmt(r.scored));
    add(runs, 'span', '', fmt(r.planned) + ' planned');
    const latency = r.p95_ms === null ? 'Unreported' : dec.format(r.p95_ms) + ' ms';
    const clock = add(summary, 'span', 'cp-latency');
    add(clock, 'span', 'cp-mobile', 'Motion P95');
    add(clock, 'b', '', latency);

    const verdict = add(summary, 'span', 'cp-status cp-' + r.status);
    const state = r.target === null && r.status === 'below' ? 'Low success' : status.get(r.status);
    add(verdict, 'b', '', state);
    add(verdict, 'span', '', r.target === null ? 'No target' : r.target + '% target');
    add(summary, 'span', 'cp-toggle').setAttribute('aria-hidden', 'true');

    const info = add(row, 'div', 'cp-info');
    if (r.note.trim()) add(info, 'p', '', r.note);
    if (r.id === 'plus' || r.id === 'dojo') {
      const plus = r.id === 'plus';
      const link = add(info, 'a', 'under', plus ? 'Compare all 280 Joint trials ↗' : 'Review the nine additional trials ↗');
      link.href = 'https://github.com/modaxiansheng/AirDive/blob/main/results/' +
        (plus ? 'plus-completion.md' : 'dojo-extensions.md');
    }
    if (r.id === 'dojo') {
      const link = add(info, 'a', 'under', 'Number-card study ↗');
      link.href = 'https://github.com/modaxiansheng/AirDive/blob/main/docs/dojo-number.md';
    }
    const outcome = ratio(r.wins, r.scored);
    const fraction = ratio(r.scored, r.planned);
    const scope = [
      outcome === null ? 'No trials scored' : percent(outcome) + ' success',
      fmt(r.scored) + ' of ' + fmt(r.planned) + ' planned trials scored',
      fmt(r.scored - r.wins) + ' scored without success',
      fmt(r.planned - r.scored) + ' unscored'
    ];
    add(info, 'p', 'cp-outcome', scope.join(' · '));
    const label = [r.name, r.label, r.version, fmt(r.wins) + ' wins in ' + fmt(r.scored) +
      ' scored trials', fmt(r.planned) + ' planned', 'First motion P95 ' + latency,
      state, r.target === null ? 'No target' : 'Target ' + r.target + '%'];
    return {row, summary, result, bar, outcome, fraction, label};
  });

  function show(isCoverage) {
    panel.classList.toggle('cp-coverage', isCoverage);
    coverage.setAttribute('aria-pressed', String(isCoverage));
    success.setAttribute('aria-pressed', String(!isCoverage));
    legend.textContent = isCoverage ? 'Coverage shows scored trials as a share of the plan.'
      : 'Success uses scored trials. A tick marks the target.';
    for (const c of charts) {
      const value = isCoverage ? c.fraction : c.outcome;
      c.bar.style.width = (value ?? 0) + '%';
      c.result.textContent = percent(value);
      c.summary.setAttribute('aria-label', [...c.label, (isCoverage ? 'Coverage ' : 'Success rate ') +
        (value === null ? 'unavailable' : percent(value))].join(', '));
    }
  }

  success.addEventListener('click', () => show(false));
  coverage.addEventListener('click', () => show(true));
  const expanded = () => charts.every(c => c.row.open);
  const update = () => { all.textContent = expanded() ? 'Hide all notes' : 'Show all notes'; };
  all.addEventListener('click', () => {
    const open = !expanded();
    for (const c of charts) c.row.open = open;
    update();
  });
  charts.forEach(({row, summary}, i) => {
    row.addEventListener('toggle', update);
    summary.addEventListener('keydown', e => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const last = charts.length - 1;
      const next = {ArrowUp: Math.max(i - 1, 0), ArrowDown: Math.min(i + 1, last), Home: 0, End: last}[e.key];
      if (!Number.isInteger(next)) return;
      e.preventDefault();
      charts[next].summary.focus();
    });
  });
  show(false);
})();
