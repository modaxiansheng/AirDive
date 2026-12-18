/* Inspect task-level counts without losing no-motion or failed episodes. */
(() => {
  'use strict';
  const get = s => document.querySelector('#pro-run ' + s);
  const data = window.AIRDIVE_PRO;
  const rows = window.AIRDIVE_PRO_JOINT;
  const panel = get('#pr-panel');
  if (!panel) return;
  if (!data || data.rows.length !== 8000 || rows?.length !== 8000 ||
      rows.some(([flags], i) => (flags >> 5) !== (data.rows[i][0] & 1))) {
    panel.textContent = 'Trial data unavailable. Open Protocol & data to check the four tables.';
    return;
  }
  const {axes, families} = data;
  const modes = [
    ['Joint', 'Joint controller successes', ([bits]) => bits & 1],
    ['Original', 'Original controller successes', ([bits]) => (bits >> 5) & 1],
    ['Recovered', 'Original failed, joint succeeded', ([bits]) => (bits & 33) === 1],
    ['Lost', 'Original succeeded, joint failed', ([bits]) => (bits & 33) === 32],
    ['Motion ≤100 ms + win', 'Joint moved 1 mm within 100 ms and succeeded', ([bits]) => (bits & 9) === 9],
    ['20 s success', 'Joint succeeded within 20 s including reset', ([bits]) => (bits & 17) === 17],
    ['No motion', 'Joint never reached 1 mm of displacement', ([, time]) => time === null],
    ['No progress', 'Joint never moved 1 mm closer to a task waypoint', ([bits]) => Boolean(bits & 4)]
  ];
  const make = (tag, parent, text) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    parent.appendChild(el);
    return el;
  };
  const cells = [], states = [];
  const count = (list, test) => list.reduce((n, row) => n + Number(test(row)), 0);
  const padded = i => String(i).padStart(2, '0');
  function controls(nodes, index, step, fn, redraw) {
    const button = nodes[index];
    button.addEventListener('click', () => {fn(index); redraw();});
    button.addEventListener('keydown', ev => {
      const offset = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-step, ArrowDown:step}[ev.key];
      if (offset === undefined) return;
      ev.preventDefault();
      const next = Math.min(nodes.length - 1, Math.max(index + offset, 0));
      fn(next);
      redraw();
      nodes[next].focus();
    });
  }

  let mode = 0, selected = 10, state = 0;
  const tabs = modes.map(([name]) => make('button', get('.pr-modes'), name));
  tabs.forEach((_, i) => controls(tabs, i, 1, v => {mode = v;}, render));
  families.forEach((family, f) => {
    const grid = make('div', get('.pr-matrix'));
    make('strong', grid, family);
    for (let t = 0; t < 10; t++) make('span', grid, padded(t));
    axes.forEach((axis, a) => {
      make('span', grid, axis);
      for (let t = 0; t < 10; t++) {
        const first = ((a * 4 + f) * 10 + t) * 50;
        cells.push({el:make('button', grid), title:family + ' ' + padded(t) + '  /  ' + axis,
                    first, trials:rows.slice(first, first + 50)});
      }
    });
  });
  const buttons = cells.map(c => c.el);
  buttons.forEach((_, i) => controls(buttons, i, 10, v => {selected = v;}, detail));
  for (let i = 0; i < 50; i++) states.push(make('button', get('#pr-states'), padded(i)));
  states.forEach((_, i) => controls(states, i, 10, v => {state = v;}, inspect));

  function inspect() {
    const {trials, title, first:offset} = cells[selected];
    const [bits, ms, seconds, progress] = trials[state];
    const [ref, oldMs, oldSeconds] = data.rows[offset + state];
    const motion = t => t === null ? 'no motion' : t.toFixed(2) + ' ms';
    const outcome = flags => flags & 1 ? 'success' : 'failure';
    const route = bits & 2 ? 'Used model ranking' : 'Dispatched without ranking';
    const line = get('#pr-detail');
    line.replaceChildren();
    make('strong', line, title + '  ·  State ' + padded(state));
    for (const [name, result, t, total] of [['Original', ref, oldMs, oldSeconds], ['Joint', bits, ms, seconds]]) {
      const entry = make('div', line);
      make('b', entry, name);
      make('span', entry, outcome(result));
      make('span', entry, motion(t));
      make('span', entry, total.toFixed(2) + ' s total');
    }
    make('small', line, 'Joint  ·  ' + route + '  ·  ' + (progress === null ?
      'No task progress' : 'Task progress ' + progress.toFixed(2) + ' ms'));
    states.forEach((b, i) => {
      b.tabIndex = i === state ? 0 : -1;
      b.setAttribute('aria-pressed', i === state);
    });
  }

  function detail() {
    const {trials, title} = cells[selected];
    const times = trials.map(r => r[1]).filter(t => t !== null).sort((a,b) => a-b);
    const at = .95 * (times.length - 1), left = Math.floor(at), right = Math.ceil(at);
    const p95 = times.length ? (times[left] + (at-left)*(times[right]-times[left])).toFixed(2) + ' ms' : '—';
    get('#pr-name').textContent = title;
    get('#pr-summary').textContent = count(trials, modes[1][2]) + ' → ' + count(trials, modes[0][2]) +
      ' solved  ·  Joint P95 ' + p95;
    get('#pr-csv').href = 'https://github.com/modaxiansheng/AirDive/blob/main/results/checkpoint/pro-joint.csv';
    get('#pr-csv').textContent = 'Paired CSV ↗';
    buttons.forEach((b, i) => {
      b.tabIndex = i === selected ? 0 : -1;
      b.setAttribute('aria-pressed', i === selected);
    });
    states.forEach((b, i) => {
      const hit = Boolean(modes[mode][2](trials[i]));
      b.classList.toggle('pr-hit', hit);
      b.setAttribute('aria-label', 'State ' + i + ', ' + modes[mode][0] + (hit ? ' yes' : ' no'));
    });
    inspect();
  }

  function render() {
    const [name, description, test] = modes[mode];
    panel.classList.toggle('pr-failure', mode === 3 || mode >= 6);
    tabs.forEach((b, i) => b.setAttribute('aria-pressed', i === mode));
    get('#pr-hint').textContent = description + '  ·  count per 50';
    get('#pr-total').textContent = count(rows, test).toLocaleString('en-US') + ' / 8,000';
    cells.forEach(({el, title, trials}) => {
      const n = count(trials, test);
      el.textContent = n;
      el.style.setProperty('--intensity', n * 2 + '%');
      el.classList.toggle('pr-high', n >= 24);
      el.setAttribute('aria-label', title + ', ' + name + ', ' + n + ' of 50');
    });
    detail();
  }
  render();
})();
