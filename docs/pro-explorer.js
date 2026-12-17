/* Inspect task-level counts without losing no-motion or failed episodes. */
(() => {
  'use strict';
  const get = s => document.querySelector('#pro-run ' + s);
  const data = window.AIRDIVE_PRO;
  const panel = get('#pr-panel');
  if (!panel) return;
  if (!data || data.rows.length !== 8000) {
    panel.textContent = 'Trial data unavailable. Open Protocol & data to check the four tables.';
    return;
  }
  const {axes, keys, families, rows} = data;
  const modes = [
    ['Success', 'Completed the task within its step budget', ([bits]) => bits & 1],
    ['Motion ≤100 ms + win', 'Moved 1 mm within 100 ms and eventually succeeded', ([bits]) => (bits & 9) === 9],
    ['20 s success', 'Completed the episode within 20 s including reset', ([bits]) => (bits & 17) === 17],
    ['No motion', 'Never reached 1 mm of displacement', ([, time]) => time === null],
    ['No task segment', 'No motion segment beyond camera clearance', ([bits]) => Boolean(bits & 4)]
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
                    axis:a, trials:rows.slice(first, first + 50)});
      }
    });
  });
  const buttons = cells.map(c => c.el);
  buttons.forEach((_, i) => controls(buttons, i, 10, v => {selected = v;}, detail));
  for (let i = 0; i < 50; i++) states.push(make('button', get('#pr-states'), padded(i)));
  states.forEach((_, i) => controls(states, i, 10, v => {state = v;}, inspect));

  function inspect() {
    const {trials, title} = cells[selected];
    const [bits, ms, seconds] = trials[state];
    const first = ms === null ? 'No motion' : 'First motion ' + ms.toFixed(2) + ' ms';
    const route = bits & 4 ? 'Ranking · no task segment' : (bits & 2 ? 'Model selection' : 'Rule selection');
    const line = get('#pr-detail');
    line.replaceChildren();
    const result = bits & 1 ? 'Success' : 'Failure';
    [title + '  ·  State ' + padded(state), result, first, seconds.toFixed(2) + ' s total', route]
      .forEach(label => make('span', line, label));
    states.forEach((b, i) => {
      b.tabIndex = i === state ? 0 : -1;
      b.setAttribute('aria-pressed', i === state);
    });
  }

  function detail() {
    const {trials, title, axis} = cells[selected];
    const times = trials.map(r => r[1]).filter(t => t !== null).sort((a,b) => a-b);
    const at = .95 * (times.length - 1), left = Math.floor(at), right = Math.ceil(at);
    const p95 = times.length ? (times[left] + (at-left)*(times[right]-times[left])).toFixed(2) + ' ms' : '—';
    get('#pr-name').textContent = title;
    get('#pr-summary').textContent = count(trials, modes[0][2]) + ' solved  ·  ' +
      (50 - times.length) + ' without motion  ·  P95 ' + p95;
    get('#pr-csv').href = 'https://github.com/modaxiansheng/AirDive/blob/main/results/pro-' + keys[axis] + '.csv';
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
    panel.classList.toggle('pr-failure', mode >= 3);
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
