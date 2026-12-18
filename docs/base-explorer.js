/* The complete LIBERO Base run has a separate source and denominator. */
(() => {
  'use strict';
  const root = document.getElementById('base-run');
  if (!root) return;
  const data = window.AIRDIVE_BASE;
  const states = 50, tasks = 10, size = states * tasks;
  const validTime = n => n === null || (Number.isFinite(n) && n >= 0);
  const binary = n => n === 0 || n === 1;
  const validRow = (r, i) => Array.isArray(r) && r.length === 9 &&
    r[0] === Math.floor(i / size) && r[1] === Math.floor(i / states) % tasks &&
    r[2] === i % states && binary(r[3]) && validTime(r[4]) && binary(r[5]) &&
    validTime(r[6]) && Number.isFinite(r[7]) && r[7] >= 0 && binary(r[8]) && !(r[3] && r[8]);
  if (!data || !Array.isArray(data.suites) || data.suites.join('|') !== 'Spatial|Object|Goal|Long' ||
      !Array.isArray(data.rows) || data.rows.length !== 4 * size || !data.rows.every(validRow)) {
    root.textContent = 'The complete LIBERO Base results could not be verified.';
    return;
  }

  const {suites, rows} = data;
  const show = n => n.toLocaleString('en-US');
  const pct = (n, total) => (100 * n / total).toFixed(2) + '%';
  const ms = n => n === null ? 'Unrecorded' : n.toFixed(2) + ' ms';
  const pad = n => String(n).padStart(2, '0');
  const outcome = r => r[3] ? 'Success' : r[8] ? 'Failure · step budget reached' : 'Failure';
  const title = r => suites[r[0]] + ' · Task ' + pad(r[1]) + ' · State ' + pad(r[2]);
  const late = r => r[4] !== null && r[4] > 100;
  const groups = [
    ['all', 'All trials', () => true],
    ['success', 'Success', r => r[3] === 1],
    ['failure', 'Failure', r => !r[3]],
    ['budget', 'Step budget reached', r => r[8] === 1],
    ['still', 'No motion', r => r[4] === null],
    ['late', 'Over 100 ms', late],
    ['model', 'Model choice', r => r[5] === 1]
  ];
  function quantile(values, p) {
    if (!values.length) return null;
    const k = p * (values.length - 1), i = Math.floor(k);
    return values[i] + (values[Math.ceil(k)] - values[i]) * (k - i);
  }
  function summary(sample) {
    const times = sample.map(r => r[4]).filter(t => t !== null).sort((a, b) => a - b);
    const wins = sample.filter(r => r[3]).length;
    const fastWins = sample.filter(r => r[3] && r[4] !== null && r[4] <= 100).length;
    return {
      n: sample.length, wins, fastWins, reached: times.length,
      p50: quantile(times, .5), p95: quantile(times, .95),
      ranked: sample.filter(r => r[5]).length
    };
  }
  const reports = [rows, ...suites.map((_, i) => rows.slice(i * size, (i + 1) * size))].map(summary);

  root.setAttribute('aria-labelledby', 'be-title');
  root.innerHTML = `
    <div class="eyebrow"><i></i> 03 &nbsp; LIBERO BASE &nbsp; / &nbsp; ORIGINAL RUN</div>
    <div class="head">
      <h2 id="be-title">40 tasks, 2,000 trials</h2>
      <a class="under" href="https://github.com/modaxiansheng/AirDive/blob/main/results/base-2000.csv">Trial data · CSV ↗</a>
    </div>
    <p class="lead">Each row shows one task across 50 initial states. Choose a suite, then select a cell to inspect the outcome and timing.</p>
    <div class="be-panel">
      <div class="be-suites" role="group" aria-label="LIBERO Base suite"></div>
      <div class="be-stats" aria-live="polite"></div>
      <div class="be-filters" role="group" aria-label="Highlight trials by outcome or timing"></div>
      <div class="be-viewport" tabindex="-1">
        <div class="be-grid" role="group" aria-label="Task rows by initial state" aria-describedby="be-help"></div>
      </div>
      <div class="be-inspector">
        <div class="be-pager">
          <button type="button" data-step="-1" aria-label="Previous matching trial">←</button>
          <button type="button" data-step="1" aria-label="Next matching trial">→</button>
        </div>
        <div class="be-detail" aria-live="polite" aria-atomic="true"></div>
      </div>
    </div>
    <p id="be-help" class="note">Highlight a category to step through matching trials. Suite totals stay fixed. Failures include trials that reached the step budget. A dot marks first motion after 100 ms. Stripes mark trials without a measured 1 mm displacement.</p>
    <details class="be-method"><summary>How to read the timing</summary>
      <p>First motion is the earliest measured displacement of at least 1 mm. It can include a motion to clear the camera or drift while waiting. Percentiles use only trials with a recorded displacement. The 100 ms success metric includes every trial in the denominator.</p>
      <p>The first task command excludes camera clearing and can precede measured motion. An unrecorded command has no timestamp. The model ranks skills in parallel. The detail panel shows whether its ranking selected the skill. Episode time includes environment setup and the model reply.</p>
      <p>Task and state numbers start at zero. Use the arrow keys to move between cells. Home and End go to the first and last matching state in a row.</p>
    </details>`;

  const find = selector => root.querySelector(selector);
  const tabs = find('.be-suites'), stats = find('.be-stats'), filters = find('.be-filters');
  const scroller = find('.be-viewport'), grid = find('.be-grid'), detail = find('.be-detail');
  let selected = null, visible = [], matching = [], buttons = new Map();
  const label = (key, value, hint) => `<div><span>${key}</span><b>${value}</b><small>${hint}</small></div>`;
  tabs.innerHTML = ['All suites', ...suites].map((name, i) =>
    `<button type="button" data-suite="${i}">${name}<span>${pct(reports[i].wins, reports[i].n)}</span></button>`).join('');

  function inspect(index, reveal) {
    const cell = buttons.get(index);
    if (!cell || cell.disabled) return;
    const previous = buttons.get(selected);
    if (previous) {
      previous.tabIndex = -1;
      previous.setAttribute('aria-pressed', 'false');
      previous.parentElement.classList.remove('be-active');
    }
    const axis = grid.firstElementChild;
    if (previous) {
      const state = selected % states, tick = axis.children[state + 1];
      tick.classList.remove('be-tick');
      tick.textContent = state % 5 === 0 || state === states - 1 ? pad(state) : '';
    }
    const tick = axis.children[index % states + 1];
    tick.classList.add('be-tick');
    tick.textContent = pad(index % states);
    selected = index;
    const r = rows[index];
    cell.tabIndex = 0;
    cell.setAttribute('aria-pressed', 'true');
    cell.parentElement.classList.add('be-active');
    detail.innerHTML = `
      <div class="be-id"><span>${title(r)}</span><b class="${r[3] ? 'be-win' : 'be-loss'}">${outcome(r)}</b></div>
      <div><span>First motion</span><b>${r[4] === null ? 'No motion' : ms(r[4])}</b></div>
      <div><span>First task command</span><b>${ms(r[6])}</b></div>
      <div><span>Skill selection</span><b>${r[5] ? 'Model ranking' : 'Geometry rule'}</b></div>
      <div><span>Episode time</span><b>${r[7].toFixed(2)} s</b></div>`;
    if (reveal) {
      const outer = scroller.getBoundingClientRect(), box = cell.getBoundingClientRect();
      const left = outer.left + grid.firstElementChild.firstElementChild.offsetWidth + 5;
      const top = outer.top + grid.firstElementChild.offsetHeight + 4;
      if (box.left < left) scroller.scrollLeft -= left - box.left;
      else if (box.right > outer.right - 6) scroller.scrollLeft += box.right - outer.right + 6;
      if (box.top < top) scroller.scrollTop -= top - box.top;
      else if (box.bottom > outer.bottom - 6) scroller.scrollTop += box.bottom - outer.bottom + 6;
    }
  }

  function highlight(index) {
    const filter = index;
    matching = visible.filter(i => groups[filter][2](rows[i]));
    [...filters.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === filter)));
    for (const [i, cell] of buttons) cell.disabled = !groups[filter][2](rows[i]);
    inspect(matching.includes(selected) ? selected : matching[0], true);
    root.querySelectorAll('[data-step]').forEach(b => { b.disabled = matching.length < 2; });
  }

  function render(index) {
    const suite = index;
    const first = suite ? (suite - 1) * size : 0;
    const s = reports[suite];
    visible = Array.from({length: s.n}, (_, i) => i + first);
    [...tabs.children].forEach((tab, i) => tab.setAttribute('aria-pressed', String(i === suite)));
    stats.innerHTML =
      label('Success rate', pct(s.wins, s.n), show(s.wins) + ' of ' + show(s.n) + ' trials') +
      label('First motion · P95', ms(s.p95), 'P50 ' + ms(s.p50) + ' · n = ' + show(s.reached)) +
      label('Success with start ≤100 ms', pct(s.fastWins, s.n), show(s.fastWins) + ' of ' + show(s.n) + ' trials') +
      label('Model selected the skill', show(s.ranked), 'of ' + show(s.n) + ' trials');
    filters.innerHTML = groups.map(([key, name, test], i) => {
      const n = visible.filter(j => test(rows[j])).length;
      return `<button type="button" data-filter="${i}" ${n ? '' : 'disabled'}>${
        i && key !== 'model' ? '<span aria-hidden="true" class="be-mark be-' + key + '"></span>' : ''
      }${name} <b>${show(n)}</b></button>`;
    }).join('');
    let markup = '<div class="be-row be-axis" aria-hidden="true"><div>Task / State →</div>';
    for (let e = 0; e < states; e++) markup += '<span>' + (e % 5 === 0 || e === 49 ? pad(e) : '') + '</span>';
    markup += '</div>';
    for (let i = first; i < first + s.n; i += states) {
      const sample = rows.slice(i, i + states), row = sample[0];
      const name = suites[row[0]] + ' ' + pad(row[1]);
      const wins = sample.filter(r => r[3]).length;
      markup += `<div class="be-row ${row[1] === 0 ? 'be-start' : ''}" role="group" aria-label="${name}, ${wins} successes out of 50"><div>${name}<span>${2 * wins}%</span></div>`;
      sample.forEach((r, e) => {
        const style = [r[3] ? 'be-success' : 'be-failure', r[8] && 'be-budget',
          r[4] === null && 'be-still', late(r) && 'be-late'].filter(Boolean).join(' ');
        const description = title(r) + ' · ' + outcome(r) + ' · ' + (r[4] === null ? 'No motion' : ms(r[4]));
        markup += `<button type="button" aria-label="${description}" title="${description}" tabindex="-1" data-cell="${i + e}" class="be-cell ${style}" aria-pressed="false"></button>`;
      });
      markup += '</div>';
    }
    grid.innerHTML = markup;
    buttons = new Map([...grid.querySelectorAll('[data-cell]')].map(b => [Number(b.dataset.cell), b]));
    scroller.scrollTop = scroller.scrollLeft = 0;
    selected = null;
    highlight(0);
  }

  root.addEventListener('click', event => {
    const b = event.target.closest('button');
    if (!b || b.disabled) return;
    const d = b.dataset;
    if (d.suite !== undefined) render(Number(d.suite));
    if (d.filter !== undefined) highlight(Number(d.filter));
    if (d.cell !== undefined) inspect(Number(d.cell), true);
    if (d.step !== undefined) {
      const j = (matching.indexOf(selected) + Number(d.step) + matching.length) % matching.length;
      inspect(matching[j], true);
    }
  });
  grid.addEventListener('focusin', event => {
    const key = event.target.dataset.cell;
    if (key !== undefined && Number(key) !== selected) inspect(Number(key), true);
  });
  grid.addEventListener('keydown', event => {
    if (event.target.dataset.cell === undefined) return;
    const j = matching.indexOf(selected);
    const row = Math.floor(selected / states);
    const inRow = matching.filter(i => Math.floor(i / states) === row);
    let next;
    switch (event.key) {
      case 'ArrowRight': next = matching[j + 1]; break;
      case 'ArrowLeft': next = matching[j - 1]; break;
      case 'Home': next = event.ctrlKey ? matching[0] : inRow[0]; break;
      case 'End': next = event.ctrlKey ? matching[matching.length - 1] : inRow[inRow.length - 1]; break;
      case 'ArrowDown':
      case 'ArrowUp': {
        const sign = event.key === 'ArrowDown' ? 1 : -1;
        const choices = matching.filter(i => sign * (Math.floor(i / states) - row) > 0);
        const distance = i => Math.abs(Math.floor(i / states) - row) * states + Math.abs(i % states - selected % states);
        next = choices.reduce((best, i) => best === undefined || distance(i) < distance(best) ? i : best, undefined);
        break;
      }
      default: return;
    }
    event.preventDefault();
    if (next !== undefined) {
      inspect(next, true);
      buttons.get(next).focus({preventScroll: true});
    }
  });
  render(0);
})();
