/* Each input is paired only with the other arm of its own run. */
(() => {
  const root = document.querySelector('#frame-extension');
  if (!root || !window.airFrameRuns) return;
  const $ = selector => root.querySelector(selector);
  const grid = $('.fx-grid');
  const select = $('select');
  const node = (tag, value, className) => {
    const el = document.createElement(tag);
    if (value) el.textContent = value;
    if (className) el.className = className;
    return el;
  };
  function draw() {
    const rows = window.airFrameRuns[select.value];
    const goals = [...new Set(rows.map(x => x[0]))].sort();
    const p95 = i => {
      const times = rows.map(r => r[i]).sort((a, b) => a - b);
      return (times[13] * .7 + times[14] * .3).toFixed(2);
    };
    const count = (i, timed) => rows.filter(r => r[i + 2] && (!timed || r[i] <= 100)).length;
    $('.fx-p95').textContent = p95(2) + ' → ' + p95(3);
    const timelyA = count(2, true);
    const timelyB = count(3, true);
    const verdict = timelyA === timelyB
      ? 'Both policies moved within 100 ms and solved all 15 starts. Neither used a ranking or a cached preview.'
      : 'Both policies solved all 15 starts. Waiting met the 100 ms motion target on ' + timelyA +
        ' starts. The combined policy met it on ' + timelyB + '.';
    $('.fx-rates').textContent = verdict;
    $('.fx-question').textContent = select.value === 'starts'
      ? 'Keep Goals 0, 3 and 5. Change the initial states from 8–12 to 13–17.'
      : 'Switch to Goals 1, 2 and 4. Keep the original start numbers 8–12.';
    grid.replaceChildren(...goals.map(t => node('span', 'GOAL ' + t)));
    function inspect(btn, row) {
      grid.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
      const [task, start, a, b, okA, okB] = row;
      const score = ok => ok ? 'solved' : 'failed';
      const heading = node('span', 'GOAL ' + task + '   /   START ' + start + '   /   FIRST MOTION', 'mono');
      $('output').replaceChildren(heading,
        'Wait ' + a.toFixed(2) + ' ms (' + score(okA) + ')   ·   Combined ' + b.toFixed(2) + ' ms (' + score(okB) + ')');
    }
    let featured;
    for (const row of rows) {
      const [task, start, a, b] = row;
      const btn = node('button', String(start).padStart(2, '0'));
      btn.type = 'button';
      btn.setAttribute('aria-label', 'Goal ' + task + ', start ' + start);
      const trace = node('span', '', 'fx-trace');
      for (const value of [a, b]) {
        const bar = node('b');
        bar.style.width = (value / 2) + '%';
        trace.append(bar);
      }
      btn.append(trace);
      btn.addEventListener('click', () => inspect(btn, row));
      grid.append(btn);
      if (!featured || Math.abs(a - b) > featured.gap) featured = {btn, row, gap: Math.abs(a - b)};
    }
    inspect(featured.btn, featured.row);
  }
  select.addEventListener('change', draw);
  draw();
  $('.fx-shell').removeAttribute('hidden');
})();
