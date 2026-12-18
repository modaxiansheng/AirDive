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
      const pos = .95 * (times.length - 1);
      const index = Math.floor(pos);
      return (times[index] + (times[index + 1] - times[index]) * (pos - index)).toFixed(2);
    };
    const count = (i, timed) => rows.filter(r => r[i + 2] && (!timed || r[i] <= 100)).length;
    $('.fx-p95').textContent = p95(2) + ' → ' + p95(3);
    const summary = (label, i) => label + ' solved ' + count(i, false) + '/' + rows.length +
      ' starts, including ' + count(i, true) + ' with motion by 100 ms.';
    $('.fx-rates').textContent = summary('Wait', 2) + ' ' + summary('Combined', 3);
    $('.fx-question').textContent = {
      reference: 'The original comparison used starts 8–12. Reuse helped on Goal 3 and skipping the wait helped on Goal 5.',
      starts: 'Repeat the same tasks from starts 13–17. The gain persists on Goals 3 and 5.',
      tasks: 'Switch tasks and keep starts 8–12. Both controllers sent identical commands in all 15 pairs.',
      remaining: 'Test the last four tasks at starts 8–12. A fast first move can still end in failure.'
    }[select.value];
    grid.style.setProperty('--goal-columns', String(goals.length));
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
      if (!row[4] || !row[5]) btn.classList.add('fx-miss');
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
      const priority = Math.abs(a - b) + (!row[4] || !row[5] ? 200 : 0);
      if (!featured || priority > featured.priority) featured = {btn, row, priority};
    }
    inspect(featured.btn, featured.row);
  }
  select.addEventListener('change', draw);
  draw();
  $('.fx-shell').removeAttribute('hidden');
})();
