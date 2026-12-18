(() => {
  'use strict';
  const {rows, summary} = window.airDivePaced;
  const id = name => document.getElementById(name);
  const labels = {lower_drawer: 'Long 3', upper_drawer: 'Goal 3', ranking_control: 'Goal 5'};
  const pairs = [];
  for (let i = 0; i < rows.length; i += 2) {
    const pair = rows.slice(i, i + 2);
    pairs.push({first: pair[0].arm, a: pair.find(r => r.arm === 'A'), b: pair.find(r => r.arm === 'B')});
  }
  let selected = 2;
  function make(parent, tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    parent.append(node);
    return node;
  }
  const ms = x => x.toFixed(1);
  function detail() {
    const {a, b, first} = pairs[selected];
    const panel = id('detail');
    panel.replaceChildren();
    const order = first === 'A' ? 'Joint first' : 'Reuse first';
    const match = a.strict ? 'Matched traces' : 'Different traces';
    make(panel, 'p', labels[a.group] + ' · start ' + a.episode + ' · ' + order + ' · ' + match);
    for (const r of [a,b]) {
      const arm = r.arm === 'A' ? 'Joint' : 'Reuse';
      const text = [arm + (r.cold ? ' (cold)' : ''), r.native ? 'solved' : 'failed',
        ms(r.first_motion_ms) + ' ms motion' + (r.motion_while_holding ? ' during hold' : ''),
        ms(r.progress_ms) + ' ms progress', r.holds + (r.holds === 1 ? ' hold' : ' holds'),
        r.elapsed_s.toFixed(2) + ' s total'];
      make(panel, 'p', text.join(' · '));
    }
    id('traces').querySelectorAll('button').forEach(btn => {
      btn.setAttribute('aria-pressed', String(Number(btn.dataset.pair) === selected));
    });
  }
  function draw() {
    const key = id('subset').value;
    const metric = id('metric').value;
    const {A, B} = summary[key];
    const numbers = id('numbers');
    numbers.replaceChildren();
    const stats = [['Solved', 'solved'], ['≤100 ms + solved', metric === 'progress_ms' ? 'progress_solved' : 'timely_solved'],
      ['P95 (ms)', metric === 'progress_ms' ? 'progress_p95' : 'motion_p95']];
    for (const [label, k] of stats) {
      const div = make(numbers, 'div');
      make(div, 'span', label);
      const fmt = v => k.endsWith('p95') ? ms(v) : v + '/' + A.n;
      make(div, 'b', fmt(A[k]) + ' → ' + fmt(B[k]));
    }
    const graph = id('traces');
    graph.replaceChildren();
    const visible = [];
    pairs.forEach(({a,b}, i) => {
      if (!(key === 'all' || (key === 'warm' && i > 0) || a.group === key)) return;
      visible.push(i);
      const btn = make(graph, 'button', undefined, a.native ? 'trace' : 'trace fail');
      btn.type = 'button';
      btn.dataset.pair = i;
      btn.setAttribute('aria-controls', 'detail');
      make(btn, 'span', labels[a.group] + ' / ' + a.episode + (a.native ? '' : ' ×'));
      const track = make(btn, 'span', undefined, 'pace-axis');
      track.setAttribute('aria-hidden', 'true');
      const x = a[metric]/2, y = b[metric]/2;
      const line = make(track, 'em');
      line.style.left = Math.min(x,y) + '%';
      line.style.width = Math.abs(x-y) + '%';
      make(track, 'i').style.left = x + '%';
      make(track, 'b').style.left = y + '%';
      make(btn, 'span', ms(a[metric]) + ' → ' + ms(b[metric]));
      btn.addEventListener('click', () => {selected = i; detail();});
    });
    if (!visible.includes(selected)) selected = visible[0];
    detail();
  }
  id('subset').addEventListener('change', draw);
  id('metric').addEventListener('change', draw);
  draw();
})();
