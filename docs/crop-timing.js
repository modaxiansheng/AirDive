/* Paired measurements from native rollouts on the same development layouts. */
(() => {
  'use strict';
  const data = window.AIRDIVE_CROPS;
  const byId = id => document.getElementById('ct-' + id);
  const event = byId('event'), plot = byId('chart');
  if (!plot || !event) return;
  if (!Array.isArray(data) || data.length !== 11 ||
      data.some(pair => pair.length !== 2 || pair.some(row => row.length !== 4 ||
        row.some(t => !Number.isFinite(t) || t < 0)))) {
    plot.textContent = 'Missing timing data. Follow the protocol link below for all records.';
    return;
  }
  let choice = 0;
  const labels = ['Resized', 'Compact'];
  const time = t => event.selectedIndex === 0 ? t.toFixed(2) + ' ms' : (t / 1000).toFixed(2) + ' s';
  function el(tag, parent, text) {
    const result = document.createElement(tag);
    parent.append(result);
    if (text !== undefined) result.textContent = text;
    return result;
  }
  const columns = data.map((pair, i) => {
    const button = el('button', plot);
    button.type = 'button';
    button.addEventListener('click', () => {choice = i; render();});
    const bars = [el('i', button), el('i', button)];
    const tag = String(i + 1).padStart(2, '0');
    el('span', button, tag);
    return {bars, button, tag};
  });
  function render() {
    const i = event.selectedIndex;
    const values = data.map(pair => pair.map(arm => arm[i]));
    const max = Math.max(...values.flat());
    byId('scale').textContent = 'Peak ' + time(max);
    const table = byId('values');
    table.replaceChildren();
    for (const text of ['Run', 'Median', 'P95']) el('span', table, text);
    labels.forEach((title, a) => {
      const v = values.map(row => row[a]).sort((u,w) => u-w);
      el('span', table, title);
      el('b', table, time(v[5]));
      el('b', table, time((v[9] + v[10]) / 2));
    });
    columns.forEach(({bars, button, tag}, j) => {
      const [a,b] = values[j];
      const note = 'Pair ' + tag + ' · Resized ' + time(a) + ' · Compact ' + time(b);
      button.setAttribute('aria-label', note);
      button.setAttribute('aria-pressed', String(choice === j));
      if (choice === j) byId('current').textContent = note;
      bars.forEach((bar,k) => {bar.style.height = 90 * values[j][k] / max + '%';});
    });
  }
  event.addEventListener('change', render);
  render();
})();
