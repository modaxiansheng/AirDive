(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const blocks = Array.from({length: 6}, (_, i) => dispatchData.slice(4*i, 4*i+4));
  const short = n => n.toFixed(2);
  const average = (runs, arm, key) => runs.filter(r => r.arm === arm).reduce((v,r) => v + r[key]/2, 0);
  const labels = {motion:'Motion', progress:'Progress', command:'Command'};
  let active = 2;
  function inspect() {
    const runs = blocks[active], key = el('measure').value;
    const title = 'Start ' + runs[0].start + ' · ' + (runs[0].solved ? 'All four solved' : 'All four failed');
    el('inspect').innerHTML = '<table><caption>' + title + '</caption><thead><tr><th>Run</th><th>Holds</th><th>Model ms</th><th>' +
      labels[key] + ' ms</th><th>Wall s</th></tr></thead><tbody>' + runs.map((r,i) =>
        '<tr><td>' + (i+1) + ' ' + r.arm + (r.cold?'*':'') + '</td><td>' + r.holds + '</td><td>' + short(r.model) +
        '</td><td>' + short(r[key]) + '</td><td>' + short(r.wall) + '</td></tr>').join('') +
      '</tbody></table>' + (active === 0 ? '* Cold start' : '');
    for (const button of el('blocks').children) button.setAttribute('aria-pressed', String(+button.value === active));
  }
  function update() {
    const key = el('measure').value, cut = Number(el('budget').value);
    const offset = el('dispatchScope').value === 'warm' ? 1 : 0;
    const shown = blocks.slice(offset), rows = shown.flat();
    active = Math.max(offset, active);
    el('ms').textContent = cut + ' ms';
    el('limit').textContent = cut;
    el('limit').style.left = cut/2 + '%';
    el('blocks').style.setProperty('--limit', cut/2 + '%');
    el('counts').innerHTML = ['A','B'].map((arm,i) => {
      const count = rows.filter(r => r.arm === arm && r.solved && r[key] <= cut).length;
      return '<div><b>' + count + '/' + rows.length/2 + '</b><span>' + (i ? 'B · Check once' : 'A · Wait') + '</span></div>';
    }).join('') + '<div><b>' + rows.filter(r => r.arm==='B' && r.solved).length + '/' + rows.length/2 + '</b><span>Solved per mode</span></div>';
    el('blocks').replaceChildren();
    shown.forEach((runs,i) => {
      const btn = document.createElement('button');
      btn.value = offset+i;
      btn.type = 'button';
      btn.className = runs[0].solved ? 'trace' : 'trace fail';
      const means = ['A','B'].map(arm => Math.round(average(runs,arm,key))).join(' · ');
      const points = runs.map(r => {
        const over = r[key] > 200;
        return '<i class="' + (over?'over':r.solved?'':'cross') + '" style="left:' + Math.min(100,r[key]/2) +
          '%">' + (over?'↗':r.solved?'':'×') + '</i>';
      }).join('');
      btn.innerHTML = '<span>' + runs[0].start + '</span><span class="ab-track" aria-hidden="true">' + points + '</span><span>' + means + '</span>';
      btn.setAttribute('aria-label', 'Start ' + runs[0].start + (runs[0].solved?', solved':', failed') + ', means in milliseconds ' + means);
      btn.addEventListener('click', () => {active = Number(btn.value); inspect();});
      el('blocks').append(btn);
    });
    inspect();
  }
  for (const id of ['measure','budget','dispatchScope']) el(id).addEventListener('input', update);
  update();
})();
