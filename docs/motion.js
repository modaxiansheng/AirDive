(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const pairs = window.AIRDIVE_MOTION.pairs;
  const suites = {libero_goal:'Goal',libero_spatial:'Spatial',libero_object:'Object',libero_10:'Long'};
  const full = n => Number(n).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
  const normalize = t => Math.log(t / 10) / Math.log(200);
  const inverse = x => Math.round(10 * 200 ** x);
  const limit = $('limit');
  let current = pairs[0], shown = [], event = 'first_motion_ms', cutoff = 100;
  let tiles = [];
  const timely = r => r.success && r[event] <= cutoff;
  const count = (arm, test) => shown.filter(p => test(p[arm])).length;
  const labels = {both:'Both timely',late:'Both late',aOnly:'Only A timely',bOnly:'Only B timely',fail:'Both failed'};
  function category(p) {
    if (!p.A.success && !p.B.success) return 'fail';
    return timely(p.A) ? timely(p.B) ? 'both' : 'aOnly' : timely(p.B) ? 'bOnly' : 'late';
  }
  function p95(arm) {
    const sorted = shown.map(p => p[arm][event]).sort((a,b) => a-b);
    const n = .95 * (sorted.length-1), i = Math.floor(n);
    return full(sorted[i] + (n-i)*(sorted[Math.ceil(n)]-sorted[i]));
  }
  function chart() {
    const svg = $('curve'), w = Math.round(svg.clientWidth), h = svg.clientHeight;
    if (w < 100) return;
    const left = 37, right = w - 18, bottom = h - 30, top = 31;
    const x = t => left + normalize(t) * (right-left);
    const y = q => bottom - q * (bottom-top);
    const xpos = x(cutoff);
    let s = `<rect x="${left}" y="${top}" width="${xpos-left}" height="${bottom-top}" fill="#80fbc1" opacity=".048"/>`;
    for (const pct of [0,25,50,75,100]) {
      s += `<path d="M${left} ${y(pct/100)}H${right}" stroke="#37534d"/><text x="${left-5}" y="${y(pct/100)+4}" text-anchor="end">${pct}%</text>`;
    }
    const ticks = w<425 ? [10,100,500,2000] : [10,20,50,100,200,500,1000,2000];
    for (const t of ticks) {
      s += `<text x="${x(t)}" y="${h-8}" text-anchor="middle">${t}</text>`;
    }
    s += `<path d="M${xpos} ${top-7}V${bottom}" stroke="#b4d2ca" stroke-dasharray="2 3"/><text class="limit" text-anchor="middle" x="${Math.min(right-20,Math.max(left,xpos))}" y="16">${cutoff} ms</text>`;
    const points = [];
    for (const [arm,color] of [['B','#77f1bc'],['A','#ffc295']]) {
      const times = shown.map(p=>p[arm]).filter(r=>r.success).map(r=>r[event]).sort((a,b)=>a-b);
      const steps = times.map((t,i)=>`H${x(t).toFixed(2)}V${y((i+1)/shown.length).toFixed(2)}`).join('');
      s += `<path d="M${left} ${bottom}${steps}H${right}" fill="none" stroke="${color}" stroke-width="${arm==='A'?2:3.6}" stroke-linejoin="round" stroke-dasharray="${arm==='A'?'6 4':'none'}"/>`;
      points.push(`<circle cx="${xpos}" cy="${y(count(arm,timely)/shown.length)}" r="${arm==='A'?3.5:5.5}" fill="${color}" stroke="#0d2724" stroke-width="1.2"/>`);
    }
    svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
    svg.innerHTML = s + points.join('');
  }
  const title = p => `${suites[p.suite]} · Task ${p.task} · Start ${p.episode}`;
  function row(label,fn) {
    return `<tr><th scope="row">${label}</th><td>${fn('A')}</td><td>${fn('B')}</td></tr>`;
  }
  function inspect() {
    const pair = current;
    for (const [p,button] of tiles) button.setAttribute('aria-current',String(p===pair));
    const table = rows => '<table><thead><tr><th>Policy</th><th>A</th><th>B</th></tr></thead><tbody>' + rows + '</tbody></table>';
    $('inspect').innerHTML = `<h3>${title(pair)}</h3>
      <p>${pair.order[0]} first · ${pair.initial?'First pair of the session':'Both requests warm'} · ${pair.same?'Identical command sequence':'Command sequences differ'}</p>
      <div class="detail">${table(row('First motion (ms)',a=>full(pair[a].first_motion_ms))+
        row('Task command (ms)',a=>full(pair[a].task_command_ms))+
        row('Progress (ms)',a=>full(pair[a].task_progress_ms))+
        row('Total (s)',a=>full(pair[a].full_s)))}
        ${table(row('Model call (ms)',a=>full(pair[a].request_ms))+
        row('Ranking used',a=>pair[a].ranked?'Yes':'No')+
        row('Hold steps',a=>pair[a].holds)+row('Result',a=>pair[a].success?'Success':'Failure'))}</div>`;
  }
  function buildTiles() {
    const root = $('tiles');
    root.replaceChildren();
    tiles = [];
    root.classList.toggle('one', $('suite').value!=='all');
    for (const [suite,name] of Object.entries(suites)) {
      if (!shown.some(p=>p.suite===suite)) continue;
      const group = document.createElement('div');
      group.className = 'group';
      group.innerHTML = `<strong>${name}</strong><span></span>`+Array.from({length:10},(_,i)=>`<span>${i}</span>`).join('');
      for (let e=13;e<=17;e++) {
        const label=document.createElement('span');
        label.textContent=e;
        group.append(label);
        for(let task=0;task<10;task++) {
          const p=shown.find(r=>r.suite===suite&&r.task===task&&r.episode===e);
          const b=document.createElement('button');
          if (p) {
            b.addEventListener('click',()=>{current=p;inspect()});
            tiles.push([p,b]);
          } else {
            b.disabled=true;
            b.setAttribute('aria-label','Excluded by filters');
          }
          group.append(b);
        }
      }
      root.append(group);
    }
  }
  function render() {
    $('ms').textContent=cutoff+' ms';
    limit.setAttribute('aria-valuetext',cutoff+' milliseconds');
    $('total').textContent=shown.length+' PAIRS';
    const first = event==='first_motion_ms';
    $('first').setAttribute('aria-pressed',String(first));
    $('goal').setAttribute('aria-pressed',String(!first));
    $('criterion').textContent=first?'At least 1 mm of movement. This includes camera clearance and drift while waiting.':'At least 1 mm toward a task waypoint. Waiting and camera clearance are excluded.';
    $('measures').innerHTML = row('P95 (ms)',p95) + row('On time + success',a=>count(a,timely)) +
        row('Success',a=>count(a,r=>r.success)) + row('Rankings used',a=>count(a,r=>r.ranked));
    let gains=0,losses=0;
    for(const [p,b] of tiles) {
      b.className=category(p);
      if (b.className==='bOnly') gains++;
      if (b.className==='aOnly') losses++;
      b.title=title(p)+' · '+labels[b.className];
      b.setAttribute('aria-label',b.title);
    }
    $('delta').textContent=`B gained ${gains} and lost ${losses} on the deadline and success test.`;
    inspect();
    chart();
  }
  function filter() {
    shown=pairs.filter(p=>($('suite').value==='all'||p.suite===$('suite').value)&&
      ($('order').value==='all'||p.order===$('order').value)&&(!p.initial||!$('warm').checked));
    if (!shown.includes(current)) current=shown[0];
    buildTiles();render();
  }
  function setTime(t) {
    cutoff=t;
    limit.value=Math.round(1000*normalize(t));
    render();
  }
  $('curve').addEventListener('click',e=>{
    const b=$('curve').getBoundingClientRect();
    setTime(inverse(Math.max(0,Math.min(1,(e.clientX-b.left-37)/(b.width-55)))));
  });
  limit.addEventListener('input',()=>{cutoff=inverse(limit.value/1000);render()});
  $('reset').addEventListener('click',()=>setTime(100));
  for(const k of ['warm','order','suite']) $(k).addEventListener('change',filter);
  $('first').addEventListener('click',()=>{event='first_motion_ms';render()});
  $('goal').addEventListener('click',()=>{event='task_progress_ms';render()});
  new ResizeObserver(chart).observe($('curve'));
  limit.value=Math.round(1000*normalize(cutoff));
  filter();
})();
