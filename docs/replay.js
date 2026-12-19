(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const data = window.AirDiveReplay, suites = ['Spatial', 'Object', 'Goal', 'Long'];
  const decode = a => Object.fromEntries(data.columns.map((k,i) => [k,a[i]]));
  const rows = data.rows.map(([uid,s,t,e,a,b]) => ({uid,s,t,e,arms:[decode(a),decode(b)]}))
    .sort((a,b) => a.s-b.s || a.t-b.t || a.e-b.e);
  const num = x => x.toLocaleString('en-US');
  const ms = x => x == null ? '—' : x.toFixed(2);
  const name = r => suites[r.s]+' '+r.t+' · Start '+r.e;
  let event = 'motion_ms', limit = 100, selected = rows.find(r => !r.arms[0].success && r.arms[1].success);
  const p95 = values => {
    const ordered = values.filter(x => x != null).sort((x,y) => x-y);
    const p = .95 * (values.length-1), i = Math.floor(p), j = Math.ceil(p);
    return j >= ordered.length ? null : ordered[i]+(ordered[j]-ordered[i])*(p-i);
  };
  const ok = r => r.success && r[event]!=null && r[event]<=limit;
  const category = ([a,b]) => !a.success && !b.success ? 5 : ok(a) ? (ok(b)?1:3) : ok(b)?2:4;
  const meaning = ['Excluded cold pair','Both on time and successful','Only Replay on time and successful',
                   'Only Joint on time and successful','Neither on time and successful','Both failed'];
  const summary = group => {
    const wins = group.filter(a=>a.success).length;
    return [num(group.filter(ok).length),num(wins),ms(p95(group.map(a=>a[event]))),
      num(group.filter(a=>a[event]==null).length),ms(p95(group.map(a=>a.full_s))),
      num(group.filter(a=>a.cold).length),num(group.filter(a=>a.ranked).length)];
  };
  const labels = ['Timely successes','All successes','Event P95 (ms)','Missing event','Full P95 (s)','Cold requests','Rankings used'];
  const timeline = [['motion_ms','First motion'],['command_ms','Task command'],['progress_ms','Progress']];
  let grid = [], active = [], last = null;
  function inspect(row, focus=false) {
    if (!row || row.cell.disabled) return;
    if (last) { last.classList.remove('chosen'); last.tabIndex=-1; last.setAttribute('aria-pressed','false'); }
    last=row.cell; last.classList.add('chosen'); last.tabIndex=0;last.setAttribute('aria-pressed','true');
    if (focus) last.focus({preventScroll:true});
    selected=row;
    const scale = Math.ceil(Math.max(...row.arms.flatMap(r=>timeline.map(([k])=>r[k]||0)))/50)*50;
    const lines = row.arms.map((r,i) => {
      const time = timeline.map(([k,label])=>'<div class="rp-meter"><span>'+label+'</span><div><i class="'+
        (r[k]==null?'miss':'')+'" style="width:'+100*(r[k]||0)/scale+'%"></i></div><span>'+
        (r[k]==null?'No event':ms(r[k])+' ms')+'</span></div>').join('');
      const dispatch = r.ranked?'Used model order':r.decision==='fixed_pending'?'Used preset order while waiting':'Geometry selected the path';
      return '<article><h3>'+(i?'Replay':'Joint')+' · '+(r.success?'Success':'Failure')+' · '+ms(r.full_s)+' s</h3>'+
        '<p>'+dispatch+' · '+(r.skill||'No skill')+'</p>'+time+
        '<p>'+(r.cold?'Cold':'Warm')+' request '+ms(r.request_ms)+' ms · '+r.holds+' hold steps · '+r.steps+' total steps</p></article>';
    });
    const steps = row.arms[1].clear_steps;
    el('pair').innerHTML='<div class="rp-row"><strong>'+name(row)+'</strong><small>'+row.uid+'</small></div>'+
      '<div class="rp-pair-grid">'+lines.join('')+'</div><small>Shared scale, 0–'+scale+' ms. '+
      (steps==null?'Replay issued no task command.':'Replay used '+steps+' steps to clear the view before the task command.')+'</small>';
  }
  function layout() {
    const s=+el('suite').value, warm=el('warm').checked;
    const root=el('matrix'); root.replaceChildren(); root.classList.toggle('single',s>=0); grid=[]; active=[];
    suites.forEach((label,i)=>{
      if (s>=0 && s!==i) return;
      const panel=document.createElement('div');panel.className='rp-grid';
      panel.innerHTML='<span>'+label+'</span><div class="rp-cells"></div>';
      const cells=panel.lastElementChild;
      for (const row of rows.filter(r=>r.s===i)) {
        const cell=document.createElement('button');
        cell.type='button';cell.tabIndex=-1;
        cell.disabled=warm && row.arms.some(a=>a.cold);
        cell.setAttribute('aria-pressed','false');
        row.cell=cell;row.index=grid.length;grid.push(row);
        if (!cell.disabled) active.push(row);
        cell.addEventListener('click',()=>inspect(row));
        cell.addEventListener('keydown',ev=>{
          const d={ArrowUp:-50,ArrowDown:50,ArrowLeft:-1,ArrowRight:1}[ev.key];
          if (!d) return;
          ev.preventDefault();let next=row.index+d;
          while (grid[next] && grid[next].cell.disabled) next+=d;
          inspect(grid[next],true);
        });
        cells.appendChild(cell);
      }
      root.appendChild(panel);
    });
    draw();inspect(active.includes(selected)?selected:active[0]);
  }
  function draw() {
    const first=event==='motion_ms';
    limit=+el('deadline').value;
    el('value').textContent=num(limit)+' ms';
    el('deadline').setAttribute('aria-valuetext',num(limit)+' milliseconds');
    el('motion').setAttribute('aria-pressed',String(first));el('progress').setAttribute('aria-pressed',String(!first));
    el('viewTitle').textContent=(first?'Motion':'Progress')+' by '+num(limit)+' ms';
    el('rule').textContent=(first?'The arm moves at least 1 mm.':'The arm advances toward a task waypoint.')+
      ' The trial must also succeed, even if it finishes after the deadline.';
    el('n').textContent=num(active.length)+' pairs';
    const counts=[0,0,0,0,0,0];
    for (const r of grid) {
      const c=r.cell.disabled?0:category(r.arms);
      counts[c]++;
      if (r.cell.dataset.c===String(c)) continue;
      r.cell.dataset.c=c;
      r.cell.classList.remove(...Array.from(r.cell.classList).filter(x=>/^c\d$/.test(x)));
      r.cell.classList.add('c'+c);
      r.cell.title=name(r)+' · '+meaning[c]; r.cell.setAttribute('aria-label',r.cell.title);
    }
    const [a,b]=[0,1].map(i=>summary(active.map(r=>r.arms[i])));
    el('summary').innerHTML=labels.map((label,i)=>'<tr><th scope="row">'+label+'</th><td>'+a[i]+'</td><td>'+b[i]+'</td></tr>').join('');
    const d=counts[2]-counts[3];
    el('delta').textContent=num(counts[2])+' gains, '+num(counts[3])+' losses. Net '+(d>0?'+':'')+num(d)+' timely successes.';
  }
  function example(predicate) {
    el('suite').value='-1';el('warm').checked=false; selected=rows.find(predicate);layout();
  }
  el('gain').onclick=()=>example(r=>!r.arms[0].success && r.arms[1].success);
  el('late').onclick=()=>example(r=>r.arms[1].progress_ms>1500 && r.arms[1].success);
  el('absent').onclick=()=>example(r=>r.arms[1].progress_ms==null);
  el('motion').onclick=()=>{event='motion_ms';draw();};
  el('progress').onclick=()=>{event='progress_ms';draw();};
  el('deadline').oninput=draw;
  el('reset').onclick=()=>{el('deadline').value=100;draw();};
  el('suite').onchange=el('warm').onchange=layout;
  layout();
})();
