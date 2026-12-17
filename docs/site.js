(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const { pairs, batches } = window.airDiveData;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Both animations can be paused or scrubbed. Only the timeline uses measured time.
  function player(button, input, render, duration, repeat = false) {
    let active = false, handle, last = 0, progress = input.valueAsNumber / 1000;
    const draw = () => {
      const t = Math.min(progress, 1);
      input.value = Math.round(t * 1000);
      input.style.setProperty('--value', (100 * t) + '%');
      render(t);
    };
    function setPlaying(play) {
      active = play;
      button.textContent = play ? 'Ⅱ' : '▶';
      button.setAttribute('aria-label', (play ? 'Pause ' : 'Play ') + (repeat ? 'illustration' : 'timeline'));
      cancelAnimationFrame(handle);
      if (play) {
        if (progress >= 1) progress = 0;
        last = performance.now();
        handle = requestAnimationFrame(tick);
      }
    }
    function tick(now) {
      if (now - last >= 1000 / 45) {
        progress += Math.min(80, now - last) / duration();
        last = now;
        if (repeat && progress >= 1.10) progress = 0;
        draw();
        if (!repeat && progress >= 1) return setPlaying(false);
      }
      handle = requestAnimationFrame(tick);
    }
    button.onclick = () => setPlaying(!active);
    input.oninput = () => {
      setPlaying(false);
      progress = input.valueAsNumber / 1000;
      draw();
    };
    draw();
    setPlaying(repeat && !reduced);
    return {
      stop() { setPlaying(false); progress = 1; draw(); },
      suspend() { cancelAnimationFrame(handle); },
      resume() { if (active) setPlaying(true); }
    };
  }

  const arm = $('arm');
  const cycle = player($('armPlay'), $('armTime'), t => {
    window.drawArm(arm, t);
    const phase = t < .18 ? 'Approach' : t < .35 ? 'Lower' : t < .43 ? 'Grasp'
      : t < .70 ? 'Carry' : t < .84 ? 'Release' : 'Retreat';
    $('phase').textContent = phase.toUpperCase();
    $('armTime').setAttribute('aria-valuetext', phase);
  }, () => 8200, true);
  if ('IntersectionObserver' in window) {
    const watcher = new IntersectionObserver(([entry]) => entry.isIntersecting ? cycle.resume() : cycle.suspend());
    watcher.observe(arm);
  }
  const select = $('pair');
  pairs.forEach((p, i) => {
    const suite = p.job.suite.replace('libero_', '').replace(/^10/, 'long').replace('_', ' · ');
    select.add(new Option(String(i+1).padStart(2, '0') + '  /  ' + p.job.variant.toUpperCase() + '  /  ' + suite, i));
  });
  select.value = '5';
  let length = 0;
  const seconds = ms => (ms / 1000).toFixed(2) + ' s';
  const ms = t => t < 1000 ? t.toFixed(1) + ' ms' : seconds(t);
  function plot() {
    const p = pairs[+select.value];
    length = Math.max(p.wait.time, p.early.time);
    const pct = t => 100 * t / length + '%';
    $('lanes').innerHTML = ['wait','early'].map(key => {
      const r = p[key];
      return '<div class="lane"><div class="laneTop"><b>' + (key === 'wait' ? 'Wait for ranking' : 'Early execution') +
        '</b><span class="' + (r.success ? '' : 'loss') + '">' + (r.success ? 'Success' : 'Failure') +
        ' · ' + r.steps + '/' + p.limit + ' steps</span></div>' +
        '<div class="track"><span style="width:' + pct(r.end) + ';--stop:' + (100*r.decision/r.end) +
        '%"></span><u style="left:' + pct(r.reply) + '"></u><div class="curtain"></div></div>' +
        '<div class="laneBottom"><span>Decision ' + ms(r.decision) + '</span><span>1 mm at ' + ms(r.motion) +
        '</span><span>Reply ' + seconds(r.reply) + '</span><span>Control ends ' + seconds(r.end) + '</span></div></div>';
    }).join('');
    const delta = p.wait.hold - p.early.hold;
    const decision = p.early.direct ? 'A single skill passed the geometry and language checks. The model reply did not select the action.'
                                    : 'The observations did not identify a unique skill. The controller waited for the ranking.';
    $('explanation').textContent = decision + ' The two runs spent ' + p.wait.hold + ' and ' +
      p.early.hold + ' steps waiting, respectively. ' + (delta > 0 ? 'Early execution freed ' + delta + ' steps.' : '');
  }
  plot();
  const replay = player($('timePlay'), $('timer'), t => {
    document.querySelectorAll('.curtain').forEach(c => c.style.width = 100 * (1 - t) + '%');
    $('seconds').textContent = seconds(t * length);
    $('timer').setAttribute('aria-valuetext', seconds(t * length));
  }, () => length);
  select.onchange = () => { plot(); replay.stop(); };
  $('next').onclick = () => { select.selectedIndex = (select.selectedIndex + 1) % pairs.length; select.onchange(); };

  const batch = $('batch');
  Object.keys(batches).forEach(name => batch.add(new Option(name, name)));
  function showBatch() {
    const name = batch.value, rows = batches[name], n = rows.length;
    const reward = name === 'dm_control';
    const wins = rows.filter(r => r[2] === '1').length;
    const still = rows.filter(r => !r[4]).length;
    const rate = reward ? (rows.reduce((a, r) => a + Number(r[3]), 0) / n).toFixed(2) : (100*wins/n).toFixed(1) + '%';
    $('rate').textContent = rate;
    $('stat').textContent = reward ? 'Mean reward over ' + n + ' trials' : wins + ' of ' + n + ' succeeded · ' + still + ' without motion';
    $('scope').textContent = reward ? 'Blue shows a continuous reward.' :
      'Green shows success. Peach shows failure. Stripes mark a trial with no measured motion.';
    const dots = $('dots');
    dots.replaceChildren();
    rows.forEach(([uid, backend, ok, score, motion, policy], i) => {
      const dot = document.createElement('button');
      const result = reward ? 'Reward ' + Number(score).toFixed(4) : ok === '1' ? 'Success' : 'Failure';
      const onset = motion ? Number(motion).toFixed(2) + ' ms' : 'No motion';
      const title = 'Trial ' + (i+1) + ' · ' + result + ' · ' + onset;
      dot.className = reward ? 'reward' : !motion ? 'still' : ok === '1' ? 'pass' : 'fail';
      dot.title = title;
      dot.setAttribute('aria-label', title);
      dot.setAttribute('aria-pressed', false);
      dot.tabIndex = i ? -1 : 0;
      dot.style.animationDelay = Math.min(i * 4, 280) + 'ms';
      function inspect() {
        const prev = dots.querySelector('[aria-pressed=true]');
        if (prev) { prev.setAttribute('aria-pressed', false); prev.tabIndex = -1; }
        dot.setAttribute('aria-pressed', true);
        dot.tabIndex = 0;
        $('detail').textContent = title + '\nPolicy ' + Number(policy).toFixed(2) + ' s · ' + backend + ' · ' + uid;
      }
      dot.onclick = dot.onfocus = inspect;
      dot.onkeydown = e => {
        const cols = getComputedStyle(dots).gridTemplateColumns.split(' ').length;
        const offset = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-cols, ArrowDown:cols}[e.key];
        if (offset) { e.preventDefault(); dots.children[(i + offset + n * 8) % n].focus(); }
      };
      dots.appendChild(dot);
      if (!i) inspect();
    });
  }
  batch.onchange = showBatch;
  showBatch();
  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText($('command').textContent);
      $('copy').textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents($('command'));
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      $('copy').textContent = 'Text selected';
    }
    setTimeout(() => { $('copy').textContent = 'Copy'; }, 2000);
  };
})();
