(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const on = (id, type, fn) => byId(id).addEventListener(type, fn);
  const menu = byId('links');
  const toggleMenu = open => {
    menu.classList.toggle('open',open);
    byId('burger').setAttribute('aria-expanded', String(open));
  };
  on('burger','click',()=>toggleMenu(!menu.classList.contains('open')));
  on('links','click',()=>toggleMenu(false));
  document.addEventListener('keydown',e=>{if(e.key==='Escape')toggleMenu(false)});
  const sections = [...menu.children].map(a=>[a, document.querySelector(a.hash)]);
  function highlight(){
    const current = sections.filter(([,s])=>s.getBoundingClientRect().top<innerHeight*.42).pop();
    for (const [a] of sections) a.classList.toggle('on',a===current?.[0]);
  }
  window.addEventListener('scroll', highlight, {passive:true}); highlight();

  // Each row is independently sorted. The static table doubles as the data source.
  function spatialProfile() {
    const slider = byId('spatialK');
    const rows = [...byId('spatialRates').tBodies[0].rows].map(row => ({
      cells: [...row.cells].slice(1, -1),
      output: row.querySelector('output')
    }));
    function update() {
      const k = Number(slider.value);
      const totals = rows.map(({cells, output}) => {
        let sum = 0;
        cells.forEach((cell, i) => {
          cell.classList.toggle('inMean', i < k);
          if (i < k) sum += Number(cell.textContent);
        });
        // Round exact half-tenths to even, matching the paper's printed curve.
        const tenths = 10 * sum;
        const lower = Math.floor(tenths / k);
        const tie = 2 * (tenths % k) === k;
        const rounded = tie ? lower + lower % 2 : Math.round(tenths / k);
        output.value = (rounded / 10).toFixed(1) + '%';
        return sum;
      });
      byId('spatialCount').value = String(k);
      slider.setAttribute('aria-valuetext', k === 1 ? 'Lowest rate' : 'Lowest ' + k + ' rates');
      const gap = (totals[0] - totals[2]) / k;
      const leader = gap > 0 ? 'AirDive leads K9D-v2' : 'K9D-v2 leads AirDive';
      const group = k === 1 ? 'At the lowest rate' : 'Across the lowest ' + k + ' rates';
      byId('spatialNote').textContent = group + ', ' + leader + ' by ' + Math.abs(gap).toFixed(1) + ' percentage points.';
    }
    slider.addEventListener('input', update);
    update();
    byId('spatialControl').hidden = false;
  }
  spatialProfile();

  // lift.csv, readings strictly below each hundredth from 0.01 to 0.10.
  // Each row gives failures and successes flagged in cabinet lifts, then all lifts.
  const liftCounts = [[0, 0, 0, 0], [0, 0, 0, 0], [6, 0, 8, 0], [6, 0, 8, 0], [6, 8, 24, 83], [6, 45, 51, 240], [6, 47, 53, 252], [6, 47, 56, 370], [6, 47, 60, 557], [6, 48, 61, 616]];
  function liftReadings() {
    const slider = byId('liftGate');
    if (!slider) return;
    function update() {
      const step = Number(slider.value);
      const cutoff = (step / 100).toFixed(2);
      const [cabFail, cabWin, allFail, allWin] = liftCounts[step - 1];
      slider.setAttribute('aria-valuetext', cutoff + ' of full opening');
      byId('liftCutoff').value = cutoff;
      byId('cabCaught').textContent = cabFail;
      byId('cabFalse').textContent = cabWin;
      byId('allCaught').textContent = allFail;
      byId('allFalse').textContent = allWin;
      byId('liftMissed').textContent = 66 - allFail;
    }
    slider.addEventListener('input', update);
    update();
    byId('liftControl').hidden = false;
  }
  liftReadings();

  // The printed table shows rates. Counts come from the same pairs.
  const units = byId('benchUnits');
  const outcomes = document.querySelectorAll('#proTable [data-n]');
  for (const cell of outcomes) cell.dataset.rate = cell.textContent;
  Array.from(units.children).forEach((button, i) => {
    button.addEventListener('click', () => {
      for (const item of units.children) item.setAttribute('aria-pressed', String(item === button));
      for (const cell of outcomes) cell.textContent = i ? cell.dataset.n : cell.dataset.rate;
      byId('proCaption').textContent = i ? 'Native successes by perturbation' : 'Native success by perturbation';
    });
  });
  units.hidden = false;

  // PDF section destinations survive changes in pagination. The plain link
  // in the markup opens the complete paper even when scripting is off.
  for (const link of document.querySelectorAll('a[data-dest]')) {
    link.hash = 'nameddest=' + link.dataset.dest;
  }
  for (const link of document.querySelectorAll('a[data-paper-page]')) {
    link.hash = 'page=' + link.dataset.paperPage;
  }
  function revealPaperGuide() {
    if (location.hash === '#paper-guide') byId('paper-guide').open = true;
  }
  revealPaperGuide();
  window.addEventListener('hashchange', revealPaperGuide);

  // Height is recorded end-effector z minus table z, rounded to 0.1 mm.
  const pairs = [{"id":"01","name":"Butter","order":"AB","frame":15,"hit":1,"a":0,"b":1,"shared":15,"uv":[65.23,127.75],"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.4,218.2,205.0,195.5,189.4,186.0,184.5,184.4,185.1,186.1,187.3,188.5,189.6,190.4,191.2,192.1,193.3,195.1,197.2,193.8,184.9,174.7,164.0,153.0,141.7,129.9,117.7,105.2,92.2,79.0,65.5,51.8,39.0,28.7,21.1,15.9,12.4,10.2,9.0,8.4,8.4,8.6,8.9,9.4,9.9,10.4,10.9,11.4,11.9,12.2,12.5,12.7,12.8,12.8,12.7,12.7,16.7,26.3,35.6,43.0,48.3,52.0,58.9,70.3,82.6,95.1,107.6,120.2,132.9,145.6,158.3,171.0,183.7,196.4,209.2,221.9,234.6,246.3,255.6,262.3,267.0,270.2,271.9,272.1,271.6,271.1,270.8,270.5,270.4,270.4,270.9,272.1,273.7,275.5,277.2,278.6,279.6,280.2,280.4,280.3,280.0,279.4,278.6,277.7,276.8,275.8,274.9,274.1,273.4,272.7,272.2,271.8,271.5,271.3,271.2,271.2,271.3,271.4,271.6,272.0,272.7,273.7,274.8,270.2,260.1,249.0,237.6,226.2,214.6,204.0,195.5,189.2,184.7,181.3,178.9,177.1,175.8,174.8,174.1,173.6,173.3,173.1],"phases":[[15,"uncover"],[37,"approach"],[62,"lower"],[74,"grasp"],[80,"test lift"],[100,"lift"],[141,"transport"],[153,"place"],[160,"release"]]},{"id":"02","name":"Butter","order":"AB","frame":15,"hit":1,"a":0,"b":1,"shared":15,"uv":[65.23,127.75],"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.3,218.2,205.0,195.5,189.4,186.0,184.5,184.4,185.1,186.1,187.3,188.5,189.6,190.4,191.2,192.1,193.3,195.1,197.2,193.8,184.9,174.7,164.0,153.0,141.7,129.9,117.7,105.2,92.2,79.0,65.5,51.8,39.0,28.7,21.1,15.9,12.4,10.2,9.0,8.4,8.4,8.6,8.9,9.4,9.9,10.4,10.9,11.4,11.9,12.2,12.5,12.7,12.8,12.8,12.7,12.7,16.7,26.3,35.6,43.0,48.3,52.0,58.9,70.3,82.6,95.1,107.6,120.2,132.9,145.6,158.3,171.0,183.7,196.4,209.2,221.9,234.6,246.3,255.6,262.3,267.0,270.2,271.9,272.1,271.6,271.1,270.8,270.5,270.4,270.4,270.9,272.1,273.7,275.5,277.2,278.6,279.6,280.2,280.4,280.3,280.0,279.4,278.6,277.7,276.8,275.8,274.9,274.1,273.4,272.7,272.2,271.8,271.5,271.3,271.2,271.2,271.3,271.4,271.6,272.0,272.7,273.7,274.8,270.2,260.1,249.0,237.6,226.2,214.6,204.0,195.5,189.2,184.7,181.3,178.9,177.1,175.8,174.8,174.1,173.6,173.3,173.1],"phases":[[15,"uncover"],[37,"approach"],[62,"lower"],[74,"grasp"],[80,"test lift"],[100,"lift"],[141,"transport"],[153,"place"],[160,"release"]]},{"id":"03","name":"Butter","order":"AB","frame":6,"hit":0,"a":1,"b":1,"shared":146,"A":[264.5,273.7,282.2,288.1,291.6,293.2,289.4,279.0,265.5,250.4,234.6,219.8,207.7,199.1,193.4,189.9,188.2,187.5,187.5,188.0,189.0,190.6,192.5,194.5,196.4,198.1,199.6,195.7,186.5,176.0,165.1,153.9,142.4,130.6,118.3,105.7,92.7,79.4,65.8,51.9,39.1,28.7,21.2,16.2,13.0,11.1,10.2,9.9,9.9,10.2,10.5,10.9,11.3,11.7,12.0,12.2,12.4,12.5,12.6,12.5,12.5,12.4,12.4,16.6,26.6,36.5,44.1,49.6,53.1,60.0,71.7,84.4,97.3,110.1,122.9,135.6,148.3,161.0,173.6,186.2,198.8,211.4,224.0,236.6,247.9,256.6,262.9,267.3,270.3,272.2,273.0,273.7,274.5,275.5,276.5,277.5,278.3,278.8,279.1,279.1,278.9,278.5,278.0,277.3,276.6,275.8,275.0,274.3,273.7,273.2,272.8,272.5,272.3,272.2,272.1,272.1,272.1,272.2,272.3,272.4,272.5,272.7,272.8,272.9,273.2,273.8,274.5,269.5,259.1,247.6,235.9,224.0,212.1,201.5,193.3,187.2,182.9,179.8,177.7,176.1,175.1,174.3,173.8,173.6,173.5,173.5],"B":[264.5,273.7,282.2,288.1,291.6,293.2,289.4,279.0,265.5,250.4,234.6,219.8,207.7,199.1,193.4,189.9,188.2,187.5,187.5,188.0,189.0,190.6,192.5,194.5,196.4,198.1,199.6,195.7,186.5,176.0,165.1,153.9,142.4,130.6,118.3,105.7,92.7,79.4,65.8,51.9,39.1,28.7,21.2,16.2,13.0,11.1,10.2,9.9,9.9,10.2,10.5,10.9,11.3,11.7,12.0,12.2,12.4,12.5,12.6,12.5,12.5,12.4,12.4,16.6,26.6,36.5,44.1,49.6,53.1,60.0,71.7,84.4,97.3,110.1,122.9,135.6,148.3,161.0,173.6,186.2,198.8,211.4,224.0,236.6,247.9,256.6,262.9,267.3,270.3,272.2,273.0,273.7,274.5,275.5,276.5,277.5,278.3,278.8,279.1,279.1,278.9,278.5,278.0,277.3,276.6,275.8,275.0,274.3,273.7,273.2,272.8,272.5,272.3,272.2,272.1,272.1,272.1,272.2,272.3,272.4,272.5,272.7,272.8,272.9,273.2,273.8,274.5,269.5,259.1,247.6,235.9,224.0,212.1,201.5,193.3,187.2,182.9,179.8,177.7,176.1,175.1,174.3,173.8,173.6,173.5,173.5],"phases":[[6,"uncover"],[27,"approach"],[51,"lower"],[63,"grasp"],[69,"test lift"],[89,"lift"],[127,"transport"],[139,"place"],[146,"release"]]},{"id":"04","name":"Butter","order":"BA","frame":15,"hit":0,"a":0,"b":0,"shared":280,"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.7,265.6,250.5,233.5,216.9,203.2,193.2,186.5,182.3,180.1,179.2,179.2,179.8,180.9,182.3,183.7,185.2,186.6,188.0,189.0,189.7,190.0,190.5,191.3,192.6,194.3,196.1,192.5,183.2,172.8,162.1,151.1,139.9,128.4,116.5,104.2,91.5,78.4,65.0,51.3,38.6,28.4,21.1,16.9,15.1,14.8,15.0,15.4,15.8,16.1,16.4,16.5,16.6,16.6,16.6,16.5,16.3,16.2,16.1,16.3,16.6,16.7,16.8,16.9,21.2,30.7,39.4,46.1,50.8,53.9,60.5,72.0,84.6,97.4,110.1,121.4,130.1,136.2,140.3,145.8,158.4,173.7,189.0,203.8,217.9,231.3,243.5,253.1,259.8,264.1,266.7,268.3,269.2,269.6,269.2,268.1,266.5,264.8,263.3,262.0,261.2,260.9,261.1,261.8,263.0,264.6,266.4,268.3,270.2,266.3,256.3,244.2,230.6,217.9,207.9,200.7,196.0,193.0,191.2,190.3,189.8,189.6,189.5,189.5,189.8,190.8,192.4,194.4,196.6,198.9,201.0,202.7,203.7,204.1,203.9,203.2,202.1,200.8,199.3,192.7,180.9,167.8,154.3,140.6,126.7,112.7,98.7,84.6,70.6,56.5,42.8,31.0,22.1,15.9,11.7,9.2,8.0,8.1,8.2,8.2,8.2,8.3,8.3,8.3,8.5,8.6,8.8,9.0,9.2,9.4,9.5,9.5,9.5,9.4,9.4,9.4,13.5,23.1,32.4,39.9,45.2,49.0,55.9,67.3,79.6,92.1,104.7,117.3,130.0,142.7,155.4,168.1,180.8,193.5,206.2,219.0,231.7,243.7,253.5,260.9,266.0,269.4,271.4,271.9,271.7,271.4,271.3,271.6,272.6,274.1,275.7,277.1,278.3,279.2,279.7,279.8,279.7,279.3,278.7,277.9,277.1,276.2,275.4,274.6,273.9,273.3,272.8,272.4,272.2,272.0,271.9,271.9,272.0,272.1,272.2,272.3,272.5,272.6,272.7,272.8,272.9,273.0,273.0,273.0,273.1,273.5,274.1,275.0,270.4,260.3,249.2,237.8,226.4,214.8,204.1,195.6,189.2,184.6,181.2,178.8,177.0,175.7,174.7,174.0,173.6],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.7,265.6,250.5,233.5,216.9,203.2,193.2,186.5,182.3,180.1,179.2,179.2,179.8,180.9,182.3,183.7,185.2,186.6,188.0,189.0,189.7,190.0,190.5,191.3,192.6,194.3,196.1,192.5,183.2,172.8,162.1,151.1,139.9,128.4,116.5,104.2,91.5,78.4,65.0,51.3,38.6,28.4,21.1,16.9,15.1,14.8,15.0,15.4,15.8,16.1,16.4,16.5,16.6,16.6,16.6,16.5,16.3,16.2,16.1,16.3,16.6,16.7,16.8,16.9,21.2,30.7,39.4,46.1,50.8,53.9,60.5,72.0,84.6,97.4,110.1,121.4,130.1,136.2,140.3,145.8,158.4,173.7,189.0,203.8,217.9,231.3,243.5,253.1,259.8,264.1,266.7,268.3,269.2,269.6,269.2,268.1,266.5,264.8,263.3,262.0,261.2,260.9,261.1,261.8,263.0,264.6,266.4,268.3,270.2,266.3,256.3,244.2,230.6,217.9,207.9,200.7,196.0,193.0,191.2,190.3,189.8,189.6,189.5,189.5,189.8,190.8,192.4,194.4,196.6,198.9,201.0,202.7,203.7,204.1,203.9,203.2,202.1,200.8,199.3,192.7,180.9,167.8,154.3,140.6,126.7,112.7,98.7,84.6,70.6,56.5,42.8,31.0,22.1,15.9,11.7,9.2,8.0,8.1,8.2,8.2,8.2,8.3,8.3,8.3,8.5,8.6,8.8,9.0,9.2,9.4,9.5,9.5,9.5,9.4,9.4,9.4,13.5,23.1,32.4,39.9,45.2,49.0,55.9,67.3,79.6,92.1,104.7,117.3,130.0,142.7,155.4,168.1,180.8,193.5,206.2,219.0,231.7,243.7,253.5,260.9,266.0,269.4,271.4,271.9,271.7,271.4,271.3,271.6,272.6,274.1,275.7,277.1,278.3,279.2,279.7,279.8,279.7,279.3,278.7,277.9,277.1,276.2,275.4,274.6,273.9,273.3,272.8,272.4,272.2,272.0,271.9,271.9,272.0,272.1,272.2,272.3,272.5,272.6,272.7,272.8,272.9,273.0,273.0,273.0,273.1,273.5,274.1,275.0,270.4,260.3,249.2,237.8,226.4,214.8,204.1,195.6,189.2,184.6,181.2,178.8,177.0,175.7,174.7,174.0,173.6],"phases":[[15,"uncover"],[42,"approach"],[67,"lower"],[79,"grasp"],[85,"test lift"],[94,"empty grip"],[124,"recover view"],[154,"approach"],[179,"lower"],[191,"grasp"],[197,"test lift"],[217,"lift"],[263,"transport"],[275,"place"],[280,"release"]]},{"id":"05","name":"Butter","order":"BA","frame":15,"hit":1,"a":0,"b":1,"shared":15,"uv":[65.23,127.75],"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.3,218.2,205.0,195.5,189.4,186.0,184.5,184.4,185.1,186.1,187.3,188.5,189.6,190.4,191.2,192.1,193.3,195.1,197.2,193.8,184.9,174.7,164.0,153.0,141.7,129.9,117.7,105.2,92.2,79.0,65.5,51.8,39.0,28.7,21.1,15.9,12.4,10.2,9.0,8.4,8.3,8.6,8.9,9.4,9.9,10.4,10.9,11.4,11.9,12.2,12.5,12.7,12.8,12.8,12.7,12.7,16.7,26.3,35.6,43.0,48.3,52.0,58.9,70.3,82.6,95.1,107.6,120.2,132.9,145.6,158.3,171.0,183.7,196.4,209.2,221.9,234.6,246.3,255.6,262.3,267.0,270.2,271.9,272.1,271.6,271.1,270.8,270.5,270.4,270.4,270.9,272.1,273.7,275.5,277.2,278.6,279.6,280.2,280.4,280.3,280.0,279.4,278.6,277.7,276.8,275.8,274.9,274.1,273.4,272.7,272.2,271.8,271.5,271.3,271.2,271.2,271.3,271.4,271.6,272.0,272.7,273.7,274.8,270.2,260.1,249.0,237.6,226.2,214.6,204.0,195.5,189.2,184.7,181.3,178.9,177.1,175.8,174.8,174.1,173.6,173.3,173.1],"phases":[[15,"uncover"],[37,"approach"],[62,"lower"],[74,"grasp"],[80,"test lift"],[100,"lift"],[141,"transport"],[153,"place"],[160,"release"]]},{"id":"06","name":"Butter","order":"BA","frame":6,"hit":0,"a":1,"b":1,"shared":151,"A":[264.5,273.7,282.2,288.1,291.6,293.2,289.4,279.0,265.5,250.4,234.6,219.8,207.7,199.1,193.4,189.9,188.2,187.5,187.5,188.0,188.6,189.2,190.0,190.8,191.8,193.3,195.4,197.7,194.6,185.8,175.9,165.7,155.3,144.6,133.6,122.1,110.2,97.9,85.1,71.9,58.4,44.9,33.1,24.3,18.1,14.1,11.7,10.4,9.8,9.7,9.9,10.2,10.6,11.1,11.5,11.8,12.1,12.4,12.6,12.6,12.6,12.6,12.6,12.5,16.6,26.8,36.9,44.7,50.2,53.8,60.5,72.4,85.3,98.3,111.3,124.2,137.0,149.7,162.3,174.9,187.4,199.9,212.4,224.8,237.3,248.4,256.9,263.0,267.2,270.1,272.9,277.6,282.0,284.6,285.5,284.9,283.4,281.3,278.9,276.5,274.3,272.4,270.8,269.6,268.8,268.4,268.4,268.6,269.1,269.7,270.3,271.0,271.7,272.4,272.9,273.4,273.8,274.0,274.2,274.3,274.3,274.2,274.1,273.9,273.7,273.5,273.3,273.1,273.2,273.5,274.2,275.0,270.3,260.0,248.7,237.2,225.4,213.6,202.8,194.2,187.9,183.4,180.2,177.9,176.2,175.1,174.3,173.8,173.5,173.3,173.3],"B":[264.5,273.7,282.2,288.1,291.6,293.2,289.4,279.0,265.5,250.4,234.6,219.8,207.7,199.1,193.4,189.9,188.2,187.5,187.5,188.0,188.6,189.2,190.0,190.8,191.8,193.3,195.4,197.7,194.6,185.8,175.9,165.7,155.3,144.6,133.6,122.1,110.2,97.9,85.1,71.9,58.4,44.9,33.1,24.3,18.1,14.1,11.7,10.4,9.8,9.7,9.9,10.2,10.6,11.1,11.5,11.8,12.1,12.4,12.6,12.6,12.6,12.6,12.6,12.5,16.6,26.8,36.9,44.7,50.2,53.8,60.5,72.4,85.3,98.3,111.3,124.2,137.0,149.7,162.3,174.9,187.4,199.9,212.4,224.8,237.3,248.4,256.9,263.0,267.2,270.1,272.9,277.6,282.0,284.6,285.5,284.9,283.4,281.3,278.9,276.5,274.3,272.4,270.8,269.6,268.8,268.4,268.4,268.6,269.1,269.7,270.3,271.0,271.7,272.4,272.9,273.4,273.8,274.0,274.2,274.3,274.3,274.2,274.1,273.9,273.7,273.5,273.3,273.1,273.2,273.5,274.2,275.0,270.3,260.0,248.7,237.2,225.4,213.6,202.8,194.2,187.9,183.4,180.2,177.9,176.2,175.1,174.3,173.8,173.5,173.3,173.3],"phases":[[6,"uncover"],[28,"approach"],[52,"lower"],[64,"grasp"],[70,"test lift"],[90,"lift"],[132,"transport"],[144,"place"],[151,"release"]]},{"id":"07","name":"Tomato sauce","order":"AB","frame":6,"hit":0,"a":0,"b":0,"shared":44,"A":[264.4,273.7,282.2,288.1,291.6,293.2,289.4,279.0,265.5,250.4,234.6,219.8,207.7,199.1,193.4,189.9,188.2,187.5,187.5,188.0,188.7,189.7,190.7,191.7,192.7,193.4,193.9,194.2,194.2,194.1,193.8,193.4,192.9,192.3,191.7,191.0,190.2,189.4,188.5,187.4,186.2,184.6,182.7,180.4],"B":[264.4,273.7,282.2,288.1,291.6,293.2,289.4,279.0,265.5,250.4,234.6,219.8,207.7,199.1,193.4,189.9,188.2,187.5,187.5,188.0,188.7,189.7,190.7,191.7,192.7,193.4,193.9,194.2,194.2,194.1,193.8,193.4,192.9,192.3,191.7,191.0,190.2,189.4,188.5,187.4,186.2,184.6,182.7,180.4],"phases":[[6,"uncover"],[44,"approach"]]},{"id":"08","name":"Tomato sauce","order":"AB","frame":15,"hit":0,"a":0,"b":0,"shared":190,"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.4,264.8,248.9,231.7,215.5,203.6,195.7,189.9,186.2,184.0,182.9,182.5,182.4,182.5,182.8,183.1,183.3,183.5,183.8,184.2,184.9,185.9,187.0,188.4,190.1,192.0,193.9,189.9,179.9,168.4,156.2,143.8,131.0,118.1,105.0,92.3,80.4,68.7,58.0,50.6,48.5,49.0,49.5,49.9,50.2,50.4,50.5,50.6,50.6,50.6,50.6,50.5,50.4,50.2,50.0,49.8,49.9,50.1,50.4,50.7,51.0,51.2,51.3,51.3,51.2,51.0,50.8,50.7,53.4,57.3,60.7,63.3,65.2,66.8,68.1,69.3,70.4,71.4,72.5,73.5,77.9,86.5,95.5,104.8,114.5,124.8,135.7,146.9,158.1,169.3,180.4,191.6,202.9,214.3,225.8,237.4,247.7,255.6,261.2,265.0,267.6,269.4,270.5,270.5,270.0,269.3,268.7,268.2,267.7,267.4,267.2,267.0,267.0,267.0,267.0,267.1,267.1,267.2,267.2,267.3,267.3,267.3,267.3,267.3,267.2,267.2,267.5,268.4,269.8,271.4,273.0,274.3,275.2,275.7,275.9,275.7,275.2,274.6,274.1,273.7,273.5,267.9,256.7,244.2,231.4,218.9,208.1,199.7,193.7,189.4,186.4,184.2,182.7,181.6,180.8,180.3,180.1,180.6,181.3,182.0,182.7,183.2,183.8,189.2,200.6,213.2,226.0,238.8,251.6,264.4,276.0,285.3,292.0,296.7,299.8],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.4,264.8,248.9,231.7,215.5,203.6,195.7,189.9,186.2,184.0,182.9,182.5,182.4,182.5,182.8,183.1,183.3,183.5,183.8,184.2,184.9,185.9,187.0,188.4,190.1,192.0,193.9,189.9,179.9,168.4,156.2,143.8,131.0,118.1,105.0,92.3,80.4,68.7,58.0,50.6,48.5,49.0,49.5,49.9,50.2,50.4,50.5,50.6,50.6,50.6,50.6,50.5,50.4,50.2,50.0,49.8,49.9,50.1,50.4,50.7,51.0,51.2,51.3,51.3,51.2,51.0,50.8,50.7,53.4,57.3,60.7,63.3,65.2,66.8,68.1,69.3,70.4,71.4,72.5,73.5,77.9,86.5,95.5,104.8,114.5,124.8,135.7,146.9,158.1,169.3,180.4,191.6,202.9,214.3,225.8,237.4,247.7,255.6,261.2,265.0,267.6,269.4,270.5,270.5,270.0,269.3,268.7,268.2,267.7,267.4,267.2,267.0,267.0,267.0,267.0,267.1,267.1,267.2,267.2,267.3,267.3,267.3,267.3,267.3,267.2,267.2,267.5,268.4,269.8,271.4,273.0,274.3,275.2,275.7,275.9,275.7,275.2,274.6,274.1,273.7,273.5,267.9,256.7,244.2,231.4,218.9,208.1,199.7,193.7,189.4,186.4,184.2,182.7,181.6,180.8,180.3,180.1,180.6,181.3,182.0,182.7,183.2,183.8,189.2,200.6,213.2,226.0,238.8,251.6,264.4,276.0,285.3,292.0,296.7,299.8],"phases":[[15,"uncover"],[42,"approach"],[67,"lower"],[83,"grasp"],[95,"test lift"],[117,"lift"],[156,"transport"],[165,"place"],[178,"release"],[190,"retract"]]},{"id":"09","name":"Tomato sauce","order":"AB","frame":15,"hit":1,"a":0,"b":1,"shared":15,"uv":[94.84,137.17],"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.3,218.2,205.0,195.5,189.5,186.3,185.2,185.5,186.5,187.9,189.4,190.7,191.8,192.6,193.2,193.6,193.9,194.0,194.0,193.9,193.7,193.6,193.4,193.2,193.1,192.9,192.8,192.8,193.5,194.9,196.6,192.9,183.5,173.0,162.2,151.2,140.0,128.5,116.7,104.5,92.0,79.4,68.2,59.5,53.3,49.1,46.3,44.5,43.4,43.1,43.3,43.4,43.4,43.4,43.6,43.8,44.0,44.2,44.4,48.8,59.2,69.4,77.4,83.0,86.6,93.5,105.5,118.5,131.6,144.6,157.5,170.3,183.0,195.5,208.0,220.5,232.9,244.3,253.6,260.5,265.3,268.6,271.7,276.5,281.0,284.1,285.8,286.2,285.6,284.0,281.5,278.4,275.2,272.0,269.3,267.2,265.7,264.9,264.6,264.9,265.5,266.5,267.6,269.0,270.5,272.1,273.7,269.4,259.4,249.3,241.2,235.2,230.8,227.8,225.5,223.8,222.4,221.3,220.4,219.6,219.0,218.6,218.3,218.1,218.0,218.0],"phases":[[15,"uncover"],[49,"approach"],[65,"lower"],[77,"grasp"],[83,"test lift"],[100,"lift"],[125,"transport"],[135,"place"],[144,"release"]]},{"id":"10","name":"Tomato sauce","order":"BA","frame":15,"hit":0,"a":0,"b":0,"shared":53,"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.3,218.2,205.0,195.5,189.4,186.0,184.5,184.4,185.1,186.1,187.4,188.6,189.9,191.2,192.3,193.3,194.0,194.6,194.9,195.0,195.0,194.8,194.5,194.1,193.7,193.4,193.0,192.7,192.3,192.0,191.8,191.5,191.2,190.9,190.6],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.3,218.2,205.0,195.5,189.4,186.0,184.5,184.4,185.1,186.1,187.4,188.6,189.9,191.2,192.3,193.3,194.0,194.6,194.9,195.0,195.0,194.8,194.5,194.1,193.7,193.4,193.0,192.7,192.3,192.0,191.8,191.5,191.2,190.9,190.6],"phases":[[15,"uncover"],[53,"approach"]]},{"id":"11","name":"Tomato sauce","order":"BA","frame":15,"hit":1,"a":0,"b":1,"shared":15,"uv":[97.09,138.3],"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.8,234.3,218.2,205.0,195.5,189.6,186.5,185.4,185.7,186.7,188.1,189.5,190.8,191.8,192.6,193.2,193.6,193.8,193.9,193.9,193.8,193.7,193.6,193.4,193.2,193.1,192.9,192.8,192.7,193.1,194.2,195.7,191.9,182.4,171.8,161.1,150.2,139.1,127.7,116.1,104.1,91.8,79.4,68.4,59.9,53.8,49.5,46.7,44.8,43.7,43.1,43.2,43.4,43.4,43.4,43.5,43.6,43.8,44.0,44.2,48.7,59.1,69.4,77.4,83.0,86.6,93.6,105.6,118.6,131.7,144.8,157.7,170.5,183.2,195.8,208.3,220.7,233.1,244.5,253.8,260.5,265.3,268.6,271.7,276.2,280.2,282.6,283.3,282.8,281.4,279.5,277.4,275.3,273.3,271.6,270.2,269.2,268.6,268.3,268.2,268.4,268.8,269.3,269.9,270.5,271.2,271.7,272.3,272.7,273.1,273.6,274.2,275.1,276.0,271.5,261.5,250.5,239.2,229.0,221.0,215.2,210.9,207.8,205.5,203.7,202.3,201.2,200.3,199.5,199.0,198.6,198.3,198.2,198.2],"phases":[[15,"uncover"],[49,"approach"],[65,"lower"],[77,"grasp"],[83,"test lift"],[100,"lift"],[131,"transport"],[142,"place"],[151,"release"]]},{"id":"12","name":"Tomato sauce","order":"BA","frame":15,"hit":1,"a":0,"b":1,"shared":15,"uv":[117.01,129.87],"A":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1],"B":[264.5,273.7,282.2,288.1,291.6,293.2,293.6,293.2,292.4,291.5,290.6,289.8,289.0,287.8,286.1,278.6,265.6,250.9,234.6,218.8,205.9,196.9,191.4,188.5,187.4,187.6,188.3,189.4,190.4,191.4,192.1,192.8,193.2,193.5,193.7,193.7,193.7,193.6,193.5,193.4,193.3,193.4,194.1,195.4,197.0,193.1,183.6,172.9,161.9,150.6,139.0,127.0,114.8,102.1,89.1,76.5,65.7,57.5,51.7,47.9,45.4,44.0,43.2,43.3,43.6,43.9,44.2,44.5,45.0,45.2,45.2,45.1,45.1,45.1,45.1,45.1,45.0,49.3,59.4,69.2,76.9,82.3,85.9,92.8,104.5,117.3,130.2,143.0,155.8,168.5,181.2,193.8,206.4,218.9,231.5,243.3,253.1,260.3,265.5,269.0,271.0,270.5,269.1,267.8,266.8,266.3,266.0,266.0,266.5,267.7,269.5,271.6,273.8,275.7,277.4,278.6,279.5,280.1,280.4,280.6,280.9,281.3,281.8,282.3,282.8,283.2,283.6,283.8,283.9,284.0,283.9,283.8,283.6,283.2,282.8,282.4,281.8,281.2,280.5,279.7,278.9,273.0,261.9,249.6,237.0,225.6,216.7,210.1,205.3,202.0,199.6,198.0,196.8,196.1,195.7,195.5,195.6,195.8,196.1],"phases":[[15,"uncover"],[45,"approach"],[65,"lower"],[77,"grasp"],[83,"test lift"],[100,"lift"],[141,"transport"],[150,"place"],[159,"release"]]}];
  const slider=byId('pairStep');
  let chosen;
  function plot(){
    const d=chosen, n=+slider.value, x=i=>38+(i-1)*470/(d.B.length-1);
    const top=Math.ceil(Math.max(...d.A,...d.B)/100)*100, y=h=>142-h*128/top;
    const point=(k,i)=>x(i+1)+','+y(k);
    const line=(a,c,w,dash)=>'<polyline fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'" points="'+a.map(point).join(' ')+'"/>';
    const grid=[0,top/2,top].map(h=>'<path d="M38 '+y(h)+'H508" stroke="#dce4ee"/><text x="0" y="'+(y(h)+4)+'">'+h+'</text>').join('');
    byId('heightPlot').innerHTML=grid+line(d.B,'#0069d8',3,'none')+line(d.A,'#b74713',3,'5 4')+
      '<path d="M'+x(d.frame)+' 8V142" stroke="#718497" stroke-dasharray="3 4"/><path d="M'+x(n)+' 8V142" stroke="#15243b"/><circle cx="'+x(n)+'" cy="'+y(d.B[n-1])+'" r="5" fill="#0069d8" stroke="white"/><text x="38" y="163">Step 1</text><text x="508" y="163" text-anchor="end">'+d.B.length+'</text>';
    const phase=d.phases.find(([end])=>n<=end)[1];
    byId('phaseReadout').textContent='Step '+n+'  ·  '+phase+'  ·  A '+(n>d.A.length?'stopped':d.A[n-1].toFixed(1)+' mm')+'  ·  B '+d.B[n-1].toFixed(1)+' mm';
  }
  function selectPair(i){
    const d=chosen=pairs[i-1];
    document.querySelectorAll('#layouts button').forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i-1)));
    byId('viewFrame').src='paper/plus'+d.id+'.png';
    byId('viewFrame').alt=d.name+' simulation at step '+d.frame;
    const marker=byId('viewPoint');
    marker.hidden=!d.hit;
    if(d.hit){marker.style.left=d.uv[0]*100/256+'%';marker.style.top=d.uv[1]*100/256+'%'}
    byId('viewCaption').textContent='Step '+d.frame+' · 256 × 256 RGB'+(d.hit?' · Projected center ('+d.uv.join(', ')+') px':' · No recovery');
    byId('pairName').textContent=d.id+' / '+d.name;
    byId('pairOrder').textContent=d.order[0]+' ran first';
    byId('pairFinding').textContent=d.hit?'The first 15 commands and the step-15 RGB-D observations matched. A had no usable skill. B recovered the target and began its approach at step 16.':
      'All '+d.shared+' commands matched. '+(d.a?'Both completed the task without recovery.':d.B.length<=53?'Both stopped during approach. Neither attempted a grasp.':'Both entered the release phase. Neither completed the task.');
    byId('outcomes').innerHTML=['A','B'].map(k=>'<strong>'+k+' · '+(d[k.toLowerCase()]?'Pass':'Fail')+' / '+d[k].length+' steps</strong>').join('');
    slider.max=d.B.length;
    slider.value=d.frame+1;
    plot();
  }
  byId('layouts').innerHTML=pairs.map((d,i)=>'<button data-pick="'+(i+1)+'" aria-label="Pair '+d.id+' '+d.name+'"><img alt="" width="70" height="70" src="paper/plus'+d.id+'.png">'+d.id+'</button>').join('');
  document.querySelectorAll('[data-pick]').forEach(b=>b.onclick=()=>selectPair(+b.dataset.pick));
  on('pairStep','input',plot);
  on('toFrame','click',()=>{slider.value=chosen.frame;plot()});
  on('toEnd','click',()=>{slider.value=slider.max;plot()});
  const count=fn=>pairs.filter(fn).length;
  byId('pairTotals').textContent='Across '+pairs.length+' pairs, A succeeded on '+count(d=>d.a)+' and B on '+count(d=>d.b)+'. Recovery triggered in '+count(d=>d.hit)+' pairs. Of the others, '+count(d=>!d.hit&&d.b)+' passed together and '+count(d=>!d.hit&&!d.b)+' failed together. Try pair 10 for a failed approach.';
  selectPair(12);

  const runs=['A','B','P'], data=window.airDiveStudyRows;
  const early=(e,us)=>e.motion!==null && e.motion<us;
  const state=(e,us)=>early(e,us)?(e.success?'blue':'peach'):'gray';
  function changeDeadline(){
    const t=+byId('limit').value, us=Math.round(t*1e6);
    byId('limitval').value=t.toFixed(1)+' s';
    document.querySelectorAll('[data-time]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.time===t)));
    const counts={};
    byId('stripes').innerHTML=runs.map(k=>{
      const a=data.map(row=>state(row[k],us));
      const n=counts[k]=a.filter(s=>s==='blue').length;
      const dots=a.map((s,i)=>'<i title="Input '+data[i].id+' · '+({blue:'Timely success',peach:'Timely motion, then failure',gray:'Late or missing motion'})[s]+'" class="'+s+'"></i>').join('');
      return '<div class="stripe"><b>'+k+'</b><div aria-hidden="true">'+dots+'</div><strong>'+n+' / 54</strong></div>';
    }).join('');
    const delta=counts.P-counts.B;
    byId('winner').textContent=delta===0?'B and P tie':delta>0?'P leads B by '+delta:'B leads P by '+(-delta);
    let shared=0, gain=0, loss=0, enter=0, exit=0;
    for(const {P,B} of data){
      const p=early(P,us),b=early(B,us);
      if(p&&b){shared++;gain+=+(P.success>B.success);loss+=+(P.success<B.success)}
      else if(p)enter+=P.success;else if(b)exit+=B.success;
    }
    byId('why').textContent='Both runs met the deadline on '+shared+' inputs. On these, P gained '+gain+' successes and lost '+loss+' relative to B. Another '+enter+' successes met the deadline only in P and '+exit+' only in B.';
    const length=e=>e.success && early(e,us)?us-e.motion:0;
    const total=data.reduce((sum,{P,B})=>sum+length(P)-length(B),0);
    const area=total/data.length/1000;
    const signed=x=>(x<0?'−':x>0?'+':'')+Math.abs(x).toFixed(2);
    byId('area').textContent='Area between success curves (P − B) from 0 to '+t.toFixed(1)+' s   '+signed(area)+' ms per input.';
    byId('meaning').textContent=us?'If every deadline in this window is equally likely, the mean difference is '+signed(total*100/(us*data.length))+' percentage points. This measures how the two success rates compare across deadlines.':'Choose a positive deadline to compare averages.';
  }
  on('limit','input',changeDeadline);
  document.querySelectorAll('[data-time]').forEach(b=>b.onclick=()=>{byId('limit').value=b.dataset.time;changeDeadline()});
  changeDeadline();

  const trace=window.gripperRecord;
  let running=0;
  function jaw(i,step){
    const revised=i===2, [measured,command]=trace[step].slice(i,i+2),color=revised?'#0665c9':'#c84e25';
    const offset=measured*58,goal=command*58;
    const curve=trace.slice(0,653).map((r,k)=>(k===0?'M':'L')+(20+320*k/652).toFixed(2)+' '+(201-42*r[i]).toFixed(2)).join('');
    const x=20+320*step/652;
    return '<article class="jaw"><div class="jawhead"><strong>'+(revised?'Revision':'Original')+'</strong><small style="color:'+color+'">'+(revised?'Passed · 652 steps':'Failed · 973 steps')+'</small></div>'+
      '<svg viewBox="0 0 360 220" role="img" aria-label="Left gripper at step '+step+'. Measured '+measured.toFixed(3)+', target '+command.toFixed(3)+'">'+
      '<g fill="#263c54"><rect x="161" y="9" width="38" height="24" rx="5"/><rect x="91" y="30" width="178" height="25" rx="5"/></g><path d="M108 43H252" stroke="#7790a9" stroke-width="5" stroke-linecap="round"/>'+
      [-1,1].map(dir=>'<path d="M'+(180+dir*goal)+' 58V139" stroke="#7894ad" stroke-width="1.7" stroke-dasharray="4 4"/><g transform="translate('+(180+dir*offset)+' 46) scale('+dir+' 1)"><path d="M-5 -6H16V38L10 49V82H-1V43L3 35V14H-5Z" fill="'+color+'"/><rect x="-4" y="54" width="6" height="28" rx="1" fill="#182f46"/></g>').join('')+
      '<path d="M'+(180-offset+5)+' 107H'+(180+offset-5)+'" stroke="'+color+'" stroke-width="1.6"/><path d="M20 203H340M20 158H340" stroke="#cedcea"/><path d="'+curve+'" fill="none" stroke="'+color+'" stroke-width="2"/><path d="M'+x+' 151V208" stroke="#172740" stroke-width="1"/><circle cx="'+x+'" cy="'+(201-42*measured)+'" r="4" fill="'+color+'" stroke="white"/></svg>'+
      '<div class="jawnums"><span>Target '+command.toFixed(3)+'</span><span>Measured '+measured.toFixed(3)+'</span></div></article>';
  }
  function renderTrace(){
    const step=+byId('step').value;
    byId('jaws').innerHTML=jaw(0,step)+jaw(2,step);
    byId('steplabel').value='Step '+step;
  }
  function stop(){
    clearInterval(running);running=0;byId('traceplay').textContent='▶ Play';byId('traceplay').setAttribute('aria-label','Play recorded steps');
  }
  on('traceplay','click',()=>{
    if(running){stop();return}
    if(+byId('step').value===652)byId('step').value=0;
    byId('traceplay').textContent='Ⅱ Pause';byId('traceplay').setAttribute('aria-label','Pause recorded steps');
    running=setInterval(()=>{byId('step').stepUp();renderTrace();if(+byId('step').value===652)stop()},1000/12);
  });
  on('step','input',()=>{stop();renderTrace()});on('goto47','click',()=>{stop();byId('step').value=47;renderTrace()});renderTrace();
  // The four brush descents in execution order. Positions and jaw widths are in mm.
  const brushTrials = [
    {"version":"B","target":[77.3508066,-11.427889,814.5],"end":[75.4664176,-8.3137681,831.9369672],"blocked":true,"reached":false,"openStep":845,"recloseStep":851,"holding":true,"width":20.0,"score":25,"success":false},
    {"version":"A","target":[94.9975701,-5.6979601,814.5],"end":[95.2225485,-1.5669894,830.7663813],"blocked":true,"reached":false,"openStep":856,"recloseStep":863,"holding":false,"width":0.0,"score":25,"success":false},
    {"version":"A","target":[79.251721,-8.5339303,814.5],"end":[77.3084385,-5.9436617,830.6628122],"blocked":true,"reached":false,"openStep":844,"recloseStep":851,"holding":true,"width":3.8,"score":25,"success":false},
    {"version":"B","target":[75.771824,-30.4113407,814.5],"end":[75.7663496,-30.1251682,815.3256583],"blocked":false,"reached":true,"openStep":812,"recloseStep":820,"holding":false,"width":0.0,"score":0,"success":false}
  ];
  const brushButtons = brushTrials.map((trial, i) => {
    const error = Math.hypot(...trial.target.map((v, j) => v - trial.end[j]));
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-controls', 'brushReading');
    button.innerHTML = '<span>Run '+(i+1)+' · '+trial.version+'</span>'+
      '<span class="brushTrack" aria-hidden="true"><i style="width:'+(100*error/20)+'%"></i></span>'+
      '<b>'+error.toFixed(2)+' mm</b>';
    button.addEventListener('click', () => showBrush(i));
    byId('brushChoices').appendChild(button);
    return button;
  });

  function showBrush(i) {
    const trial = brushTrials[i];
    brushButtons.forEach((b, j) => b.setAttribute('aria-pressed', String(i===j)));
    byId('brushStatus').textContent = 'Run '+(i+1)+' · '+(trial.blocked?'Blocked':'Unblocked')+
      ' · '+(trial.reached?'Target reached':'Target missed');
    byId('brushOpen').textContent = 'Ended at step '+trial.openStep;
    byId('brushReclose').textContent = 'Reclosed at step '+trial.recloseStep;
    byId('brushGrip').textContent = trial.width.toFixed(1)+' mm · '+(trial.holding?'Holding':'No hold');
    byId('brushCarry').textContent = trial.holding && trial.width>6 ? 'Passed' : 'Failed';
    byId('brushScore').textContent = trial.score+' points · '+(trial.success?'Success':'Failure');
  }
  showBrush(0);

  // Original laptop blocks. Offsets are high waypoint minus returned hand, in mm.
  const lidTrials = [
    {"block":"laptop","period":1,"arm":"A","score":20,"high_miss_mm":195.1,"dx_mm":13.670159,"dy_mm":189.772671,"dz_mm":-43.030738,"guard_logged":0,"home_call":14,"before_home_steps":48,"reset_joint_code":1,"grip_joint_code":1,"high_joint_code":1,"steps":675,"success":0,"feedback_us":803871},
    {"block":"laptop","period":2,"arm":"B","score":0,"high_miss_mm":195.1,"dx_mm":13.670159,"dy_mm":189.772671,"dz_mm":-43.030738,"guard_logged":1,"home_call":9,"before_home_steps":5,"reset_joint_code":1,"grip_joint_code":1,"high_joint_code":1,"steps":640,"success":0,"feedback_us":808703},
    {"block":"laptop","period":3,"arm":"B","score":0,"high_miss_mm":194.5,"dx_mm":13.459583,"dy_mm":189.084243,"dz_mm":-43.730738,"guard_logged":1,"home_call":9,"before_home_steps":5,"reset_joint_code":1,"grip_joint_code":1,"high_joint_code":2,"steps":639,"success":0,"feedback_us":807675},
    {"block":"laptop","period":4,"arm":"A","score":20,"high_miss_mm":195.1,"dx_mm":13.670159,"dy_mm":189.772671,"dz_mm":-43.030738,"guard_logged":0,"home_call":14,"before_home_steps":48,"reset_joint_code":1,"grip_joint_code":1,"high_joint_code":1,"steps":783,"success":0,"feedback_us":798341},
    {"block":"laptop_random","period":1,"arm":"B","score":20,"high_miss_mm":147.8,"dx_mm":6.869691,"dy_mm":145.578865,"dz_mm":-24.730738,"guard_logged":1,"home_call":9,"before_home_steps":5,"reset_joint_code":1,"grip_joint_code":1,"high_joint_code":1,"steps":800,"success":0,"feedback_us":866714},
    {"block":"laptop_random","period":2,"arm":"A","score":0,"high_miss_mm":131.7,"dx_mm":8.520326,"dy_mm":130.584443,"dz_mm":-14.430738,"guard_logged":0,"home_call":14,"before_home_steps":47,"reset_joint_code":2,"grip_joint_code":2,"high_joint_code":2,"steps":698,"success":0,"feedback_us":844549},
    {"block":"laptop_random","period":3,"arm":"A","score":20,"high_miss_mm":131.7,"dx_mm":8.520326,"dy_mm":130.584443,"dz_mm":-14.430738,"guard_logged":0,"home_call":14,"before_home_steps":47,"reset_joint_code":2,"grip_joint_code":2,"high_joint_code":2,"steps":795,"success":0,"feedback_us":880186},
    {"block":"laptop_random","period":4,"arm":"B","score":0,"high_miss_mm":131.7,"dx_mm":8.520326,"dy_mm":130.584443,"dz_mm":-14.430738,"guard_logged":1,"home_call":9,"before_home_steps":5,"reset_joint_code":2,"grip_joint_code":2,"high_joint_code":2,"steps":752,"success":0,"feedback_us":840705}
  ];
  const lidButtons = lidTrials.map((trial, i) => {
    const standard = trial.block === 'laptop';
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = trial.arm + trial.period;
    button.setAttribute('aria-label', (standard ? 'Standard' : 'Randomized') +
      ' layout, program ' + trial.arm + ', period ' + trial.period);
    button.setAttribute('aria-controls', 'lidReading lidGeometry');
    button.addEventListener('click', () => showLid(i));
    byId(standard ? 'lidStandard' : 'lidRandom').appendChild(button);
    return button;
  });

  function showLid(i) {
    const t = lidTrials[i];
    lidButtons.forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
    const side = Math.hypot(t.dx_mm, t.dy_mm);
    const down = 30 - t.dz_mm;
    const angle = Math.atan2(side, down) * 180 / Math.PI;
    // Shared scale along both axes. The planned vertical segment spans 39 SVG units.
    const x = 25 + 1.3 * side;
    const y = 49 + 1.3 * down;
    byId('lidSide').setAttribute('d', 'M25 49 H' + x);
    byId('lidDown').setAttribute('d', 'M' + x + ' 49 V' + y);
    byId('lidDirect').setAttribute('d', 'M25 49 L' + x + ' ' + y);
    byId('lidPlan').setAttribute('transform', 'translate(' + x + ' ' + (y - 39) + ')');
    byId('lidSideText').setAttribute('x', (25 + x) / 2);
    byId('lidSideText').textContent = side.toFixed(3) + ' mm sideways';
    byId('lidDownText').textContent = down.toFixed(3) + ' mm down';
    byId('lidAngle').textContent = angle.toFixed(1) + '° from vertical';
    byId('lidGeometry').textContent = [byId('lidSideText'), byId('lidDownText'), byId('lidAngle')]
      .map(label => label.textContent).join(', ');
    byId('lidBranch').textContent = t.arm + t.period + (t.guard_logged ?
      ' · Exited, opened and requested home' : ' · Tried descent, blocked, closed without a hold');
    byId('lidMiss').textContent = t.high_miss_mm.toFixed(1) + ' mm';
    byId('lidLocal').textContent = t.before_home_steps;
    byId('lidEpisode').textContent = t.steps + ' steps';
    byId('lidOutcome').textContent = t.score + ' points · ' + (t.success ? 'Success' : 'Failure');
  }
  showLid(0);

  // This example uses tenths so that equality with the incumbent is exact.
  function scoreBound() {
    const edge = Math.round(10 * Number(byId('edgeScore').value));
    const ceiling = edge + 15;
    const show = n => (n / 10).toFixed(1);
    byId('edgeValue').value = show(edge);
    byId('scoreEdge').style.width = (edge / 45 * 100) + '%';
    const choice = ceiling < 30 ? 'Skip contrast' :
      ceiling === 30 ? 'Possible tie · Evaluate contrast' : 'Evaluate contrast';
    byId('scoreResult').value = show(edge) + ' + 1.5 = ' + show(ceiling) + ' · ' + choice;
  }
  on('edgeScore', 'input', scoreBound);
  scoreBound();

  on('copy','click',async()=>{
    const text=byId('citation').textContent;
    let ok=false;
    try{await navigator.clipboard.writeText(text);ok=true}catch{
      const selection=getSelection(),range=document.createRange(); range.selectNodeContents(byId('citation'));selection.removeAllRanges();selection.addRange(range);
      try{ok=document.execCommand('copy')}catch{}
    }
    byId('copy').textContent=ok?'Copied':'Select and copy';
    setTimeout(()=>byId('copy').textContent='Copy BibTeX',2400);
  });
})();
// Show the matching evidence panel on entry, including previously shared deep links.
(() => {
  const openTarget = hash => {
    const node = document.getElementById(hash.slice(1));
    if (!node) return;
    let folded = false;
    for (let p=node; p; p=p.parentElement) {
      if (p.tagName === 'DETAILS' && !p.open) { p.open = true; folded = true; }
    }
    if (folded) requestAnimationFrame(() => node.scrollIntoView({block:'start'}));
  };
  window.addEventListener('hashchange', () => openTarget(location.hash));
  document.addEventListener('click', e => {
    const a=e.target.closest('a[href^="#"]');
    if (a && !e.ctrlKey && !e.metaKey && !e.shiftKey) openTarget(a.hash);
  });
  openTarget(location.hash);

  const toggle = document.getElementById('filmMotion');
  if (!toggle || !('IntersectionObserver' in window)) return;
  const groups = new Map(), visible = new Set();
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let automatic = !reduced.matches && !navigator.connection?.saveData;
  const refreshLabel = () => toggle.textContent = automatic ? 'Pause videos' : 'Play videos';
  const observer = new IntersectionObserver(entries => {
    for (const e of entries) {
      const g=groups.get(e.target);
      if (e.isIntersecting && e.intersectionRatio>=.25) {
        visible.add(g);
        if (automatic && !g.manual && !document.hidden) g.start();
      } else {
        visible.delete(g);
        g.stop();
      }
    }
  }, {threshold:[0,.25]});
  function watch(node,g) { groups.set(node,g); observer.observe(node); }
  for (const video of document.querySelectorAll('.cinema video[loop]')) {
    let expectedPause=false;
    const g={
      manual:false,
      start() { if (video.paused) video.play().catch(()=>{}); },
      stop() {
        if (!video.paused && !document.pictureInPictureElement?.isSameNode(video)) {
          expectedPause=true; video.pause();
        }
      }
    };
    video.addEventListener('pause',()=>{ if (!expectedPause) g.manual=true; expectedPause=false; });
    video.addEventListener('play',()=>{ g.manual=false; });
    watch(video,g);
  }
  for (const node of document.querySelectorAll('.filmPair')) {
    const videos=[...node.querySelectorAll('video')];
    const bar=node.querySelector('.filmSeek'), button=bar.querySelector('button');
    const range=bar.querySelector('input'), output=bar.querySelector('output');
    const end=Number(range.max), fps=20;
    const lead=videos.find(v=>Number(v.dataset.steps)===end);
    let running=false, raf=0, generation=0;
    const status=()=>{button.textContent=running?'Pause':'Play';};
    function display(n) {
      range.value=n; output.value=n+' / '+end;
    }
    function seek(n) {
      for (const v of videos) v.currentTime=Math.min(n,Number(v.dataset.steps))/fps;
      display(n);
    }
    function tick(){
      if (!running) return;
      const t=lead.currentTime;
      if (lead.ended) {
        if (automatic && visible.has(g)) {g.stop();seek(0);g.start();}
        else {g.stop();display(end);}
        return;
      }
      display(Math.min(end,Math.floor(t*fps)));
      for (const v of videos) if (v!==lead && !v.seeking && !v.ended &&
        Math.abs(v.currentTime-t)>.07) v.currentTime=Math.min(t,Number(v.dataset.steps)/fps);
      raf=requestAnimationFrame(tick);
    }
    const g={
      manual:false,
      start(){
        if (running) return;
        if (lead.ended || +range.value===end) seek(0);
        const token=++generation;
        running=true;status();
        Promise.all(videos.filter(v=>+range.value<+v.dataset.steps).map(v=>v.play())).then(()=>{
          if (token===generation && running) tick();
        }).catch(()=>{if(token===generation)g.stop();});
      },
      stop(){
        generation++;running=false;cancelAnimationFrame(raf);
        videos.forEach(v=>v.pause());status();
      }
    };
    function togglePair(){ g.manual=running;running?g.stop():g.start(); }
    button.addEventListener('click',togglePair);
    range.addEventListener('input',()=>{g.manual=true;g.stop();seek(+range.value);});
    for (const v of videos) {
      v.controls=false;v.addEventListener('click',togglePair);
      v.addEventListener('error',()=>{g.stop();videos.forEach(a=>a.controls=true);bar.hidden=true;});
    }
    bar.hidden=false;watch(node,g);
  }
  function update() {
    refreshLabel();
    for (const g of groups.values()) {
      if (!automatic || document.hidden) g.stop();
      else if (!g.manual && visible.has(g)) g.start();
    }
  }
  toggle.addEventListener('click',()=>{
    automatic=!automatic;for (const g of groups.values()) g.manual=false;update();
  });
  document.addEventListener('visibilitychange',update);
  reduced.addEventListener?.('change',e=>{if(e.matches){automatic=false;update();}});
  toggle.hidden=false;refreshLabel();
})();

// Compare matched review policies and inspect evaluation coverage.
(() => {
  'use strict';
  const id = name => document.getElementById(name);
  const scope = id('benchScope');
  const picker = id('queryGroup');
  function showCoverage() {
    let shown = 0;
    for (const row of id('benchMatrix').querySelectorAll('tbody tr')) {
      row.hidden = scope.value !== 'all' && row.dataset.scope !== scope.value;
      if (!row.hidden) shown += 1;
    }
    id('benchCount').textContent = shown + (shown === 1 ? ' row' : ' rows');
  }
  function showQueries() {
    const records = JSON.parse(picker.selectedOptions[0].dataset.results);
    const rows = id('queryBars').querySelectorAll('.qRow');
    const peak = Math.max(...records.map(v => v[2]));
    records.forEach(([n,wins,queries], j) => {
      rows[j].querySelector('.qTrack span').style.width = (100 * queries / peak) + '%';
      rows[j].children[2].textContent = queries + ' queries';
      rows[j].children[3].textContent = wins + '/' + n + ' solved';
    });
    const early = records[1][3] - records[2][3];
    const late = records[1][4] - records[2][4];
    const views = records[2][3] + records[2][4];
    id('qText').textContent = 'Compared with always reviewing, selective review skipped ' +
      early + ' rereads at target selection and ' + late + ' after lift. Extra overhead views per policy (always and selective) were ' + views + '.';
  }
  scope.addEventListener('change', showCoverage);
  picker.addEventListener('change', showQueries);
  id('benchControls').hidden = false;
  id('queryControls').hidden = false;
  showCoverage();
  showQueries();
})();

// Inspect a bound on two center estimates. The image and episode stay fixed.
(() => {
  'use strict';
  const el = name => document.getElementById(name);
  const input = el('anchorLimit');
  const midpoint = 18.872125520604552;
  const radius = 0.6243023183447102 / 2;
  function update() {
    const limit = Number(input.value);
    el('anchorMM').textContent = limit.toFixed(1) + ' mm';
    el('anchorAnswer').textContent = limit < midpoint - radius
      ? 'Both estimates must fall outside the tolerance.'
      : limit < midpoint ? 'At least one estimate must fall outside the tolerance.'
      : limit < midpoint + radius ? 'The bound alone cannot decide whether both estimates pass.'
      : 'Both estimates satisfy the position check. Other conditions still apply.';
  }
  input.addEventListener('input', update);
  el('anchorReset').addEventListener('click', () => { input.value = '15'; update(); });
  el('anchorSlider').hidden = false;
  update();
})();

// The sensitivity set reuses seven of the eight diagnostic layouts.
(() => {
  'use strict';
  const scope = document.getElementById('faultScope');
  const lines = document.querySelectorAll('#faultComparison .faultLine');
  const counts = {
    all: [[40,0,0],[24,8,8],[0,16,16],[16,0,0],[16,9,5]],
    stable: [[35,0,0],[21,7,7],[0,14,14],[14,0,0],[14,7,4]]
  };
  function draw() {
    const stable = scope.value === 'stable';
    const n = stable ? 7 : 8;
    counts[scope.value].forEach((record,i) => {
      record.forEach((value,j) => { lines[i].children[j+1].textContent = String(value); });
    });
    document.getElementById('faultNote').textContent =
      'Every schedule solved ' + n + '/' + 3*n + '. Only the unmodified cases succeeded.';
  }
  scope.addEventListener('change', draw);
  document.getElementById('faultControls').hidden = false;
  draw();
})();

// Recorded remaining steps for the two groups of disagreements.
(() => {
  const get = id => document.getElementById(id);
  const limit = get('reserveLimit');
  if (!limit) return;
  const [losses, wins] = JSON.parse(limit.dataset.remaining);
  const strip = get('reserveStrip');
  function renderReserve() {
    const b = Number(limit.value);
    const count = steps => steps.filter(n => n >= b).length;
    const solved = count(wins);
    const failed = count(losses);
    const total = solved + failed;
    const tooLate = wins.length + losses.length - total;
    strip.style.setProperty('--edge', (100 * total / (wins.length + losses.length)) + '%');
    strip.setAttribute('aria-label', solved + ' successes meet the time requirement, ' +
      failed + ' failures meet it and ' + tooLate + ' failures do not.');
    get('reserveValue').textContent = String(b);
    get('reserveAnswer').textContent = total + ' meet the time requirement. At most ' + failed + ' failures could be recovered.';
  }
  limit.addEventListener('input', renderReserve);
  get('reserveReset').addEventListener('click', () => { limit.value = '120'; renderReserve(); });
  get('reserveControls').hidden = false;
  renderReserve();
})();

// Compare the same layouts under each retry policy.
(() => {
  const get = id => document.getElementById(id);
  const study = get('naturalLifts');
  if (!study) return;
  const records = JSON.parse(study.dataset.lifts);
  const choice = get('naturalTask');
  const rows = Array.from(get('naturalGrid').children);
  function drawLifts() {
    const task = Number(choice.value);
    const subset = records.filter(r => !task || r[0] === task);
    const totals = rows.map((row,i) => {
      const count = subset.reduce((n,r) => n + r[i+1],0);
      row.children[2].textContent = count + '/' + subset.length;
      row.children[1].replaceChildren(...subset.map(r => {
        const cell = document.createElement('i');
        cell.className = r[i+1] ? 'kept' : r[1] ? 'lost' : 'miss';
        return cell;
      }));
      return count;
    });
    get('naturalAnswer').textContent = 'Confirmation preserves ' + (totals[3]-totals[1]) +
      ' successes over direct retry and adds ' + (totals[3]-totals[0]) + ' over continuation.';
  }
  choice.addEventListener('change',drawLifts);
  get('naturalControls').hidden = false;
  drawLifts();
})();

// Compare bowl choices on matching layouts, ordered by task within each axis.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const study = byId('targetChoice');
  if (!study) return;
  const axis = byId('choiceAxis');
  const metric = byId('choiceMetric');
  const controls = byId('choiceControls');
  const groups = byId('choiceGroups');
  const key = byId('choiceKey');
  const answer = byId('choiceAnswer');
  const rows = [...study.querySelectorAll('tr[data-mode]')];
  if (!axis || !metric || !controls || !groups || !key || !answer || rows.length !== 6) return;

  if (rows.some(row => row.cells.length !== 4 || !row.cells[1].firstElementChild)) return;

  // Candidate coverage, choice, lift, native, stable, final, then total image reads.
  // Each bit is one layout. Gate totals count requests, unique matches and switches.
  const choiceTrials = {
    "object": {
      "original": ["000000111", "000111111", "000111111", "000111111", "000111111", "000111111", 27],
      "frame": ["000000111", "000000111", "000000111", "000000111", "000000110", "000000111", 9],
      "height": ["110111111", "110111111", "110111111", "110111111", "110111110", "110111111", 9],
      "support": ["110111111", "110111111", "110111111", "110111111", "110111110", "110111111", 9],
      "gated": ["110111111", "110111111", "110111111", "110111111", "110111110", "110111111", 17],
      "wait": ["110111111", "110111111", "110111111", "110111111", "110111110", "110111111", 9],
      "gate": [8, 8, 0]
    },
    "lan": {
      "original": ["111111111", "111111111", "111111111", "111111111", "111111111", "111111111", 9],
      "frame": ["111111111", "111111111", "111111111", "111111111", "111111111", "111111111", 9],
      "height": ["111111111", "111111111", "111111111", "111111111", "111111111", "111111111", 9],
      "support": ["111111111", "111111111", "111111111", "111111111", "111111111", "111111111", 9],
      "gated": ["111111111", "111111111", "111111111", "111111111", "111111111", "111111111", 18],
      "wait": ["111111111", "111111111", "111111111", "111111111", "111111111", "111111111", 9],
      "gate": [9, 6, 0]
    },
    "swap": {
      "original": ["111111111", "111111111", "000111111", "000111111", "000011111", "000111111", 9],
      "frame": ["111111111", "111111111", "000111111", "000111111", "000011111", "000111111", 9],
      "height": ["111111111", "111111111", "000111111", "000111111", "000011111", "000111111", 9],
      "support": ["111111111", "111111111", "000111111", "000111111", "000011111", "000111111", 9],
      "gated": ["111111111", "111111111", "000111111", "000111111", "000011111", "000111111", 18],
      "wait": ["111111111", "111111111", "000111111", "000111111", "000011111", "000111111", 9],
      "gate": [9, 6, 0]
    }
  };
  function drawChoice() {
    const all = axis.value === 'all';
    const axes = all ? Object.keys(choiceTrials) : [axis.value];
    const selected = axes.map(name => choiceTrials[name]);
    const labels = all ? ['Object','Lan','Swap'] : axis.value === 'object' ? ['S5','S8','S10'] : ['S4','S5','S8'];
    const bits = mode => selected.map(group => group[mode][metric.value]).join('');
    const baseline = bits('original');
    const height = bits('height');
    const header = labels.map(label => {
      const span = document.createElement('span');
      span.textContent = label;
      return span;
    });
    groups.replaceChildren(...header);
    for (const row of rows) {
      const mode = row.dataset.mode;
      const values = bits(mode);
      const cells = Array.from(values, (hit, i) => {
        const cell = document.createElement('i');
        cell.className = hit === baseline[i] ? (hit === '1' ? 'pass' : 'miss') : (hit === '1' ? 'gain' : 'loss');
        cell.setAttribute('aria-hidden', 'true');
        return cell;
      });
      const track = row.cells[1].firstElementChild;
      track.replaceChildren(...cells);
      track.className = all ? 'byAxis' : 'byTask';
      const count = Array.from(values).filter(hit => hit === '1').length;
      track.setAttribute('role', 'img');
      track.setAttribute('aria-label', labels.map((label, i) => {
        const size = values.length / 3;
        const group = values.slice(i * size, (i + 1) * size);
        return label + ' ' + Array.from(group).filter(hit => hit === '1').length + ' of ' + size;
      }).join(', '));
      row.cells[2].textContent = count + '/' + values.length;
      row.cells[3].textContent = selected.reduce((sum, group) => sum + group[mode][6], 0);
    }
    const changes = value => Array.from(height).filter((hit,i) => hit === value && hit !== baseline[i]).length;
    const totals = [0,1,2].map(i => selected.reduce((sum,group) => sum + group.gate[i], 0));
    answer.textContent = axis.selectedOptions[0].textContent + ' · ' + metric.selectedOptions[0].textContent +
      '. Compared with Original, Height gained ' + changes('1') + ' and lost ' + changes('0') + '. Gated used ' +
      totals[0] + ' extra views, found ' + totals[1] + ' unique matches and switched ' + totals[2] + ' times.';
  }
  axis.addEventListener('change', drawChoice);
  metric.addEventListener('change', drawChoice);
  drawChoice();
  key.hidden = controls.hidden = false;
})();

// Compare the same five policies within each of three disjoint sets of layouts.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const table = byId('refitTable');
  const controls = byId('refitControls');
  const metric = byId('refitMetric');
  if (!table || !controls || !metric) return;

  // Native, stable, correct choice, changed first command vs Height, extra images, return p95 (ms).
  const refitTrials = {
    "natural": {
      "n": 24,
      "height": [21, 21, 22, 0, 0, 99],
      "wait": [21, 21, 22, 0, 0, 921],
      "rank": [21, 21, 22, 0, 24, 943],
      "add": [23, 23, 24, 2, 24, 909],
      "refit": [23, 23, 24, 2, 0, 343]
    },
    "support": {
      "n": 8,
      "height": [8, 7, 8, 0, 0, 131],
      "wait": [8, 7, 8, 0, 0, 1108],
      "rank": [8, 7, 8, 0, 8, 1103],
      "add": [8, 7, 8, 0, 8, 1158],
      "refit": [8, 7, 8, 0, 0, 341]
    },
    "sensor": {
      "n": 9,
      "height": [3, 2, 3, 0, 0, 90],
      "wait": [3, 2, 3, 0, 0, 943],
      "rank": [3, 2, 3, 0, 9, 846],
      "add": [9, 8, 9, 6, 9, 940],
      "refit": [3, 2, 3, 0, 0, 246]
    }
  };
  const answer = byId('refitAnswer');
  const scale = byId('refitScale');
  const findings = {
    natural: answer.textContent,
    support: 'The bowls differed in height by just 5.50–11.74 mm. All five policies issued identical commands. One placement briefly lost success during withdrawal.',
    sensor: 'We removed depth 40–240 mm above the table from the main view alone. Overhead add recovered three drawer bowls and three stove bowls. All six corrections changed the first command.'
  };
  const metrics = {
    outcome: [0, 'Native success', 'Stable withdrawal', scale.textContent],
    choice: [2, 'Correct target', 'First command changed', 'We compare each first approach command with Height on the same layout. A change alone does not imply success.'],
    cost: [4, 'Extra images', 'First step p95', 'Images count extra captures across the group. Time runs from the first image becoming available until the first step returns in local CPU simulation. The time scale spans 0–1,200 ms.']
  };
  const buttons = controls.querySelectorAll('button[data-layer]');
  function draw(button) {
    for (const item of buttons) item.setAttribute('aria-pressed', String(button === item));
    const layer = button.dataset.layer;
    const data = refitTrials[layer];
    const [offset, left, right, note] = metrics[metric.value];
    table.setAttribute('aria-label', button.textContent + ' · ' + left + ' and ' + right);
    const headers = table.tHead.rows[0].cells;
    headers[1].textContent = left;
    headers[2].textContent = right;
    for (const row of table.tBodies[0].rows) {
      for (let i = 0; i < 2; i++) {
        const value = data[row.dataset.policy][offset + i];
        const cell = row.cells[i + 1];
        const time = offset + i === 5;
        cell.textContent = value + (time ? ' ms' : offset === 4 ? '' : '/' + data.n);
        cell.style.setProperty('--fill', 100 * value / (time ? 1200 : data.n) + '%');
      }
    }
    scale.textContent = note;
    answer.textContent = findings[layer];
  }
  for (const button of buttons) button.addEventListener('click', () => draw(button));
  metric.addEventListener('change', () => draw(controls.querySelector('[aria-pressed="true"]')));
  draw(buttons[0]);
  controls.hidden = false;
})();

// Within each group, the two strips follow the same layouts in trial order.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const table = byId('stopTable');
  const controls = byId('stopControls');
  const metric = byId('stopMetric');
  if (!table || !controls || !metric) return;

  // Each pair encodes the original and depth-masked inputs, one bit per layout.
  const stopTrials = {
    "natural": {
      "height": {"success": ["1111111111011111111011", "0000000000000000000111"], "predicate_held": ["1111111111011111111011", "0000000000000000000110"], "stable": ["1111111111011111111011", "0000000000000000000110"], "extra_reads": ["0000000000000000000000", "0000000000000000000000"], "refit_called": ["0000000000000000000000", "0000000000000000000000"]},
      "wait": {"success": ["1111111111011111111011", "0000000000000000000111"], "predicate_held": ["1111111111011111111011", "0000000000000000000110"], "stable": ["1111111111011111111011", "0000000000000000000110"], "extra_reads": ["0000000000000000000000", "0000000000000000000000"], "refit_called": ["0000000000000000000000", "0000000000000000000000"]},
      "refit": {"success": ["1111111111111111111011", "0000000000000000000111"], "predicate_held": ["1111111111011111111011", "0000000000000000000110"], "stable": ["1111111111011111111011", "0000000000000000000110"], "extra_reads": ["0000000000000000000000", "0000000000000000000000"], "refit_called": ["1111111111111111111111", "1111111111111111111111"]},
      "add": {"success": ["1111111111111111111011", "1111111111111111111111"], "predicate_held": ["1111111111011111111011", "1111111101011110111110"], "stable": ["1111111111011111111011", "1111111101011110111110"], "extra_reads": ["1111111111111111111111", "1111111111111111111111"], "refit_called": ["0000000000000000000000", "0000000000000000000000"]},
      "A": {"success": ["1111111111111111111011", "1111111111101111111111"], "predicate_held": ["1111111111011111111011", "1111111101001110111110"], "stable": ["1111111111011111111011", "1111111101001110111110"], "extra_reads": ["0000000000000000000000", "1111111111101111111000"], "refit_called": ["0000000000100000000000", "1111111111101111111000"]},
      "B": {"success": ["1111111111111111111011", "1111111111101111111111"], "predicate_held": ["1111111111011111111011", "1111111101001110111110"], "stable": ["1111111111011111111011", "1111111101001110111110"], "extra_reads": ["0000000000000000000000", "1111111111101111111000"], "refit_called": ["0000000000100000000000", "0000000000000000000000"]}
    },
    "support": {
      "height": {"success": ["111111", "000000"], "predicate_held": ["111111", "000000"], "stable": ["111111", "000000"], "extra_reads": ["000000", "000000"], "refit_called": ["000000", "000000"]},
      "wait": {"success": ["111111", "000000"], "predicate_held": ["111111", "000000"], "stable": ["111111", "000000"], "extra_reads": ["000000", "000000"], "refit_called": ["000000", "000000"]},
      "refit": {"success": ["111111", "000000"], "predicate_held": ["111111", "000000"], "stable": ["111111", "000000"], "extra_reads": ["000000", "000000"], "refit_called": ["111111", "111111"]},
      "add": {"success": ["111111", "111000"], "predicate_held": ["111111", "111000"], "stable": ["111111", "111000"], "extra_reads": ["111111", "111111"], "refit_called": ["000000", "000000"]},
      "A": {"success": ["111111", "000000"], "predicate_held": ["111111", "000000"], "stable": ["111111", "000000"], "extra_reads": ["000000", "000000"], "refit_called": ["000000", "000000"]},
      "B": {"success": ["111111", "000000"], "predicate_held": ["111111", "000000"], "stable": ["111111", "000000"], "extra_reads": ["000000", "000000"], "refit_called": ["000000", "000000"]}
    },
    "transfer": {
      "height": {"success": ["11111111", "00001111"], "predicate_held": ["11110111", "00000111"], "stable": ["11110111", "00000111"], "extra_reads": ["00000000", "00000000"], "refit_called": ["00000000", "00000000"]},
      "wait": {"success": ["11111111", "00001111"], "predicate_held": ["11110111", "00000111"], "stable": ["11110111", "00000111"], "extra_reads": ["00000000", "00000000"], "refit_called": ["00000000", "00000000"]},
      "refit": {"success": ["11111111", "00001111"], "predicate_held": ["11110111", "00000111"], "stable": ["11110111", "00000111"], "extra_reads": ["00000000", "00000000"], "refit_called": ["11111111", "11111111"]},
      "add": {"success": ["11111111", "11111111"], "predicate_held": ["11110111", "11110111"], "stable": ["11110111", "11110111"], "extra_reads": ["11111111", "11111111"], "refit_called": ["00000000", "00000000"]},
      "A": {"success": ["11111111", "11111111"], "predicate_held": ["11110111", "11110111"], "stable": ["11110111", "11110111"], "extra_reads": ["00000000", "11110000"], "refit_called": ["00000000", "11110000"]},
      "B": {"success": ["11111111", "11111111"], "predicate_held": ["11110111", "11110111"], "stable": ["11110111", "11110111"], "extra_reads": ["00000000", "11110000"], "refit_called": ["00000000", "00000000"]}
    }
  };
  const answer = byId('stopAnswer');
  const scale = byId('stopScale');
  const notes = {
    success: scale.textContent,
    predicate_held: 'Success must hold at the native endpoint and at every step of the 32-step withdrawal.',
    stable: 'Stable placements also require hand separation and limited object drift. All continuous successes passed those checks here.',
    extra_reads: 'Each policy could request one overhead image per input. The overhead view retained all depth values.',
    refit_called: 'A refit searches the original image again without reading a new image.'
  };
  const outcomes = {
    natural: answer.textContent,
    support: 'Removing depth left no candidates on all six layouts. Taking an overhead view unconditionally recovered three stable placements.',
    transfer: 'With depth removed, both rules recovered four placements over always refitting. All four held through withdrawal on the same task.'
  };
  const costs = {
    natural: 'Both rules refit one original image. On 18 masked inputs, A refit before looking overhead. B went directly overhead.',
    support: 'Neither rule requested an overhead view or a refit. Both stopped on every masked input.',
    transfer: 'Both rules looked overhead on four masked inputs. A first refit all four. B skipped all four refits.'
  };
  const buttons = controls.querySelectorAll('button[data-layer]');
  function draw(button) {
    for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
    const layer = button.dataset.layer;
    const label = metric.selectedOptions[0].textContent;
    table.setAttribute('aria-label', button.textContent + ' · ' + label);
    for (const row of table.tBodies[0].rows) {
      const pair = stopTrials[layer][row.dataset.policy][metric.value];
      pair.forEach((bits, index) => {
        const strip = document.createElement('span');
        strip.setAttribute('aria-hidden', 'true');
        for (const bit of bits) {
          const tile = document.createElement('i');
          if (bit === '1') tile.className = 'marked';
          strip.append(tile);
        }
        const cell = row.cells[index + 1];
        const count = bits.replaceAll('0', '').length;
        cell.replaceChildren(strip, count + '/' + bits.length);
      });
    }
    scale.textContent = 'Each strip shows the same layouts in order. Dark tiles count toward the total. ' + notes[metric.value];
    const showCost = metric.value === 'extra_reads' || metric.value === 'refit_called';
    answer.textContent = (showCost ? costs : outcomes)[layer];
  }
  for (const button of buttons) button.addEventListener('click', () => draw(button));
  metric.addEventListener('change', () => draw(controls.querySelector('[aria-pressed="true"]')));
  draw(buttons[0]);
  controls.hidden = false;
})();

// Each column follows a single drawer layout. Uppercase marks an overhead read.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const panel = byId('pairedPanel');
  if (!panel) return;
  const picker = byId('pairedPick');
  const columns = byId('pairedCols');
  const rows = ['Full A', 'Full B', 'Full Add', 'Local A', 'Local B', 'Local Add'];
  const marks = { s: ['✓', 'stable'], w: ['~', 'lost during withdrawal'], x: ['×', 'wrong bowl'] };
  // Shared initial error in mm, outcomes and first-step return times in ms.
  const pairedOutcomes = [
    [67.634657, "sSSSSS", [290.335, 570.409, 582.804, 659.494, 588.985, 546.616]],
    [67.679031, "sSSSSS", [413.582, 499.811, 575.894, 693.302, 471.978, 478.591]],
    [67.663672, "sSSSSS", [299.638, 468.332, 436.211, 824.69, 575.725, 597.101]],
    [67.668, "wWWWWW", [353.744, 611.836, 552.3, 618.138, 442.736, 563.927]],
    [67.501751, "sSSSSS", [283.997, 570.985, 479.816, 807.105, 450.918, 469.874]],
    [67.45279, "ssSSxS", [401.559, 447.311, 548.742, 736.157, 312.156, 623.048]],
    [67.847007, "sSSSSS", [404.829, 615.744, 470.844, 606.419, 489.416, 440.26]],
    [67.600814, "sSSSSS", [379.439, 444.231, 541.492, 893.715, 552.917, 550.409]],
    [67.809955, "wSSSSS", [357.617, 619.197, 558.053, 780.785, 457.976, 493.03]],
    [67.375176, "ssSSxS", [407.396, 388.241, 447.567, 776.001, 350.408, 608.316]],
    [67.664891, "sSSSSS", [331.709, 536.469, 517.32, 688.68, 437.173, 494.488]],
    [67.634484, "wWWWWW", [332.627, 479.098, 400.718, 724.475, 546.971, 487.718]],
    [67.611846, "sSSSSS", [310.997, 511.115, 426.954, 772.54, 599.195, 629.158]],
    [67.733321, "sSSSSS", [297.208, 550.015, 583.747, 810.776, 571.112, 544.125]],
    [67.78847, "sSSSSS", [399.016, 551.445, 612.26, 656.516, 471.868, 426.151]],
    [67.731229, "sSSSSS", [305.906, 458.24, 545.898, 660.168, 546.894, 495.577]]
  ];
  function inspect(index) {
    const [error, code, times] = pairedOutcomes[index];
    picker.selectedIndex = index;
    Array.from(columns.children).forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    byId('pairedError').textContent = 'Layout ' + (index + 1) + ' · ' + (index < 12 ? 'Object' : 'Language') +
      ' S5 · Initial error ' + error.toFixed(3) + ' mm';
    byId('pairedStory').textContent = code.includes('x')
      ? 'With depth still missing, A looked overhead and placed the correct bowl. B lifted the other bowl.'
      : code[0] === 'w' && code[1] === 'S'
        ? 'With full depth, A skipped the overhead view. The placement check failed on withdrawal step 1 and passed again on step 2. B held throughout.'
        : code[0] === 'w'
          ? 'All six runs met the native criterion, then lost placement during withdrawal.'
          : 'All six placements held. With full depth A saved one view. With depth still missing A and B both looked overhead.';
    const ms = start => times.slice(start, start + 3).map(Math.round).join(' / ');
    byId('pairedTimes').textContent = 'Time to first step return in ms (A / B / Add) · Full ' + ms(0) + ' · Local ' + ms(3);
  }
  pairedOutcomes.forEach(([, code], index) => {
    const button = document.createElement('button');
    button.type = 'button';
    const number = document.createElement('b');
    number.textContent = String(index + 1);
    button.append(number);
    const labels = ['Layout ' + number.textContent];
    Array.from(code).forEach((symbol, i) => {
      const key = symbol.toLowerCase();
      const overhead = symbol !== key;
      const tile = document.createElement('span');
      tile.className = key + (overhead ? ' overhead' : '');
      tile.textContent = marks[key][0];
      tile.title = rows[i] + ', ' + marks[key][1] + (overhead ? ', overhead view' : ', no overhead view');
      labels.push(tile.title);
      button.append(tile);
    });
    button.setAttribute('aria-label', labels.join('. '));
    button.addEventListener('click', () => inspect(index));
    columns.append(button);
    const option = document.createElement('option');
    option.textContent = number.textContent + (code.includes('x') ? ' · Rescue' : index === 8 ? ' · Withdrawal' : '');
    picker.append(option);
  });
  picker.addEventListener('change', () => inspect(picker.selectedIndex));
  inspect(5);
  panel.hidden = false;
})();

// Matched depth masks. Each pair of strings encodes band and outside-first removals.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const panel = byId('depthPanel');
  if (!panel) return;
  const matchedMasks = {
    "A": ["ssssswssssssssssnnnn","sssssssswswswsssnnnn"],
    "zero": ["SSSSSWSSSSSSWSSSnnnn","SSSSSWSSSSSSWSSSnnnn"],
    "edge": ["SSSsSWSSSSSSWSSSnnnn","sssSsssswswSwSssnnnn"],
    "refit": ["ssssswssssssssssnnxx","sssssssswswswsssssnn"],
    "add": ["SSSSSWSSSSSSWSSSSSNN","SSSSSWSSSSSSWSSSSSNN"],
    "height": ["xxxxxxxxxxxxxxxxnnnn","xxxxxxxxxxxxxxxxnnnn"],
    "wait": ["xxxxxxxxxxxxxxxxnnnn","xxxxxxxxxxxxxxxxnnnn"]
  };
  // Rim samples in the original frame, remaining after band and outside-first removal.
  const rimSamples = [
    [242,242,158], [233,233,156], [234,234,140], [240,240,160],
    [220,219,136], [233,233,150], [231,230,167], [222,222,142],
    [229,229,152], [216,216,144], [225,225,142], [242,242,156],
    [232,232,158], [246,245,138], [241,241,157], [243,243,157],
    [79,0,60], [97,0,96], [70,0,67], [50,0,43]
  ];
  const names = { A:'A · Feedback', zero:'Zero', edge:'Edge', refit:'Refit', add:'Add', height:'Height', wait:'Wait' };
  const marks = {s:['✓','stable'],w:['~','lost on withdrawal'],x:['×','wrong bowl'],n:['–','no command']};
  const columns = byId('depthCols');
  const pick = byId('depthPick');
  const textNode = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };
  const label = i => (i + 1) + ' · ' + (i < 8 ? 'Object S5' : i < 16 ? 'Language S5' : i < 18 ? 'Stove' : 'Cookie box');
  function inspect(i) {
    pick.selectedIndex = i;
    Array.from(columns.children).forEach((node, k) => node.setAttribute('aria-pressed', String(i === k)));
    const [raw, band, off] = rimSamples[i];
    byId('depthTask').textContent = 'Layout ' + label(i) + ' · Rim samples remaining · Band ' + band + '/' + raw +
      ' · Outside first ' + off + '/' + raw;
    const describe = mode => matchedMasks[mode].map(row => marks[row[i].toLowerCase()][1]).join(' / ');
    byId('depthStory').textContent = (i < 16 ? ['A','zero'] : ['A','refit','add'])
      .map(mode => names[mode] + ' — ' + describe(mode)).join('  ·  ');
  }
  for (const [mode, [band, off]] of Object.entries(matchedMasks)) {
    const stable = Array.from(band).filter((s, i) => (s + off[i]).toLowerCase() === 'ss').length;
    const views = Array.from(band + off).filter(s => s !== s.toLowerCase()).length;
    byId('depthPolicies').append(textNode('b', names[mode]));
    byId('depthStable').append(textNode('span', stable + '/20'));
    byId('depthReads').append(textNode('span', String(views)));
  }
  rimSamples.forEach((_, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.append(textNode('b', String(i + 1)));
    const labels = ['Layout ' + label(i)];
    for (const [mode, rows] of Object.entries(matchedMasks)) {
      const pair = document.createElement('span');
      rows.forEach((row, k) => {
        const s = row[i].toLowerCase();
        const tile = textNode('span', marks[s][0]);
        const extra = s !== row[i];
        tile.className = s + (extra ? ' viewed' : '');
        tile.title = names[mode] + (k ? ', outside first, ' : ', band, ') + marks[s][1] + (extra ? ', overhead view' : '');
        labels.push(tile.title);
        pair.append(tile);
      });
      button.append(pair);
    }
    button.setAttribute('aria-label', labels.join('. '));
    button.addEventListener('click', () => inspect(i));
    columns.append(button);
    pick.append(textNode('option', label(i)));
  });
  pick.addEventListener('change', () => {
    inspect(pick.selectedIndex);
    columns.children[pick.selectedIndex].scrollIntoView({block:'nearest', inline:'nearest'});
  });
  inspect(8);
  panel.hidden = false;

  // Recombine the recorded A and direct Add branches on the 16 drawer layouts.
  function twoViews() {
    const controls = [byId('budgetFirst'), byId('budgetSecond')];
    const buttons = [...byId('budgetPresets').children];
    const cells = [];
    const masks = ['Band', 'Off'];
    for (const select of controls) select.append(textNode('option', 'None'));
    for (let i = 0; i < 16; i++) {
      const column = document.createElement('div');
      column.append(textNode('b', String(i + 1)));
      masks.forEach((mask, k) => {
        const name = (i + 1) + ' ' + mask;
        const tile = document.createElement('span');
        column.append(tile);
        cells.push({name, tile, base: matchedMasks.A[k][i], add: matchedMasks.add[k][i].toLowerCase()});
        for (const select of controls) select.append(textNode('option', name));
      });
      byId('budgetMap').append(column);
    }
    function update() {
      const chosen = controls.filter(el => el.selectedIndex > 0).map(el => el.value);
      controls.forEach((select, i) => {
        for (const opt of select.options) opt.disabled = opt.index > 0 && opt.value === controls[1-i].value;
      });
      for (const button of buttons) {
        const preset = button.dataset.views.split(',').filter(Boolean);
        button.setAttribute('aria-pressed', String(preset.length === chosen.length && preset.every(v => chosen.includes(v))));
      }
      const notes = [];
      const stable = cells.map(({name, tile, base, add}) => {
        const use = chosen.includes(name);
        const state = use ? add : base;
        tile.textContent = marks[state][0];
        tile.className = state + (use ? ' viewed' : '');
        tile.title = name + ' · ' + (use ? 'Overhead' : 'Refit') + ' · ' + marks[state][1];
        tile.setAttribute('aria-label', tile.title);
        tile.setAttribute('role', 'img');
        if (use) notes.push(name + (base === add ? ' stays ' + (add === 's' ? 'stable' : 'unstable') :
          add === 's' ? ' gains stability' : ' loses stability'));
        return state === 's';
      });
      const pairs = stable.filter((s, i) => i % 2 && s && stable[i-1]).length;
      byId('budgetScore').textContent = stable.filter(Boolean).length + '/32 stable inputs · ' + pairs + '/16 stable layouts';
      byId('budgetStory').textContent = chosen.length ? notes.join(' · ') : 'Observed AirDive runs · No overhead views';
    }
    function applyPreset(button) {
      const chosen = button.dataset.views.split(',');
      controls.forEach((select, i) => { select.value = chosen[i] || 'None'; });
      update();
    }
    for (const select of controls) select.addEventListener('change', update);
    for (const button of buttons) button.addEventListener('click', () => applyPreset(button));
    applyPreset(buttons[1]);
    byId('budgetPanel').hidden = false;
  }
  if (byId('budgetPanel')) twoViews();
})();

// Rim choices. Each row holds band then outside-first runs. Uppercase marks an overhead view.
(() => {
  const byId = id => document.getElementById(id);
  const panel = byId('rimPanel');
  if (!panel) return;
  const rimRuns = {
    "A": ["SWsssswssSssnnnn","sssssswsssssnnnn"],
    "area": ["xxsssswssxssnnnn","sssssswsssssnnnn"],
    "edge": ["xxSSSsSSSxSSnnnn","ssSSSsSSSsSSnnnn"],
    "refit": ["xxsssswssxssnnxn","sssssswsssssssnn"],
    "add": ["SWSSSWSSSSSSSWNN","SWSSSWSSSSSSSWNN"]
  };
  // Original contour, retained contour under each mask, and full-image height-band counts.
  const rimCounts = [
    [239,23,231,406,2422], [222,20,193,352,2314], [241,0,237,326,2468], [225,0,183,367,2389],
    [235,0,178,312,2208], [228,0,206,486,2671], [228,10,199,292,2280], [235,0,233,485,2750],
    [238,1,196,298,2271], [229,31,217,451,2398], [227,0,181,312,2205], [232,0,209,309,2389],
    [94,0,88,289,1118], [94,0,88,291,1130], [68,0,55,142,1402], [62,0,54,134,1443]
  ];
  const names = {A:'A', area:'Area', edge:'Edge', refit:'Refit', add:'Add'};
  const marks = {s:['✓','stable'], w:['~','lost on withdrawal'], x:['×','wrong bowl'], n:['–','no command']};
  const columns = byId('rimCols');
  const pick = byId('rimPick');
  const label = i => (i + 1) + ' · ' + (i < 6 ? 'Object S5' : i < 12 ? 'Language S5' : i < 14 ? 'Object S8' : 'Object S4');
  const node = (tag, text) => {
    const el = document.createElement(tag);
    el.textContent = String(text);
    return el;
  };
  function inspect(i) {
    pick.selectedIndex = i;
    Array.from(columns.children).forEach((button, k) => button.setAttribute('aria-pressed', String(i === k)));
    for (const link of byId('rimRescues').children) link.setAttribute('aria-pressed', String(link.value === String(i)));
    const [raw, band, off, low, high] = rimCounts[i];
    const viewed = /[SW]/.test(rimRuns.A[0][i]);
    byId('rimTask').textContent = 'Layout ' + label(i) + ' · Visible rim samples · Band ' + band + '/' + raw +
      ' · Outside first ' + off + '/' + raw;
    const outcome = mode => rimRuns[mode].map(row => marks[row[i].toLowerCase()][1]).join(' / ');
    byId('rimStory').textContent = 'A · ' + outcome('A') + '   |   Area · ' + outcome('area') + '   |   Add · ' + outcome('add');
    byId('rimReplay').textContent = 'Offline · Visible points near rim height · ' + low + ' / ' + high +
      (viewed ? ' · One view goes to the band mask.' : ' · Zero views to allocate.');
  }
  for (const [mode, [a, b]] of Object.entries(rimRuns)) {
    const both = test => Array.from(a).filter((s, i) => test.test(s) && test.test(b[i])).length;
    byId('rimNames').append(node('b', names[mode]));
    byId('rimWins').append(node('span', both(/[sw]/i) + '/16'));
    byId('rimStable').append(node('span', both(/s/i) + '/16'));
    byId('rimViews').append(node('span', (a + b).match(/[A-Z]/g)?.length || 0));
  }
  rimCounts.forEach((_, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.append(node('b', i + 1));
    const labels = ['Layout ' + label(i)];
    for (const [mode, masks] of Object.entries(rimRuns)) {
      const pair = document.createElement('span');
      masks.forEach((row, k) => {
        const s = row[i].toLowerCase();
        const viewed = s !== row[i];
        const tile = node('span', marks[s][0]);
        tile.className = s + (viewed ? ' viewed' : '');
        tile.title = names[mode] + (k ? ', outside first, ' : ', band, ') + marks[s][1] + (viewed ? ', overhead view' : '');
        labels.push(tile.title);
        pair.append(tile);
      });
      button.append(pair);
    }
    button.setAttribute('aria-label', labels.join('. '));
    button.addEventListener('click', () => inspect(i));
    columns.append(button);
    pick.append(node('option', label(i)));
    const result = rimRuns.A[0][i];
    if (/[SW]/.test(result)) {
      const link = node('button', 'Layout ' + (i + 1) + ' · Placed');
      link.type = 'button';
      link.value = String(i);
      link.className = result.toLowerCase();
      link.append(node('b', result === 'S' ? '✓ Held through withdrawal' : '~ Lost on withdrawal'));
      link.addEventListener('click', () => {
        inspect(i);
        button.scrollIntoView({block:'nearest', inline:'nearest'});
      });
      byId('rimRescues').append(link);
    }
  });
  pick.addEventListener('change', () => {
    inspect(pick.selectedIndex);
    columns.children[pick.selectedIndex].scrollIntoView({block:'nearest', inline:'nearest'});
  });
  inspect(1);
  panel.hidden = false;
})();

// Independent view choices. Each row describes one layout in the new comparison.
(() => {
  const get = id => document.getElementById(id);
  const panel = get('swapPanel');
  if (!panel) return;
  // Band mask: recovered edge depths, missing edge depths, visible points, initial trigger.
  const swapCounts = [
    [1851,2472,283,1], [1923,2567,310,1], [1949,2558,342,1], [1826,2447,306,1],
    [1861,2445,358,1], [1874,2507,583,1], [1615,2219,438,1], [1563,2071,472,0],
    [1580,2096,478,0], [1657,2248,486,1], [1584,2118,394,0], [1528,2129,351,1],
    [1483,2308,289,0], [1526,2382,287,0], [1542,2362,133,0], [1586,2401,141,0]
  ];
  // Band, outside first, original. Uppercase indicates an overhead view.
  const swapRuns = {
    "A":["ssssWssssSdsnnnn","ssssssssssdsnnnn","wsssssswsssssssw"],
    "V460":["ssSsWssssxdsnnnn","ssssssssssdsnnnn","wsssssswsssssssw"]
  };
  const outcomes = {s:'stable', w:'brief loss on withdrawal', x:'wrong bowl', d:'stopped before grasp', n:'no command'};
  const stories = {
    3: ['No gain', 'Refitting recovered the drawer bowl. The extra view shifted the initial approach target by 9.88 mm. Both placements held.'],
    5: ['Brief loss for both', 'Both lifted the correct bowl and issued identical commands. Placement failed on withdrawal step 2 and recovered by the final frame.'],
    10: ['Wrong lift avoided', 'Refitting left only the rival bowl on top of the cabinet. An overhead view revealed the drawer target. The two approach targets differed by 153.91 mm before the gripper closed.']
  };
  const pick = get('swapPick');
  const cases = get('swapCases');
  const describe = (row, i) => outcomes[row[i].toLowerCase()];
  function inspect(i) {
    pick.selectedIndex = i;
    const [valid, total, visible, active] = swapCounts[i];
    get('swapCounts').textContent = (100 * valid / total).toFixed(2) + '% edge recovery · ' + visible + ' visible points';
    for (const button of cases.children) button.setAttribute('aria-pressed', String(Number(button.value) === i + 1));
    function path(row, add) {
      const route = !active ? 'Height' : /[A-Z]/.test(row[i]) ? add : 'Refit';
      return route + ' · ' + describe(row, i);
    }
    const [band, off, original] = swapRuns.A;
    get('swapA').textContent = path(band, 'Refit → overhead');
    get('swapFixed').textContent = path(swapRuns.V460[0], 'Overhead');
    get('swapStory').textContent = stories[i+1]?.[1] || (active ? 'Both refitted and found the target without another view.' :
      band[i] === 'n' ? 'Neither mask left a candidate. Both policies stopped without issuing a command.' :
      band[i] === 'd' ? 'Both stopped on descent at step 72, before closing the gripper.' :
      'The first test did not trigger. Both policies kept the original height rule.');
    get('swapOther').textContent = 'Both policies · Outside first · ' + describe(off,i) + '   /   Original · ' + describe(original,i);
  }
  swapCounts.forEach((_, i) => {
    const option = document.createElement('option');
    option.textContent = (i + 1) + ' · ' + (i < 6 ? 'Object S5' : i < 12 ? 'Language S5' : i < 14 ? 'Object S8' : 'Object S4');
    pick.append(option);
    if (!stories[i+1]) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.value = String(i + 1);
    button.textContent = 'Layout ' + (i + 1) + ' · ' + stories[i+1][0];
    const label = document.createElement('b');
    const viewed = row => /[A-Z]/.test(row[i]);
    label.textContent = viewed(swapRuns.A[0]) ? (viewed(swapRuns.V460[0]) ? 'Both looked overhead' : 'Only A looked overhead') : 'Only the fixed rule looked overhead';
    button.append(label);
    button.addEventListener('click', () => inspect(i));
    cases.append(button);
  });
  pick.addEventListener('change', () => inspect(pick.selectedIndex));
  inspect(9);
  panel.hidden = false;
})();
