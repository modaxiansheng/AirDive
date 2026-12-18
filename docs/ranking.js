/* Independent counts per row. Segment positions do not identify individual runs. */
(() => {
  "use strict";
  const box = document.querySelector("#ranking-study");
  const data = window.AirDiveRanking;
  if (!box || data?.schema !== 1) return;
  const el = id => box.querySelector("#rk-" + id);
  const draw = () => {
    const study = data.panels[el("panel").value][el("suite").value];
    const {starts, trials, arms, versus: {fixed}} = study;
    const bars = el("bars");
    bars.replaceChildren();
    const series = [
      ["Order tried", fixed.changed_attempts],
      ["First skill tried", fixed.changed_first],
      ["Skill selected", fixed.changed_selection],
      ["Success or failure", fixed.gained + fixed.lost]
    ];
    for (const [name, value] of series) {
      const row = document.createElement("div");
      row.className = "rk-row";
      const title = document.createElement("span");
      title.textContent = name;
      const strip = document.createElement("div");
      strip.setAttribute("aria-hidden","true");
      for (let i=0; i<starts; i++) {
        const segment = document.createElement("i");
        if (i < value) segment.className = "rk-on";
        segment.style.setProperty("--n",i);
        strip.append(segment);
      }
      const count = document.createElement("b");
      count.textContent = value + "/" + starts;
      row.append(title,strip,count);
      bars.append(row);
    }
    el("scope").textContent = starts+" starts × 6 conditions = "+trials+" trials. Joint used the ranking on "+arms.live.ranked+" of "+starts+" starts.";
    el("summary").textContent = "Joint solved "+arms.live.successes+"/"+starts+" starts and fixed order solved "+arms.fixed.successes+"/"+starts+
      ". Joint found no usable skill on "+arms.live.exhausted_skills+" of "+starts+" starts.";
  };
  for (const id of ["suite","panel"]) el(id).addEventListener("change",draw);
  draw();
  box.hidden = false;
})();
