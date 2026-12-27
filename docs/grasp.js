/* AirDive · local RGB-D inspection and step-matched simulator replays. */
(() => {
  "use strict";
  const recording = window.AirDiveRecording;
  const controls = window.AirDiveControls;
  if (!recording || !controls || !window.ResizeObserver || !window.IntersectionObserver ||
      !document.createElement("canvas").getContext("2d")) return;

  const {buttons, motion, json} = controls;
  const id = key => document.getElementById(key);
  const outcomes = json("can-results");
  const {hand, span} = recording;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const rgb = atob(recording.xyzrgb);
  if (rgb.length !== 9 * recording.count) return;
  const packed = new DataView(Uint8Array.from(rgb, x => x.charCodeAt(0)).buffer);
  const points = Array.from({length:recording.count}, (_, i) => {
    const pos = 9*i;
    const color = "rgb("+packed.getUint8(pos+6)+","+packed.getUint8(pos+7)+","+packed.getUint8(pos+8)+")";
    return [packed.getInt16(pos,true)/50, packed.getInt16(pos+2,true)/50, packed.getInt16(pos+4,true)/50, color];
  });
  const colors = {N:"#df214d",K:"#2f50c5",D:"#087f7b"};
  const named = {N:"Local",K:"Joint",D:"Overhead"};
  const rescue = (key, i) => outcomes[key][i] === "0" && outcomes.D[i] === "1";
  // Each tick retains its original request index, including repeated layouts.
  for (const row of document.querySelectorAll(".raster")) {
    for (let i=0; i<recording.tasks.length; i++) {
      const tick = document.createElement("i");
      tick.classList.toggle("gain",rescue(row.dataset.policy,i));
      row.appendChild(tick);
    }
  }
  const rad = Math.PI / 180;
  function icon(button,playing) {
    button.querySelector("use").setAttribute("href",playing ? "#pause" : "#film");
    const label = button.querySelector("span");
    if (label) label.textContent = playing ? "Pause" : "Play both";
    else button.setAttribute("aria-label",playing ? "Pause the hand replay" : "Play the measured hand trajectory");
    button.setAttribute("aria-pressed",String(playing));
  }
  function progress(input) {
    const pct = (input.valueAsNumber - Number(input.min)) / (Number(input.max)-Number(input.min)) * 100;
    input.style.setProperty("--filled",pct+"%");
  }
  // Orthographic projection. The actual measurements stay fixed as the camera moves.
  function makePlot(canvas, compact = false) {
    const ctx = canvas.getContext("2d");
    const cache = document.createElement("canvas");
    const layer = cache.getContext("2d");
    let width, height, factor, base, turns, camera;
    let azimuth = compact ? 3 : -8;
    let altitude = compact ? 50 : 21;
    let order=[], lastAngle, currentArm=compact?"N":"NK", currentStep=85;
    let px,py,pz;
    const paint = (context,x1,y1,x2,y2,ink,stroke=1,dash=[]) => {
      context.beginPath();context.strokeStyle=ink;context.lineWidth=stroke;context.setLineDash(dash);
      context.moveTo(x1,y1);context.lineTo(x2,y2);context.stroke();context.setLineDash([]);
    };
    const shape = (context,x,y,r,fill,stroke,thick=1) => {
      context.beginPath();context.arc(x,y,r,0,Math.PI*2);
      if (fill) {context.fillStyle=fill;context.fill()}
      if (stroke) {context.lineWidth=thick;context.strokeStyle=stroke;context.stroke()}
    };
    function write(context,txt,x,y,font,color,align="left") {
      context.font=font;context.fillStyle=color;context.textAlign=align;
      context.textBaseline="middle";context.fillText(txt,x,y);
    }
    function resize() {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width) return;
      width = Math.max(440, rect.width);
      height = rect.height / rect.width * width;
      factor = Math.min(2.45, Math.max(1.45, window.devicePixelRatio || 1));
      cache.width=canvas.width=Math.round(width*factor);
      cache.height=canvas.height=Math.round(height*factor);
      layer.setTransform(factor,0,0,factor,0,0);
      ctx.setTransform(factor,0,0,factor,0,0);
      base = Math.min(width / (compact ? 213 : 240), height / (compact ? 172 : 192));
      turns = ""; lastAngle = "";
      draw(currentArm,currentStep);
    }
    function rotate(az,al) {
      azimuth=(az+180+3600)%360-180;
      altitude=clamp(al,5,90);
      draw(currentArm,currentStep);
    }
    function project(point) {
      const {x,y,scale} = camera;
      return [x+(point[0]*px[0]+point[1]*px[1])*scale,
              y+(point[0]*py[0]+point[1]*py[1]+point[2]*py[2])*scale];
    }
    function depth(point) {
      return point[0]*pz[0]+point[1]*pz[1]+point[2]*pz[2];
    }
    function setup(visible) {
      const yaw=azimuth*rad,pitch=altitude*rad;
      const c=Math.cos(yaw), s=Math.sin(yaw), h=Math.cos(pitch), b=Math.sin(pitch);
      px=[c,s,0]; py=[s*b,-c*b,-h]; pz=[s*h,-c*h,b];
      const maxSpan = Math.abs(s*b)*span/2;
      const xvalues = visible.map(pos => px[0]*pos[0] + px[1]*pos[1]);
      const yvalues = visible.map(pos => -py[0]*pos[0]-py[1]*pos[1]-py[2]*pos[2]);
      // Always retain the can crop and the moving hand positions. The paired
      // comparison uses the same camera for both paths even after they split.
      const left=Math.min(-98,...xvalues), right=Math.max(98,...xvalues);
      const top=Math.max(120*h + 37*b + maxSpan,Math.max(...yvalues)+(altitude>64?0:52));
      const bottom=Math.min(-37*b - maxSpan,...yvalues);
      const gap=compact?14:41;
      const scale=Math.min(base,(height-2*gap)/(top-bottom),(width-2*gap)/(right-left));
      const x=clamp(width*.5,gap-left*scale,width-gap-right*scale);
      const rest=height*((compact?.71:.746)-.23*(1-h));
      const y=clamp(rest,gap+top*scale,height-gap+bottom*scale);
      camera={x,y,scale};
    }
    function tableLine(x,y,u,v,ink,weight) {
      const a=project([x,y,0]),e=project([u,v,0]);
      paint(layer,a[0],a[1],e[0],e[1],ink,weight);
    }
    function floor() {
      const {x,y,scale}=camera;
      layer.save();
      layer.beginPath();layer.rect(0,0,width,height);layer.clip();
      for (let n=-240;n<=240;n+=10) {
        const heavy=n%50===0;
        const stroke=heavy?"rgba(168,186,229,.62)":"rgba(193,209,241,.48)";
        const lw=heavy?.88:.58;
        tableLine(n,-250,n,250,stroke,lw);
        tableLine(-250,n,250,n,stroke,lw);
      }
      layer.save();
      for (const side of [-1,1]) {
        const origin=project([side*span/2,0,0]);
        const color=side===-1?"#ecaab9":"#a6b9eb";
        for (const k of [38,42]) {
          layer.beginPath();
          layer.ellipse(origin[0],origin[1],k*scale,k*scale*Math.sin(rad*altitude),0,0,Math.PI*2);
          layer.strokeStyle=color;layer.lineWidth=k===38?1.1:.9;
          layer.setLineDash(k===38?[]:[3,4]);
          if (k===38) {layer.fillStyle="rgba(248,251,255,.77)";layer.fill()}
          layer.stroke();
        }
        layer.setLineDash([]);
      }
      layer.restore();
      const fade=layer.createRadialGradient(x,y,scale*104,x,y,scale*185);
      fade.addColorStop(0,"rgba(255,255,255,1)");fade.addColorStop(1,"rgba(255,255,255,0)");
      layer.globalCompositeOperation="destination-in";layer.fillStyle=fade;layer.fillRect(0,0,width,height);
      layer.restore();
    }
    function geometry() {
      const key=[azimuth,altitude,camera.scale,camera.x,camera.y].map(v=>v.toFixed(3)).join("/");
      if (key===turns) return;
      turns=key;
      layer.clearRect(0,0,width,height);
      floor();
      const angle=[azimuth,altitude].join("/");
      if (angle!==lastAngle) {
        order=points.map(p=>[p,depth(p)]).sort((a,b)=>a[1]-b[1]);
        lastAngle=angle;
      }
      const size=clamp(1.08*camera.scale,.75,2.31);
      for (const [point] of order) {
        const [x,y]=project(point);
        shape(layer,x,y,size,point[3]);
      }
    }
    function orbitAxes() {
      const origin=[47,height-45];
      const units=[[1,0,0],[0,1,0],[0,0,1]];
      const tones=["#c74467","#258878","#4a68c6"];
      const length=24;
      units.forEach((u,i)=>{
        const x=px[i]*length,y=py[i]*length;
        paint(ctx,...origin,origin[0]+x,origin[1]+y,tones[i],1.75);
        shape(ctx,origin[0]+x,origin[1]+y,2.5,tones[i]);
        if (Math.hypot(x,y)>7)
          write(ctx,"XYZ"[i],origin[0]+x*1.43+(i===1?-8:0),origin[1]+y*1.43,"600 11px monospace",tones[i],"center");
      });
      shape(ctx,...origin,2.7,"#fff","#435478",1.2);
      const lengthMm=25;
      const x=width-20,y=height-21;
      const widthPx=camera.scale*lengthMm;
      paint(ctx,x-widthPx,y,x,y,"#7087b9",1.3);
      for(let i=0;i<=5;i++) paint(ctx,x-widthPx*i/5,y,x-widthPx*i/5,y-(i%5===0?7:3),"#7087b9");
      write(ctx,"25 mm",x,y-18,"600 12px monospace","#4e6287","right");
    }
    function target(side,active) {
      const color=side===0?colors.N:colors.K;
      const x=(side-.5)*span, z=recording.height[side];
      const p=project([x,0,z]);
      const r=17*camera.scale;
      const h=r*Math.sin(altitude*rad);
      const emphasis=active&&currentArm==="D"?colors.D:color;
      ctx.save();
      ctx.globalAlpha=active?1:.72;
      ctx.beginPath();ctx.ellipse(p[0],p[1],r,h,0,0,Math.PI*2);
      ctx.strokeStyle=emphasis;ctx.lineWidth=active?2.4:1.6;ctx.stroke();
      [0,1,2,3].forEach(i=>{
        const u=Math.cos(i*Math.PI/2),v=Math.sin(i*Math.PI/2);
        paint(ctx,p[0]+(r-3)*u,p[1]+(h-3)*v,p[0]+(r+5)*u,p[1]+(h+5)*v,emphasis,2);
      });
      shape(ctx,p[0],p[1],2,emphasis);
      ctx.restore();
      if (compact) return;
      const dir=((side===0?-1:1)*(Math.cos(azimuth*rad)>=0?1:-1));
      const anchor=clamp(p[0]+dir*(r+6),18,width-18);
      const yStart=p[1]-h-5;
      const ty=clamp(yStart-24,88,height-68);
      const textX=clamp(p[0]+dir*(r+42),85,width-85);
      const edgeX=dir===-1?Math.max(15,textX-61):Math.min(width-15,textX+61);
      const direction=dir===-1?"right":"left";
      const ink=dir===-1?"#21336a":"#263866";
      paint(ctx,anchor,yStart,textX-dir*8,ty,"#91a5d5",1.12);
      paint(ctx,textX-dir*8,ty,edgeX,ty,"#91a5d5",1.12);
      shape(ctx,anchor,yStart,3.1,emphasis,"white",1.2);
      const label=side===0?"Sauce":"Soup";
      const key=side===0?"N":currentArm==="D"?"D":"K";
      const line=(txt,y,font,tone)=>{
        ctx.font=font;ctx.textAlign=direction;ctx.textBaseline="middle";
        ctx.lineWidth=5;ctx.strokeStyle="#f8fbff";ctx.strokeText(txt,textX,y);
        write(ctx,txt,textX,y,font,tone,direction);
      };
      if (active) line(named[key].toUpperCase(),ty-34,"bold 14px monospace",emphasis);
      line(label,ty-13,"bold 18px Arial",ink);
    }
    // Schematic gripper anchored at a measured hand position. Its width
    // and orientation are visual conventions, independent of joint state.
    function handMarker(x,y,ink) {
      const {scale}=camera;
      const r=clamp(scale*37,13,Math.min(width/7.2,height/4.25));
      const bird=Math.sin(altitude*rad);
      const bridgeY=y-r*(1.01+.34*bird);
      if (y-r*1.23<4 || altitude>64) {
        shape(ctx,x,y,10.5,ink+"25",ink,1.3);
        shape(ctx,x,y,5.1,ink,"white",2);
        return;
      }
      ctx.save();
      ctx.lineJoin="round";ctx.lineCap="round";
      // Use slim forks and an inset stroke to separate them from the RGB cloud.
      for (const d of [-1,1]) {
        const jaw=x+d*r, joint=x+d*r*.51;
        ctx.beginPath();
        ctx.moveTo(joint,bridgeY);ctx.lineTo(jaw,bridgeY+r*.36);
        ctx.lineTo(jaw,y+r*.02);ctx.lineTo(jaw-d*r*.085,y+r*.02);
        ctx.strokeStyle="#fff";ctx.lineWidth=clamp(r*.14,4,9);ctx.stroke();
        ctx.strokeStyle=ink;ctx.lineWidth=clamp(r*.084,2.3,5.5);ctx.stroke();
        shape(ctx,jaw,bridgeY+r*.36,clamp(.054*r,1.7,3.6),"#fff",ink,1.6);
      }
      const stroke=clamp(r*.18,4,12);
      paint(ctx,x-r*.54,bridgeY,x+r*.54,bridgeY,"white",stroke+3);
      paint(ctx,x-r*.54,bridgeY,x+r*.54,bridgeY,ink,stroke);
      paint(ctx,x-r*.14,bridgeY,x+r*.14,bridgeY,"white",Math.max(1,stroke*.22));
      shape(ctx,x,y,clamp(r*.094,3.6,6),ink,"white",2);
      ctx.restore();
    }
    function pathTrace(key,step,shared) {
      const series=hand[key];
      const trail=series.slice(0,Math.min(step,series.length));
      const end=trail[trail.length-1];
      const [xh,yh]=project(end);
      ctx.save();ctx.lineJoin="round";ctx.lineCap="round";
      const color=shared?"#6547ac":colors[key];
      ctx.beginPath();
      for(const point of trail) { const p=project(point);ctx.lineTo(...p) }
      ctx.strokeStyle="#ffffffe3";ctx.lineWidth=5.4;ctx.stroke();
      ctx.lineWidth=compact?2.65:3.1;ctx.strokeStyle=color;ctx.stroke();
      for (let i=4;i<trail.length-2;i+=5) {
        const p=project(trail[i]);
        shape(ctx,...p,1.94,"white",color,1.4);
      }
      if (step<series.length-12) {
        const base=project([end[0],end[1],0]);
        paint(ctx,xh,yh+7,...base,color+"9c",1,[3,4]);
        shape(ctx,...base,3.5,"white",color,1.25);
      }
      handMarker(xh,yh,color);
      ctx.restore();
    }
    function draw(arm,step) {
      currentArm=arm;currentStep=step;
      if (!width) return;
      const visible = [...(compact?"NK":arm)].map(key=>hand[key][Math.min(step,hand[key].length)-1]);
      setup(visible);
      geometry();
      ctx.clearRect(0,0,width,height);
      ctx.drawImage(cache,0,0,width,height);
      if (!compact) orbitAxes();
      target(0,arm.includes("N"));target(1,arm!=="N");
      const shared=arm==="NK" && visible[0].every((value,i)=>value===visible[1][i]);
      if (shared) pathTrace("N",step,true);
      else for(const key of arm) pathTrace(key,step,false);
      if (!compact) {
        id("top-view").setAttribute("aria-pressed",String(altitude===90));
        id("height-read").textContent=arm==="NK" ? (shared?"Shared":"Paired") : "Z "+visible[0][2].toFixed(1)+" mm";
      }
    }
    const observer=new ResizeObserver(resize);observer.observe(canvas);
    resize();
    return {draw,rotate,get camera(){return [azimuth,altitude]}};
  }

  // One explicit clock per comparison. Only the requested animation runs.
  const clocks=[];
  function replay(input,button,onStep,rate) {
    let idFrame=0,playing=false;
    const advance=step=>{
      input.value=step;
      progress(input);onStep(input.valueAsNumber);
    };
    const pause=()=>{
      cancelAnimationFrame(idFrame);
      playing=false;icon(button,false);
    };
    function play() {
      clocks.forEach(c=>c.pause());
      document.querySelectorAll(".films video").forEach(v=>v.pause());
      let t=performance.now();
      const first=input.valueAsNumber===+input.max?+input.min:input.valueAsNumber;
      let last=-1;
      playing=true;icon(button,true);
      const frame=moment=>{
        if (!playing)return;
        const value=Math.min(+input.max,first+Math.floor(Math.max(0,moment-t)*rate/1000));
        if (value!==last) {advance(value);last=value}
        if (value===+input.max) pause();
        else idFrame=requestAnimationFrame(frame);
      };
      idFrame=requestAnimationFrame(frame);
    }
    input.addEventListener("input",()=>{pause();advance(input.valueAsNumber)});
    button.addEventListener("click",()=>playing?pause():play());
    const api={play,pause,advance,get playing(){return playing}};
    clocks.push(api);return api;
  }
  document.documentElement.classList.add("can-inspect");
  const canvas=id("grasp-cloud");
  const plot=makePlot(canvas);
  let mainArm="NK";
  const endStep=arm=>Math.max(...[...arm].map(key=>hand[key].length));
  const main=replay(id("time"),id("replay-path"),n=>{
    plot.draw(mainArm,n);
    id("step").textContent="Step "+n+" / "+endStep(mainArm);
  },22);
  const marks=[...outcomes.N].map(()=>id("series").appendChild(document.createElement("i")));
  const result={N:"Local picks the sauce.",K:"Joint picks the soup.",D:"Overhead picks the soup."};
  buttons("grasp-options",({arm})=>{
    main.pause();mainArm=arm;
    const paired = arm==="NK";
    const length = endStep(arm);
    id("time").max=length;
    main.advance(length);
    id("series").hidden=id("solved").hidden=paired;
    if (paired) {
      id("grasp-result").innerHTML='<b class="local">Local</b> picks the sauce.<span class="together-mark">/</span><b class="joint">Joint</b> picks the soup.';
      return;
    }
    id("grasp-result").textContent=result[arm];
    id("total").textContent=[...outcomes[arm]].filter(v=>v==="1").length;
    id("series").dataset.arm=arm;
    marks.forEach((mark,i)=>mark.classList.toggle("solved",outcomes[arm][i]==="1"));
  });
  let start;
  const home=()=>{cancelAnimationFrame(dragFrame);plot.rotate(-8,21)};
  id("top-view").addEventListener("click",()=>plot.camera[1]===90?home():plot.rotate(0,90));
  id("reset-view").addEventListener("click",home);
  canvas.addEventListener("pointerdown",e=>{
    if (!e.isPrimary||e.button!==0) return;
    start=[e.clientX,e.clientY,...plot.camera];
    if (e.pointerType!=="touch") {
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add("orbiting");
    }
  });
  let dragFrame;
  canvas.addEventListener("pointermove",e=>{
    if (!start||!e.isPrimary)return;
    const [x,y,az,al]=start;
    // Start a touch orbit only after a horizontal gesture. Native vertical
    // scrolling and pinch zoom stay available throughout the plot.
    if (e.pointerType==="touch" && !canvas.classList.contains("orbiting")) {
      if (Math.abs(e.clientX-x)<6 || Math.abs(e.clientY-y)>Math.abs(e.clientX-x)) return;
      canvas.classList.add("orbiting");
    }
    const angle=az+(e.clientX-x)*230/canvas.clientWidth;
    const pitch=al+(e.clientY-y)*115/canvas.clientHeight;
    cancelAnimationFrame(dragFrame);
    dragFrame=requestAnimationFrame(()=>plot.rotate(angle,pitch));
  });
  const stopOrbit=()=>{canvas.classList.remove("orbiting");start=null};
  for (const event of ["lostpointercapture","pointerup","pointercancel"])
    canvas.addEventListener(event,stopOrbit);
  canvas.addEventListener("dblclick",home);
  canvas.addEventListener("keydown",event=>{
    const [az,al]=plot.camera;
    if (event.key==="Home") home();
    else if (event.key==="ArrowLeft") plot.rotate(az-10,al);
    else if (event.key==="ArrowRight") plot.rotate(az+10,al);
    else if (event.key==="ArrowUp") plot.rotate(az,al+7);
    else if (event.key==="ArrowDown") plot.rotate(az,al-7);
    else if (event.key===" ") id("replay-path").click();
    else return;
    event.preventDefault();
  });
  const duo=[makePlot(id("local-cloud"),true),makePlot(id("joint-cloud"),true)];
  const pair=replay(id("pair-time"),id("run-pair"),n=>{
    duo[0].draw("N",n);duo[1].draw("K",Math.min(n,hand.K.length));
    id("pair-step").textContent=n+" / 85";
  },20);
  pair.advance(85);
  for(const panel of document.querySelectorAll(".tiles")) {
    const {arm}=panel.dataset;
    for(const [i,task] of recording.tasks.entries()) {
      const fix=rescue(arm,i);
      const both=fix&&outcomes[arm==="N"?"K":"N"][i]==="0";
      const tile=document.createElement("i");
      tile.classList.toggle("rescued",fix);
      tile.classList.toggle("both",both);
      tile.title="Request "+(i+1)+" · "+task.target+" · "+(fix?"rescued":outcomes[arm][i]==="1"?"already solved":"both fail");
      tile.dataset.category = !fix ? "none" : both ? "shared" : arm==="N" ? "local":"joint";
      panel.appendChild(tile);
    }
  }

  const overlap={
    all:"Each tick is one request. Color marks a rescue. Outlines mark shared fixes.",
    shared:"For these three requests both first attempts fail, and the overhead view succeeds.",
    local:"For 29 requests an overhead view fixes Local’s first choice. Joint already succeeds.",
    joint:"For one request the overhead view fixes Joint’s first choice. Local already succeeds."
  };
  buttons("overlap-options",({kind})=>{
    document.querySelectorAll(".tiles .rescued").forEach(tile=>{
      tile.classList.toggle("fade",kind!=="all"&&tile.dataset.category!==kind);
    });
    id("overlap-caption").textContent=overlap[kind];
  });
  const movie=[id("reference"),id("combined")];
  let clip, filmsVisible=false;
  function seekVideo(video,n) {
    const t=(n+.24)/clip.fps;
    video.dataset.to=String(t);
    if (video.readyState<1) {
      if (video.preload==="none") {video.preload="auto";video.load()}
    } else if (Math.abs(video.currentTime-t)>.01) {
      video.currentTime=t;
    }
  }
  const film=replay(id("film-time"),id("run-film"),n=>{
    id("film-step").textContent=n+" / "+id("film-time").max;
    movie.forEach((video,i)=>seekVideo(video,Math.min(n,clip.steps[i])));
  },20);
  movie.forEach(video=>{
    video.addEventListener("loadedmetadata",()=>{
      if (video.dataset.to) video.currentTime=Number(video.dataset.to);
    });
    video.addEventListener("error",()=>{
      if (!video.hasAttribute("src"))return;
      film.pause();
      id("film-note").textContent="Playback unavailable. Use the linked recording archive below.";
    });
  });
  buttons("clip-options",({clip:key})=>{
    film.pause();clip=recording.clips[key];
    id("movie-task").textContent=clip.title;
    movie.forEach((video,i)=>{
      const name="videos/"+key+"-"+video.id;
      video.preload="none";
      video.removeAttribute("poster");
      video.src=name+".mp4";
      video.dataset.to="";
      video.load();
      video.nextElementSibling.querySelector("span").textContent=(i?"Success":"Failed")+" · "+clip.steps[i]+" steps";
    });
    id("film-note").textContent="Start index "+clip.index+" · Recorded at "+clip.fps+" frames per second. The shorter clip holds its final frame.";
    id("film-time").max=Math.max(...clip.steps);id("film-time").value=0;
    id("film-step").textContent="0 / "+id("film-time").max;
    if (filmsVisible) film.advance(0);
    progress(id("film-time"));
  });
  document.querySelectorAll(".films video").forEach(v=>v.addEventListener("play",()=>clocks.forEach(c=>c.pause())));
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden) clocks.forEach(c=>c.pause());
  });
  // Reduced motion never advances on its own. A change in preference
  // immediately pauses manual playback as well.
  if (motion.addEventListener) motion.addEventListener("change",()=>{
    if(motion.matches) clocks.forEach(c=>c.pause());
  });
  const observer=new IntersectionObserver(entries=>{
    entries.forEach(entry=>{
      if (entry.target.dataset.clock==="2") {
        filmsVisible=entry.isIntersecting;
        if (filmsVisible && id("film-time").valueAsNumber===0) film.advance(0);
      }
      if(!entry.isIntersecting) clocks[Number(entry.target.dataset.clock)].pause();
    });
  });
  [canvas,id("paired-grasps"),document.querySelector(".replay-board")].forEach((target,i)=>{
    target.dataset.clock=i;observer.observe(target);
  });
})();
