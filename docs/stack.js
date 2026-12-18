(() => {
  "use strict";
  const bundle=window.AIRDIVE_STACK, get=id=>document.getElementById(id);
  const layout=get("layout"), slider=get("frame"), play=get("play"), turns=get("turns");
  const canvas=get("trajectory"), ctx=canvas.getContext("2d");
  const paths=["#9df8c7","#ffa27a"];
  let run, cursor=0, angled=true, raf=0;
  const last=()=>run.frames.length-1;
  const seconds=ms=>(ms/1000).toFixed(2)+" s";
  const reasons={
    consensus:"The observed top faces agree on a stack proposal.",
    preserve_original:"The regular geometric proposal was retained.",
    no_group:"The controller found no consistent group of blocks and called Qwen.",
    candidate_count:"The number of visible candidates triggered a call to Qwen."
  };
  function draw(){
    const {width:w,height:h}=canvas.getBoundingClientRect();
    if(!w||!h)return;
    const ratio=Math.min(3,window.devicePixelRatio||1);
    const W=Math.round(w*ratio),H=Math.round(h*ratio);
    if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    const scale=Math.min((w-16)/(angled?1180:1070),(h-10)/(angled?720:640));
    function project([x,y,z]){
      const b=y+100;
      if(!angled)return [w/2+x*scale,h/2-b*scale];
      const xx=.937*x+.35*b,yy=.937*b-.35*x;
      return [w/2+xx*scale,h/2+(.78*(85-z)-.54*yy)*scale];
    }
    function line(points,stroke,width=1){
      if(points.length<2)return;
      ctx.beginPath();ctx.lineWidth=width;ctx.strokeStyle=stroke;
      ctx.moveTo(...points[0]);
      for(let i=1;i<points.length;i++)ctx.lineTo(...points[i]);
      ctx.stroke();
    }
    function dot(x,y,r,color){
      ctx.beginPath();ctx.fillStyle=color;ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
    }
    const coords=(x,y,z=0)=>project([x,y,z]);
    for(let x=-500;x<=500;x+=100)line([coords(x,-400),coords(x,200)],x?"#386156":"#649286");
    for(let y=-400;y<=200;y+=100)line([coords(-500,y),coords(500,y)],y?"#386156":"#649286");
    ctx.lineJoin="round";ctx.lineCap="round";
    paths.forEach((color,index)=>{
      const start=1+4*index;
      const pts=run.frames.map(f=>project(f.slice(start,start+3)));
      const p=pts[cursor],v=run.frames[cursor].slice(start,start+4);
      line(pts,color+"55",1.5);
      line(pts.slice(0,cursor+1),color,w>480?2.6:2);
      if(angled){
        const floor=coords(v[0],v[1]);
        ctx.setLineDash([4,4]);line([p,floor],color+"a0",1);ctx.setLineDash([]);
        dot(...floor,3,color+"aa");
      }
      dot(...p,12,color+"22");dot(...p,6,"#11342e");dot(...p,4,color);
      const label=(index?"R ":"L ")+Math.round(v[2])+" mm";
      ctx.font=(w>480?"12":"10")+"px monospace";
      const tw=ctx.measureText(label).width;
      const x=Math.min(w-tw-10,Math.max(9,p[0]-tw/2));
      const y=Math.min(h-9,Math.max(18,p[1]+(index?26:-15)));
      ctx.fillStyle="#0b2421ed";ctx.fillRect(x-5,y-13,tw+10,19);
      ctx.fillStyle=color;ctx.fillText(label,x,y);
    });
  }
  function show(n){
    cursor=Math.max(0,Math.min(n,last()));
    slider.value=cursor;
    get("readout").textContent=cursor+" / "+last()+"\n"+seconds(run.frames[cursor][0]);
    let k=-1;
    run.proposals.forEach(([at],i)=>{if(at<=cursor)k=i});
    if(cursor>=run.returnAfter)k=run.proposals.length;
    Array.from(turns.children).forEach((btn,j)=>btn.setAttribute("aria-pressed",String(j===k)));
    get("decision").textContent=k===run.proposals.length?"The controller switched to the return-home routine.":reasons[run.proposals[k][1]];
    draw();
  }
  function stop(){
    cancelAnimationFrame(raf);raf=0;play.textContent=cursor===last()?"Replay":"Play";
  }
  function seek(n){show(n);stop()}
  function choose(){
    run=bundle.rows[+layout.value];
    slider.max=last();
    get("status").textContent=(run.solved?"Solved":"Failed")+" · "+run.score+" points";
    get("status").classList.toggle("ok",run.solved);
    get("first").textContent=run.firstMs.toFixed(1)+" ms";
    get("home").textContent=run.home?"Yes":"No";
    get("calls").textContent=run.proposals.filter(p=>p[2]).length;
    get("elapsed").textContent=run.fullS.toFixed(2)+" s";
    turns.replaceChildren();
    [...run.proposals,[run.returnAfter,"home"]].forEach(([step,route,model,duration])=>{
      const btn=document.createElement("button");
      const values=["#"+step,route==="home"?"Return":model?"Qwen":"Geometry",
        duration>1000?seconds(duration):duration===undefined?"":Math.round(duration)+" ms"];
      for(const value of values){
        const part=document.createElement("span");part.textContent=value;btn.append(part);
      }
      btn.onclick=()=>seek(step);
      turns.append(btn);
    });
    seek(run.proposals[run.solved ? 2 : 1][0]);
  }
  bundle.rows.forEach((r,i)=>layout.add(new Option("Layout "+r.layout+" · Seed "+r.seed+" / "+(r.solved?"Solved":"Failed"),i)));
  layout.onchange=choose;
  slider.oninput=()=>seek(+slider.value);
  play.onclick=()=>{
    if(raf)return stop();
    if(cursor===last())show(0);
    const base=cursor,t=performance.now();
    const advance=now=>{
      const n=Math.min(last(),base+Math.floor(Math.max(0,now-t)*.024));
      if(n!==cursor)show(n);
      if(cursor===last())stop();else raf=requestAnimationFrame(advance);
    };
    play.textContent="Pause";raf=requestAnimationFrame(advance);
  };
  for(const key of ["angle","top"])get(key).onclick=()=>{
    angled=key==="angle";
    for(const view of ["angle","top"])get(view).setAttribute("aria-pressed",String(view===key));
    draw();
  };
  get("download").onclick=()=>{
    const url=URL.createObjectURL(new Blob([JSON.stringify(bundle)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="airdive-three-block-traces.json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  layout.value="3";choose();
  new ResizeObserver(draw).observe(canvas);
})();
