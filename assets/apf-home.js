// Uses the same GLB mesh and silver shaders as the approved APF strip.
(() => {
'use strict'
const $ = id => document.getElementById(id)
const menu = $('apf-menu'), nav = $('apf-links')
const compact = matchMedia('(max-width: 990px)')
function navState(open) {
  menu.hidden = !compact.matches
  menu.setAttribute('aria-expanded', String(open))
  nav.hidden = compact.matches && !open
  menu.querySelector('span').textContent = open ? 'Close' : 'Menu'
}
navState(false)
menu.onclick = () => navState(nav.hidden)
compact.addEventListener('change',()=>navState(false))
nav.addEventListener('click',event=>{if(event.target.closest('a')) navState(false)})
document.addEventListener('keydown',event=>{
  if (event.key==='Escape' && compact.matches && !nav.hidden) {navState(false); menu.focus()}
})
const box = $('strip-model'), trigger = $('apf-open'), canvas = $('stage')
trigger.hidden=false
trigger.onclick=()=>{if(location.hash==='#strip-model')box.scrollIntoView();else location.hash='strip-model'}
let ready=false, loading=false, render=()=>{}
const unready=()=>{
  $('model').hidden=true
  $('apf-still').hidden=false
  $('apf-status').textContent='The interactive view is unavailable in this browser. The original rendering and 3D file are available below.'
}
canvas.addEventListener('webglcontextlost',unready)
async function loadModel(){
  if(ready) { render(); return }
  if(loading)return
  loading=true
  try {
    const asset=$('apf-file').href
    const inline=asset.startsWith('data:')
    const response=inline?null:await fetch(asset, {credentials:'omit'})
    if (!inline && !response.ok) throw Error('Model unavailable')
    const data=inline?Uint8Array.from(atob(asset.split(',')[1]),c=>c.charCodeAt(0)):new Uint8Array(await response.arrayBuffer())
    $('model').hidden=false
    setup(data)
    ready=true
    $('apf-status').textContent=''

  } catch {unready()}
  finally {loading=false}
}
window.addEventListener('load',loadModel,{once:true})
const vert=`
precision highp float;
attribute vec3 P,N;
attribute vec2 UV;
uniform vec2 scale,angle;
varying vec3 n,pt;
varying vec2 uv;
vec3 turn(vec3 p){
 float s=sin(angle.x),c=cos(angle.x),st=sin(angle.y),ct=cos(angle.y);
 vec3 q=vec3(c*p.x+s*p.z,p.y,c*p.z-s*p.x);
 return vec3(q.x,q.y*ct-q.z*st,q.y*st+q.z*ct);
}
void main(){
 pt=turn(P);n=turn(N);uv=UV;
 float w=1.-pt.z/28.;
 gl_Position=vec4(pt.xy*scale,-pt.z*.12,w);
}`
const frag=`
precision highp float;
varying vec3 n,pt;
varying vec2 uv;
uniform float material,grid,lap;
float shine(float x,float k){return exp(-x*x*k);}
void main(){
 vec3 eye=normalize(vec3(0.,0.,28.)-pt);
 vec3 normal=normalize(n);if(dot(normal,eye)<0.)normal=-normal;
 vec3 r=reflect(-eye,normal);
 float edge=pow(1.-max(0.,dot(normal,eye)),2.75);
 float keys=shine(r.x*.88+r.y*.38+.43,32.)*.31+shine(r.x*.86-r.y*.47-.68,122.)*.51+shine(r.y-.87,160.)*.33;
 float back=shine(r.x+.13,22.)*shine(r.y-.45,60.);
 float fil=sin(uv.y*1212.+sin(uv.x*67.)*.9)*.45+sin(uv.y*831.)*.4+sin(uv.y*577.-uv.x*8.)*.32;
 float border=exp(-min(uv.y,1.-uv.y)*26.);
 float err=.008*sin(uv.y*121.+sin(uv.x*6.283)*9.)+.006*fil;
 float light=.079+err+.049*abs(r.y)+.058*max(0.,r.y)+keys*(.42+err*5.)+.25*back+edge*.66+.33*border;
 vec3 col=vec3(1.)*light;
 if(material<.5 && grid>.5){
  vec2 g=abs(fract(uv*vec2(88.,6.)+.5)-.5);float w=1.-smoothstep(.005,.038,min(g.x,g.y));
  col=mix(col,vec3(.61),w*.58);
 }
 if(material>.5 && material<2.5){
  float shade=.73+.21*abs(dot(normal,normalize(vec3(-.35,.51,1.))))+keys*.27+.1*border;
  col=(material<1.5?vec3(.956):vec3(.956))*shade+vec3(.075*edge+keys*.15);
 }else if(material>2.5)col=vec3(.72+keys*.42+.23*edge);
 // Measure across the actual surface. Flip v at each seam of the unrolled ribbon.
 float u0=.639;
 float du=lap+u0-uv.x;
 float sheet=floor(du+.5);
 float dx=abs(du-sheet)*18.94;
 float dy=(uv.y-.5)*(1.-2.*mod(sheet,2.));
 float shaft=max(dx-.062,abs(dy+.097)-.224);
 float head=max(max(dx-.190,dy-.391),max(.065-dy,dx-.58*(.391-dy)));
 float arrow=min(shaft,head);
 float center=1.-smoothstep(.006,.020,abs(uv.y-.5));
 float guide=center*(1.-smoothstep(.36,.48,abs(fract(uv.x*64.)-.5)));
 if(material<.5)col=mix(col,vec3(.96,.8,.53),.47*guide);
 col=mix(col,vec3(.13,.08,.02),1.-smoothstep(.020,.04,arrow));
 col=mix(col,vec3(1.,.72,.15),1.-smoothstep(-.008,.014,arrow));

 float fade=clamp(.97+pt.z*.033, .77,1.05);
 gl_FragColor=vec4(min(col*fade,vec3(1.)),1.);
}`
function setup(data){
 const gl=canvas.getContext('webgl',{antialias:true,alpha:false,preserveDrawingBuffer:false});if(!gl)throw Error('WebGL unavailable')

 const v=new DataView(data.buffer),len=v.getUint32(12,true),mesh=JSON.parse(new TextDecoder().decode(data.subarray(20,20+len)))
 const body=28+len, parts=mesh.meshes[0].primitives
 function shader(type,source){const sh=gl.createShader(type);gl.shaderSource(sh,source);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));return sh}
 const pr=gl.createProgram()
 gl.attachShader(pr,shader(gl.VERTEX_SHADER,vert));gl.attachShader(pr,shader(gl.FRAGMENT_SHADER,frag));gl.linkProgram(pr)
 if(!gl.getProgramParameter(pr,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(pr))
 gl.useProgram(pr)
 function buffer(i){const a=mesh.accessors[i],vw=mesh.bufferViews[a.bufferView],b=gl.createBuffer();gl.bindBuffer(vw.target,b);gl.bufferData(vw.target,data.subarray(body+vw.byteOffset,body+vw.byteOffset+vw.byteLength),gl.STATIC_DRAW);return {b,count:a.count}}
 for(const [key,name,size] of [['POSITION','P',3],['NORMAL','N',3],['TEXCOORD_0','UV',2]]){
  const i=gl.getAttribLocation(pr,name);buffer(parts[0].attributes[key]);gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,size,gl.FLOAT,false,0,0)
 }
 const sets=parts.map(p=>buffer(p.indices)),loc=name=>gl.getUniformLocation(pr,name),angle=loc('angle'),scale=loc('scale'),mat=loc('material'),grid=loc('grid')
 gl.clearColor(8/255,8/255,8/255,1);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE)
 let turned=0,tilted=20,wire=false,drag=null
 render=function(){
  if(canvas.clientWidth===0)return;
  const dpr=Math.max(1,Math.min(2,window.devicePixelRatio*1.4)),width=Math.round(canvas.clientWidth*dpr),height=Math.round(canvas.clientHeight*dpr)
  if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;gl.viewport(0,0,width,height)}
  const yr=turned*Math.PI/180,pr=tilted*Math.PI/180
  const halfHeight=Math.max(1.65,.61+Math.abs(Math.sin(pr))*Math.hypot(3.6*Math.sin(yr),2.42*Math.cos(yr)))
  const zoom=Math.min(width/8.13,height/(2.21*halfHeight))
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
  gl.uniform2f(scale,2*zoom/width,2*zoom/height);gl.uniform2f(angle,yr,pr);gl.uniform1f(grid,+wire);gl.uniform1f(mark,lap)
  sets.forEach(({b,count},i)=>{gl.uniform1f(mat,i);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,b);gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_SHORT,0)})
  $('yaw').textContent=Math.round(turned)+'°';$('pitch').textContent=Math.round(tilted)+'°';$('turn').value=turned;$('tilt').value=tilted
 }
 function go(x,y){turned=(x+180)%360; if(turned<0)turned+=360; turned-=180;tilted=Math.min(89,Math.max(-89,y));render()}
 $('turn').oninput=e=>go(+e.target.value,tilted);$('tilt').oninput=e=>go(turned,+e.target.value)
 $('reset').onclick=()=>{halt();trace(0);wire=false;$('lines').setAttribute('aria-pressed',false);go(0,20)}
 $('lines').onclick=()=>{wire=!wire;$('lines').setAttribute('aria-pressed',wire);render()}
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,turned,tilted]}
 canvas.onpointermove=e=>{if(drag)go(drag[2]+(e.clientX-drag[0])*280/canvas.clientWidth,drag[3]+(e.clientY-drag[1])*130/canvas.clientHeight)}
 canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=()=>drag=null
 canvas.onkeydown=e=>{let s=e.shiftKey?15:4;const steps={ArrowLeft:[-s,0],ArrowRight:[s,0],ArrowUp:[0,-s],ArrowDown:[0,s]};if(e.key==='Home'){$('reset').click();e.preventDefault()}if(steps[e.key]){e.preventDefault();go(turned+steps[e.key][0],tilted+steps[e.key][1])}}
 const progress=$('lap-progress'),places=Array.from(box.querySelectorAll('[data-lap]')),note=$('lap-state')
 const mark=loc('lap')
 let lap=0,job=0,dest=null
 const descriptions=['Start with the arrow pointing across the strip. Call this positive (+).','One lap. Same place, opposite direction. The orientation is negative (−).','Two laps. The arrow points the original way again. Up, and back down: a wave has begun.']
 const local=APFReader.scene(box)
 const chart=APFReader.waveform(box,progress.parentElement.querySelector('#lap-state'),'Direction at each return','Reversed','Same',2)
 local.start(()=>travel(1))
 function trace(x) {
   lap=x
   chart([0,1,0].slice(0,1+Math.floor(x)))
   const stop=Number.isInteger(x)
   places.forEach(b=>b.setAttribute('aria-pressed',String(stop&&Number(b.dataset.lap)===x)))
   progress.value=String(Math.round(x*1000))
   const state=stop?descriptions[x]:x<1?'First lap. Follow the arrow through the half-twist.':'Second lap. Watch the arrow pass through the twist again.'
   if(note.textContent!==state)note.textContent=state
   progress.setAttribute('aria-valuetext',stop?state:Math.floor(x*100)/100+' laps')
   render()
 }
 function halt(){local.cancel(job);job=0;dest=null}
 function travel(to) {
   const was=dest
   halt()
   if(was===to||to===0||lap===to||matchMedia('(prefers-reduced-motion: reduce)').matches){trace(to);return}
   const from=lap,start=local.now(),duration=Math.max(390,Math.abs(to-from)*3400)
   dest=to
   function move(t){
     const v=Math.min(1,Math.max(0,(t-start)/duration))
     trace(v===1?to:from+(to-from)*(v*v*(3-2*v)))
     if(v<1)job=local.frame(move)
     else {halt();if(to===1&&local.handsOff())local.later(()=>{if(local.handsOff())travel(2)},1750)}
   }
   job=local.frame(move)
 }
 places.forEach(b=>b.onclick=()=>travel(+b.dataset.lap))
 progress.oninput=()=>{halt();trace(Number(progress.value)/1000)}
 trace(0)

 window.addEventListener('resize',render);render()
}

})();

// Decorative waves around the silver strip; the experiments below are independent.
(()=>{
'use strict'
const cover=document.getElementById('strip-cover'), ribbon=document.getElementById('linescape'),ctx=ribbon.getContext('2d')
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
let lastPhase=-100;
function waves(phase,refresh=false){
 if(!ctx||!ribbon.clientWidth)return;
 if(!refresh&&Math.abs(phase-lastPhase)<.001)return
 lastPhase=phase;
 const width=ribbon.clientWidth,height=ribbon.clientHeight,dpr=Math.min(devicePixelRatio*1.4,2,8192/width)
 if(ribbon.width!==Math.round(width*dpr)||ribbon.height!==Math.round(height*dpr)){ribbon.width=Math.round(width*dpr);ribbon.height=Math.round(height*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height)
 // Curved lines frame the sculpture. They carry no numerical scale.
 const N=width<600?24:48,steps=Math.min(1000,Math.max(185,Math.round(width*.34)))
 for(let side=0;side<=1;side++){
  ctx.save()
  if(side===1){ctx.translate(width,height);ctx.scale(-1,-1)}
  const fill=ctx.createLinearGradient(0,0,width*.55,0)
  const c=side?'255,184,74':'126,188,255'
  for(const [x,a] of [[0,.7],[.16,.9],[.49,.98],[.77,.30],[.93,.02],[1,0]]) fill.addColorStop(x,'rgba('+c+','+a+')')
  ctx.strokeStyle=fill
  for(let i=0;i<=N;i++){
    let t=i/N
    ctx.globalAlpha=.25+.55*Math.pow(Math.cos((t-.2)*Math.PI),4)
    ctx.lineWidth=i%12===0?1.08:.66;
    ctx.beginPath()
    for(let j=0;j<=steps;j++){
      let u=j/steps, x=width*.55*u
      let theta=u*5.94+2.12+side*.2+phase*.8
      let amp=.168+.072*Math.sin((u+.6)*6.8)
      let y=height*(.48+amp*Math.sin(theta+t*2.28)+.14*(t-.5)*Math.cos(u*8+phase)+.047*Math.cos(2*theta+t*4+phase))
      if(j===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)
    }
    ctx.stroke()
  }
  ctx.restore()
 }
}

let frame=0;
const mount=cover.querySelector('.mount')
function move(e){
 if(reduced.matches)return
 const box=mount.getBoundingClientRect()
 const phase=Math.max(-1,Math.min(1,2*(e.clientX-box.left)/box.width-1))
 cancelAnimationFrame(frame)
 frame=requestAnimationFrame(()=>waves(phase))
}
mount.addEventListener('pointermove',move,{passive:true})
mount.addEventListener('pointerdown',move,{passive:true})
reduced.addEventListener('change',()=>{cancelAnimationFrame(frame);waves(0,true)})
if(window.ResizeObserver)new ResizeObserver(()=>waves(0,true)).observe(mount)
else window.addEventListener('resize',()=>waves(0,true))
waves(0,true)
})()
