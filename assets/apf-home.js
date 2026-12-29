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
if(trigger.tagName==='BUTTON')trigger.onclick=()=>{if(location.hash==='#strip-model')box.scrollIntoView();else location.hash='strip-model'}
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
// Leave the GLB off the critical path until the experiment is near the viewport.
if('IntersectionObserver' in window){
 const loader=new IntersectionObserver(entries=>{
   if(entries.some(e=>e.isIntersecting)){loader.disconnect();loadModel()}
 },{rootMargin:'640px 0px'})
 loader.observe(box)
}else window.addEventListener('load',loadModel,{once:true})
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
const arrowStart=.639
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
 float u0=${arrowStart};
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
// Sample the same silver mesh and UV coordinates used by the arrow shader.
// Compare its tail-to-tip vector with its initial vector in model space, so
// rotating the camera cannot change the trace. Cache just one circuit.
function stripAlignment(mesh,data,body,attributes,start) {
 const view=key=>{
   const accessor=mesh.accessors[attributes[key]]
   const buf=mesh.bufferViews[accessor.bufferView]
   return new Float32Array(data.buffer,body+buf.byteOffset,buf.byteLength/4)
 }
 const p=view('POSITION'),uv=view('TEXCOORD_0')
 const rows=new Map()
 for(let i=0;i<uv.length/2;i++){
   const u=uv[2*i]
   if(!rows.has(u))rows.set(u,[])
   rows.get(u).push(i)
 }
 function between(row,v){
   const k=row.findIndex(i=>uv[2*i+1]>=v)
   const a=row[k-1], b=row[k]
   const f=(v-uv[a*2+1])/(uv[b*2+1]-uv[a*2+1])
   return [0,1,2].map(j=>p[3*a+j]+f*(p[3*b+j]-p[3*a+j]))
 }
 const vectors=Array.from(rows,([u,row])=>{
   row.sort((a,b)=>uv[2*a+1]-uv[2*b+1])
   // Sample the arrow symmetrically about its centre so the seam swaps the endpoints.
   const tail=between(row,.179),tip=between(row,.821)
   return {u,d:tip.map((x,i)=>x-tail[i])}
 }).sort((a,b)=>a.u-b.u)
 function direction(u){
   let lo=0,hi=vectors.length-1
   while(hi-lo>1){const m=(hi+lo)>>1;if(vectors[m].u<u)lo=m;else hi=m}
   const a=vectors[lo],b=vectors[hi],f=(u-a.u)/(b.u-a.u)
   const d=a.d.map((x,i)=>x+f*(b.d[i]-x))
   const len=Math.hypot(...d)
   return d.map(x=>x/len)
 }
 const initial=direction(start)
 // Crossing the UV seam exchanges the two edges. A second lap restores them.
 const N=2048, table=new Float32Array(N+1)
 for(let k=0;k<=N;k++){
   const u=start+k/N
   table[k]=(u<1?1:-1)*direction(u%1).reduce((sum,x,i)=>sum+x*initial[i],0)
 }
 return lap=>{
   const full=Math.floor(lap),idx=(lap-full)*N,k=Math.floor(idx)
   return (full%2?-1:1)*(table[k]+(idx-k)*(table[k+1]-table[k]))
 }
}

// Each full lap returns the arrow to the same point. In Returns, only the sign
// is sampled. The other views use the mesh or an ideal evenly distributed half-turn.
function makePlot(canvas,alignment) {
 const ctx=canvas.getContext('2d')
 const mono=getComputedStyle(canvas).getPropertyValue('--mono')||'monospace'
 const gold='#ffc268', ice='#94cbff'
 let w,h,left,right,top,bottom,span,step,mid,ink
 function resize() {
   w=canvas.clientWidth; h=canvas.clientHeight
   const scale=Math.min(2,devicePixelRatio||1)
   canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale)
   ctx.setTransform(scale,0,0,scale,0,0)
   span=w<500?4:w<740?6:8
   left=w<500?40:88;right=w-12
   step=(right-left)/span
   top=23;bottom=h-39;mid=(top+bottom)/2
   ink=ctx.createLinearGradient(0,top,0,bottom)
   ink.addColorStop(0,gold);ink.addColorStop(.5,'#f1f6ff');ink.addColorStop(1,ice)
 }
 function draw(lap,mode,origin) {
   const digital=mode==='returns'
   if(!w || !h)return
   const x=v=>left+(v-origin)*step
   const y=v=>mid-(mid-top)*(mode==='strip'?alignment(v):Math.cos(Math.PI*(v%2)))
   const last=Math.floor(lap), stop=origin+span, pen=x(lap), level=digital?y(last):y(lap)
   const line=(a,b,c,d,col,width=1)=>{
     ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.strokeStyle=col;ctx.lineWidth=width;ctx.stroke()
   }
   const point=(a,b,r,c)=>{ctx.beginPath();ctx.arc(a,b,r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill()}
   const label=(s,a,b,col,size=12,align='center')=>{
     ctx.font=size+'px '+mono;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillStyle=col;ctx.fillText(s,a,b)
   }
   ctx.clearRect(0,0,w,h)
   label(w<500?'+':'Same +',left-17,top,gold,w<500?18:13,'right')
   label(w<500?'−':'Reverse −',left-17,bottom,ice,w<500?18:13,'right')
   label(w<500?'Lap':'Laps',left-14,h-12,'#a8bad3',12,'right')
   const skip=2**Math.max(0,Math.ceil(Math.log2((String(Math.floor(stop)).length*8+6)/step)))
   for(let i=Math.ceil(origin);i<=stop;i++) {
     if(i%skip===0)label(String(i),x(i),h-12,i<=lap?'#d0ddf0':'#8196b5',12)
   }
   ctx.save()
   ctx.beginPath();ctx.rect(left-8,0,right-left+16,h-23);ctx.clip()
   for(let i=0;i<=4;i++)line(left,top+i*(bottom-top)/4,right,top+i*(bottom-top)/4,i===2?'#40526e':i%2?'#17283f':'#293e58')
   for(let i=Math.ceil(origin*4);i<=stop*4;i++){
     const u=x(i/4)
     if(i%4===0)line(u,top-7,u,bottom+8,i%8?'#263956':'#354965')
     else line(u,mid-2,u,mid+2,'#53657e')
   }
   const path=(a,b)=>{
     ctx.beginPath();ctx.moveTo(x(a),digital?y(Math.floor(a)):y(a))
     if(digital){
       for(let i=Math.floor(a)+1;i<=b;i++){ctx.lineTo(x(i),y(i-1));ctx.lineTo(x(i),y(i))}
       ctx.lineTo(x(b),y(Math.floor(b)))
     }else{
       const count=Math.ceil((b-a)*step/(mode==='strip' ? .7 : 2))
       for(let i=1;i<=count;i++){const t=a+(b-a)*i/count;ctx.lineTo(x(t),y(t))}
     }
   }
   ctx.lineCap='round';ctx.lineJoin='round'
   // Dashes are a preview. Keep a small amount ahead of the writing point.
   path(lap,stop);ctx.setLineDash([4,6]);ctx.strokeStyle='#536a89';ctx.lineWidth=1.7;ctx.stroke();ctx.setLineDash([])
   if(lap>origin){
     path(origin,lap)
     ctx.strokeStyle=ink;ctx.lineWidth=2.7
     ctx.shadowBlur=10;ctx.shadowColor='#8bb7ff77';ctx.stroke();ctx.shadowBlur=0
     ctx.lineTo(pen,mid);ctx.lineTo(left,mid);ctx.closePath()
     ctx.fillStyle=ink;ctx.globalAlpha=.095;ctx.fill();ctx.globalAlpha=1
   }
   for(let i=Math.ceil(origin);i<=last;i++){
     const c=i%2?ice:gold
     point(x(i),y(i),5.6,'#0c1726');point(x(i),y(i),3.6,c)
   }
   line(pen,top-12,pen,bottom+12,'#f6fafdb3',1)
   const halo=ctx.createRadialGradient(pen,level,0,pen,level,21)
   halo.addColorStop(0,'#fffaf2aa');halo.addColorStop(1,'#bddcff00')
   point(pen,level,21,halo);point(pen,level,6.3,'#0c1726');point(pen,level,4.6,'#fff')
   ctx.restore()
 }
 return {resize,draw,get span(){return span},get left(){return left},get right(){return right}}
}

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
  gl.uniform2f(scale,2*zoom/width,2*zoom/height);gl.uniform2f(angle,yr,pr);gl.uniform1f(grid,+wire);gl.uniform1f(mark,lap%2)
  sets.forEach(({b,count},i)=>{gl.uniform1f(mat,i);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,b);gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_SHORT,0)})
  $('yaw').textContent=Math.round(turned)+'°';$('pitch').textContent=Math.round(tilted)+'°';$('turn').value=turned;$('tilt').value=tilted
 }
 function go(x,y){turned=(x+180)%360; if(turned<0)turned+=360; turned-=180;tilted=Math.min(89,Math.max(-89,y));render()}
 $('turn').oninput=e=>go(+e.target.value,tilted);$('tilt').oninput=e=>go(turned,+e.target.value)
 $('reset').onclick=()=>{wire=false;$('lines').setAttribute('aria-pressed',false);go(0,20)}
 $('lines').onclick=()=>{wire=!wire;$('lines').setAttribute('aria-pressed',wire);render()}
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,turned,tilted]}
 canvas.onpointermove=e=>{if(drag)go(drag[2]+(e.clientX-drag[0])*280/canvas.clientWidth,drag[3]+(e.clientY-drag[1])*130/canvas.clientHeight)}
 canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=()=>drag=null
 canvas.onkeydown=e=>{let s=e.shiftKey?15:4;const steps={ArrowLeft:[-s,0],ArrowRight:[s,0],ArrowUp:[0,-s],ArrowDown:[0,s]};if(e.key==='Home'){$('reset').click();e.preventDefault()}if(steps[e.key]){e.preventDefault();go(turned+steps[e.key][0],tilted+steps[e.key][1])}}
const alignment=stripAlignment(mesh,data,body,parts[0].attributes,arrowStart)
 const mark=loc('lap'), plot=makePlot($('mw-chart'),alignment), progress=$('lap-progress')
 const play=$('mw-play'), rate=$('mw-speed'), message=$('mw-message'), note=$('lap-state')
 const modes=[...box.querySelectorAll('[data-plot]')]
 const reduce=matchMedia('(prefers-reduced-motion: reduce)'), autoplay=$('play-on-scroll')
 const onStrip=note.textContent
 let lap=0, origin=0, mode='strip', pointer=null, moving=false, manual=false
 let frame=0, last=null, visible=false, target=null
 function paint(){
   // Fold the shader input only. Keep the chart and its labels on total laps.
   if(pointer===null)origin=Math.max(0,lap-plot.span*.75)
   plot.draw(lap,mode,origin)
   const n=Math.floor(lap), cycles=Math.floor(n/2)
   const set=(id,t)=>{const node=$(id);if(node.textContent!==t)node.textContent=t}
   set('mw-laps',(Math.floor(lap*100+1e-8)/100).toFixed(2))
   set('mw-unit',$('mw-laps').textContent==='1.00'?'lap':'laps')
   set('mw-cycles',cycles+(cycles===1?' cycle':' cycles'))
   progress.max=String(Math.ceil((origin+plot.span)*1000))
   progress.value=String(Math.round(lap*1000))
   const description=$('mw-laps').textContent+ ' '+$('mw-unit').textContent+'. '+(n%2?'Reversed':'Same direction')+' at lap '+n+'.'
   progress.setAttribute('aria-valuetext',description)
   render()
 }
 function schedule(){
   if(frame)return
   if(moving && visible && !document.hidden && !document.querySelector('dialog[open]'))frame=requestAnimationFrame(tick)
 }
 function sync(){
   if(!manual)moving=autoplay?autoplay.checked:!reduce.matches
   play.textContent=moving?'Pause':'Play'
   play.classList.toggle('running',moving)
   last=null
   cancelAnimationFrame(frame);frame=0;schedule()
 }
 function tick(stamp){
   frame=0
   const delta=last===null?0:Math.max(0,Math.min(100,stamp-last))
   last=stamp
   lap+=delta*Number(rate.value)/3000
   if(target!==null && lap>=target){
     lap=target;target=null;moving=false;sync()
   }
   paint()
   if(!moving)message.textContent=progress.getAttribute('aria-valuetext')
   schedule()
 }
 function control(run,to=null){
   manual=true;target=to;moving=run;sync()
   if(!run)message.textContent=progress.getAttribute('aria-valuetext')
 }
 play.onclick=()=>control(!moving)
 $('mw-next').onclick=()=>{
   const to=Math.floor(lap)+1
   if(reduce.matches){lap=to;paint();control(false)}
   else control(true,to)
 }
 $('mw-restart').onclick=()=>{lap=0;paint();control(false)}
 modes.forEach(b=>b.onclick=()=>{
   mode=b.dataset.plot
   modes.forEach(k=>k.setAttribute('aria-pressed',String(k===b)))
   note.textContent=mode==='strip'?onStrip:
     mode==='returns'?'At each return the arrow points the same way (+) or the opposite way (−). The line holds the last answer.':
     'Each dot marks a return. Spreading the half-twist evenly between returns gives a smooth cosine wave.'
   paint()
 })
 // Scrub the time window as it was at pointer-down. The input also
 // supports the keyboard and assistive technologies independent of dragging.
 function scrub(e){
   const dx=e.clientX-progress.getBoundingClientRect().left-plot.left
   lap=origin+plot.span*Math.max(0,Math.min(1,dx/(plot.right-plot.left)))
   if(Math.abs(lap-Math.round(lap))<.04)lap=Math.round(lap)
   paint()
 }
 const surface=progress.parentElement
 let pending=null
 function begin(e){
   progress.focus({preventScroll:true})
   pointer=e.pointerId;pending=null
   control(false);scrub(e)
 }
 surface.onpointerdown=e=>{
   if(e.button!==0||!e.isPrimary||pointer!==null)return
   e.preventDefault()
   surface.setPointerCapture(e.pointerId)
   if(e.pointerType==='touch')pending={id:e.pointerId,x:e.clientX}
   else begin(e)
 }
 surface.onpointermove=e=>{
   if(e.pointerId===pointer)scrub(e)
   else if(e.pointerId===pending?.id && Math.abs(e.clientX-pending.x)>6)begin(e)
 }
 surface.onpointerup=e=>{
   if(e.pointerId===pending?.id)begin(e)
   else if(e.pointerId===pointer)scrub(e)
 }
 surface.onlostpointercapture=e=>{
   if(e.pointerId===pending?.id)pending=null
   if(e.pointerId!==pointer)return
   pointer=null;message.textContent=progress.getAttribute('aria-valuetext')
 }
 progress.oninput=()=>{if(pointer===null){lap=Number(progress.value)/1000;paint();control(false)}}
 progress.onkeydown=e=>{
   const dist={ArrowLeft:-.05,ArrowDown:-.05,ArrowRight:.05,ArrowUp:.05,PageUp:1,PageDown:-1,Home:-lap,End:origin+plot.span-lap}[e.key]
   if(dist===undefined)return
   e.preventDefault()
   lap=Math.max(0,Math.round((lap+dist)*1000)/1000);paint();control(false)
 }
 const resize=()=>{if(box.isConnected){plot.resize();paint()}}
 resize()
 if('ResizeObserver' in window)new ResizeObserver(resize).observe($('mw-chart'))
 else window.addEventListener('resize',resize)
 if('IntersectionObserver' in window){
   new IntersectionObserver(es=>{
     visible=es[es.length-1].isIntersecting;sync()
   },{threshold:0}).observe($('model'))
 }else visible=true
 document.addEventListener('visibilitychange',sync)
 document.addEventListener('toggle',e=>{if(e.target.matches('dialog'))sync()},true)
 autoplay?.addEventListener('change',sync)
 reduce.addEventListener('change',()=>{if(reduce.matches){moving=false;target=null}sync()})
 canvas.addEventListener('webglcontextlost',()=>control(false))
 sync()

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
