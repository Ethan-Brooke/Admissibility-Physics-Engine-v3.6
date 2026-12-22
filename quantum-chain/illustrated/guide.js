
const modal=document.getElementById('zoom'),big=document.getElementById('enlarged')
if (typeof modal.showModal==='function') for(const open of document.querySelectorAll('[data-zoom]')){
 open.hidden=false
 open.onclick=()=>{
 const f=open.closest('figure'),img=f.querySelector('img')
 document.getElementById('large-title').textContent=f.closest('section').querySelector('h1, h2').textContent
 big.src=img.src;big.alt=img.alt
 modal.showModal();big.parentElement.scrollLeft=0
 }
}
document.getElementById('close').onclick=()=>modal.close()
modal.onclick=e=>{if(e.target===modal)modal.close()}

;
(() => {
'use strict'
const lesson=document.getElementById('occupant')
const $=s=>lesson.querySelector(s)
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
const grid=$('.diagram svg')
const gridParts=['.site-dot','.station','.eight','.ring-label'].map(s=>grid.querySelector(s))
let entered=false
function introduce(){
 if(entered)return
 entered=true
 if(reduced.matches||!grid.animate)return
 for(const [i,p] of gridParts.entries()){
   const wait=[0,120,750,1160][i]
   p.animate([{opacity:0},{opacity:1}],{duration:490,delay:wait,fill:'backwards'})
 }
 const ring=$('.ring-line')
 ring.animate([{strokeDashoffset:120},{strokeDashoffset:0}],{duration:790,delay:580,fill:'backwards',easing:'ease-in-out'})
}
lesson.classList.add('animated-grid')
if('IntersectionObserver' in window){
 const io=new IntersectionObserver(items=>{if(items[0].isIntersecting){introduce();io.disconnect()}},{threshold:.6})
 io.observe(grid)
}else introduce()

// APF graphite ribbon. Grid a real 3D parametric surface once per size.
// Store the frontmost (longitudinal, transverse) coordinates for every pixel.
// This lets the moving ink follow the surface even at its edge and seam.
function ribbon(canvas){
const {PI,cos,sin,sqrt,atan,asin,hypot,abs,max,min}=Math
let twist=true
const origin=.639
const tau=2*PI;
const norm=v=>{let r=hypot(...v);return v.map(s=>s/r)}, cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],sub=(a,b)=>a.map((x,k)=>x-b[k]);
const start=-PI/2, a=3.58, b=2.38, half=.49;
function center(t){return [a*sin(t),.044*cos(2*t)-.061*sin(t)+.032*sin(3*t),-b*cos(t)]}
function xyz(t,v){
 const base=center(t),tangent=norm(sub(center(t+.00001),center(t-.00001)));
 const outward=norm(cross([0,1,0],tangent)),up=cross(tangent,outward)
 const angle=twist?PI/2+Math.atan2(12*sin((t-PI)/2),cos((t-PI)/2))+.12*sin(t)**2:flatAngle;
 const bow=.026*(v/half)**2*cos(angle)
 const vx=v*cos(angle)-bow*sin(angle),vy=v*sin(angle)+bow*cos(angle)
 return base.map((x,k)=>x+vx*up[k]+vy*outward[k])
}
const N=16384,arc=[0]
for(let i=0;i<N;i++)arc.push(arc[i]+hypot(...sub(center(start+tau*i/N),center(start+tau*(i+1)/N))))
const length=arc[N];
function toArc(t){let f=(t-start)*N/tau, i=Math.floor(f);return arc[i]+(f-i)*(arc[i+1]-arc[i])}
function toAngle(s){let i=0,j=N;while(j>i+1){let c=(i+j)>>1;if(arc[c]>s)j=c;else i=c}return start+tau*(i+(s-arc[i])/(arc[j]-arc[i]))/N}
const station=toAngle(origin*length),flatAngle=PI/2+Math.atan2(12*sin((station-PI)/2),cos((station-PI)/2))+.12*sin(station)**2;
const W=.585,H=W/2,D=.083;
const marks=[-.786,-.238,.251,.732,-.697,-.258,.372,.79].map((x,i)=>{
 const back=i<4,t=back?asin(x):PI-asin(x),s=toArc(t);
 // s runs left to right on the far path and right to left on the near path.
 const vertical=i<6?1:-1, horizontal= i<6?1:-1
 const v=back?.064:i<6?.019:-.024;
 return {s,v,vertical,horizontal,mat:(i===0||i===7)?2:1}
})
function material(s,v){
 if(abs(v)>half-.014)return 3;
 for(const m of marks){
  const x=(s-m.s)*m.vertical,y=(v-m.v)*m.horizontal
  if(abs(x)<=W/2&&abs(y)<=H/2&&(x>=W/2-D||y>=H/2-D))return m.mat
 }
 return 0
}

const ctx=canvas.getContext('2d')
if(!ctx)throw Error('2D canvas unavailable')
const tilt=.448,eta=cos(tilt),si=sin(tilt)
const turn=([x,y,z])=>[x,eta*y-si*z,si*y+eta*z]
const clamp=x=>min(1,max(0,x))
const fade=(x,a,b)=>clamp((x-a)/(b-a))
const shine=(x,k)=>Math.exp(-x*x*k)
let w,h,zoom,base,frame,bins,spine,U,V
function project(q){
 const [x,y,z]=turn(q),depth=1/(1-z/28)
 return [w/2+x*depth*zoom,h*.472-y*depth*zoom,depth]
}
function vertex(u,v){
 const t=toAngle(u*length),p=xyz(t,v)
 const n=turn(norm(cross(sub(xyz(t+.0002,v),xyz(t-.0002,v)),sub(xyz(t,v+.0002),xyz(t,v-.0002)))))
 const q=turn(p),eye=norm(sub([0,0,28],q))
 const dot=n[0]*eye[0]+n[1]*eye[1]+n[2]*eye[2]
 const [rx,ry]=n.map((m,j)=>2*dot*m-eye[j])
 const spec=shine(rx*.88+ry*.38+.43,32)*.25+shine(rx*.86-ry*.47-.68,122)*.42+shine(ry-.87,160)*.29
 const light=(.21+.06*abs(ry)+.095*max(0,ry)+spec+.45*(1-abs(dot))**2.75+.13*shine(rx+.13,24)*shine(ry-.45,60))*(.98+q[2]*.054)
 return [...project(p),u,v,light]
}
const pixel=(a,j,r,g,b)=>{a[j]=r;a[j+1]=g;a[j+2]=b;a[j+3]=255}
function bake(mode){
 twist=mode
 const sz=canvas.getBoundingClientRect()
 if(!sz.width||!sz.height)return
 const k=min(2.5,1520/sz.width)
 canvas.width=w=Math.round(sz.width*k);canvas.height=h=Math.round(sz.height*k)
 zoom=min(w/8.12,h/3.67)
 base=ctx.createImageData(w,h)
 frame=ctx.createImageData(w,h)
 const bg=base.data,depth=new Float32Array(w*h),L=new Float32Array(w*h)
 U=new Float32Array(w*h);V=new Float32Array(w*h)
 bins=Array.from({length:160},()=>[])
 spine=[]
 function tri(a,b,c){
  const x0=max(0,Math.floor(min(a[0],b[0],c[0]))),x1=min(w-1,Math.ceil(max(a[0],b[0],c[0])))
  const y0=max(0,Math.floor(min(a[1],b[1],c[1]))),y1=min(h-1,Math.ceil(max(a[1],b[1],c[1])))
  const ax=a[0]-c[0],ay=a[1]-c[1],bx=b[0]-c[0],by=b[1]-c[1],area=ax*by-bx*ay
  if(abs(area)<1e-8)return
  for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
   const dx=x+.5-c[0],dy=y+.5-c[1],i=y*w+x
   let f=(dx*by-dy*bx)/area,g=(dy*ax-dx*ay)/area,e=1-f-g
   if(f<-.000001||g<-.000001||e<-.000001)continue
   f*=a[2];g*=b[2];e*=c[2]
   const d=f+g+e
   if(depth[i]>=d)continue
   depth[i]=d
   U[i]=(f*a[3]+g*b[3]+e*c[3])/d
   V[i]=(f*a[4]+g*b[4]+e*c[4])/d
   L[i]=(f*a[5]+g*b[5]+e*c[5])/d
  }
 }
 let last
 const slices=420,rows=12
 for(let i=0;i<=slices;i++){
   const current=[]
   for(let j=0;j<=rows;j++){
    const p=vertex(i/slices,half*(2*j/rows-1)); current.push(p)
    if(i&&j){tri(last[j-1],p,current[j-1]);tri(last[j-1],last[j],p)}
   }
   last=current
 }
 for(let i=0;i<depth.length;i++){
   if(!depth[i])continue
   const u=U[i],v=V[i],a=abs(v),s=u*length,d=(origin-u+1)%1
   U[i]=d
   // v on the first trip is reversed where the first trip passed the UV seam.
   if(twist&&u>origin)V[i]=-v
   const mat=material(s,v),grain=.008*sin(v*1307+sin(u*49))+.004*sin(v*553-u*23)
   const l=L[i]+.16*Math.exp((a-half)*35)+grain
   let R=210*l-16,G=223*l+6,B=231*l+21
   if(mat===1||mat===2){R=140+l*64;G=157+l*64;B=169+l*64}
   if(mat===3){R=134+l*90;G=154+l*90;B=177+l*90}
   if(mat===0&&a<.012&&d*72%1<.58){R=165;G=192;B=207}
   if(min(d,1-d)*length<.045&&a>.371){R=255;G=211;B=112}
   if(a<.018)spine.push(i)
   pixel(bg,i*4,R,G,B)
   bins[min(159,Math.floor(d*160))].push(i)
 }
}
function paint(lap){
 if(!frame)return
 const ink=frame.data
 ink.set(base.data)
 const phase=lap%1
 for(const i of spine){
   const dist=U[i]
   if(dist<=phase || lap===1 || lap===2)pixel(ink,4*i,114,223,193)
 }
 // Compare a crosswise arrow with the local frame at its departure.
 // A twist interchanges the two transverse directions at every full circuit.
 const offset=Math.floor(phase*160)
 for(let k=-4;k<=4;k++){
   const list=bins[(offset+k+160)%160]
   for(let ii=0;ii<list.length;ii++){
     const i=list[ii],d=lap-U[i],round=Math.round(d)
     const x=abs(d-round)*length,y=V[i]*(twist&&abs(round)%2===1?-1:1)
     const shaft=max(x-.062,abs(y+.104)-.233)
     const head=max(max(x-.203,y-.395),max(.045-y,x-.6*(.395-y)))
     const arrow=min(shaft,head)
     if(arrow>.035)continue
     const r=fade(arrow,.005,-.01)
     pixel(ink,i*4,9+137*r,29+226*r,37+180*r)
   }
 }
 ctx.putImageData(frame,0,0)
 // Gold station ticks stay at both edges even when the arrow moves.
 const startAngle=toAngle(origin*length)
 for(const sign of [-1,1]){
  const edge=project(xyz(startAngle,sign*half))
  const inner=project(xyz(startAngle,sign*half*.88))
  const dx=edge[0]-inner[0],dy=edge[1]-inner[1],scale=min(3.6,zoom*.16/max(hypot(dx,dy),1))
  ctx.beginPath();ctx.moveTo(edge[0],edge[1]);ctx.lineTo(edge[0]+dx*scale,edge[1]+dy*scale)
  ctx.lineWidth=max(2.8,zoom*.045);ctx.lineCap='round';ctx.strokeStyle='#ffce7b';ctx.stroke()
 }
 // A small tracer remains visible as the arrow passes edge-on.
 if(lap!==0&&lap!==1&&lap!==2){
   const a=toAngle(((origin-phase+1)%1)*length),[x,y]=project(center(a))
   const radius=max(13,zoom*.28)
   const light=ctx.createRadialGradient(x,y,0,x,y,radius)
   light.addColorStop(0,'rgba(167,255,219,.5)');light.addColorStop(1,'rgba(167,255,219,0)')
   ctx.fillStyle=light;ctx.fillRect(x-radius,y-radius,2*radius,2*radius)
   ctx.fillStyle='#e3fff4';ctx.beginPath();ctx.arc(x,y,max(2,zoom*.034),0,tau);ctx.fill()
 }
}
return {bake,paint}
}


const canvas=$('#strip'),note=$('#explain'),play=$('#go-lap'),reset=$('#rewind'),speed=$('#slow'),seek=$('#motion')
const jumps=[...lesson.querySelectorAll('[data-point]')],modes=[...lesson.querySelectorAll('[data-twist]')]
let lap=0,twist=true,slow=false,running=false,visited=0,lastNote='',job=0,lastFrame=0,lastWidth=0
const pauseIcon='M3 2H7V16H3Z M11 2H15V16H11Z',playIcon='M4 2L16 9 4 16Z'
let model
try{
 model=ribbon(canvas)
 lesson.classList.add('running-ui')
 model.bake(twist)
 model.paint(0)
 lastWidth=canvas.clientWidth
}catch(e){lesson.classList.remove('running-ui');return}

function describe(){
 if(lap===0)return twist?['Start at the gold ticks.','Call this direction positive (+). Watch the arrow as it passes through the half-twist.','warm']:['Take out the twist.','The starting arrow is unchanged. Predict what one lap will do now.','warm']
 if(lap===1)return twist?['Same place, opposite direction.','The arrow points the other way (−). Switch to the untwisted loop to compare at one lap.','green']:['Same place, same direction.','The arrow stays positive (+). Switch to the Möbius strip to see what the twist changes.','green']
 if(lap===2)return twist?['Back to positive (+).','Two reversals restore the starting direction. One lap flips the sign, two restore it.','green']:['Still positive (+).','The untwisted loop preserves the direction on every lap. A half-twist changes that.','green']
 if(!running)return twist?['Paused on the strip.','Drag the slider through the twist, or switch to the untwisted loop at this same spot.','']:['Paused on the loop.','The arrow is at the same distance from the start. Switch to the Möbius strip to compare.','']
 const f=lap%1
 if(!twist)return ['On the untwisted loop.','The arrow follows the same route. Watch where it points as it reaches the gold ticks.','']
 if(f>.782&&f<.968)return ['Through the twist.','The arrow turns with the surface. Keep watching the tip as it comes back into view.','warm']
 return [lap<1?'First lap.':'Second lap.',lap<1?'The arrow stays across the width. Compare its direction only when it reaches the gold ticks.':'Follow the same arrow. It will cross the half-twist a second time.','']
}
function setUI(){
 const step=Number.isInteger(lap)
 const text=running?'Pause':lap===2?'Replay':!step?(reduced.matches?'Finish lap':'Resume'):lap===1?(reduced.matches?'Show lap 2':'Play lap 2'):(reduced.matches?'Show lap 1':'Play one lap')
 if(play.lastElementChild.textContent!==text)play.lastElementChild.textContent=text
 const ico=running?pauseIcon:playIcon
 if(play.querySelector('path').getAttribute('d')!==ico)play.querySelector('path').setAttribute('d',ico)
 seek.value=String(Math.round(lap*1000))
 seek.style.setProperty('--at',String(lap*50)+'%')
 const num=lap===0?'Start':step?lap+(lap===1?' lap':' laps'):Math.round((lap%1)*100)+' percent of lap '+(Math.floor(lap)+1)
 seek.setAttribute('aria-valuetext',num+(step?(lap===1&&twist?', negative':', positive'):''))
 visited=Math.max(visited,Math.floor(lap))
 jumps.forEach((b,i)=>{
   const known=i<=visited,sign=i===1&&twist?'−':'+',s=known?sign:'?'
   b.classList.toggle('known',known)
   b.setAttribute('aria-pressed',String(i===lap))
   if(b.lastElementChild.textContent!==s)b.lastElementChild.textContent=s
   b.setAttribute('aria-label',['Go to start','Go to one lap','Go to two laps'][i]+(known?(sign==='+'?', positive':', negative'):''))
 })
 const [title,detail,kind]=describe()
 if(title!==lastNote){lastNote=title;note.innerHTML='<strong class="'+kind+'">'+title+'</strong> '+detail}
 speed.hidden=reduced.matches
}
function paint(){model.paint(lap);setUI()}
function halt(){running=false;cancelAnimationFrame(job);job=0}
function jump(n){halt();lap=n;paint()}
function resetAll(){visited=0;jump(0)}
function advance(){
 if(running){halt();setUI();return}
 if(lap===2){visited=0;lap=0}
 const to=Math.floor(lap)+1
 if(reduced.matches){jump(to);return}
 running=true
 lastFrame=performance.now()
 function tick(now){
  if(!running)return
  const dt=Math.max(0,Math.min(85,now-lastFrame))
  lastFrame=now
  // Slow at the front twist and at each comparison, so direction is visible.
  const f=lap%1,ratio=twist && f>.842 && f<.94 ? .30 : 1
  const v=ratio*(slow ? .5 : 1)/4050
  lap=Math.min(to,lap+dt*v)
  if(lap===to){halt();paint();return}
  paint()
  job=requestAnimationFrame(tick)
 }
 paint();job=requestAnimationFrame(tick)
}
play.addEventListener('click',advance)
reset.addEventListener('click',resetAll)
speed.onclick=()=>{slow=!slow;speed.setAttribute('aria-pressed',String(slow))}
for(const b of jumps)b.onclick=()=>jump(+b.dataset.point)
for(const b of modes)b.onclick=()=>{
 const next=Boolean(+b.dataset.twist)
 if(next===twist)return
 halt();twist=next
 modes.forEach(x=>x.setAttribute('aria-pressed',String(x===b)))
 model.bake(twist);paint()
}
seek.onpointerdown=()=>{if(running){halt();setUI()}}
seek.oninput=()=>jump(Number(seek.value)/1000)
document.addEventListener('visibilitychange',()=>{if(document.hidden&&running){halt();setUI()}})
if('IntersectionObserver' in window)new IntersectionObserver(([v])=>{if(!v.isIntersecting&&running){halt();setUI()}}).observe(canvas)
reduced.addEventListener('change',()=>{halt();setUI()})
function resize(){if(canvas.clientWidth&&canvas.clientWidth!==lastWidth){lastWidth=canvas.clientWidth;model.bake(twist);paint()}}
if('ResizeObserver' in window)new ResizeObserver(resize).observe(canvas)
else window.addEventListener('resize',resize)
setUI()
})()

;

(() => {
'use strict'
const scene=document.getElementById('crossing')
if(!scene)return
const by=id=>document.getElementById('cx-'+id)
const media=window.matchMedia('(prefers-reduced-motion: reduce)')
const play=by('go'),slider=by('slider'),say=by('say'),guess=by('guess')
const modes=[...scene.querySelectorAll('[data-boundaries]')]
const stops=[...scene.querySelectorAll('[data-cx]')]
const points=[[48,134,210,286,372],[126,164,188,212,372]]
const ns=['Blank','A single mark','A mark nested inside a second mark']
const set=(node,k,val)=>{if(node.getAttribute(k)!==String(val))node.setAttribute(k,val)}
const txt=(node,val)=>{if(node.textContent!==val)node.textContent=val}
const clamp=x=>Math.max(0,Math.min(1,x))
let mode=0,t=0,rate=1,running=false,frame=0,answer=null,previousText=''
let comparison=0,animation=0,beside=false
const count=()=>t<500?0:t<1500?1:2
function message(n){
 if(t===0)return mode===0?['Start outside.','The hollow point is unmarked. The dashed box holds a blank.']:['Start in the center.','Inside both circles, the point starts unmarked. The dashed box holds a blank.']
 if(t===1000)return ['One crossing.','The point is marked. What will the next crossing give?']
 if(t===2000){
  const hint=answer===0?'You predicted it. ':answer===1?'The second crossing undoes the first. ':''
  return ['The value returns.',hint+'The point is in a new place. Two nested marks give a blank, so it’s unmarked again.']
 }
 if(n===1)return [running?'Marked.':'Paused · Marked.',mode?'The point is between the two boundaries. One mark records the first crossing.':'The point is inside the circle. One mark records the first crossing.']
 if(n===0)return [running?'Unmarked.':'Paused · Unmarked.',mode?'The point is still inside both boundaries.':'The point hasn’t reached the boundary yet.']
 return [running?'Unmarked again.':'Paused · Unmarked.','The outer mark encloses the first. The two nested marks have the value of a blank.']
}
function paint(instant=false){
 const n=count(),filled=n===1,p=points[mode]
 const part=Math.min(3,Math.floor(t/500)),u=t/500-part
 const x=p[part]+(p[part+1]-p[part])*u
 set(by('one'),'visibility',mode?'hidden':'visible')
 set(by('two'),'visibility',mode?'visible':'hidden')
 set(by('origin'),'transform','translate('+p[0]+' 100)')
 set(by('point'),'transform','translate('+x+' 100)')
 set(by('track'),'d','M'+p[0]+' 100H372')
 set(by('trail'),'d','M'+p[0]+' 100H'+x)
 set(by('dot'),'fill',filled?'#a7f4d6':'#0e1b2b')
 by('value').classList.toggle('cx-fill',filled)
 txt(by('word'),filled?'Marked':'Unmarked')
 txt(by('expression'),ns[n])
 txt(by('svg-desc'),mode?'From the center of two nested circles, the point becomes marked between them and unmarked after leaving the second circle.':'A hollow point starts outside the boundary, fills on entry and becomes hollow on exit.')
 set(by('blank'),'opacity',n===0?1:0)
 const smooth=running&&!instant&&!media.matches
 for(const [id,when] of [['inner',500],['outer',1500]]){
  let shown=t>=when
  set(by(id),'opacity',shown?1:0)
  set(by(id),'stroke-dashoffset',shown&&smooth?1-clamp((t-when+16)/135):0)
 }
 const diff=t-(n===2?1500:500),pulse=clamp(diff/142)
 set(by('flash'),'cx',p[n===2?3:1])
 set(by('flash'),'r',12+16*pulse)
 set(by('flash'),'opacity',smooth&&n&&diff>=0 ? .76*(1-pulse) : 0)
 const ready=t===0||t===1000||t===2000
 const label=running?'Pause':t===2000?'Replay':!ready?(media.matches?'Finish step':'Resume'):t===0?'Cross once':'Cross again'
 txt(play.lastElementChild,label)
 set(play.querySelector('path'),'d',running?'M3 2H7V16H3Z M11 2H15V16H11Z':'M4 2L16 9 4 16Z')
 slider.value=String(t)
 slider.style.setProperty('--at',(t/20)+'%')
 set(slider,'aria-valuetext',(t===0?'Start':t===2000?'End':Math.round(t/20)+'% of path')+', '+n+(n===1?' crossing, marked':' crossings, unmarked'))
 stops.forEach((b,i)=>set(b,'aria-pressed',i*1000===t))
 modes.forEach((b,i)=>set(b,'aria-pressed',i===mode))
 const [first,rest]=message(n)
 if(previousText!==first+rest){say.replaceChildren();const lead=document.createElement('strong');lead.textContent=first;say.append(lead,document.createTextNode(' '+rest));previousText=first+rest}
 guess.hidden=t!==1000||running
 by('slow').hidden=media.matches
}
function stop(){cancelAnimationFrame(frame);running=false;frame=0}
function jump(x){stop();answer=null;t=x;paint(true)}
function frameLesson(){
 const box=document.getElementById('crossing-demo').getBoundingClientRect()
 const drawing=scene.querySelector('.cx-drawing').getBoundingClientRect()
 const height=window.innerHeight
 if(box.bottom<=height-10 || box.bottom-drawing.top>height-18)return
 window.scrollBy({top:Math.ceil(box.bottom-height)+12,behavior:media.matches?'instant':'smooth'})
}
function go(){
 if(running){stop();paint(true);return}
 if(t===2000){t=0;answer=null}
 const to=t<1000?1000:2000,from=t
 if(to===1000)frameLesson()
 if(media.matches){t=to;paint(true);return}
 running=true
 let elapsed=0,last=performance.now()
 const duration=Math.max(260,(to-from)*2.48)
 function step(now){
  if(!running)return
  elapsed+=Math.max(0,Math.min(85,now-last))*rate
  last=now
  const f=clamp(elapsed/duration)
  t=f===1?to:Math.min(to-1,Math.max(from+1,Math.round(from+(to-from)*(.5-.5*Math.cos(Math.PI*f)))))
  if(f>=1)stop()
  paint()
  if(running)frame=requestAnimationFrame(step)
 }
 paint()
 frame=requestAnimationFrame(step)
}
function halt(){if(running){stop();paint(true)}}
play.onclick=go
by('reset').onclick=()=>jump(0)
by('slow').onclick=()=>{rate=rate===1 ? .5 : 1;set(by('slow'),'aria-pressed',rate===.5)}
slider.onpointerdown=halt
slider.oninput=()=>jump(+slider.value)
for(const b of modes)b.onclick=()=>{if(mode===+b.dataset.boundaries-1)return;stop();mode=+b.dataset.boundaries-1;answer=null;paint(true)}
for(const b of stops)b.onclick=()=>{jump(+b.dataset.cx*1000);if(t===1000)frameLesson()}
for(const b of guess.querySelectorAll('button'))b.onclick=()=>{
 if(t!==1000||running)return
 answer=Number(b.dataset.guess)
 play.focus({preventScroll:true})
 go()
}
const thumb=scene.querySelector('.cx-source picture')
const big=scene.querySelector('.cx-source button[data-zoom]')
if(typeof document.getElementById('zoom')?.showModal==='function')thumb.onclick=()=>big.click()
function arrange(k){
 const interp=(a,b)=>a+(b-a)*k
 set(by('first'),'d','M'+interp(54,22)+' 46H'+interp(110,78)+'V78')
 set(by('second'),'d','M'+interp(36,105)+' '+interp(26,46)+'H'+interp(144,161)+'V78')
 set(by('nothing'),'opacity',clamp(1-k*2))
 set(by('answer'),'opacity',clamp(k*2-1))
}
function comparisonDone(){
 cancelAnimationFrame(animation);animation=0
 comparison=beside?1:0
 arrange(comparison)
 txt(by('pair-title'),beside?'Two marks side by side reduce to one mark.':'Nested marks simplify to a blank.')
 txt(by('pair-say'),beside?'Calling · Two marks side by side give one mark.':'Crossing · Two nested marks give a blank.')
}
by('arrange').onclick=()=>{
 cancelAnimationFrame(animation)
 const from=comparison
 beside=!beside
 txt(by('arrange'),beside?'Nest the marks again':'Move the marks side by side')
 if(media.matches){comparisonDone();return}
 const start=performance.now()
 function update(now){
  const f=clamp((now-start)/690),a=f*f*(3-2*f)
  comparison=from+((beside?1:0)-from)*a
  arrange(comparison)
  if(f<1)animation=requestAnimationFrame(update);else comparisonDone()
 }
 animation=requestAnimationFrame(update)
}
document.addEventListener('visibilitychange',()=>{if(document.hidden){halt();comparisonDone()}})
if('IntersectionObserver' in window)new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)halt()}).observe(by('slider').closest('figure'))
media.addEventListener('change',()=>{stop();comparisonDone();paint(true)})
paint(true)
scene.classList.add('cx-on')
})()


;

(() => {
'use strict'
const section=document.getElementById('re-entry')
if(!section)return
const el=id=>document.getElementById('re-'+id)
const media=matchMedia('(prefers-reduced-motion: reduce)')
const diagram=section.querySelector('.re-diagram')
const seedButtons=[...section.querySelectorAll('[data-re-seed]')]
const trace=el('trace'),action=el('action'),play=el('play'),demo=el('demo')
const paintDot=(dot,value)=>dot.setAttribute('fill',value?'#a7f4d6':'#0e1a2a')
const name=v=>v?'Marked':'Unmarked'
const lower=v=>name(v).toLowerCase()
const show=(node,on)=>node.setAttribute('visibility',on?'visible':'hidden')
const pace=()=>media.matches?0:part%2===0?1180:loop?1380:750
// Even positions are inputs, odd positions are completed readings.
let seed=true,loop=true,part=0,progress=0,playing=false,automatic=false
let frame=0,pending=0,previous=0,waiting=false
const at=n=>(loop&&n%2===1) ? !seed : seed
const cells=Array.from({length:6},(_,n)=>{
 const b=document.createElement('button')
 b.type='button'
 const num=document.createElement('span')
 num.textContent=n
 b.append(num,document.createElement('i'))
 b.onclick=()=>jump(n)
 trace.append(b)
 return b
})
function oneMarkMotion(el,media,show,paintDot){
const paths=[el('across'),el('back')]
const lengths=paths.map(p=>p.getTotalLength())
const point=el('traveller'),pulse=el('pulse'),carry=el('carry')
return function move(phase,v,progress,loop){
 const tween=progress>0&&progress<1&&!media.matches
 const traveling=tween&&(loop||!phase)
 show(point,traveling)
 pulse.setAttribute('opacity',0)
 if(tween&&phase&&!loop){
   pulse.setAttribute('cx',110)
   pulse.setAttribute('r',13+progress*24)
   pulse.setAttribute('opacity',Math.sin(progress*Math.PI)*.82)
 }
 if(!traveling)return
 const u=progress*progress*(3-2*progress)
 const p=paths[phase].getPointAtLength(lengths[phase]*u)
 point.setAttribute('transform','translate('+p.x+' '+p.y+')')
 paintDot(carry,(phase||p.x>=192) ? !v : v)
 el('halo').setAttribute('fill','url(#'+el(phase?'light':'glow').id+')')
 if(!phase&&p.x>=192&&p.x<250){
   const width=(p.x-192)/58
   pulse.setAttribute('cx',192)
   pulse.setAttribute('r',11+width*22)
   pulse.setAttribute('opacity',.9*(1-width))
 }
}
}

const animateLoop=oneMarkMotion(el,media,show,paintDot)
function move(){animateLoop(part%2,at(Math.floor(part/2)),progress,loop)}
function caption(){
 const n=Math.floor(part/2),v=at(n)
 if(n===5)return loop?['The pattern repeats.','The input flips at every step. Open the loop to compare the same six steps.']:['The same input every time.','Each read still gives '+lower(!seed)+'. Without feedback, the input stays '+lower(seed)+'.']
 if(part%2)return loop?[name(!v)+' comes out.','The solid arrow carries that result back unchanged. It will be the input at step '+(n+1)+'.']:[name(!v)+' comes out.','The return path is open. The input will stay '+lower(seed)+' at step '+(n+1)+'.']
 if(!loop)return ['Feedback is off.','Start each step with '+lower(seed)+'. The dashed arrow still reads the opposite value.']
 if(n===0)return ['Start '+lower(v)+'.','Follow the dashed arrow. What will the mark give back?']
 if(n===1)return ['The output is now the input.','Read the same mark again. Will the starting value come back?']
 if(n===2)return ['Two steps, one return.','You started '+lower(seed)+' and you’re '+lower(seed)+' again. Watch the next three steps.']
 return ['Step '+n+' starts '+lower(v)+'.','Each read flips the value. The return path hands it back unchanged.']
}
function controls(){
 const animate=playing&&automatic
 const stepLabel=part===10?(loop?'Open loop':'Close loop'):part%2?(loop?'Feed back':'Keep input'):'Read mark'
 action.textContent=animate?'One action':playing?'Pause':progress>0?'Resume':stepLabel
 play.lastElementChild.textContent=animate?'Pause':part===10?'Replay':'Play'
 play.querySelector('path').setAttribute('d',animate?'M3 2H7V16H3Z M11 2H15V16H11Z':'M4 2L16 9 4 16Z')
 action.title=animate?'Finish the current action and stop':action.textContent
 play.title=animate?'Pause this run':'Run through step 5'
 demo.dataset.playing=playing?'true':'false'
}
function render(){
 const n=Math.floor(part/2),v=at(n),read=part%2===1
 demo.dataset.part=part
 demo.dataset.feedback=loop?'on':'off'
 el('switch').setAttribute('aria-checked',String(loop))
 el('switch-label').textContent=loop?'on':'off'
 seedButtons.forEach(b=>b.setAttribute('aria-pressed',String(!!Number(b.dataset.reSeed)===seed)))
 el('input-name').textContent=name(v)
 paintDot(el('input'),v)
 const preview=n===5
 el('output-title').textContent=preview?'Next read':'Output'
 el('output-name').textContent=(read||preview)?name(!v):'?'
 paintDot(el('output'),!v)
 show(el('out'),read||preview)
 show(el('wait'),!read&&!preview)
 show(el('return-line'),loop)
 show(el('disconnected'),!loop)
 el('return-label').textContent=loop?'Feed back':'Loop open'
 el('read-line').setAttribute('opacity',read ? .55 : 1)
 el('return-line').setAttribute('opacity',read?1:.6)
 el('chart-title').textContent=loop?'A mark with feedback':'A mark with feedback disconnected'
 el('chart-desc').textContent='Step '+n+'. Input '+lower(v)+'. '+(preview?'The next read gives '+lower(!v)+'. ':read?'Output '+lower(!v)+'. ':'Read across the boundary to find the output. ')+(loop?'The output returns along the solid path.':'The input is held fixed.')
 el('count').textContent='Step '+n+' of 5'
 cells.forEach((b,i)=>{
   b.classList.toggle('re-future',i>n)
   b.lastElementChild.classList.toggle('re-ink',i<=n&&at(i))
   if(i===n)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')
   b.setAttribute('aria-label','Step '+i+(i<=n?', input '+lower(at(i)):', show input'))
 })
 const [headline,body]=caption()
 const lead=document.createElement('strong')
 lead.textContent=headline
 el('say').replaceChildren(lead,document.createTextNode(' '+body))
 move()
 controls()
}
function freeze(){
 cancelAnimationFrame(frame)
 clearTimeout(pending)
 playing=automatic=waiting=false
 frame=pending=0
 controls()
}
function jump(n){
 freeze()
 part=2*n;progress=0
 render()
}
function compare(){
 loop=!loop
 jump(Math.floor(part/2))
}
function frameDemo(){
 const box=demo.getBoundingClientRect(),chart=diagram.getBoundingClientRect()
 if(box.bottom<innerHeight-8||box.bottom-chart.top>innerHeight-20)return
 window.scrollBy({top:Math.ceil(box.bottom-innerHeight)+12,behavior:media.matches?'instant':'smooth'})
}
function arrive(){
 progress=0;part++
 if(!automatic||part>=10){freeze();render();return}
 waiting=true
 render()
 pending=setTimeout(advance,media.matches?1400:part%2?880:730)
}
function draw(now){
 if(!playing)return
 const duration=pace()
 progress=duration?Math.min(1,progress+Math.min(85,Math.max(0,now-previous))/duration):1
 previous=now
 if(progress>=1){arrive();return}
 move()
 frame=requestAnimationFrame(draw)
}
function advance(){
 if(!playing||part>=10)return
 waiting=false
 if(media.matches){arrive();return}
 previous=performance.now()
 frame=requestAnimationFrame(draw)
}
function launch(auto){
 frameDemo()
 if(part===10)jump(0)
 playing=true;automatic=auto
 controls()
 advance()
}
action.onclick=()=>{
 if(playing&&automatic){
  automatic=false
  controls()
  if(waiting){clearTimeout(pending);advance()}
 }else if(playing)freeze()
 else if(part===10)compare()
 else launch(false)
}
play.onclick=()=>{
 if(playing&&automatic){freeze();return}
 if(playing){automatic=true;controls();return}
 launch(true)
}
el('reset').onclick=()=>jump(0)
el('switch').onclick=compare
for(const b of seedButtons)b.onclick=()=>{
 const next=Boolean(Number(b.dataset.reSeed))
 if(next===seed)return
 seed=next
 jump(Math.floor(part/2))
}
const zoom=section.querySelector('.re-source [data-zoom]')
if(!zoom.hidden)section.querySelector('.re-source picture').onclick=()=>zoom.click()
document.getElementById('zoom').addEventListener('toggle',()=>{if(document.getElementById('zoom').open)freeze()})
document.addEventListener('visibilitychange',()=>{if(document.hidden)freeze()})
if('IntersectionObserver' in window)new IntersectionObserver(([s])=>{if(!s.isIntersecting&&playing)freeze()}).observe(diagram)
media.addEventListener('change',()=>{freeze();progress=0;render()})
render()
section.classList.add('re-on')
})()

;

(() => {
'use strict'
const scene=document.getElementById('ring')
if(!scene)return
function makeRingModel(){
 // State order inside the renderer is [0,1,2,3,4,5,6,7,a]. Side a is slot 8.
 const leads=[[8,7],[0,2],[0,3],[2,4],[8,6],[4,3],[1,7],[6,5]]
 const step=s=>[...leads.map(([i,j])=>Number(!(s[i]||s[j]))),s[8]]
 const held=s=>step(s).every((x,i)=>s[i]===x)
 const names={'11':'A','01':'B','00':'C','10':'D'}
 function run(mode){
   const frames=[]
   function push(s,knock,phase){
     const prev=frames.length?frames[frames.length-1].s:s
     const changed=s.map((x,i)=>x===prev[i]?-1:i).filter(i=>i>=0)
     const state=held(s)?names[String(s[3])+s[7]]:''
     frames.push({s,knock,phase,changed,state})
   }
   let s=(mode===0?'010100011':mode===1?'001010010':'000000000').split('').map(Number)
   push(s,0,0)
   if(mode===0){
     for(let knock=1;knock<=4;knock++){
       s=[...s.slice(0,8),1-s[8]]
       push(s,knock,0)
       for(let phase=1;phase<=4;phase++){s=step(s);push(s,knock,phase)}
     }
   }else for(let n=1;n<=8;n++){s=step(s);push(s,0,n)}
   return frames
 }
 return {leads,step,held,run}
}

const {leads,run}=makeRingModel()
const get=id=>document.getElementById('rg-'+id)
const media=matchMedia('(prefers-reduced-motion: reduce)')
const demo=get('demo'),slider=get('slider'),play=get('play')
const modes=[...demo.querySelectorAll('[data-rg-mode]')]
const namespace='http://www.w3.org/2000/svg'
const set=(node,a,v)=>node.setAttribute(a,String(v))
function draw(parent,tag,attrs={},label){
 const node=document.createElementNS(namespace,tag)
 for(const [a,v] of Object.entries(attrs))set(node,a,v)
 if(label!==undefined)node.textContent=label
 parent.append(node)
 return node
}
const on=(node,yes)=>set(node,'visibility',yes?'visible':'hidden')
const mint='#a7f4d6',sky='#8fceff',gold='#f5cf89',ink='#0d1c2e'
const colors=i=>i===8?gold:i===7?sky:mint
const label=i=>i===8?'a':String(i)
const level=v=>v?'marked':'unmarked'
const range=n=>Array.from({length:n},(_,i)=>i)
// Numbered outputs feed the small input dots. A dashed crossing reads the whole mark.
// Every incoming dot samples the same state. Only the caller can commit a new state.
function makeCircuit({svg,container,vertices,moving,leads,tone,flip,prefix,ink}){
 const pair=!!flip
 const ns='http://www.w3.org/2000/svg',gold='#f6d08d',blue='#91d3ff'
 const set=(o,k,v)=>{if(o.getAttribute(k)!==String(v))o.setAttribute(k,v)}
 const visible=(o,b)=>set(o,'visibility',b?'visible':'hidden')
 const add=(host,name,attrs={},text)=>{
   const a=document.createElementNS(ns,name)
   for(const [k,v] of Object.entries(attrs))set(a,k,v)
   if(text!==undefined)a.textContent=text
   host.append(a)
   return a
 }
 const g=(h,a)=>add(h,'g',a)
 const line=(h,a)=>add(h,'path',{fill:'none','stroke-linecap':'round','stroke-linejoin':'round',...a})
 const disk=(h,a)=>add(h,'circle',a)
 const pt=(x,y)=>x+' '+y, place=(o,x,y)=>set(o,'transform','translate('+pt(x,y)+')')
 const label=i=>i===8?'a':String(i),primary=i=>i===2||i===3
 const low=(x,a,b)=>Math.max(a,Math.min(b,x))
 const mix=(x,y,t)=>x+(y-x)*t
 const all=Array.from({length:9},(_,i)=>i)
 const ring=all.map(i=>{
   const t=i*Math.PI/4,u=Math.sin(t),v=-Math.cos(t)
   return i===8?{x:210,y:210,r:18,u:0,v:0,cx:210,cy:210,b:0}
      :{x:210+179*u,y:210+179*v,r:18.5,u,v,cx:210+108*u,cy:210+108*v,b:25}
 })
 const angle=(i,j)=>ring[i].u*ring[j].v-ring[i].v*ring[j].u
 const layout=(i,m)=>{
   if(m===3)return ring[i]
   if(primary(i)){
     const u=i===2?-1:1
     return {x:210+175*u,y:210,r:26,u,v:0,cx:210+81*u,cy:210,b:40}
   }
   if(i===0||i===4){
     const k=i===0?-1:1
     return {...ring[i],x:210+81*k,y:210+84*k,r:20}
   }
   return ring[i]
 }
 const active=(i,m)=>m===3||primary(i)||(m===2&&(i===0||i===4))
 const receives=(i,m)=>m===3&&i!==8||primary(i)
 const inputOn=(i,j,m)=>receives(i,m)&&(m!==1||primary(j))
 const border=g(container,{'pointer-events':'none'})
 const rails=g(container,{'pointer-events':'none'})
 const inside=g(container,{'pointer-events':'none'})
 const readLayer=g(container,{'pointer-events':'none'})
 set(moving,'pointer-events','none')
 const nodes=all.map(i=>{
   const a=g(vertices,{id:prefix+'-node-'+label(i),'data-index':i})
   const halo=disk(a,{fill:'none',stroke:gold,'stroke-width':2,'stroke-dasharray':'3 5','stroke-linecap':'round'})
   const isButton=pair&&primary(i)
   if(isButton){
     const toggle=()=>flip(i)
     set(a,'role','button')
     a.addEventListener('click',toggle)
     a.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(!e.repeat)toggle()}})
   }
   const hit=disk(a,{fill:'transparent'})
   const focus=disk(a,{class:'pr-focus',stroke:'#fff','stroke-width':2,fill:'none',opacity:0})
   const rim=disk(a,{stroke:tone(i),'stroke-width':1.6,fill:'none',opacity:!pair&&(i===3||i===7)?1:0})
   const dot=disk(a,{stroke:tone(i),'stroke-width':2.6})
   const text=add(a,'text',{'text-anchor':'middle',class:i===8?(pair?'pr-side':'rg-a'):'','pointer-events':'none'},label(i))
   return {a,halo,hit,focus,rim,dot,text,i,isButton}
 })
 const bead=(parent,type,attrs)=>{
   const a=g(parent,{...attrs,'data-kind':type,visibility:'hidden'})
   disk(a,{r:10,fill:'#0c1a29'})
   const dot=disk(a,{r:6.5,'stroke-width':2.6})
   return {a,dot}
 }
 const gates=leads.map((srcs,i)=>{
   const shell=disk(border,{fill:'#1a3953',stroke:blue,'stroke-width':2,'data-boundary':i})
   const read=line(inside,{stroke:blue,'stroke-width':2.1,'stroke-dasharray':'4 5'})
   const tip=line(inside,{stroke:blue,'stroke-width':2.1})
   const marker=bead(readLayer,'read',{'data-target':i})
   const inputs=srcs.map((src,j)=>{
     const wire=g(rails,{'data-source':src,'data-target':i,stroke:gold})
     const path=line(wire,{})
     const arrow=line(wire,{})
     const pin=disk(inside,{stroke:tone(src),'stroke-width':2.4,'data-source':src,'data-target':i})
     const pulse=bead(moving,'feed',{'data-source':src,'data-target':i})
     return {src,j,wire,path,arrow,pin,pulse}
   })
   return {i,srcs,shell,read,tip,inputs,marker}
 })
 function signedSide(i,j,src){
   const a=angle(i,src),b=angle(i,leads[i][1-j])
   return a===b?(j?1:-1):a>b?1:-1
 }
 function point(i,j,src,m){
   const p=layout(i,m)
   const sign=m===3?signedSide(i,j,src):primary(src)?-1:1
   const spread=m===3?10:m===2?15:0
   return {x:p.cx-p.v*sign*spread,y:p.cy+p.u*sign*spread}
 }
 function endTip(obj,x,y,ux,uy,k){
   set(obj,'d','M'+pt(x-ux*k+uy*k*.67,y-uy*k-ux*k*.67)+' L'+pt(x,y)+' '+pt(x-ux*k-uy*k*.67,y-uy*k+ux*k*.67))
 }
 function pathOf(i,j,src,m){
   const q=layout(src,m),p=point(i,j,src,m)
   if(m!==3){
     if(primary(src)){
       const sign=src===2?-1:1
       return [q.x,q.y+sign*30,q.x,q.y+sign*155,p.x,p.y+sign*136,p.x,p.y+sign*15]
     }
     const sign=src===0?-1:1
     return [q.x,q.y-sign*24,q.x,q.y-sign*34,p.x,p.y+sign*30,p.x,p.y+sign*15]
   }
   // Bend each lead around the source boundary and into the correct receiving dot.
   const target=ring[i],side=signedSide(i,j,src)
   if(src===8){
     const dx=p.x-210,dy=p.y-210,L=Math.hypot(dx,dy)
     return [210+dx*22/L,210+dy*22/L,210+dx*.48,210+dy*.48,210+dx*.76,210+dy*.76,p.x-dx*11/L,p.y-dy*11/L]
   }
   const side0=angle(src,i)<0?-1:1
   const adjacent=Math.abs(i-src)===1||Math.abs(i-src)===7
   const long=Math.min(Math.abs(i-src),8-Math.abs(i-src))===3
   const k=adjacent?63:long?80:70
   const tx=-target.v*side,ty=target.u*side
   const ax=-q.v*side0,ay=q.u*side0
   const lateral=adjacent?21:12,inward=adjacent?6:19,depth=adjacent?16:long?58:73
   const x0=q.x+ax*lateral-q.u*inward,y0=q.y+ay*lateral-q.v*inward
   const x1=q.x+ax*k-q.u*depth,y1=q.y+ay*k-q.v*depth
   const turn=adjacent?26:long?-72:-112
   const dx=tx*44+turn*target.u,dy=ty*44+turn*target.v,L=Math.hypot(dx,dy)
   return [x0,y0,x1,y1,p.x+dx,p.y+dy,p.x+11*dx/L,p.y+11*dy/L]
 }
 let scene=3
 function geometry(prev,next,t){
   scene=next
   const f=t*t*(3-2*t)
   const between=(x,y)=>mix(x,y,f)
   const wide=between(+(prev===3),+(next===3))
   const h=324+96*wide
   set(svg,'viewBox','0 '+(210-h/2)+' 420 '+h)
   const fade=(el,opacity)=>{
     set(el,'opacity',opacity)
     visible(el,opacity>.001)
   }
   for(const n of nodes){
     const {i,a}=n
     const before=layout(i,prev),after=layout(i,next)
     const r=between(before.r,after.r)
     place(a,between(before.x,after.x),between(before.y,after.y))
     fade(a,between(+active(i,prev),+active(i,next)))
     set(n.hit,'r',r+4);set(n.dot,'r',r);set(n.rim,'r',r+3.7)
     set(n.focus,'r',r+4);set(n.halo,'r',r+7)
     const size=i===8?25:r*.35+15.5
     n.text.style.fontSize=size+'px'
     set(n.text,'y',size*.35)
   }
   for(const g of gates){
     const {shell,read,tip,i}=g
     const before=layout(i,prev),after=layout(i,next)
     const x=between(before.cx,after.cx),y=between(before.cy,after.cy),b=between(before.b,after.b)
     const dx=between(before.x,after.x)-x,dy=between(before.y,after.y)-y
     const len=Math.hypot(dx,dy)||1,u=dx/len,v=dy/len
     const last=len-between(before.r,after.r)-5
     const alpha=between(+receives(i,prev),+receives(i,next))
     const r=between(prev===3?6.4:9.4,next===3?6.4:9.4)
     g.active=alpha>.99
     for(const a of [shell,read,tip])fade(a,alpha)
     set(shell,'cx',x);set(shell,'cy',y);set(shell,'r',b)
     const gap=between(prev===1?14:4,next===1?14:4)
     set(read,'d','M'+pt(x+u*gap,y+v*gap)+'L'+pt(x+u*last,y+v*last))
     endTip(tip,x+u*last,y+v*last,u,v,6)
     Object.assign(g,{x,y,b,u,v,gap,last,scale:r/8})
     for(const a of g.inputs){
       const {src,j,pin,path,wire,arrow}=a
       const alpha=between(+inputOn(i,src,prev),+inputOn(i,src,next))
       a.active=alpha>.99
       fade(pin,alpha);fade(wire,alpha)
       if(alpha<.001)continue
       const old=point(i,j,src,prev),end=point(i,j,src,next)
       set(pin,'cx',between(old.x,end.x));set(pin,'cy',between(old.y,end.y));set(pin,'r',r)
       const left=pathOf(i,j,src,prev),right=pathOf(i,j,src,next)
       const [x0,y0,x1,y1,x2,y2,x3,y3]=left.map((e,k)=>between(e,right[k]))
       set(path,'d','M'+pt(x0,y0)+'C'+pt(x1,y1)+' '+pt(x2,y2)+' '+pt(x3,y3))
       const L=Math.hypot(x3-x2,y3-y2)||1
       endTip(arrow,x3,y3,(x3-x2)/L,(y3-y2)/L,7-2*wide)
       if(t===1)a.length=path.getTotalLength()
     }
   }
 }
 function paint(s,manual=false){
   for(const n of nodes){
     const {i,a}=n
     set(n.dot,'fill',s[i]?tone(i):ink)
     set(n.text,'fill',s[i]?ink:tone(i))
     set(a,'data-value',s[i])
     if(n.isButton){
       set(a,'tabindex',manual?0:-1)
       set(a,'aria-pressed',!!s[i])
       set(a,'aria-label','Flip mark '+i+', currently '+(s[i]?'marked':'unmarked'))
     }
     if(pair)visible(n.halo,primary(i)&&manual)
   }
   for(const g of gates)for(const a of g.inputs){
     set(a.pin,'data-value',s[a.src])
     set(a.pin,'fill',s[a.src]?tone(a.src):ink)
     set(a.pulse.dot,'fill',s[a.src]?tone(a.src):ink)
     set(a.pulse.dot,'stroke',tone(a.src))
   }
 }
 const unit=x=>low(x,0,1)
 function motion(s,q,changed=[],previous=[],knock=false){
   const feed=knock?0:unit((q-.08)/.40)
   const read=knock?0:unit((q-.54)/.46)
   const moving=feed>0&&feed<1,reading=read>0&&read<1
   const focus=q>.06?changed:previous
   const stage=knock&&q>0?'side':q>0?(read>0?'read':'feed'):'ready'
   set(svg,'data-phase',stage)
   if(!pair)for(const n of nodes)visible(n.halo,previous.includes(n.i)&&q<.08)
   for(const g of gates){
     const {i,shell,marker,inputs}=g
     const featured=pair?primary(i):!focus.length||focus.includes(i)
     const live=scene!==3||featured
     const alpha=live?1:.54
     const bright=live&&reading
     set(shell,'stroke',bright?'#e4f8ff':blue)
     set(shell,'stroke-width',bright?3:1.9)
     for(const a of inputs){
       const on=a.active&&moving
       visible(a.pulse.a,on)
       if(!a.active)continue
       const highlight=live||(!pair&&a.src===8&&focus[0]===8)
       set(a.wire,'opacity',highlight?(moving?1:.8):.33)
       set(a.wire,'stroke-width',highlight?2.4:1.45)
       if(!on)continue
       const t=feed*feed*(3-2*feed)
       const at=a.path.getPointAtLength(a.length*t)
       set(a.pulse.a,'opacity',highlight?1:.48)
       set(a.pulse.a,'transform','translate('+pt(at.x,at.y)+') scale('+g.scale+')')
     }
     visible(marker.a,g.active&&reading)
     if(!g.active||!reading)continue
     // Combine the inputs inside the circle. Complement the combined reading once.
     const combined=+inputs.some(a=>a.active&&s[a.src])
     const distance=mix(g.gap,g.last,read*read*(3-2*read))
     const crossed=distance>=g.b
     const bit=crossed?1-combined:combined
     set(marker.a,'data-crossed',crossed)
     set(marker.a,'data-value',bit)
     set(marker.a,'transform','translate('+pt(g.x+g.u*distance,g.y+g.v*distance)+') scale('+g.scale+')')
     set(marker.dot,'stroke',crossed?tone(i):blue)
     set(marker.dot,'fill',bit?(crossed?tone(i):blue):ink)
     set(marker.a,'opacity',alpha)
   }
 }
 return {geometry,paint,motion}
}

const net=makeCircuit({svg:get('network'),container:get('wires'),vertices:get('nodes'),moving:get('motion'),leads,tone:colors,prefix:'rg',ink})
net.geometry(3,3,1)
let mode=0,frames=run(mode),k=0,progress=0,playing=false,request=0,last=0,rate=1
const end=()=>frames.length-1
const series=[8,3,7],left=43,right=444
const X=i=>left+(right-left)*i/end()
const Y=(row,bit)=>17+52*row+(bit?0:29)
let traces=[],cursor
function grid(){
 const bg=get('grid'),front=get('head')
 for(const node of [bg,front,get('traces')])node.replaceChildren()
 for(let i=0;i<=end();i++){
  const major=i%(mode?2:5)===0
  draw(bg,'path',{d:'M'+X(i)+' 5V149',stroke:major?'#476078':'#273c52','stroke-width':major?1.2:.75})
  if(major)draw(bg,'text',{x:X(i),y:174},mode?i:i/5)
 }
 cursor=draw(front,'path',{stroke:'#b7d5ec','stroke-width':1.2,opacity:.82})
 traces=series.map((index,row)=>{
   const tone=colors(index)
   for(const bit of [0,1])draw(bg,'path',{d:'M'+left+' '+Y(row,bit)+'H'+right,stroke:'#344c62','stroke-dasharray':'2.5 4'})
   draw(bg,'text',{x:16,y:Y(row,1)+20,style:'fill:'+tone,class:index===8?'rg-italic':'rg-series'},label(index))
   const line=draw(get('traces'),'path',{fill:'none',stroke:tone,'stroke-width':3.2,'stroke-linejoin':'round','stroke-linecap':'round','data-signal':index})
   const dot=draw(front,'circle',{r:5.7,stroke:tone,'stroke-width':2.6})
   return {line,dot,index,row,tone}
 })
 get('axis').textContent=mode?'Ring steps':'Completed knocks'
}
function plot(p){
 const x=X(k+p)
 set(cursor,'d','M'+x+' 5V149')
 for(const t of traces){
  const {index,row}=t
  const bit=frames[k].s[index],y=Y(row,bit)
  let d='M'+X(0)+' '+Y(row,frames[0].s[index])
  for(let i=1;i<=k;i++){
    d+='H'+X(i)
    if(frames[i].s[index]!==frames[i-1].s[index])d+='V'+Y(row,frames[i].s[index])
  }
  set(t.line,'d',d+'H'+x)
  set(t.dot,'cx',x);set(t.dot,'cy',y);set(t.dot,'fill',bit?t.tone:ink)
 }
}
function describe(f){
 const {phase,knock,s,changed,state}=f
 if(mode===1){
   if(!k)return ['Start in B.','Keep a unmarked. All eight marks already agree with their inputs. Will another update change anything?']
   return ['Still B.','All eight marks read again. Nothing changes. Try Free oscillation with the same side input.']
 }
 if(mode===2){
   if(!k)return ['Start with every mark empty.','As in Held state, a stays unmarked. This time every mark sees two empty inputs.']
   if(k===end())return ['Four repeats.','Every mark flips together. Outputs 3 and 7 rise and fall together while a stays unmarked.']
   return s[0]?['All eight fill.','Every input was unmarked. Now each mark reads at least one filled input, so all eight will empty.']:['All eight empty.','The starting pattern is back. Leave a unmarked and the same two steps repeat.']
 }
 if(!k)return ['Start in A.','A knock flips the side input a and holds it for four steps. Watch outputs 3 and 7.']
 if(!phase)return ['Side a is now '+level(s[8])+'.','The eight marks have yet to update. Only 0 and 4 read the side directly.']
 const dest=changed[0]
 const title='Mark '+dest+(s[dest]?' fills.':' empties.')
 if(phase===4){
  if(knock===4)return ['Back to A.','Mark 7 fills. Four knocks and sixteen ring steps restore all eight marks and the side input.']
  return [title,'The ring has settled in '+state+'. Another update with this side input would leave it unchanged.']
 }
 if(knock===1&&phase===2)return [title,'The outputs already look like B. Watch marks 2 and 1. The ring still needs two steps.']
 if(knock===1&&phase===3)return [title,'The outputs stay put. Mark 1 now reads a filled mark 2, so it will empty next.']
 if(dest===3||dest===7)return [title,'One output has flipped. The other stays put. One more step brings the ring to rest.']
 const [i,j]=leads[dest]
 const src=[i,j].find(x=>frames[k-1].s[x])
 return [title,src===undefined?'Both inputs, '+label(i)+' and '+label(j)+', were unmarked. This is the only mark that changes.':(src===8?'Side a':'Mark '+src)+' was marked. One marked input is enough to leave mark '+dest+' unmarked.']
}
const inspect=range(4).map(i=>{
 const b=document.createElement('button')
 b.type='button'
 b.textContent='Step '+(i+1)+' · Mark '+frames[i+2].changed[0]
 b.onclick=()=>{choose(0,i+2);focusStage(true)}
 get('first').append(b)
 return b
})
function controls(){
 const text=playing?'Pause':k===end()?'Replay':progress?'Resume':'Play'
 play.lastElementChild.textContent=text
 set(play.querySelector('path'),'d',playing?'M3 2H7V16H3Z M11 2H15V16H11Z':'M4 2L16 9 4 16Z')
 set(get('prev'),'aria-disabled',k===0)
 set(get('next'),'aria-disabled',k===end())
 set(get('slow'),'aria-pressed',rate===.5)
 demo.dataset.running=String(playing)
}
function motion(){
 const f=frames[k],next=frames[k+1]
 const p=media.matches?0:progress
 net.motion(f.s,p,next?.changed||[],f.changed,next?.phase===0)
 plot(p)
 slider.style.setProperty('--at',100*(k+p)/end()+'%')
}
function render(){
 const f=frames[k],{s,state,knock,phase}=f
 demo.dataset.frame=k;demo.dataset.mode=mode
 demo.dataset.pattern=s.join('')
 modes.forEach((b,i)=>set(b,'aria-pressed',i===mode))
 inspect.forEach((b,i)=>set(b,'aria-pressed',mode===0&&k===i+2))
 net.paint(s)
 const status=state?'Settled · '+state:mode===2?'Alternating':'Changing'
 const phaseText=mode?'Step '+k+' of 8':!k?'Start':('Knock '+knock+' · '+(phase?'Step '+phase+'/4':'Flip a'))
 get('phase').textContent=phaseText
 get('state').textContent=status; get('state').dataset.held=String(!!state)
 const [heading,rest]=describe(f)
 const strong=document.createElement('strong')
 strong.textContent=heading
 get('say').replaceChildren(strong,document.createTextNode(' '+rest))
 const readout=series.map(i=>(i===8?'Side a':'Output '+i)+' '+level(s[i])).join(', ')
 get('desc').textContent=phaseText+'. '+status+'. Side a '+level(s[8])+'. Marked positions '+(s.slice(0,8).map((v,i)=>v?String(i):'').filter(Boolean).join(', ')||'none')+'.'
 get('wave-desc').textContent=readout+'. High is marked. Low is unmarked.'
 slider.max=end();slider.value=k
 set(slider,'aria-valuetext',phaseText+'. '+status+'. '+readout)
 controls();motion()
}
function pause(){
 cancelAnimationFrame(request);request=0;playing=false;controls()
}
function jump(i){
 pause()
 progress=0;k=Math.max(0,Math.min(end(),i))
 render()
}
function choose(i,n=0){
 mode=i
 frames=run(mode)
 grid()
 jump(n)
}
function focusStage(force=false){
 const box=demo.getBoundingClientRect(),top=get('network').getBoundingClientRect().top
 if(!force&&box.top>=0&&box.bottom<=innerHeight)return
 const offset=box.height<=innerHeight-12?box.top-(innerHeight-box.height)/2:Math.min(top-6,box.bottom-innerHeight+5)
 window.scrollBy({top:offset,behavior:media.matches?'instant':'smooth'})
}
function tick(now){
 if(!playing)return
 const ms=frames[k+1].phase===0?1550:1840
 progress+=Math.min(100,Math.max(0,now-last))*rate/ms
 last=now
 if(progress>=1){
   k++;progress=0
   if(k===end())pause()
   render()
 }else if(!media.matches)motion()
 if(playing)request=requestAnimationFrame(tick)
}
play.onclick=()=>{
 if(playing){pause();return}
 if(k===end())jump(0)
 focusStage()
 playing=true;last=performance.now()
 controls()
 request=requestAnimationFrame(tick)
}
get('prev').onclick=()=>jump(k-1)
get('next').onclick=()=>jump(k+1)
get('slow').onclick=()=>{rate=rate===1 ? .5 : 1;controls()}
get('reset').onclick=()=>jump(0)
slider.onpointerdown=pause
slider.oninput=()=>jump(Number(slider.value))
modes.forEach((b,i)=>b.onclick=()=>{if(mode!==i)choose(i)})
const zoom=scene.querySelector('.rg-source button')
if(!zoom.hidden)scene.querySelector('.rg-source picture').onclick=()=>zoom.click()
document.getElementById('zoom').addEventListener('toggle',()=>{if(document.getElementById('zoom').open)pause()})
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()})
media.addEventListener('change',()=>{pause();progress=0;render()})
if('IntersectionObserver' in window)new IntersectionObserver(([e])=>{if(!e.isIntersecting&&playing)pause()}).observe(demo.querySelector('.rg-stage'))
choose(0)
scene.classList.add('rg-on')
})()

;

(() => {
'use strict'
const section=document.getElementById('turn')
if(!section)return
function makeRingModel(){
 // State order inside the renderer is [0,1,2,3,4,5,6,7,a]. Side a is slot 8.
 const leads=[[8,7],[0,2],[0,3],[2,4],[8,6],[4,3],[1,7],[6,5]]
 const step=s=>[...leads.map(([i,j])=>Number(!(s[i]||s[j]))),s[8]]
 const held=s=>step(s).every((x,i)=>s[i]===x)
 const names={'11':'A','01':'B','00':'C','10':'D'}
 function run(mode){
   const frames=[]
   function push(s,knock,phase){
     const prev=frames.length?frames[frames.length-1].s:s
     const changed=s.map((x,i)=>x===prev[i]?-1:i).filter(i=>i>=0)
     const state=held(s)?names[String(s[3])+s[7]]:''
     frames.push({s,knock,phase,changed,state})
   }
   let s=(mode===0?'010100011':mode===1?'001010010':'000000000').split('').map(Number)
   push(s,0,0)
   if(mode===0){
     for(let knock=1;knock<=4;knock++){
       s=[...s.slice(0,8),1-s[8]]
       push(s,knock,0)
       for(let phase=1;phase<=4;phase++){s=step(s);push(s,knock,phase)}
     }
   }else for(let n=1;n<=8;n++){s=step(s);push(s,0,n)}
   return frames
 }
 return {leads,step,held,run}
}

function quarterTrace(start){
 // Re-index the same periodic run so that any settled state can be the origin.
 const ring=makeRingModel().run(0)
 return Array.from({length:21},(_,k)=>{
   const f=ring[(5*start+k)%20]
   const u=2*f.s[3]-1,v=2*f.s[7]-1
   const vertex=u>0?(v>0?0:3):(v>0?1:2)
   return {s:f.s,u,v,vertex,settled:f.state,phase:k%5,steps:k-Math.ceil(k/5),knock:Math.ceil(k/5),completed:Math.floor(k/5)}
 })
}

const by=id=>document.getElementById('tr-'+id)
const demo=by('demo'),slider=by('slider'),play=by('play'),knock=by('knock')
const origins=[...demo.querySelectorAll('[data-tr-start]')]
const media=matchMedia('(prefers-reduced-motion: reduce)')
const mint='#a7f4d6',sky='#90d0ff',gold='#f6d194',ink='#0e1b2c'
const names='ABCD',sign=v=>v===1?'+1':'−1'
const number=(u,v)=>(u===1?'1':'−1')+(v===1?' + i':' − i')
const text=(el,value)=>{if(el.textContent!==String(value))el.textContent=value}
const set=(el,key,value)=>{if(el.getAttribute(key)!==String(value))el.setAttribute(key,value)}
const range=n=>Array.from({length:n},(_,i)=>i)
function draw(p,tag,attrs,value){
 const node=document.createElementNS('http://www.w3.org/2000/svg',tag)
 for(const [key,v] of Object.entries(attrs))set(node,key,v)
 if(value!==undefined)text(node,value)
 p.append(node);return node
}
let start=0,frames=quarterTrace(0),k=0,running=false,goal=20
let p=0,prev=0,request=0,rate=1
const pos=f=>[220+96*f.u,174-96*f.v]
const translate=(el,x,y)=>set(el,'transform','translate('+x+' '+y+')')
const corners=range(4).map(i=>frames[i*5])
const vertices=corners.map((f,i)=>{
 const [x,y]=pos(f)
 const g=draw(by('vertices'),'g',{'data-corner':names[i]})
 const dot=draw(g,'circle',{cx:x,cy:y,r:5.4,stroke:'#88a6c0','stroke-width':1.8,fill:ink})
 draw(g,'text',{x:x+f.u*47,y:y-6,'text-anchor':'middle',class:'tr-pointname'},names[i])
 draw(g,'text',{x:x+f.u*47,y:y+17,'text-anchor':'middle',class:'tr-pointz'},number(f.u,f.v))
 return {dot,g}
})
const links=corners.map((v,i)=>{
 const [x,y]=pos(v),[xx,yy]=pos(corners[(i+1)%4]),r=96*Math.SQRT2
 const g=draw(by('arcs'),'g',{fill:'none',stroke:gold,'stroke-linecap':'round','stroke-linejoin':'round',visibility:'hidden','data-from':names[i]})
 const arc=draw(g,'path',{d:'M'+x+' '+y+' A'+r+' '+r+' 0 0 0 '+xx+' '+yy,'stroke-width':2.7,pathLength:1,'stroke-dasharray':'1 1'})
 const theta=(45+90*(i+.58))*Math.PI/180
 const arrow=draw(g,'path',{d:'M-6 -5L2 0 -6 5','stroke-width':2.8,transform:'translate('+(220+r*Math.cos(theta))+' '+(174-r*Math.sin(theta))+') rotate('+(-90-theta*180/Math.PI)+')'})
 return {g,arc,arrow}
})
function plane(){
 const f=frames[k],q=f.completed,held=frames[q*5]
 const [x,y]=pos(f),[a,b]=pos(held)
 translate(by('live'),x,y);translate(by('last'),a,b)
 set(by('hand'),'d','M220 174L'+a+' '+b)
 set(by('vertical'),'d','M'+x+' 174V'+y)
 set(by('horizontal'),'d','M220 '+y+'H'+x)
 for(let i=0;i<4;i++){
   const j=(start+i)%4,v=vertices[j]
   set(v.g,'fill',held.vertex===j?gold:f.vertex===j?'#f4ffff':'#aec6d9')
   set(v.dot,'fill',i<=q?gold:ink)
   set(v.dot,'stroke',i<=q?gold:'#7896af')
   set(links[j].g,'visibility',i<q?'visible':'hidden')
   set(links[j].g,'opacity',i===q-1?1:.67)
   set(links[j].arc,'stroke-dashoffset',0)
   set(links[j].arrow,'visibility',i<q?'visible':'hidden')
 }
 text(by('plane-desc'),'Live outputs at '+names[f.vertex]+', '+number(f.u,f.v)+'. Last settled pair at '+held.settled+', '+number(held.u,held.v)+'. Completed quarter turns '+q+'.')
}
// Each block has a side flip followed by four simultaneous ring updates.
const X=i=>53+392*i/20, Y=(j,b)=>13+49*j+(b?0:26)
const bg=by('grid')
for(let i=0;i<=20;i++){
 draw(bg,'path',{d:'M'+X(i)+' 2V144',stroke:i%5?'#263d52':'#476078','stroke-width':i%5 ? .8 : 1.2})
 if(i%5===0)draw(bg,'text',{x:X(i),y:164},i/5)
}
const cursor=draw(by('dots'),'path',{stroke:'#b7d5ec','stroke-width':1.3,opacity:.9})
const tracks=[8,3,7].map((idx,j)=>{
 const color=[gold,mint,sky][j]
 for(const bit of [0,1])draw(bg,'path',{d:'M53 '+Y(j,bit)+'H445',stroke:'#344c62','stroke-dasharray':'2.5 4'})
 draw(bg,'text',{x:21,y:Y(j,1)+19,style:'fill:'+color,class:j===0?'tr-side':'tr-channel'},['a','3','7'][j])
 const line=draw(by('paths'),'path',{stroke:color,fill:'none','stroke-width':3.1,'stroke-linecap':'round','stroke-linejoin':'round','data-output':idx})
 const dot=draw(by('dots'),'circle',{r:5.6,stroke:color,'stroke-width':2.5})
 return {idx,j,color,line,dot}
})
function updateLines(){
 for(const track of tracks){
  const {idx,j,dot,color}=track
  let d='M53 '+Y(j,frames[0].s[idx])
  for(let n=1;n<=k;n++){
    d+='H'+X(n)
    if(frames[n].s[idx]!==frames[n-1].s[idx])d+='V'+Y(j,frames[n].s[idx])
  }
  track.d=d
  const bit=frames[k].s[idx]
  set(dot,'cy',Y(j,bit));set(dot,'fill',bit?color:ink)
 }
}
function trace(t){
 const x=X(k+t)
 set(cursor,'d','M'+x+' 2V144')
 for(const tr of tracks){set(tr.dot,'cx',x);set(tr.line,'d',tr.d+'H'+x)}
 slider.style.setProperty('--at',(k+t)*5+'%')
}
const keys=['z','iz','−z','−iz','z']
const stops=range(5).map(i=>{
 const b=document.createElement('button')
 const name=document.createElement('b'),val=document.createElement('em')
 b.type='button';val.textContent=keys[i];b.append(name,val)
 b.onclick=()=>jump(i*5)
 by('stops').append(b)
 return b
})
function caption(){
 const f=frames[k],last=frames[f.completed*5],initial=frames[0]
 const next=frames[f.knock*5]
 if(!k)return ['Start at '+f.settled+'.','The diamond and gold point coincide. Play one knock to see where the pair goes.']
 if(f.settled){
  if(f.completed===1)return ['One knock multiplies by i.','The ring settles at '+f.settled+'. The gold arc shows a quarter turn counterclockwise.']
  if(f.completed===2)return ['Two knocks give −z.','Both signs have reversed. You’re across the origin from '+initial.settled+'.']
  if(f.completed===3)return ['Three knocks give −iz.','You’re a quarter turn away from the start. Which output has to flip to get back?']
  return ['Four knocks give z again.','The pair is back at '+initial.settled+', '+number(f.u,f.v)+'. Multiplying by i four times brings you home.']
 }
 if(f.phase===1)return ['The side input flips.','Hold a '+(f.s[8]?'marked':'unmarked')+' for four steps. Watch the two output signals below it.']
 if(f.vertex!==last.vertex){
  const which=last.u!==f.u?'3':'7'
  const step=f.phase-1
  return ['Mark '+which+' has flipped.','The diamond is at '+next.settled+'. The ring needs '+(step===2?'two more steps':'one more step')+' to settle.']
 }
 if(f.phase===4)return ['One step left.','On the last update, mark 7 and the settled reading will change together.']
 return ['The ring is updating.','Mark '+(next.u!==last.u?'3 controls the horizontal position.':'7 controls the vertical position.')+' The outputs still match '+last.settled+'.']
}
let sweep=null
function finishSweep(){
 if(sweep){
   cancelAnimationFrame(sweep.request)
   set(by('sector'),'opacity',0)
   set(sweep.link.arc,'stroke-dashoffset',0);set(sweep.link.arrow,'visibility','visible')
   sweep=null
 }
}
function reveal(){
 if(!k||k%5||media.matches)return
 const fromIndex=(start+k/5-1)%4
 const link=links[fromIndex]
 const [x0,y0]=pos(corners[fromIndex]),r=96*Math.SQRT2
 const from=performance.now()
 sweep={link,request:0}
 const animate=now=>{
   if(!sweep)return
   const u=Math.min(1,Math.max(0,(now-from)*rate/630))
   const eased=u*u*(3-2*u)
   const angle=(45+90*(fromIndex+eased))*Math.PI/180
   const x=220+r*Math.cos(angle),y=174-r*Math.sin(angle)
   set(by('sector'),'d','M220 174L'+x0+' '+y0+'A'+r+' '+r+' 0 0 0 '+x+' '+y+'Z')
   set(by('sector'),'opacity',.16*Math.sin(Math.PI*u))
   set(link.arc,'stroke-dashoffset',1-eased)
   set(link.arrow,'visibility',eased>.58?'visible':'hidden')
   if(u>=1)finishSweep()
   else sweep.request=requestAnimationFrame(animate)
 }
 animate(from)
}
function controls(){
 text(play.lastElementChild,running?'Pause':k===20?'Replay':p>0?'Resume':'Play')
 set(play.querySelector('path'),'d',running?'M3 2H7V16H3Z M11 2H15V16H11Z':'M4 2L16 9 4 16Z')
 text(knock,running&&goal<20?'Play all':'One knock')
 knock.title=running&&goal<20?'Continue through all four turns':k===20?'Restart and play one knock':'Run to the next settled reading'
 set(by('slow'),'aria-pressed',rate===.5)
 demo.dataset.running=String(running)
}
function render(){
 finishSweep()
 const f=frames[k],held=frames[5*f.completed]
 demo.dataset.frame=k;demo.dataset.start=start;demo.dataset.pattern=f.s.join('')
 demo.dataset.live=names[f.vertex];demo.dataset.last=held.settled
 origins.forEach((b,i)=>set(b,'aria-pressed',i===start))
 stops.forEach((b,i)=>{
   const st=frames[5*i]
   text(b.firstElementChild,st.settled)
   set(b,'aria-label',(i===0?'Start':i===1?'One knock':i+' knocks')+', '+st.settled+', '+number(st.u,st.v))
   if(i===f.completed)set(b,'aria-current','step');else b.removeAttribute('aria-current')
 })
 const step=!k?'Start':('Knock '+f.knock+' · '+(f.phase===1?'Flip a':'Step '+(f.phase===0?4:f.phase-1)+'/4'))
 const state=f.settled?'Settled · '+f.settled:'Changing'
 text(by('phase'),step);text(by('held'),state)
 text(by('u'),sign(f.u));text(by('v'),sign(f.v));text(by('z'),number(f.u,f.v))
 const signals='Side a '+(f.s[8]?'marked':'unmarked')+', output 3 is '+sign(f.u)+', output 7 is '+sign(f.v)+'.'
 text(by('waves-desc'),signals)
 set(by('number'),'aria-label','Live pair '+sign(f.u)+', '+sign(f.v)+', or '+number(f.u,f.v))
 const [first,rest]=caption()
 const lead=document.createElement('strong')
 lead.textContent=first
 by('caption').replaceChildren(lead,document.createTextNode(' '+rest))
 slider.value=k
 set(slider,'aria-valuetext',step+'. '+state+'. '+signals)
 plane();updateLines();trace(0);controls()
}
function stop(){
 cancelAnimationFrame(request);request=0;running=false;controls()
}
function jump(i){stop();p=0;k=Math.min(20,Math.max(0,i));render()}
function choose(i){start=i;frames=quarterTrace(i);jump(0)}
function focusDemo(){
 const box=demo.getBoundingClientRect(),a=by('plane').getBoundingClientRect(),tools=demo.querySelector('.tr-actions').getBoundingClientRect()
 if(box.top>=0&&box.bottom<=innerHeight)return
 const dy=box.height<=innerHeight-14?box.top-(innerHeight-box.height)/2:Math.min(a.top-6,tools.bottom+12-innerHeight)
 window.scrollBy({top:dy,behavior:media.matches?'instant':'smooth'})
}
function tick(now){
 if(!running)return
 const duration=k%5===0?(k===0?810:1640):850
 p+=Math.min(100,Math.max(0,now-prev))*rate/duration
 prev=now
 if(p>=1){
   p=0;k++
   if(k===goal)stop()
   render();reveal()
 }else if(!media.matches)trace(k%5===0&&k>0?Math.max(0,(p-.44)/.56):p)
 if(running)request=requestAnimationFrame(tick)
}
function runTo(single){
 if(k===20)jump(0)
 goal=single?(Math.floor(k/5)+1)*5:20
 if(running)return controls()
 focusDemo()
 if(single&&media.matches){jump(goal);return}
 running=true;prev=performance.now();controls()
 request=requestAnimationFrame(tick)
}
play.onclick=()=>{if(running){stop();finishSweep()}else runTo(false)}
knock.onclick=()=>runTo(!(running&&goal<20))
by('reset').onclick=()=>jump(0)
by('slow').onclick=()=>{finishSweep();rate=rate===1 ? .5 : 1;controls()}
origins.forEach((b,i)=>b.onclick=()=>choose(i))
slider.onpointerdown=stop
slider.oninput=()=>jump(Number(slider.value))
const enlarge=section.querySelector('.tr-original button')
if(!enlarge.hidden)section.querySelector('.tr-original picture').onclick=()=>enlarge.click()
function halt(){if(running)stop();finishSweep()}
document.addEventListener('visibilitychange',()=>{if(document.hidden)halt()})
document.getElementById('zoom').addEventListener('toggle',()=>{if(document.getElementById('zoom').open)halt()})
media.addEventListener('change',()=>jump(k))
if('IntersectionObserver' in window)new IntersectionObserver(([s])=>{if(!s.isIntersecting)halt()}).observe(demo.querySelector('.tr-stage'))
choose(0)
section.classList.add('tr-on')
})()

;

(() => {
'use strict'
const chapter=document.getElementById('pair')
if(!chapter)return
function makeRingModel(){
 // State order inside the renderer is [0,1,2,3,4,5,6,7,a]. Side a is slot 8.
 const leads=[[8,7],[0,2],[0,3],[2,4],[8,6],[4,3],[1,7],[6,5]]
 const step=s=>[...leads.map(([i,j])=>Number(!(s[i]||s[j]))),s[8]]
 const held=s=>step(s).every((x,i)=>s[i]===x)
 const names={'11':'A','01':'B','00':'C','10':'D'}
 function run(mode){
   const frames=[]
   function push(s,knock,phase){
     const prev=frames.length?frames[frames.length-1].s:s
     const changed=s.map((x,i)=>x===prev[i]?-1:i).filter(i=>i>=0)
     const state=held(s)?names[String(s[3])+s[7]]:''
     frames.push({s,knock,phase,changed,state})
   }
   let s=(mode===0?'010100011':mode===1?'001010010':'000000000').split('').map(Number)
   push(s,0,0)
   if(mode===0){
     for(let knock=1;knock<=4;knock++){
       s=[...s.slice(0,8),1-s[8]]
       push(s,knock,0)
       for(let phase=1;phase<=4;phase++){s=step(s);push(s,knock,phase)}
     }
   }else for(let n=1;n<=8;n++){s=step(s);push(s,0,n)}
   return frames
 }
 return {leads,step,held,run}
}

function pairModel(){
 const {step,held,leads,run}=makeRingModel()
 function initial(x=0,y=0){
  const s=run(0)[0].s.slice()
  s[2]=x;s[3]=y
  return s
 }
 function update(s,solo){
  if(!solo)return step(s)
  const next=s.slice()
  next[2]=1-s[2]
  return next
 }
 function flip(s,i){
  const next=s.slice()
  next[i]=1-s[i]
  return next
 }
 function marker(x,y){return +(x===0 && y===0)}
 return {initial,update,flip,leads,held,marker}
}

const model=pairModel()
const id=s=>document.getElementById('pr-'+s)
const demo=id('demo'),diagram=id('diagram'),play=id('play'),advance=id('step')
const media=matchMedia('(prefers-reduced-motion: reduce)')
const tabs=[...demo.querySelectorAll('[data-pr-view]')]
const since=()=>performance.now()
const ink='#102035',mint='#a7f4d6',sky='#90d0ff',gold='#f6d08d'
const tone=i=>i===8?gold:i===2||i===7?sky:mint
const value=b=>b?'marked':'unmarked'
const set=(node,key,v)=>{if(node.getAttribute(key)!==String(v))node.setAttribute(key,String(v))}
const txt=(node,v)=>{if(node.textContent!==String(v))node.textContent=v}
const on=(node,yes)=>set(node,'visibility',yes?'visible':'hidden')
const clamp=x=>Math.max(0,Math.min(1,x))
const range=n=>Array.from({length:n},(_,i)=>i)
function draw(parent,tag,attrs={},word){
 const node=document.createElementNS('http://www.w3.org/2000/svg',tag)
 for(const key in attrs)set(node,key,attrs[key])
 if(word!==undefined)txt(node,word)
 parent.append(node)
 return node
}
let mode=1,s=model.initial(1,1),steps=0,history=[],seed=1
let run=false,once=false,frame=0,p=0,previous=0,rate=1,morph=0,edited=-1
function oneMarkMotion(el,media,show,paintDot){
const paths=[el('across'),el('back')]
const lengths=paths.map(p=>p.getTotalLength())
const point=el('traveller'),pulse=el('pulse'),carry=el('carry')
return function move(phase,v,progress,loop){
 const tween=progress>0&&progress<1&&!media.matches
 const traveling=tween&&(loop||!phase)
 show(point,traveling)
 pulse.setAttribute('opacity',0)
 if(tween&&phase&&!loop){
   pulse.setAttribute('cx',110)
   pulse.setAttribute('r',13+progress*24)
   pulse.setAttribute('opacity',Math.sin(progress*Math.PI)*.82)
 }
 if(!traveling)return
 const u=progress*progress*(3-2*progress)
 const p=paths[phase].getPointAtLength(lengths[phase]*u)
 point.setAttribute('transform','translate('+p.x+' '+p.y+')')
 paintDot(carry,(phase||p.x>=192) ? !v : v)
 el('halo').setAttribute('fill','url(#'+el(phase?'light':'glow').id+')')
 if(!phase&&p.x>=192&&p.x<250){
   const width=(p.x-192)/58
   pulse.setAttribute('cx',192)
   pulse.setAttribute('r',11+width*22)
   pulse.setAttribute('opacity',.9*(1-width))
 }
}
}

// Numbered outputs feed the small input dots. A dashed crossing reads the whole mark.
// Every incoming dot samples the same state. Only the caller can commit a new state.
function makeCircuit({svg,container,vertices,moving,leads,tone,flip,prefix,ink}){
 const pair=!!flip
 const ns='http://www.w3.org/2000/svg',gold='#f6d08d',blue='#91d3ff'
 const set=(o,k,v)=>{if(o.getAttribute(k)!==String(v))o.setAttribute(k,v)}
 const visible=(o,b)=>set(o,'visibility',b?'visible':'hidden')
 const add=(host,name,attrs={},text)=>{
   const a=document.createElementNS(ns,name)
   for(const [k,v] of Object.entries(attrs))set(a,k,v)
   if(text!==undefined)a.textContent=text
   host.append(a)
   return a
 }
 const g=(h,a)=>add(h,'g',a)
 const line=(h,a)=>add(h,'path',{fill:'none','stroke-linecap':'round','stroke-linejoin':'round',...a})
 const disk=(h,a)=>add(h,'circle',a)
 const pt=(x,y)=>x+' '+y, place=(o,x,y)=>set(o,'transform','translate('+pt(x,y)+')')
 const label=i=>i===8?'a':String(i),primary=i=>i===2||i===3
 const low=(x,a,b)=>Math.max(a,Math.min(b,x))
 const mix=(x,y,t)=>x+(y-x)*t
 const all=Array.from({length:9},(_,i)=>i)
 const ring=all.map(i=>{
   const t=i*Math.PI/4,u=Math.sin(t),v=-Math.cos(t)
   return i===8?{x:210,y:210,r:18,u:0,v:0,cx:210,cy:210,b:0}
      :{x:210+179*u,y:210+179*v,r:18.5,u,v,cx:210+108*u,cy:210+108*v,b:25}
 })
 const angle=(i,j)=>ring[i].u*ring[j].v-ring[i].v*ring[j].u
 const layout=(i,m)=>{
   if(m===3)return ring[i]
   if(primary(i)){
     const u=i===2?-1:1
     return {x:210+175*u,y:210,r:26,u,v:0,cx:210+81*u,cy:210,b:40}
   }
   if(i===0||i===4){
     const k=i===0?-1:1
     return {...ring[i],x:210+81*k,y:210+84*k,r:20}
   }
   return ring[i]
 }
 const active=(i,m)=>m===3||primary(i)||(m===2&&(i===0||i===4))
 const receives=(i,m)=>m===3&&i!==8||primary(i)
 const inputOn=(i,j,m)=>receives(i,m)&&(m!==1||primary(j))
 const border=g(container,{'pointer-events':'none'})
 const rails=g(container,{'pointer-events':'none'})
 const inside=g(container,{'pointer-events':'none'})
 const readLayer=g(container,{'pointer-events':'none'})
 set(moving,'pointer-events','none')
 const nodes=all.map(i=>{
   const a=g(vertices,{id:prefix+'-node-'+label(i),'data-index':i})
   const halo=disk(a,{fill:'none',stroke:gold,'stroke-width':2,'stroke-dasharray':'3 5','stroke-linecap':'round'})
   const isButton=pair&&primary(i)
   if(isButton){
     const toggle=()=>flip(i)
     set(a,'role','button')
     a.addEventListener('click',toggle)
     a.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(!e.repeat)toggle()}})
   }
   const hit=disk(a,{fill:'transparent'})
   const focus=disk(a,{class:'pr-focus',stroke:'#fff','stroke-width':2,fill:'none',opacity:0})
   const rim=disk(a,{stroke:tone(i),'stroke-width':1.6,fill:'none',opacity:!pair&&(i===3||i===7)?1:0})
   const dot=disk(a,{stroke:tone(i),'stroke-width':2.6})
   const text=add(a,'text',{'text-anchor':'middle',class:i===8?(pair?'pr-side':'rg-a'):'','pointer-events':'none'},label(i))
   return {a,halo,hit,focus,rim,dot,text,i,isButton}
 })
 const bead=(parent,type,attrs)=>{
   const a=g(parent,{...attrs,'data-kind':type,visibility:'hidden'})
   disk(a,{r:10,fill:'#0c1a29'})
   const dot=disk(a,{r:6.5,'stroke-width':2.6})
   return {a,dot}
 }
 const gates=leads.map((srcs,i)=>{
   const shell=disk(border,{fill:'#1a3953',stroke:blue,'stroke-width':2,'data-boundary':i})
   const read=line(inside,{stroke:blue,'stroke-width':2.1,'stroke-dasharray':'4 5'})
   const tip=line(inside,{stroke:blue,'stroke-width':2.1})
   const marker=bead(readLayer,'read',{'data-target':i})
   const inputs=srcs.map((src,j)=>{
     const wire=g(rails,{'data-source':src,'data-target':i,stroke:gold})
     const path=line(wire,{})
     const arrow=line(wire,{})
     const pin=disk(inside,{stroke:tone(src),'stroke-width':2.4,'data-source':src,'data-target':i})
     const pulse=bead(moving,'feed',{'data-source':src,'data-target':i})
     return {src,j,wire,path,arrow,pin,pulse}
   })
   return {i,srcs,shell,read,tip,inputs,marker}
 })
 function signedSide(i,j,src){
   const a=angle(i,src),b=angle(i,leads[i][1-j])
   return a===b?(j?1:-1):a>b?1:-1
 }
 function point(i,j,src,m){
   const p=layout(i,m)
   const sign=m===3?signedSide(i,j,src):primary(src)?-1:1
   const spread=m===3?10:m===2?15:0
   return {x:p.cx-p.v*sign*spread,y:p.cy+p.u*sign*spread}
 }
 function endTip(obj,x,y,ux,uy,k){
   set(obj,'d','M'+pt(x-ux*k+uy*k*.67,y-uy*k-ux*k*.67)+' L'+pt(x,y)+' '+pt(x-ux*k-uy*k*.67,y-uy*k+ux*k*.67))
 }
 function pathOf(i,j,src,m){
   const q=layout(src,m),p=point(i,j,src,m)
   if(m!==3){
     if(primary(src)){
       const sign=src===2?-1:1
       return [q.x,q.y+sign*30,q.x,q.y+sign*155,p.x,p.y+sign*136,p.x,p.y+sign*15]
     }
     const sign=src===0?-1:1
     return [q.x,q.y-sign*24,q.x,q.y-sign*34,p.x,p.y+sign*30,p.x,p.y+sign*15]
   }
   // Bend each lead around the source boundary and into the correct receiving dot.
   const target=ring[i],side=signedSide(i,j,src)
   if(src===8){
     const dx=p.x-210,dy=p.y-210,L=Math.hypot(dx,dy)
     return [210+dx*22/L,210+dy*22/L,210+dx*.48,210+dy*.48,210+dx*.76,210+dy*.76,p.x-dx*11/L,p.y-dy*11/L]
   }
   const side0=angle(src,i)<0?-1:1
   const adjacent=Math.abs(i-src)===1||Math.abs(i-src)===7
   const long=Math.min(Math.abs(i-src),8-Math.abs(i-src))===3
   const k=adjacent?63:long?80:70
   const tx=-target.v*side,ty=target.u*side
   const ax=-q.v*side0,ay=q.u*side0
   const lateral=adjacent?21:12,inward=adjacent?6:19,depth=adjacent?16:long?58:73
   const x0=q.x+ax*lateral-q.u*inward,y0=q.y+ay*lateral-q.v*inward
   const x1=q.x+ax*k-q.u*depth,y1=q.y+ay*k-q.v*depth
   const turn=adjacent?26:long?-72:-112
   const dx=tx*44+turn*target.u,dy=ty*44+turn*target.v,L=Math.hypot(dx,dy)
   return [x0,y0,x1,y1,p.x+dx,p.y+dy,p.x+11*dx/L,p.y+11*dy/L]
 }
 let scene=3
 function geometry(prev,next,t){
   scene=next
   const f=t*t*(3-2*t)
   const between=(x,y)=>mix(x,y,f)
   const wide=between(+(prev===3),+(next===3))
   const h=324+96*wide
   set(svg,'viewBox','0 '+(210-h/2)+' 420 '+h)
   const fade=(el,opacity)=>{
     set(el,'opacity',opacity)
     visible(el,opacity>.001)
   }
   for(const n of nodes){
     const {i,a}=n
     const before=layout(i,prev),after=layout(i,next)
     const r=between(before.r,after.r)
     place(a,between(before.x,after.x),between(before.y,after.y))
     fade(a,between(+active(i,prev),+active(i,next)))
     set(n.hit,'r',r+4);set(n.dot,'r',r);set(n.rim,'r',r+3.7)
     set(n.focus,'r',r+4);set(n.halo,'r',r+7)
     const size=i===8?25:r*.35+15.5
     n.text.style.fontSize=size+'px'
     set(n.text,'y',size*.35)
   }
   for(const g of gates){
     const {shell,read,tip,i}=g
     const before=layout(i,prev),after=layout(i,next)
     const x=between(before.cx,after.cx),y=between(before.cy,after.cy),b=between(before.b,after.b)
     const dx=between(before.x,after.x)-x,dy=between(before.y,after.y)-y
     const len=Math.hypot(dx,dy)||1,u=dx/len,v=dy/len
     const last=len-between(before.r,after.r)-5
     const alpha=between(+receives(i,prev),+receives(i,next))
     const r=between(prev===3?6.4:9.4,next===3?6.4:9.4)
     g.active=alpha>.99
     for(const a of [shell,read,tip])fade(a,alpha)
     set(shell,'cx',x);set(shell,'cy',y);set(shell,'r',b)
     const gap=between(prev===1?14:4,next===1?14:4)
     set(read,'d','M'+pt(x+u*gap,y+v*gap)+'L'+pt(x+u*last,y+v*last))
     endTip(tip,x+u*last,y+v*last,u,v,6)
     Object.assign(g,{x,y,b,u,v,gap,last,scale:r/8})
     for(const a of g.inputs){
       const {src,j,pin,path,wire,arrow}=a
       const alpha=between(+inputOn(i,src,prev),+inputOn(i,src,next))
       a.active=alpha>.99
       fade(pin,alpha);fade(wire,alpha)
       if(alpha<.001)continue
       const old=point(i,j,src,prev),end=point(i,j,src,next)
       set(pin,'cx',between(old.x,end.x));set(pin,'cy',between(old.y,end.y));set(pin,'r',r)
       const left=pathOf(i,j,src,prev),right=pathOf(i,j,src,next)
       const [x0,y0,x1,y1,x2,y2,x3,y3]=left.map((e,k)=>between(e,right[k]))
       set(path,'d','M'+pt(x0,y0)+'C'+pt(x1,y1)+' '+pt(x2,y2)+' '+pt(x3,y3))
       const L=Math.hypot(x3-x2,y3-y2)||1
       endTip(arrow,x3,y3,(x3-x2)/L,(y3-y2)/L,7-2*wide)
       if(t===1)a.length=path.getTotalLength()
     }
   }
 }
 function paint(s,manual=false){
   for(const n of nodes){
     const {i,a}=n
     set(n.dot,'fill',s[i]?tone(i):ink)
     set(n.text,'fill',s[i]?ink:tone(i))
     set(a,'data-value',s[i])
     if(n.isButton){
       set(a,'tabindex',manual?0:-1)
       set(a,'aria-pressed',!!s[i])
       set(a,'aria-label','Flip mark '+i+', currently '+(s[i]?'marked':'unmarked'))
     }
     if(pair)visible(n.halo,primary(i)&&manual)
   }
   for(const g of gates)for(const a of g.inputs){
     set(a.pin,'data-value',s[a.src])
     set(a.pin,'fill',s[a.src]?tone(a.src):ink)
     set(a.pulse.dot,'fill',s[a.src]?tone(a.src):ink)
     set(a.pulse.dot,'stroke',tone(a.src))
   }
 }
 const unit=x=>low(x,0,1)
 function motion(s,q,changed=[],previous=[],knock=false){
   const feed=knock?0:unit((q-.08)/.40)
   const read=knock?0:unit((q-.54)/.46)
   const moving=feed>0&&feed<1,reading=read>0&&read<1
   const focus=q>.06?changed:previous
   const stage=knock&&q>0?'side':q>0?(read>0?'read':'feed'):'ready'
   set(svg,'data-phase',stage)
   if(!pair)for(const n of nodes)visible(n.halo,previous.includes(n.i)&&q<.08)
   for(const g of gates){
     const {i,shell,marker,inputs}=g
     const featured=pair?primary(i):!focus.length||focus.includes(i)
     const live=scene!==3||featured
     const alpha=live?1:.54
     const bright=live&&reading
     set(shell,'stroke',bright?'#e4f8ff':blue)
     set(shell,'stroke-width',bright?3:1.9)
     for(const a of inputs){
       const on=a.active&&moving
       visible(a.pulse.a,on)
       if(!a.active)continue
       const highlight=live||(!pair&&a.src===8&&focus[0]===8)
       set(a.wire,'opacity',highlight?(moving?1:.8):.33)
       set(a.wire,'stroke-width',highlight?2.4:1.45)
       if(!on)continue
       const t=feed*feed*(3-2*feed)
       const at=a.path.getPointAtLength(a.length*t)
       set(a.pulse.a,'opacity',highlight?1:.48)
       set(a.pulse.a,'transform','translate('+pt(at.x,at.y)+') scale('+g.scale+')')
     }
     visible(marker.a,g.active&&reading)
     if(!g.active||!reading)continue
     // Combine the inputs inside the circle. Complement the combined reading once.
     const combined=+inputs.some(a=>a.active&&s[a.src])
     const distance=mix(g.gap,g.last,read*read*(3-2*read))
     const crossed=distance>=g.b
     const bit=crossed?1-combined:combined
     set(marker.a,'data-crossed',crossed)
     set(marker.a,'data-value',bit)
     set(marker.a,'transform','translate('+pt(g.x+g.u*distance,g.y+g.v*distance)+') scale('+g.scale+')')
     set(marker.dot,'stroke',crossed?tone(i):blue)
     set(marker.dot,'fill',bit?(crossed?tone(i):blue):ink)
     set(marker.a,'opacity',alpha)
   }
 }
 return {geometry,paint,motion}
}

const part=k=>document.getElementById('so-'+k)
const markColor=(o,b)=>set(o,'fill',b?mint:'#0e1a2a')
const carry=oneMarkMotion(part,media,on,markColor)
const net=makeCircuit({svg:diagram,container:id('edges'),vertices:id('vertices'),moving:id('moving'),leads:model.leads,tone,flip,prefix:'pr',ink})
function geometry(old,next,t){
 id('network').style.display=next?'':'none'
 id('single').style.display=next?'none':''
 if(!next){set(diagram,'viewBox','0 0 420 324');return}
 net.geometry(old||next,next,t)
 if(t===1)net.motion(s,0)
}
function single(q){
 const v=s[2],read=q>=.4
 const n=read?clamp((q-.54)/.46):clamp((q-.04)/.36)
 const name=b=>b?'Marked':'Unmarked'
 txt(part('input-name'),name(v))
 txt(part('output-name'),read?name(!v):'?')
 markColor(part('input'),v);markColor(part('output'),!v)
 on(part('out'),read);on(part('wait'),!read);on(part('disconnected'),false)
 set(part('read-line'),'opacity',read ? .55 : 1)
 set(part('return-line'),'opacity',read?1:.6)
 carry(+read,v,n,true)
 set(diagram,'data-phase',!q?'ready':read?'feed':'read')
}
function paintNodes(){
 net.paint(s,!!mode)
 for(const i of [2,3]){
   id('flip'+i).querySelector('i').classList.toggle('pr-fill',!!s[i])
   set(id('flip'+i),'aria-label','Flip mark '+i+', currently '+value(s[i]))
 }
 id('flip2').hidden=id('flip3').hidden=!mode
 id('seed').hidden=!!mode
 txt(id('seed').lastElementChild,seed?'Start unmarked':'Start marked')
 id('seed').querySelector('i').classList.toggle('pr-fill',!seed)
 if(!mode)single(0)
 txt(id('name'),mode?'Change either of the two marks':'A mark with a feedback loop')
 txt(id('description'),mode?'Mark 2 is '+value(s[2])+'. Mark 3 is '+value(s[3])+'. Solid arrows carry values. Dashed arrows read the inputs together.':'The input is '+value(s[2])+'. The dashed arrow reads its opposite. The solid arrow returns that value unchanged.')
}
const N=8,X=i=>43+358*(i/N)
const Y=(i,v)=>i===2?(v?17:58):(v?90:131)
let bands=[]
function graph(){
 const bg=id('scaffold'),layer=id('lines')
 bg.replaceChildren();layer.replaceChildren()
 if(!mode){
   txt(id('trace-title'),'Inputs by step')
   for(const y of [21,98])draw(bg,'path',{d:'M25 '+y+'H394',stroke:'#3d566a','stroke-dasharray':'3 4'})
   for(let j=0;j<6;j++)draw(bg,'path',{d:'M'+(25+j*73.8)+' 10V108',stroke:'#304960'})
   return
 }
 for(let j=0;j<=N;j++)draw(bg,'path',{d:'M'+X(j)+' 5V143',stroke:'#2e465e','stroke-width':1})
 bands=[2,3].map(i=>{
  for(const v of [0,1])draw(bg,'path',{d:'M43 '+Y(i,v)+'H401',stroke:'#3d566a','stroke-dasharray':'3 4'})
  draw(bg,'text',{x:17,y:(Y(i,1)+Y(i,0))/2+6,fill:tone(i)},i)
  const path=draw(layer,'path',{stroke:tone(i),'stroke-width':3.5,fill:'none','stroke-linejoin':'round','stroke-linecap':'round'})
  const dot=draw(layer,'circle',{r:6.5,stroke:tone(i),'stroke-width':2.6})
  return {path,dot,i}
 })
 txt(id('trace-title'),'Recent values of the two marks')
 txt(id('trace-desc'),'High means marked, low means unmarked. Gold lines record manual changes.')
}
function chart(t){
 if(!mode){
   const recent=history.slice(-6)
   const layer=id('lines'),start=steps+1-recent.length
   const key=steps+'-'+seed
   if(layer.dataset.key===key&&layer.firstElementChild)return
   layer.dataset.key=key
   layer.replaceChildren()
   const y=b=>b?21:98
   let d='M25 '+y(recent[0].bits[2])
   for(let j=1;j<recent.length;j++)d+='H'+(25+73.8*j)+'V'+y(recent[j].bits[2])
   draw(layer,'path',{d,stroke:mint,'stroke-width':3.4,fill:'none','stroke-linejoin':'round'})
   for(let j=0;j<6;j++){
     const x=25+j*73.8,bit=recent[j]?.bits[2]
     const current=j===recent.length-1
     draw(layer,'text',{x,y:139,fill:current?'#fff':j<recent.length?'#c1d6e5':'#7e98af'},start+j)
     if(bit===undefined)continue
     if(current)draw(layer,'circle',{cx:x,cy:y(bit),r:15,stroke:gold,'stroke-width':1.8,fill:'none'})
     draw(layer,'circle',{cx:x,cy:y(bit),r:9,stroke:mint,'stroke-width':3,fill:bit?mint:'#0e1a2a','data-step':start+j,'data-value':bit})
   }
   txt(id('trace-desc'),'Input by step. '+recent.map((a,j)=>(start+j)+' '+value(a.bits[2])).join(', '))
   return
 }
 delete id('lines').dataset.key
 const count=history.length-1
 const offset=Math.max(0,count+t-N)
 const end=X(count+t-offset)
 for(const band of bands){
   const i=band.i
   const start=i===2?0:history.findIndex(item=>!item.single)
   let d='M'+Math.max(43,X(start-offset))+' '+Y(i,history[start].bits[i])
   for(let j=start+1;j<=count;j++){
     const h=history[j],x=X(j-offset)
     if(x<43)continue
     d+='H'+x
     if(history[j-1].bits[i]!==h.bits[i])d+='V'+Y(i,h.bits[i])
   }
   set(band.path,'d',d+'H'+end)
   set(band.dot,'cx',end);set(band.dot,'cy',Y(i,s[i]));set(band.dot,'fill',s[i]?tone(i):ink)
 }
 const marks=id('edits')
 history.forEach((item,j)=>{
   const tick=marks.children[j];on(tick,item.manual&&j>=offset)
   if(item.manual)set(tick,'d','M'+X(j-offset)+' 4V144')
 })
}
function record(manual){
 history.push({bits:s.slice(),manual,single:mode===0})
 if(history.length>N+1)history.shift()
 const g=id('edits');g.replaceChildren()
 history.forEach(()=>draw(g,'path',{stroke:gold,'stroke-width':2,'stroke-dasharray':'4 3'}))
}
function resetHistory(){steps=0;edited=-1;history=[];record(false)}
function explanation(){
 const equal=s[2]===s[3]
 if(mode===0)return [s[2]?'Marked in, unmarked out.':'Unmarked in, marked out.','The dashed arrow flips the value. The solid arrow brings it back unchanged.']
 if(mode===2)return ['Read both dots together.','Only two empty inputs give a filled output. Here 0 and 4 stay empty, so the pair keeps its pattern.']
 if(mode===3){
   if(model.held(s))return ['All eight hold.','With a marked, 0 and 4 remain unmarked. The pair holds and every other mark agrees with its inputs.']
   return [equal?'The pair alternates.':'The pair holds.','Side a keeps 0 and 4 empty. Follow the bright arrows into 2 and 3. All eight read together.']
 }
 if(history.some(h=>h.single)&&history.at(-2)?.single)return ['A second mark joins.','Both start with the same value. Follow the solid arrows, then watch the two dashed crossings.']
 if(!steps&&edited===-1&&equal)return ['Start them alike.','Press Play, then tap either mark as they flip. Watch what happens to both traces.']
 if(equal)return [edited>=0?'You flipped '+edited+'.':'Both change together.',s[2]?'Each sees a marked partner. Both will empty on the next step.':'Each sees an unmarked partner. Both will fill on the next step.']
 const x=s[2]?2:3,y=x===2?3:2
 return [edited>=0?'You flipped '+edited+'.':'Both values hold.',x+' sees an empty partner and stays marked. '+y+' sees a filled partner and stays unmarked.']
}
function controls(){
 txt(play.lastElementChild,run?'Pause':p?'Resume':'Play')
 set(play.querySelector('path'),'d',run?'M3 2H7V16H3Z M11 2H15V16H11Z':'M4 2L16 9 4 16Z')
 txt(advance,run&&!once?'End step':'One step')
 set(id('slow'),'aria-pressed',rate===.5)
 demo.dataset.running=String(run)
 advance.title=run&&!once?'Finish this step and pause':'Take one step'
}
function render(){
 demo.dataset.mode=mode;demo.dataset.step=steps;demo.dataset.bits=s.join('')
 demo.dataset.outcome=mode===0?'single':s[2]===s[3]?'alternates':'holds'
 tabs.forEach((b,i)=>set(b,'aria-pressed',mode===i))
 txt(id('key'),mode?'Your flip':'Input by step')
 txt(id('expand').firstChild,['Add a mark ','Add inputs ','Show ring ','Isolate pair '][mode])
 txt(id('counter'),'Step '+steps)
 txt(id('outcome'),mode===0?'One mark alternates':s[2]===s[3]?'Pair alternates':'Pair holds')
 const [head,copy]=explanation()
 if(id('say').textContent!==head+' '+copy){
  const lead=document.createElement('strong');lead.textContent=head
  id('say').replaceChildren(lead,document.createTextNode(' '+copy))
 }
 paintNodes();chart(0);controls()
}
function motion(){
 const q=media.matches?0:p
 if(mode)net.motion(s,q)
 else single(q)
 chart(q)
}
function pause(){
 cancelAnimationFrame(frame);frame=0;run=false;once=false
 controls()
}
function settleDiagram(){
 if(morph){cancelAnimationFrame(morph);morph=0;geometry(mode,mode,1)}
}
function choose(next){
 if(next===mode)return
 const old=mode,playing=run&&!once
 pause();settleDiagram();p=0;motion()
 mode=next
 if(!next){seed=1;s=model.initial(seed,seed);resetHistory()}
 else if(!old){
   // The first trace continues. The new partner has no values before this step.
   s=model.initial(s[2],s[2])
   history[history.length-1]={bits:s.slice(),manual:false,single:false}
 }
 graph();render()
 const begin=since()
 function move(now){
   const u=media.matches||!next||!old?1:clamp((now-begin)/790)
   geometry(old,mode,u)
   if(u<1)morph=requestAnimationFrame(move)
   else{morph=0;if(playing)launch(false,false)}
 }
 move(begin)
}
function reset(x=1,y=1){
 pause();settleDiagram()
 p=0;s=mode?model.initial(x,y):model.initial(seed,seed)
 resetHistory();graph();render();motion()
}
function flip(i){
 if(!mode&&i===3)return
 const resume=run&&!once
 settleDiagram();pause()
 p=0;edited=i;s=model.flip(s,i);record(true);render();motion()
 if(resume)launch(false,false)
}
function takeStep(){
 s=model.update(s,!mode)
 steps++;p=0;edited=-1
 record(false)
 if(once)pause()
 render();motion()
}
function tick(now){
 if(!run)return
 p+=Math.min(92,Math.max(0,now-previous))*rate/(media.matches?1500:mode?1970:2830)
 previous=now
 if(p>=1)takeStep()
 else if(!media.matches)motion()
 if(run)frame=requestAnimationFrame(tick)
}
function frameLesson(){
 const box=demo.getBoundingClientRect(),top=diagram.getBoundingClientRect().top,bottom=demo.querySelector('.pr-tools').getBoundingClientRect().bottom
 if(box.top>=0&&box.bottom<=innerHeight)return
 const dy=box.height<=innerHeight-12?box.top-(innerHeight-box.height)/2:Math.min(top-4,bottom+6-innerHeight)
 window.scrollBy({top:dy,behavior:media.matches?'instant':'smooth'})
}
function launch(single,bring=true){
 settleDiagram()
 once=single
 if(bring)frameLesson()
 if(run){controls();return}
 if(media.matches&&single){takeStep();return}
 run=true;previous=since()
 controls();frame=requestAnimationFrame(tick)
}
play.onclick=()=>{if(run)pause();else launch(false)}
advance.onclick=()=>launch(true)
id('reset').onclick=()=>{seed=1;reset()}
id('seed').onclick=()=>{seed=1-seed;reset()}
id('slow').onclick=()=>{rate=rate===1 ? .5 : 1;controls()}
tabs.forEach((b,i)=>b.onclick=()=>choose(i))
id('expand').onclick=()=>choose(mode===3?1:mode+1)
id('flip2').onclick=()=>flip(2)
id('flip3').onclick=()=>flip(3)
id('flip2').querySelector('i').classList.add('pr-blue')
for(const cell of chapter.querySelectorAll('[data-pr-case]')){
 const b=document.createElement('button')
 b.type='button';b.dataset.case=cell.dataset.prCase
 const [x,y]=b.dataset.case.split('').map(Number)
 set(b,'aria-label','Try mark 2 '+value(x)+' and mark 3 '+value(y))
 b.append(cell.firstElementChild);cell.append(b)
 b.onclick=()=>{pause();if(mode!==1)choose(1);reset(x,y);frameLesson()}
}
const inputs=[0,0]
for(const b of chapter.querySelectorAll('[data-pr-input]')){
 const i=Number(b.dataset.prInput)
 b.onclick=()=>{
   inputs[i]=1-inputs[i]
   set(b,'aria-pressed',!!inputs[i]);b.querySelector('i').classList.toggle('pr-fill',!!inputs[i])
   const output=model.marker(...inputs)
   id('result').firstElementChild.classList.toggle('pr-fill',!!output)
   txt(id('result').lastElementChild,output?'Marked':'Unmarked')
 }
}
const zoom=chapter.querySelector('.pr-art button')
if(!zoom.hidden)chapter.querySelector('.pr-art picture').onclick=()=>zoom.click()
function halt(){pause();settleDiagram()}
document.addEventListener('visibilitychange',()=>{if(document.hidden)halt()})
document.getElementById('zoom').addEventListener('toggle',()=>{if(document.getElementById('zoom').open)halt()})
media.addEventListener('change',()=>{halt();p=0;render();motion()})
if('IntersectionObserver' in window)new IntersectionObserver(([e])=>{if(!e.isIntersecting&&(run||morph))halt()}).observe(demo.querySelector('.pr-main'))
chapter.classList.add('pr-on')
geometry(1,1,1);reset()
if(new URLSearchParams(location.search).get('view')==='one')choose(0)
})()
