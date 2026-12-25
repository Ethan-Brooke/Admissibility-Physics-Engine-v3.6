// Each diagram advances on its own visible time. Native controls own any run a reader has touched.
;(() => {
'use strict'
const reduce=matchMedia('(prefers-reduced-motion: reduce)')
const toggle=document.getElementById('play-on-scroll')
const units=new Set()
let active=false, automatic=!reduce.matches
function refresh(){for(const u of units)u.refresh()}
function preference(on){
 automatic=on
 toggle.checked=automatic
 refresh()
}
toggle.checked=automatic
toggle.closest('label').hidden=false
toggle.onchange=()=>preference(toggle.checked)
reduce.addEventListener('change',()=>preference(!reduce.matches))
document.addEventListener('visibilitychange',refresh)
document.addEventListener('toggle',e=>{if(e.target.matches('dialog'))refresh()},true)
window.addEventListener('pagehide',()=>{active=false;refresh()})
window.addEventListener('pageshow',()=>{requestAnimationFrame(()=>{active=true;refresh()})})
function scene(panel,watch=panel){
 let present=false,eligible=false,awake=false,touched=false,launched=false
 let runner,handle=0,last=0,time=0,seq=0,arm=0
 const jobs=new Map()
 const later=(fn,ms=0)=>{const n=++seq;jobs.set(n,{fn,due:time+ms});wake();return n}
 const cancel=n=>jobs.delete(n)
 function wake(){if(awake&&!handle&&jobs.size)handle=requestAnimationFrame(loop)}
 function loop(stamp){
   handle=0
   if(!awake)return
   if(last)time+=Math.min(110,Math.max(0,stamp-last))
   last=stamp
   for(const [id,job] of Array.from(jobs)){
     if(job.due<=time&&jobs.delete(id))job.fn(time)
   }
   if(!jobs.size)last=0
   wake()
 }
 function check(){
   const go=active&&present&&!document.hidden&&!document.querySelector('dialog[open]')&&(touched||automatic)
   if(awake!==go){
     awake=go;last=0
     if(!go){cancelAnimationFrame(handle);handle=0}
   }
   if(!go||!eligible||touched||launched){
     if(arm){clearTimeout(arm);arm=0}
   }else if(!arm&&runner){
     arm=setTimeout(()=>{
       arm=0
       if(!awake||!eligible||touched||launched)return
       launched=true;panel.dataset.started='auto';runner()
     },390)
   }
   panel.dataset.inView=String(present)
   panel.dataset.clock=go?'active':'paused'
   wake()
 }
 function interact(e){
   if(e.type==='keydown'&&(!['Enter',' '].includes(e.key)||!e.target.closest('#pr-vertices [role=button]')))return
   if(e.type==='pointerdown'&&!e.target.closest('input,canvas,.drag-b'))return
   if(e.type==='click'&&!e.target.closest('button,input,label,#pr-vertices [role=button]'))return
   touched=true;panel.dataset.started='manual';check()
 }
 for(const ev of ['click','input','pointerdown','keydown'])panel.addEventListener(ev,interact,true)
 const api={now:()=>time,frame:fn=>later(fn),later,cancel,refresh:check,
   start:fn=>{runner=fn;check()}, handsOff:()=>!touched}
 units.add(api)
 if('IntersectionObserver' in window){
   new IntersectionObserver(entries=>{
     const entry=entries[entries.length-1]
     present=entry.isIntersecting&&entry.intersectionRect.height>0
     const h=Math.min(entry.boundingClientRect.height,window.innerHeight)
     eligible=present&&entry.intersectionRect.height>=.48*h
     check()
   },{threshold:Array.from({length:21},(_,i)=>i*.05)}).observe(watch)
 }else{present=true;check()}
 return api
}

// A step graph of completed readings. The horizontal coordinate counts events, never animation milliseconds.
function waveform(container,anchor,title,top,low,count,opts={}){
 const ns='http://www.w3.org/2000/svg'
 const wrap=document.createElement('div')
 wrap.className='sample-wave'
 const head=document.createElement('div')
 const label=document.createElement('span'),reading=document.createElement('span')
 label.textContent=title
 head.append(label,reading);wrap.append(head)
 function create(parent,tag,attrs,text){
  const node=document.createElementNS(ns,tag)
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,String(v))
  if(text!==undefined)node.textContent=text
  parent.appendChild(node);return node
 }
 const svg=create(wrap,'svg',{viewBox:'0 0 380 98',role:'img',focusable:'false'})
 const x=n=>88+272*n/count, y=value=>value===1?16:value===0?62:39
 const bg=create(svg,'g',{fill:'#b9cedd','font-size':16})
 for(const [name,h] of [[top,16],[low,62]]){
   create(bg,'text',{x:0,y:h+5},name)
   create(bg,'line',{x1:88,x2:360,y1:h,y2:h,stroke:'#456071','stroke-dasharray':'3 4'})
 }
 if(opts.middle)create(bg,'text',{x:0,y:44},opts.middle)
 if(opts.middle)create(bg,'line',{x1:88,x2:360,y1:39,y2:39,stroke:'#577084'})
 for(let n=0;n<=count;n++){
   create(bg,'line',{x1:x(n),x2:x(n),y1:9,y2:68,stroke:'#304759'})
   create(bg,'text',{x:x(n),y:91,'text-anchor':'middle'},n)
 }
 const trail=create(svg,'path',{fill:'none',stroke:'#9eead3','stroke-width':3.1,'stroke-linejoin':'round','stroke-linecap':'round'})
 const points=create(svg,'g',{})
 const tip=create(svg,'circle',{r:5.7,fill:'#ffcf82',stroke:'#10202c','stroke-width':1.8})
 let previous=''
 if(anchor)anchor.before(wrap);else container.appendChild(wrap)
 return values=>{
   const samples=values.slice(-count-1),key=samples.join(',')
   if(previous===key)return
   previous=key;points.replaceChildren()
   let line='M88 '+y(samples[0])
   samples.forEach((value,n)=>{
    if(n)line+=' H'+x(n)+' V'+y(value)
    create(points,'circle',{cx:x(n),cy:y(value),r:3.6,fill:'#a3efdc'})
   })
   const n=samples.length-1
   const words=samples.map(v=>v===1?top:v===0?low:opts.middle)
   trail.setAttribute('d',line)
   tip.setAttribute('cx',x(n));tip.setAttribute('cy',y(samples[n]))
   reading.textContent=words[n]
   svg.setAttribute('aria-label',title+'. '+words.join(', ')+'.')
   wrap.dataset.samples=key
 }
}
window.APFReader={scene,waveform}
})()

;(()=>{
'use strict'
const root=document.getElementById('walkthrough')
root.classList.add('enhanced')
root.querySelectorAll('.demo[data-start]').forEach(demo=>{
 const start=demo.dataset.start.split(',').map(Number);
 const dials=[...demo.querySelectorAll('.unit')];
 const local=APFReader.scene(demo)
 const chart=APFReader.waveform(demo,demo.querySelector('.turn-buttons'),start.length>1?'First dial · horizontal position':'Horizontal position by turn','Right','Left',4,{middle:'Center'})
 const component=k=>[1,.5,0,.5][k]
 let offset=0,history=[component(start[0])]
 function dial(delta){
   offset=delta==='reset'?0:(offset+4+Number(delta))%4
   dials.forEach((d,i)=>{
     const k=(start[i]+offset)%4
     d.querySelector('.needle').style.setProperty('--angle',k*90+'deg')
     d.querySelector('output').value=['1','i','−1','−i'][k]
   })
   const v=component((start[0]+offset)%4)
   if(delta==='reset')history=[v];else history.push(v)
   chart(history)
 }
 chart(history)
 demo.querySelectorAll('[data-delta]').forEach(btn=>btn.onclick=()=>dial(btn.dataset.delta))
 local.start(()=>{
   for(let j=0;j<4;j++)local.later(()=>{if(local.handsOff())dial(1)},350+1180*j)
 })
});

// Let anchors and browser history scroll normally. Align the initial deep link after rendering.
window.addEventListener('pageshow',e=>{
 if(e.persisted || performance.getEntriesByType('navigation')[0]?.type==='back_forward')return
 const node=document.getElementById(location.hash.slice(1))
 if(node&&(root.contains(node)||node.id==='walkthrough'||node.id==='strip-model'))node.scrollIntoView({behavior:'instant',block:'start'})
})
})();
// The clock in the player controls the display only. The steps are gate events.
(() => {
 'use strict'
 const root=document.getElementById('walkthrough')
 const reduce=matchMedia('(prefers-reduced-motion: reduce)')
 const sub=(e,q)=>e.querySelector(q)
 const many=(e,q)=>Array.from(e.querySelectorAll(q))
 const label=(e,v)=>{if(e.textContent!==v)e.textContent=v}
 const button=(el,key)=>sub(el,'[data-action="'+key+'"]')
 const status=(el,value)=>label(sub(el,'.feedback'),value)
 const reveal=el=>sub(el,'.handles').hidden=false
 // Same NOR wiring as makeRingModel in the illustrated guide. Input is slot 8.
 const leads=[[8,7],[0,2],[0,3],[2,4],[8,6],[4,3],[1,7],[6,5]]
 const initial='001001101'.split('').map(Number)
 const output=s=>''+s[3]+s[7]
 const flip=s=>[...s.slice(0,8),1-s[8]]
 const enabled=s=>leads.reduce((a,[u,v],i)=>Number(!(s[u]||s[v]))!==s[i]?[...a,i]:a,[])
 function change(s,g){
   if(!enabled(s).includes(g))throw Error('Disabled gate')
   return s.map((v,i)=>i===g?1-v:v)
 }
 function draw(panel,s,highlight){
   panel.dataset.state=s.join('')
   const active=enabled(s)
   many(panel,'[data-gate]').forEach(group=>{
     const i=Number(group.dataset.gate)
     group.classList.toggle('ready',active.includes(i))
     group.classList.toggle('flashed',highlight===i)
     group.classList.toggle('lit',s[i]===1)
     label(sub(group,'.bit'),String(s[i]))
   })
   many(panel,'[data-drive]').forEach(v=>label(v,'IN '+s[8]))
   many(panel,'[data-bits]').forEach(v=>label(v,output(s)))
 }
 const timers=new Map(),clocks=new Map()
 function follow(el){const clock=APFReader.scene(sub(el,'.instrument'));clocks.set(el,clock);return clock}

 function stop(el){
   clocks.get(el).cancel(timers.get(el)); timers.delete(el)
   if(el.id==='event-order')label(button(el,'play'),'Play')
 }
 function later(el,fn,ms){
   clocks.get(el).cancel(timers.get(el))
   timers.set(el,clocks.get(el).later(()=>{timers.delete(el);fn()},ms))
 }
 const beats=sub(root,'#event-order'),together=sub(root,'#common-turn'),arms=sub(root,'#link-test')
 if(!beats||!together||!arms)return
 const beatClock=follow(beats),pairClock=follow(together),linkClock=follow(arms)
 function gatePlot(el,title){
   const instrument=sub(el,'.instrument')
   const g=APFReader.waveform(instrument,sub(instrument,'.handles'),title,'1','0',4)
   return states=>g(states.map(s=>s[3]))
 }
 const beatPlot=gatePlot(beats,'Gate 3 by update')
 const sharedPlot=gatePlot(together,'Gate 3 on both rings')
 // Construct all four turns from the eight gates, without sorting enabled moves.
 const turns=[]
 let settled=initial
 for(let n=0;n<4;n++){
   const frames=[flip(settled)],order=[]
   while(enabled(frames[frames.length-1]).length){
     const s=frames[frames.length-1],open=enabled(s)
     if(open.length!==1||order.length>=4)throw Error('Unexpected response')
     order.push(open[0]);frames.push(change(s,open[0]))
   }
   turns.push({start:settled,frames,order})
   settled=frames[4]
 }
 let phase=0,frame=0
 const vary=sub(beats,'.pace input')
 vary.parentElement.hidden=false
 const pace=()=>vary.checked?[880,1680,520,1520][frame%4]:1070
 function show(){
   const {start,frames,order}=turns[phase],s=frames[frame]
   draw(beats,s,order[frame-1]);beatPlot(frames.slice(0,frame+1))
   label(sub(beats,'[data-input]'),'INPUT  '+start[8]+' → '+s[8])
   many(beats,'[data-order]').forEach((e,j)=>{
     e.classList.toggle('ready',frame===j);e.classList.toggle('past',frame>j)
     label(sub(e,'.bit'),String(order[j]))
     label(sub(e,'.swap'),frames[j][order[j]]+' → '+frames[j+1][order[j]])
   })
   label(button(beats,'advance'),frame===4?'Next turn':'Next gate')
   let msg=frame===0?'IN shows the new input. Only gate '+order[0]+' can change.':
     frame===4?'Four changes. The ring settles at '+output(s)+'. '+(phase===3?'Four turns bring us back to 00.':'That completes one quarter turn.'):
     'Gate '+order[frame-1]+' changed. Only gate '+order[frame]+' can change next.'
   status(beats,msg)
   label(sub(beats,'title'),'Turn '+(phase+1)+'. Gate order '+order.join(', ')+'. '+msg)
   beats.dataset.frame=frame;beats.dataset.turn=phase+1
 }
 function next(){
   if(frame===4){phase=(phase+1)%4;frame=0}else frame++
   show()
 }
 function play(){
   next()
   if(frame===4)stop(beats)
   else {label(button(beats,'play'),'Pause');later(beats,play,pace())}
 }
 button(beats,'play').onclick=()=>{
   if(timers.has(beats)){stop(beats);return}
   if(frame===4)next()
   label(button(beats,'play'),'Pause')
   later(beats,play,pace())
 }
 button(beats,'advance').onclick=()=>{stop(beats);next()}
 button(beats,'reset').onclick=()=>{stop(beats);phase=0;frame=0;show()}
 show();reveal(beats)
 // The second input reversal is deliberately early. Both rings receive the same response.
 const fork=flip(change(flip(initial),0))
 const finish=[fork,change(fork,2)]
 finish.push(flip(finish[1]),change(flip(finish[1]),3))
 finish.push(change(finish[3],5))
 function pair(mode,k=0){
   stop(together)
   const ending=mode==='finish',undo=mode==='undo'
   const s=undo?change(fork,0):ending?finish[k]:fork
   const text=undo?'Gate 0 undoes the first change. Both rings settle back at 00.':
    ending?['Starting at the early reversal.','Gate 2 changes on both rings.','Reverse both inputs once more.','Gate 3 changes. The output bits have turned, but gate 5 can still change.','Gate 5 settles both rings at 10. This quarter turn took seven updates instead of five.'][k]:
    'Both rings show 00. The gold outlines mark the two gates that can respond.'
   draw(together,s,undo?0:ending?[null,2,null,3,5][k]:null)
   status(together,text);label(sub(together,'title'),text)
   sharedPlot(undo?[fork,s]:ending?finish.slice(0,k+1):[fork]);together.dataset.mode=mode;together.dataset.frame=k
   for(const a of ['undo','finish'])button(together,a).setAttribute('aria-pressed',String(mode===a))
   if(ending&&k<4)later(together,()=>pair(mode,k+1),850)
 }
 function goPair(action){pair(action,action==='finish'?(reduce.matches?4:1):0)}
 for(const a of ['undo','finish','reset'])button(together,a).onclick=()=>goPair(a)
 goPair('reset');reveal(together)
 function signal(changed,at){
   stop(arms)
   arms.dataset.shift=String(changed);arms.dataset.frame=at
   arms.classList.toggle('turned',changed&&at>=3)
   arms.classList.toggle('reached',at===6);arms.classList.toggle('arriving',at===3)
   for(const a of ['plain','twist'])button(arms,a).setAttribute('aria-pressed',String((a==='twist')===changed))
   label(sub(arms,'[data-frame-no]'),'UPDATE  '+at)
   label(sub(arms,'[data-signal]'),at===6?(changed?'Signal':'Dark'):at===3?'At the link':'Start')
   const msg=at===6?(changed?'The upper link turned one contribution. The two no longer cancel. The detector registers a signal.':'The two contributions cancel at the detector. The reading is zero.'):at===3?(changed?'One link rotates the passing signal by a quarter turn.':'Both links pass the signals unchanged.'):'Start with the same preparation and the same detector.'
   status(arms,msg);label(sub(arms,'title'),msg)
   if(at<6&&!reduce.matches)later(arms,()=>signal(changed,at+3),at===0?370:1230)
 }
 function send(changed){signal(changed,reduce.matches?6:0)}
 button(arms,'plain').onclick=()=>send(false)
 button(arms,'twist').onclick=()=>send(true)
 button(arms,'replay').onclick=()=>{if(reduce.matches)signal(arms.dataset.shift==='true',(+arms.dataset.frame+3)%9);else send(arms.dataset.shift==='true')}
 if(reduce.matches)label(button(arms,'replay'),'Step')
 signal(false,6);reveal(arms)
 beatClock.start(()=>button(beats,'play').onclick())
 pairClock.start(()=>{
   pair('undo')
   pairClock.later(()=>{if(pairClock.handsOff())pair('finish',0)},2200)
 })
 linkClock.start(()=>{
   send(false)
   linkClock.later(()=>{if(linkClock.handsOff())send(true)},3500)
 })
})()


// Compare the two readings at rest. While a lap is underway the arrow has left the reference.
;(() => {
'use strict'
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



const reduce=matchMedia('(prefers-reduced-motion: reduce)')
const clamp=x=>Math.max(0,Math.min(1,x))
const ease=x=>x*x*(3-2*x)
const notes=[
 ['Inside what? We need a boundary before we can answer.','Now we can answer. The point is outside the circle.'],
 ['Outside. Watch the gold point cross the circle.','Crossing. The point is inside. We draw one mark.','Uncrossing. We’re back outside. The marks cancel.','Inside again, just as after the first crossing.','Outside. Four crossings, but only two possible answers.'],
 ['Outside (+). Remember the arrow’s direction.','Inside (−). Same place, opposite direction.','Outside (+). The original direction returns.','Inside (−), just as after the first lap.','Outside (+). Four laps, just like four crossings.']
]
const root=document.getElementById('walkthrough')
for(const panel of root.querySelectorAll('.first-board[data-scene]')){
 const kind=Number(panel.dataset.scene),stage=panel.closest('section')
 const q=s=>panel.querySelector(s)
 const play=q('.first-play'),reset=q('.first-reset'),note=q('figcaption'),items=[...panel.querySelectorAll('.first-states li')]
 const canvas=q('canvas'),point=q('.first-dot'),circle=q('.first-line'),pencil=q('.first-nib')
 const run=q('.first-run'),last=notes[kind].length-1
 let current=0,series=false,rest=0,paused=false
 const action=run||play
 const local=APFReader.scene(panel)
 const chart=kind===0?null:APFReader.waveform(panel,note,kind===1?'Side after each crossing':'Side after each lap','Inside','Outside',4)
 local.start(()=>start(!!run))
 let at=0,goal=0,ticket=0,playing=false,model=null,width=0
 function paint(v){
   at=v
   if(kind===0){
     circle.setAttribute('stroke-dasharray','1 1')
     circle.setAttribute('stroke-dashoffset',1-v)
     q('.first-fill').setAttribute('opacity',clamp(v*3-2))
     q('.first-labels').setAttribute('opacity',clamp(v*6-5))
     const a=(v-.25)*2*Math.PI
     pencil.setAttribute('opacity',v>0&&v<1?'1':'0')
     pencil.setAttribute('transform','translate('+(265+80*Math.cos(a))+' '+(102+80*Math.sin(a))+')')
   }else if(kind===1){
     const x=89+176*(1-Math.abs(1-v%2))
     point.setAttribute('transform','translate('+x+' 102)')
     circle.setAttribute('stroke-width',2.5+3*clamp(1-Math.abs(x-185)/19))
   }else if(model){
     // Reuse the same two-lap renderer, preserving the two end-of-lap poses.
     model.paint(v>2?v-2:v)
   }
 }
 function redraw(){
   if(!canvas||canvas.clientWidth===0)return
   if(!model)model=ribbon(canvas)
   if(width!==canvas.clientWidth){
     width=canvas.clientWidth;model.bake(true)
   }
   paint(at)
 }
 function stop(){
   local.cancel(ticket);local.cancel(rest);rest=0
   playing=paused=series=false
 }
 function record(n){
   current=goal=n;paint(n)
   panel.dataset.frame=n
   if(chart)chart(Array.from({length:n+1},(_,j)=>j%2))
   items.forEach((it,j)=>{
     it.classList.toggle('unseen',j>n)
     if(j===n)it.setAttribute('aria-current','step')
     else it.removeAttribute('aria-current')
     it.setAttribute('aria-label',it.dataset.label+'. '+(j>n?'To discover':it.dataset.reading))
   })
   note.textContent=notes[kind][n]
 }
 function settled(n){
   stop();record(n)
   action.textContent=run?(n===last?'Replay':n?'Continue':'Play all'):(n?'Draw again':'Draw a circle')
 }
 function pause(){
   if(!playing)return
   const mode=series;stop();series=mode;paused=true
   action.textContent='Resume'
 }
 function arrived(){
   if(!series||goal===last){settled(goal);return}
   record(goal)
   rest=local.later(advance,kind===1&&goal<=2?2350:reduce.matches?1650:1350)
 }
 function advance(){
   rest=0
   if(goal===current)goal=current+1
   if(reduce.matches){arrived();return}
   const from=at,begin=local.now(),duration=[1080,1150,3250][kind]*(goal-from)
   if(kind)note.textContent=kind===1?['','Crossing into the circle…','Crossing back out…','What if we cross again?','Crossing back out once more…'][goal]:'Lap '+goal+' of 4. Watch for the return to the gold ticks.'
   items.forEach(it=>it.removeAttribute('aria-current'))
   const frame=now=>{
     if(!playing)return
     const p=clamp((now-begin)/duration)
     if(p>=1){arrived();return}
     paint(from+(goal-from)*ease(p))
     ticket=local.frame(frame)
   }
   ticket=local.frame(frame)
 }
 function start(all){
   if(current===last)settled(0)
   redraw()
   playing=true;paused=false;series=all
   action.textContent='Pause'
   advance()
 }
 action.onclick=()=>{
   if(playing){pause();return}
   start(paused?series:!!run)
 }
 if(run)play.onclick=()=>{
   if(playing||paused){settled(Math.min(last,current+1));return}
   start(false)
 }
 reset.onclick=()=>settled(0)
 settled(0)
 q('.first-controls').hidden=false
 if(canvas){
    if('ResizeObserver' in window)new ResizeObserver(redraw).observe(canvas)
    else window.addEventListener('resize',redraw)
    redraw()
 }
 window.addEventListener('beforeprint',()=>{if(playing||paused)settled(goal);redraw()})
}
})()


// The scale belongs to this diagram. The ruler compares centers in units of one diameter.
;(()=>{
'use strict'
const parent=document.querySelector('#two-circles')
const field=parent.querySelector('.distance-board')
const local=APFReader.scene(field)
const get=q=>field.querySelector(q)
const A=get('#circle-a'),B=get('#circle-b'),ca=get('.pair-sky'),cb=get('.pair-sea')
const aDot=A.querySelector('use'),bDot=B.querySelector('use')
const leftName=A.querySelector('text'),rightName=B.querySelector('text')
const plane=get('.distance-plane'),rule=get('#distance-steps'),slider=get('#slide-b')
const control=get('.first-play'),reset=get('.first-reset'),veil=get('.pair-veil')
const msg=get('#distance-note'),num=get('.pair-number'),moves=get('.pair-slider')
const reduce=matchMedia('(prefers-reduced-motion: reduce)')
const clamp=x=>Math.max(0,Math.min(1,x)),ease=x=>x*x*(3-2*x)
const travel=(l,r,t)=>l+(r-l)*t
let space=25,left=64,hidden=false,phase='start',job=0,drag=null
const unit=72,span=()=>unit*space/10,amount=()=>(space/10).toFixed(1)+' diameters'
function pairAt(a,b,y){
 A.setAttribute('transform','translate('+a+' '+y+')')
 B.setAttribute('transform','translate('+b+' '+y+')')
}
function display(){
 pairAt(left,left+span(),91)
 const b=left+span()
 get('.pair-guides').setAttribute('d','M'+left+' 91V154 M'+b+' 91V154')
 let marks='M'+left+' 155H'+b+' M'+left+' 146V164 M'+b+' 146V164'
 for(let i=1;i*10<space;i++)marks+=' M'+(left+unit*i)+' 149V161'
 get('.pair-ruler').setAttribute('d',marks)
 num.setAttribute('x',Math.max(98,Math.min(302,left+span()/2)))
 num.textContent=amount()
 rule.setAttribute('opacity',hidden?0:1)
 rule.setAttribute('aria-hidden',String(hidden))
 slider.value=space
 slider.setAttribute('aria-valuetext',hidden?'Ruler hidden. Move circle B horizontally.':amount()+' between centers')
 plane.setAttribute('aria-label','Two equal circles, A and B. '+(hidden?'The ruler is hidden.':'Their centers are '+amount()+' apart.'))
}
function outline(t){
 const draw=ease(clamp(t/.55)),zoom=ease(clamp((t-.52)/.48)),fade=clamp((t-.84)/.16)
 const radius=travel(80,36,zoom)
 pairAt(travel(89,left,zoom),travel(265,left+span(),zoom),travel(102,91,zoom))
 for(const c of [ca,cb])c.setAttribute('r',radius)
 ca.setAttribute('stroke-dasharray','1 1')
 ca.setAttribute('stroke-dashoffset',1-draw)
 ca.setAttribute('fill-opacity',clamp((draw-.7)/.3))
 ca.setAttribute('stroke-opacity',draw===0?0:1)
 for(const item of [leftName,rightName,bDot,rule])item.setAttribute('opacity',fade)
 aDot.setAttribute('transform','scale('+travel(1.25,1,zoom)+')')
}
function stop(){local.cancel(job);job=0}
function animate(ms,frame,end){
 stop()
 if(reduce.matches){frame(1);end();return}
 const from=local.now()
 function tick(now){
  const p=clamp((now-from)/ms)
  frame(p)
  if(p===1){job=0;end()}else job=local.frame(tick)
 }
 job=local.frame(tick)
}
function ready(){
 stop()
 phase='pair';field.dataset.frame='1'
 outline(1);display()
 moves.hidden=false;veil.hidden=false
 control.textContent='Move both'
 control.removeAttribute('aria-disabled')
 msg.textContent='Drag B or use the slider. Then try moving both circles together.'
}
function clear(){
 stop()
 drag=null;left=64;space=25;hidden=false;phase='start';field.dataset.frame='0'
 field.classList.remove('dragging')
 outline(0);moves.hidden=true;veil.hidden=true
 veil.setAttribute('aria-pressed','false');veil.textContent='Hide ruler'
 slider.value=space
 control.textContent='Draw second circle'
 control.removeAttribute('aria-disabled')
 plane.setAttribute('aria-label','A single circle. A gold point lies just outside it to the left.')
 msg.textContent='The point is still outside the first circle. Give it a boundary of its own.'
}
function moveB(value){
 if(phase!=='pair')return
 stop()
 const next=Math.min(30,Math.max(11,Math.round(value)))
 if(space===next)return
 space=next;display()
 msg.textContent=hidden?'The circles still have positions on the page. How would you recover the distance?':'B moved. The distance changed. Both centers are still inside their own circles.'
}
function movePair(){
 const start=left,end=left<99?134:64
 msg.textContent=hidden?'Both circles moved together. Would the ruler give the same reading?':'Both centers moved the same amount. They’re still '+amount()+' apart.'
 animate(850,t=>{left=travel(start,end,ease(t));display()},()=>{left=end;display()})
}
function drawBoth(){
 if(phase==='pair')movePair()
 else if(phase==='start'){
   phase='drawing';control.setAttribute('aria-disabled','true')
   control.textContent='Drawing…'
   msg.textContent='We draw a second circle, then pull back to see the pair.'
   animate(1450,outline,ready)
 }
}
control.addEventListener('click',drawBoth)
local.start(()=>{drawBoth();local.later(()=>{if(local.handsOff()&&phase==='pair')movePair()},3250)})
reset.addEventListener('click',clear)
slider.addEventListener('input',()=>moveB(+slider.value))
veil.addEventListener('click',()=>{
 hidden=!hidden;display()
 veil.textContent=hidden?'Show ruler':'Hide ruler'
 veil.setAttribute('aria-pressed',String(hidden))
 msg.textContent=hidden?'Even without a ruler, the page holds the two positions for us.':'The centers are '+amount()+' apart. Each full interval is one circle wide.'
})
function x(ev){
 const xy=plane.createSVGPoint()
 xy.x=ev.clientX;xy.y=ev.clientY
 return xy.matrixTransform(plane.getScreenCTM().inverse()).x
}
const handle=get('.drag-b')
handle.addEventListener('pointerdown',ev=>{
 if(phase!=='pair'||!ev.isPrimary||ev.button!==0)return
 stop();handle.setPointerCapture(ev.pointerId)
 drag={id:ev.pointerId,from:x(ev),value:space}
 field.classList.add('dragging')
})
handle.addEventListener('pointermove',ev=>{
 if(drag&&drag.id===ev.pointerId)moveB(drag.value+10*(x(ev)-drag.from)/unit)
})
function release(ev){
 if(drag&&drag.id===ev.pointerId){drag=null;field.classList.remove('dragging')}
}
for(const event of ['lostpointercapture','pointercancel','pointerup'])handle.addEventListener(event,release)
get('.first-controls').hidden=false
clear()
window.addEventListener('beforeprint',ready)
new MutationObserver(()=>{
 if(!parent.getClientRects().length&&phase==='drawing')ready()
}).observe(parent,{attributes:true,attributeFilter:['class']})
})()

;(()=>{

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
const lesson=document.getElementById('lab-occupant')
const $=s=>lesson.querySelector(s)
const reduced=matchMedia('(prefers-reduced-motion: reduce)')
const grid=$('.diagram svg')
const gridParts=['.site-dot','.station','.eight','.ring-label'].map(s=>grid.querySelector(s))
const siteClock=APFReader.scene(lesson.querySelector('.map'))
siteClock.start(()=>{
  if(reduced.matches)return
  const start=siteClock.now(),ring=$('.ring-line')
  function reveal(t){
    const age=t-start
    gridParts.forEach((part,index)=>part.style.opacity=Math.min(1,Math.max(0,(age-[0,120,750,1160][index])/490)))
    ring.style.strokeDashoffset=120*Math.max(0,1-Math.max(0,age-580)/790)
    if(age<1650)siteClock.frame(reveal)
  }
  siteClock.frame(reveal)
})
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

const compare=lesson.querySelector('#compare-loops')
const local=APFReader.scene(compare)
const chart=APFReader.waveform(compare,compare.querySelector('.transport'),'Direction at each return','Reversed','Same',2)
local.start(()=>advance())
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
 chart(Array.from({length:Math.floor(lap)+1},(_,j)=>twist?j%2:0))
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
function halt(){running=false;local.cancel(job);job=0}
function jump(n){halt();lap=n;paint()}
function resetAll(){visited=0;jump(0)}
function advance(){
 if(running){halt();setUI();return}
 if(lap===2){visited=0;lap=0}
 const to=Math.floor(lap)+1
 if(reduced.matches){jump(to);return}
 running=true
 lastFrame=local.now()
 function tick(now){
  if(!running)return
  const dt=Math.max(0,Math.min(85,now-lastFrame))
  lastFrame=now
  // Slow at the front twist and at each comparison, so direction is visible.
  const f=lap%1,ratio=twist && f>.842 && f<.94 ? .30 : 1
  const v=ratio*(slow ? .5 : 1)/4050
  lap=Math.min(to,lap+dt*v)
  if(lap===to){
    halt();paint()
    if(lap===1&&local.handsOff())local.later(()=>{if(local.handsOff())advance()},1800)
    return
  }
  paint()
  job=local.frame(tick)
 }
 paint();job=local.frame(tick)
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
reduced.addEventListener('change',()=>{halt();setUI()})
function resize(){if(canvas.clientWidth&&canvas.clientWidth!==lastWidth){lastWidth=canvas.clientWidth;model.bake(twist);paint()}}
if('ResizeObserver' in window)new ResizeObserver(resize).observe(canvas)
else window.addEventListener('resize',resize)
setUI()
})()

;

(() => {
'use strict'
const scene=document.getElementById('lab-crossing')
if(!scene)return
const by=id=>document.getElementById('cx-'+id)
const view=document.getElementById('crossing-demo')
const local=APFReader.scene(view),compClock=APFReader.scene(scene.querySelector('.cx-compare-grid'))
const chart=APFReader.waveform(view,view.querySelector('.cx-stops'),'Value by crossing','Marked','Unmarked',2)
local.start(go)
compClock.start(()=>by('arrange').onclick())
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
 chart([0,1,0].slice(0,n+1))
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
function stop(){local.cancel(frame);running=false;frame=0}
function jump(x){stop();answer=null;t=x;paint(true)}
function go(){
 if(running){stop();paint(true);return}
 if(t===2000){t=0;answer=null}
 const to=t<1000?1000:2000,from=t
 
 if(media.matches){t=to;paint(true);return}
 running=true
 let elapsed=0,last=local.now()
 const duration=Math.max(260,(to-from)*2.48)
 function step(now){
  if(!running)return
  elapsed+=Math.max(0,Math.min(85,now-last))*rate
  last=now
  const f=clamp(elapsed/duration)
  t=f===1?to:Math.min(to-1,Math.max(from+1,Math.round(from+(to-from)*(.5-.5*Math.cos(Math.PI*f)))))
  if(f>=1)stop()
  paint()
  if(running)frame=local.frame(step)
 }
 paint()
 frame=local.frame(step)
}
function halt(){if(running){stop();paint(true)}}
play.onclick=go
by('reset').onclick=()=>jump(0)
by('slow').onclick=()=>{rate=rate===1 ? .5 : 1;set(by('slow'),'aria-pressed',rate===.5)}
slider.onpointerdown=halt
slider.oninput=()=>jump(+slider.value)
for(const b of modes)b.onclick=()=>{if(mode===+b.dataset.boundaries-1)return;stop();mode=+b.dataset.boundaries-1;answer=null;paint(true)}
for(const b of stops)b.onclick=()=>{jump(+b.dataset.cx*1000);}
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
 compClock.cancel(animation);animation=0
 comparison=beside?1:0
 arrange(comparison)
 txt(by('pair-title'),beside?'Two marks side by side reduce to one mark.':'Nested marks simplify to a blank.')
 txt(by('pair-say'),beside?'Calling · Two marks side by side give one mark.':'Crossing · Two nested marks give a blank.')
}
by('arrange').onclick=()=>{
 compClock.cancel(animation)
 const from=comparison
 beside=!beside
 txt(by('arrange'),beside?'Nest the marks again':'Move the marks side by side')
 if(media.matches){comparisonDone();return}
 const start=compClock.now()
 function update(now){
  const f=clamp((now-start)/690),a=f*f*(3-2*f)
  comparison=from+((beside?1:0)-from)*a
  arrange(comparison)
  if(f<1)animation=compClock.frame(update);else comparisonDone()
 }
 animation=compClock.frame(update)
}
media.addEventListener('change',()=>{stop();comparisonDone();paint(true)})
paint(true)
scene.classList.add('cx-on')
})()


;

(() => {
'use strict'
const section=document.getElementById('lab-re-entry')
if(!section)return
const el=id=>document.getElementById('re-'+id)
const media=matchMedia('(prefers-reduced-motion: reduce)')
const diagram=section.querySelector('.re-diagram')
const seedButtons=[...section.querySelectorAll('[data-re-seed]')]
const trace=el('trace'),action=el('action'),play=el('play'),demo=el('demo')
const local=APFReader.scene(demo)
const wave=APFReader.waveform(demo,demo.querySelector('.re-history'),'Input waveform','Marked','Unmarked',5)
local.start(()=>launch(true))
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
 wave(Array.from({length:n+1},(_,j)=>Number(at(j))))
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
 local.cancel(frame)
 local.cancel(pending)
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
function arrive(){
 progress=0;part++
 if(!automatic||part>=10){freeze();render();return}
 waiting=true
 render()
 pending=local.later(advance,media.matches?1400:part%2?880:730)
}
function draw(now){
 if(!playing)return
 const duration=pace()
 progress=duration?Math.min(1,progress+Math.min(85,Math.max(0,now-previous))/duration):1
 previous=now
 if(progress>=1){arrive();return}
 move()
 frame=local.frame(draw)
}
function advance(){
 if(!playing||part>=10)return
 waiting=false
 if(media.matches){arrive();return}
 previous=local.now()
 frame=local.frame(draw)
}
function launch(auto){
 
 if(part===10)jump(0)
 playing=true;automatic=auto
 controls()
 advance()
}
action.onclick=()=>{
 if(playing&&automatic){
  automatic=false
  controls()
  if(waiting){local.cancel(pending);advance()}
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
media.addEventListener('change',()=>{freeze();progress=0;render()})
render()
section.classList.add('re-on')
})()

;

(() => {
'use strict'
const scene=document.getElementById('lab-ring')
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
const local=APFReader.scene(demo)
local.start(()=>play.onclick())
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
   const focus=q>.06&&!knock?changed:previous
   const stage=knock&&q>0?'side':q>0?(read>0?'read':'feed'):'ready'
   set(svg,'data-phase',stage)
   if(!pair)for(const n of nodes)visible(n.halo,previous.includes(n.i))
   for(const g of gates){
     const {i,shell,marker,inputs}=g
     const featured=pair?primary(i):!focus.length||focus.includes(i)
     const live=scene!==3||featured
     const alpha=live?1:.17
     const bright=live&&reading
     set(shell,'stroke',bright?'#e4f8ff':blue)
     set(shell,'stroke-width',bright?3:1.9)
     for(const a of inputs){
       const on=a.active&&moving&&(live||focus.length!==1)
       visible(a.pulse.a,on)
       if(!a.active)continue
       const highlight=live||a.src===8&&focus[0]===8
       set(a.wire,'opacity',highlight?(moving?1:.94):.21)
       set(a.wire,'stroke-width',highlight?3.1:1.35)
       if(!on)continue
       const t=feed*feed*(3-2*feed)
       const at=a.path.getPointAtLength(a.length*t)
       set(a.pulse.a,'opacity',highlight?1:.12)
       set(a.pulse.a,'transform','translate('+pt(at.x,at.y)+') scale('+g.scale+')')
     }
     visible(marker.a,g.active&&reading&&(live||focus.length!==1))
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
// The edge of a drive change is shown at a cut, not counted as a fifth ring update.
const series=[8,0,1,2,3,4,5,6,7]
const chart=get('plot')
const tickAt=n=>mode?n:n-Math.floor((n+4)/5)
let W=720,left=40,right=688,pitch=34,top=27,base=320,traces=[],cursor,rows=[],groups=[]
const X=n=>left+(right-left)*tickAt(n)/(mode?8:16)
const Y=(r,v)=>top+pitch*r+(v?0:pitch*.49)
const traceColor=i=>i===8?gold:i===3?mint:i===7?sky:'#b1c8db'
function grid(){
 const bg=get('grid'),front=get('head')
 for(const node of [bg,front,get('traces')])node.replaceChildren()
 W=Math.round(Math.max(260,chart.getBoundingClientRect().width||640))
 const small=W<510
 pitch=small?28:33;top=small?12:16;left=small?24:38;right=W-(small?18:27);base=top+pitch*8.5+8
 set(chart,'viewBox','0 0 '+W+' '+(base+27))
 groups=[]
 if(!mode)for(let g=0;g<4;g++)groups.push(draw(bg,'rect',{x:X(g*5),y:2,width:X(5)-X(0),height:base,fill:gold,opacity:0}))
 for(let j=0;j<=(mode?8:16);j++){
   const x=left+(right-left)*j/(mode?8:16),major=j%(mode?2:4)===0
   draw(bg,'path',{d:'M'+x+' 3V'+base,stroke:major?'#48657c':'#263f53','stroke-width':major?1.2:.8})
   if(major)draw(bg,'text',{x,y:base+19,style:'font-size:14px;fill:#c7d9e8'},mode?j:'ABCD'[(j/4)%4]+' · '+j)
 }
 cursor=draw(front,'path',{stroke:'#e9f7ff','stroke-width':1.2,opacity:.73})
 rows=[]
 traces=series.map((index,r)=>{
   const tone=traceColor(index),y=Y(r,1)-pitch*.23
   const strip=draw(bg,'rect',{x:0,y,width:W,height:pitch*.96,fill:gold,opacity:0,rx:4})
   rows.push(strip)
   for(const bit of [0,1])draw(bg,'path',{d:'M'+left+' '+Y(r,bit)+'H'+right,stroke:'#344c62','stroke-dasharray':'2.5 4'})
   draw(bg,'text',{x:left/2-1,y:Y(r,1)+pitch*.25+5,style:'fill:'+tone+';font-size:'+(index===8?20:16)+'px',class:index===8?'rg-italic':'rg-series'},label(index))
   // A faint preview keeps the entire run available when the page first comes into view.
   let guide='M'+X(0)+' '+Y(r,frames[0].s[index])
   for(let i=1;i<=end();i++)guide+='H'+X(i)+'V'+Y(r,frames[i].s[index])
   draw(bg,'path',{d:guide,stroke:tone,'stroke-width':1.6,fill:'none',opacity:.23})
   const line=draw(get('traces'),'path',{fill:'none',stroke:tone,'stroke-width':index===3||index===7||index===8?2.9:2.15,'stroke-linejoin':'round','stroke-linecap':'round','data-signal':index})
   const dot=draw(front,'circle',{r:4.4,stroke:tone,'stroke-width':2.2,'data-channel':index})
   return {line,dot,index,row:r,tone}
 })
 get('axis').textContent=mode?'Ring updates':'Settled state · update'
}
function plot(p){
 const x=X(k)+(k<end()?p*(X(k+1)-X(k)):0)
 set(cursor,'d','M'+x+' 3V'+base)
 for(const t of traces){
   const {index,row}=t,bit=frames[k].s[index],y=Y(row,bit)
   let d='M'+X(0)+' '+Y(row,frames[0].s[index])
   for(let i=1;i<=k;i++){
     d+='H'+X(i)
     if(frames[i].s[index]!==frames[i-1].s[index])d+='V'+Y(row,frames[i].s[index])
   }
   set(t.line,'d',d+'H'+x)
   set(t.dot,'cx',x);set(t.dot,'cy',y);set(t.dot,'fill',bit?t.tone:ink)
 }
}
const commentary=[
 ['Start with the ring at rest.','The center and both outputs, 3 and 7, are marked. Look at the two paths leaving a.'],
 ['Clear the center.','Both 0 and 4 see the change. But 7 is high, so 0 stays low. Only 4 now has two clear inputs.'],
 ['4 fills.','Both a and 6 were clear. Now 4 feeds 3 and 5. Watch 3, which was high.'],
 ['3 goes low.','The signal from 4 switches 3 off. That leaves both inputs to 2 clear.'],
 ['2 goes high.','With 0 and 3 both low, 2 fills. Its signal reaches 1 and returns to 3.'],
 ['1 goes low.','The ring settles at B. The output at 3 changed two updates before the rest of the ring settled.'],
 ['Mark the center.','This time 4 is high. Marking a will switch it off. Follow the other branch out of 4.'],
 ['4 goes low.','Both inputs to 5 are now clear. The next change takes a different path from the first flip.'],
 ['5 fills.','4 and 3 were low. The signal from 5 reaches the far side of the ring, at 7.'],
 ['7 goes low.','5 has switched off the second output. Now 6 sees two clear inputs.'],
 ['6 fills.','We reach C. The center is back where it began, but both outputs are the opposite of their starting values.'],
 ['Clear the center again.','Now 7 is low and 6 is high. The same change at a takes the other branch, through 0.'],
 ['0 fills.','Both a and 7 were clear. Now 0 sends a marked value to 1 and 2. Only 2 was high.'],
 ['2 goes low.','That frees 3. Its other input, 4, is already low.'],
 ['3 fills.','The first output is high again. Its signal reaches both 2 and 5.'],
 ['5 goes low.','The ring settles at D. Both inputs to the pair are now set by the rest of the ring.'],
 ['Mark the center again.','0 is high this time. Follow the last four changes back to A.'],
 ['0 goes low.','This leaves both 0 and 2 clear, so 1 can fill.'],
 ['1 fills.','The signal crosses the ring to 6. This long connection matters as much as the short ones.'],
 ['6 goes low.','Both inputs to 7 are now clear. One more update will restore the original pattern.'],
 ['7 fills. Back to A.','Four flips and sixteen updates restore every mark. The center has completed two cycles while each output has completed one.']
]
function describe(f){
 if(!mode)return commentary[k]
 if(mode===1)return [k?'Still B.':'Begin at B.','The center stays clear. Each output already agrees with its two inputs. Another update leaves all eight unchanged.']
 if(!k)return ['Begin with all eight clear.','The center is clear, just as in the fixed run. Now every gate reads two clear inputs.']
 return f.s[0]?['All eight fill.','Each gate now has at least one marked input. On the next update all eight go low.']:['All eight go low.','All inputs are clear again, so this pattern repeats. Compare the flat traces in Fixed point.']
}
function go(n){
 choose(0,n)
 const box=get('network').getBoundingClientRect()
 if(box.bottom<80||box.top< -40||box.top>innerHeight*.6)get('network').scrollIntoView({block:'start',behavior:'instant'})
}
const inspect=range(5).map(j=>{
 const b=document.createElement('button')
 b.type='button'
 b.onclick=()=>jump(Number(b.dataset.frame))
 get('first').append(b)
 return b
})
const fixed=run(0)
const visits=get('visits')
const key=document.createElement('div')
key.className='rg-row-key'
for(const x of ['State','a','3','7']){const cell=document.createElement('span');cell.textContent=x;key.append(cell)}
visits.append(key)
const pick=range(5).map(j=>{
 const b=document.createElement('button'),f=fixed[j*5]
 b.type='button';b.dataset.visit=j
 const title=document.createElement('span');title.textContent=f.state;b.append(title)
 for(const i of [8,3,7]){
   const lamp=document.createElement('span');lamp.className='rg-lamp'
   lamp.style.setProperty('--signal',colors(i));lamp.dataset.on=f.s[i];b.append(lamp)
 }
 set(b,'aria-label','State '+f.state+' after '+j+' flips. '+[8,3,7].map(i=>label(i)+' '+level(f.s[i])).join(', '))
 b.onclick=()=>go(j*5)
 visits.append(b);return b
})
// Trace only real edges of the observed run. A path is the order of changes.
const wires=[...get('wires').querySelectorAll('g[data-source][data-target]')]
let routeKey=''
function lightRoute(index){
 const key=mode+'-'+index
 if(routeKey===key)return
 routeKey=key
 const path=mode?[]:frames.slice(5*Math.max(0,Math.ceil(index/5)-1)+1,index+1).map(row=>row.changed[0])
 const dst=path.at(-1),src=path.at(-2)
 for(const wire of wires){
   const i=Number(wire.dataset.source),j=Number(wire.dataset.target)
   let level=''
   if(!mode){
    if(path.length<=1)level=i===8?'live':'dim'
    else if(dst===j)level=i===src?'live':'other'
    else if(path.some((mark,p)=>p&&mark===j&&path[p-1]===i))level='past'
    else level='dim'
   }
   wire.dataset.path=level
 }
}
chart.addEventListener('click',e=>{
 const r=chart.getBoundingClientRect()
 const at=Math.round(Math.max(0,Math.min(1,(e.clientX-r.left-left)/(right-left)))*(mode?8:16))
 const pos=mode?at:at===0?0:at+Math.ceil(at/4)
 jump(pos)
})
function showPath(f){
 const n=Math.max(0,Math.floor((k-1)/5)),start=5*n+1
 groups.forEach((g,j)=>set(g,'opacity',j===n ? .055 : 0))
 rows.forEach((row,j)=>set(row,'opacity',f.changed.includes(series[j]) ? .085 : 0))
 pick.forEach((b,j)=>set(b,'aria-pressed',!mode&&j*5===k))
 get('first').hidden=!!mode
 get('route-count').textContent=mode?'':(n+1)+' of 4'
 get('route-name').textContent=mode?'What each gate reads':'Order of changes'
 const detail=get('detail')
 detail.replaceChildren()
 if(!mode)inspect.forEach((b,j)=>{
    const index=start+j,id=frames[index].changed[0]
    b.dataset.frame=index;b.textContent=label(id)
    b.dataset.past=String(index<k)
    set(b,'aria-pressed',k===index)
    set(b,'aria-label',j===0?'Show input flip '+(n+1):'Show update '+j+', mark '+id)
 })
 function word(str){const t=document.createElement('span');t.textContent=str;detail.append(t)}
 function lamp(i,bit){
   const l=document.createElement('span')
   l.className='rg-dot';l.style.setProperty('--signal',colors(i));l.dataset.on=bit;l.textContent=label(i);detail.append(l)
 }
 if(!mode&&k&&f.phase){
   const d=f.changed[0],[x,y]=leads[d],prior=frames[k-1].s
   word('Read');lamp(x,prior[x]);lamp(y,prior[y]);word('gives');lamp(d,f.s[d])
 }else if(!mode){
   word('Input');lamp(8,f.s[8]);word('feeds');lamp(0,f.s[0]);lamp(4,f.s[4])
 }else{
   const prev=frames[Math.max(0,k-1)].s
   word('Read');lamp(0,prev[0]);lamp(3,prev[3]);word('gives');lamp(2,Number(!(prev[0]||prev[3])))
 }
}
if('ResizeObserver' in window)new ResizeObserver(()=>{if(Math.abs(chart.getBoundingClientRect().width-W)>.6){grid();showPath(frames[k]);plot(progress)}}).observe(chart)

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
 lightRoute(p>.08&&next?.phase?k+1:k)
 plot(p)
 slider.style.setProperty('--at',100*(k+p)/end()+'%')
}
function render(){
 const f=frames[k],{s,state,knock,phase}=f
 demo.dataset.frame=k;demo.dataset.mode=mode
 demo.dataset.pattern=s.join('')
 modes.forEach((b,i)=>set(b,'aria-pressed',i===mode))
 showPath(f)
 net.paint(s)
 const status=state?'Settled · '+state:mode===2?'Alternating':'Changing'
 const phaseText=mode?'Step '+k+' of 8':!k?'Start':('Flip '+knock+' · '+(phase?'Step '+phase+'/4':'Flip a'))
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
 local.cancel(request);request=0;playing=false;controls()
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
function tick(now){
 if(!playing)return
 const ms=frames[k+1].phase===0?2200:2060
 progress+=Math.min(100,Math.max(0,now-last))*rate/ms
 last=now
 if(progress>=1){
   k++;progress=0
   if(k===end())pause()
   render()
 }else if(!media.matches)motion()
 if(playing)request=local.frame(tick)
}
play.onclick=()=>{
 if(playing){pause();return}
 if(k===end())jump(0)
 
 playing=true;last=local.now()
 controls()
 request=local.frame(tick)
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
media.addEventListener('change',()=>{pause();progress=0;render()})
scene.classList.add('rg-on')
choose(0)
})()

;

(() => {
'use strict'
const section=document.getElementById('lab-turn')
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
const local=APFReader.scene(demo)
local.start(()=>runTo(false))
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
 if(!k)return ['Start at '+f.settled+'.','The diamond and gold point coincide. Play one turn to see where the pair goes.']
 if(f.settled){
  if(f.completed===1)return ['A quarter turn multiplies by i.','The ring settles at '+f.settled+'. The gold arc shows a quarter turn counterclockwise.']
  if(f.completed===2)return ['Two turns give −z.','Both signs have reversed. You’re across the origin from '+initial.settled+'.']
  if(f.completed===3)return ['Three turns give −iz.','You’re a quarter turn away from the start. Which output has to flip to get back?']
  return ['Four turns give z again.','The pair is back at '+initial.settled+', '+number(f.u,f.v)+'. Multiplying by i four times brings you home.']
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
   local.cancel(sweep.request)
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
 const from=local.now()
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
   else sweep.request=local.frame(animate)
 }
 animate(from)
}
function controls(){
 text(play.lastElementChild,running?'Pause':k===20?'Replay':p>0?'Resume':'Play')
 set(play.querySelector('path'),'d',running?'M3 2H7V16H3Z M11 2H15V16H11Z':'M4 2L16 9 4 16Z')
 text(knock,running&&goal<20?'Play all':'One turn')
 knock.title=running&&goal<20?'Continue through all four turns':k===20?'Restart and play one turn':'Run to the next settled reading'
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
   set(b,'aria-label',(i===0?'Start':i===1?'One turn':i+' turns')+', '+st.settled+', '+number(st.u,st.v))
   if(i===f.completed)set(b,'aria-current','step');else b.removeAttribute('aria-current')
 })
 const step=!k?'Start':('Turn '+f.knock+' · '+(f.phase===1?'Flip a':'Step '+(f.phase===0?4:f.phase-1)+'/4'))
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
 local.cancel(request);request=0;running=false;controls()
}
function jump(i){stop();p=0;k=Math.min(20,Math.max(0,i));render()}
function choose(i){start=i;frames=quarterTrace(i);jump(0)}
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
 if(running)request=local.frame(tick)
}
function runTo(single){
 if(k===20)jump(0)
 goal=single?(Math.floor(k/5)+1)*5:20
 if(running)return controls()
 
 if(single&&media.matches){jump(goal);return}
 running=true;prev=local.now();controls()
 request=local.frame(tick)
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
document.getElementById('zoom').addEventListener('toggle',()=>{if(document.getElementById('zoom').open)halt()})
media.addEventListener('change',()=>jump(k))
choose(0)
section.classList.add('tr-on')
})()

;

(() => {
'use strict'
const chapter=document.getElementById('lab-pair')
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
 function update(s,solo,driven=false){
  if(!solo){
   const next=step(s)
   // Both outputs read the same previous frame. The operator holds the two side inputs.
   if(driven){next[0]=s[0];next[4]=s[4]}
   return next
  }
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
const local=APFReader.scene(demo)
local.start(()=>launch(false,false))
const media=matchMedia('(prefers-reduced-motion: reduce)')
const tabs=[...demo.querySelectorAll('[data-pr-view]')]
const since=()=>local.now()
const ink='#102035',mint='#a7f4d6',sky='#90d0ff',gold='#f6d08d'
const side=i=>i===0||i===4
const tone=i=>i===8||mode===2&&side(i)?gold:i===2||i===7?sky:mint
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
 const pair=!!flip||prefix==='mem'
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
     return {...ring[i],x:210+81*k,y:210+84*k,r:23}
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
   const halo=disk(a,{fill:'none',stroke:tone(i),'stroke-width':1.5,opacity:.5})
   const isButton=!!flip&&(primary(i)||side(i))
   if(isButton){
     const toggle=()=>{if(a.getAttribute('role')==='button')flip(i)}
     a.addEventListener('click',toggle)
     a.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(!e.repeat)toggle()}})
   }
   const hit=disk(a,{fill:'transparent'})
   const focus=disk(a,{class:'pr-focus',stroke:'#fff','stroke-width':2,fill:'none',opacity:0})
   const rim=disk(a,{stroke:tone(i),'stroke-width':1.6,fill:'none',opacity:!pair&&(i===3||i===7)?1:0})
   const dot=disk(a,{stroke:tone(i),'stroke-width':2.6})
   const text=add(a,'text',{'text-anchor':'middle',class:i===8?(pair?'pr-side':'rg-a'):'','pointer-events':'none'},label(i))
   let action
   if(side(i)){
     set(a,'class','pr-port')
     const group=g(a,{'aria-hidden':'true',class:'pr-port-caption'})
     add(group,'rect',{x:i===0?-39:-158,y:-40,width:197,height:80,fill:'transparent'})
     action=add(group,'text',{x:i===0?34:-34,y:i===0?18:-6,'text-anchor':i===0?'start':'end',class:'pr-action'})
   }
   return {a,halo,hit,focus,rim,dot,text,i,isButton,action}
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
     return [q.x,q.y-sign*27,q.x,q.y-sign*34,p.x,p.y+sign*30,p.x,p.y+sign*15]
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
 function paint(s,manual=false,driven=false){
   for(const n of nodes){
     const {i,a}=n
     set(n.dot,'fill',s[i]?tone(i):ink)
     set(n.text,'fill',s[i]?ink:tone(i))
     set(a,'data-value',s[i])
     const enabled=n.isButton&&manual&&(primary(i)||driven)
     if(side(i)){
       set(n.dot,'stroke',tone(i));set(n.halo,'stroke',tone(i))
       n.action.parentNode.style.display=enabled?'':'none'
       if(enabled)txt(n.action,s[i]?'Tap to clear':'Tap to mark')
     }
     if(enabled){
       set(a,'role','button');set(a,'tabindex',0)
       set(a,'aria-pressed',!!s[i])
       set(a,'aria-label',side(i)?'Input '+i+' for output '+(i===0?2:3):'Flip mark '+i+', currently '+(s[i]?'marked':'unmarked'))
     }else if(n.isButton){
       for(const attr of ['role','aria-pressed','aria-label','tabindex'])a.removeAttribute(attr)
     }
     if(pair)visible(n.halo,enabled)
   }
   for(const g of gates)for(const a of g.inputs){
     set(a.pin,'stroke',tone(a.src))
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
// The lights follow the committed state, never the in-flight input dots.
function paintLevels(){
 txt(id('rule'),mode<2?'Flip value':'Read both')
 txt(id('lamp2'),mode?'2':'In')
 for(const i of [2,3])set(id('lamp'+i),'data-value',s[i])
 const state=mode?'Output 2 is '+value(s[2])+'. Output 3 is '+value(s[3])+'.':'Input is '+value(s[2])+'.'
 set(id('levels'),'aria-label',state)
 const rule=mode<2?'A dashed blue arrow flips the value.':'A dashed blue arrow gives a marked output only when both inputs are unmarked.'
 const inputText=mode===2?'Input 0 is '+value(s[0])+'. Input 4 is '+value(s[4])+'. Each stays set until you change it, reset or leave this view. ':''
 txt(id('description'),inputText+state+' Solid gold arrows pass values unchanged. '+rule)
}
function paintNodes(){
 net.paint(s,!!mode,mode===2)
 for(const i of [2,3]){
   id('flip'+i).querySelector('i').classList.toggle('pr-fill',!!s[i])
   set(id('flip'+i),'aria-label','Flip mark '+i+', currently '+value(s[i]))
 }
 id('flip2').hidden=id('flip3').hidden=!mode
 id('seed').hidden=!!mode
 txt(id('seed').lastElementChild,seed?'Start unmarked':'Start marked')
 id('seed').querySelector('i').classList.toggle('pr-fill',!seed)
 if(!mode)single(0)
 txt(id('name'),mode===2?'Set inputs 0 and 4 or flip outputs 2 and 3':mode?'Change either of the two marks':'A mark with a feedback loop')
 paintLevels()
}
const N=8,X=i=>43+358*(i/N)
const Y=(i,v)=>i===0?(v?-80:-52):i===4?(v?-32:-4):i===2?(v?17:58):(v?90:131)
let bands=[]
function graph(){
 const bg=id('scaffold'),layer=id('lines')
 bg.replaceChildren();layer.replaceChildren()
 set(id('plot'),'viewBox',mode===2?'0 -93 420 241':'0 0 420 148')
 if(!mode){
   txt(id('trace-title'),'Inputs by step')
   for(const y of [21,98])draw(bg,'path',{d:'M25 '+y+'H394',stroke:'#3d566a','stroke-dasharray':'3 4'})
   for(let j=0;j<6;j++)draw(bg,'path',{d:'M'+(25+j*73.8)+' 10V108',stroke:'#304960'})
   return
 }
 for(let j=0;j<=N;j++)draw(bg,'path',{d:'M'+X(j)+(mode===2?' -90V143':' 5V143'),stroke:'#2e465e','stroke-width':1})
 bands=(mode===2?[0,4,2,3]:[2,3]).map(i=>{
  for(const v of [0,1])draw(bg,'path',{d:'M43 '+Y(i,v)+'H401',stroke:'#3d566a','stroke-dasharray':'3 4'})
  draw(bg,'text',{x:17,y:(Y(i,1)+Y(i,0))/2+6,fill:tone(i)},i)
  const path=draw(layer,'path',{'data-trace':i,stroke:tone(i),'stroke-width':side(i)?2.8:3.5,fill:'none','stroke-linejoin':'round','stroke-linecap':'round'})
  const dot=draw(layer,'circle',{'data-trace':i,r:side(i)?5.8:6.5,stroke:tone(i),'stroke-width':2.6})
  return {path,dot,i}
 })
 txt(id('trace-title'),mode===2?'Inputs 0 and 4 and outputs 2 and 3 by step':'Recent values of the two marks')
 txt(id('trace-desc'),(mode===2?'Gold traces show inputs 0 and 4. Blue and green show outputs 2 and 3. ':'')+'High means marked, low means unmarked. Dashed gold lines record manual changes.')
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
   if(item.manual)set(tick,'d','M'+X(j-offset)+(mode===2?' -90V144':' 4V144'))
 })
}
function record(manual){
 history.push({bits:s.slice(),manual,single:mode===0})
 if(history.length>N+1)history.shift()
 const g=id('edits');g.replaceChildren()
 history.forEach(()=>draw(g,'path',{stroke:gold,'stroke-width':2,'stroke-dasharray':'4 3'}))
}
function resetHistory(){steps=0;edited=-1;history=[];record(false)}
function outcome(){
 if(!mode)return 'single'
 if(mode===2&&(s[0]||s[4])){
   const next=model.update(s,false,true)
   return next[2]===s[2]&&next[3]===s[3]?'holds':'settling'
 }
 return s[2]===s[3]?'alternates':'holds'
}
function inputStory(){
 const hold=outcome()==='holds'
 if(s[0]&&s[4]){
   return hold?['Both outputs stay low.','Clear 0 and 4 before the next step to restart the oscillation.']:
     ['Both inputs are marked.','On the next step, both outputs go low. They stay there while both inputs are marked.']
 }
 if(s[0]||s[4]){
   const [i,x,y]=s[0]?[0,2,3]:[4,3,2]
   return hold?[i+' keeps '+x+' low.',y+' stays high. Clear '+i+' and see if the pair remembers.']:
     [i+' is marked.',x+' will be low on the next step. With the other input clear, '+y+' settles high.']
 }
 return hold?['Both inputs are clear.','The pair holds opposite values. Tap 2 or 3 to make the outputs alternate again.']:
   ['Try the gold inputs.','Tap 0 or 4. Each stays as you set it. Watch the blue and green traces on the next step.']
}
function explanation(){
 const equal=s[2]===s[3]
 if(mode===0)return [s[2]?'Marked in, unmarked out.':'Unmarked in, marked out.','The dashed arrow flips the value. The solid arrow brings it back unchanged.']
 if(mode===2)return inputStory()
 if(history.some(h=>h.single)&&history.at(-2)?.single)return ['A second mark joins.','Both start with the same value. Follow the solid arrows, then watch the two dashed crossings.']
 if(!steps&&edited===-1&&equal)return ['Start them alike.','Watch the lights move together. Tap 2 or 3 to start them on opposite levels.']
 if(equal)return [edited>=0?'You flipped '+edited+'.':'Both change together.',s[2]?'Both lights are marked. On the next step they’ll drop to unmarked.':'Both lights are unmarked. On the next step they’ll rise to marked.']
 const x=s[2]?2:3,y=x===2?3:2
 return [edited>=0?'You flipped '+edited+'.':'Both values hold.',x+' stays marked and '+y+' stays unmarked. Each already shows the opposite of its partner.']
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
 demo.dataset.outcome=outcome()
 tabs.forEach((b,i)=>set(b,'aria-pressed',mode===i))
 txt(id('key'),mode?'Your flip':'Input by step')
 txt(id('expand').firstChild,['Add a mark','Add inputs','Back to pair'][mode])
 txt(id('counter'),'Step '+steps)
 txt(id('outcome'),{single:'One mark alternates',alternates:'Pair alternates',settling:'Pair settling',holds:'Pair holds'}[demo.dataset.outcome])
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
 local.cancel(frame);frame=0;run=false;once=false
 controls()
}
function settleDiagram(){
 if(morph){local.cancel(morph);morph=0;geometry(mode,mode,1)}
}
function choose(next){
 if(next===mode)return
 const old=mode,playing=run&&!once
 pause();settleDiagram();p=0;motion()
 // Return 0 and 4 to the ring's own values when leaving the experiment.
 if(old===2&&(s[0]||s[4])){
   s=s.slice();s[0]=s[4]=0
   history.at(-1).bits=s.slice()
   edited=-1
 }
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
   if(u<1)morph=local.frame(move)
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
 if(!mode||side(i)&&mode!==2)return
 const resume=run&&!once
 settleDiagram();pause()
 p=0;edited=i;s=model.flip(s,i)
 if(side(i)){
   // Editing the driving signals at this cut does not run either output.
   const last=history.at(-1)
   last.bits[i]=s[i];last.manual=true
 }else record(true)
 render();motion()
 if(resume)launch(false,false)
}
function takeStep(){
 s=model.update(s,!mode,mode===2)
 steps++;p=0;edited=-1
 record(false)
 if(once||(local.handsOff()&&steps>=6))pause()
 render();motion()
}
function tick(now){
 if(!run)return
 p+=Math.min(92,Math.max(0,now-previous))*rate/(media.matches?1500:mode?1970:2830)
 previous=now
 if(p>=1)takeStep()
 else if(!media.matches)motion()
 if(run)frame=local.frame(tick)
}
function launch(single,bring=true){
 settleDiagram()
 once=single
 
 if(run){controls();return}
 if(media.matches&&single){takeStep();return}
 run=true;previous=since()
 controls();frame=local.frame(tick)
}
play.onclick=()=>{if(run)pause();else launch(false)}
advance.onclick=()=>launch(true)
id('reset').onclick=()=>{seed=1;reset()}
id('seed').onclick=()=>{seed=1-seed;reset()}
id('slow').onclick=()=>{rate=rate===1 ? .5 : 1;controls()}
tabs.forEach((b,i)=>b.onclick=()=>choose(i))
id('expand').onclick=()=>choose(mode===2?1:mode+1)
id('flip2').onclick=()=>flip(2)
id('flip3').onclick=()=>flip(3)
id('flip2').querySelector('i').classList.add('pr-blue')
for(const cell of chapter.querySelectorAll('[data-pr-case]')){
 const b=document.createElement('button')
 b.type='button';b.dataset.case=cell.dataset.prCase
 const [x,y]=b.dataset.case.split('').map(Number)
 set(b,'aria-label','Try mark 2 '+value(x)+' and mark 3 '+value(y))
 b.append(cell.firstElementChild);cell.append(b)
 b.onclick=()=>{pause();if(mode!==1)choose(1);reset(x,y);}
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
document.getElementById('zoom').addEventListener('toggle',()=>{if(document.getElementById('zoom').open)halt()})
media.addEventListener('change',()=>{halt();p=0;render();motion()})
chapter.classList.add('pr-on')
const initialView=new URLSearchParams(location.search).get('view')
if(initialView==='inputs')mode=2
geometry(mode,mode,1);reset()
if(initialView==='one')choose(0)
// Two writes to the same pair. The drive changes at the cut, after each simultaneous read.
function memoryExperiment(){
 const m=n=>document.getElementById('mem-'+n)
 const root=m('demo'),play=m('play'),slider=m('timeline')
 const clock=window.APFReader?.scene(root)||null
 const hue=i=>side(i)?gold:i===2?sky:mint
 const picture=makeCircuit({svg:m('net'),container:m('edges'),vertices:m('vertices'),moving:m('moving'),leads:model.leads,tone:hue,prefix:'mem',ink})
 picture.geometry(2,2,1)
 const rows=[0,4,2,3],samples=[]
 let v=model.initial(1,1)
 for(let t=0;t<=12;t++){
   v[0]=+(t<3);v[4]=+(t>=6&&t<9)
   samples.push(v)
   v=model.update(v,false,true)
 }
 const X=t=>44+380*t/12,Y=(r,b)=>49+51*r+(b?0:28)
 const bg=m('grid'),layer=m('curves')
 const labels=['Write','Hold','Write','Hold'].map((word,j)=>{
   const x=X(j*3)
   if(!(j%2))draw(bg,'rect',{x,y:32,width:X(3)-X(0),height:209,fill:gold,opacity:.065})
   return draw(bg,'text',{x:X(j*3+1.5),y:21},word)
 })
 for(let t=0;t<=12;t++)draw(bg,'path',{d:'M'+X(t)+' 32V241',stroke:t%3?'#274158':'#53718b'})
 const cursor=draw(layer,'path',{stroke:'#cbe6fa','stroke-width':1.4,opacity:.86})
 const curves=rows.map((i,r)=>{
   const color=hue(i)
   for(const b of [0,1])draw(bg,'path',{d:'M44 '+Y(r,b)+'H424',stroke:'#40586b','stroke-dasharray':'3 5'})
   draw(bg,'text',{x:17,y:Y(r,1)+21,fill:color},i)
   const path=draw(layer,'path',{'data-trace':i,fill:'none',stroke:color,'stroke-width':3.3,'stroke-linejoin':'round'})
   const dot=draw(layer,'circle',{r:6,stroke:color,'stroke-width':2.6})
   return {path,dot,i,r,color}
 })
 const notes=[
  ['Write with 0.','Marking 0 forces 2 low. Then 3 has two clear inputs and goes high.'],
  ['Release 0.','Both inputs are clear. Output 3 keeps 2 low, and 2 keeps 3 high.'],
  ['Write with 4.','Now 4 forces 3 low. That lets 2 go high.'],
  ['Release 4.','Both inputs are clear again. This time 2 stays high and 3 stays low.']
 ]
 const snapshots=[...root.querySelectorAll('[data-mem-sample]')]
 for(const b of snapshots){
   const index=Number(b.dataset.memSample)
   for(const lamp of b.querySelectorAll('[data-i]'))lamp.dataset.on=samples[index][Number(lamp.dataset.i)]
   b.onclick=()=>seek(index)
 }
 let pos=0,q=0,running=false,frame=0,last=0,seen=false
 const now=()=>clock?clock.now():performance.now()
 const schedule=()=>{frame=clock?clock.frame(tick):requestAnimationFrame(tick)}
 function show(progress){
   const state=samples[pos],x=X(pos+progress)
   picture.motion(state,progress)
   set(cursor,'d','M'+x+' 32V241')
   for(const c of curves){
     let d='M44 '+Y(c.r,samples[0][c.i])
     for(let j=1;j<=pos;j++)d+='H'+X(j)+'V'+Y(c.r,samples[j][c.i])
     set(c.path,'d',d+'H'+x)
     set(c.dot,'cx',x);set(c.dot,'cy',Y(c.r,state[c.i]));set(c.dot,'fill',state[c.i]?c.color:ink)
   }
 }
 function controls(){
   txt(play,running?'Pause':pos===12?'Replay':q?'Resume':'Play')
   m('step').disabled=pos===12
   root.dataset.running=String(running)
 }
 function paint(){
   const state=samples[pos],phase=Math.min(3,Math.floor(pos/3))
   root.dataset.frame=pos;root.dataset.bits=state.join('')
   picture.paint(state)
   for(const i of [0,4])txt(m('in'+i),state[i]?'Marked':'Clear')
   labels.forEach((el,j)=>set(el,'fill',j===phase?(j%2?mint:gold):'#a6bed0'))
   const desc=rows.map(i=>(side(i)?'Input ':'Output ')+i+' '+value(state[i])).join(', ')
   txt(m('desc'),desc);slider.value=pos;set(slider,'aria-valuetext','Step '+pos+' of 12. '+desc)
   txt(m('count'),'Step '+pos+' / 12')
   const [head,copy]=notes[phase]
   if(root.dataset.phase!==String(phase)){
     const strong=document.createElement('strong');strong.textContent=head
     m('story').replaceChildren(strong,document.createTextNode(' '+copy))
     root.dataset.phase=phase
   }
   snapshots.forEach((b,j)=>set(b,'aria-pressed',phase===1+2*j))
   controls();show(0)
 }
 function stop(){
   if(clock)clock.cancel(frame);else cancelAnimationFrame(frame)
   frame=0;running=false;controls()
 }
 function seek(n){seen=true;stop();pos=Math.max(0,Math.min(12,n));q=0;paint()}
 function tick(time){
   if(!running)return
   q+=Math.min(100,Math.max(0,time-last))/1390;last=time
   if(q>=1){pos++;q=0;if(pos===12)stop();paint()}
   else if(!media.matches)show(q)
   if(running)schedule()
 }
 function start(){
   if(running)return
   if(pos===12)seek(0)
   seen=true;running=true;last=now();controls();schedule()
 }
 play.onclick=()=>running?stop():start()
 m('step').onclick=()=>seek(pos+1)
 m('reset').onclick=()=>seek(0)
 slider.oninput=()=>seek(Number(slider.value));slider.onpointerdown=stop
 media.addEventListener('change',()=>seek(pos))
 root.hidden=false;paint()
 if(clock)clock.start(start)
 else{
   if('IntersectionObserver' in window)new IntersectionObserver(([e])=>{
    if(!e.isIntersecting)stop()
    else if(!seen&&!media.matches&&e.intersectionRatio>.42)start()
   },{threshold:[0,.43]}).observe(root)
   document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
 }
}
memoryExperiment()

// The camera follows the same gates from two feedback loops to a single site.
// Assembly stages reveal the wiring. Only stages 4 and 5 advance the model.
function twoMemories(){
 const el=name=>document.getElementById('am-'+name)
 const root=el('demo'),ring=el('ring'),space=el('space'),slider=el('slider'),play=el('play')
 const clock=window.APFReader?.scene(root)||null
 const now=()=>clock?clock.now():performance.now()
 const mod=makeRingModel(),frames=mod.run(0)
 const stops=[...el('stops').children],keys=[0,8.7,13.7,18.7,23.7,32]
 const scenes=[
   [0,'Two loops can remember','Start on the right. When 3 is marked it keeps 2 clear, and 2 lets 3 stay marked. The pair on the left can hold a choice of its own.'],
   [4,'Who sets 0 and 4?','Gates 0 and 4 both read the center input a. Gate 0 also reads 7, and 4 reads 6. The left pair can now influence the right.'],
   [9,'Close the return path','Gate 1 reads 0 and 2, then feeds 6. Gate 5 reads 4 and 3, then feeds 7. Now the right pair can influence the left.'],
   [14,'First flip · the right pair','We clear a. Gate 7 keeps 0 clear, but 4 can now light up. Watch 3 switch off and 2 switch on. The left pair holds.'],
   [19,'Second flip · the left pair','We mark a again. Gate 4 goes dark, 5 lights up and the left pair switches. The input is back where it began. Both memories have changed.'],
   [24,'One ring at one site','Keep your eye on the gold circle. It encloses all eight gates. The six bright links lead to the nearest sites along the three axes of our grid.']
 ]
 const blue='#91d2ff',green='#a2f2d6',amber='#ffd188',dark='#102337'
 const tint=i=>i===2||i===3?green:i===6||i===7?blue:amber
 const group=g=>draw(g,'g')
 const circle=(g,r,fill,stroke='none',w=0)=>draw(g,'circle',{r,fill,stroke,'stroke-width':w})
 const move=(g,x,y,s=1)=>set(g,'transform','translate('+x+' '+y+') scale('+s+')')
 const fade=(g,a)=>set(g,'opacity',Math.round(a*1000)/1000)
 const clamp=x=>Math.max(0,Math.min(1,x))
 const mix=(a,b,q)=>a+(b-a)*q
 const ease=x=>{const u=clamp(x);return u*u*(3-2*u)}
 const at=(a,b)=>ease((t-a)/(b-a))
 const halo=circle(ring,220,'url(#am-bloom)')
 const shell=circle(ring,213,'#0b1e32',amber,3)
 const orbit=circle(ring,182,'none','#6b98b5',1.6)
 set(orbit,'stroke-dasharray','4 10')
 const wireLayer=group(ring),pulses=group(ring),gates=group(ring),labels=group(ring)
 for(const [x,color,name] of [[-111,blue,'Second pair'],[111,green,'First pair']]){
   draw(labels,'text',{x,y:-163,fill:color,'font-size':22,'font-weight':600},name)
 }
 const origin={2:[111,-92],3:[111,92],6:[-111,92],7:[-111,-92]}
 const lights=[6,7,2,3].map(i=>{
   const b=document.createElement('b')
   b.style.setProperty('--am-color',tint(i));b.textContent=i
   el(i<4?'lights-r':'lights-l').append(b)
   return {i,b}
 })
 const nodes=Array.from({length:9},(_,i)=>{
   const g=group(gates),color=tint(i)
   const glow=circle(g,52,'url(#am-glow)')
   const outline=circle(g,30,'none',amber,2.3)
   set(outline,'stroke-dasharray','6 5')
   const disc=circle(g,22,dark,color,2.6)
   const text=draw(g,'text',{x:0,y:8.3,'font-size':i===8?28:24,'font-style':i===8?'italic':'normal','font-weight':600},i===8?'a':i)
   set(g,'data-gate',i)
   const ang=i*Math.PI/4
   return {i,g,color,glow,outline,disc,text,x:i===8?0:182*Math.sin(ang),y:i===8?0:-182*Math.cos(ang)}
 })
 // Absolute control points for the longer leads. Each of the two feedback
 // arcs between a pair bends in the opposite sense as the pair rotates.
 const bends={'70':[-80,-186],'64':[-73,52],'02':[68,-52],'43':[80,186],
              '01':[80,-186],'21':[179,-81],'45':[-80,186],'35':[-6,60],
              '16':[-32,-92],'57':[-66,0],'80':[2,-96],'84':[-2,96]}
 const timeOf={'80':5.45,'84':5.45,'70':5.82,'64':5.82,'02':6.86,'43':6.86,
               '01':9.8,'21':9.8,'45':9.8,'35':9.8,'16':11.1,'57':11.1}
 const wires=mod.leads.flatMap((pair,dst)=>pair.map(src=>{
   const key=''+src+dst,g=group(wireLayer)
   set(g,'data-src',src);set(g,'data-dst',dst)
   const attrs={fill:'none','stroke-linecap':'round'}
   const under=draw(g,'path',{...attrs,stroke:'#102338','stroke-width':7.7})
   const line=draw(g,'path',{...attrs,'stroke-width':2.5})
   const arrow=draw(g,'path',{d:'M0 0L-13 -6L-10 0L-13 6Z'})
   const dot=circle(pulses,5,dark,tint(src),2)
   return {key,src,dst,g,under,line,arrow,dot,loop:!(key in timeOf)}
 }))
 function route(w,positions,u){
   const [x,y,r]=positions[w.src],[X,Y,R]=positions[w.dst]
   const delta=Math.hypot(X-x,Y-y)
   const bend=mix(117,57,u)
   const [a,b]=bends[w.key]||[(x+X)/2-(Y-y)*bend/delta,(y+Y)/2+(X-x)*bend/delta]
   const unit=(x,y)=>[x/Math.hypot(x,y),y/Math.hypot(x,y)]
   const [dx,dy]=unit(a-x,b-y),[ex,ey]=unit(X-a,Y-b)
   const d='M'+(x+dx*(r+3))+' '+(y+dy*(r+3))+'Q'+a+' '+b+' '+(X-ex*(R+4))+' '+(Y-ey*(R+4))
   set(w.under,'d',d);set(w.line,'d',d)
   w.len=w.line.getTotalLength()
 }
 function trace(w,arrive,color,thickness){
   const len=w.len*arrive
   const p=w.line.getPointAtLength(len),q=w.line.getPointAtLength(Math.max(0,len-3))
   for(const path of [w.line,w.under])set(path,'stroke-dasharray',Math.max(.1,len-7)+' '+(w.len+10))
   set(w.arrow,'transform','translate('+p.x+' '+p.y+') rotate('+(Math.atan2(p.y-q.y,p.x-q.x)*180/Math.PI)+')')
   set(w.arrow,'fill',color);set(w.line,'stroke',color);set(w.line,'stroke-width',thickness)
 }
 // Orthographic view of three independent lattice directions. The six
 // highlighted links meet at the very same site as the enclosed network.
 const mesh=group(space),star=group(space),dots=group(space),points=[],links=[]
 const map=new Map()
 for(let z=-2;z<=2;z++)for(let x=-2;x<=2;x++)for(let y=-2;y<=2;y++){
   const d=Math.abs(x)+Math.abs(y)+Math.abs(z)
   const g=group(dots),near=d===1
   if(near){
     circle(g,24,'url(#am-bloom)')
     circle(g,11,'#10324c','#84bcdf',1.5)
     set(g,'data-neighbor','true')
   }
   if(d)circle(g,near?5.6:3.65,near?'#beebff':'#7ab9dc')
   const v={x,y,z,d,g}
   points.push(v);map.set([x,y,z].join(','),v)
   for(const idx of [[x-1,y,z],[x,y-1,z],[x,y,z-1]]){
     const h=map.get(idx.join(','))
     if(!h)continue
     const lit=d===0||h.d===0
     const line=draw(lit?star:mesh,'line',{stroke:lit?amber:'#699bb9','stroke-width':lit?3.1:1.3,'stroke-linecap':'round'})
     if(lit)set(line,'data-link','true')
     links.push({line,h,v,lit})
   }
 }
 function project(z){
   const yaw=mix(.19,.57,z),pitch=mix(.26,.45,z),unit=126/(.34+.66*z)
   const c=Math.cos(yaw),s=Math.sin(yaw),v=Math.sin(pitch),w=Math.cos(pitch)
   for(const p of points){
     const r=p.x*s+p.y*c
     p.X=unit*(p.x*c-p.y*s);p.Y=unit*(r*v-p.z*w)
     const depth=w*r+v*p.z
     const dist=Math.hypot(p.X,p.Y)
     p.a=p.d<=1?1:clamp(.56+.11*depth)*ease((248-dist)/95)*ease((dist-38)/39)
     move(p.g,p.X,p.Y,1+.056*depth)
     fade(p.g,p.a)
   }
   for(const {h,v,line,lit} of links){
     set(line,'x1',h.X);set(line,'y1',h.Y);set(line,'x2',v.X);set(line,'y2',v.Y)
     fade(line,lit?1:.62*(h.a+v.a)/2)
   }
 }
 let t=0,stage=-1,frameNo=-1,playing=false,handle=0,previous=0,seen=false,shape=-1,lastZoom=-1
 const stageAt=x=>scenes.reduce((a,r,i)=>x>=r[0]?i:a,0)
 function controls(){
   play.textContent=playing?'Pause':t>=32?'Replay':'Play'
   el('back').disabled=stage===0&&t===0
   el('next').disabled=stage===5&&t>=keys[5]
 }
 function narrative(n){
   const [,heading,copy]=scenes[n]
   root.dataset.stage=n
   el('count').textContent='0'+(n+1)+' / 06'
   el('heading').textContent=heading
   const pieces=copy.split(/\ba\b/)
   el('text').replaceChildren(...pieces.flatMap((piece,j)=>{
     if(!j)return [piece]
     const variable=document.createElement('em');variable.textContent='a'
     return [variable,piece]
   }))
   el('detail').textContent=heading+'. '+copy
   const names=n===5?['Our site','Neighbor','Link']:['Unmarked','Marked','Signal']
   Array.from(el('legend').children).forEach((item,j)=>item.textContent=names[j])
   stops.forEach((button,i)=>set(button,'aria-pressed',n===i))
   if(seen)el('notice').textContent=heading+'. '+copy
 }
 function paint(){
   const n=stageAt(t),changed=n!==stage
   if(changed){stage=n;narrative(n)}
   const zoom=at(25.15,30.7),close=at(24,25.45)
   const u=at(4,5.65),vis=[at(5.15,5.88),at(9.1,9.94),1,1,at(5.15,5.88),at(9.1,9.94),1,1,at(4.95,5.7)]
   const step=(start)=>5*clamp((t-start)/4.06)
   const progress=step(14.1)+step(19.1),k=Math.floor(progress+1e-6),part=Math.max(0,progress-k)
   const s=frames[k].s,fresh=frames[k].changed[0],next=frames[k+1]?.changed[0]
   const positions=nodes.map(({i,x,y})=>{
     const [X,Y]=origin[i]||[x,y]
     return [mix(X,x,u),mix(Y,y,u),origin[i]?mix(33,22,u):22]
   })
   const geometry=shape!==u
   if(geometry){
     for(const w of wires)route(w,positions,u)
     shape=u
   }
   if(zoom!==lastZoom||changed){
     const scale=mix(1,.232,zoom)
     move(ring,0,0,scale);fade(space,at(25.15,28.5))
     if(zoom>0)project(zoom)
     set(shell,'stroke-width',2.6/scale)
     lastZoom=zoom
   }
   fade(shell,close);fade(halo,1-zoom);fade(orbit,.65*at(10,12.3)*(1-zoom))
   fade(labels,1-at(4,4.7))
   const shift=part>0&&part<1, flash=shift||frameNo!==k
   const quiet=stage<3&&!media.matches
   for(const w of wires){
     const arrive=w.loop?1:at(timeOf[w.key],timeOf[w.key]+1.05)
     if(!arrive){fade(w.g,0);fade(w.dot,0);continue}
     const active=shift&&fresh===w.src&&(next===w.dst||fresh===8)
     const newWire=!w.loop&&t<timeOf[w.key]+1.65
     const pathFocus=!w.loop&&((n===1&&timeOf[w.key]<9)||(n===2&&timeOf[w.key]>9))
     const color=active||newWire||pathFocus?amber:w.loop?tint(w.src):'#b2cfe8'
     const opacity=active||newWire?1:pathFocus?.88:w.loop?mix(1,.92,u):.62
     fade(w.g,Math.min(1,arrive*6)*opacity)
     if(geometry||w.color!==color||w.arrive!==arrive||w.active!==active){
       trace(w,arrive,color,active?4.1:w.loop?2.9:2.35)
       w.arrive=arrive;w.color=color;w.active=active
     }
     const drift=quiet&&w.loop&&stage===0
     const moving=active||drift||newWire
     fade(w.dot,moving?1:0)
     if(moving){
       const frac=active?part:drift?((t/2.35)%1):arrive*.88
       const point=w.line.getPointAtLength(frac*Math.max(0,w.len-12))
       move(w.dot,point.x,point.y,active?1.38:drift?1.24:1)
       set(w.dot,'stroke',color);set(w.dot,'fill',s[w.src]?color:dark)
     }
   }
   for(const {i,g,glow,outline,disc,text,color} of nodes){
     const [x,y,r]=positions[i],blink=fresh===i&&k>0&&n<5
     const pulse=blink?(1-part)*.1:0
     move(g,x,y,(r/22)*(.7+.3*vis[i]+pulse)*(1+zoom*.18))
     fade(g,vis[i]);fade(text,1-ease(zoom/.66))
     fade(glow,blink?.9-.7*part:0);fade(outline,blink?.92:0)
     if(flash||changed){
       set(disc,'fill',s[i]?color:dark);set(text,'fill',s[i]?dark:color)
       set(g,'data-bit',s[i])
     }
   }
   if(k!==frameNo||changed){
     frameNo=k;root.dataset.frame=k;root.dataset.values=s.join('')
     for(const {i,b} of lights){
       b.classList.toggle('on',!!s[i]);set(b,'aria-label',i+(s[i]?' marked':' unmarked'))
     }
     set(slider,'aria-valuetext',scenes[n][1]+'. Marked gates '+s.slice(0,8).flatMap((bit,i)=>bit?[i]:[]).filter(i=>vis[i]>0).join(', '))
   }
   slider.value=t
   controls()
 }
 function queue(){handle=clock?clock.frame(tick):requestAnimationFrame(tick)}
 function pause(){
   if(clock)clock.cancel(handle);else cancelAnimationFrame(handle)
   playing=false;handle=0;controls()
 }
 function seek(x){seen=true;pause();t=Math.min(32,Math.max(0,x));paint()}
 function tick(stamp){
   if(!playing)return
   t=Math.min(32,t+Math.max(0,Math.min(100,stamp-previous))/1000);previous=stamp
   paint()
   if(t>=32)pause()
   else queue()
 }
 function start(){
   if(playing)return
   if(t>=32)seek(0)
   playing=true;seen=true;previous=now();controls();queue()
 }
 play.onclick=()=>playing?pause():start()
 el('back').onclick=()=>seek(keys[Math.max(0,stage-1)])
 el('next').onclick=()=>seek(keys[Math.min(5,stage+1)])
 stops.forEach((b,n)=>b.onclick=()=>seek(keys[n]))
 slider.oninput=()=>seek(Number(slider.value))
 slider.onpointerdown=pause
 media.addEventListener('change',()=>{pause();paint()})
 root.hidden=false;paint()
 if(clock)clock.start(start)
 else{
   let autoResume=false
   if('IntersectionObserver' in window)new IntersectionObserver(entries=>{
     const e=entries[entries.length-1]
     if(!e.isIntersecting){if(playing){autoResume=true;pause()}}
     else if(e.intersectionRatio>=.35&&(autoResume||!seen&&!media.matches)){autoResume=false;start()}
   },{threshold:[0,.35]}).observe(root)
   document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()})
 }
}
twoMemories()


})()

})();

// One data ring against a fixed reference, sampled only after settling.
// This display is a teaching aid. A fresh run is not an erasure within a run.
;(() => {
  const host = document.getElementById('record-test')
  if (!host) return
  const panel = host.querySelector('.rec-panel')
  const steps = [...panel.querySelectorAll('.rec-track span')]
  const rows = [...panel.querySelectorAll('.rec-rows > div')]
  const status = panel.querySelector('.rec-status')
  let pair = '10'
  const records = new Set()
  function show(note) {
    for (const cell of steps) {
      if (cell.textContent === pair) cell.setAttribute('aria-current','step')
      else cell.removeAttribute('aria-current')
    }
    rows.forEach((row,i) => {
      row.querySelector('strong').textContent = pair[i]
      row.querySelector('.rec-cell').textContent = records.has(i) ? 'Saved' : 'Empty'
      row.classList.toggle('kept',records.has(i))
    })
    panel.querySelector('.rec-count strong').textContent = records.size + 'ε'
    panel.querySelector('.rec-count b').textContent = records.size ? 'blocked' : 'available'
    panel.querySelector('[data-spin]').textContent = records.size ? 'Try to turn' : 'Turn ¼'
    status.textContent = note
  }
  panel.querySelector('[data-spin]').addEventListener('click',() => {
    if (records.size) {
      show('Turn blocked. The reading stays at ' + pair + '. No new mark, so the total stays at ' + records.size + 'ε.')
      return
    }
    const before = pair
    pair = (before[1] === '1' ? '0' : '1') + before[0]
    show(before + ' → ' + pair + '. The turn leaves no record. ' + (pair === '00' ? 'Both outputs are 0. Turn again to find a 1.' : 'Try recording an output that reads 1.'))
  })
  for (const button of panel.querySelectorAll('[data-save]')) {
    button.addEventListener('click',() => {
      const i = Number(button.dataset.save), name = i === 0 ? 'A' : 'B'
      if (pair[i] === '0') return show(name + ' reads 0. No mark is made. The total stays at ' + records.size + 'ε.')
      if (records.has(i)) return show(name + ' is already saved. Reading it again leaves the total at ' + records.size + 'ε.')
      records.add(i)
      show(name + ' is saved. ' + (records.size === 1 ? 'The total is 1ε. Try turning the ring, or record the same output again.' : 'Both places are full. The total is 2ε. Start a new run to turn again.'))
    })
  }
  panel.querySelector('[data-new]').addEventListener('click',() => {
    records.clear()
    pair = '10'
    show('New run at 10. Both places start empty. The total is 0ε and the ring can turn.')
  })
  panel.hidden = false
})()
