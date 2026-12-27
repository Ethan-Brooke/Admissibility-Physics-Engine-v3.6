// Spencer-Brown E4, in the two-memory layout. Both tours use the same drawing.
// The caller supplies the existing simulation, including its unmodified update order.
const APFModulator = (() => {
  const points = [[105,93],[77,241],[163,167],[277,167],[335,93],[363,241],[163,315],[277,315],[220,29]]
  const blue='#91d3ff', mint='#a2f1d5', gold='#ffcf82', dark='#0d1e30'
  const color=i=>i===8?gold:[0,2,3,4].includes(i)?mint:blue
  const key=i=>i===8?'a':String(i)
  const middle=(x,y)=>'translate('+x+' '+y+')'
  const loops=new Set(['23','32','67','76'])
  const returns=new Set(['70','64'])
  // Arrowheads stop outside the boxes. At the crossing the second return has
  // a dark underlay, leaving a gap in the first wire rather than a junction.
  const routes={
    '80':'M197 42 L139 74', '84':'M243 42 L301 74',
    '02':'M125 117 L144 143','43':'M315 117 L298 141',
    '01':'M101 117 L81 216','45':'M339 117 L359 216',
    '21':'M136 190 L105 216','35':'M306 192 L335 216',
    '16':'M104 264 L135 290','57':'M336 264 L307 289',
    '23':'M196 159 H239','32':'M241 175 H196',
    '67':'M196 307 H239','76':'M241 323 H196',
    '70':'M277 342 V352 Q277 366 263 366 H37 Q21 366 21 350 V109 Q21 93 37 93 H72',
    '64':'M163 339 V377 Q163 393 179 393 H403 Q419 393 419 377 V109 Q419 93 403 93 H368'
  }
  const bold=k=>returns.has(k)
  const width=k=>bold(k)?4.4:2.35
  const lineColor=k=>bold(k)?blue:'#a4c0d5'
  const born={'80':5.4,'84':5.4,'02':6,'43':6,'01':9.4,'45':9.4,'21':9.4,'35':9.4,
              '16':10.25,'57':10.25,'70':11,'64':11}
  function mount(host,leads,prefix) {
    const put=(el,k,v)=>{if(el.getAttribute(k)!==String(v))el.setAttribute(k,v)}
    const create=(parent,tag,attrs,text)=>{
      const el=document.createElementNS('http://www.w3.org/2000/svg',tag)
      for(const [k,v] of Object.entries(attrs)) put(el,k,v)
      if(text!=null)el.textContent=text
      parent.append(el)
      return el
    }
    const group=(parent,attrs={})=>create(parent,'g',attrs)
    const vis=(el,yes)=>put(el,'visibility',yes?'visible':'hidden')
    const fade=(el,t)=>put(el,'opacity',Math.round(t*1000)/1000)
    const rect=(parent,x,y,w,h,rx,attrs)=>create(parent,'rect',{x,y,width:w,height:h,rx,...attrs})
    const label=(parent,x,y,text,fill,font)=>create(parent,'text',{x,y,fill,'text-anchor':'middle',style:'font:'+font},text)
    const layer=group(host,{'data-e4':prefix,'pointer-events':'none'})
    const bands=[0,1].map(i=>{
      const c=i?blue:mint, y=62+148*i
      const row=group(layer,{'data-memory':i?'lower':'upper'})
      const bank=rect(row,i?34:61,y,i?372:318,141,18,{stroke:c,'stroke-opacity':.24,fill:c,'fill-opacity':.045})
      label(row,220,y+37,i?'LOWER':'UPPER',c,'600 17px system-ui, sans-serif')
      return {row,bank}
    })
    const edgeLayer=group(layer,prefix==='rg'?{id:'rg-wires'}:{})
    const nodes=group(layer,prefix==='rg'?{id:'rg-nodes'}:{})
    const dots=group(layer,prefix==='rg'?{id:'rg-motion'}:{})
    const wires=[]
    // Integer-like keys have numeric enumeration order. Draw the 6→4
    // overpass last, so its underlay actually interrupts the 7→0 rail.
    for(const k of [...Object.keys(routes).filter(k=>k!=='64'),'64']){
      const d=routes[k]
      const i=+k[0],j=+k[1]
      if(!leads[j].includes(i)) throw Error('Unknown modulator lead '+k)
      const wrap=group(edgeLayer,{'data-edge':k})
      const line={d,fill:'none','stroke-linecap':'round','stroke-linejoin':'round'}
      const gap=k==='64'?create(wrap,'path',{...line,stroke:dark,'stroke-width':15}):null
      const rail=group(wrap,{'data-source':i,'data-target':j,stroke:lineColor(k),'stroke-width':width(k)})
      const path=create(rail,'path',line)
      const arrow=create(rail,'path',{d:'M-9 -5 L0 0 L-9 5',fill:'none','stroke-linecap':'round','stroke-linejoin':'round'})
      const pulse=create(dots,'circle',{r:6,visibility:'hidden',stroke:gold,'stroke-width':2.5})
      function tip(t){
        const l=path.getTotalLength()*t,p=path.getPointAtLength(l),q=path.getPointAtLength(Math.max(0,l-2))
        put(arrow,'transform',middle(p.x,p.y)+' rotate('+Math.atan2(p.y-q.y,p.x-q.x)*180/Math.PI+')')
      }
      tip(1)
      wires.push({i,j,k,wrap,rail,path,arrow,pulse,gap,tip,len:path.getTotalLength()})
    }
    const gates=points.map(([x,y],i)=>{
      const g=group(nodes,{id:prefix+'-node-'+key(i),'data-index':i,transform:middle(x,y)})
      if(prefix==='am')put(g,'data-gate',i)
      const c=color(i),output=i===3||i===7, r=i===8?21:9
      const halo=rect(g,-38,-29,76,58,r+6,{fill:'none',stroke:gold,'stroke-width':2.5,'stroke-dasharray':'5 5',visibility:'hidden'})
      if(output)rect(g,-33,-24,66,48,12,{fill:dark,stroke:c,'stroke-width':1.7})
      const box=rect(g,-28,-19,56,38,r,{fill:dark,stroke:c,'stroke-width':2.5})
      const text=label(g,0,9,key(i),c,i===8?'italic 600 30px Georgia, serif':'650 26px system-ui, sans-serif')
      const name=output?label(g,54,6,i===3?'p':'f',c,'italic 25px Georgia, serif'):null
      return {i,g,box,text,halo,name}
    })
    function paint(s) {
      for(const {i,g,box,text} of gates){
        const on=+s[i]===1
        put(box,'fill',on?color(i):dark)
        put(text,'fill',on?dark:color(i))
        put(g,'data-value',+on)
        if(prefix==='am')put(g,'data-bit',+on)
      }
      bands.forEach(({bank},i)=>put(bank,'fill-opacity',i===+s[8]?.095:.035))
    }
    const bead=(w,t,bit)=>{
      const p=w.path.getPointAtLength(w.len*t)
      put(w.pulse,'cx',p.x); put(w.pulse,'cy',p.y)
      put(w.pulse,'fill',bit?gold:dark)
      vis(w.pulse,true)
    }
    function motion(s,q,changed,previous,knock){
      const moving=!knock&&q>.06&&q<.94, t=(q-.06)/.88
      put(host,'data-phase',knock&&q?'side':moving?'feed':'ready')
      for(const g of gates)vis(g.halo,previous.includes(g.i))
      for(const w of wires){
        if(moving&&(!changed.length||changed.includes(w.j)))bead(w,t*t*(3-2*t),s[w.i])
        else vis(w.pulse,false)
      }
    }
    // The two facing pairs are the same objects from the first frame to the zoom.
    const intro=group(layer)
    for(const [y,title,c] of [[66,'Upper memory',mint],[249,'Lower memory',blue]])
      label(intro,220,y,title,c,'600 23px system-ui, sans-serif')
    const ease=t=>t<=0?0:t>=1?1:t*t*(3-2*t)
    const lerp=(a,b,t)=>a+(b-a)*t
    let shape=-1
    function assemble(t,s,fresh,next,part,reduce) {
      const u=ease((t-4)/1.35)
      if(shape!==u){
        const pos=points.map(([x,y],i)=>[lerp(i%2?321:119,x,u),lerp(i<4?139:322,y,u)])
        shape=u
        fade(intro,1-ease((t-4)/.36))
        for(const {i,g,name} of gates){
          if(![2,3,6,7].includes(i))continue
          put(g,'transform',middle(...pos[i])+' scale('+lerp(1.4,1,u)+')')
          if(name)fade(name,u)
        }
        for(const w of wires.filter(w=>loops.has(w.k))){
          const [x,y]=pos[w.i], X=pos[w.j][0],sign=X>x?1:-1
          const r=lerp(1.4,1,u)
          const d='M'+(x+(sign>0?33:-36)*r)+' '+(y-8*sign*r)+' H'+(X-(sign>0?38:-33)*r)
          put(w.path,'d',d); w.tip(1); w.len=w.path.getTotalLength()
        }
      }
      const active=part>0&&part<1
      bands.forEach(({row},i)=>fade(row,ease((t-(i?9:5.22))/.6)))
      const appear=[5.12,9,0,0,5.12,9,0,0,4.85]
      for(const {g,i,halo} of gates){
        if(appear[i])fade(g,ease((t-appear[i])/.55))
        vis(halo,fresh===i&&t<24)
      }
      paint(s)
      for(const w of wires){
        const {k,i,j,path,rail,gap,wrap}=w
        const age=t-born[k]
        const arrive=loops.has(k)?1:ease(age/(bold(k)?1.8:.88))
        vis(wrap,arrive>0);vis(w.pulse,false)
        if(!arrive)continue
        if(arrive!==w.arrive){
          w.tip(arrive)
          for(const line of [path,gap])if(line)put(line,'stroke-dasharray',arrive===1?'none':w.len*arrive+' '+(w.len+4))
          w.arrive=arrive
        }
        const signal=active&&fresh===i&&(next===j||i===8)
        const highlight=signal||arrive<1||(t>=11&&t<14&&bold(k))
        put(rail,'stroke',highlight?gold:loops.has(k)?color(i):lineColor(k))
        put(rail,'stroke-width',highlight?width(k)+1:width(k))
        if(signal)bead(w,part,+s[i])
        else if(!reduce&&loops.has(k)&&t<4)bead(w,t/2.3%1,+s[i])
      }
    }
    if(prefix!=='am')intro.remove()
    return {paint,motion,assemble}
  }
// The camera follows the same gates from two feedback loops to a single site.
// Assembly stages reveal the wiring. Only stages 4 and 5 advance the model.
function twoMemories({makeRingModel,media,draw,set}){
 const el=name=>document.getElementById('am-'+name)
 const root=el('demo'),ring=el('ring'),space=el('space'),slider=el('slider'),play=el('play')
 const clock=window.APFReader?.scene(root)||null
 const now=()=>clock?clock.now():performance.now()
 const mod=makeRingModel(),frames=mod.run(0)
 const stops=[...el('stops').children],keys=[0,8.7,13.7,18.7,23.7,32]
 // Use the visible transcript as the source for all six accessible captions.
 const scenes=Array.from(document.querySelectorAll('#ring-transcript li'),(item,i)=>{
   const heading=item.querySelector('strong').textContent
   return [[0,4,9,14,19,24][i],heading.replace(/\.$/,''),item.textContent.slice(heading.length).trim()]
 })
 const amber=gold, tint=color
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
 const canvas=group(ring)
 const diagram=mount(canvas,mod.leads,'am')
 const lights=[2,3,6,7].map(i=>{
   const b=document.createElement('b')
   b.style.setProperty('--am-color',tint(i));b.textContent=i
   el(i<4?'upper':'lower').append(b)
   return {i,b}
 })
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
 let t=0,stage=-1,frameNo=-1,playing=false,handle=0,previous=0,seen=false,lastZoom=-1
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
   const vis=[at(5.12,5.67),at(9,9.55),1,1,at(5.12,5.67),at(9,9.55),1,1,at(4.85,5.4)]
   const step=(start)=>5*clamp((t-start)/4.06)
   const progress=step(14.1)+step(19.1),k=Math.floor(progress+1e-6),part=Math.max(0,progress-k)
   const s=frames[k].s,fresh=frames[k].changed[0],next=frames[k+1]?.changed[0]
   const fit=mix(1,.76,close)
   move(canvas,-220*fit,-208*fit,fit)
   diagram.assemble(t,s,fresh,next,part,media.matches)
   if(zoom!==lastZoom||changed){
     const scale=mix(1,.232,zoom)
     move(ring,0,0,scale);fade(space,at(25.15,28.5))
     if(zoom>0)project(zoom)
     set(shell,'stroke-width',2.6/scale)
     lastZoom=zoom
   }
   fade(shell,close);fade(halo,1-zoom)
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
  return {mount,twoMemories}
})()
