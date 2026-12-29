// The menu and the waves of the homepage. The 3D strip and the experiments are on /walkthrough.html.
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
