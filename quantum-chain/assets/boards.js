'use strict';
(() => {
 const measures = new ResizeObserver(entries => {
   for (const {target:el} of entries) {
     const wide=el.clientWidth && el.scrollWidth>el.clientWidth+1;
     const hint=el.nextElementSibling;
     hint.hidden=!wide;
     el.toggleAttribute('data-wide',!!wide);
     if(wide) el.tabIndex=0; else el.removeAttribute('tabindex');
   }
 });
 for(const el of document.querySelectorAll('.katex-display')){
   const hint=document.createElement('span');
   hint.className='math-hint';hint.hidden=true;
   hint.textContent='Scroll to see the full equation ↔';
   el.after(hint);measures.observe(el);
 }
 const cards = Array.from(document.querySelectorAll('[data-point]'));
 const pins = Array.from(document.querySelectorAll('[data-key]'));
 const arrows = Array.from(document.querySelectorAll('[data-edge]'));
 if (!cards.length) return;
 function select(card) {
   const key = card.dataset.point;
   for (const node of cards) node.hidden = node !== card;
   for (const pin of pins) {
     if (pin.dataset.key === key) pin.setAttribute('aria-current','true');
     else pin.removeAttribute('aria-current');
   }
   for (const line of arrows) line.classList.toggle('hi',line.dataset.edge.split(' ').includes(key));
 }
 function restore() {
   const target = document.getElementById(location.hash.slice(1));
   const card = target?.closest('[data-point]');
   if (card) {
     select(card);
     card.scrollIntoView({block:'nearest'});
   } else if (!cards.some(node=>node.hidden)) {
     select(cards.find(c=>['E79','E8'].includes(c.dataset.point)) || cards[0]);
   }
 }
 document.querySelector('.chart').addEventListener('click', e=>{
   const a = e.target.closest('a[href^="#point-"]');
   if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
   e.preventDefault();
   const card = document.getElementById(a.hash.slice(1));
   select(card);
   if (location.hash !== a.hash) history.pushState(null,'',a.hash);
   if (e.detail === 0 || !a.classList.contains('dot')) card.focus({preventScroll:true});
   card.scrollIntoView({block:'nearest'});
 });
 addEventListener('hashchange',restore);
 restore();
})();
