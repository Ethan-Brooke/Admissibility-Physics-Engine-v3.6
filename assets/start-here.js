// Match the homepage menu, including Escape and the no-script fallback.
(() => {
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

// A read keeps its detector's result for the rest of this run.
(() => {
  const panel = document.getElementById('records')
  const channels = [...panel.querySelectorAll('[data-read]')]
  const reset = panel.querySelector('.reset-run')
  const kept = new Set()
  let reads = 0

  function count(id, n, unit) {
    const node = panel.querySelector(id)
    node.textContent = n
    node.nextElementSibling.textContent = unit + (n === 1 ? '' : 's')
  }

  function read(button, first = false) {
    const key = button.dataset.read
    const again = kept.has(key)
    kept.add(key)
    reads++
    for (const item of channels) {
      const name = item.dataset.read
      const saved = kept.has(name)
      const channel = item.closest('.channel')
      channel.dataset.saved = saved ? 'yes' : 'no'
      channel.querySelector('.read-label').textContent = name + (saved ? ' · Saved' : ' · Unsaved')
      item.textContent = 'Read ' + name + (saved ? ' again' : '')
    }

    count('#reading-total', reads, 'read')
    count('#record-total', kept.size, 'record')
    panel.querySelector('#cost-total').textContent = kept.size + 'ε'
    let result
    if (first) {
      result = 'Read A again, then read B. When does the cost go up?'
    } else if (!again) {
      result = 'The answers match, but we keep one record for A and one for B. The cost is now 2ε.'
    } else if (kept.size === 1) {
      result = 'You used A’s saved result again. One record still costs 1ε.'
    } else {
      result = 'You used the saved result from ' + key + '. Two records still cost 2ε.'
    }
    panel.querySelector('.meter-result').textContent = result
    if (!first && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      button.closest('.channel').querySelector('svg').animate?.(
        [{filter:'brightness(1)'}, {filter:'brightness(1.55)'}, {filter:'brightness(1)'}],
        {duration:380, easing:'ease-out'}
      )
    }
  }

  function restart() {
    reads = 0
    kept.clear()
    read(channels[0], true)
  }

  channels.forEach(button => button.addEventListener('click', () => read(button)))
  reset.addEventListener('click', restart)
  restart()
  for (const button of [...channels, reset]) button.hidden = false
})()
