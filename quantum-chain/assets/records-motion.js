// One sweep of light on the first deliberate downward scroll of this visit.
(() => {
  const art = document.querySelector('.records-art')
  if (!art) return
  const motion = matchMedia('(prefers-reduced-motion: no-preference)')
  const nativeScroll = CSS.supports('animation-timeline: scroll(root)')
  let fired = false
  let cleanup

  function setup() {
    cleanup?.()
    if (!motion.matches) return

    const controller = new AbortController()
    const options = {passive: true, signal: controller.signal}
    let frame = 0
    let observer
    if (!nativeScroll) {
      const draw = () => {
        frame = 0
        const range = document.documentElement.scrollHeight - innerHeight
        const progress = range > 0 ? Math.max(0, Math.min(1, scrollY / range)) : 0
        art.style.transform = 'translate3d(0,' + (1 - progress) * 100 / 3 + '%,0)'
      }
      const update = () => { if (!frame) frame = requestAnimationFrame(draw) }
      draw()
      addEventListener('scroll', update, options)
      addEventListener('resize', update, options)
      observer = new ResizeObserver(update)
      observer.observe(document.body)
    }

    // An initial link to #proof or a restored scroll position isn't a gesture.
    const intent = new AbortController()
    const listen = {passive: true, signal: intent.signal}
    if (!fired) {
      let previous = scrollY
      let armed = false
      const arm = () => { armed = true }
      addEventListener('wheel', arm, listen)
      addEventListener('touchstart', arm, listen)
      addEventListener('pointerdown', arm, listen)
      addEventListener('keydown', event => {
        if (['ArrowDown','PageDown','End',' '].includes(event.key)) arm()
      }, listen)
      addEventListener('scroll', () => {
        const down = scrollY > Math.max(previous, 0)
        previous = scrollY
        if (!armed || !down) return
        fired = true
        intent.abort()
        art.classList.add('is-lit')
        const clear = event => {
          if (event.animationName !== 'records-pulse') return
          art.classList.remove('is-lit')
          art.removeEventListener('animationend', clear)
          art.removeEventListener('animationcancel', clear)
        }
        art.addEventListener('animationend', clear, options)
        art.addEventListener('animationcancel', clear, options)
      }, listen)
    }
    cleanup = () => {
      controller.abort()
      intent.abort()
      observer?.disconnect()
      cancelAnimationFrame(frame)
      art.style.removeProperty('transform')
      art.classList.remove('is-lit')
    }
  }

  setup()
  motion.addEventListener('change', setup)
})()
