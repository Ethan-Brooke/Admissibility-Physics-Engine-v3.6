// The two rows are separate runs with the same preparation and target.
(() => {
  const lab = document.getElementById('try-overlap')
  const controls = lab.querySelector('.oa-controls')
  const buttons = [...controls.querySelectorAll('[data-pair]')]
  const target = '00'
  const set = (name, text) => { lab.querySelector('[data-output="' + name + '"]').textContent = text }
  const turn = ([a, b]) => (b === '1' ? '0' : '1') + a
  const matches = pair => [...pair].filter((bit, n) => bit === target[n]).length
  const signed = v => String(v).replace('-', '−')
  const cost = m => m + (m === 1 ? ' match' : ' matches') + ' · cost ' + m
  function show(pair) {
    const other = turn(pair)
    const m = matches(pair), next = matches(other)
    const s = m - 1, t = next - 1
    const overlap = t === 0 ? signed(s) : (t === -1 ? 'i' : '−i')
    for (const btn of buttons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.pair === pair))
    }
    const angle = -90 * ['00', '10', '11', '01'].indexOf(pair)
    lab.querySelector('.oa-hands').setAttribute('transform', 'rotate(' + angle + ' 160 138)')
    set('first', pair)
    set('turned', other)
    set('count', cost(m))
    set('turned-count', cost(next))
    set('score', 'Score ' + signed(s))
    set('turned-score', 'Score ' + signed(t))
    set('overlap', signed(s) + ' − i(' + signed(t) + ') = ' + overlap)
  }
  buttons.forEach(button => button.addEventListener('click', () => show(button.dataset.pair)))
  show('10')
  controls.hidden = false
})()
