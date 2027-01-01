// The examples on the Quantum Chain page. Every number is computed with the definitions of Paper 50:
// step (p, q) -> (1 - q, p), number z(p, q) = (2p - 1) + i(2q - 1), inner product conjugate in the first entry.
(() => {
'use strict'
const step = ([p, q]) => [1 - q, p]
const z = ([p, q]) => [2 * p - 1, 2 * q - 1]
const add = (a, b) => [a[0] + b[0], a[1] + b[1]]
const mul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
const conj = a => [a[0], -a[1]]
const abs2 = a => a[0] * a[0] + a[1] * a[1]
const turn = k => [[1, 0], [0, 1], [-1, 0], [0, -1]][((k % 4) + 4) % 4]
const agree = (e, x) => e.reduce((n, s, a) => n + (s[0] === x[a][0]) + (s[1] === x[a][1]), 0)
const inner = (e, x) => e.reduce((t, s, a) => add(t, mul(conj(z(s)), z(x[a]))), [0, 0])
// the state with rounded entries, and how far it is from the target
const target = [[Math.sqrt(2 / 3), 0], [Math.sqrt(1 / 3) * Math.cos(.7), Math.sqrt(1 / 3) * Math.sin(.7)]]
const rounded = D => target.map(v => v.map(c => Math.round(c * D)))
const deviation = g => { const o = target.reduce((t, v, a) => add(t, mul(conj(v), g[a])), [0, 0]); return 1 - abs2(o) / g.reduce((t, c) => t + abs2(c), 0) }
// strips of a whole of two and two, in units of a common factor
const minor = k => { const a = turn(k[0] + k[3]), b = turn(k[1] + k[2]); return [a[0] - b[0], a[1] - b[1]] }
const cut = (a, b) => { let x = a, y = b; while (y) [x, y] = [y, x % y]; return x }
const share = (a, b) => { const t = a * a + b * b, d = cut(a * a, t); return a ? (d === t ? '1' : a * a / d + '/' + t / d) : '0' }
// a run: the word of steps and exchanges, and the sum of the numbers z over the moments at each place.
// Every place that an operation moves has a moment after it
const start = [[0, 0], [0, 0], [0, 1]], words3 = ['CCBXXBBB', 'CCAXBBXA']
const amplitudes = word => { const x = start.map(s => [...s]), t = [[0, 0], [0, 0], [0, 0]]
  for (const o of word) { const moved = o === 'X' ? [0, 1] : ['ABC'.indexOf(o)]
    if (o === 'X') [x[0], x[1]] = [x[1], x[0]]; else x[moved[0]] = step(x[moved[0]])
    for (const a of moved) t[a] = add(t[a], z(x[a])) }
  return {end: x, amp: t} }
const model = {step, z, agree, inner, rounded, deviation, minor, share, abs2, add, amplitudes, words3}
if (typeof module !== 'undefined') { module.exports = model; return }

const num = ([a, b]) => { const m = v => String(Math.abs(v)), s = v => v < 0 ? '−' : ''
  if (!b) return s(a) + m(a)
  const i = (Math.abs(b) === 1 ? '' : m(b)) + 'i'
  return a ? s(a) + m(a) + (b < 0 ? ' − ' : ' + ') + i : s(b) + i }
const G = '#ffb846', B = '#9acbff', W = '#f3f6fc', L = '#6d82a3', P = '#0e1a2c'
const line = (a, b, c, d, col, w = 2, x = '') => `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${col}" stroke-width="${w}" stroke-linecap="round" ${x}/>`
const arrow = (x, y, u, v, col, w = 3) => { const l = Math.hypot(u, v); if (l < 1) return `<circle cx="${x}" cy="${y}" r="4.5" fill="${col}"/>`
  const a = u / l, b = v / l, h = Math.min(13, l * .5), X = x + u, Y = y + v
  return line(x, y, X - a * h * .8, Y - b * h * .8, col, w) + `<path d="M${X} ${Y}L${X - a * h - b * h * .5} ${Y - b * h + a * h * .5}L${X - a * h + b * h * .5} ${Y - b * h - a * h * .5}Z" fill="${col}"/>` }
const words = (x, y, t, x2 = '') => `<text x="${x}" y="${y}" ${x2}>${t}</text>`
const bit = (x, y, on, rec) => rec ? `<rect x="${x - 17}" y="${y - 17}" width="34" height="34" rx="4" fill="${G}"/>` : `<circle cx="${x}" cy="${y}" r="17" fill="${on ? W : P}" stroke="${W}" stroke-width="2"/>`
const axes = (cx, cy, r) => line(cx - r, cy, cx + r, cy, '#36507a', 1) + line(cx, cy - r, cx, cy + r, '#36507a', 1)
const at = id => document.getElementById(id)
const press = (box, on) => box.forEach(b => b.setAttribute('aria-pressed', String(on(b))))

// 1. one strip; also used on the homepage
const strip = box => {
  const [pic, plane, wave] = box.querySelectorAll('svg'), say = box.querySelector('.ch-say')
  let s, r, n, past, spin = 0
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
  // what a step does, with the bits that are recorded
  const next = (s, r) => r[0] && r[1] ? s : r[0] ? [s[0], 1 - s[1]] : r[1] ? [1 - s[0], s[1]] : step(s)
  const draw = text => {
    pic.innerHTML = line(75, 45, 75, 125, L, 2) + bit(75, 40, s[0], r[0]) + bit(75, 130, s[1], r[1]) +
      words(34, 46, 'p', 'class="it"') + words(34, 136, 'q', 'class="it"') + words(108, 46, s[0]) + words(108, 136, s[1])
    const c = z(s), u = 46, was = past.length ? z(past[past.length - 1][0]) : c, id = ++spin
    let o = axes(95, 95, 82)
    for (const a of [-1, 1]) for (const b of [-1, 1]) o += `<circle cx="${95 + a * u}" cy="${95 - b * u}" r="3.5" fill="${L}"/>`
    // the arrow turns from the last number to the new one
    const to = Math.atan2(c[1], c[0]); let turn = to - Math.atan2(was[1], was[0]); turn -= 2 * Math.PI * Math.round(turn / (2 * Math.PI) - (turn > 0 ? 1e-9 : 0))
    const name = words(95 + c[0] * 74, 95 - c[1] * 66 + 5, num(c), 'text-anchor="middle"')
    const show = t => { const e = 1 - Math.pow(1 - t, 3), a = to - turn * (1 - e), l = u * Math.SQRT2; plane.innerHTML = o + arrow(95, 95, Math.cos(a) * l, -Math.sin(a) * l, G, 3.6) + (t === 1 ? name : '') }
    if (calm || !turn) show(1); else { let t0; const go = t => { if (id !== spin) return; t0 = t0 || t; const v = Math.min(1, (t - t0) / 480); show(v); if (v < 1) requestAnimationFrame(go) }; requestAnimationFrame(go) }
    // the bits so far, and faintly what further steps would give
    const all = [...past, [s, r]], now = all.length - 1
    while (all.length < 13 || all.length < now + 5) { const [u, v] = all[all.length - 1]; all.push([next(u, v), v]) }
    const from = Math.max(0, now - 8), X = k => 34 + (k - from) * 29, Y = (j, v) => 44 + j * 54 - v * 26
    // the points are the steps, and a smooth curve is drawn through them; a recorded bit gives a straight line
    let w = '', later = ''
    for (const j of [0, 1]) {
      w += words(2, 38 + j * 54, 'pq'[j], 'class="it"')
      const v = k => all[Math.max(0, Math.min(all.length - 1, k))][0][j]
      for (let k = from; k < from + 12; k++) {
        const col = all[k][1][j] ? G : j ? B : W, on = k + 1 <= now
        const m0 = k === 0 ? 0 : (v(k + 1) - v(k - 1)) / 2, m1 = (v(k + 2) - v(k)) / 2, flat = all[k][1][j]
        const seg = flat ? line(X(k), Y(j, v(k)), X(k + 1), Y(j, v(k)), col, 3.4) :
          `<path d="M${X(k)} ${Y(j, v(k))}C${X(k) + 9.7} ${Y(j, v(k) + m0 / 3)} ${X(k + 1) - 9.7} ${Y(j, v(k + 1) - m1 / 3)} ${X(k + 1)} ${Y(j, v(k + 1))}" fill="none" stroke="${col}" stroke-width="2.8" stroke-linecap="round"/>`
        const dot = `<circle cx="${X(k)}" cy="${Y(j, v(k))}" r="3" fill="${col}"/>`
        if (on) w += seg + dot; else later += seg
      }
      w += r[j] ? `<rect x="${X(now) - 6.5}" y="${Y(j, s[j]) - 6.5}" width="13" height="13" rx="2" fill="${G}"/>` : `<circle cx="${X(now)}" cy="${Y(j, s[j])}" r="6.5" fill="${j ? B : W}"/>`
    }
    wave.innerHTML = `<g opacity=".34">${later}</g>` + w
    say.textContent = text
  }
  const fresh = () => { s = [0, 0]; r = [0, 0]; n = 0; past = []; draw('The strip is in the state (0, 0), and its number is −1 − i.') }
  const advance = () => {
    const old = s
    past.push([s, [...r]])
    if (past.length > 10) past.shift()
    s = next(s, r)
    if (r[0] && r[1]) return draw('Both bits are recorded. A step has no effect, and the strip does not change any more.')
    if (r[0] || r[1]) return draw(`The step inverts the bit ${r[0] ? 'q' : 'p'}, which is free. The recorded bit keeps its value.`)
    n++
    return draw(n % 4 === 2 ? `${num(z(old))} times i is ${num(z(s))}. Once around the Möbius strip, both bits are inverted: i² = −1.` : n % 4 ? `${num(z(old))} times i is ${num(z(s))}.` : 'After four steps, twice around, the strip is back in its first state: i⁴ = 1.')
  }
  // The home page rolls on while visible. A manual step or query pauses it
  // so that a reading can be inspected. The proof page stays manual.
  const play = box.querySelector('[data-do=play]')
  let playing = false, visible = false, timer
  const playback = on => {
    clearInterval(timer)
    playing = on
    play.textContent = on ? 'Pause' : 'Play'
    say.setAttribute('aria-live', on ? 'off' : 'polite')
    if (on && visible && !document.hidden) timer = setInterval(advance, 900)
  }
  if (play) {
    playback(!calm)
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(entries => {
        visible = entries[entries.length - 1].isIntersecting
        playback(playing)
      }).observe(wave)
    } else { visible = true; playback(playing) }
    document.addEventListener('visibilitychange', () => playback(playing))
    matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change', e => { if (e.matches) playback(false) })
  }
  box.addEventListener('click', ev => {
    const b = ev.target.closest('button'); if (!b) return
    const d = b.dataset.do
    if (d === 'play') return playback(!playing)
    if (play) playback(false)
    if (d === 'new') return fresh()
    if (d === 'step') return advance()
    const k = d === 'p' ? 0 : 1
    if (r[k]) return draw(`The bit ${d} is already recorded, and no operation of the model removes the record.`)
    if (!s[k]) return draw(`The bit ${d} has the value 0. The query has no effect.`)
    r[k] = 1; draw(`The bit ${d} has the value 1. The query made a record of it. From now on the bit keeps its value.`)
  })
  fresh()

}
document.querySelectorAll('[data-strip],#b1').forEach(strip)

// 2. counting
if (at('b2')) {
  const c = {e: [[1, 0], [0, 1], [1, 1]], x: [[1, 1], [0, 1], [0, 1]]}
  const rows = at('b2').querySelector('.ch-bits'), out = at('b2').querySelector('.ch-out')
  for (const k of ['e', 'x']) rows.insertAdjacentHTML('beforeend', `<div class="ch-row"><var>${k}</var>${[0, 1, 2].map(a => `<div class="ch-strip">${[0, 1].map(j => `<button data-k="${k}" data-a="${a}" data-j="${j}"><i></i></button>`).join('')}</div>`).join('')}</div>`)
  const draw = () => {
    rows.querySelectorAll('button').forEach(b => { const {k, a, j} = b.dataset, v = c[k][a][j], same = c.e[a][j] === c.x[a][j]
      b.className = (v ? 'on' : '') + (same ? ' agree' : ''); b.setAttribute('aria-label', `${k}, strip ${+a + 1}, bit ${'pq'[j]}: ${v}${same ? ', agrees' : ''}`) })
    const N = agree(c.e, c.x), M = agree(c.e.map(step), c.x), t = inner(c.e, c.x), half = v => (v < 0 ? '−' : '') + Math.abs(v)
    out.innerHTML = `<div><dt>Bits that agree</dt><dd><i>N</i> = ${N}, &nbsp;<i>N</i> − 3 = ${half(N - 3)}</dd></div>` +
      `<div><dt>The same with <var>e</var> stepped once</dt><dd><i>N</i> = ${M}, &nbsp;<i>N</i> − 3 = ${half(M - 3)}</dd></div>` +
      `<div><dt>Twice these two numbers</dt><dd>${num([2 * (N - 3), 2 * (M - 3)])}</dd></div>` +
      `<div class="sum"><dt>⟨ψ<sub>e</sub>, ψ<sub>x</sub>⟩, multiplied out</dt><dd>${num(t)}</dd></div>`
  }
  rows.addEventListener('click', ev => { const b = ev.target.closest('button'); if (!b) return; const {k, a, j} = b.dataset; c[k][a][j] = 1 - c[k][a][j]; draw() })
  draw()
}

// 3. the conditions and what remains without one of them
if (at('b3')) {
  const box = at('b3'), tabs = box.querySelector('.ch-tabs'), pic = box.querySelector('svg'), say = box.querySelector('.ch-say')
  const two = (x, on = [1, 0]) => line(x, 38, x, 92, L, 2) + `<circle cx="${x}" cy="34" r="12" fill="${on[0] ? W : P}" stroke="${W}" stroke-width="2"/><circle cx="${x}" cy="96" r="12" fill="${on[1] ? W : P}" stroke="${W}" stroke-width="2"/>`
  const swap = (a, b, col = B) => `<path d="M${a + 24} 65H${b - 24}M${a + 33} 58l-9 7 9 7M${b - 33} 58l9 7-9 7" fill="none" stroke="${col}" stroke-width="2"/>`
  const cases = [
    ['All four hold', two(90) + two(210, [1, 1]) + two(330, [0, 1]) + swap(90, 210) + swap(210, 330), 'The elements form pairs, the strips, which are stepped and exchanged. Sums of the moves are all complex matrices.'],
    ['Without 1', two(140) + two(280, [1, 1]) + `<path d="M164 65H256" stroke="${G}" stroke-width="2.4" stroke-dasharray="7 6"/>` + words(210, 54, 'depends on both', 'text-anchor="middle"'), 'A machine that meets the other three: two strips with an additional move that depends on the states of both.'],
    ['Without 2', two(140) + two(280, [1, 1]) + swap(140, 280) + `<path d="M140 118v8H280v-8" fill="none" stroke="${G}" stroke-width="2"/>`, 'A machine that meets the other three: two strips that are always a quarter cycle apart. They can be exchanged, and are stepped only together. The second can also be stepped twice by itself, and one further move is a balanced beam splitter.'],
    ['Without 3', two(140) + two(280, [1, 1]), 'A machine that meets the other three: two strips that are stepped separately and are never exchanged.'],
    ['Without 4', [110, 210, 310].map((x, i) => `<circle cx="${x}" cy="65" r="13" fill="${i === 1 ? P : W}" stroke="${W}" stroke-width="2"/>`).join('') + swap(110, 210) + swap(210, 310), 'A machine that meets the other three: an odd number of single bits that can be inverted and exchanged. Its superpositions give quantum mechanics with real numbers.']]
  tabs.innerHTML = cases.map((c, i) => `<button data-i="${i}">${c[0]}</button>`).join('')
  const show = i => { press(tabs.querySelectorAll('button'), b => +b.dataset.i === i); pic.innerHTML = cases[i][1]; say.textContent = cases[i][2] }
  tabs.addEventListener('click', ev => { const b = ev.target.closest('button'); if (b) show(+b.dataset.i) })
  show(0)
}

// 4. two moments of one strip
if (at('b4')) {
  const box = at('b4'), pic = box.querySelector('svg'), say = box.querySelector('.ch-say'), tabs = box.querySelectorAll('[data-r]')
  let s = [1, 1], rec = 0
  const draw = () => {
    const a = z([1, 1]), b = z(s), t = add(a, b), u = 38, cx = 120, cy = 128
    const total = rec ? abs2(a) + abs2(b) : abs2(t), H = v => v * 17
    let o = axes(cx, cy, 100)
    if (rec) o += arrow(cx, cy, a[0] * u, -a[1] * u, W) + arrow(cx, cy, b[0] * u, -b[1] * u, B)
    else o += arrow(cx, cy, a[0] * u, -a[1] * u, W) + arrow(cx + a[0] * u, cy - a[1] * u, b[0] * u, -b[1] * u, B) + arrow(cx, cy, t[0] * u, -t[1] * u, G, 4.4)
    o += line(270, 196, 400, 196, L, 1.4)
    o += rec ? `<rect x="305" y="${196 - H(2)}" width="60" height="${H(2)}" fill="${W}"/><rect x="305" y="${196 - H(4)}" width="60" height="${H(2)}" fill="${B}"/>` : `<rect x="305" y="${196 - H(total)}" width="60" height="${H(total)}" fill="${G}"/>`
    pic.innerHTML = o + words(335, 188 - H(total), total, 'text-anchor="middle" style="font-size:22px"') + words(335, 220, 'squared amplitude', 'text-anchor="middle"')
    say.textContent = rec ? `The two are kept apart. The squared amplitudes add to 2 + 2 = 4, whatever the second moment is.` :
      `${num(a)} and ${num(b)} add to ${num(t)}. The squared amplitude is ${total}.` + (total === 0 ? ' The two moments cancel.' : '')
  }
  tabs.forEach(b => b.addEventListener('click', () => { rec = +b.dataset.r; press(tabs, x => +x.dataset.r === rec); draw() }))
  box.querySelector('[data-do]').addEventListener('click', () => { s = step(s); draw() })
  draw()
}

// 5. approximation
if (at('b5')) {
  const box = at('b5'), pic = box.querySelector('svg'), say = box.querySelector('.ch-say'), slide = box.querySelector('input'), out = box.querySelector('output')
  const draw = () => {
    const D = +slide.value, g = rounded(D), d = deviation(g), u = 150, e = u / D
    out.textContent = D
    let o = ''
    g.forEach((c, a) => {
      const x = 20 + a * 215, y = 180
      o += `<defs><pattern id="lat${a}" x="${x - e / 2}" y="${y - e / 2}" width="${e}" height="${e}" patternUnits="userSpaceOnUse"><circle cx="${e / 2}" cy="${e / 2}" r="${Math.min(3, .9 + e / 24)}" fill="${L}"/></pattern></defs><rect x="${x - 4}" y="${y - u - 4}" width="${u + 8}" height="${u + 8}" fill="url(#lat${a})"/>`
      o += line(x, y, x + u, y, '#36507a', 1) + line(x, y, x, y - u, '#36507a', 1)
      o += line(x, y, x + target[a][0] * u, y - target[a][1] * u, W, 2.4) + `<circle cx="${x + target[a][0] * u}" cy="${y - target[a][1] * u}" r="5" fill="${W}"/>`
      o += `<circle cx="${x + c[0] * e}" cy="${y - c[1] * e}" r="8" fill="none" stroke="${G}" stroke-width="2.6"/>` + words(x, 208, `strip ${a + 1}: ${num(c)}`)
    })
    pic.innerHTML = o
    say.textContent = `The white points are the given state. The nearest whole numbers are ringed. The state that they form deviates by ${d < 5e-7 ? 'less than 0.000001' : d.toFixed(d < .001 ? 6 : 4)}, which is 1 minus the squared overlap.`
  }
  slide.addEventListener('input', draw); draw()
}

// 6. two and two strips
if (at('b6')) {
  const box = at('b6'), grid = box.querySelector('.ch-grid2'), say = box.querySelector('.ch-say')
  let k = [0, 0, 0, 0]
  grid.innerHTML = `<span></span><button>Second, strip 1</button><button>Second, strip 2</button><button>First, strip 1</button><button class="cell" data-c="0"></button><button class="cell" data-c="1"></button><button>First, strip 2</button><button class="cell" data-c="2"></button><button class="cell" data-c="3"></button>`
  const lines = [[0, 2], [1, 3], [0, 1], [2, 3]], outer = [...grid.querySelectorAll('button:not(.cell)')]
  const draw = () => {
    grid.querySelectorAll('.cell').forEach((b, i) => { const t = turn(k[i]); b.setAttribute('aria-label', `Strip ${i + 1} of the whole, amplitude ${num(t)}`)
      b.innerHTML = `<svg viewBox="0 0 120 96" aria-hidden="true">${axes(46, 48, 34)}${arrow(46, 48, t[0] * 30, -t[1] * 30, G)}<text x="88" y="54">${num(t)}</text></svg>` })
    const d = minor(k), zero = !d[0] && !d[1]
    say.innerHTML = `ψ<sub>11</sub>ψ<sub>22</sub> − ψ<sub>12</sub>ψ<sub>21</sub> = ${num(d)}. ` + (zero ? 'The amplitude is a product of one amplitude for each system.' : 'The amplitude is not a product. The two systems are entangled.')
  }
  grid.addEventListener('click', ev => { const b = ev.target.closest('button'); if (!b) return
    if (b.dataset.c) k[+b.dataset.c]++; else lines[outer.indexOf(b)].forEach(i => k[i]++)
    draw() })
  box.querySelector('[data-do]').addEventListener('click', () => { k = [0, 0, 0, 0]; draw() })
  draw()
}

// 7. three places, one of them left alone. The two runs of AStripLeftAlone.lean
if (at('b7n')) {
  const box = at('b7n'), pic = box.querySelector('svg'), say = box.querySelector('.ch-say'), band = box.querySelector('.ch-shares')
  const runs = words3.map(w => amplitudes(w).amp), names = ['A', 'B', 'C']
  let run = 0, by = 1
  const draw = () => {
    const amp = runs[run], sq = amp.map(abs2), w = sq.map(v => v ** by), all = w[0] + w[1] + w[2], C = cut(w[2], all), u = 30
    pic.innerHTML = amp.map((v, a) => { const cx = 70 + a * 140, cy = 74, col = a === 2 ? B : G
      // the square stands on the amplitude and is centered in its field
      const [p, q] = v, pts = [[0, 0], [p, q], [p - q, q + p], [-q, p]], mx = (p - q) / 2, my = (q + p) / 2, X = ([s, t]) => [cx + (s - mx) * u, cy - (t - my) * u]
      const o = X([0, 0]), e = X(v)
      return (sq[a] ? `<polygon points="${pts.map(t => X(t).join()).join(' ')}" fill="${col}" fill-opacity=".26" stroke="${col}" stroke-opacity=".6" stroke-width="1.4" stroke-linejoin="round"/>` + arrow(o[0], o[1], e[0] - o[0], e[1] - o[1], col, 3.2)
        : `<circle cx="${cx}" cy="${cy}" r="4.5" fill="none" stroke="${col}" stroke-width="1.8"/>`) + words(cx, 164, `${names[a]}: square ${sq[a]}`, 'text-anchor="middle"') }).join('')
    pic.setAttribute('aria-label', `The squares on the amplitudes: A ${sq[0]}, B ${sq[1]}, C ${sq[2]}`)
    const [c, a, b] = band.children; [[c, 2], [a, 0], [b, 1]].forEach(([el, k]) => { el.style.flexGrow = w[k] / all; if (k < 2) el.style.marginLeft = w[k] ? '3px' : '0' })
    c.textContent = `C ${w[2] / C}/${all / C}`
    say.textContent = by === 1
      ? (run ? 'A now has 8 and B has nothing. C still has 4 of 12 and is found one time in three.' : 'C has 4 of 12. Counted by the squares, the system is found at C one time in three.')
      : (run ? 'C now has 16 of 80 and would be found one time in five, although nothing was done to it. What happens at the other places cannot do that.' : 'Counted by fourth powers, C has 16 of 48. That is also one time in three. Now try the second run.')
    press([...box.querySelectorAll('[data-run]')], t => +t.dataset.run === run); press([...box.querySelectorAll('[data-by]')], t => +t.dataset.by === by)
  }
  box.addEventListener('click', ev => { const t = ev.target.closest('button'); if (!t) return
    if (t.dataset.run) run = +t.dataset.run; else by = +t.dataset.by
    draw() })
  draw()
}

// 7, the example. equal pieces
if (at('b7')) {
  const box = at('b7'), pic = box.querySelector('svg'), say = box.querySelector('.ch-say')
  let a = 2, b = 1
  const block = (x, n, col, name) => { const u = 42; let o = words(x, 200, name)
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) o += `<rect x="${x + i * u + 1.5}" y="${176 - (j + 1) * u + 1.5}" width="${u - 3}" height="${u - 3}" rx="3" fill="${col}"/>`
    return o + (n ? '' : line(x, 176, x + 60, 176, L, 1.4)) }
  const draw = () => {
    at('b7a').textContent = a; at('b7b').textContent = b
    pic.innerHTML = block(12, a, G, `A: share ${share(a, b)}`) + block(232, b, B, `B: share ${share(b, a)}`)
    const t = a * a + b * b
    say.textContent = (t > 1 ? `${t} equal places, each found equally often: ${a * a} of them belong to A and ${b * b} to B.` : `Only ${a ? 'A' : 'B'} has an amplitude, and the system is always found there.`) + (a && b ? '' : ' A place with the amplitude 0 has the share 0.')
  }
  box.addEventListener('click', ev => { const e = ev.target.closest('button'); if (!e) return
    const x = a + (+e.dataset.a || 0), y = b + (+e.dataset.b || 0)
    if (x < 0 || y < 0 || x > 4 || y > 4 || x + y === 0) return
    a = x; b = y; draw() })
  draw()
}

// 8. A fresh source and two empty slots for each trial. Only the p bits are shown.
if (at('b8')) {
  const box = at('b8'), find = s => box.querySelector(s)
  const stage = find('.pt-stage'), say = find('.ch-say'), ready = say.textContent
  const count = {A: 0, B: 0}, recent = [], track = find('.pt-track')
  const x = {A: 90, B: 270}, color = {A: G, B}
  const calm = matchMedia('(prefers-reduced-motion: reduce)')
  const node = (cx, cy, v, c, recorded) =>
    (recorded ? `<rect x="${cx-22}" y="${cy-22}" width="44" height="44" rx="5" fill="${c}"/>`
      : `<circle cx="${cx}" cy="${cy}" r="21" fill="${v ? W : P}" stroke="${c}" stroke-width="2"/>`) +
    words(cx, cy + 7, v, v ? 'class="pt-value pt-one"' : 'class="pt-value"')
  const draw = first => {
    const slots = {A: 0, B: 0}, other = first === 'A' ? 'B' : 'A'
    let source = 1
    if (first) {
      for (const k of [first, other]) {
        [source, slots[k]] = [slots[k], source]
        if (slots[k]) { count[k]++; recent.push(k) }
      }
      if (recent.length > 12) recent.shift()
    }
    const slot = k => {
      const label = !first ? 'Slot ' + k : k + (slots[k] ? ' · recorded' : ' · empty')
      return `<g data-slot="${k}"><rect x="${x[k]-65}" y="82" width="130" height="89" fill="transparent"/><g class="pt-bit">${node(x[k],114,slots[k],slots[k] ? color[k] : W,slots[k])}</g>${words(x[k],159,label)}</g>`
    }
    stage.innerHTML = (first ? arrow(180 + (x[first]-180)*.24, 68, (x[first]-180)*.46, 28, color[first]) : '') +
      `<g class="pt-source">${node(180,53,source,W,false)}</g>` + slot('A') + slot('B')
    find('svg').setAttribute('aria-label', `Source ${source}. Slot A ${slots.A}. Slot B ${slots.B}.` +
      (first ? ` ${first} recorded first.` : ' Ready.'))
    // Replacing the SVG groups on every click also cancels an unfinished exchange.
    if (first && !calm.matches && stage.animate) {
      const pos = (dx,dy,offset) => ({transform: `translate(${dx}px,${dy}px)`, offset})
      const dx = x[first] - 180, d = Math.sign(dx)
      const move = (el, frames) => el.animate(frames, {duration: 1350, easing: 'ease-in-out'})
      const start = {rx: '22px', ry: '22px', fill: W}
      move(find('.pt-bit rect'), [{...start,offset:0}, {...start,offset:.30},
        {rx:'5px',ry:'5px',fill:color[first],offset:.44}, {rx:'5px',ry:'5px',fill:color[first]}])
      // The two bits pass on opposite sides of each connecting line.
      move(find('[data-slot='+first+'] > text'), [{opacity:0,offset:0}, {opacity:0,offset:.35}, {opacity:1,offset:.46}, {opacity:1}])
      move(find('[data-slot='+first+'] .pt-bit'), [
        pos(-dx,-61,0), pos(-dx,-61,.10), pos(-dx/2+14*d,-51,.27), pos(0,0,.44),
        pos(0,0,1)
      ])
      move(find('.pt-source'), [
        pos(dx,61,0), pos(dx,61,.10), pos(dx/2-14*d,51,.27), pos(0,0,.44),
        pos(0,0,.56), pos(-dx/2-14*d,10,.73), pos(-dx,61,.90), pos(-dx,61,1)
      ])
      move(find('[data-slot='+other+'] .pt-bit'), [
        pos(0,0,0), pos(0,0,.56), pos(dx/2+14*d,-10,.73), pos(dx,-61,.90), pos(dx,-61,1)
      ])
    }
    const n = count.A + count.B, pctA = n ? Math.round(1000 * count.A / n) : 0
    find('[data-t=new]').disabled = !n
    say.textContent = n ? `Trial ${n}. ${first} recorded the 1. ${other} then swapped 0 for 0.` : ready
    for (const k of ['A','B']) {
      find('[data-score='+k+']').textContent = `${k} · ${count[k]}` + (n ? ` (${(k === 'A' ? pctA : 1000 - pctA) / 10}%)` : '')
    }
    find('[data-trials]').textContent = n + (n === 1 ? ' trial' : ' trials')
    track.classList.toggle('filled', n > 0)
    track.style.setProperty('--share', (n ? count.A / n * 100 : 0) + '%')
    find('.ch-seq').innerHTML = recent.map(k => `<b class="${k.toLowerCase()}">${k}</b>`).join('')
    find('.pt-window').hidden = n <= 12
  }
  box.addEventListener('click', ev => {
    const control = ev.target.closest('[data-t],[data-slot]')
    if (!control) return
    const k = control.dataset.t || control.dataset.slot
    if (k === 'new') { count.A = count.B = recent.length = 0; draw() }
    else if (k === 'A' || k === 'B') draw(k)
  })
  draw()
}

// the row of steps: a step that has been passed stays marked
const rail = document.querySelector('.ch-rail')
if (rail) {
  const links = [...rail.querySelectorAll('a')], steps = links.map(a => document.querySelector(a.getAttribute('href'))), now = rail.querySelector('.ch-now')
  let was = -1
  const look = () => {
    const y = innerHeight * .42; let i = -1
    steps.forEach((s, j) => { if (s.getBoundingClientRect().top < y) i = j })
    if (i === was) return
    was = i
    links.forEach((a, j) => { if (j === i) a.setAttribute('aria-current', 'step'); else a.removeAttribute('aria-current'); if (j <= i) a.parentElement.classList.add('done') })
    now.textContent = i < 0 ? 'The argument in eight steps' : `${i + 1} of 8 · ${links[i].textContent.trim()}`
  }
  addEventListener('scroll', look, {passive: true}); addEventListener('resize', look); look()
}
})()
