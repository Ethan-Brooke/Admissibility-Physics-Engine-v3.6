// The five building blocks on the homepage, drawn. The rules are those of Paper 50:
// step (p, q) -> (1 - q, p); a query records a bit that has the value 1; a recorded bit keeps its value.
(() => {
'use strict'
const G = '#ffb846', B = '#9acbff', W = '#f3f6fc', S = '#c3cfe2', M = '#7f93b3', L = '#31466a', P = '#080f1c'
const still = matchMedia('(prefers-reduced-motion: reduce)').matches
const TAU = Math.PI * 2
const next = (s, r) => r[0] && r[1] ? s : r[0] ? [s[0], 1 - s[1]] : r[1] ? [1 - s[0], s[1]] : [1 - s[1], s[0]]
const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2
const wait = ms => new Promise(r => setTimeout(r, still ? 0 : ms))

// a canvas that is as sharp as the screen and draws itself again when its size changes
function stage(box, draw) {
  const cv = box.querySelector('canvas'), c = cv.getContext('2d')
  const paint = () => {
    const w = cv.clientWidth, h = cv.clientHeight, d = Math.min(devicePixelRatio || 1, 2.5)
    if (!w) return
    if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d) }
    c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); c.lineCap = 'round'; c.lineJoin = 'round'
    draw(c, w, h)
  }
  new ResizeObserver(paint).observe(cv)
  document.fonts && document.fonts.ready.then(paint)
  let run = 0
  const tween = (ms, f) => new Promise(done => {
    const id = ++run
    if (still) { f(1); paint(); return done() }
    let t0 = 0
    const go = t => { if (!t0) t0 = t; const u = Math.min(1, (t - t0) / ms); if (id !== run) { f(1); return done() } f(ease(u)); paint(); u < 1 ? requestAnimationFrame(go) : done() }
    requestAnimationFrame(go)
  })
  return {paint, tween}
}
// plays once, when half of the figure is on the screen, and never after the reader has acted
function once(box, play) {
  let used = false
  box.addEventListener('click', e => { if (e.target.closest('button')) used = true }, true)
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !used) { io.disconnect(); play(() => !used) } }), {threshold: .55})
  io.observe(box.querySelector('canvas'))
}
const line = (c, a, b, x, y, col, w = 1.5) => { c.strokeStyle = col; c.lineWidth = w; c.beginPath(); c.moveTo(a, b); c.lineTo(x, y); c.stroke() }
const disc = (c, x, y, r, fill, edge, w = 1.8) => { c.beginPath(); c.arc(x, y, r, 0, TAU); if (fill) { c.fillStyle = fill; c.fill() } if (edge) { c.strokeStyle = edge; c.lineWidth = w; c.stroke() } }
const block = (c, x, y, r) => { c.fillStyle = G; c.beginPath(); c.roundRect(x - r, y - r, 2 * r, 2 * r, r * .28); c.fill() }
const text = (c, t, x, y, col = S, font = '15px "Source Sans 3",sans-serif', al = 'left') => { c.fillStyle = col; c.font = font; c.textAlign = al; c.textBaseline = 'middle'; c.fillText(t, x, y) }
const math = n => `${n}px "STIX Two Text",Georgia,serif`
const arrow = (c, x, y, a, len, col, w = 3) => {
  const X = x + Math.cos(a) * len, Y = y - Math.sin(a) * len, h = Math.min(15, len * .34)
  line(c, x, y, x + Math.cos(a) * (len - h * .8), y - Math.sin(a) * (len - h * .8), col, w)
  c.fillStyle = col; c.beginPath(); c.moveTo(X, Y)
  c.lineTo(X - Math.cos(a - .42) * h, Y + Math.sin(a - .42) * h); c.lineTo(X - Math.cos(a + .42) * h, Y + Math.sin(a + .42) * h); c.fill()
}
const bit = (c, x, y, r, on) => disc(c, x, y, r, on ? W : P, W)
const parts = box => [box.querySelector('.bk-say'), k => box.querySelector(`[data-do=${k}]`)]

const figs = {
// Capacity. Six strips, twelve bits: twelve records and no more.
capacity(box) {
  const [say, key] = parts(box), n = 6
  let s, r, count, pop = null, grow = 1
  const fresh = () => { s = Array.from({length: n}, (_, a) => [[1, 0], [1, 1], [0, 1], [0, 0], [1, 1], [1, 0]][a]); r = s.map(() => [0, 0]); count = 0; pop = null }
  fresh()
  const st = stage(box, (c, w, h) => {
    const k = Math.min(w / 620, h / 350), R = Math.max(10, 17 * k), y1 = h * .24, y2 = h * .52, x0 = w * .09 + R, dx = (w - 2 * x0) / (n - 1)
    s.forEach((v, a) => {
      const x = x0 + a * dx
      line(c, x, y1, x, y2, M, 1.6)
      ;[y1, y2].forEach((y, j) => { const now = pop && pop[0] === a && pop[1] === j
        if (r[a][j]) { if (now && grow < 1) disc(c, x, y, R + 26 * k * grow, null, `rgba(255,184,70,${1 - grow})`, 2); block(c, x, y, R * (now ? .6 + .4 * grow : 1)) } else bit(c, x, y, R, v[j]) })
    })
    const y = h * .80, bw = w - 2 * (x0 - R), g = 4, u = (bw - g * (2 * n - 1)) / (2 * n), hh = Math.max(12, 18 * k)
    for (let i = 0; i < 2 * n; i++) { const f = i < count ? (i === count - 1 ? grow : 1) : 0, x = x0 - R + i * (u + g)
      c.fillStyle = '#1a2a46'; c.beginPath(); c.roundRect(x, y - hh / 2, u, hh, 3); c.fill()
      if (f) { c.fillStyle = G; c.beginPath(); c.roundRect(x, y - hh / 2, u * f, hh, 3); c.fill() } }
    text(c, 'Cost', x0 - R, y - hh - 6)
    text(c, `${count} of ${2 * n}`, x0 - R + bw, y - hh - 6, count === 2 * n ? G : S, undefined, 'right')
  })
  const make = async () => {
    if (count === 2 * n) { say.textContent = 'There is no room for another record.'; return }
    let f = null
    for (let i = 0; i < 4 && !f; i++) { s = s.map((v, a) => next(v, r[a])); s.forEach((v, a) => v.forEach((b, j) => { if (!f && b && !r[a][j]) f = [a, j] })) }
    r[f[0]][f[1]] = 1; count++; pop = f; grow = 0
    say.textContent = count === 2 * n ? 'Twelve bits and twelve records. The system is full.' : `${count === 1 ? 'One record.' : count + ' records.'} Every record has the same cost.`
    key('go').disabled = count === 2 * n
    await st.tween(420, t => { grow = t })
  }
  key('go').onclick = make
  key('new').onclick = () => { fresh(); key('go').disabled = false; say.textContent = 'Six strips, twelve bits, no record yet.'; st.paint() }
  once(box, async on => { for (let i = 0; i < 5 && on(); i++) { await make(); await wait(330) } })
},
// Distinctions. The four states of a pair, and the step that leads through them.
distinctions(box) {
  const [say, key] = parts(box), T = [[1, 1], [0, 1], [0, 0], [1, 0]]
  let k = 0, a = 0, from = 0
  const st = stage(box, (c, w, h) => {
    const X = w / 2, Y = h * .5, R = Math.min(h * .37, w * .3), rr = Math.max(8, R * .095)
    disc(c, X, Y, R * .74, null, L, 1.4)
    if (a !== from) { c.strokeStyle = G; c.lineWidth = 3; c.beginPath(); const u = -(from + .5) * Math.PI / 2, v = -(a + .5) * Math.PI / 2; c.arc(X, Y, R * .74, u, v, v < u); c.stroke() }
    T.forEach((s, i) => {
      const t = (i + .5) * Math.PI / 2, near = Math.max(0, 1 - Math.abs(((a - i) % 4 + 6) % 4 - 2)), x = X + Math.cos(t) * R * 1.12, y = Y - Math.sin(t) * R * 1.02, q = rr * (1 + .22 * near)
      c.globalAlpha = .58 + .42 * near
      line(c, x, y - rr * 1.7, x, y + rr * 1.7, M, 1.6); bit(c, x, y - rr * 1.7, q, s[0]); bit(c, x, y + rr * 1.7, q, s[1])
      text(c, `(${s[0]}, ${s[1]})`, x + (Math.cos(t) > 0 ? 1 : -1) * rr * 2.6, y, near > .5 ? W : S, math(Math.max(16, R * .13)), Math.cos(t) > 0 ? 'left' : 'right')
      c.globalAlpha = 1
    })
    arrow(c, X, Y, (a + .5) * Math.PI / 2, R * .74, G, 4); disc(c, X, Y, 4.5, G)
  })
  const go = async d => {
    from = k; const k0 = k; k += d; const o = T[((k0 % 4) + 4) % 4], n = T[((k % 4) + 4) % 4]
    say.textContent = k === 0 ? 'The pair is back in its first state, and nothing is lost.' : d > 0 ? `One step takes (${o}) to (${n}).`.replace(/(\d),(\d)/g, '$1, $2') : `The step is undone: (${n}) again.`.replace(/(\d),(\d)/g, '$1, $2')
    if (k % 4 === 0 && k) say.textContent = 'After four steps the pair is back in its first state.'
    await st.tween(620, t => { a = k0 + d * t })
    if (k % 4 === 0) { k = a = from = 0; st.paint() }
  }
  let busy = false
  const act = d => async () => { if (busy) return; busy = true; await go(d); busy = false }
  key('go').onclick = act(1); key('back').onclick = act(-1)
  once(box, async on => { for (let i = 0; i < 4 && on(); i++) { busy = true; await go(1); busy = false; await wait(260) } })
},
// Records. Eight bits from step to step. A recorded bit keeps its value from then on.
records(box) {
  const [say, key] = parts(box), n = 4
  let hist, marks, slide = 1
  const fresh = () => { hist = [{s: [[1, 1], [0, 1], [0, 0], [1, 0]], r: [[0, 0], [0, 0], [0, 0], [0, 0]]}]; marks = [] }
  fresh()
  const st = stage(box, (c, w, h) => {
    const C = w < 480 ? 15 : 25, x0 = Math.max(16, w * .045), x1 = w - Math.max(34, w * .07), dx = (x1 - x0) / (C - 1), y0 = h * .1, gap = (h * .72) / (2 * n - 1 + (n - 1) * .55), R = Math.min(dx * .32, gap * .3)
    const last = hist.length - 1, off = Math.max(0, last - (C - 1)) - (last > C - 1 ? 1 - slide : 0)
    c.save(); c.beginPath(); c.rect(x0 - R * 2, 0, w, h); c.clip()
    for (let a = 0; a < n; a++) for (let j = 0; j < 2; j++) {
      const y = y0 + gap * (2 * a + j + a * .55), m = marks.find(m => m.a === a && m.j === j)
      hist.forEach((t, i) => { const x = x0 + (i - off) * dx; if (x < x0 - dx || (m && i > m.t)) return
        c.globalAlpha = i === last && !m ? slide : 1
        if (m && i === m.t) return
        t.s[a][j] ? disc(c, x, y, R, W) : disc(c, x, y, R * .82, null, '#4b618a', 1.3); c.globalAlpha = 1 })
      if (m) { const x = Math.max(x0 - R * 2, x0 + (m.t - off) * dx), e = x0 + (last - off - (1 - slide) * (last > m.t ? 1 : 0)) * dx
        line(c, x, y, Math.max(e, x), y, G, Math.max(5, R * 1.1)); if (x > x0 - R) block(c, x, y, R * 1.35)
        text(c, String(m.no), Math.max(e, x) + R * 3 + 3, y, G, '600 16px "Source Sans 3",sans-serif', 'center') }
    }
    c.restore()
    const y = h * .94; text(c, 'earlier', x0 - R, y); text(c, 'later', x1 + R, y, S, undefined, 'right')
    const f = '15px "Source Sans 3",sans-serif'; c.font = f; const l = c.measureText('earlier').width + 14, q = c.measureText('later').width + 14
    line(c, x0 - R + l, y, x1 + R - q - 2, y, L, 1.4); c.fillStyle = L; c.beginPath(); c.moveTo(x1 + R - q + 5, y); c.lineTo(x1 + R - q - 5, y - 5); c.lineTo(x1 + R - q - 5, y + 5); c.fill()
  })
  const step = async (ms = 260) => { const t = hist[hist.length - 1]; hist.push({s: t.s.map((v, a) => next(v, t.r[a])), r: t.r.map(v => [...v])}); slide = 0; await st.tween(ms, t => { slide = t }) }
  const mark = () => {
    const t = hist[hist.length - 1]; let f = null
    for (const own of [true, false]) t.s.forEach((v, a) => v.forEach((b, j) => { if (!f && b && !t.r[a][j] && (!own || !(t.r[a][0] || t.r[a][1])) && (!own || a !== (marks.length ? marks[marks.length - 1].a : -1))) f = {a, j} }))
    if (!f) return false
    t.r[f.a][f.j] = 1; marks.push({...f, t: hist.length - 1, no: marks.length + 1}); st.paint(); return true
  }
  const told = () => { say.textContent = marks.length === 2 * n ? 'Eight bits, eight records. No step changes anything any more.' : marks.length ? `Record ${marks.length} is made, and it stays. The other bits go on.` : 'Eight bits, and nothing recorded yet.'; key('mark').disabled = marks.length === 2 * n }
  key('go').onclick = async () => { await step(); await step() }
  key('mark').onclick = async () => { if (!mark()) { await step(); mark() } told(); await step() }
  key('new').onclick = () => { fresh(); told(); st.paint() }
  once(box, async on => { for (let i = 1; i < 21 && on(); i++) { await step(150); if (i === 5 || i === 10 || i === 16) { mark(); told(); await wait(260) } } })
},
// Coherence. Two moments of one run add, unless a record distinguishes them.
coherence(box) {
  const [say, key] = parts(box)
  let d = 0, k = 0, m = 0, rec = false
  const st = stage(box, (c, w, h) => {
    const x0 = Math.max(14, w * .04), x1 = w * (w < 480 ? .74 : .77), A = h * .066, ys = [h * .18, h * .425, h * .77], per = (x1 - x0) / 3
    const wave = (y, ph, amp, col, lw, al = 1) => { c.globalAlpha = al; c.strokeStyle = col; c.lineWidth = lw; c.beginPath()
      for (let x = x0; x <= x1; x += 1.5) { const v = y - amp * Math.cos((x - x0) / per * TAU + ph); x === x0 ? c.moveTo(x, v) : c.lineTo(x, v) } c.stroke()
      for (let i = 0; i <= 12; i++) { const x = x0 + i * per / 4; disc(c, x, y - amp * Math.cos(i * Math.PI / 2 + ph), 3.6, col) } c.globalAlpha = 1 }
    const q = Math.PI / 4, ph = d * Math.PI / 2, sum = 2 * Math.cos(ph / 2)
    ys.forEach(y => line(c, x0, y, x1, y, L, 1))
    text(c, 'First moment', x0, ys[0] - A - 14); text(c, 'Second moment', x0, ys[1] - A - 14); text(c, m > .5 ? 'No sum: a record distinguishes them' : 'Both together', x0, ys[2] - 2 * A - 15, m > .5 ? S : G)
    wave(ys[0], q, A, W, 2.4); wave(ys[1], q + ph, A, B, 2.4); if (m < 1) wave(ys[2], q + ph / 2, A * sum, G, 3.2, 1 - m)
    // the squared amplitude, in the numbers of the paper: each moment alone has 2
    const X = (x1 + w) / 2 + w * .012, bw = Math.min(58, w * .1), y = h * .86, U = h * .066, v = 2 * sum * sum
    line(c, X - bw * .8, y, X + bw * .8, y, M, 1.4)
    c.globalAlpha = 1 - m; c.fillStyle = G; c.fillRect(X - bw / 2, y - v * U, bw, v * U); c.globalAlpha = m; c.fillStyle = W; c.fillRect(X - bw / 2, y - 2 * U, bw, 2 * U); c.fillStyle = B; c.fillRect(X - bw / 2, y - 4 * U, bw, 2 * U - 2); c.globalAlpha = 1
    const top = m > .5 ? 4 : v; text(c, String(Math.round(top)), X, y - top * U - 17, W, math(24), 'center'); text(c, w < 480 ? 'square' : 'Squared sum', X, y + 17, S, undefined, 'center')
  })
  const told = () => { say.textContent = rec ? 'A record distinguishes the two. Their squares add to 4, whatever the second one does.' : ['The two agree. Together they have the square 8.', 'A quarter cycle apart, they have the square 4.', 'Half a cycle apart, they cancel.', 'Three quarters of a cycle apart, they have the square 4.'][k % 4]; key('rec').setAttribute('aria-pressed', String(rec)) }
  const go = async () => { const o = k; k++; told(); await st.tween(700, t => { d = o + t }); if (k === 4) { k = 0; d = 0 } }
  let busy = false
  key('go').onclick = async () => { if (busy) return; busy = true; await go(); busy = false }
  key('rec').onclick = async () => { rec = !rec; const o = m; told(); await st.tween(450, t => { m = o + ((rec ? 1 : 0) - o) * t }) }
  once(box, async on => { for (let i = 0; i < 2 && on(); i++) { busy = true; await go(); busy = false; await wait(650) } })
},
// Composition. Three strips and three strips: a whole of nine, with an arrow at each place.
composition(box) {
  const [say, key] = parts(box), n = 3
  let a = Array(9).fill(0), to = [...a], lit = null, glow = 0, rn = 0, cn = 1
  const whole = () => { for (let i = 1; i < 3; i++) for (let j = 1; j < 3; j++) if ((((to[0] + to[i * 3 + j] - to[i * 3] - to[j]) % 4) + 4) % 4) return false; return true }
  const st = stage(box, (c, w, h) => {
    const g = Math.min(h * .275, w * .2), X = w / 2 - g + g * .28, Y = h * .57 - g + g * .06, ent = !whole()
    if (lit) { c.globalAlpha = glow; c.fillStyle = '#1d3153'; c.beginPath()
      lit.r != null && lit.c != null ? c.roundRect(X + (lit.c - .46) * g, Y + (lit.r - .46) * g, g * .92, g * .92, 8) : lit.r != null ? c.roundRect(X - g * .46, Y + (lit.r - .46) * g, g * 2.92, g * .92, 8) : c.roundRect(X + (lit.c - .46) * g, Y - g * .46, g * .92, g * 2.92, 8)
      c.fill(); c.globalAlpha = 1 }
    for (let i = 0; i < n; i++) {
      const s = g * .115; let x = X - g * .86, y = Y + i * g; line(c, x, y - s * 1.5, x, y + s * 1.5, M, 1.5); disc(c, x, y - s * 1.5, s, W); disc(c, x, y + s * 1.5, s, W)
      x = X + i * g; y = Y - g * .8; line(c, x - s * 1.5, y, x + s * 1.5, y, M, 1.5); disc(c, x - s * 1.5, y, s, B); disc(c, x + s * 1.5, y, s, B)
    }
    for (let i = 0; i < 9; i++) { const x = X + (i % 3) * g, y = Y + (i / 3 | 0) * g, t = a[i] * Math.PI / 2, l = g * .33
      disc(c, x, y, g * .4, null, L, 1.1); arrow(c, x - Math.cos(t) * l, y + Math.sin(t) * l, t, 2 * l, ent ? G : W, 2.8) }
    if (w >= 480) { text(c, 'First system', X - g * 1.12, Y + g, S, undefined, 'right'); text(c, 'Second system', X + g * 2.62, Y - g * .8, S) }
    else { text(c, 'First', X - g * 1.12, Y + g, S, undefined, 'right'); text(c, 'Second', X + g * 2.45, Y - g * .8, S) }
  })
  const go = async sel => {
    lit = sel; const o = [...a]; to = a.map((v, i) => v + ((sel.r == null || sel.r === (i / 3 | 0)) && (sel.c == null || sel.c === i % 3) ? 1 : 0))
    const one = sel.r != null && sel.c != null
    say.textContent = whole() ? (one ? 'The whole is a product again.' : `One strip of the ${sel.r != null ? 'first' : 'second'} system is stepped. Each system still has an amplitude of its own.`) : 'The two systems are entangled. Neither has an amplitude of its own.'
    await st.tween(650, t => { a = o.map((v, i) => v + (to[i] - v) * t); glow = Math.min(1, t * 4) })
    a = to.map(v => v % 4); to = [...a]; st.paint()
  }
  let busy = false
  const act = f => async () => { if (busy) return; busy = true; await go(f()); busy = false }
  key('r').onclick = act(() => ({r: rn++ % 3})); key('c').onclick = act(() => ({c: cn++ % 3})); key('one').onclick = act(() => ({r: 1, c: 1}))
  key('new').onclick = () => { if (busy) return; a = Array(9).fill(0); to = [...a]; lit = null; say.textContent = 'Three strips and three strips make a whole of nine.'; st.paint() }
  once(box, async on => { for (const f of [{r: 0}, {c: 2}, {r: 1, c: 1}]) { if (!on()) return; busy = true; await go(f); busy = false; await wait(650) } })
}}
document.querySelectorAll('[data-fig]').forEach(b => figs[b.dataset.fig](b))
})()
