// Optional offline export. The normal Python corpus build uses the committed assets.
const fs = require('node:fs')
const path = require('node:path')
const { chromium } = require('playwright')
const root = path.resolve(__dirname, '..')
const file = name => path.join(root, name)
const read = name => fs.readFileSync(file(name))
const save = (name, data) => fs.writeFileSync(file(name), data)
const data = (name, type = 'image/svg+xml') => 'data:' + type + ';base64,' + read(name).toString('base64')
const compact = 'assets/apf-compact.svg'
const woven = 'assets/apf-woven.svg'
const navy = '#070c16'

// Preserve the two master drawings. Use an SVG image viewport so the breakpoint
// follows the rendered logo width, independently of the screen width.
function vectorAssets() {
  const artwork = (name, cls, size, inset = 0) => {
    const svg = read(name).toString()
    const box = svg.match(/viewBox="([^"]+)"/)[1]
    const body = svg.slice(svg.indexOf('<g'), svg.lastIndexOf('</svg>'))
    return '<svg class="' + cls + '" x="' + inset + '" y="' + inset + '" width="' + size +
      '" height="' + size + '" viewBox="' + box + '">\n' + body + '\n</svg>\n'
  }
  const style = read(compact).toString().match(/\.st0\{[^}]+\}/)[0]
  const top = '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256" role="img" aria-label="Admissibility Physics">\n<style>\n.apf-small ' + style + '\n'
  save('assets/apf-mark.svg', top + '.apf-detail{display:none}\n@media (min-width:96px){.apf-small{display:none}.apf-detail{display:inline}}\n</style>\n' +
    artwork(compact, 'apf-small', 256) + artwork(woven, 'apf-detail', 256) + '</svg>\n')
  save('favicon.svg', top + '</style>\n<rect width="256" height="256" rx="47" fill="' + navy + '"/>\n' +
    artwork(compact, 'apf-small', 228, 14) + '</svg>\n')
}

// ICO entries contain complete PNGs at the actual tab sizes.
function packICO(entries) {
  const header = Buffer.alloc(6 + entries.length * 16)
  header.writeUInt16LE(1, 2)
  header.writeUInt16LE(entries.length, 4)
  let start = header.length
  entries.forEach(({size, png}, i) => {
    const offset = 6 + 16 * i
    header[offset] = header[offset + 1] = size
    header.writeUInt16LE(1, offset + 4)
    header.writeUInt16LE(32, offset + 6)
    header.writeUInt32LE(png.length, offset + 8)
    header.writeUInt32LE(start, offset + 12)
    start += png.length
  })
  return Buffer.concat([header, ...entries.map(entry => entry.png)])
}

async function icons(page) {
  const entries = []
  for (const size of [16, 32, 48, 96, 180, 192, 512, 'maskable']) {
    const pixels = size === 'maskable' ? 512 : size
    const tab = pixels <= 96
    const image = data(tab ? 'favicon.svg' : woven)
    const side = tab ? pixels : 2 * Math.round(pixels * (size === 'maskable' ? .36 : .41))
    const pos = (pixels - side) / 2
    // Mobile icons are opaque and square. Leave space for the launcher's own crop.
    const url = await page.evaluate(async ({pixels, pos, side, image, tab, navy}) => {
      const canvas = document.createElement('canvas')
      canvas.width = canvas.height = pixels
      const ctx = canvas.getContext('2d')
      if (!tab) {
        ctx.fillStyle = navy
        ctx.fillRect(0, 0, pixels, pixels)
      }
      const img = new Image()
      img.src = image
      await img.decode()
      ctx.drawImage(img, pos, pos, side, side)
      return canvas.toDataURL()
    }, {pixels, pos, side, image, tab, navy})
    const png = Buffer.from(url.split(',')[1], 'base64')
    if (pixels <= 48) entries.push({size, png})
    if (size === 32 || size === 96) save('assets/icons/favicon-' + size + '.png', png)
    if (size === 180) save('apple-touch-icon.png', png)
    if (size === 192 || size === 512) save('assets/icons/apf-' + size + '.png', png)
    if (size === 'maskable') save('assets/icons/apf-maskable-512.png', png)
  }
  save('favicon.ico', packICO(entries))
}

// Keep stable filenames for implicit browser requests and give explicit
// icon links a fresh URL only when the underlying bytes have changed.
function versionIcons() {
  const digest = buffer => require('node:crypto').createHash('sha256').update(buffer).digest('hex').slice(0, 12)
  const version = url => {
    const pathname = url.split('?')[0]
    return pathname + '?v=' + digest(read(pathname.slice(1)))
  }
  const manifest = JSON.parse(read('site.webmanifest'))
  for (const icon of manifest.icons) icon.src = version(icon.src)
  save('site.webmanifest', JSON.stringify(manifest, null, 2) + '\n')
  const template = 'tools/home_icons.html'
  save(template, read(template).toString().replace(/href="(\/[^"]+)"/g, (_, url) => 'href="' + version(url) + '"'))
}

async function previews(page) {
  const fonts = [['Sora','sora','100 800'],['Source','sourcesans3','200 900'],['Plex','ibmplexmono-400','400']]
    .map(([family, name, weight]) => '@font-face{font-family:' + family + ';src:url(' + data('assets/fonts/'+name+'.woff2','font/woff2') + ');font-weight:' + weight + '}').join('')
  const styles = [
    '*{box-sizing:border-box}body{margin:0;width:1200px;height:630px;background:'+navy+';color:#f4f7fd;overflow:hidden}',
    'header{font:585 30px Sora;letter-spacing:-.045em;display:flex;gap:14px;align-items:center;position:absolute;top:48px;left:65px}',
    'main{position:absolute;top:163px;left:68px}small,footer{font:400 20px Plex;letter-spacing:.07em;color:#9bd5ff}',
    'h1{font:585 60px/1.09 Sora;letter-spacing:-.056em;margin:24px 0 0}em{font-weight:480;color:#ffc16a;display:block;transform:translateX(-10px) skew(-10deg);transform-origin:left bottom;font-style:normal}',
    '.strip{position:absolute;top:119px;right:6px;width:670px;mix-blend-mode:screen;filter:contrast(1.10)}',
    'footer{position:absolute;left:68px;bottom:44px;letter-spacing:0;font:460 25px Source;color:#c8d6e7}',
    '.corpus{top:86px}.corpus h1{font-size:86px;margin:58px 0 28px}.corpus p{font:460 30px Source;color:#c8d6e7}',
    '.symbol{position:absolute;top:135px;right:82px;width:360px}.byline{width:1064px;border-top:1px solid #36475e;padding-top:26px;font:400 21px Plex;color:#9bd5ff}'
  ].join('\n')
  const render = async (asset, body) => {
    await page.setContent('<!doctype html><meta charset="utf-8"><style>' + fonts + styles + '</style>' + body)
    await page.evaluate(async () => {
      await Promise.all([...document.images].map(img => img.decode()))
      await document.fonts.ready
      if (![...document.fonts].every(font => font.status === 'loaded')) throw Error('Missing share card font')
    })
    await page.screenshot({path:file('assets/'+asset+'-share.png')})
  }
  await render('apf-distinction',
    '<header><img src="'+data(compact)+'" width="58">Admissibility Physics</header>' +
    '<img class="strip" src="'+data('assets/apf-band.webp','image/webp')+'">' +
    '<main><small>ILLUSTRATED WALKTHROUGH</small><h1>From the logic<br>of distinction<em>to the laws<br>of physics</em></h1></main>' +
    '<footer>Eight steps &nbsp;·&nbsp; Papers &amp; Lean proofs</footer>')
  await render('corpus',
    '<main class="corpus"><small>RESEARCH BY ETHAN BROOKE</small><h1>Admissibility<br><span style="color:#ffc16a">Physics</span></h1>' +
    '<p>Papers · Supplements · Research code</p></main><img class="symbol" src="'+data(woven)+'">' +
    '<footer class="byline">admissibilityphysics.com</footer>')
}

// Keep the mark inside the middle 600 × 600 for square and 2:1 crops.
// This is the same artwork as the large header mark and the page background.
async function interiorPreview(page) {
  const field = data('quantum-chain/assets/lof_equations.svg')
  await page.setContent(`<!doctype html><style>
    body { margin:0; height:630px; display:grid; place-items:center; background:${navy} }
    body::before { content:""; position:fixed; inset:0; background:url("${field}") center 14% / 1210px auto;
      mask-image:linear-gradient(90deg,#000 12%,transparent 37% 63%,#000 88%) }
    body::after { content:""; position:fixed; inset:0;
      background:radial-gradient(ellipse 550px 440px at center,#112747,transparent) }
    img { position:relative; z-index:1; width:492px; height:492px }
    </style><img alt="" src="${data(woven)}">`)
  await page.locator('img').evaluate(img => img.decode())
  await page.screenshot({path:file('assets/apf-symbol-share.png')})
}

async function renderBrand() {
  const browser = await chromium.launch({headless:true, executablePath:process.env.APF_BROWSER})
  try {
    const page = await browser.newPage({viewport:{width:1200,height:630}})
    await page.route('**/*', route => route.abort())
    await interiorPreview(page)
    if (process.argv.includes('--interior-only')) return
    vectorAssets()
    await icons(page)
    versionIcons()
    await previews(page)
    console.log('Rendered the APF symbol, browser and mobile icons, and the share cards.')
  } finally { await browser.close() }
}
renderBrand().catch(error => {console.error(error); process.exitCode = 1})
