"""Validate publication coverage, PDF identity, crawlable links, and search metadata."""
import hashlib, json, pathlib, re, xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse
from modulator_assets import MODULATOR_ALIASES
from share_card import SYMBOL, ALT
ROOT=pathlib.Path(__file__).resolve().parents[1]
BASE='https://admissibilityphysics.com'
data=json.loads((ROOT/'corpus.json').read_text(encoding='utf-8'))
class Document(HTMLParser):
    def __init__(self,text):
        super().__init__(); self.main_nav=[]; self.in_main_nav=False; self.links=[]; self.meta={}; self.canonical=[]; self.ids=set(); self.h1=0; self.ld=[]; self.current_ld=None; self.feed(text)
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a: assert a['id'] not in self.ids; self.ids.add(a['id'])
        if tag=='nav': self.in_main_nav=a.get('aria-label')=='Main navigation'
        if tag=='a' and 'href' in a:
            self.links.append(a['href'])
            if self.in_main_nav: self.main_nav.append(a['href'])
        if tag=='link' and a.get('rel')=='canonical': self.canonical.append(a['href'])
        if tag=='meta':
            key=a.get('name') or a.get('property') or ''
            if key.startswith(('og:', 'twitter:')):
                assert key not in self.meta, ('Duplicate preview tag',key)
            self.meta[key]=a.get('content')
        if tag=='h1': self.h1+=1
        if tag=='script' and a.get('type')=='application/ld+json': self.current_ld=''
    def handle_data(self,value):
        if self.current_ld is not None: self.current_ld+=value
    def handle_endtag(self,tag):
        if tag=='nav': self.in_main_nav=False
        if tag=='script' and self.current_ld is not None: self.ld.append(json.loads(self.current_ld)); self.current_ld=None

items=data['publications']; assert len(items)==75
assert len({x['concept_doi'] for x in items})==75
assert len({x['version_doi'] for x in items})==75
assert [sum(x['family']==f for x in items) for f in ['main','supp','note']]==[44,30,1]
pages=[ROOT/'index.html',ROOT/'walkthrough.html',ROOT/'reading-room.html',ROOT/'start-here.html',ROOT/'topics.html']+[ROOT/'papers'/x['slug']/'index.html' for x in items]
quantum=json.loads((ROOT/'quantum-chain/metadata.json').read_text(encoding='utf-8'))
quantum_pages={ROOT/x['path'] for x in quantum['pages']}
assert len(quantum['pages'])==len(quantum_pages)==9
assert len({p['url'] for p in quantum['pages']})==len(quantum_pages)
assert {ROOT/'quantum-chain/figures.html',ROOT/'quantum-chain/illustrated/index.html'} <= quantum_pages
pages+=sorted(quantum_pages)
docs={p:Document(p.read_text(encoding='utf-8')) for p in pages}

# A preview must be present in the initial HTML, including on the old Reading Room redirect.
for path in [*pages, ROOT/'engine.html']:
    head = Document(path.read_text(encoding='utf-8').split('</head>', 1)[0])
    tags = head.meta
    home = path == ROOT/'index.html'
    expected = BASE+'/assets/apf-distinction-share.png' if home else SYMBOL
    assert tags['og:image'] == tags['twitter:image'] == expected, path
    assert tags['og:image:alt'] == tags['twitter:image:alt'] and tags['og:image:alt'], path
    assert tags['twitter:card'] == 'summary_large_image', path
    assert tags['og:title'] == tags['twitter:title'] and tags['og:title'], path
    assert tags['og:description'] == tags['twitter:description'] == tags['description'], path
    assert [tags['og:url']] == head.canonical, path
    assert (tags['og:image:width'], tags['og:image:height']) == ('1200','630'), path
    if not home:
        assert tags['og:image:alt'] == ALT and tags['og:image:type'] == 'image/png', path
for image_url in (SYMBOL, BASE+'/assets/apf-distinction-share.png'):
    header=(ROOT/urlparse(image_url).path.lstrip('/')).read_bytes()[:24]
    assert header.startswith(b'\x89PNG\r\n\x1a\n'), image_url
    assert (int.from_bytes(header[16:20],'big'), int.from_bytes(header[20:24],'big')) == (1200,630), image_url

# Paper 50 on Prove2Me uses v1.0 for Parts I–VI and v1.1 for the two companions. The walkthrough uses the v1.2 numbering.
chain_path = ROOT/'quantum-chain/index.html'
chain_html = chain_path.read_text(encoding='utf-8')
missions = Document(chain_html.split('id="missions"',1)[1].split('</ol>',1)[0]).links
assert len(missions) == len(set(missions)) == 8
assert all(link.startswith('https://prove2.me/missions/A_Finite_Foundation_') for link in missions)
for num, roman in enumerate(('I', 'II', 'III', 'IV', 'V', 'VI')):
    assert f'_{roman}%C2%A0of%C2%A0VI_' in missions[num]
assert 'Further_Results' in missions[6] and 'Seven_Claims' in missions[7]
for step, part in [('1',1), ('2',1), ('3',2), ('4',1), ('5',2), ('6',3),
                   ('7',4), ('7-symmetry',4), ('8',4)]:
    section = chain_html.split(f'id="step-{step}"',1)[1].split('</section>',1)[0]
    assert missions[part-1] in Document(section).links, step
    assert 'Prove2Me · v1.0 · Part' in section, step
    if step == '8': assert missions[7] in Document(section).links
collection = 'https://prove2.me/collections/a-finite-foundation-for-quantum-mechanics-from-bits-and-records'
for n in ('index.html','quantum-chain/index.html','start-here.html',
          'papers/paper-50/index.html','papers/paper-50-supplement/index.html'):
    assert collection in docs[ROOT/n].links, n

for p,doc in docs.items():
    if p != ROOT/'quantum-chain/illustrated/index.html':
        home = p == ROOT/'index.html'
        expected = ['#top' if home else '/', '/start-here.html', '/quantum-chain/',
                    '/topics.html', '/reading-room.html', '#about' if home else '/#about',
                    'https://github.com/Ethan-Brooke']
        assert doc.main_nav == expected, (p,'main navigation',doc.main_nav)
    assert doc.h1==1,(p,'h1')
    assert len(doc.canonical)==1 and doc.ld,(p,'canonical/schema')
    if p not in quantum_pages: assert doc.meta.get('google-site-verification')=='6KBIcwg6eXbbDcDEM0nbGjV3O8TIHdGMN2r_5wrJUMw'
    assert 'noindex' not in doc.meta.get('robots','')
    for link in doc.links:
        u=urlparse(link)
        if u.scheme and u.netloc!='admissibilityphysics.com': continue
        if u.scheme=='mailto': continue
        dest=ROOT/unquote(u.path).lstrip('/') if u.path.startswith('/') else p.parent/unquote(u.path)
        if not u.path: dest=p
        if dest.is_dir(): dest=dest/'index.html'
        assert dest.exists(),(p,link,'broken link')
        if u.fragment and dest.suffix=='.html':
            target=docs.get(dest) or Document(dest.read_text(encoding='utf-8'))
            assert u.fragment in target.ids,(p,link,'broken fragment')
guide=ROOT/'quantum-chain/illustrated/index.html'
route='/quantum-chain/illustrated/'
assert {'occupant','crossing','re-entry','pair','ring','turn'} <= docs[guide].ids
assert all(route in docs[p].links for p in (ROOT/'quantum-chain/v1-9.html', ROOT/'quantum-chain/index.html', ROOT/'quantum-chain/figures.html'))
assert all('/quantum-chain/' in docs[ROOT/'papers'/x['slug']/'index.html'].links for x in items)
for x in items:
    p=ROOT/'papers'/x['slug']; doc=docs[p/'index.html']; pdf=p/x['pdf']['filename']; raw=pdf.read_bytes()
    assert len(raw)==x['pdf']['size'] and hashlib.md5(raw).hexdigest()==x['pdf']['checksum'].split(':')[1]
    assert len(raw)<5_000_000
    assert doc.canonical==[x['url']]
    assert doc.meta['citation_title']==x['title']
    assert doc.meta['citation_doi']==x['version_doi']
    assert doc.meta['citation_publication_date']==x['publication_date'].replace('-','/')
    assert unquote(doc.meta['citation_pdf_url']).rsplit('/',1)[0]==x['url'].rstrip('/')
    assert x['url'].replace(BASE,'') in docs[ROOT/'reading-room.html'].links
    assert doc.ld[0]['identifier']['value']==x['version_doi']
    assert not re.search(r'/bracehtip|\ufffd|\x00', ' '.join(x['abstract'])),(x['slug'],'bad text')
sitemap=ET.parse(ROOT/'sitemap.xml'); locations=[x.text for x in sitemap.findall('.//{*}loc')]
assert set(locations)=={BASE+'/',BASE+'/walkthrough.html',BASE+'/reading-room.html',BASE+'/start-here.html',BASE+'/topics.html'}|{x['url'] for x in items}|{x['url'] for x in quantum['pages']}
assert len(locations)==len(pages)==89 and len(locations)==len(set(locations))
assert 'Sitemap: '+BASE+'/sitemap.xml' in (ROOT/'robots.txt').read_text()
print(json.dumps({'publications':75,'html_pages':len(pages),'verified_pdf_checksums':75,'abstracts':sum(bool(x['abstract']) for x in items),'sitemap_urls':len(locations),'internal_links':'PASS','metadata':'PASS','pdf_size_under_5_MB':'PASS'},indent=2))

routes=json.loads((ROOT/'corpus-routes.json').read_text(encoding='utf-8'))
assert len(routes['papers'])==44
assert {p['paper'] for p in routes['papers']}=={x['paper'] for x in items}
assert all(set(p)=={'paper','title','topics','documents'} for p in routes['papers'])
assert {d['version_doi'] for p in routes['papers'] for d in p['documents']}=={x['version_doi'] for x in items}
assert routes['publication_manifest_sha256']==hashlib.sha256((ROOT/'corpus.json').read_bytes()).hexdigest()
for x in items:
    assert x['url'].replace(BASE,'') in docs[ROOT/'topics.html'].links
assert 'papers/paper-13-supplement/' in (ROOT/'start-here.html').read_text(encoding='utf-8')
print('Public topic coverage, exact editions and public-only field projection: PASS')

# The walkthrough is embedded in real pages. Check the visible anchors as
# well as the index and the social images on every rebuild.
tour = json.loads((ROOT/'walkthrough.json').read_text(encoding='utf-8'))
front = docs[ROOT/'walkthrough.html']
resource = docs[guide]
home_ld = front.ld[0]['@graph'][-1]
assert len(tour['steps']) == 8 and len(tour['ring']['stages']) == 6
assert tour['steps'] == home_ld['mainEntity']['itemListElement']
assert [v['url'] for v in tour['demonstrations']] == [v['url'] for v in home_ld['hasPart']]
assert len(tour['demonstrations']) == 18
notes=tour['quantumNotes']
assert notes['url']==BASE+'/walkthrough.html#quantum-notes' and 'quantum-notes' in front.ids
assert len(notes['items'])==len(set(v['url'] for v in notes['items']))==13
for item in notes['items']:
    for target in (item['url'],item['example']):
        fragment=urlparse(target).fragment
        assert fragment in front.ids and '#'+fragment in front.links, target
    assert item['name'] and item['description']
assert 'inner-product' in front.ids and '#inner-product' in front.links
assert tour['quantumChain']['innerProduct']==BASE+'/walkthrough.html#inner-product'
assert sum(v['url']==BASE+'/walkthrough.html#inner-product' for v in tour['demonstrations']) == 1
assert 'record-growth' in front.ids and '#record-growth' in front.links
assert tour['quantumChain']['recordCosts']==BASE+'/walkthrough.html#record-growth'
assert sum(v['url']==BASE+'/walkthrough.html#record-growth' for v in tour['demonstrations']) == 1
assert 'record-test' in front.ids
assert sum(v['url']==BASE+'/walkthrough.html#record-test' for v in tour['demonstrations']) == 1
assert tour['quantumChain']['version']==quantum['version']
assert tour['quantumChain']['doi']==quantum['version_doi']
assert tour['quantumChain']['summary']==quantum['software']['description']
assert len(tour['ring']['E4']['sources']) == 6
for page in [front,resource]:
    assert {'memory','two-memories','why-eight','ring-transcript'} <= page.ids
    for link in tour['ring']['E4']['sources']: assert link['url'] in page.links
    assert '#why-eight' in page.links
    assert '#two-memories' in page.links
for f in ['llms.txt','quantum-chain/llms.txt','README.md','walkthrough.json']:
    source=(ROOT/f).read_text(encoding='utf-8')
    assert '#why-eight' in source and '#two-memories' in source
    for ref in re.findall(r'https://admissibilityphysics\.com/[^()\s"\]\']+',source):
        u=urlparse(ref.rstrip('.,'))
        dest=ROOT/u.path.lstrip('/')
        if dest.is_dir():dest=dest/'index.html'
        assert dest.is_file(),(f,ref)
        if u.fragment: assert u.fragment in docs[dest].ids,(f,ref)
print('Walkthrough index, E4 sources, reading routes and share images: PASS')

# Verify current release and catalog information separately from historical publication dates.
from datetime import date
day = date.fromisoformat(data['updated'])
label = f"{day:%B} {day.day}, {day.year}"
assert routes['publication_manifest_reviewed'] == data['updated']
for f in [ROOT/'index.html', ROOT/'reading-room.html', ROOT/'topics.html', ROOT/'start-here.html'] + [ROOT/'papers'/x['slug']/'index.html' for x in items]:
    assert 'Editions checked against Zenodo on '+label in f.read_text(encoding='utf8'), f
figures=(ROOT/'quantum-chain/figures.html').read_text(encoding='utf8')
assert figures.count('<figure id="fig-')==8
for i in range(7):
    panel=figures.split('<figure id="fig-'+str(i)+'"')[1].split('</figure>')[0]
    assert quantum['version'] in panel and 'Nor are K4, K5 or the trace rule' not in panel
assert quantum['version_doi'] in figures and quantum['version_doi'] in (ROOT/'tools/quantum_companion.html').read_text(encoding='utf8')
assert 'id="proof"' in (ROOT/'quantum-chain/index.html').read_text(encoding='utf8')
print('Catalog dates, figure versions, formal release and companion links: PASS')

# Direct entry points from the reading guide must still land on the right experiment.
guide = (ROOT/'start-here.html').read_text(encoding='utf-8')
assert (ROOT/'tools/start_here.html').read_text(encoding='utf-8').strip() in guide
for target in docs[ROOT/'start-here.html'].links:
    if '#' not in target or not target.startswith(('/', '#')):
        continue
    path, anchor = target.split('#', 1)
    local = ROOT / (path.lstrip('/') if path else 'start-here.html')
    if local.is_dir():
        local = local/'index.html'
    assert f'id="{anchor}"' in local.read_text(encoding='utf-8'), target
print('Start Here template and walkthrough links: PASS')

# Old embeds and saved links should never fall back to the earlier modulator.
for source, aliases in MODULATOR_ALIASES.items():
    artwork = (ROOT/source).read_bytes()
    if source.endswith('.svg'):
        edges = [el.attrib['data-edge'] for el in ET.fromstring(artwork).iter() if 'data-edge' in el.attrib]
        assert sorted(edges) == sorted('80 84 70 64 01 02 43 45 21 35 16 57 23 32 67 76'.split()), source
    for alias in aliases:
        assert (ROOT/alias).read_bytes() == artwork, alias
for path in ['walkthrough.html', 'quantum-chain/illustrated/index.html']:
    page = (ROOT/path).read_text(encoding='utf-8')
    assert '/assets/e4-memories.svg' in page and 'Original circular drawing' not in page, path
print('Modulator connections and previous image URLs: PASS')

# Catch pages left on an older theme after a template or board change.
wave = ROOT/'assets/wave.css'
revision = hashlib.sha256(wave.read_bytes()).hexdigest()[:12]
link = f'<link rel="stylesheet" href="/assets/wave.css?v={revision}">'
assert (ROOT/'quantum-chain/assets/lof_equations.svg').is_file()
assert '../quantum-chain/assets/lof_equations.svg' in wave.read_text(encoding='utf-8')
for path in [*pages, ROOT/'engine.html']:
    markup = path.read_text(encoding='utf-8')
    assert markup.count(link) == markup.count('href="/assets/wave.css') == 1, path
    assert re.search(r'<html\b[^>]*\bclass="[^"]*\bwave\b', markup), path
    assert markup.count('name="theme-color" content="#070c16"') == 1, path
home = (ROOT/'index.html').read_text(encoding='utf-8')
# The homepage is short. The long walkthrough has a page of its own, and old links into it are passed on.
assert 'id="walkthrough"' not in home and 'location.replace("/walkthrough.html"+location.hash)' in home
assert '/papers/paper-50/Paper_50_Central_Argument_v1.0.pdf' in home and home.count('data-strip') == 1
# The 3D generator is shared by the two separately maintained entry points.
assert '#strip-model' in docs[ROOT/'index.html'].links
for entry in ('index.html', 'walkthrough.html'):
    markup = (ROOT/entry).read_text(encoding='utf-8')
    assert {'strip-model','stage','mw-chart','mw-play','lap-progress'} <= docs[ROOT/entry].ids, entry
    for asset in ('apf-home.js', 'strip-wave.css'):
        revision = hashlib.sha256((ROOT/'assets'/asset).read_bytes()).hexdigest()[:12]
        assert f'"/assets/{asset}?v={revision}"' in markup, (entry, asset)
chain = (ROOT/'quantum-chain/index.html').read_text(encoding='utf-8')
assert [f'id="step-{i}"' in chain for i in range(1,9)] == [True]*8 and 'id="boards"' in chain
home_revision = hashlib.sha256((ROOT/'assets/wave-home.css').read_bytes()).hexdigest()[:12]
assert f'href="/assets/wave-home.css?v={home_revision}"' in home
assert home.count('id="linescape"') == 1
print(f'Wave styles and shared equation background on {len(pages)+1} pages: PASS')

# Keep the APF wordmark selectable and verify the same local font files on all routes.
font_dir = ROOT/'assets/fonts'
font_sources = json.loads((font_dir/'sources.json').read_text(encoding='utf-8'))
font_css = wave.read_text(encoding='utf-8')
assert {entry['name'] for entry in font_sources} == {'Sora','Source Sans 3','IBM Plex Mono','STIX Two Text'}
for entry in font_sources:
    filename = entry['file']
    font = (font_dir/filename).read_bytes()
    assert font[:4] == b'wOF2' and hashlib.sha256(font).hexdigest() == entry['sha256'], filename
    assert f'url("fonts/{filename}")' in font_css, filename
    assert (font_dir/(entry['name'].lower().replace(' ', '')+'-OFL.txt')).is_file(), filename
for path in [*pages, ROOT/'engine.html']:
    page = path.read_text(encoding='utf-8')
    assert 'fonts.googleapis.com' not in page and '/assets/apf-name.webp' not in page, path
    for face in ('sora', 'sourcesans3'):
        assert page.count(f'as="font" href="/assets/fonts/{face}.woff2"') == 1, path
for path in [ROOT/'index.html', ROOT/'start-here.html']:
    assert '<span class="wordmark">Admissibility Physics</span>' in path.read_text(encoding='utf-8'), path
print('Local webfonts, licenses, text wordmark and font preloads: PASS')

# Match the responsive header and versioned icon links on every public route.
icon_links = (ROOT/'tools/home_icons.html').read_text(encoding='utf-8').strip()
for path in [*pages, ROOT/'engine.html']:
    markup = path.read_text(encoding='utf-8')
    assert markup.count(icon_links) == 1, path
    if path.name != 'engine.html':
        assert markup.count('src="/assets/apf-mark.svg"') == 1, path
    assert not re.search(r'/assets/(?:esb-symbol(?:-light)?|apf-silver-mark)\.svg', markup), path

mark = (ROOT/'assets/apf-mark.svg').read_text(encoding='utf-8')
assert '@media (min-width:96px)' in mark
for version in ('compact', 'woven'):
    artwork = (ROOT/f'assets/apf-{version}.svg').read_text(encoding='utf-8')
    assert artwork[artwork.index('<g'):artwork.rindex('</svg>')] in mark
manifest = json.loads((ROOT/'site.webmanifest').read_text(encoding='utf-8'))
assert {(a['sizes'], a['purpose']) for a in manifest['icons']} == {
    ('192x192', 'any'), ('512x512', 'any'), ('512x512', 'maskable')}
icons = re.findall(r'href="([^"]+)"', icon_links) + [a['src'] for a in manifest['icons']]
assert len(icons) == 9
for icon in icons:
    url = urlparse(icon)
    content = (ROOT/url.path.lstrip('/')).read_bytes()
    assert url.query == 'v=' + hashlib.sha256(content).hexdigest()[:12], icon
    if url.path.endswith('.png'):
        size = 180 if url.path == '/apple-touch-icon.png' else int(url.path.split('-')[-1][:-4])
        assert content[1:4] == b'PNG' and content[16:24] == size.to_bytes(4, 'big') * 2, icon
print('Responsive header, icon revisions and home-screen assets: PASS')
