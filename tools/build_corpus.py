"""Build the static public corpus from reviewed publication metadata. No network needed."""
from pathlib import Path
from datetime import date
import hashlib, html, json, re, xml.etree.ElementTree as ET
from urllib.parse import quote
from modulator_assets import MODULATOR_ALIASES

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://admissibilityphysics.com'
DATA = json.loads((ROOT / 'corpus.json').read_text(encoding='utf-8'))
ITEMS = DATA['publications']
DATE = DATA['updated']
check_day = date.fromisoformat(DATE)
CATALOG_CHECK = f"{check_day:%B} {check_day.day}, {check_day.year}"

WALKTHROUGH_URL = 'https://ethan-brooke.github.io/APF-Paper-0-What-Physics-Permits/walkthroughs/'
PAGE_UPDATES = {BASE+'/':'2026-12-06', BASE+'/reading-room.html':'2026-12-06', BASE+'/papers/paper-0/':'2026-12-06'}
def stylesheet(filename):
    version = hashlib.sha256((ROOT / 'assets' / filename).read_bytes()).hexdigest()[:12]
    return f'<link rel="stylesheet" href="/assets/{filename}?v={version}">'

FONT_HINTS = '<link rel="preload" as="font" href="/assets/fonts/sora.woff2" type="font/woff2" crossorigin><link rel="preload" as="font" href="/assets/fonts/sourcesans3.woff2" type="font/woff2" crossorigin>'
CORPUS_CSS = stylesheet('corpus.css')
WAVE_CSS = stylesheet('wave.css')
WAVE_HOME_CSS = stylesheet('wave-home.css')
ICONS = (ROOT / 'tools/home_icons.html').read_text(encoding='utf-8')

PERSON = {'@type':'Person','@id':BASE+'/#author','name':'Ethan Brooke','alternateName':'E. S. Brooke','identifier':'https://orcid.org/0009-0001-2261-4682','sameAs':['https://orcid.org/0009-0001-2261-4682','https://openalex.org/A5134431994','https://www.semanticscholar.org/author/Ethan-Brooke/91664375','https://scholar.google.com/citations?user=nghp6kAAAAAJ']}
QC = json.loads((ROOT/'quantum-chain/metadata.json').read_text(encoding='utf-8'))
QC_COMPANION = (ROOT/'tools/quantum_companion.html').read_text(encoding='utf-8').strip()
QC_HOME = (ROOT/'tools/quantum_home_card.html').read_text(encoding='utf-8').strip() + '\n'
# Editorial pages can change independently of the formal release and paper manifest.
for path in ('/', '/quantum-chain/', '/quantum-chain/figures.html', '/quantum-chain/illustrated/'):
    PAGE_UPDATES[BASE+path] = '2026-12-21'
PAGE_UPDATES[BASE+'/'] = PAGE_UPDATES[BASE+'/quantum-chain/illustrated/'] = '2026-12-23'
for path in ('/start-here.html','/reading-room.html','/topics.html','/papers/paper-0/','/papers/paper-5/', '/quantum-chain/', '/quantum-chain/figures.html'):
    PAGE_UPDATES[BASE+path] = '2026-12-23'
# Apply the installed software release date after historical page updates.
PAGE_UPDATES.update({BASE+path: QC['updated'] for path in ('/', '/reading-room.html', '/papers/paper-5/', '/papers/paper-5-supplement/')})
PAGE_UPDATES.update({p['url']: QC['updated'] for p in QC['pages']})
PAGE_UPDATES[BASE+'/start-here.html'] = PAGE_UPDATES[BASE+'/topics.html'] = '2026-12-24'
for path in ('/', '/quantum-chain/illustrated/', '/quantum-chain/figures.html'):
    PAGE_UPDATES[BASE+path] = max(PAGE_UPDATES[BASE+path], '2026-12-26')
PAGE_UPDATES[BASE+'/'] = max(PAGE_UPDATES[BASE+'/'], '2026-12-27')
WALK_TITLE = 'Admissibility Physics Framework (APF) | Ethan Brooke'
WALK_DESCRIPTION = 'Explore APF with Ethan Brooke. Follow one construction in Spencer-Brown’s calculus from a distinction to quantum measurements, with interactive rings and Lean proofs.'
WALK_IMAGE = BASE+'/assets/apf-distinction-share.png'
WALK_ALT = 'Eight marks on a silver Möbius strip. From the logic of distinction to the laws of physics.'
e = html.escape

def url(item): return BASE + '/papers/' + item['slug'] + '/'
def href(item): return '/papers/' + item['slug'] + '/'
def pdf_url(item): return url(item) + quote(item['pdf']['filename'])
def title(item):
    return re.sub(r'^APF (?:Paper \d+(?: Technical Supplement)?|Engine) (?:—|–) ', '', item['title'])
def kind(item): return {'main':'Main paper','supp':'Technical supplement','note':'Application note'}[item['family']]
def number(item): return 'Engine · Paper 21' if item['paper'] == 21 else f"Paper {item['paper']}"
def meta(name, value, prop=False): return f'<meta {"property" if prop else "name"}="{name}" content="{e(str(value), quote=True)}">'
def ld(value): return '<script type="application/ld+json">'+json.dumps(value,ensure_ascii=False).replace('<','\\u003c')+'</script>'

LOGO = '<img src="/assets/apf-mark.svg" width="56" height="56" alt="" style="display:block">'
NAV = f'<a class="skip" href="#main">Skip to content</a><header class="site-header"><nav class="wrap nav" aria-label="Main navigation"><a class="brand" href="/">{LOGO}<span>Admissibility<span class="cyan"> Physics</span></span></a><div class="nav-links"><a href="/start-here.html">Start here</a><a href="/quantum-chain/">The Quantum Chain</a><a href="/topics.html">Topics</a><a href="/reading-room.html">Reading Room</a><a href="/#about">About</a><a href="https://github.com/Ethan-Brooke">Code ↗</a></div></nav></header>'
FOOT = '<footer><div class="wrap footer-grid"><div><a class="brand" href="/">Admissibility Physics</a><p>Research by Ethan Brooke · E. S. Brooke<br><a href="https://orcid.org/0009-0001-2261-4682">ORCID 0009-0001-2261-4682</a></p></div><div><a href="/start-here.html">Reading guide</a><a href="/topics.html">Browse by topic</a><a href="/reading-room.html">Complete Reading Room</a><a href="/corpus.bib">Bibliography (BibTeX)</a><a href="/corpus.json">Publication metadata (JSON)</a><a href="/sitemap.xml">Sitemap</a></div><div><a href="https://github.com/Ethan-Brooke/APF-Engine">Public code repository ↗</a><a href="https://zenodo.org/communities/admissibility_physics/records">Zenodo community ↗</a><a href="mailto:brooke.ethan@gmail.com">Contact the author</a></div></div><div class="wrap footer-note">Published editions are preserved as deposited on Zenodo. Each work carries its own premises, scope, and publication history. · Editions checked against Zenodo on '+CATALOG_CHECK+'.</div></footer>'

def page(page_title, description, canonical, body, schema, extra='', script=''):
    is_home = canonical == BASE + '/'
    nav, body_tag = NAV, '<body>'
    if canonical == BASE + '/start-here.html':
        nav = (ROOT/'tools/home_navigation.html').read_text(encoding='utf-8').strip()
        nav = nav.replace('href="#top"', 'href="/"').replace('href="#about"', 'href="/#about"')
        nav = nav.replace('href="/start-here.html"', 'href="/start-here.html" aria-current="page"')
    image = WALK_IMAGE if is_home else BASE+'/assets/corpus-share.png'
    alt = WALK_ALT if is_home else 'Admissibility Physics — research by Ethan Brooke'
    if is_home:
        nav = (ROOT/'tools/home_navigation.html').read_text(encoding='utf-8').strip()
        body_tag = '<body id="top">'
        extra += meta('og:site_name','Admissibility Physics',True) + meta('author','Ethan Brooke')
        extra += ''.join(meta('twitter:'+k,v) for k,v in [('title',page_title),('description',description),('image',image),('image:alt',alt)])
        extra += '<link rel="alternate" type="application/json" href="/walkthrough.json" title="APF walkthrough and experiment index">'
        css = hashlib.sha256((ROOT/'assets/apf-home.css').read_bytes()).hexdigest()[:12]
        js = hashlib.sha256((ROOT/'assets/apf-home.js').read_bytes()).hexdigest()[:12]
        extra += f'<link rel="stylesheet" href="/assets/apf-home.css?v={css}">'
        ring_js = hashlib.sha256((ROOT/'assets/apf-modulator.js').read_bytes()).hexdigest()[:12]
        script += f'<script defer src="/assets/apf-modulator.js?v={ring_js}"></script>'
        tour_js = hashlib.sha256((ROOT/'assets/apf-walkthrough.js').read_bytes()).hexdigest()[:12]
        script += f'<script defer src="/assets/apf-walkthrough.js?v={tour_js}"></script>'

        script += f'<script src="/assets/apf-home.js?v={js}"></script>'
    return f'''<!DOCTYPE html>
<html lang="en" class="wave"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(page_title)}</title>{meta('description',description)}
<link rel="canonical" href="{e(canonical)}">{meta('theme-color','#070c16')}
{meta('og:type','website',True)}{meta('og:title',page_title,True)}{meta('og:description',description,True)}{meta('og:url',canonical,True)}
{meta('og:image',image,True)}{meta('og:image:width','1200',True)}{meta('og:image:height','630',True)}{meta('og:image:alt',alt,True)}{meta('twitter:card','summary_large_image')}
{meta('google-site-verification','6KBIcwg6eXbbDcDEM0nbGjV3O8TIHdGMN2r_5wrJUMw')}{meta('msvalidate.01','7C144E0AFEAFA2F003808B7793DA8586') if canonical == BASE+'/' else ''}
{ICONS}{FONT_HINTS}{CORPUS_CSS}{extra}{WAVE_CSS}{WAVE_HOME_CSS if is_home else ''}{ld(schema)}
<script async src="https://www.googletagmanager.com/gtag/js?id=G-5S7SQM5X1V"></script><script>window.dataLayer=window.dataLayer||[];function gtag(){{dataLayer.push(arguments);}}gtag('js',new Date());gtag('config','G-5S7SQM5X1V');</script>
</head>{body_tag}{nav}<main id="main">{body}</main>{FOOT}{script}</body></html>'''

def paper_schema(item):
    s = {'@context':'https://schema.org','@type':'ScholarlyArticle','@id':url(item),'url':url(item),'name':item['title'],'headline':item['title'],'author':PERSON,'datePublished':item['publication_date'],'version':item['version'],'inLanguage':'en','isAccessibleForFree':True,'license':'https://creativecommons.org/licenses/by/4.0/','identifier':{'@type':'PropertyValue','propertyID':'DOI','value':item['version_doi']},'sameAs':'https://doi.org/'+item['version_doi'],'isPartOf':{'@type':'CollectionPage','@id':BASE+'/reading-room.html'},'encoding':{'@type':'MediaObject','contentUrl':pdf_url(item),'encodingFormat':'application/pdf'},'creativeWorkStatus':'Preprint'}
    if item['abstract']: s['abstract']='\n\n'.join(item['abstract'])
    related = [x for x in ITEMS if x['paper']==item['paper'] and x!=item]
    if related: s['isRelatedTo']=[{'@type':'ScholarlyArticle','@id':url(x),'name':x['title']} for x in related]
    return s

def walkthrough_link(item, button=False):
    if item['slug'] != 'paper-0': return ''
    css = ' class="button"' if button else ''
    return f'<a{css} href="{WALKTHROUGH_URL}">Paper 0 visual guide · 8 chapters →</a>'

def write_paper(item):
    extra=''.join([meta('citation_title',item['title']),meta('citation_author','Brooke, Ethan'),meta('citation_publication_date',item['publication_date'].replace('-','/')),meta('citation_doi',item['version_doi']),meta('citation_pdf_url',pdf_url(item)),meta('citation_abstract_html_url',url(item)),meta('citation_language','en'),meta('DC.identifier','doi:'+item['version_doi'])])
    related=[x for x in ITEMS if x['paper']==item['paper'] and x!=item]
    related_html=''.join(f'<li><a href="{href(x)}">{e(kind(x))}: {e(title(x))}</a> <span class="muted">· v{e(x["version"])}</span></li>' for x in related)
    abstract = ('<h2>Abstract</h2><div class="abstract">'+''.join('<p>'+e(p)+'</p>' for p in item['abstract'])+'</div><p class="small muted">Text transcribed from the published edition. The PDF preserves the original mathematical notation and layout.</p>') if item['abstract'] else '<h2>Read the technical supplement</h2><p>This edition opens with its purpose and formal content rather than a separate abstract. The complete published text is freely available in the PDF.</p>'
    cite=f'Brooke, E. S. ({item["publication_date"][:4]}). {item["title"]} (Version {item["version"]}). Zenodo. https://doi.org/{item["version_doi"]}'
    body=f'''<div class="wrap paper"><div class="breadcrumb"><a href="/reading-room.html">Reading Room</a><span aria-hidden="true">/</span>{e(number(item))}</div>
<header class="paper-heading"><p class="eyebrow">{e(number(item))} · {e(kind(item))}</p><h1>{e(title(item))}</h1><p class="byline"><a href="https://orcid.org/0009-0001-2261-4682">Ethan Brooke (E. S. Brooke)</a></p><p class="muted">Version {e(item['version'])} · Published <time datetime="{item['publication_date']}">{item['publication_date']}</time> · Open access</p><div class="actions"><a class="button primary" href="{pdf_url(item)}">Read the PDF <span class="button-note">{item['pdf']['size']/1000000:.2f} MB</span></a><a class="button" href="https://doi.org/{item['version_doi']}">Published record ↗</a>{walkthrough_link(item, True)}</div></header>
<div class="paper-grid"><article class="reading-copy">{abstract}<section class="citation"><h2>Cite this edition</h2><p>{e(cite)}</p><a href="citation.bib" download>Download BibTeX</a></section>{'<section><h2>Companion works</h2><ul class="related">'+related_html+'</ul></section>' if related else ''}</article>
<aside aria-label="Publication details"><h2>Publication details</h2><dl><dt>Version</dt><dd>{e(item['version'])}</dd><dt>Published</dt><dd>{item['publication_date']}</dd><dt>Edition DOI</dt><dd><a href="https://doi.org/{item['version_doi']}">{item['version_doi']}</a></dd><dt>All versions</dt><dd><a href="https://doi.org/{item['concept_doi']}">{item['concept_doi']}</a></dd><dt>License</dt><dd><a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></dd><dt>Repository</dt><dd>Zenodo</dd></dl><p class="small">We verified this edition against Zenodo on {CATALOG_CHECK}. Use the edition DOI to cite this PDF. The all-versions DOI leads to the publication history.</p><a href="/reading-room.html">← All 73 publications</a></aside></div></div>'''
    if item['slug']=='paper-0':
        body=body.replace('</article>\n<aside','<section><h2>Explore the framework</h2><p>Start with <a href="/#distinction">a single distinction</a> and follow the <a href="/#walkthrough">eight-step APF walkthrough</a> from physical records to composite systems.</p></section></article>\n<aside')
    if item['paper'] == 5: body = body.replace('</article>\n<aside', QC_COMPANION + '</article>\n<aside')
    path=ROOT/'papers'/item['slug']; path.mkdir(parents=True,exist_ok=True)
    (path/'index.html').write_text(page(item['title']+' | Admissibility Physics',f"{item['title']}. Ethan Brooke. Version {item['version']}, published {item['publication_date']}. Open-access PDF, publication details, and citation.",url(item),body,paper_schema(item),extra),encoding='utf-8')
    (path/'citation.bib').write_text(bib(item),encoding='utf-8')

def bib(item):
    return f'''@misc{{brooke_{item['slug'].replace('-','_')},
  author = {{Brooke, Ethan}},
  title = {{{{{item['title']}}}}},
  year = {{{item['publication_date'][:4]}}},
  date = {{{item['publication_date']}}},
  version = {{{item['version']}}},
  publisher = {{Zenodo}},
  doi = {{{item['version_doi']}}},
  url = {{https://doi.org/{item['version_doi']}}}
}}
'''

def card(item):
    return f'<article class="catalog-entry" data-family="{item["family"]}" data-search="{e(item["title"]+" "+item["concept_doi"]+" "+item["version_doi"]+" "+item["version"],quote=True)}" id="{item["slug"]}"><div class="entry-number">{e(number(item))}<span>{e(kind(item))}</span></div><div><h3><a href="{href(item)}">{e(title(item))}</a></h3><p class="entry-meta">Version {e(item["version"])} · <time datetime="{item["publication_date"]}">{item["publication_date"]}</time></p><div class="entry-links"><a href="{href(item)}">Publication page →</a><a href="{pdf_url(item)}">PDF</a><a href="https://doi.org/{item["version_doi"]}">Zenodo ↗</a>{walkthrough_link(item)}</div></div></article>'

def build_reading_room():
    entries=[]
    for n,(label,subset) in enumerate([('Papers 0–10',[x for x in ITEMS if x['paper']<=10]),('Papers 11–28',[x for x in ITEMS if 10<x['paper']<=28]),('Papers 29–39',[x for x in ITEMS if 28<x['paper']<=39]),('Papers 40–48',[x for x in ITEMS if 39<x['paper']])]):
        entries.append(f'<section class="catalog-group" id="range-{n}"><h2>{label}</h2>'+''.join(card(x) for x in subset)+'</section>')
    body='''<header class="hero"><div class="wrap"><p class="eyebrow">The Admissibility Physics Reading Room</p><h1>The whole corpus.<br><span class="cyan">A place for every paper.</span></h1><p class="lede">Read the published papers, follow their technical supplements, and cite the exact edition. Every publication is freely available here and on Zenodo.</p><div class="stats"><span><strong>73</strong> publications</span><span><strong>43</strong> main works</span><span><strong>29</strong> supplements</span><span><strong>1</strong> application note</span></div><p class="small">Published editions verified against Zenodo on '''+CATALOG_CHECK+'''.</p></div></header>
<div class="wrap"><section class="start-panel" aria-labelledby="start-title"><div><p class="eyebrow">New to the series?</p><h2 id="start-title">Start with the overview.<br>Then open the core.</h2></div><div><p><a href="/#walkthrough">Start with the illustrated walkthrough</a> to see how a distinction leads to questions about measurement and memory.</p><p><a href="/papers/paper-0/">Paper 0 · What Physics Permits</a> introduces the program.</p><p><a href="/papers/paper-13/">Paper 13 · The Minimal Admissibility Core</a> states the commitments and their limits, with its <a href="/papers/paper-13-supplement/">technical supplement</a>.</p><p class="small">Main papers and supplements are separate publications, with their own versions and DOIs. Numbering follows the published series.</p></div></section>
<section id="guide" class="catalog"><div id="extensions"></div><div class="catalog-heading"><h2>All publications</h2><div class="downloads"><a href="/corpus.bib">BibTeX</a><a href="/corpus.json">JSON</a></div></div><form class="filters" role="search" onsubmit="return false"><div><label for="search">Find a publication</label><input id="search" type="search" placeholder="Title, paper number, version, or DOI" autocomplete="off"></div><div><label for="kind">Publication type</label><select id="kind"><option value="all">All publications</option><option value="main">Main papers</option><option value="supp">Technical supplements</option><option value="note">Application note</option></select></div></form><p id="result-count" class="small" role="status" aria-live="polite">Showing all 73 publications</p><div class="jump-links" aria-label="Jump to paper range"><a href="#range-0">0–10</a><a href="#range-1">11–28</a><a href="#range-2">29–39</a><a href="#range-3">40–48</a></div>'''+''.join(entries)+'''<p id="empty" hidden>No publications match. Try a shorter title or another publication type.</p></section></div>'''
    body = body.replace('<section id="guide" class="catalog">', QC_COMPANION + '\n<section id="guide" class="catalog">')
    schema={'@context':'https://schema.org','@type':'CollectionPage','@id':BASE+'/reading-room.html','name':'Admissibility Physics Reading Room','url':BASE+'/reading-room.html','dateModified':PAGE_UPDATES.get(BASE+'/reading-room.html',DATE),'author':PERSON,'mainEntity':{'@type':'ItemList','numberOfItems':len(ITEMS),'itemListElement':[{'@type':'ListItem','position':n+1,'url':url(x),'name':x['title']} for n,x in enumerate(ITEMS)]}}
    (ROOT/'reading-room.html').write_text(page('Reading Room | All 73 Admissibility Physics Publications','The complete published APF corpus by Ethan Brooke: 43 main works, 29 technical supplements, and one application note. Read PDFs, abstracts, and citations.',BASE+'/reading-room.html',body,schema,script='<script src="/assets/reading-room.js" defer></script>'),encoding='utf-8')

def add_quantum_notes(tour):
    """The illustrated route and the notes-only view share a single set of anchors."""
    notes=json.loads((ROOT/'tools/quantum_notes.json').read_text(encoding='utf8'))
    sections=re.findall(r'<section class="slide(?: origin| end)?" id="([^"]+)"',tour)
    assert [note['section'] for note in notes]==sections
    assert len({note['slug'] for note in notes})==len(notes)
    links=[]
    for idx,item in enumerate(notes):
        slug='chain-'+item['slug']
        anchor=item['anchor']
        marker='<!-- quantum-note:'+item['section']+' -->'
        assert tour.count(marker)==1 and 'id="'+anchor+'"' in tour, marker
        links.append(dict(name=item['title'],description=item['text'],url=BASE+'/#'+slug,example=BASE+'/#'+anchor))
        copy=e(item['text'])
        for field in ('source','further'):
            if field not in item:
                continue
            phrase=e(item[field]['phrase'])
            source=item[field]['path']
            assert copy.count(phrase)==1 and source.startswith('/quantum-chain/')
            copy=copy.replace(phrase,f'<a href="{e(source)}">{phrase}</a>')
            links[-1].setdefault('sources',[]).append(BASE+source)
        for expression in ('00 → 10 → 11 → 01 → 00','00 · 01','00 · 11','10 · 00','S − iT = 1 + i','S = 1','T = −1','3 − 2 = +1','(x, y)','(−y, x)','i² = −1'):
            copy=copy.replace(expression,f'<span class="qn-math">{expression}</span>')
        if idx+1<len(notes):
            following=notes[idx+1]
            next_link=f'<a class="qn-next" href="#chain-{following["slug"]}"><span>Next note</span> {e(following["topic"])} <i aria-hidden="true">→</i></a>'
        else:
            next_link='<a class="qn-proof" href="/quantum-chain/#proof">Read the proof summary <i aria-hidden="true">→</i></a>'
        positions=''.join('<i class="qn-here"></i>' if j==idx else '<i></i>' for j in range(len(notes)))
        card=f'''<div class="qn-card" id="{slug}" tabindex="-1" role="group" aria-labelledby="{slug}-title">
 <svg class="qn-sketch" aria-hidden="true" viewBox="0 0 102 82" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round">{item["art"]}</svg>
 <div class="qn-head"><a href="#quantum-notes" data-note="{idx+1:02d}" aria-label="Quantum Chain, note {idx+1} of {len(notes)}. Read all notes together">Quantum Chain</a><span class="qn-position" aria-hidden="true">{positions}</span></div>
 <h4 id="{slug}-title">{e(item["title"])}</h4>
 <p>{copy}</p>
 <div class="qn-actions"><a class="qn-back" href="#{anchor}"><i aria-hidden="true">↖</i> {e(item["link"])}</a>{next_link}</div>
</div>'''
        tour=tour.replace(marker,card)
    return tour,links

def build_home():
    p0=next(x for x in ITEMS if x['slug']=='paper-0')
    latest=sorted(ITEMS,key=lambda x:x['publication_date'],reverse=True)[:4]
    intro = (ROOT/'tools/home_intro.html').read_text(encoding='utf-8')
    body = '''<section class="wrap section" id="idea"><p class="eyebrow">The program in its own words</p><h2>What can a finite world sustain?</h2><blockquote>'''+e(p0['abstract'][0])+'''</blockquote><p class="small"><a href="/papers/paper-0/">From the abstract of Paper 0, version '''+e(p0['version'])+'''</a></p></section>
<section class="band" id="guide"><div class="wrap section"><p class="eyebrow">Ways into the work</p><h2>Choose your starting point.</h2><div class="feature-grid"><article><span class="feature-number">00</span><h3>Read the overview</h3><p>Paper 0 introduces the program and places the papers in context.</p><a href="/papers/paper-0/">What Physics Permits →</a></article><article><span class="feature-number">13</span><h3>Examine the commitments</h3><p>Paper 13 separates the starting commitments, accounting results, and conditional routes.</p><a href="/papers/paper-13/">The Minimal Admissibility Core →</a></article><article><span class="feature-number">73</span><h3>Follow the full series</h3><p>Main papers, technical supplements, and the application note, each with its published edition and DOI.</p><a href="/reading-room.html">Enter the Reading Room →</a></article></div></div></section>
<section class="wrap section" id="papers"><div class="catalog-heading"><div><p class="eyebrow">Recent papers and supplements</p><h2>Latest editions in the Reading Room</h2></div><a href="/reading-room.html">View the full catalog →</a></div>'''+''.join(card(x) for x in latest)+'''</section>
<section class="band" id="engine"><div class="wrap section split"><div><p class="eyebrow">Code and reproducibility</p><h2>Read the arguments.<br>Inspect the implementation.</h2></div><div><p>The public engine repository accompanies the research. The published Engine paper documents its release context. Written arguments, executable checks, and machine-checked statements are distinct forms of evidence.</p><div class="actions"><a class="button" href="https://github.com/Ethan-Brooke/APF-Engine">Open the code repository ↗</a><a href="/papers/paper-21/">Read the Engine paper →</a></div></div></div></section>
<section class="wrap section split" id="about"><div><p class="eyebrow">About the author</p><h2>Ethan Brooke<br><span class="cyan">E. S. Brooke</span></h2><p>Independent Researcher<br>San Anselmo, California, USA</p></div><div><p>The Reading Room brings the published Admissibility Physics corpus together in one place. Each page provides the edition DOI, publication date, license, and a freely readable PDF.</p><p>For questions about the work, contact <a href="mailto:brooke.ethan@gmail.com">brooke.ethan@gmail.com</a>.</p><div class="profile-links"><a href="https://orcid.org/0009-0001-2261-4682">ORCID ↗</a><a href="https://openalex.org/A5134431994">OpenAlex ↗</a><a href="https://www.semanticscholar.org/author/Ethan-Brooke/91664375">Semantic Scholar ↗</a><a href="https://scholar.google.com/citations?user=nghp6kAAAAAJ">Google Scholar ↗</a></div></div></section>'''
    tour = (ROOT/'tools/home_walkthrough.html').read_text(encoding='utf-8')
    tour,notes = add_quantum_notes(tour)
    assert intro.count('<!-- home-walkthrough -->') == 1
    viewer = (ROOT/'tools/home_viewer.html').read_text(encoding='utf8')
    intro = intro.replace('<!-- inline-viewer -->',viewer)
    body = intro.replace('<!-- home-walkthrough -->',tour) + QC_HOME + body
    schema={'@context':'https://schema.org','@graph':[{'@type':'WebSite','@id':BASE+'/#website','url':BASE+'/','name':'Admissibility Physics','author':{'@id':BASE+'/#author'}},PERSON,{'@type':'WebPage','@id':BASE+'/','url':BASE+'/','name':'Admissibility Physics','dateModified':PAGE_UPDATES[BASE+'/'],'about':{'@id':BASE+'/quantum-chain/#software'},'isPartOf':{'@id':BASE+'/#website'}}]}
    steps = re.findall(r'<section class="slide" id="([^"]+)"[^>]*>.*?<h3[^>]*>(.*?)</h3>',tour,re.S)
    assert len(steps)==8
    schema['@graph'][-1]['hasPart']={'@type':'ItemList','@id':BASE+'/#walkthrough','name':'From distinction to physics','numberOfItems':len(steps),'itemListElement':[{'@type':'ListItem','position':i,'name':html.unescape(re.sub('<[^>]*>','',h)),'url':BASE+'/#'+a} for i,(a,h) in enumerate(steps,1)]}
    experiments = re.findall(r'<section class="event-study" id="([^"]+)"[^>]*>.*?<h4[^>]*>(.*?)</h4>',tour,re.S)
    assert len(experiments)==3
    opening = re.findall(r'<section class="slide origin" id="([^"]+)"[^>]*>.*?<h3[^>]*>(.*?)</h3>',tour,re.S)
    assert [a for a,h in opening]==['distinction','two-circles','crossing','mobius']
    animations = re.findall(r'<section id="(lab-[^"]+)"[^>]*>.*?<h2[^>]*>(.*?)</h2>',tour,re.S)
    assert len(animations)==6
    memories = re.findall(r'<div [^>]*id="(memory|two-memories)"[^>]*>.*?<h3[^>]*>(.*?)</h3>',tour,re.S)
    assert [a for a,_ in memories] == ['memory','two-memories']
    page_data = schema['@graph'][-1]
    sequence = page_data.pop('hasPart')
    def plain(t):
        return ' '.join(html.unescape(re.sub('<[^>]*>','',t)).split())
    def element(item):
        slug,h=item
        link=BASE+'/#'+slug
        return {'@type':'WebPageElement','@id':link,'url':link,'name':plain(h)}
    record = re.findall(r'<section class="record-lab" id="(record-test)"[^>]*>.*?<h4[^>]*>(.*?)</h4>',tour,re.S)
    assert len(record)==1
    growth = re.findall(r'<section class="record-growth" id="(record-growth)"[^>]*>.*?<h4[^>]*>(.*?)</h4>',tour,re.S)
    assert len(growth)==1
    overlap = re.findall(r'<section id="(inner-product)"[^>]*>.*?<h4[^>]*>(.*?)</h4>',tour,re.S)
    assert len(overlap)==1
    examples=sorted(opening+animations+memories+experiments+record+growth+overlap,key=lambda x:tour.index('id="'+x[0]+'"'))
    parts=[element(item) for item in examples]
    e4_link=BASE+'/#why-eight'
    evidence=tour.split('id="why-eight"',1)[1].split('</details>',1)[0]
    refs=[{'name':plain(label),'url':link} for link,label in re.findall('<a href="(https://[^"]+)">(.*?)</a>',evidence)]
    assert len(refs)==6
    e4_summary=plain(re.search(r'<p><strong>Eight is the minimum\..*?</p>',evidence,re.S)[0])
    unique=plain(re.search(r'<p>Now let each mark.*?</p>',evidence,re.S)[0])
    proof_part={'@type':'WebPageElement','@id':e4_link,'url':e4_link,'name':'Why eight?',
                'description':e4_summary+' '+unique,'citation':[r['url'] for r in refs]}
    next(v for v in parts if v['url'].endswith('#two-memories'))['hasPart']=proof_part
    # Cite the pair operation at the turn, separately from the E4 wiring proofs.
    turn_url=BASE+'/quantum-chain/k3.html#quarter-turn-sources'
    turn_refs=next(x for x in QC['pages'] if x['path']=='quantum-chain/k3.html')['jsonld']['@graph']
    turn_refs=next(x['citation'] for x in turn_refs if x.get('url')==BASE+'/quantum-chain/k3.html')[:2]
    turn_part=next(v for v in parts if v['url'].endswith('#lab-turn'))
    turn_part.update(citation=turn_refs,relatedLink=turn_url)
    growth_part=next(v for v in parts if v['url'].endswith('#record-growth'))
    growth_part.update(description='Starting with empty records, each distinct output recorded adds ε once. Eight readings of one output cost 1ε. Reading all four outputs across two rings costs 4ε, even with repeats.',relatedLink=BASE+'/quantum-chain/k3.html#from-calculus')
    overlap_part=next(v for v in parts if v['url'].endswith('#inner-product'))
    overlap_part.update(description='Two separate comparisons on two data rings give the real and imaginary parts of the complex inner product. Subtract two from each cost in units of ε to get S and T. The prepared rings turn a quarter turn before the second test. The result is S − iT.', relatedLink=BASE+'/quantum-chain/k3.html#from-calculus')
    growth_part['relatedLink']=overlap_part['url']
    record_part=next(v for v in parts if v['url'].endswith('#record-test'))
    record_part.update(description='A data ring read against a fixed reference has two places for records. Each mark costs one unit and blocks further turns of that ring. A new run starts with both places empty.',relatedLink=BASE+'/quantum-chain/calls.html#example')
    page_data.update(description=WALK_DESCRIPTION, inLanguage='en', isAccessibleForFree=True,
        primaryImageOfPage={'@type':'ImageObject','url':WALK_IMAGE,'width':1200,'height':630,'caption':WALK_ALT},
        mainEntity=sequence,hasPart=parts,author={'@id':BASE+'/#author'},
        relatedLink=[BASE+'/quantum-chain/illustrated/',BASE+'/reading-room.html',BASE+'/quantum-chain/'])
    schema['@graph'][0]['alternateName']='Admissibility Physics Framework'
    # Use the titles, order and captions readers actually see, with ordinary URLs.
    transcript=tour.split('id="ring-transcript"',1)[1].split('</details>',1)[0]
    captions=[plain(row) for row in re.findall('<li>(.*?)</li>',transcript,re.S)]
    assert len(captions)==6
    resource={'title':sequence['name'],'url':sequence['@id'],'updated':page_data['dateModified'],
        'description':WALK_DESCRIPTION,'language':'en','author':PERSON['name'],
        'scope':'One construction in Spencer-Brown’s calculus gives reversible moves and persistent records. We choose the circuitry, tests and unit cost. The spatial grid is supplied separately. The interpretation of trace shares as probabilities and composition of independently prepared systems remain open.',
        'quantumChain':{'version':QC['version'],'doi':QC['version_doi'],'summary':QC['software']['description'],
            'claims':BASE+'/quantum-chain/#proof','construction':BASE+'/quantum-chain/calls.html#example',
            'recordCosts':BASE+'/#record-growth','innerProduct':BASE+'/#inner-product','experiment':BASE+'/#record-test','proofs':BASE+'/quantum-chain/calls.html#current'},
        'steps':sequence['itemListElement'],
        'quantumNotes':{'url':BASE+'/#quantum-notes','items':notes},
        'demonstrations':[{'name':part['name'],'url':part['url']} for part in parts],
        'ring':{'url':BASE+'/#two-memories','stages':captions,
                'E4':{'url':e4_link,'minimum':e4_summary,'uniqueness':unique,
                      'criteria':[plain(t) for t in re.findall(r'<p(?: class="e4-cycle"[^>]*)?>(.*?)</p>',evidence,re.S)[:4]],
                      'sources':refs},
                'drawing':BASE+'/assets/e4-memories.svg',
                'memories':{'upper':[0,4,2,3],'lower':[1,5,6,7],'returnWires':[[7,0],[6,4]],'outputs':{'p':3,'f':7}},
                'circuit':BASE+'/quantum-chain/figures.html#fig-2','waveforms':BASE+'/#lab-ring',
                'grid':BASE+'/#step-7-places'},
        'quarterTurn':{'url':turn_part['url'],'sources':turn_refs,'explanation':turn_url,
            'operation':'(u, v) → (−v, u)','bibliography':BASE+'/quantum-chain/quarter-turn.bib'},
        'reading':{'illustratedGuide':BASE+'/quantum-chain/illustrated/', 'overview':BASE+'/papers/paper-0/',
            'quantumStructure':BASE+'/papers/paper-5/', 'startingCommitments':BASE+'/papers/paper-13/',
            'proofs':BASE+'/quantum-chain/','assumptions':BASE+'/quantum-chain/calls.html',
            'formalScope':BASE+'/quantum-chain/llms.txt','publishedEditions':BASE+'/corpus.json'}}
    (ROOT/'walkthrough.json').write_text(json.dumps(resource,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ROOT/'index.html').write_text(page(WALK_TITLE,WALK_DESCRIPTION,BASE+'/',body,schema),encoding='utf-8')


ROUTES = json.loads((ROOT/'corpus-routes.json').read_text(encoding='utf-8'))
assert ROUTES['publication_manifest_reviewed'] == DATE
assert {p['paper'] for p in ROUTES['papers']} == {p['paper'] for p in ITEMS}
assert {d['version_doi'] for p in ROUTES['papers'] for d in p['documents']} == {p['version_doi'] for p in ITEMS}
assert ROUTES['publication_manifest_sha256'] == hashlib.sha256((ROOT/'corpus.json').read_bytes()).hexdigest()

def build_reader_routes():
    body = (ROOT/'tools/start_here.html').read_text(encoding='utf-8').strip()
    url_start = BASE+'/start-here.html'
    guide_title = 'Start Here | Admissibility Physics'
    description = 'Try the APF experiments and follow the V1.9 Lean proof from one system of marks, rings and records to quantum measurements and the trace rule for cost shares.'
    schema = {'@context':'https://schema.org','@type':'WebPage','@id':url_start,'url':url_start,
              'name':guide_title,'description':description,'dateModified':PAGE_UPDATES[url_start],
              'author':PERSON,'isPartOf':{'@id':BASE+'/#website'}}
    css = hashlib.sha256((ROOT/'assets/start-here.css').read_bytes()).hexdigest()[:12]
    js = hashlib.sha256((ROOT/'assets/start-here.js').read_bytes()).hexdigest()[:12]
    extra = f'<link rel="stylesheet" href="/assets/start-here.css?v={css}">'
    script = f'<script defer src="/assets/start-here.js?v={js}"></script>'
    (ROOT/'start-here.html').write_text(page(guide_title,description,url_start,body,schema,extra,script),encoding='utf-8')
    groups={}
    for paper in ROUTES['papers']:
        for topic in paper['topics']: groups.setdefault(topic,[]).append(paper)
    labels={'foundational':'Foundations','engine':'Code and executable evidence','electroweak':'Electroweak physics','dark':'Dark sector','cosmology':'Cosmology','gravity':'Gravity','quantum':'Quantum theory','qcd':'Strong interaction','engineering':'Engineering','mass':'Masses','gauge':'Gauge structure','thermodynamics':'Thermodynamics','neutrino':'Neutrinos'}
    sections=[]
    for topic,papers in sorted(groups.items()):
        entries=[]
        for p in sorted(papers,key=lambda x:x['paper']):
            main=next(x for x in ITEMS if x['paper']==p['paper'] and x['family']=='main')
            related=[x for x in ITEMS if x['paper']==p['paper'] and x['family']!='main']
            companions=' · '.join('<a href="'+href(x)+'">'+e(kind(x))+' v'+e(x['version'])+'</a>' for x in related)
            entries.append('<article class="catalog-entry"><div class="entry-number">Paper '+str(p['paper'])+'</div><div><h3><a href="'+href(main)+'">'+e(title(main))+'</a></h3><p class="entry-meta">Published v'+e(main['version'])+' · '+e(main['publication_date'])+'</p><div class="entry-links">'+companions+'</div></div></article>')
        example={
            'foundational':'<p>Try drawing <a href="/#distinction">one distinction</a> and then <a href="/#two-circles">two circles</a>. What would it take to record their separation?</p>',
            'quantum':'<p>Follow <a href="/#two-memories">two memories into an eight-mark ring</a>, explore <a href="/#lab-turn">quarter turns</a> and test <a href="/#link-test">interference at a detector</a>. For the quantum result, see <a href="/quantum-chain/#proof">the V1.9 construction and its scope</a>, <a href="/#record-test">test what a record blocks</a> and compare <a href="/quantum-chain/figures.html#fig-7">alternatives with and without a record</a>.</p>'
        }.get(topic,'')
        sections.append('<section class="wrap section" id="'+e(topic,quote=True)+'"><h2>'+e(labels.get(topic,topic.replace('-',' ').title()))+'</h2>'+example+''.join(entries)+'</section>')
    links=' · '.join('<a href="#'+e(t,quote=True)+'">'+e(labels.get(t,t.replace('-',' ').title()))+'</a>' for t in sorted(groups))
    body='<header class="hero"><div class="wrap"><p class="eyebrow">Published corpus · topic routes</p><h1>Follow a question<br><span class="cyan">through the papers.</span></h1><p class="lede">Choose a subject to reach its published main papers and companion works. Topics organize the reading; each source carries its own hypotheses and conclusions.</p><p>'+links+'</p><p><a href="/start-here.html">New to the programme? Start with the reading guide →</a></p></div></header>'+''.join(sections)
    schema={'@context':'https://schema.org','@type':'CollectionPage','@id':BASE+'/topics.html','url':BASE+'/topics.html','name':'Admissibility Physics topics','dateModified':PAGE_UPDATES[BASE+'/topics.html'],'author':PERSON,'mainEntity':{'@type':'ItemList','numberOfItems':len(ROUTES['papers']),'itemListElement':[{'@type':'ListItem','position':i+1,'url':next(d['url'] for d in p['documents'] if d['family']=='main'),'name':p['title']} for i,p in enumerate(ROUTES['papers'])]}}
    (ROOT/'topics.html').write_text(page('Topics | Admissibility Physics','Browse all published APF paper families by topic, with exact editions, technical supplements and companion notes.',BASE+'/topics.html',body,schema),encoding='utf-8')

for source, aliases in MODULATOR_ALIASES.items():
    artwork = (ROOT/source).read_bytes()
    for alias in aliases:
        target = ROOT/alias
        if not target.exists() or target.read_bytes() != artwork:
            target.write_bytes(artwork)

def refresh_static_head():
    """Keep static pages on the generated corpus's stylesheet and icon revisions."""
    for name in ['engine.html', *(p['path'] for p in QC['pages'])]:
        target = ROOT / name
        old = target.read_text(encoding='utf-8')
        updated, count = re.subn(r'<link rel="stylesheet" href="/assets/wave\.css\?v=[0-9a-f]+">', WAVE_CSS, old)
        assert count == 1, name
        updated, count = re.subn(
            r'<link rel="icon" [^>]*>\n(?:<link rel="(?:icon|apple-touch-icon|manifest)" [^>]*>\n)+'
            r'<meta name="apple-mobile-web-app-title" content="APF">',
            ICONS.strip(), updated)
        assert count == 1, name
        if old != updated:
            target.write_bytes(updated.encode('utf-8'))

refresh_static_head()
for item in ITEMS: write_paper(item)
build_reading_room(); build_home(); build_reader_routes()
(ROOT/'corpus.bib').write_text('\n'.join(bib(x) for x in ITEMS),encoding='utf-8')
ET.register_namespace('', 'http://www.sitemaps.org/schemas/sitemap/0.9')
ns='{http://www.sitemaps.org/schemas/sitemap/0.9}'
root=ET.Element(ns+'urlset')
for location in [BASE+'/',BASE+'/reading-room.html',BASE+'/start-here.html',BASE+'/topics.html']+[url(x) for x in ITEMS]+[p['url'] for p in QC['pages']]:
    node=ET.SubElement(root,ns+'url'); ET.SubElement(node,ns+'loc').text=location; ET.SubElement(node,ns+'lastmod').text=PAGE_UPDATES.get(location, '2026-12-05')
ET.ElementTree(root).write(ROOT/'sitemap.xml',encoding='utf-8',xml_declaration=True)
(ROOT/'robots.txt').write_text('User-agent: *\nAllow: /\n\nSitemap: '+BASE+'/sitemap.xml\n',encoding='utf-8')
print(f'Built {len(ITEMS)} publication pages, Reading Room, homepage, citations, and sitemap.')

# Keep the separately maintained Quantum Chain pages discoverable after a corpus rebuild.
from update_quantum_metadata import update_pages
update_pages()
