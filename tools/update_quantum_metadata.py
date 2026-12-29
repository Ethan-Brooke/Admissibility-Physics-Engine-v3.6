"""Apply or check metadata on the Quantum Chain pages; preserve their body and styles."""
from pathlib import Path
import html
import json
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
START = '<!-- quantum-seo:start -->'
END = '<!-- quantum-seo:end -->'

def metadata_block(p):
    esc = lambda s: html.escape(s, quote=True)
    tags = [
        f'<meta name="description" content="{esc(p["description"])}">',
        '<meta name="author" content="Ethan Brooke">',
        f'<link rel="canonical" href="{p["url"]}">',
        '<link rel="alternate" type="application/json" href="https://admissibilityphysics.com/quantum-chain/metadata.json" title="The Quantum Chain metadata">',
        '<meta property="og:type" content="website">',
        f'<meta property="og:title" content="{esc(p["title"])}">',
        f'<meta property="og:description" content="{esc(p["description"])}">',
        f'<meta property="og:url" content="{p["url"]}">',
        '<meta property="og:site_name" content="Admissibility Physics">',
        '<meta name="twitter:card" content="summary">',
        f'<meta name="twitter:title" content="{esc(p["title"])}">',
        f'<meta name="twitter:description" content="{esc(p["description"])}">',
        '<script type="application/ld+json">' + json.dumps(p['jsonld'], ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c') + '</script>',
    ]
    image = p['jsonld'].get('image')
    if image and image.get('@type') == 'ImageObject':
        tags[tags.index('<meta name="twitter:card" content="summary">')] = '<meta name="twitter:card" content="summary_large_image">'
        for key,field in [('og:image','url'),('og:image:width','width'),('og:image:height','height'),('og:image:alt','caption'),('twitter:image','url'),('twitter:image:alt','caption')]:
            attr = 'property' if key.startswith('og:') else 'name'
            tags.append(f'<meta {attr}="{key}" content="{esc(str(image[field]))}">')
    return START + '\n' + '\n'.join(tags) + '\n' + END

def update_pages(check=False):
    data = json.loads((ROOT/'quantum-chain/metadata.json').read_text(encoding='utf-8'))
    for p in data['pages']:
        path = ROOT/p['path']
        before = path.read_text(encoding='utf-8')
        clean = re.sub(re.escape(START) + r'.*?' + re.escape(END) + r'\n?', '', before, flags=re.S)
        after, count = re.subn(r'<title>.*?</title>\n?', '<title>' + html.escape(p['title']) + '</title>\n' + metadata_block(p) + '\n', clean, count=1)
        assert count == 1, p['path']
        assert after.split('</head>', 1)[1] == before.split('</head>', 1)[1], 'Body changed'
        if check:
            # Compare values, allowing equivalent HTML escaping and JSON whitespace.
            head = before.split('</head>', 1)[0]
            assert len(re.findall(r'<link rel="canonical"', head)) == 1, p['path']
            assert f'href="{p["url"]}"' in head, p['path']
            assert html.unescape(re.search(r'<title>(.*?)</title>', head).group(1)) == p['title'], p['path']
            assert html.unescape(re.search(r'<meta name="description" content="([^"]*)"', head).group(1)) == p['description'], p['path']
            assert json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', head, re.S).group(1)) == p['jsonld'], p['path']
        elif after != before:
            path.write_text(after, encoding='utf-8')
    ns = {'s':'http://www.sitemaps.org/schemas/sitemap/0.9'}
    locs = [n.text for n in ET.parse(ROOT/'sitemap.xml').findall('s:url/s:loc', ns)]
    assert len(locs) == len(set(locs)), 'Duplicate sitemap URLs'
    assert all(p['url'] in locs for p in data['pages']), 'Missing Quantum Chain sitemap page'
    # Distinguish choices in a construction from extra physical premises.
    assert data['software']['description'].strip()
    # The author retired this phrase on 24 December 2026. Name what a result stands on instead.
    for name in ['llms.txt', 'quantum-chain/llms.txt', 'quantum-chain/metadata.json'] + [p['path'] for p in data['pages']]:
        assert not re.search(r'\bsix (foundational |foundation )?inputs\b', (ROOT/name).read_text(encoding='utf-8'), re.I), name
    assert data['software']['version'] == data['version']
    assert data['software']['identifier'][1]['value'] == data['version_doi']
    for name in ['llms.txt', 'quantum-chain/llms.txt', 'quantum-chain/citation.bib']:
        assert data['version_doi'] in (ROOT/name).read_text(encoding='utf-8'), name
    # Keep the published attribution visible when regenerating the proof boards.
    turn='k3.html#quarter-turn-sources'
    for path in ('tools/home_walkthrough.html','quantum-chain/index.html','quantum-chain/v1-9.html',
                 'quantum-chain/illustrated/index.html','quantum-chain/figures.html'):
        body=(ROOT/path).read_text(encoding='utf8').split('</head>')[-1]
        assert turn in body and 'Kauffman' in body and 'Collings' in body, path
    board=(ROOT/'quantum-chain/k3.html').read_text(encoding='utf8').split('</head>')[-1]
    refs=(ROOT/'quantum-chain/quarter-turn.bib').read_text(encoding='utf8')
    assert 'id="quarter-turn-sources"' in board and 'quarter-turn.bib' in board
    assert 'Louis H. Kauffman and Arthur M. Collings' in board and 'Collings, Arthur M.' in refs
    assert 'id="from-calculus"' in board and 'id="try-overlap"' in board
    for path in ('tools/home_walkthrough.html','tools/start_here.html','quantum-chain/v1-9.html','quantum-chain/figures.html','llms.txt','quantum-chain/llms.txt'):
        assert 'k3.html#from-calculus' in (ROOT/path).read_text(encoding='utf8'), path
    for asset in ('overlap.css','overlap.js'):
        assert 'assets/'+asset+'?v=' in (ROOT/'quantum-chain/k3.html').read_text(encoding='utf8') and (ROOT/'quantum-chain/assets'/asset).is_file(), asset
    for key in ('1905.12891','1109.1892','1406.1929'):
        assert key in board and key in refs, key
    # Check the proof and ruling deep links independently of their use on other pages.
    from urllib.parse import urlsplit
    root='https://admissibilityphysics.com/quantum-chain/'
    # V1.9 has six distinct declarations in one file under a shared row, all of one drawn example.
    assert len(data['results']) == len({v['stage'] for v in data['results']}) == 6
    assert len({v['lean'] for v in data['results']}) == 6
    if data['version'] == 'V1.9':
        assert data['basis'] == '81'
        assert all(t in data['software']['description'] for t in ('one drawn example','31 readings','cost shares'))
        front = (ROOT/'tools/home_walkthrough.html').read_text(encoding='utf-8')
        assert 'id="record-test"' in front and 'V1.9' in front
        assert 'href="/quantum-chain/calls.html#example"' in front
        for n in ('README.md','llms.txt','quantum-chain/llms.txt','tools/start_here.html','quantum-chain/illustrated/index.html'):
            assert '/walkthrough.html#record-test' in (ROOT/n).read_text(encoding='utf-8'), n
        assert {(v['row'],v['record']) for v in data['results']} == {(5683,284)}
        assert all(re.search(r'#L[1-9][0-9]*$',v['lean']) for v in data['results'])
        assert len({v['lean'].split('#')[0] for v in data['results']}) == 1
        assert data['version_doi'] == '10.5281/zenodo.25621419'
        assert all(data['source_commit'] in (ROOT/f).read_text(encoding='utf-8') for f in ('llms.txt', 'quantum-chain/llms.txt','tools/home_walkthrough.html'))
        for f in ('tools/quantum_home_card.html','tools/quantum_companion.html','quantum-chain/figures.html','quantum-chain/illustrated/index.html'):
            text = (ROOT/f).read_text(encoding='utf-8')
            assert data['version'] in text, f
        # Check every reader and AI route, including tables, collapsed notes and metadata.
        retired_count = re.compile(
            r'\b(?:13|thirteen)[\s–—-]+(?:foundational\s+|physical\s+)?(?:inputs?|premises?|assumptions?)\b'
            r'|\b(?:uses?|given|use|on)\s+(?:only\s+)?two\s+(?:physical\s+)?premises\b'
            r'|\b(?:from|was|uses|requires|rests on)\s+(?:13|thirteen)\b(?![,:]\d)', re.I)
        routes = {p['path'] for p in data['pages']} | {
            'llms.txt', 'quantum-chain/llms.txt', 'quantum-chain/metadata.json', 'walkthrough.json',
            'README.md', 'topics.html', 'start-here.html', 'tools/start_here.html',
            'tools/home_walkthrough.html', 'tools/quantum_home_card.html', 'tools/quantum_companion.html',
            'index.html', 'reading-room.html', 'papers/paper-5/index.html', 'papers/paper-5-supplement/index.html'}
        for name in sorted(routes):
            text = html.unescape((ROOT/name).read_text(encoding='utf-8'))
            if name.endswith('.html'):
                text = re.sub(r'<[^>]+>', ' ', text)
            for phrase in ('The inputs are taken as given and not derived',
                           'Stands on B01, call 7, oriented multiplicity',
                           'We require the same result whether we rotate all the rings'):
                assert phrase.casefold() not in ' '.join(text.split()).casefold(), (name, phrase)
            match = retired_count.search(text)
            assert not match, (name, match.group())
        calls = (ROOT/'quantum-chain/calls.html').read_text(encoding='utf-8')
        assert '#how-the-count-has-moved' in calls
        # The count is always given with its scope.
        for name in ('quantum-chain/v1-9.html', 'quantum-chain/calls.html', 'quantum-chain/figures.html', 'quantum-chain/llms.txt', 'llms.txt', 'README.md'):
            text = re.sub(r'<[^>]+>', '', (ROOT/name).read_text(encoding='utf-8'))
            assert 'one drawn example' in text and 'nothing of the world' in text, name
    for row in data['results']:
        for kind in ('board','scope'):
            target=row[kind]
            assert target.startswith(root)
            u=urlsplit(target)
            body=(ROOT/u.path[1:]).read_text(encoding='utf-8')
            assert 'id="'+u.fragment+'"' in body, target
            assert 'href="'+row['lean']+'"' in body, target
        assert '/blob/'+data['source_commit']+'/Chain/Theorems/' in row['lean']
    assert data['version'] in (ROOT/'quantum-chain/citation.bib').read_text(encoding='utf-8')
    # The first page is the argument of Paper 50. V1.9 and its five boards follow it.
    for pg in data['pages'][1:7]:
        t=(ROOT/pg['path']).read_text(encoding='utf-8').split('</head>')[-1]
        assert data['version'] in t and 'BASIS '+data['basis'] in t, pg['path']
    print(f"Quantum Chain metadata: {len(data['pages'])} pages, structured data, unique sitemap URLs, DOI and AI routes checked.")

if __name__ == '__main__':
    update_pages(check='--check' in sys.argv)
