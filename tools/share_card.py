"""Public link previews. Keep the article's own structured data independent."""
from html import escape

SYMBOL = 'https://admissibilityphysics.com/assets/apf-symbol-share.png'
ALT = 'The white woven Admissibility Physics symbol on a midnight blue field.'

def share_tags(title, description, url, image=SYMBOL, alt=ALT):
    """Static tags for crawlers that never execute the page’s JavaScript."""
    fields = [
        ('og:type', 'website'), ('og:site_name', 'Admissibility Physics'),
        ('og:title', title), ('og:description', description), ('og:url', url),
        ('og:image', image), ('og:image:type', 'image/png'),
        ('og:image:width', '1200'), ('og:image:height', '630'), ('og:image:alt', alt),
        ('twitter:card', 'summary_large_image'), ('twitter:title', title),
        ('twitter:description', description), ('twitter:image', image),
        ('twitter:image:alt', alt),
    ]
    for key, value in fields:
        attr = 'property' if key.startswith('og:') else 'name'
        yield f'<meta {attr}="{key}" content="{escape(value, quote=True)}">'
