// The full catalog and every publication link are present without JavaScript.
const search = document.getElementById('search');
const kind = document.getElementById('kind');
const entries = [...document.querySelectorAll('.catalog-entry')];
const groups = [...document.querySelectorAll('.catalog-group')];
const normalize = value => value.toLocaleLowerCase().normalize('NFKC').replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
function filterCatalog() {
  const query = search.value.trim();
  const paperNumber = query.match(/^(?:paper\s*)?(\d{1,2})(?=\s|$)/i);
  const words = normalize(paperNumber ? query.slice(paperNumber[0].length) : query).split(/\s+/).filter(Boolean);
  let visible = 0;
  for (const entry of entries) {
    const content = normalize(entry.dataset.search);
    const numberMatches = !paperNumber || entry.id.match(/^paper-(\d+)(?:-|$)/)[1] === paperNumber[1];
    entry.hidden = !(numberMatches && (kind.value === 'all' || kind.value === entry.dataset.family) && words.every(word => content.includes(word)));
    if (!entry.hidden) visible++;
  }
  for (const group of groups) group.hidden = ![...group.querySelectorAll('.catalog-entry')].some(entry => !entry.hidden);
  document.getElementById('result-count').textContent = `Showing ${visible} of ${entries.length} publications`;
  document.getElementById('empty').hidden = visible !== 0;
}
search.addEventListener('input', filterCatalog);
kind.addEventListener('change', filterCatalog);
