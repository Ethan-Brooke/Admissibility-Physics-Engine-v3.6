# Updating the public Reading Room

The website is served from the root of this repository by GitHub Pages. The custom domain is recorded in `CNAME`. The public engine source remains in its separate APF-Engine repository.

`corpus.json` is the reviewed public publication manifest. It includes exact Zenodo version and concept DOIs, publication dates, filenames, and source checksums. The catalog verified against Zenodo on 2026-12-30 contains 44 main works, 30 technical supplements, and one application note. Numbering follows the published series and is intentionally not consecutive.

For a new edition, resolve the concept DOI to the current published Zenodo record, verify the title, date, version, creators and license, and download the published PDF into the corresponding `papers/paper-N/` directory. Verify its MD5 against the repository record. Do not substitute an unpublished local PDF. Update the abstract from that exact published PDF, preserving scope and corrections. Nine supplements in this snapshot have no separate abstract; their pages link directly to the complete published text.

Run `python tools/build_corpus.py` and `python tools/validate_corpus.py`. Inspect the Reading Room and changed pages in a browser at desktop and mobile widths. The generator preserves Google site verification, the homepage Bing verification tag and the existing analytics ID. Publication URLs remain stable across editions; version-specific PDFs retain their filenames. Do not delete older PDFs when updating a record, since existing links may use them.

Commit only the intended site files, push to the existing Pages branch, wait for the Pages deployment, then check the live HTML, metadata, sitemap, and PDF checksums. Search Console sitemap submission is separate from deployment. A crawlable page or a successful submission does not establish that Google Scholar or another search engine has indexed it.

The manifest review date drives the catalog verification note. Advance it only after checking all current Zenodo records, edition metadata and PDF checksums. Update the route timestamp and manifest checksum together. Change sitemap dates for substantive page updates. A catalog check leaves the publication dates and article metadata intact. The catalog is complete and navigable without JavaScript; the script only adds filtering.

Use the Sora design selected for the APF profile and site. Sora sets the wordmark and display headings, Source Sans 3 sets running text and IBM Plex Mono sets technical labels, values and code. Retain STIX Two Text on the Quantum Chain for mathematical notation. Keep the responsive white symbol, silver Möbius strip, slanted gold second line, small-screen line breaks and selectable text in the wordmark. The homepage and Start Here use `tools/home_navigation.html`.

The shared font faces and type rules are in `assets/wave.css` and the homepage adjustments are in `assets/wave-home.css`. The original files, licenses and provenance for each local font are under `assets/fonts/`. Retain the font preloads for Sora and the upright reading font when creating a board. The validator checks each font file against its recorded checksum. Test at 320 and 390 pixels, near the menu breakpoint and on desktop, including a long publication title, the walkthrough, notes, equations and footer.


## Reading guide and topic routes

`start-here.html` and `topics.html` use the same shared stylesheet and template as the publication pages. `corpus-routes.json` is the explicit public projection of the wiki generator: paper number, published title, topics and public document records only. Never copy the full internal wiki JSON or vault into this repository.

When the public manifest or topic routes change, run the canonical wiki `gen_corpus_map.py` with the active wiki directory, map output path and this repository's reviewed `corpus.json` as its three arguments. Validate its source snapshot, then copy the generated `corpus-public-routes.json` to this repository as `corpus-routes.json`. The website build rejects a public-manifest hash mismatch or incomplete document coverage. Rebuild and validate as above. The sitemap includes both reader routes.

## Website symbols and previews

Use `/assets/apf-mark.svg` as an image in each header. At widths under 96 CSS pixels it shows the compact white line. At 96 pixels and above it shows the woven artwork. Use `assets/apf-compact.svg` and `assets/apf-woven.svg` as the fixed masters. Tab icons use the compact version on navy. Apple and Android icons use the woven version on opaque navy, with extra space for the Android mask.

The assets are committed. To export them again after changing the artwork, run `node tools/build_brand.cjs` with Playwright and Chromium installed. Set `APF_BROWSER` to use an installed Chromium browser. This regenerates the responsive SVG, browser and mobile icons, icon revisions in `tools/home_icons.html` and `site.webmanifest`, and the APF share cards. Then run the ordinary corpus build and validation. The page builder also updates the icon links in the static Quantum Chain pages and historical dashboard.

## The Quantum Chain

The Quantum Chain is a software/formalization release with its own version DOI, separate from the 73-item paper manifest. Its reviewed discovery metadata is `quantum-chain/metadata.json`. Keep the version, BASIS, DOI, software description and page descriptions aligned with the public repository and published release. Preserve every theorem's stated scope and all existing limits; this metadata is not a mathematical acceptance record.

After replacing a static section page, run `python tools/update_quantum_metadata.py` and `python tools/update_quantum_metadata.py --check`. The updater changes only titles and the marked metadata block; it preserves the page body, diagrams, styles, fonts and footer. Do not add scholarly-paper PDF tags to the software archive.

The corpus generator now preserves the Quantum Chain menu entry, includes its eight canonical pages in the sitemap, and keeps the existing homepage card from `tools/quantum_home_card.html`. It also adds the companion link from `tools/quantum_companion.html` to the Reading Room and Paper 5. Preserve the long footer in full. The root and section `llms.txt` files provide public navigation and scope, not a promise of AI indexing. Update their release references and the version-specific BibTeX when publishing a new release.


## Illustrated walkthrough

Keep the Figures page and the six-chapter walkthrough registered in quantum-chain/metadata.json. The walkthrough lives at /quantum-chain/illustrated/ and links back to the original figure anchors. Its art, CSS and JavaScript are static files in that directory. The guide introduces an illustrated edition. Updating the guide does not change the Lean release, the edition DOI or the paper manifest.

Run tools/build_corpus.py, tools/update_quantum_metadata.py --check and tools/validate_corpus.py. The sitemap should include 87 distinct URLs at this edition, including the eight section pages. Test the links from the homepage, Figures and the Quantum Chain overview, the return from the 3D viewer and the individual chapter controls on a phone.

The homepage uses tools/home_navigation.html, tools/home_intro.html, tools/quantum_home_card.html, tools/home_viewer.html and tools/home_icons.html. Its CSS and JavaScript are under assets/apf-home.*. Update the source templates before rebuilding. The catalog, the Paper 0 quotation, the latest papers, webmaster tags, analytics and original footer still come from the generator.

## Walkthrough discovery

The homepage and the six-chapter illustrated guide have different reading orders. Keep the section IDs stable. The homepage generator builds walkthrough.json from the visible headings, ring transcript and public links to Lean. When the animation changes, check the six transcript entries against both scripts. Run the corpus build, the Quantum Chain metadata check and the corpus validator. The public share images are 1200 × 630 PNGs. Use the strip for the homepage and the actual circuit wiring for the illustrated guide.

The five boards, source links, E4 references, software metadata and citation now describe V1.9 at BASIS 81. The drawings for Figures 0–6 originated with V1.3. All eight figures, the proof summary and the boards reflect V1.9. Keep historical attribution separate from current scope. Retain the homepage link to /quantum-chain/#proof and the interference demonstration at /quantum-chain/figures.html#fig-7. The six results on held rings are in the Calls audit. Use the board index for distinct counts, since audits overlap. The release date and the site edit date are separate.

On an update, check the Lean headers and the later scope rulings together. Keep the individual record anchors on Calls and the result anchors linked from the homepage. Update the maps, theorem cards, audit counts, both AI guides, BibTeX, the Paper 5 companion and metadata.json together. Run both generators and both checks. Maintain the published URLs.

The V1.9 results share row 5683 and record 284. Preserve a distinct Lean line link for each statement and keep the earlier rows and records available for citations. Give the scope with the count every time: for one drawn example, the twenty results stand on the calculus of the Laws of Form alone, with 31 readings disclosed; this says what the drawing proves, and nothing of the world. Say what stands now. The author asked on 24 December 2026 that public pages carry no history of the count; it stays on the GitHub Calls page.

## Wave theme

The shared palette and reading-page backgrounds live in `assets/wave.css`. The homepage adds `assets/wave-home.css` and draws the interactive waves in `assets/apf-home.js`. The equation background uses the original `quantum-chain/assets/lof_equations.svg`. Keep the single existing background layer on the proof boards.

When adding a static Quantum Chain page, copy the current root class, theme color, icons and versioned Wave stylesheet link from its neighbor. Register the route in `quantum-chain/metadata.json`. Running `tools/build_corpus.py` updates that stylesheet revision on the registered pages and `engine.html` as well as generating the corpus. Run `tools/validate_corpus.py` to check coverage. Keep historical snapshots and published PDFs intact.

## Link previews

The homepage keeps its Möbius strip at /assets/apf-distinction-share.png. The other HTML pages share /assets/apf-symbol-share.png. The white woven mark stays inside the center square when a messaging app crops the card. To export only that card, run `node tools/build_brand.cjs --interior-only` with the same dependencies as the icon build. The ordinary corpus build uses the committed PNG.

`tools/share_card.py` supplies the Open Graph and X tags for generated pages and the Quantum Chain. When changing the card, keep the static walkthrough.html and engine.html tags in sync. Run the corpus validator to check both card types. Keep page titles, URLs and descriptions specific to the destination. Preserve content images in the structured data.
