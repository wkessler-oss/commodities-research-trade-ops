"""The weekly report: one static page on the week to the latest close, for GitHub Pages.

`sections` reads the store into sections of tiles, tables and charts; `page` writes them
out as HTML. Nothing here downloads or recomputes the stored runs: the page shows what the
day's `cplat` steps left in the store.
"""
