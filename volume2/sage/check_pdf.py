#!/usr/bin/env python3
"""
Rendering check of the PDF of Volume 2 (to be run after each build, before the
PDF is distributed):

    python3 check_pdf.py [path/to/bholes2.pdf]

1. Colour state. With XeTeX/xdvipdfmx, each page content stream starts with the
   colour on top of the colour stack. A page starting with a colour other than
   black reveals a leak of the colour stack (the incident of 29 Dec. 2026: all
   the text after p. 661 drawn in white, see VERIFICATION.md).  Every page must
   start in black.
2. Ink. Each page is rasterized (poppler) and the number of dark pixels is
   compared with the number of characters extracted from the page: a page with
   text but (almost) no ink has invisible text, whatever the reason.

Exit status 0 iff both checks pass.  Requires pypdf, pdftoppm and pdftotext.
"""
import re, subprocess, sys, tempfile, os, glob
import pypdf

pdf = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'bholes2.pdf')
reader = pypdf.PdfReader(pdf)
npages = len(reader.pages)
print(f'{pdf}: {npages} pages')
ok = True

# 1. colour at the beginning of each page
col = re.compile(r'((?:[\d.]+\s+){1,4})(G|g|RG|rg|K|k)\b')
bad = []
for i, page in enumerate(reader.pages):
    c = page.get_contents()
    head = c.get_data().decode('latin1')[:400] if c is not None else ''
    first = {}
    for m in col.finditer(head):
        kind = m.group(2).lower()          # g, rg or k : stroke and fill alike
        which = 'stroke' if m.group(2).isupper() else 'fill'
        if which not in first:
            first[which] = (kind, tuple(float(x) for x in m.group(1).split()))
        if len(first) == 2:
            break
    for which, (kind, val) in first.items():
        black = (kind == 'g' and val == (0.0,)) or (kind == 'rg' and val == (0.0,)*3) \
                or (kind == 'k' and val == (0.0, 0.0, 0.0, 1.0))
        if not black:
            bad.append((i + 1, which, kind, val))
if bad:
    ok = False
    pages = sorted({b[0] for b in bad})
    print(f'FAIL colour state: {len(pages)} page(s) do not start in black; first ones: {bad[:6]}')
else:
    print('ok   colour state: every page starts in black')

# 2. ink versus text
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(['pdftoppm', '-r', '30', '-gray', pdf, os.path.join(tmp, 'p')], check=True)
    files = sorted(glob.glob(os.path.join(tmp, 'p-*.pgm')))
    assert len(files) == npages, (len(files), npages)
    txt = subprocess.run(['pdftotext', '-layout', pdf, '-'], check=True,
                         capture_output=True).stdout.decode('utf8', 'replace').split('\f')
    faint = []
    ratios = []
    for i, f in enumerate(files):
        data = open(f, 'rb').read()
        # binary PGM: P5 <w> <h> <max> <raster>
        m = re.match(rb'P5\s+(\d+)\s+(\d+)\s+(\d+)\s', data)
        w, h = int(m.group(1)), int(m.group(2))
        pix = data[m.end():m.end() + w * h]
        dark = sum(1 for b in pix if b < 160)
        nchar = len(re.sub(r'\s', '', txt[i])) if i < len(txt) else 0
        if nchar >= 200:
            r = dark / nchar
            ratios.append((r, i + 1))
            if r < 0.25:                 # normal pages: about 1 to 2 dark pixels per character
                faint.append((i + 1, nchar, dark))
    ratios.sort()
    print(f'     ink per character at 30 dpi: min {ratios[0][0]:.2f} (p. {ratios[0][1]}), median {ratios[len(ratios)//2][0]:.2f}')
    if faint:
        ok = False
        print(f'FAIL ink: {len(faint)} page(s) with text but almost no ink; first ones (page, chars, dark pixels): {faint[:6]}')
    else:
        print('ok   ink: no page with text and (almost) no ink')

print('PDF CHECK PASSED' if ok else 'PDF CHECK FAILED')
sys.exit(0 if ok else 1)
