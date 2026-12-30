"""Draw a static GitHub figure from the measured primary results, no plotting library."""
import csv
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
r = json.loads((root / "study/metrics.json").read_text())["results"]["eeg"]
with (root / "study/null.csv").open() as f:
    counts = Counter(round(float(row["eeg"]) * 200) for row in csv.DictReader(f))
x = lambda n: 66 + (n-28)*16.5
svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 363" role="img" aria-labelledby="title desc">
<title id="title">Can EEG distinguish four imagined words?</title>
<desc id="desc">The model got 54 of 200 prompts right. In 282 of 999 shuffled runs, it did as well or better.</desc>
<rect width="940" height="363" rx="14" fill="#101215"/>
<g font-family="Helvetica,Arial,sans-serif" fill="#eee">
<text x="42" y="43" font-size="21" font-weight="bold">Accuracy after shuffling the word labels</text>
<text x="898" y="42" font-size="14" fill="#a6aeb5" text-anchor="end">200 trials   /   999 shuffles</text>''']
for j in range(0,81,20):
    y = 267 - 2*j
    svg.append(f'<path d="M61 {y}H894" stroke="#2d343a"/><text x="47" y="{y+4}" text-anchor="end" font-size="12" fill="#a6aeb5">{j}</text>')
for n,num in sorted(counts.items()):
    fill = "#f3cb87" if n >= r["correct"] else "#75b9af"
    svg.append(f'<rect x="{x(n)-7}" y="{267-num*2}" width="14" height="{num*2}" rx="2" fill="{fill}"/>')
for n in range(30,81,10):
    svg.append(f'<text x="{x(n)}" y="291" fill="#bcc2ca" text-anchor="middle" font-size="13">{n//2}%</text>')
for n,caption,edge,fill in [(50,"Chance   25%","end","#e3ebec"),(54,"Observed   27%","start","#f3cb87")]:
    svg.append(f'<path d="M{x(n)} 89V267" stroke="{fill}" stroke-dasharray="4 3"/><text x="{x(n)}" y="80" text-anchor="{edge}" font-size="15" fill="{fill}">{caption}</text>')
svg.append('''<text x="42" y="334" font-size="15" fill="#f3cb87">282 shuffled runs matched or beat the observed score.</text>
<text x="898" y="334" font-size="14" fill="#d7d8da" text-anchor="end">Permutation p = 0.283</text></g></svg>''')
(root / "docs/shuffles.svg").write_text("\n".join(svg)+"\n")
