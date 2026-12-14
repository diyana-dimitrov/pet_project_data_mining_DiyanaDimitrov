# The Wardrobe Paradox: do I really wear everything I own?

Data Mining pet project (Universitat Pompeu Fabra). For two months (11 Oct to 13 Dec 2026) I logged
every garment I wore each day and analysed my own wardrobe with techniques from the course practice
sessions: data cleaning (PS01/PS02), association rules with Apriori (PS04) and time series smoothing
and autoregressive forecasting (PS09).

## Research questions
1. What percentage of my wardrobe do I actually wear, and how concentrated are the wears?
2. Which garments and categories do I combine most often?
3. How do my outfits change over time, and can I predict how warm tomorrow's outfit will be?

## Repository structure
```
wardrobe_analysis.py      # the whole analysis (runs as a script, or cell by cell in VS Code/Jupyter)
data/wardrobe.csv         # inventory: 125 garments, 9 categories
data/wear_log.csv         # one row per garment worn per day
results/                  # produced by the script: figures, csv tables, summary.json
report/report.tex         # 3-page IEEE report (uses results/figures/)
requirements.txt
```

## Data format
* `wardrobe.csv`: `item_id, category, block`. One row per garment, with anonymous IDs such as `jeans_01`.
  Blocks: `top`, `bottom`, `outer`.
* `wear_log.csv`: `date, item_id` (`YYYY-MM-DD`), checked against my outfit photos. One row per garment worn that day; a day may contain
  more than one outfit (e.g. gym + going out). A calendar day with no rows is treated as **missing**,
  not as a day in which I wore nothing.

Only my own clothes are recorded, so no other person appears in the data.

## How to reproduce
```bash
pip install -r requirements.txt
python wardrobe_analysis.py --data data --out results
cd report && pdflatex report.tex && pdflatex report.tex
```
Every number quoted in the report is printed by the script and saved in `results/summary.json`.

## Main results
* I wore 68 of 125 garments (54%) in 60 logged days; the 20% most worn garments account for 71% of all wears.
* Jackets, zip-up sweatshirts and jeans are worn a lot; tops and sweaters (40% of the wardrobe) are rarely worn.
* My most frequent combination is jacket + long-sleeved T-shirt + jeans (30% of days).
* Warm layers increase from October to December, but day-to-day outfits are hard to predict:
  an AR(7) model does not beat the mean of the last 7 days.

## Limitations
Missing or incomplete days (memory and photos), observation may change behaviour, one season only,
several outfits per day mixed in one basket, colours were not recorded, a single person.
See the report for details.
