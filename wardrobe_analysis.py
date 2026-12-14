# The Wardrobe Paradox: do I really wear everything I own?
# Usage: python wardrobe_analysis.py --data data --out results
 
import argparse
import json
import math
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from apyori import apriori
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
 
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="results")
args, _ = parser.parse_known_args()
DATA, OUT = Path(args.data), Path(args.out)
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
 
WARM_CATEGORIES = {"long_sleeve", "jacket", "zip_sweater"}
MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT = 0.10, 0.6, 1.2
AR_LAGS = 7
TRAIN_FRACTION = 0.8
 
BLUE, LIGHT_BLUE, GREY = "#257de0", "#9dc8f7", "#666666"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": "#191919"})
 
summary = {}
 
 
def pretty(s):
    return str(s).replace("_", " ")
 
 
# 1. Load and clean
wardrobe = pd.read_csv(DATA / "wardrobe.csv")
log = pd.read_csv(DATA / "wear_log.csv", parse_dates=["date"])
log["item_id"] = log["item_id"].str.strip()
assert wardrobe.item_id.is_unique
 
log = log.drop_duplicates(subset=["date", "item_id"])
unknown = set(log.item_id) - set(wardrobe.item_id)
if unknown:
    print(f"WARNING: ids not in the inventory, dropped: {sorted(unknown)}")
    log = log[~log.item_id.isin(unknown)]
 
category_of = wardrobe.set_index("item_id")["category"]
block_of = wardrobe.set_index("item_id")["block"]
log["category"] = log.item_id.map(category_of)
log["block"] = log.item_id.map(block_of)
 
# a calendar day without rows is missing, not a day in which I wore nothing
logged_days = sorted(log.date.unique())
calendar = pd.date_range(log.date.min(), log.date.max())
day_items = log.groupby("date")["item_id"].apply(set)
per_day = log.groupby("date").agg(n_items=("item_id", "size"),
                                  n_bottoms=("block", lambda s: (s == "bottom").sum()))
N_ITEMS = len(wardrobe)
 
summary.update(
    n_items=N_ITEMS, n_categories=wardrobe.category.nunique(),
    first_day=str(log.date.min().date()), last_day=str(log.date.max().date()),
    calendar_days=len(calendar), logged_days=len(logged_days),
    missing_days=len(calendar) - len(logged_days), n_rows=len(log),
    items_per_day=round(per_day.n_items.mean(), 1),
    days_with_2plus_bottoms=int((per_day.n_bottoms >= 2).sum()),
    days_without_bottom=int((per_day.n_bottoms == 0).sum()),
)
 
# 2. How much of my wardrobe do I use?
wears = log.groupby("item_id").size().reindex(wardrobe.item_id, fill_value=0)
n_used = int((wears > 0).sum())
 
# share of all wears that come from the 20% most worn garments
top_n = math.ceil(0.2 * N_ITEMS)
top_share = 100 * wears.sort_values(ascending=False).head(top_n).sum() / wears.sum()
 
# coverage curve: % of the wardrobe worn at least once after d logged days
seen, coverage = set(), []
for d in logged_days:
    seen |= day_items[d]
    coverage.append(100 * len(seen) / N_ITEMS)
coverage = np.array(coverage)
 
by_cat = pd.DataFrame({
    "owned": wardrobe.groupby("category").size(),
    "used": (wears > 0).groupby(category_of).sum(),
    "wears": wears.groupby(category_of).sum(),
})
by_cat["wears_per_item"] = (by_cat.wears / by_cat.owned).round(2)
by_cat["pct_used"] = (100 * by_cat.used / by_cat.owned).round(1)
by_cat = by_cat.sort_values("wears_per_item", ascending=False)
by_cat.to_csv(OUT / "usage_by_category.csv")
wears.rename("wears").sort_values(ascending=False).to_csv(OUT / "wears_per_item.csv")
wears[wears == 0].groupby(category_of).size().rename("never_worn").to_csv(OUT / "never_worn_by_category.csv")
print(by_cat)
 
summary.update(
    n_used=n_used, pct_used=round(100 * n_used / N_ITEMS, 1), n_never=N_ITEMS - n_used,
    top20_n=top_n, top20_share=round(top_share, 1),
    most_worn=wears.idxmax(), most_worn_times=int(wears.max()),
    items_worn_5plus=int((wears >= 5).sum()), items_worn_once=int((wears == 1).sum()),
    day_coverage_50=int(np.argmax(coverage >= 50) + 1) if coverage.max() >= 50 else None,
    final_coverage=round(coverage[-1], 1),
    coverage_after_first_half=round(coverage[len(coverage) // 2 - 1], 1),
)
 
# Figure 1: (a) wears per owned garment by category, (b) coverage curve
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1.15, 1]})
ax[0].barh([pretty(c) for c in by_cat.index], by_cat.wears_per_item, color=BLUE, height=0.6)
ax[0].invert_yaxis()
for i, (_, r) in enumerate(by_cat.iterrows()):
    ax[0].text(r.wears_per_item + 0.15, i, f"{int(r.used)}/{int(r.owned)} worn",
               va="center", fontsize=6, color=GREY)
ax[0].set_xlabel("Wears per owned garment")
ax[0].set_xlim(0, by_cat.wears_per_item.max() * 1.3)
ax[0].set_title("(a) Usage by category", fontsize=8)
ax[1].plot(range(1, len(coverage) + 1), coverage, color=BLUE, lw=2)
ax[1].axhline(100, color=GREY, lw=0.8, ls=":")
ax[1].text(2, 92, "whole wardrobe", fontsize=6, color=GREY)
ax[1].set_ylim(0, 105)
ax[1].set_xlabel("Logged days")
ax[1].set_ylabel("Garments worn at least once (%)")
ax[1].set_title("(b) Wardrobe coverage over time", fontsize=8)
ax[0].grid(axis="x", color="#e6e6e6", lw=0.6)
ax[1].grid(axis="y", color="#e6e6e6", lw=0.6)
for a in ax:
    a.set_axisbelow(True)
plt.tight_layout()
plt.savefig(FIGS / "fig1_usage.pdf")
plt.savefig(FIGS / "fig1_usage.png", dpi=200)
plt.close()
 
 
# 3. Which garments do I combine? (Apriori, one basket per day)
def run_apriori(baskets, min_support, min_confidence, min_lift):
    rows = []
    for rec in apriori(baskets, min_support=min_support, min_confidence=min_confidence,
                       min_lift=min_lift, max_length=3):
        for st in rec.ordered_statistics:
            if st.items_base and st.items_add:
                rows.append(dict(antecedent=", ".join(sorted(st.items_base)),
                                 consequent=", ".join(sorted(st.items_add)),
                                 support=rec.support, confidence=st.confidence, lift=st.lift))
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    return pd.DataFrame(rows, columns=cols).sort_values("lift", ascending=False).reset_index(drop=True)
 
 
# my own implementation of the measures, to check apyori
def support(baskets, itemset):
    return sum(set(itemset) <= set(b) for b in baskets) / len(baskets)
 
 
def confidence(baskets, a, c):
    return support(baskets, set(a) | set(c)) / support(baskets, a)
 
 
def lift(baskets, a, c):
    return confidence(baskets, a, c) / support(baskets, c)
 
 
cat_baskets = [sorted(set(log[log.date == d].category)) for d in logged_days]
rules = run_apriori(cat_baskets, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT)
rules.round(3).to_csv(OUT / "rules_category.csv", index=False)
 
for r in rules.itertuples():
    a, c = r.antecedent.split(", "), r.consequent.split(", ")
    assert abs(confidence(cat_baskets, a, c) - r.confidence) < 1e-9
    assert abs(lift(cat_baskets, a, c) - r.lift) < 1e-9
 
# Table 1: strongest rule for each single consequent
table1 = (rules[~rules.consequent.str.contains(",")]
          .drop_duplicates("consequent").head(5).round(2))
table1.to_csv(OUT / "table1_rules.csv", index=False)
print(table1.to_string())
 
# garment level: pairs worn together on at least 4 days
item_baskets = [sorted(day_items[d]) for d in logged_days]
rules_item = run_apriori(item_baskets, 4 / len(item_baskets), 0.6, 1.5)
rules_item.round(3).to_csv(OUT / "rules_item.csv", index=False)
print(rules_item.to_string())
 
summary.update(n_rules=len(rules), n_item_rules=len(rules_item),
               support_jacket=round(support(cat_baskets, ["jacket"]), 2),
               support_jeans=round(support(cat_baskets, ["jeans"]), 2),
               support_long_sleeve=round(support(cat_baskets, ["long_sleeve"]), 2),
               support_sweatpants=round(support(cat_baskets, ["sweatpants"]), 2))
 
# 4. How do my outfits change over time? (warm score = warm layers per day)
warm = log.assign(w=log.category.isin(WARM_CATEGORIES)).groupby("date")["w"].sum().astype(float)
series = warm.reindex(calendar).interpolate(limit=3, limit_area="inside")
smooth = series.rolling(7, min_periods=4).mean()
 
jacket_day = log.assign(j=log.category == "jacket").groupby("date")["j"].max().reindex(calendar)
half = len(calendar) // 2
jfirst = jacket_day.iloc[:half].dropna().astype(float)
jsecond = jacket_day.iloc[half:].dropna().astype(float)
 
acf = {lag: series.autocorr(lag) for lag in (1, 7)}
 
# autoregressive model on the previous 7 days vs two simple baselines
lags = pd.DataFrame({f"lag{k}": series.shift(k) for k in range(1, AR_LAGS + 1)})
data = pd.concat([lags, series.rename("y")], axis=1).dropna()
cut = int(TRAIN_FRACTION * len(data))
train, test = data.iloc[:cut], data.iloc[cut:]
model = LinearRegression().fit(train.drop(columns="y"), train.y)
preds = {
    "AR(7) regression": model.predict(test.drop(columns="y")),
    "Same as yesterday": test["lag1"].values,
    "Mean of last 7 days": test[[f"lag{k}" for k in range(1, AR_LAGS + 1)]].mean(axis=1).values,
}
rmse = {name: round(float(np.sqrt(mean_squared_error(test.y, p))), 2) for name, p in preds.items()}
 
summary.update(
    warm_mean=round(float(series.mean()), 2),
    warm_first_half=round(float(series.iloc[:half].mean()), 2),
    warm_second_half=round(float(series.iloc[half:].mean()), 2),
    jacket_days_first_half_pct=round(100 * float(jfirst.mean())),
    jacket_days_second_half_pct=round(100 * float(jsecond.mean())),
    acf_lag1=round(acf[1], 2), acf_lag7=round(acf[7], 2),
    forecast_test_days=len(test), rmse=rmse,
)
 
# Figure 2: warm layers per day and 7-day moving average
fig, ax = plt.subplots(figsize=(3.4, 1.8))
ax.scatter(series.index, series.values, s=10, color=LIGHT_BLUE, zorder=2, label="daily")
ax.plot(smooth.index, smooth.values, color=BLUE, lw=2, zorder=3, label="7-day moving average")
ax.set_ylabel("Warm layers per day")
ax.set_ylim(-0.2, series.max() + 0.8)
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.tight_layout()
plt.savefig(FIGS / "fig2_warm_layers.pdf")
plt.savefig(FIGS / "fig2_warm_layers.png", dpi=200)
plt.close()
 
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
 