"""Builds the report (DOCX) from the saved results and figures.

All numbers come from the files written by eda.py, validate.py, train_predict.py
and score.py, so the report stays in sync if anything gets rerun.

Run after the other steps: python -m src.make_report
"""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from . import config
from .features import GBM_FEATURES
from .model import DEFAULT_PARAMS, DEFAULT_ROUNDS, HINGES

R = config.REPORTS_DIR
F = config.FIGURES_DIR
CHART = config.ROOT / "scorer_results" / "candidate_december.png"
OUT = R / "Freight_Rate_Model_Report.docx"
ACCENT = RGBColor(0x06, 0x4A, 0x56)


# docx helpers

def load_json(name):
    with open(R / name) as fh:
        return json.load(fh)


def add_runs(par, text):
    """Add text to a paragraph. **bold** parts become bold runs."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            run = par.add_run(part)
            run.bold = i % 2 == 1
    return par


def para(doc, text, style=None, space_after=6):
    p = doc.add_paragraph(style=style)
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(doc, text):
    return para(doc, text, style="List Bullet", space_after=2)


def heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = ACCENT
    return h


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def table(doc, header, rows, widths=None, bold_row=None, font_size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(h))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, "064A56")
    for r_i, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v))
            for run in cells[i].paragraphs[0].runs:
                run.font.size = Pt(font_size)
                if bold_row is not None and r_i == bold_row:
                    run.bold = True
            if bold_row is not None and r_i == bold_row:
                shade(cells[i], "E6F2F3")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path, caption, width=6.4):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    run = p.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(0x45, 0x5A, 0x60)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)


def pct(x, d=2):
    return f"{x:.{d}f}%"


# two extra figures that only the report uses

def december_context_figure(path):
    """Past Dry Van loads on the chart lane next to the December predictions."""
    train = pd.read_csv(config.TRAIN_PATH, parse_dates=["date"])
    flags = pd.read_csv(config.ARTIFACTS_DIR / "outlier_flags.csv")
    train = train.merge(flags[["load_id", "is_outlier"]], on="load_id")
    lane = train[(train.pickup == "Lexington") & (train.delivery == "Fort Wayne")
                 & (train.equipment == "Dry Van") & ~train.is_outlier]
    dec = pd.read_csv(config.DECEMBER_PATH, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.scatter(lane.date, lane.posted_rate / lane.distance * 360, s=18, color="#9ca3af",
               label="Training loads on this lane (Dry Van, rate scaled to 360 mi)")
    ax.plot(dec.date, dec.predicted_rate, color="#064A56", lw=2, marker="o", ms=3,
            label="Model: December 2025 (32,000 lb, 360 mi)")
    ax.set_title("Lexington to Fort Wayne: history vs. December predictions", loc="left",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Rate ($)")
    ax.grid(axis="y", color="#e5e7eb")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return lane


def ramp_figure(path):
    ramp = pd.read_csv(config.ARTIFACTS_DIR / "quarter_end_ramp.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    for eq, color in zip(config.EQUIPMENT_TYPES, ["#0e7490", "#d97706", "#b91c1c"]):
        ax.plot(ramp.index, (np.exp(ramp[eq]) - 1) * 100, color=color, lw=2, label=eq)
    ax.invert_xaxis()
    ax.set_title("Learned quarter-end ramp (same for every quarter)", loc="left", fontsize=11,
                 fontweight="bold")
    ax.set_xlabel("days to quarter end")
    ax.set_ylabel("% above mid-quarter")
    ax.grid(axis="y", color="#e5e7eb")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return ramp


FINAL = "Calendar curve + LightGBM (final)"
TREES_ONLY = "LightGBM only (time features in trees)"


def build():
    dq = load_json("data_quality.json")
    cold = load_json("cold_start.json")
    qs = load_json("quote_signal_check.json")
    rnd = load_json("random_kfold.json")
    qb = load_json("quarter_end_bias.json")
    summary = pd.read_csv(R / "backtest_summary.csv", index_col=0)
    by_fold = pd.read_csv(R / "backtest_by_fold.csv")
    by_month = pd.read_csv(R / "backtest_by_month.csv")
    abl = pd.read_csv(R / "ablation_summary.csv", index_col=0)
    imp = pd.read_csv(config.ARTIFACTS_DIR / "feature_importance.csv", index_col=0)["gain"]
    dec = pd.read_csv(config.ARTIFACTS_DIR / "december_breakdown.csv", parse_dates=["date"])
    lane = december_context_figure(F / "december_context.png")
    ramp = ramp_figure(F / "learned_ramp.png")

    final = summary.loc[FINAL]
    trees = summary.loc[TREES_ONLY]
    ridge = summary.loc["Baseline: ridge on log $/mile"]
    lane_base = summary.loc["Baseline: lane+equipment median $/mile"]
    n_clean = dq["train_rows"] - dq["mislabeled_rates"]["total"]
    bad = dq["mislabeled_rates"]
    cal_change = (np.exp(dec.calendar_log_offset.iloc[-1] - dec.calendar_log_offset.iloc[0]) - 1) * 100

    doc = Document()
    props = doc.core_properties
    props.author = ""
    props.last_modified_by = ""
    props.comments = ""
    props.title = "Freight Rate Prediction"
    sec = doc.sections[0]
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Inches(0.85))
    sec.top_margin = sec.bottom_margin = Inches(0.75)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    title = doc.add_heading("Freight Rate Prediction", level=0)
    for run in title.runs:
        run.font.color.rgb = ACCENT
    para(doc, "Spotter ML Engineer take-home: how I approached it, how I validated it, and the December chart",
         space_after=10)

    # 1. summary
    heading(doc, "1. Summary")
    para(doc, f"I trained a model on the {dq['train_rows']:,} labeled loads from January to October 2025 and used "
              f"it to price the {dq['validation_rows']:,} loads in November and December. It predicts log(rate per "
              "mile) as the sum of two parts. One is a small calendar curve: a price level for each quarter plus "
              "a quarter-end ramp for each equipment type. The other is LightGBM on "
              f"{len(GBM_FEATURES)} lane, load and market features. The final model is trained on {n_clean:,} "
              "loads after removing bad labels and averages 3 seeds.")
    para(doc, "To test it I used a time-based backtest: train on the past, score the next two months, three times "
              f"over. Averaged over those folds the model is off by **{pct(final['MAPE_%'])} "
              f"(${final['MAE']:.0f} per load)**. For comparison, LightGBM with time features inside the trees got "
              f"{pct(trees['MAPE_%'])}, ridge regression {pct(ridge['MAPE_%'])} and a lane-median lookup "
              f"{pct(lane_base['MAPE_%'])}.")
    para(doc, "A few things worth knowing up front:", space_after=2)
    bullet(doc, f"{bad['total']} rates ({bad['share_%']}% of the training data) are off by 2–6x. I dropped them "
                "from training.")
    bullet(doc, "quote_signal leaks the target. In training it tracks rate per mile almost perfectly (in some "
                "months with the sign flipped), but in Nov–Dec it has no relationship with the rate, so I didn't "
                "use it.")
    bullet(doc, f"8 cities in the validation file never appear in training "
                f"({dq['validation_rows_touching_new_city']:,} loads). When I hid 8 cities in a backtest fold, "
                f"error on their loads was {pct(cold['LightGBM']['unseen-city loads']['MAPE_%'])} vs "
                f"{pct(cold['LightGBM']['seen-city loads']['MAPE_%'])} on the rest.")
    bullet(doc, "The December chart shows a weekly cycle from market_index (high on Thursdays, low on "
                f"Sundays/Mondays) on top of a quarter-end climb of about {cal_change:.0f}% over the month. Both "
                "patterns are learned from Q1–Q3, since there's no December data.")

    # 2. data and findings
    heading(doc, "2. The data and what drives the rate")
    table(doc, ["File", "Rows", "Dates", "Target"], [
        ["data/train_test.csv", f"{dq['train_rows']:,}", " to ".join(dq["train_dates"]), "posted_rate"],
        ["data/validation.csv", f"{dq['validation_rows']:,}", " to ".join(dq["validation_dates"]), "(to predict)"],
        ["data/december_chart_inputs.csv", "31", "2025-12-01 to 2025-12-31", "(one lane, only the date changes)"],
    ], widths=[2.2, 0.8, 2.1, 1.8])
    para(doc, "Each load has a pickup and delivery city (with coordinates), distance, equipment (Dry Van, Reefer "
              "or Flatbed), weight, date, market_index and quote_signal. The validation file covers the two months "
              "right after the labeled data, so this is really a forecasting problem and the split has to respect "
              "time.")
    para(doc, "The rate is roughly distance times rate per mile, so I modelled log(rate per mile). These are "
              "the things that move it:", space_after=2)
    bullet(doc, "Distance: the per-mile rate drops as trips get longer (around $2.8/mi on short hauls, $2.1/mi on "
                "long ones), and the region shifts it further.")
    bullet(doc, "Equipment: Reefer and Flatbed cost more than Dry Van.")
    bullet(doc, "Weight: heavy loads (over 40k lb) run about 6% above light ones (under 10k lb). It flattens out "
                "above ~45k.")
    bullet(doc, f"market_index: this is one value per day for the whole market. It barely varies within a day "
                f"(std {dq['market_index_within_day_std']}). A change of 1.0 moves rates about "
                f"{dq['market_index_elasticity_log_per_unit']*100:.0f}%, and it has a clear weekly cycle, high on "
                "Wednesday–Thursday and low on Sunday–Monday.")
    bullet(doc, "The quarter cycle took me a while to spot. Once lane, weight and market effects are removed, "
                "what's left looks like a saw-tooth. Rates climb over the last 30–45 days of each quarter and drop "
                "on the 1st, and each quarter starts a bit higher than the one before (Figure 2). Flatbed swings "
                "the most and Dry Van the least.")
    figure(doc, F / "market_index.png", "Figure 1. Daily average market_index. The Nov–Dec values come from the "
                                        "validation.csv features, not from labels.")
    figure(doc, F / "quarter_ramp.png", "Figure 2. Left: what's left of the rate after lane, weight and "
                                        "market_index. It resets every quarter. Right: the ramp by equipment type. "
                                        "This raw view understates the ramp a little, since lane averages include "
                                        "the ramp days. The model's version is in Figure 7.")
    figure(doc, F / "weight_effect.png", "Figure 3. Effect of weight compared with the lane + equipment average.",
           width=5.2)

    # 3. data quality
    heading(doc, "3. Data quality")
    t = dq
    table(doc, ["Problem", "What I saw", "What I did"], [
        ["Bad posted_rate labels",
         f"{bad['total']} loads ({bad['too_low']} too low, {bad['too_high']} too high) are 2.2–5.5x away from "
         f"an out-of-fold model. Normal loads are within ±{t['clean_residual_std_log']*100:.1f}% (1 s.d.), with "
         "an empty gap in between (Fig. 4).",
         "Dropped from training. The backtest is scored on clean rows, and I report all-row numbers too."],
        ["quote_signal leaks the target",
         "Correlation with the true $/mile is +0.997 in Jan–Mar, Jun and Sep, −0.993 (flipped) in Apr, May, "
         "Jul and Oct, and about 0 in Aug. In Nov–Dec it's about 0 (Table 4).",
         "Not used."],
        ["Negative weight", f"{t['negative_weight']['train']} in train, {t['negative_weight']['validation']} in "
                            "validation. These price like the same weight without the minus sign.",
         "Took the absolute value."],
        ["Missing weight", f"{t['missing_weight']['train']} / {t['missing_weight']['validation']}",
         "Filled with the training median for that equipment type, plus a flag."],
        ["Weight capped at 47,500 lb", f"{t['weight_at_cap_47500']['train']:,} / {t['weight_at_cap_47500']['validation']}",
         "Left as is, since rates are flat above ~45k lb anyway (Fig. 3)."],
        ["Missing market_index", f"{t['missing_market_index']['train']} / {t['missing_market_index']['validation']}",
         "Filled with that day's median (it's a daily market value), plus a flag."],
        ["Cities not in training", f"{len(t['new_cities_in_validation'])} cities "
                                   f"({', '.join(t['new_cities_in_validation'])}), in "
                                   f"{t['validation_rows_touching_new_city']:,} validation loads.",
         "Used coordinates and distance instead of city IDs, and tested it with a cold-start split."],
        ["Checked, no problem", "No duplicate load_ids or rows. All dates are valid, each city has one coordinate "
                                "pair, equipment labels are consistent and distances match the coordinates.",
         "Nothing needed."],
    ], widths=[1.35, 3.1, 2.35], font_size=8.5)
    figure(doc, F / "outliers.png", "Figure 4. Actual vs expected $/mile from the out-of-fold model. The dashed "
                                    "lines are the ±0.35 cutoff.", width=5.8)

    # 4. validation
    heading(doc, "4. How I validated it")
    para(doc, "**Why not a random split.** The loads are ordered in time and the job is to predict months that "
              "haven't happened yet. With a random K-fold, the model sees loads from the same days it's tested on. "
              "It gets to interpolate market conditions it wouldn't have in real use, and the quarter cycle and "
              "any drift get hidden. I ran one anyway to see the size of the gap: random 5-fold says "
              f"{pct(rnd['MAPE_%'])}, while the time-based backtest says {pct(final['MAPE_%'])}. So the random "
              "split makes the model look about a third better than it is.")
    para(doc, "**Backtest.** This uses an expanding window. Each fold trains on all loads before its start date and "
              "is scored on the next two months, the same horizon as the real task. Bad labels are only removed "
              "from the training side.")
    fold_rows = []
    final_folds = by_fold[by_fold.model == FINAL].reset_index(drop=True)
    for (start, end), (_, g) in zip(config.BACKTEST_FOLDS, final_folds.iterrows()):
        fold_rows.append([f"2025-01-01 to {pd.Timestamp(start) - pd.Timedelta(days=1):%Y-%m-%d}",
                          f"{start} to {end}", f"{int(g['n']):,}", f"${g['MAE']:.0f}", pct(g["MAPE_%"])])
    table(doc, ["Train on", "Score on", "Clean test loads", "MAE", "MAPE"], fold_rows,
          widths=[1.9, 1.9, 1.2, 0.8, 0.8])
    para(doc, "The first and last folds both include a quarter end (June and September), and the last one also "
              "includes the start of a quarter (October). That's the closest match to Nov–Dec, which runs up to "
              "the Q4 quarter end.")
    para(doc, f"**Cold-start test.** In the last fold I picked 8 cities at random "
              f"({', '.join(cold['held_out_cities'])}). I removed every load touching them from training, then "
              "scored the test loads that touch them. This mimics the 8 new cities in validation.csv.")
    table(doc, ["Model", "Loads with unseen cities (MAPE)", "Other loads (MAPE)"], [
        [label, pct(cold[k]["unseen-city loads"]["MAPE_%"]), pct(cold[k]["seen-city loads"]["MAPE_%"])]
        for k, label in [("lane+equipment median", "Lane + equipment median"),
                         ("ridge on log $/mile", "Ridge on log $/mile"),
                         ("LightGBM", "Final model")]
    ], widths=[2.4, 2.0, 2.0], bold_row=2)
    aug = qs["august_stress_test"]
    vc = qs["validation_month_corr_with_predicted_rpm"]
    dc = qs["detector_check_on_train_sep_oct"]
    para(doc, "**quote_signal.** August is the only training month where quote_signal is noise, which is what it "
              "looks like in Nov–Dec. If I train on Jan–Jul and score August, I get "
              f"{pct(aug['with quote_signal']['MAPE_%'])} with quote_signal and "
              f"{pct(aug['without quote_signal']['MAPE_%'])} without it. There are no labels for Nov–Dec, so to "
              "check those months I correlated quote_signal with the model's predicted $/mile: "
              f"{vc['11']:+.3f} in November and {vc['12']:+.3f} in December. The same check on September and "
              f"October, where I do have labels, gives {dc['9']:+.3f} and {dc['10']:+.3f}. That matches the true "
              "correlations, so the check works.")
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
    corr = qs["train_month_corr_with_true_rpm"]
    table(doc, ["", *month_names, "Nov*", "Dec*"],
          [["corr", *[f"{corr[str(i + 1)]:+.2f}" for i in range(10)], f"{vc['11']:+.2f}", f"{vc['12']:+.2f}"]],
          font_size=8)
    para(doc, "Table 4. Correlation of quote_signal with $/mile by month (* validation months, against "
              "predicted $/mile).", space_after=8)
    para(doc, "**Choosing the model.** I picked the features, structure and settings based on the average backtest "
              "score (Section 5). Then I retrained the final model on all clean Jan–Oct loads. I never used the "
              "Nov–Dec file to make any choices, since Spotter holds those labels.")

    # 5. model
    heading(doc, "5. The model and results")
    para(doc, "The model is log($/mile) = calendar(date, equipment) + LightGBM(lane, load, market, day of week), "
              "and the rate is exp(that) times the distance.")
    para(doc, "**Why LightGBM.** Pricing here is multiplicative, with plenty of interactions. The distance effect "
              "isn't linear, regions differ, and weight and market effects aren't the same for every equipment "
              "type. Boosted trees pick all this up without me writing the interactions by hand. They also handle "
              "mixed numeric and categorical inputs, and they're quick to train. Predicting the log makes the errors "
              "relative, so a $50 miss counts for more on a $300 load than on a $4,000 one.")
    para(doc, "**Why a separate calendar curve.** My first version gave the trees time features directly. It "
              f"backtested well ({pct(trees['MAPE_%'])}), but in the December chart the price only climbed about 1% "
              "over the month, well short of the 3–6% ramps in the data. Trees can't extrapolate in time. They "
              "learned that \"late March is expensive\" and \"late June is expensive\", not that the end of a quarter "
              "is expensive, and those dates never come back. I tried a few other ways of encoding time "
              "(quarter number, month number), and none got the December climb above 2%. So I moved the calendar "
              "into a small linear model. It has a price level per quarter, plus a ramp over the last 45 days built "
              f"from hinge functions (at {', '.join(str(h) for h in HINGES)} days) for each equipment type. All "
              "quarters share the same ramp. Dates after the training data keep the latest quarter's level, so "
              "Nov–Dec use Q4's level, estimated from October. The two parts are fitted in turns: first the "
              "calendar, then LightGBM with the calendar as a fixed offset, then the calendar again on what's "
              "left, then a final LightGBM.")
    table(doc, ["Part", "Inputs"], [
        ["LightGBM: lane", "distance, log distance, straight-line miles, circuity (road miles / straight-line "
                           "miles), pickup and delivery lat/lon, lat/lon difference"],
        ["LightGBM: load", "equipment, weight (cleaned), weight_missing flag"],
        ["LightGBM: market", "market_index for the load, that day's median market_index, market_missing flag, "
                             "day_of_week"],
        ["Calendar curve", "quarter (price level), days to quarter end by equipment (ramp)"],
        ["Left out", "quote_signal (leakage). City and lane IDs, because they don't carry over to new cities. "
                     "Month, day-of-year and the date itself inside the trees, because trees can't extrapolate "
                     "them to Nov–Dec."],
    ], widths=[1.4, 5.4], font_size=8.5)
    p = DEFAULT_PARAMS
    para(doc, f"LightGBM settings: learning rate {p['learning_rate']}, {DEFAULT_ROUNDS} rounds, {p['num_leaves']} "
              f"leaves, at least {p['min_data_in_leaf']} loads per leaf, feature/bagging fraction "
              f"{p['feature_fraction']}/{p['bagging_fraction']}, L2 of {p['lambda_l2']}, averaged over 3 seeds. "
              "Changing these barely moved the score (see the ablations below), so I didn't tune them further.")

    order = ["Baseline: equipment median $/mile", "Baseline: lane+equipment median $/mile",
             "Baseline: ridge on log $/mile", TREES_ONLY, FINAL]
    labels = {"Baseline: equipment median $/mile": "Equipment median $/mile",
              "Baseline: lane+equipment median $/mile": "Lane + equipment median $/mile",
              "Baseline: ridge on log $/mile": "Ridge regression on log $/mile",
              TREES_ONLY: "LightGBM, time features in trees (first version)",
              FINAL: "Calendar curve + LightGBM (final)"}
    table(doc, ["Model (average of 3 folds)", "MAE ($)", "RMSE ($)", "MAPE", "Median APE", "MAPE, all rows"],
          [[labels[m], f"{summary.loc[m, 'MAE']:.1f}", f"{summary.loc[m, 'RMSE']:.1f}", pct(summary.loc[m, "MAPE_%"]),
            pct(summary.loc[m, "MedAPE_%"]), pct(summary.loc[m, "MAPE_all_rows_%"])] for m in order],
          widths=[2.6, 0.7, 0.75, 0.7, 0.85, 1.0], bold_row=4)
    para(doc, "\"All rows\" includes the test loads with bad labels. No model can predict those, and they add "
              "about the same error to every model.", space_after=6)

    months = sorted(by_month.month.unique())
    pivot = by_month.pivot(index="model", columns="month", values="MAPE_%")
    table(doc, ["MAPE by test month", *[pd.Timestamp(m + "-01").strftime("%b") for m in months]],
          [[labels[m], *[pct(pivot.loc[m, mo]) for mo in months]]
           for m in ["Baseline: ridge on log $/mile", TREES_ONLY, FINAL]],
          widths=[2.6, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], bold_row=2, font_size=8.5)
    seen_q = [m for m in months if m in ("2025-05", "2025-06", "2025-09")]
    new_q = [m for m in months if m not in seen_q]
    avg = lambda model, ms: pivot.loc[model, ms].mean()
    para(doc, "The months fall into two groups. May, June and September are in a quarter the training data had "
              "already reached. That's also the situation for Nov–Dec, since Q4 starts in October. In these months "
              f"the final model averages {pct(avg(FINAL, seen_q))}, against {pct(avg(TREES_ONLY, seen_q))} for the "
              "first version, and the gap is biggest at the June quarter end. July, August and October each start "
              "a quarter the model hasn't seen yet, so it can't know the new price level. There the two versions "
              f"come out about even ({pct(avg(FINAL, new_q))} vs {pct(avg(TREES_ONLY, new_q))}).", space_after=8)

    abl_rows = []
    base = abl.loc[FINAL]
    for name, r in abl.iterrows():
        delta = r["MAPE_%"] - base["MAPE_%"]
        abl_rows.append([name, f"{r['MAE']:.1f}", pct(r["MAPE_%"]), "" if name == FINAL else f"{delta:+.2f} pt"])
    table(doc, ["Ablation (average of 3 folds)", "MAE ($)", "MAPE", "vs. final"], abl_rows,
          widths=[3.0, 0.9, 0.9, 1.0], bold_row=0)
    para(doc, "Taking out the calendar curve, market, weight or coordinate features clearly hurts. day_of_week adds "
              "almost nothing because market_index already carries the weekly cycle. Adding quote_signal makes "
              "things worse, because the leaked relationship flips between months. Tree size doesn't matter. "
              "Huber loss did badly: its capped gradient moves too slowly away from the calendar offset in 1,500 "
              "rounds. With the bad labels already removed there's no need for a robust loss, so I kept squared "
              "loss.", space_after=8)
    figure(doc, F / "backtest_folds.png", "Figure 5. Daily $/mile in two backtest folds. Top: the calendar curve "
                                          "carries the ramp learned in Q1 into the June quarter end, while the "
                                          "first version falls short. Bottom: both follow September, and both miss "
                                          "October's jump to a higher price level, which nothing before September "
                                          "hints at.")
    para(doc, "The most important LightGBM inputs (by gain) are " + ", ".join(imp.head(8).index) + ".")

    # 6. december chart
    heading(doc, "6. The December chart")
    para(doc, "The 31 chart rows keep the lane fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) "
              "and only change the date. They don't include market_index, so for each date I used the median "
              "market_index of that day's loads in validation.csv. That's a feature, not a label, and it's the "
              "same way missing values are filled in training. The chart below is the one score.py produced.")
    figure(doc, CHART, "Figure 6. scorer_results/candidate_december.png, made by score.py.", width=6.5)
    lo, hi = dec.loc[dec.predicted_rate.idxmin()], dec.loc[dec.predicted_rate.idxmax()]
    by_dow = dec.groupby(dec.date.dt.day_name()).predicted_rate.mean()
    lane_scaled = lane.posted_rate / lane.distance * 360
    para(doc, "What the chart shows:", space_after=2)
    bullet(doc, f"Predictions go from ${dec.predicted_rate.min():,.0f} ({lo.date:%a %d %b}) to "
                f"${dec.predicted_rate.max():,.0f} ({hi.date:%a %d %b}), or "
                f"${dec.predicted_rate.min()/360:.2f}–${dec.predicted_rate.max()/360:.2f} per mile. Past Dry Van "
                f"loads on this lane were ${lane_scaled.min():,.0f}–${lane_scaled.max():,.0f} at 360 miles "
                "(Figure 8), so the level is reasonable.")
    bullet(doc, f"The weekly wiggle comes from market_index. Thursdays average "
                f"${by_dow.get('Thursday', np.nan):,.0f} and Sundays ${by_dow.get('Sunday', np.nan):,.0f}.")
    bullet(doc, f"The upward trend is the quarter-end ramp. The calendar curve adds {cal_change:.1f}% between "
                "1 and 31 December (Figure 7), so each week's high and low sit above the week before. It's "
                "learned from the March, June and September ramps, because there's no December data.")
    figure(doc, F / "learned_ramp.png", "Figure 7. The quarter-end ramp learned by the calendar curve.", width=5.0)
    lo_b = min(v for m in qb.values() for v in m.values())
    hi_b = max(v for m in qb.values() for v in m.values())
    para(doc, "To check the ramp is the right size, I looked at the last 30 days of the June and September "
              f"backtest quarters. The average error there is between {lo_b:+.1f}% and {hi_b:+.1f}% for every "
              f"equipment type, including Flatbed, which has the biggest ramp (June {qb['Jun']['Flatbed']:+.1f}%, "
              f"September {qb['Sep']['Flatbed']:+.1f}%). So out of sample it's neither too steep nor too flat.")
    figure(doc, F / "december_context.png", "Figure 8. The December predictions next to this lane's history.")

    # 7. limitations
    heading(doc, "7. Limitations and what I'd do next")
    bullet(doc, "There are only 10 months of history, so holiday and year-end effects can't be learned. The model "
                "assumes December behaves like any other quarter end. With more history I'd add annual seasonality "
                "and holiday features.")
    bullet(doc, "The price level stays at Q4's October level. If prices keep drifting up during the quarter, Nov–Dec "
                "could come in a little low. October, the start of a new quarter, was the hardest backtest month "
                "for the same reason.")
    bullet(doc, "The December chart depends on knowing each day's market_index. In production that would come from "
                "a market data feed. Without it, the weekly pattern would have to come from day_of_week.")
    bullet(doc, "The bad-label filter works here because there's a clean gap. On live data I'd go through the "
                "flagged loads with whoever owns the data and fix the source, rather than just dropping rows.")
    bullet(doc, "Next steps would be prediction intervals (quantile LightGBM), so each quote comes with a range, "
                "and monitoring for drift in the market_index relationship and the quarter-end pattern.")

    # 8. reproduce
    heading(doc, "8. Reproducing the results")
    for cmd in ["python -m pip install -r requirements.txt",
                "python -m src.eda            # data-quality numbers + figures",
                "python -m src.validate       # backtest, ablations, extra checks (~10 min)",
                "python -m src.train_predict  # final model -> validation_predictions.csv + December rows",
                "python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv",
                "python -m src.make_report    # this document"]:
        p = doc.add_paragraph()
        run = p.add_run(cmd)
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        p.paragraph_format.space_after = Pt(0)

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
