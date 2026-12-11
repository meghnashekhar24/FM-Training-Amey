"""Build the Word report (docs/Foundation_Model_Default_Prediction_Report.docx).

    python results/build_report.py

Numbers come from results/summary.json (written by make_figures.py from the run's own
outputs) and the intake / tokenizer reports captured in results/terminal/.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "docs" / "Foundation_Model_Default_Prediction_Report.docx"
INK, INK2, ACCENT = RGBColor(0x19, 0x19, 0x19), RGBColor(0x55, 0x55, 0x55), RGBColor(0x1F, 0x4E, 0x8C)

S = json.loads((HERE / "summary.json").read_text())
R1, R2 = S["run_cut"], S["run_cut2"]
ROWS = {(r["features"], r["model"]): r for r in R1["results"]}
ROWS2 = {(r["features"], r["model"]): r for r in R2["results"]}
INTAKE = json.loads(re.sub(r"^\$.*\n", "", (HERE / "terminal" / "02_intake_run_report.txt").read_text()))
MANIFEST = json.loads(re.sub(r"^\$.*\n", "", (HERE / "terminal" / "04_tokenize_manifest.txt").read_text()))
MANIFEST["vocab_size"] = int(re.search(r"vocab (\d+)", (HERE / "terminal" / "05_validate_tokenized.txt").read_text())[1])


def ci(r: dict, k: str) -> str:
    return f"{r[k]:.3f} [{r[k + '_ci'][0]:.3f}–{r[k + '_ci'][1]:.3f}]"


def seeds(r: dict) -> str:
    return f"{r['roc_auc_seed_mean']:.3f} ± {r['roc_auc_seed_sd']:.3f}"


# ---------------------------------------------------------------- document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].font.color.rgb = INK
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.15
for name, size, before in (("Title", 24, 0), ("Heading 1", 16, 18), ("Heading 2", 13, 12)):
    s = st[name]
    s.font.name, s.font.size, s.font.bold = "Calibri", Pt(size), True
    s.font.color.rgb = ACCENT if name != "Title" else INK
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(6)
    s.paragraph_format.keep_with_next = True
    rpr = s.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), "Calibri")


def p(text: str = "", bold_lead: str | None = None, italic=False, size=None, color=None, align=None):
    para = doc.add_paragraph()
    if bold_lead:
        r = para.add_run(bold_lead); r.bold = True
    r = para.add_run(text)
    r.italic = italic
    if size: r.font.size = Pt(size)
    if color: r.font.color.rgb = color
    if align: para.alignment = align
    return para


def bullet(text: str, bold_lead: str | None = None):
    para = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        r = para.add_run(bold_lead); r.bold = True
    para.add_run(text)
    para.paragraph_format.space_after = Pt(3)
    return para


def numbered(text: str, bold_lead: str | None = None):
    para = doc.add_paragraph(style="List Number")
    if bold_lead:
        r = para.add_run(bold_lead); r.bold = True
    para.add_run(text)
    para.paragraph_format.space_after = Pt(3)


def shade(cell, hex_fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def table(header: list[str], rows: list[list[str]], widths: list[float], bold_rows=(), font=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(font)
        shade(c, "E8EEF6")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(v); r.font.size = Pt(font)
            r.bold = ri in bold_rows
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path: Path, caption: str, width=6.3):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = p(caption, italic=True, size=9, color=INK2, align=WD_ALIGN_PARAGRAPH.CENTER)
    cap.paragraph_format.space_after = Pt(10)


def code(text: str):
    for line in text.strip("\n").split("\n"):
        para = doc.add_paragraph()
        r = para.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(9)
        r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Consolas")
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.left_indent = Inches(0.25)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(8)


best = ROWS[("emb+raw", "Logistic regression")]
raw_lr, raw_gb = ROWS[("raw-feature", "Logistic regression")], ROWS[("raw-feature", "GBDT (LightGBM)")]
emb_lr = ROWS[("embeddings", "Logistic regression")]
emb2_lr = ROWS2[("embeddings", "Logistic regression")]
n_task, n_pos = R1["n_task"], R1["n_pos"]
lc = R1["label_counts"]

# ---------------------------------------------------------------- title + summary
doc.add_paragraph("Foundation Model on Bank Event Data: Predicting Default within 12 Months", style="Title")
p("Setup, method and results of the pragmatiq foundation-model assignment, run on the 10,000-customer "
  "bank dataset on a single NVIDIA A10G.", color=INK2)
p("pragmatiq is an independent implementation inspired by the PRAGMA paper (arXiv 2604.08649) and is not "
  "affiliated with or endorsed by Revolut.", italic=True, size=9, color=INK2)

doc.add_heading("Summary", level=1)
p(f"We converted 12 raw bank tables into pragmatiq's event format, pretrained a small transformer on "
  f"customer histories with no labels, and used its 192-number customer embeddings to predict who first "
  f"reaches 90+ days past due in the 12 months after 1 October 2027. The best model, logistic regression on "
  f"the embeddings plus 14 simple raw-table features, reached ROC-AUC {best['roc_auc']:.3f} "
  f"({best['roc_auc_seed_mean']:.3f} ± {best['roc_auc_seed_sd']:.3f} over 5 cross-validation seeds) and "
  f"finds {best['recall_top5']:.0%} of future defaulters in the top 5% of scores.")
bullet(f" Alone, the embeddings reach ROC-AUC {seeds(emb_lr)}, in line with or slightly above the "
       f"assignment's reference model (0.76–0.79).", "The embeddings carry real signal.")
bullet(f" Raw features alone reach {seeds(raw_lr)} with logistic regression; adding the embeddings lifts "
       f"this to {seeds(best)}.", "They add information the hand-made features lack.")
bullet(f" Three epochs of pretraining improved the pretraining objective but lowered default ROC-AUC to "
       f"{seeds(emb2_lr)}. The final model uses one epoch.", "Longer pretraining did not help.")
bullet(f" Only {n_pos} customers default ({n_pos / n_task:.2%}), so every range is wide. Compare models "
       f"on the 5-seed means.", "Small sample.")

table(["Features", "Model", "ROC-AUC [95% range]", "ROC-AUC, 5 seeds", "Recall in top 5%"],
      [["Embeddings + raw", "Logistic regression", ci(best, "roc_auc"), seeds(best), ci(best, "recall_top5")],
       ["Raw features only", "LightGBM", ci(raw_gb, "roc_auc"), seeds(raw_gb), ci(raw_gb, "recall_top5")],
       ["Raw features only", "Logistic regression", ci(raw_lr, "roc_auc"), seeds(raw_lr), ci(raw_lr, "recall_top5")],
       ["Embeddings only", "Logistic regression", ci(emb_lr, "roc_auc"), seeds(emb_lr), ci(emb_lr, "recall_top5")]],
      [1.35, 1.35, 1.45, 1.05, 1.3], bold_rows=(0,))

# ---------------------------------------------------------------- data + environment
doc.add_heading("1. Data and environment", level=1)
p("The dataset has 12 tables in 56 parquet files (570 MB) covering 10,000 customers from 1 October 2025 to "
  "30 September 2028. Every table is split into the same five customer-range files.")
table(["Kind", "Tables", "Use"],
      [["Customer", "customer_profile, customer_snapshot", "profile attributes; snapshot changes as events"],
       ["Events", "txn_event, product_event, interaction_event, session", "event streams"],
       ["Products", "product_snapshot", "snapshot changes as events; source of the default label"],
       ["Reference", "merchant", "adds merchant category (MCC) to each transaction"],
       ["Fraud and collections", "fraud_case, fraud_case_snapshot, collections_case, collections_case_snapshot",
        "never model input (outcomes)"]],
      [1.3, 2.9, 2.3])
p("Everything ran on one AWS GPU instance (NVIDIA A10G, 23 GB; 4 vCPUs; about 15 GB RAM) in a Python 3.11 "
  "environment with torch 2.6 (CUDA 12.4) and pragmatiq 1.1.0. The instance's NVMe disk is fast but wiped "
  "whenever the instance stops, so the raw data, code and backups of every important output were kept on "
  "the root disk.")

# ---------------------------------------------------------------- method
doc.add_heading("2. Method", level=1)
doc.add_heading("2.1 Pipeline", level=2)
numbered(" raw tables to pragmatiq's two input files, events.parquet and profiles.parquet.", "Intake:")
numbered(" fit a tokenizer and turn each customer's history into token sequences.", "Tokenize:")
numbered(" train a small transformer to fill in masked tokens, with no labels.", "Pretrain:")
numbered(" one 192-number vector per customer.", "Embed:")
numbered(" simple classifiers on the vectors predict default.", "Downstream task:")

doc.add_heading("2.2 Intake", level=2)
p("pragmatiq reads two files: events (user_id, timestamp, source, a map of fields) and profiles (user_id, "
  "as_of, attributes, lifelong milestones). The intake package referenced by the assignment guide was not "
  "available on the machine, so we wrote our own converter (intake.py), driven by one mapping file that "
  "holds every client-specific decision:")
bullet(" The four fraud and collections tables are not model input; they describe outcomes and would leak "
       "the label.", "Outcome tables skipped.")
bullet(" alert_id and is_fraud_flagged are dropped from transactions, as are ids, masked account numbers and "
       "later lifecycle timestamps.", "Fraud flags dropped.")
bullet(" product_snapshot and customer_snapshot become change events, compared within the same product or "
       "customer only, so different products are never compared against each other.", "Snapshots diffed per entity.")
bullet(" merchant adds primary_mcc (as mcc) to each transaction.", "Merchant join.")
bullet(" Transactions, product events and snapshots use source 'transaction'; sessions and interaction "
       "events use 'app'. Each event carries a 'kind' field naming its table.", "Sources.")
bullet(" A fixed clock (--now) drops every event and every profile milestone dated on or after it. "
       "customer_is_active is not used: it is the end-of-data status.", "Fixed clock.")
p(f"With the clock at the cut date, intake produced {INTAKE['events']:,} events and {INTAKE['profiles']:,} "
  f"profiles. {INTAKE['users_with_events']:,} customers have events before the cut and "
  f"{INTAKE['profiles_without_events']} have none. It processes one customer partition at a time "
  f"(3 minutes, about 6 GB peak RAM) and writes events sorted by customer and time. "
  f"pragmatiq validate reported 0 errors.")
table(["Table", "Events before the cut"],
      [[k, f"{v:,}"] for k, v in INTAKE["per_table_events"].items()] + [["Total", f"{INTAKE['events']:,}"]],
      [3.0, 2.0], bold_rows=(len(INTAKE["per_table_events"]),))

doc.add_heading("2.3 Tokenize, check and pretrain", level=2)
p(f"Tokenization produced {MANIFEST['n_users']:,} customer sequences in {MANIFEST['n_shards']} shards, "
  f"{MANIFEST['total_tokens'] / 1e6:.1f}M tokens and a vocabulary of {MANIFEST['vocab_size']:,} tokens "
  f"(8 minutes, 4 workers). Every field became a category or a numeric bucket; none needed free-text pieces.")
p("The assignment's validation notebook was not on the machine, so validate_tokenized.py reimplements its "
  "checks: files read and share one schema; no null or duplicate users; token ids inside the vocabulary "
  "with no padding or mask tokens and under 1% unknown; key, value and position lists aligned with their "
  "offsets; timestamps plausible and in time order; hour, day-of-week and day-of-month in range. All 15 "
  "checks passed, and the latest tokenized event is 30 September 2027, the day before the cut.")
p("Pretraining used pragmatiq's small model with its automatic configuration: about 270,000 tokens per "
  "step, 750 steps (one pass over the data), around 300,000 tokens per second and 3.6 GB of GPU memory, "
  "in roughly 13 minutes. The final masked-token accuracy was 78%.")

doc.add_heading("2.4 Label and evaluation", level=2)
p("A customer is labelled 1 if any product reaches 90 or more days past due (days_delinquent in "
  "product_snapshot) between 1 October 2027 and 30 September 2028. The data spans exactly three years, so "
  "this cut leaves 24 months of history and a full 12-month window.")
table(["Customers", "Count"],
      [["Reach 90+ days past due in the window", str(lc["window_90dpd"])],
       ["Already 90+ days past due before the cut", str(lc["prior_90dpd"])],
       ["In both groups", str(lc["both"])],
       ["New defaulters (the positives)", str(lc["new_defaulters"])]], [4.0, 1.0], bold_rows=(3,))
p(f"Customers already delinquent before the cut are dropped, because the question is who starts "
  f"defaulting. The task population is {n_task:,} customers with {n_pos} defaulters ({n_pos / n_task:.2%}).")
p("Evaluation uses stratified 5-fold cross-validation: each customer is scored by a model that never saw "
  "them, and the pooled scores give ROC-AUC, PR-AUC and recall in the top 5%. The 95% ranges come from "
  "1,000 bootstrap resamples of customers; the whole cross-validation is repeated over 5 seeds. A single "
  "train/test split would leave about 13 defaulters in the test set.")
p("Models: logistic regression (standardised inputs, strong regularisation, balanced classes), LightGBM "
  "(shallow trees, weighted for the rare class) and an MLP (128 hidden units, early stopping). Three "
  "feature sets: the embeddings; 14 raw-table features built from pre-cut data only (maximum days past due "
  "overall and in the last 6 months, share of snapshots with any days past due, missed instalments, overdue "
  "amount, utilisation, whether the customer has a credit card, bureau and internal credit scores, assets "
  "under management, number of products, transaction count, decline rate, insufficient-funds declines); "
  "and both together.")

doc.add_heading("2.5 Leakage controls", level=2)
bullet(" Tokenizer, pretraining and embeddings see only data before the cut.", "Cut before everything.")
bullet(" The fraud and collections tables and the fraud flags on transactions are never model input.",
       "Outcome tables excluded.")
bullet(" Closures and KYC reviews dated after the cut are dropped (157 customers close and 2,237 have a KYC "
       "review after the cut). The end-of-data active flag is not used.", "Profile milestones clipped.")
bullet(" Raw features are computed from rows dated before the cut.", "Baseline features are pre-cut.")

# ---------------------------------------------------------------- results
doc.add_heading("3. Results", level=1)
p(f"Task population {n_task:,} customers, {n_pos} defaulters. PR-AUC at chance is {n_pos / n_task:.4f}; "
  f"recall in the top 5% at chance is 0.05.")
order = [("emb+raw", "Logistic regression"), ("emb+raw", "GBDT (LightGBM)"), ("emb+raw", "MLP"),
         ("raw-feature", "GBDT (LightGBM)"), ("raw-feature", "Logistic regression"), ("raw-feature", "MLP"),
         ("embeddings", "Logistic regression"), ("embeddings", "GBDT (LightGBM)"), ("embeddings", "MLP")]
names = {"emb+raw": "Embeddings + raw", "raw-feature": "Raw features", "embeddings": "Embeddings"}
table(["Features", "Model", "ROC-AUC", "PR-AUC", "Recall top 5%", "ROC-AUC, 5 seeds"],
      [[names[f], m.replace("GBDT (LightGBM)", "LightGBM"), ci(ROWS[(f, m)], "roc_auc"), ci(ROWS[(f, m)], "pr_auc"),
        ci(ROWS[(f, m)], "recall_top5"), seeds(ROWS[(f, m)])] for f, m in order],
      [1.1, 1.05, 1.25, 1.15, 1.15, 0.95], bold_rows=(0,), font=8.5)
figure(HERE / "figures" / "auc_by_model.png",
       "Figure 1. ROC-AUC (mean ± SD over 5 seeds) by feature set and model; labels show logistic regression.")
figure(HERE / "figures" / "roc_curves.png",
       "Figure 2. ROC curves of the three main models, out-of-fold scores, seed 0.", width=4.3)

doc.add_heading("3.1 What the results say", level=2)
bullet(f" Logistic regression on the embeddings alone reaches {seeds(emb_lr)}, against 0.76–0.79 for the "
       f"reference foundation model in the assignment notebook.", "Embeddings alone are competitive.")
bullet(f" The 14 raw features reach {seeds(raw_lr)} (logistic) and {seeds(raw_gb)} (LightGBM), close to "
       f"the notebook's raw-table model (0.85). They encode delinquency history directly.",
       "Simple delinquency features are strong.")
bullet(f" Combining both with logistic regression gives {seeds(best)}, against {seeds(raw_lr)} for the "
       f"same model on raw features alone (the seed ranges do not overlap) and {seeds(raw_gb)} for "
       f"LightGBM on raw features (they touch). The bootstrap ranges overlap, so the gain is likely but "
       f"not certain.", "The embeddings add new information.")
bullet(" LightGBM and the MLP do worse than logistic regression on almost every feature set. With "
       f"{n_pos} positives and up to 206 inputs they overfit. The MLP should not be used here.",
       "Flexible models overfit.")
bullet(" pragmatiq's own probe (one 70/30 split, about 13 test defaulters) agrees: on the embeddings, "
       "logistic regression scores 0.68 and gradient boosting 0.73, against 0.59 and 0.50 for its raw-count "
       "baseline with the same classifier.", "Independent check.")

doc.add_heading("3.2 Longer pretraining", level=2)
p(f"The assignment guide suggested longer pretraining as the most promising improvement. We trained "
  f"run_cut2 for three epochs (2,250 steps). It reconstructed masked tokens better (85% against 78% "
  f"accuracy), but its embeddings predicted default worse: logistic regression {seeds(emb2_lr)} against "
  f"{seeds(emb_lr)}. Better reconstruction did not mean more default signal, so the one-epoch model is "
  f"final.")
figure(HERE / "figures" / "pretraining.png",
       "Figure 3. Pretraining loss and masked-token accuracy for the one-epoch and three-epoch runs.")

# ---------------------------------------------------------------- terminal screenshots
doc.add_heading("4. Terminal output", level=1)
p("Each screenshot is the exact command and output from the GPU machine, captured to a text file and drawn "
  "as an image. The text files are in results/terminal/ in the repository.")
for png, cap in (("05_validate_tokenized", "Tokenizer-output checks: 15 PASS, overall PASS."),
                 ("06_pretrain_run_cut", "Pretraining run_cut: loss, masked-token accuracy and throughput."),
                 ("07_downstream_run_cut", "Downstream evaluation of run_cut (final model)."),
                 ("09_pragmatiq_probe", "pragmatiq probe on run_cut against its raw-count baseline.")):
    figure(HERE / "screenshots" / f"{png}.png", f"Screenshot: {cap}", width=6.5)

# ---------------------------------------------------------------- deviations + limitations
doc.add_heading("5. Differences from the assignment guide", level=1)
bullet(" The guide's intake package was not available; intake.py follows its mapping decisions. It keeps "
       "every interaction event, so there are 21.7M events against the guide's 14.3M.", "Own intake.")
bullet(" The pragmatiq-intake fork offered later ships a mapping that feeds the fraud and collections tables "
       "and the fraud flag to the model, and does not clip profile milestones at the clock. Both leak the "
       "label. The repository includes a corrected mapping (mapping_pragmatiq_intake.yaml).",
       "Leaks in the alternative intake.")
bullet(" Results use 5-fold cross-validation over one dataset rather than the notebook's separate train and "
       "test sets, which do not exist here.", "Cross-validation.")
bullet(" The label counts (52, 135, 10, 42) match the guide exactly.", "Same label.")

doc.add_heading("6. Limitations and next steps", level=1)
bullet(f" {n_pos} positives make every estimate noisy; a larger customer set would firm up the ranking.",
       "Sample size.")
bullet(" Profile attributes such as KYC risk rating come from one master row that may reflect values after "
       "the cut. A dated history of that table would remove this small possible leak.", "Profile attributes.")
bullet(" LoRA fine-tuning (pragmatiq finetune) on the same label, and pretraining variants that keep "
       "default-relevant signal (for example fewer interaction events), are the next things to try.",
       "Next steps.")
bullet(" The cut date (1 October 2027), dropping already-delinquent customers and cross-validation are our "
       "choices; confirm them against the assignment.", "To confirm.")

# ---------------------------------------------------------------- reproduce
doc.add_heading("7. Reproducing the results", level=1)
p("From the repository root on the GPU machine, with the raw tables in ~/project/raw and the pragmatiq "
  "environment active:")
code("""
NOW=2027-10-01 TAG=cut bash run_pipeline.sh
W=/opt/dlami/nvme/$USER python results/make_figures.py
python results/render_terminal.py
python results/build_report.py
""")
p("The raw data, parquet outputs, checkpoints and tokenized shards are company data or large files and are "
  "not in the repository.", italic=True, color=INK2)

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print("wrote", OUT)
