from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor, white
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, HRFlowable, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "reports" / "Freight_Rate_ML_Assessment_Report.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

NAVY = HexColor("#064A56")
SLATE = HexColor("#455A60")
LIGHT = HexColor("#D9E2E4")

styles = getSampleStyleSheet()
title_st = ParagraphStyle("title", parent=styles["Title"], textColor=NAVY, fontSize=20, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=14, spaceAfter=6)
body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6, alignment=TA_LEFT)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=16, spaceAfter=3)
meta = ParagraphStyle("meta", parent=body, fontSize=9, textColor=SLATE)

doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.9*inch, rightMargin=0.9*inch,
                        topMargin=0.8*inch, bottomMargin=0.8*inch,
                        title="Freight Rate ML Assessment Report", author="Saad")

story = []

story.append(Paragraph("Freight Rate Prediction — ML Engineer Assessment", title_st))
story.append(Paragraph("Spotter &nbsp;|&nbsp; Machine Learning Engineer Position &nbsp;|&nbsp; Candidate: Saad", meta))
story.append(Spacer(1, 8))
story.append(HRFlowable(width="100%", thickness=1.2, color=NAVY))
story.append(Spacer(1, 10))

story.append(Paragraph("Overview", h2))
story.append(Paragraph(
    "This report documents the end-to-end solution for the Freight Rate Prediction challenge. "
    "The objective was to predict <b>posted_rate</b> (freight rate in USD) for truckload shipments using historical "
    "labeled data, then generate predictions for a 12,000-load validation set and a fixed 31-day December lane "
    "(Lexington &rarr; Fort Wayne, 360 miles, Dry Van, 32,000 lb). The solution was validated with the provided "
    "<i>score.py</i> scorer, which confirmed both output files pass all structural and content checks.", body))

story.append(Paragraph("1. Data Exploration — Key Findings", h2))
story.append(Paragraph(
    "The training set (<i>data/train_test.csv</i>) contains 48,000 labeled loads from 2025-01-01 to 2025-10-31 with 14 columns. "
    "Exploration revealed:", body))
for b in [
    "<b>Distance is the dominant driver.</b> Correlation of <i>distance</i> with <i>posted_rate</i> is ~0.91, far stronger than any other feature (|weight| ~0.03, |market_index| ~0.03, |quote_signal| ~0.04). Rate scales roughly linearly with miles.",
    "<b>Target distribution is right-skewed.</b> <i>posted_rate</i> ranges from $57 to $25,533 (median ~$2,031, mean ~$2,374). Long-haul loads produce high-rate outliers, motivating a log-transform of the target.",
    "<b>Three equipment types.</b> Dry Van (~57%), Reefer (~25%), Flatbed (~18%). Equipment is treated as a categorical one-hot feature.",
    "<b>Temporal span.</b> Training dates cover Jan–Oct 2025; validation covers Nov–Dec 2025, so the model must generalize forward in time.",
    "<b>Sanity check on the fixed lane.</b> In training, Lexington &rarr; Fort Wayne loads (32 loads, ~346–385 miles, all equipment) have a median posted rate of ~$849. Restricting to Dry Van only (21 loads, ~351–379 miles) gives a median of ~$808. The December predictions for this lane (fixed 360 miles, 32,000 lb Dry Van) median ~$854, about $46 above the Dry Van training median. Weight correlates positively with rate on this lane (r≈0.61, n=21); overall weight correlates at only 0.03 across all loads, so the lane-level relationship may partly reflect distance or timing. The 32,000 lb fixed weight is above the Dry Van lane median (~26,800 lb), making it a likely contributor to the higher December rate.",
]:
    story.append(Paragraph("• " + b, bullet))

story.append(Paragraph("2. Data-Quality Issues and Remediation", h2))
for b in [
    "<b>Missing <i>weight</i>:</b> 300 training rows and 165 validation rows. Imputed with the training median.",
    "<b>Missing <i>market_index</i>:</b> 374 training rows and 249 validation rows. Imputed with the training median.",
    "<b>December inputs lack location/market fields:</b> <i>data/december_chart_inputs.csv</i> omits <i>market_index</i> and <i>quote_signal</i> (imputed with training medians). Its lat/lon use the real Lexington (36.99152, -84.99876) and Fort Wayne (41.31561, -85.36206) coordinates observed in the training data, so <i>lat_diff</i>/<i>lon_diff</i> reflect true lane geometry rather than zeros.",
    "<b>Unseen locations in validation:</b> 8 cities appear as new pickups and deliveries in validation (e.g., Chicago, Laredo). Location was therefore <b>not</b> used as a high-cardinality categorical. Continuous pickup/delivery lat/lon (and their deltas) still generalize because they encode geometry rather than city identity: a model trained on coordinate differences can score a route between two previously unseen cities as long as their positions fall within the observed range.",
    "<b>Scale differences:</b> Rate spans two orders of magnitude; <i>log1p</i> target transform stabilizes variance and improves fit.",
    "<b>Positivity:</b> All predictions clipped to &gt; 0 to satisfy the scorer's positivity constraint.",
]:
    story.append(Paragraph("• " + b, bullet))

story.append(Paragraph("3. Feature Engineering", h2))
story.append(Paragraph(
    "Features derived from the raw columns:", body))
for b in [
    "<b>Core numeric:</b> <i>distance</i>, <i>weight</i>, <i>market_index</i>, <i>quote_signal</i>, <i>pickup_lat/lon</i>, <i>delivery_lat/lon</i>.",
    "<b>Derived geography:</b> <i>lat_diff</i>, <i>lon_diff</i> (directional displacement), <i>distance_per_weight</i> (load density).",
    "<b>Date parts:</b> <i>month</i>, <i>day_of_week</i>, <i>day_of_month</i>, <i>is_weekend</i> to capture seasonal/weekly rate patterns.",
    "<b>Equipment:</b> one-hot encoded (<i>equipment_Dry Van</i>, <i>equipment_Flatbed</i>, <i>equipment_Reefer</i>).",
    "<b>December lane:</b> real Lexington (36.99152, -84.99876) and Fort Wayne (41.31561, -85.36206) coordinates observed in the training data were used for the fixed lane, rather than zeros, so <i>lat_diff</i>/<i>lon_diff</i> reflect true geometry.",
]:
    story.append(Paragraph("• " + b, bullet))

story.append(Paragraph("4. Model Selection and Reasoning", h2))
story.append(Paragraph(
    "A <b>gradient-boosted tree (XGBoost)</b> regressor was chosen. Reasons:", body))
for b in [
    "Handles heterogeneous numeric + categorical features and non-linear relationships without heavy preprocessing.",
    "Robust to outliers and the skewed rate distribution (especially with log-target).",
    "Performs well on tabular data and is fast to train at this scale (48k rows).",
    "Provides feature importance for interpretability.",
]:
    story.append(Paragraph("• " + b, bullet))
story.append(Paragraph(
    "Hyperparameters: n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, "
    "min_child_weight=5, reg_alpha=1.0, reg_lambda=2.0. Target modeled as <i>log1p(posted_rate)</i>; final predictions "
    "reverted with <i>expm1</i> and clipped to positive values.", body))

story.append(Paragraph("5. Train/Validation Split and Evaluation", h2))
story.append(Paragraph(
    "Two evaluation strategies were used, reported honestly with their limitations:", body))
for b in [
    "<b>Random 85/15 hold-out</b> (random_state=42): MAE ≈ $117, RMSE ≈ $569, R² ≈ 0.854. Metrics are computed on dollar-scale predictions (log-target converted back with expm1). A random split shuffles across time, so it measures overall fit but <b>does not</b> guard against temporal leakage — it is not a true out-of-time test.",
    "<b>Chronological hold-out</b> (train Jan–Aug 2025, test Sep–Oct 2025): MAE ≈ $141, RMSE ≈ $643, R² ≈ 0.823. This respects the time order and is a stronger proxy for how the model will perform on the Nov–Dec validation set, which lies chronologically after training. The slightly higher error is expected given distribution shift across months.",
]:
    story.append(Paragraph("• " + b, bullet))
story.append(Paragraph(
    "After development evaluation, the final model was refit on all 48,000 training rows before generating validation and "
    "December predictions. Because validation spans Nov–Dec 2025 (after training's Jan–Oct window), the chronological "
    "hold-out is the more relevant indicator of real-world generalization.", body))

story.append(Paragraph("6. Code Walkthrough", h2))
for b in [
    "<i>src/train_model.py</i>: loads <i>data/train_test.csv</i>, engineers features, imputes missing values with training medians, "
    "evaluates with both a random and a chronological hold-out, trains XGBoost on log1p(target), refits on all training data, "
    "writes <i>outputs/validation_predictions.csv</i> (load_id, predicted_rate) and completes <i>data/december_chart_inputs.csv</i> with "
    "predicted_rate, saves <i>models/model.joblib</i> and <i>models/features.joblib</i>.",
    "<i>src/score.py</i> (provided): validates both output files against strict schemas (12,000 unique TE- ids; 31 fixed December rows) "
    "and renders <i>outputs/candidate_december.png</i>.",
    "Run: <i>python src/train_model.py</i>, then <i>python src/score.py --predictions outputs/validation_predictions.csv --december-predictions data/december_chart_inputs.csv</i>.",
]:
    story.append(Paragraph("• " + b, bullet))

story.append(Paragraph("7. Outputs", h2))
story.append(Paragraph(
    "- <b>outputs/validation_predictions.csv</b> — 12,000 rows, columns load_id,predicted_rate; mean predicted rate ≈ $2,359. "
    "Validated by score.py.", bullet))
story.append(Paragraph(
    "- <b>data/december_chart_inputs.csv</b> — 31 rows (one per day, 2025-12-01 to 2025-12-31) with fixed lane inputs and predicted_rate. "
    "Validated by score.py; chart generated below.", bullet))
story.append(Paragraph(
    "- <b>models/model.joblib</b> / <b>models/features.joblib</b> — trained pipeline artifacts (features.joblib stores the full 18-feature list used at training).", bullet))

story.append(Spacer(1, 12))
story.append(Paragraph("December 2025 Prediction Chart", h2))
img = Image(str(BASE / "outputs" / "candidate_december.png"), width=6.6*inch, height=6.6*inch*4.8/10.8)
story.append(img)

doc.build(story)
print("PDF written:", OUT)
