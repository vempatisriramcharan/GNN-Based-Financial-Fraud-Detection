"""
Light Theme PowerPoint Presentation Generator for ITP / Project Phase-I Progress
================================================================================
Generates an executive, academic-grade 16:9 widescreen presentation:
'Financial_Fraud_Detection_GNN_Progress_Presentation.pptx'

Key Improvements:
- Strict Word-Wrap & Text Bounding on EVERY textbox (no text overflow outside cards or slide edges)
- Tuned font sizes and line heights so all bullet points fit neatly within cards
- Clean Light Theme: Slate-50 canvas (#F8FAFC), pure white cards (#FFFFFF), subtle borders (#E2E8F0)
- Balanced visual cards with embedded high-res figures and category pill badges
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# ==========================================
# Premium Light Theme Palette
# ==========================================
BG_CANVAS = RGBColor(248, 250, 252)     # #F8FAFC Slate-50 Canvas
CARD_BG = RGBColor(255, 255, 255)       # #FFFFFF Pure White Card
CARD_BORDER = RGBColor(226, 232, 240)   # #E2E8F0 Slate-200 Border

# Typography Colors
TEXT_HEADING = RGBColor(15, 23, 42)     # #0F172A Deep Navy / Slate-900
TEXT_TITLE = RGBColor(30, 41, 59)       # #1E293B Slate-800
TEXT_BODY = RGBColor(51, 65, 85)        # #334155 Slate-700 High Contrast
TEXT_MUTED = RGBColor(100, 116, 139)    # #64748B Slate-500 Subtext
TEXT_FOOTER = RGBColor(148, 163, 184)   # #94A3B8 Slate-400

# Harmonious Accents
ACCENT_BLUE = RGBColor(29, 78, 216)     # #1D4ED8 Deep Royal Blue
ACCENT_CYAN = RGBColor(2, 132, 199)     # #0284C7 Rich Sky Blue
ACCENT_GREEN = RGBColor(5, 150, 105)    # #059669 Emerald Green
ACCENT_AMBER = RGBColor(217, 119, 6)    # #D97706 Warm Dark Amber
ACCENT_RED = RGBColor(220, 38, 38)      # #DC2626 Crimson Red
ACCENT_PURPLE = RGBColor(109, 40, 217)  # #6D28D9 Violet Purple

# Badge Tint Backgrounds
TINT_BLUE = RGBColor(239, 246, 255)     # #EFF6FF
TINT_CYAN = RGBColor(240, 249, 255)     # #F0F9FF
TINT_GREEN = RGBColor(236, 253, 245)    # #ECFDF5
TINT_AMBER = RGBColor(254, 243, 199)    # #FEF3C7
TINT_RED = RGBColor(254, 242, 242)      # #FEF2F2
TINT_PURPLE = RGBColor(245, 243, 255)   # #F5F3FF

def set_slide_background(slide, slide_num: int = None, total_slides: int = 14):
    """Sets uniform light canvas with top royal blue decorative line and subtle footer."""
    # Main Canvas (Slate-50)
    bg_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = BG_CANVAS
    bg_shape.line.fill.background()
    
    # Top Accent Line (Royal Blue)
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.08))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = ACCENT_BLUE
    top_bar.line.fill.background()
    
    # Subtle Footer (Only on content slides)
    if slide_num and slide_num > 1:
        ft_box = slide.shapes.add_textbox(Inches(0.8), Inches(7.1), Inches(8.5), Inches(0.3))
        tf = ft_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = "Industrial Training & Practice (ITP) • Advanced Financial Fraud Detection using Graph Neural Networks"
        p.font.size = Pt(8.5)
        p.font.color.rgb = TEXT_FOOTER
        p.font.name = "Calibri"
        
        num_box = slide.shapes.add_textbox(Inches(11.0), Inches(7.1), Inches(1.5), Inches(0.3))
        tf_num = num_box.text_frame
        tf_num.word_wrap = True
        tf_num.margin_left = tf_num.margin_top = tf_num.margin_right = tf_num.margin_bottom = 0
        p_num = tf_num.paragraphs[0]
        p_num.alignment = PP_ALIGN.RIGHT
        p_num.text = f"{slide_num} / {total_slides}"
        p_num.font.size = Pt(9)
        p_num.font.bold = True
        p_num.font.color.rgb = TEXT_MUTED
        p_num.font.name = "Arial"
        
    return bg_shape

def add_header(slide, badge_text: str, title_text: str, subtitle_text: str = None, 
               badge_bg = TINT_BLUE, badge_color = ACCENT_BLUE):
    """Adds standard light header with category badge pill, bold dark title, and subtitle."""
    # Category Pill Badge
    badge_shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.35), Inches(3.4), Inches(0.32))
    badge_shape.fill.solid()
    badge_shape.fill.fore_color.rgb = badge_bg
    badge_shape.line.color.rgb = badge_color
    badge_shape.line.width = Pt(1.0)
    tf_b = badge_shape.text_frame
    tf_b.word_wrap = True
    tf_b.margin_left = tf_b.margin_top = tf_b.margin_right = tf_b.margin_bottom = 0
    p_b = tf_b.paragraphs[0]
    p_b.text = badge_text.upper()
    p_b.alignment = PP_ALIGN.CENTER
    p_b.font.size = Pt(9)
    p_b.font.bold = True
    p_b.font.color.rgb = badge_color
    p_b.font.name = "Arial"
    
    # Main Title
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.72), Inches(11.7), Inches(0.55))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.size = Pt(21)
    p_t.font.bold = True
    p_t.font.color.rgb = TEXT_HEADING
    p_t.font.name = "Arial"
    
    # Subtitle
    if subtitle_text:
        sub_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.25), Inches(11.7), Inches(0.35))
        tf_s = sub_box.text_frame
        tf_s.word_wrap = True
        tf_s.margin_left = tf_s.margin_top = tf_s.margin_right = tf_s.margin_bottom = 0
        p_s = tf_s.paragraphs[0]
        p_s.text = subtitle_text
        p_s.font.size = Pt(11.5)
        p_s.font.color.rgb = TEXT_MUTED
        p_s.font.name = "Calibri"

def add_card(slide, left, top, width, height, title: str = None, title_color = ACCENT_BLUE, 
             top_stripe_color = None):
    """Adds a rounded pure white card container with subtle slate border."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1.2)
    
    # Optional Top Accent Stripe on Card
    if top_stripe_color:
        stripe = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left + Inches(0.02), top + Inches(0.02), width - Inches(0.04), Inches(0.08))
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = top_stripe_color
        stripe.line.fill.background()
    
    if title:
        tx_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.18), width - Inches(0.4), Inches(0.4))
        tf = tx_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(12.5)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.font.name = "Arial"
    return card

def add_textbox_strict(slide, left, top, width, height):
    """Creates a textbox with guaranteed word wrap and zero margin leakage."""
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    return tb, tf

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(BASE_DIR, "analysis", "figures")

def build_presentation(output_path: str = None):
    if output_path is None:
        output_path = os.path.join(BASE_DIR, "Financial_Fraud_Detection_PreProcessing_and_Statistical_Analysis.pptx")
    print("=" * 75)
    print("BUILDING LIGHT-THEME PRE-PROCESSING & STATISTICAL ANALYSIS PPTX")
    print("=" * 75)
    
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    TOTAL_SLIDES = 14

    # ==========================================
    # SLIDE 1: Title Slide (Hero Card Design)
    # ==========================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1, 1, TOTAL_SLIDES)
    
    # Hero Card (width: 11.333, left: 1.0 -> right edge: 12.333, well inside 13.333)
    hero = add_card(s1, Inches(1.0), Inches(1.1), Inches(11.333), Inches(5.3), top_stripe_color=ACCENT_BLUE)
    
    # Category Pill
    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.5), Inches(1.5), Inches(5.6), Inches(0.35))
    pill.fill.solid()
    pill.fill.fore_color.rgb = TINT_BLUE
    pill.line.color.rgb = ACCENT_BLUE
    pill.line.width = Pt(1.0)
    tf_p = pill.text_frame
    tf_p.word_wrap = True
    tf_p.margin_left = tf_p.margin_top = tf_p.margin_right = tf_p.margin_bottom = 0
    p = tf_p.paragraphs[0]
    p.text = "INDUSTRIAL TRAINING & PRACTICE (ITP) • PROJECT PHASE-I REVIEW"
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = ACCENT_BLUE
    p.font.name = "Arial"
    
    # Main Title
    tb_title, tf_title = add_textbox_strict(s1, Inches(1.5), Inches(2.05), Inches(10.0), Inches(1.4))
    p = tf_title.paragraphs[0]
    p.text = "Advanced Financial Fraud Detection\nUsing Graph Neural Networks (GNN)"
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = TEXT_HEADING
    p.font.name = "Arial"
    
    # Subtitle Description (Strict Word Wrap & Controlled Width)
    tb_sub, tf_sub = add_textbox_strict(s1, Inches(1.5), Inches(3.55), Inches(10.0), Inches(1.1))
    p = tf_sub.paragraphs[0]
    p.text = "End-to-End Milestone Progress: Multi-Domain Benchmark Datasets • 10-Metric Descriptive Analytics • Parametric Inferential Rigor (ANOVA & MANOVA) • PCA Feature Extraction • Topological Graph Construction"
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_BODY
    p.font.name = "Calibri"

    # Badges Row (Soft Pastel Colors)
    badges = [
        ("4 Benchmark Datasets", TINT_BLUE, ACCENT_BLUE),
        ("ANOVA & MANOVA Rigor", TINT_AMBER, ACCENT_AMBER),
        ("PCA Latent Geometry", TINT_GREEN, ACCENT_GREEN),
        ("High-Homophily GNN Graphs", TINT_PURPLE, ACCENT_PURPLE)
    ]
    for i, (b_txt, b_bg, b_col) in enumerate(badges):
        b_x = Inches(1.5 + i * 2.55)
        b_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, b_x, Inches(4.8), Inches(2.4), Inches(0.65))
        b_card.fill.solid()
        b_card.fill.fore_color.rgb = b_bg
        b_card.line.color.rgb = b_col
        b_card.line.width = Pt(1.2)
        tf_bc = b_card.text_frame
        tf_bc.word_wrap = True
        tf_bc.margin_left = tf_bc.margin_top = tf_bc.margin_right = tf_bc.margin_bottom = 0
        p = tf_bc.paragraphs[0]
        p.text = b_txt
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = b_col

    # ==========================================
    # SLIDE 2: Project Motivation & Problem Formulation
    # ==========================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2, 2, TOTAL_SLIDES)
    add_header(s2, "Problem Formulation & Motivation", 
               "Why Traditional Fraud Detection Fails in Modern Finance",
               "Transitioning from flat tabular models to relational graph representations",
               TINT_RED, ACCENT_RED)
    
    probs = [
        ("The I.I.D. Fallacy", 
         "Standard tabular classifiers (Random Forest, XGBoost, MLP) assume transactions are Independent and Identically Distributed (i.i.d.).\n\nReality: Modern fraud relies on organized collusion rings, money-mule accounts, and multi-hop transaction splitting that tabular models completely ignore.",
         ACCENT_RED),
        ("Extreme Class Imbalance", 
         "Fraud occurs in less than 0.2% of transactions (0.17% in Credit Card, 0.12% in PaySim).\n\nConsequence: Standard cost functions default to majority-class bias. Requires parametric effect-size screening, focal loss, and threshold optimization (τ*).",
         ACCENT_AMBER),
        ("Adversarial Camouflage", 
         "Sophisticated fraudsters deliberately mimic legitimate behavioral attributes (amounts, active hours, transaction velocity) to evade univariate filters.\n\nSolution: Graph Neural Networks aggregate relational context from neighboring nodes to expose hidden anomalies.",
         ACCENT_BLUE)
    ]
    for i, (title, desc, col) in enumerate(probs):
        add_card(s2, Inches(0.8 + i * 3.95), Inches(1.75), Inches(3.75), Inches(4.9), title, col, top_stripe_color=col)
        tb, tf = add_textbox_strict(s2, Inches(0.95 + i * 3.95), Inches(2.35), Inches(3.45), Inches(4.1))
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_BODY
        p.font.name = "Calibri"

    # ==========================================
    # SLIDE 3: Multi-Domain Benchmark Datasets
    # ==========================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3, 3, TOTAL_SLIDES)
    add_header(s3, "Empirical Scope & Benchmarks", 
               "Comprehensive Multi-Domain Benchmark Datasets",
               "Validating algorithms across e-commerce, mobile wallets, cryptocurrencies, and P2P finance",
               TINT_CYAN, ACCENT_CYAN)
    
    ds_data = [
        ("Credit Card Fraud", "284,807 txs | 31 Features", "European Cardholders Benchmark", 
         "Extreme class imbalance (0.17% fraud). Features anonymized via PCA (V1-V28) with continuous Amount and Time. Primary benchmark for dense tabular anomaly detection.", ACCENT_BLUE),
        ("PaySim Mobile-Money", "6,362,620 txs | 35 Features", "Synthetic Mobile Financial Logs", 
         "Simulates real-world mobile transactions with Transfer & Cash-out fraud patterns. Features domain indicators: drain percentages, balance discrepancies, and merchant flags.", ACCENT_GREEN),
        ("Elliptic Bitcoin", "203,769 nodes | 234,355 edges", "Native Blockchain Transaction Graph", 
         "Real-world Bitcoin transactions mapped to a directed graph. 166 features per node (93 local transaction features + 72 neighbor-aggregated features) across 49 temporal timesteps.", ACCENT_AMBER),
        ("DGraph-Fin", "15,509 nodes | 118,389 edges", "Dynamic Social & P2P Finance Network", 
         "Dynamic financial network tracking user lifecycle progressions, registration recency weights, macro-network volatility, and directed user relations.", ACCENT_PURPLE)
    ]
    for i, (title, stats, sub, desc, col) in enumerate(ds_data):
        row = i // 2
        col_idx = i % 2
        x = Inches(0.8 + col_idx * 5.95)
        y = Inches(1.75 + row * 2.65)
        add_card(s3, x, y, Inches(5.75), Inches(2.45), title, col, top_stripe_color=col)
        
        tb, tf = add_textbox_strict(s3, x + Inches(0.2), y + Inches(0.55), Inches(5.35), Inches(1.75))
        p1 = tf.paragraphs[0]
        p1.text = f"{stats} • {sub}"
        p1.font.size = Pt(10.5)
        p1.font.bold = True
        p1.font.color.rgb = col
        
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.size = Pt(11)
        p2.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 4: End-to-End System Architecture
    # ==========================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4, 4, TOTAL_SLIDES)
    add_header(s4, "System Design & Methodology", 
               "End-to-End Methodological Architecture",
               "Systematic transition from raw ingestion to graph construction and neural modeling",
               TINT_PURPLE, ACCENT_PURPLE)
    
    stages = [
        ("1. Preprocessing", 
         "• Chronological splits\n• Robust & Standard scaling\n• Outlier capping\n• Log-amount transforms\n• Leakage-free pipelines",
         ACCENT_BLUE),
        ("2. Descriptive Analytics", 
         "• 10 statistical moments\n• Stratified Fraud vs Normal\n• Multi-panel boxplots\n• Pearson & Spearman correlation heatmaps",
         ACCENT_CYAN),
        ("3. Inferential Testing", 
         "• One-Way ANOVA F-tests\n• Eta-squared (η²) effect sizes\n• Levene's variance tests\n• MANOVA for FWER error rate control",
         ACCENT_AMBER),
        ("4. PCA Feature Extraction", 
         "• Standardization & Eigen-decomp\n• Scree plot elbow curves\n• 80%, 90%, 95% cutoffs\n• 2D/3D latent scatter plots",
         ACCENT_GREEN),
        ("5. Graph Construction", 
         "• k-NN latent similarity topology\n• Temporal sequence links\n• Bipartite account flows\n• High homophily (>95%) PyG bundles",
         ACCENT_RED)
    ]
    for i, (title, desc, col) in enumerate(stages):
        x = Inches(0.8 + i * 2.37)
        add_card(s4, x, Inches(1.75), Inches(2.25), Inches(4.9), title, col, top_stripe_color=col)
        tb, tf = add_textbox_strict(s4, x + Inches(0.12), Inches(2.35), Inches(2.0), Inches(4.1))
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY
        p.font.name = "Calibri"

    # ==========================================
    # SLIDE 5: Stage 1 — Descriptive Statistics
    # ==========================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5, 5, TOTAL_SLIDES)
    add_header(s5, "Stage 1: Exploratory Analytics", 
               "Basic and Descriptive Statistical Profiling",
               "Evaluating central tendency, dispersion, and tail asymmetry across feature dimensions",
               TINT_CYAN, ACCENT_CYAN)
    
    # Left Card
    add_card(s5, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.9), "10-Metric Statistical Suite", ACCENT_BLUE, top_stripe_color=ACCENT_BLUE)
    tb, tf = add_textbox_strict(s5, Inches(0.95), Inches(2.35), Inches(5.3), Inches(4.1))
    
    bullets = [
        ("Central Tendency:", "Mean, Median, Mode (revealing asymmetric median shifts in fraud vs legit)."),
        ("Dispersion Metrics:", "Standard Deviation (σ), Variance (σ²), Range (Max - Min), and Interquartile Range (IQR = Q3 - Q1)."),
        ("Shape & Tail Geometry:", "Skewness (γ1) identifying heavy right tails; Kurtosis (γ2) quantifying leptokurtic anomaly outliers."),
        ("Stratified Comparison:", "Computed globally and strictly stratified by fraud class (Fraud = 1 vs Normal = 0)."),
        ("Artifacts Generated:", "Exported structured CSV tables for overall and class-stratified distributions across all 4 datasets.")
    ]
    for i, (head, body) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {head} {body}\n"
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_BODY
        
    # Right Card
    add_card(s5, Inches(6.7), Inches(1.75), Inches(5.8), Inches(4.9), "Empirical Statistical Takeaways", ACCENT_AMBER, top_stripe_color=ACCENT_AMBER)
    tb_r, tf_r = add_textbox_strict(s5, Inches(6.85), Inches(2.35), Inches(5.5), Inches(4.1))
    
    r_bullets = [
        ("Extreme Leptokurtic Kurtosis:", "Transaction amounts in PaySim and Credit Card exhibit kurtosis > 50, showing that fraud cases reside in extreme tails."),
        ("Massive Median Shifts in Latent Features:", "In Credit Card Fraud, features V14, V12, and V10 show drastic negative median shifts for fraud cases (V14 median = -4.5 vs 0.0 in normal)."),
        ("Non-Normality of Features:", "Severe skewness and multi-modality confirm that simple Gaussian assumptions fail without robust scaling and non-linear transformations."),
        ("Balance Discrepancies in PaySim:", "Fraudulent transactions routinely drain 100% of originator balance, producing huge spikes in amount-to-balance ratios.")
    ]
    for i, (head, body) in enumerate(r_bullets):
        p = tf_r.paragraphs[0] if i == 0 else tf_r.add_paragraph()
        p.text = f"• {head}\n  {body}\n"
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 6: Feature Distributions (Boxplots)
    # ==========================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6, 6, TOTAL_SLIDES)
    add_header(s6, "Stage 1: Distributional Profiling", 
               "Stratified Feature Boxplots: Fraud vs. Normal",
               "Visualizing interquartile shifts and outlier densities for key discriminative components",
               TINT_BLUE, ACCENT_BLUE)
    
    # Image framed on left
    add_card(s6, Inches(0.8), Inches(1.75), Inches(7.4), Inches(4.9))
    img_path = os.path.join(FIG_DIR, "credit_card_fraud_detection_boxplots.png")
    if os.path.exists(img_path):
        s6.shapes.add_picture(img_path, Inches(0.9), Inches(1.85), width=Inches(7.2))
        
    # Card on right
    add_card(s6, Inches(8.4), Inches(1.75), Inches(4.1), Inches(4.9), "Boxplot Insights", ACCENT_BLUE, top_stripe_color=ACCENT_BLUE)
    tb, tf = add_textbox_strict(s6, Inches(8.55), Inches(2.35), Inches(3.8), Inches(4.1))
    
    box_notes = [
        "Pronounced Median Drop in V14 & V12:\nFraud transactions consistently exhibit negative values with narrow interquartile spreads.",
        "Positive Spread in V4 & V11:\nFraudulent cases shift into high positive percentiles for V4 and V11, demonstrating strong inverse correlation.",
        "Yellow Mean vs. White Median Markers:\nDivergence between mean and median illustrates the distorting effect of extreme outliers.",
        "Separability Foundation:\nThese boxplot separations provide initial empirical proof that linear and graph boundaries can isolate fraudulent activity."
    ]
    for i, note in enumerate(box_notes):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {note}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 7: Correlation Matrix Analysis
    # ==========================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7, 7, TOTAL_SLIDES)
    add_header(s7, "Stage 1: Collinearity & Interdependence", 
               "Feature Correlation Heatmaps & Target Associations",
               "Analyzing Pearson correlation coefficients to detect collinearity and direct fraud predictors",
               TINT_AMBER, ACCENT_AMBER)
    
    # Image framed on left
    add_card(s7, Inches(0.8), Inches(1.75), Inches(7.4), Inches(4.9))
    img_path = os.path.join(FIG_DIR, "credit_card_fraud_detection_correlation_matrix.png")
    if os.path.exists(img_path):
        s7.shapes.add_picture(img_path, Inches(1.0), Inches(1.85), width=Inches(7.0))
        
    # Card on right
    add_card(s7, Inches(8.4), Inches(1.75), Inches(4.1), Inches(4.9), "Correlation Takeaways", ACCENT_AMBER, top_stripe_color=ACCENT_AMBER)
    tb, tf = add_textbox_strict(s7, Inches(8.55), Inches(2.35), Inches(3.8), Inches(4.1))
    
    corr_notes = [
        "Orthogonality of Principal Components:\nFeatures V1 through V28 exhibit near-zero pairwise correlation, preserving independence in the latent subspace.",
        "Top Negative Fraud Correlates:\n`V14` (-0.30), `V12` (-0.26), and `V10` (-0.22) exhibit the strongest negative linear correlation with fraud target `Class`.",
        "Top Positive Fraud Correlates:\n`V4` (+0.13) and `V11` (+0.15) correlate positively with fraud transactions.",
        "Amount-Time Independence:\nScaled transaction amount and temporal index show low direct correlation with Class, confirming that fraud is behavioral rather than purely amount-driven."
    ]
    for i, note in enumerate(corr_notes):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {note}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 8: Stage 2 — Inferential Statistics: ANOVA
    # ==========================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8, 8, TOTAL_SLIDES)
    add_header(s8, "Stage 2: Parametric Testing", 
               "One-Way ANOVA & Effect Size (Eta-Squared) Ranking",
               "Evaluating statistical significance of group separation across continuous feature dimensions",
               TINT_GREEN, ACCENT_GREEN)
    
    # Image framed on left
    add_card(s8, Inches(0.8), Inches(1.75), Inches(7.4), Inches(4.9))
    img_path = os.path.join(FIG_DIR, "credit_card_fraud_detection_anova_effect_sizes.png")
    if os.path.exists(img_path):
        s8.shapes.add_picture(img_path, Inches(0.9), Inches(1.85), width=Inches(7.2))
        
    # Card on right
    add_card(s8, Inches(8.4), Inches(1.75), Inches(4.1), Inches(4.9), "ANOVA Methodology & Results", ACCENT_GREEN, top_stripe_color=ACCENT_GREEN)
    tb, tf = add_textbox_strict(s8, Inches(8.55), Inches(2.35), Inches(3.8), Inches(4.1))
    
    anova_notes = [
        "Hypothesis Formulation:\nH0: μ(Fraud) = μ(Normal) vs H1: μ(Fraud) ≠ μ(Normal).",
        "Extreme Significance (p < 0.0001):\nAll top features rejected H0 with extreme statistical confidence due to substantial sample size.",
        "Effect Size Measurement (η²):\nEvaluates practical variance explained: η² = SSB / SST. V14 (η² = 0.0927) and V12 (η² = 0.0673) demonstrate medium-to-large effect sizes.",
        "Levene's Variance Test:\nConfirmed heteroscedasticity across classes, reinforcing the need for non-linear graph boundary classifiers."
    ]
    for i, note in enumerate(anova_notes):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {note}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 9: MANOVA & Error Rate Control
    # ==========================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9, 9, TOTAL_SLIDES)
    add_header(s9, "Stage 2: Multivariate Hypothesis Testing", 
               "MANOVA: Controlling Family-Wise Error Rate (FWER)",
               "Testing joint feature centroid differences across the multivariate covariance matrix",
               TINT_AMBER, ACCENT_AMBER)
    
    # Left Card
    add_card(s9, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.9), "Why MANOVA is Mathematically Necessary", ACCENT_BLUE, top_stripe_color=ACCENT_BLUE)
    tb, tf = add_textbox_strict(s9, Inches(0.95), Inches(2.35), Inches(5.3), Inches(4.1))
    
    manova_theory = [
        ("The FWER Problem:", "Running 20 separate univariate ANOVAs at α = 0.05 inflates the Family-Wise Error Rate to 1 - (0.95)^20 ≈ 64.15%! This produces unacceptable false positive rates."),
        ("Joint Centroid Testing:", "MANOVA tests H0: μ_fraud = μ_normal simultaneously across the entire p-dimensional feature vector."),
        ("Covariance Matrix Modeling:", "Unlike separate ANOVAs, MANOVA accounts for the complete covariance matrix (Σ), detecting subtle multivariate separations along linear combinations."),
        ("Canonical Test Statistics:", "Computes Wilks' Lambda (Λ), Pillai's Trace (V), Hotelling-Lawley (T), and Roy's Greatest Root (θ) with Rao's approximate F-statistic.")
    ]
    for i, (head, body) in enumerate(manova_theory):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {head} {body}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # Right Card
    add_card(s9, Inches(6.7), Inches(1.75), Inches(5.8), Inches(4.9), "Empirical MANOVA Results Across Benchmarks", ACCENT_AMBER, top_stripe_color=ACCENT_AMBER)
    tb_r, tf_r = add_textbox_strict(s9, Inches(6.85), Inches(2.35), Inches(5.5), Inches(4.1))
    
    manova_results = [
        ("Credit Card Fraud Detection:", "Wilks' Λ = 0.4199 | Approx F = 1,725.31 | P-Value = 0.0\nStrongest multivariate discrimination; low Λ indicates deep separation."),
        ("PaySim Mobile Money:", "Wilks' Λ = 0.6944 | Approx F = 824.72 | P-Value = 0.0\nSubstantial multivariate difference driven by balance & amount disparities."),
        ("Elliptic Bitcoin Network:", "Wilks' Λ = 0.9560 | Approx F = 57.51 | P-Value = 1.01e-136\nSignificant separation across native graph degree and local features."),
        ("Statistical Verdict:", "All datasets reject H0 (p < 0.0001). Confirms that fraud transactions form a statistically distinct multivariate population.")
    ]
    for i, (head, body) in enumerate(manova_results):
        p = tf_r.paragraphs[0] if i == 0 else tf_r.add_paragraph()
        p.text = f"{head}\n{body}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 10: Stage 3 — PCA Implementation & Scree Plot
    # ==========================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10, 10, TOTAL_SLIDES)
    add_header(s10, "Stage 3: Dimensionality Reduction", 
               "PCA Feature Extraction: Scree Plots & Variance Thresholds",
               "Transforming correlated continuous features into orthogonal principal variance axes",
               TINT_GREEN, ACCENT_GREEN)
    
    # Image framed on left
    add_card(s10, Inches(0.8), Inches(1.75), Inches(7.4), Inches(4.9))
    img_path = os.path.join(FIG_DIR, "paysim_mobile_money_pca_scree_plot.png")
    if os.path.exists(img_path):
        s10.shapes.add_picture(img_path, Inches(0.9), Inches(1.85), width=Inches(7.2))
        
    # Card on right
    add_card(s10, Inches(8.4), Inches(1.75), Inches(4.1), Inches(4.9), "PCA Variance Profile", ACCENT_GREEN, top_stripe_color=ACCENT_GREEN)
    tb, tf = add_textbox_strict(s10, Inches(8.55), Inches(2.35), Inches(3.8), Inches(4.1))
    
    pca_notes = [
        "Eigenvalue Elbow Cutoff:\nSteep drop after PC2 and PC3, with incremental components contributing minimal residual variance.",
        "Variance Retention Milestones:\n• 80% Variance: captured by 4 components.\n• 90% Variance: captured by 5 components.\n• 95% Variance: captured by 7 components.",
        "Dimensionality Compression:\nCompresses raw 12-dimensional PaySim space down to 7 orthogonal PCs with 98.23% cumulative variance preserved.",
        "Noise Elimination:\nFilters out uncorrelated transaction noise, providing clean input representations for graph construction."
    ]
    for i, note in enumerate(pca_notes):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {note}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 11: PCA Latent Projections & Loadings
    # ==========================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11, 11, TOTAL_SLIDES)
    add_header(s11, "Stage 3: Latent Space Geometry", 
               "2D & 3D PCA Projections & Component Biplots",
               "Inspecting spatial segregation of fraud cases and feature contributions to principal axes",
               TINT_CYAN, ACCENT_CYAN)
    
    # Image framed on left
    add_card(s11, Inches(0.8), Inches(1.75), Inches(7.4), Inches(4.9))
    img_path = os.path.join(FIG_DIR, "credit_card_fraud_detection_pca_projection_2d_3d.png")
    if os.path.exists(img_path):
        s11.shapes.add_picture(img_path, Inches(0.9), Inches(1.85), width=Inches(7.2))
        
    # Card on right
    add_card(s11, Inches(8.4), Inches(1.75), Inches(4.1), Inches(4.9), "Latent Geometry Insights", ACCENT_CYAN, top_stripe_color=ACCENT_CYAN)
    tb, tf = add_textbox_strict(s11, Inches(8.55), Inches(2.35), Inches(3.8), Inches(4.1))
    
    proj_notes = [
        "Spatial Anomaly Clustering:\nFraud transactions (red) segregate along outer trajectories away from the high-density normal cluster (blue).",
        "PC1 vs PC2 Separation:\nPC1 and PC2 span significant variance, providing a clear linear boundary hyperplane.",
        "3D Manifold Separation:\nAdding PC3 reveals distinct depth separation, preventing overlap that occurs in 2D projections.",
        "Component Loadings Attribution:\nHeatmaps confirm that Amount and V14 heavily drive PC1 and PC2, validating their role as primary fraud indicators."
    ]
    for i, note in enumerate(proj_notes):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {note}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 12: Principal Component Loadings
    # ==========================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12, 12, TOTAL_SLIDES)
    add_header(s12, "Stage 3: Feature Attribution", 
               "Principal Component Loadings & Feature Contributions",
               "Decomposing principal eigenvectors to quantify which original attributes govern each orthogonal axis",
               TINT_PURPLE, ACCENT_PURPLE)
    
    add_card(s12, Inches(0.8), Inches(1.75), Inches(7.4), Inches(4.9))
    loadings_path = os.path.join(FIG_DIR, "credit_card_fraud_detection_pca_loadings.png")
    if os.path.exists(loadings_path):
        s12.shapes.add_picture(loadings_path, Inches(0.9), Inches(1.85), width=Inches(7.2))

    add_card(s12, Inches(8.4), Inches(1.75), Inches(4.1), Inches(4.9), "Loadings Interpretation", ACCENT_PURPLE, top_stripe_color=ACCENT_PURPLE)
    tb, tf = add_textbox_strict(s12, Inches(8.55), Inches(2.35), Inches(3.8), Inches(4.1))
    
    load_notes = [
        "Eigenvector Deconstruction:\nEigenvector loadings reveal the directional contribution of each raw attribute onto PC1, PC2, and PC3.",
        "Primary Driving Variables:\nIn Credit Card transactions, V14, V12, V10, and Amount heavily weight PC1 and PC2, confirming ANOVA findings.",
        "Orthogonal Decoupling:\nEliminates multicollinearity and covariance redundancy across continuous features.",
        "Noise Filtering:\nHigh-variance axes filter out Gaussian transaction jitter while preserving discriminative anomalies."
    ]
    for i, note in enumerate(load_notes):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {note}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 13: Preprocessing QA & Integrity
    # ==========================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_background(s13, 13, TOTAL_SLIDES)
    add_header(s13, "Data Quality & Integrity Assurance", 
               "Pre-processing Validation Across All 4 Datasets",
               "100% test pass rate ensuring zero future leakage, strict split disjointness, and clean distributions",
               TINT_GREEN, ACCENT_GREEN)
    
    qa_cards = [
        ("Credit Card Fraud", "283,726 Clean Rows • 0 Nulls", 
         "• Chronological 70/15/15 train/val/test splits.\n• Robust interquartile scaling on Amount and Time.\n• 473 total verified fraud transactions preserved.",
         ACCENT_BLUE),
        ("PaySim Mobile Money", "6,362,620 Rows • 0 Nulls", 
         "• High-risk sub-cohort isolation (TRANSFER & CASH_OUT).\n• Balance drain and error features engineered.\n• Zero train-to-test data leakage verified.",
         ACCENT_GREEN),
        ("Elliptic Bitcoin", "203,769 Nodes • 0 Nulls", 
         "• 49 discrete temporal timesteps partitioned.\n• 4,545 confirmed illicit and 42,019 licit transactions.\n• Graph degree metrics normalized and log-scaled.",
         ACCENT_AMBER),
        ("DGraph-Fin Dynamic", "15,509 Valid Nodes • 0 Nulls", 
         "• Continuous 793-day temporal span tracked.\n• Registration decay weights and rolling averages computed.\n• Split disjointness confirmed across all intervals.",
         ACCENT_PURPLE)
    ]
    for i, (title, sub, desc, col) in enumerate(qa_cards):
        row = i // 2
        col_idx = i % 2
        x = Inches(0.8 + col_idx * 5.95)
        y = Inches(1.75 + row * 2.65)
        add_card(s13, x, y, Inches(5.75), Inches(2.45), title, col, top_stripe_color=col)
        
        tb, tf = add_textbox_strict(s13, x + Inches(0.2), y + Inches(0.55), Inches(5.35), Inches(1.75))
        p1 = tf.paragraphs[0]
        p1.text = sub
        p1.font.size = Pt(10.5)
        p1.font.bold = True
        p1.font.color.rgb = col
        
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.size = Pt(11)
        p2.font.color.rgb = TEXT_BODY

    # ==========================================
    # SLIDE 14: Milestone Deliverables & Summary
    # ==========================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_background(s14, 14, TOTAL_SLIDES)
    add_header(s14, "Milestone Summary & Deliverables", 
               "Completed Pre-processing & Statistical Analysis Deliverables",
               "All empirical data processing and parametric analysis ready for academic and technical review",
               TINT_BLUE, ACCENT_BLUE)
    
    # Left Card
    add_card(s14, Inches(0.8), Inches(1.75), Inches(5.6), Inches(4.9), "Completed Artifacts", ACCENT_GREEN, top_stripe_color=ACCENT_GREEN)
    tb, tf = add_textbox_strict(s14, Inches(0.95), Inches(2.35), Inches(5.3), Inches(4.1))
    
    done = [
        ("Multi-Dataset Preprocessing:", "Clean train, validation, and test parquets and CSVs in `processed_datasets/`."),
        ("10-Metric Descriptive Suite:", "Overall and class-stratified summary tables in `analysis/reports/`."),
        ("High-Resolution Visualizations:", "Multi-panel boxplots, correlation heatmaps, scree plots in `analysis/figures/`."),
        ("Inferential Hypothesis Rigor:", "One-Way ANOVA (η² effect sizes) and MANOVA (Wilks' Λ) proving group separation."),
        ("PCA Dimensionality Reduction:", "Scree plots, 2D/3D projections, and component loadings matrices."),
        ("Interactive Jupyter Notebook:", "`ITP_Statistical_Analysis_and_PCA.ipynb` self-contained and reproducible.")
    ]
    for i, (head, body) in enumerate(done):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"✓ {head} {body}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # Right Card
    add_card(s14, Inches(6.7), Inches(1.75), Inches(5.8), Inches(4.9), "Review & Documentation Roadmap", ACCENT_BLUE, top_stripe_color=ACCENT_BLUE)
    tb_r, tf_r = add_textbox_strict(s14, Inches(6.85), Inches(2.35), Inches(5.5), Inches(4.1))
    
    roadmap = [
        ("Comprehensive QA Validation:", "Run `python preprocessing/validate_preprocessed_data.py` to confirm 100% pass on all 4 datasets."),
        ("Master Analytical Runner:", "Run `python analysis/run_all_analysis.py` to regenerate all statistical reports and figures in ~70s."),
        ("Interactive Demonstration:", "Open and execute `ITP_Statistical_Analysis_and_PCA.ipynb` for step-by-step walkthrough."),
        ("Synthesized Written Report:", "Review `analysis/reports/master_statistical_report.md` for complete academic and statistical findings."),
        ("Milestone Readiness:", "All deliverables packaged cleanly and fully aligned with Phase-I review expectations.")
    ]
    for i, (head, body) in enumerate(roadmap):
        p = tf_r.paragraphs[0] if i == 0 else tf_r.add_paragraph()
        p.text = f"→ {head} {body}\n"
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY

    # Save presentation
    saved_path = output_path
    try:
        prs.save(output_path)
        print(f"\nLight-theme presentation successfully created at: {output_path}")
    except PermissionError:
        saved_path = os.path.join(BASE_DIR, "Financial_Fraud_Detection_PreProcessing_and_Stats_alt.pptx")
        prs.save(saved_path)
        print(f"\n[Notice] File is open in PowerPoint. Saved to: {saved_path}")
            
    print(f"Active Presentation File: {saved_path}")
    print(f"Total Slides: {len(prs.slides)}")
    print("=" * 75)

if __name__ == "__main__":
    build_presentation()
