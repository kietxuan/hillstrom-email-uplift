"""Build an editable Canva import, an offline reveal deck, and a vector PDF.

All quantitative exhibits use saved CSV values. Teaching examples are labeled.
The HTML and PDF share the same positioned text, shapes, and chart marks.
Run with the project Python. PDF export needs reportlab (optional dependency).
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from presentation.explainers import (NAVY, TEAL, PURPLE, GRAY, PALE, ORANGE,
                                    ARM_NAMES, teaching_cases, teaching_qini)
from src.project import read_results

OUT = ROOT / "presentation"
SOURCE_CODE_URL = "https://github.com/kietxuan/hillstrom-email-uplift"
WHITE, BORDER = "#FFFFFF", "#D5DEE7"
TITLES = [
    "Who benefits from an email?", "One customer, one observed outcome",
    "RQ1: Emails increase average visits", "Uplift: the extra effect of an email",
    "Preprocessing: prepare the model inputs", "Random Forest: combine many decision trees",
    "T-Learner: learn separately, then compare", "Why use separate learning and checking data?",
    "From uplift scores to customer groups", "RQ2: Do higher scores identify larger effects?",
    "Qini: does the ranking find extra visits early?", "RQ3: Where do predictions match observations?",
    "What the experiment and model teach us",
    "Qini: full campaign comparisons", "Model settings and uncertainty",
    "A real customer through the saved model", "Qini: the arithmetic behind one point",
]
SECONDS = [20, 50, 55, 50, 65, 60, 95, 130, 45, 60, 55, 65, 60, 55, 5]
MAIN_SLIDES = 15
SECTION_NOTES = {
    "problem": "Trước khi đi vào dữ liệu, vấn đề của bài là gì? Khách hàng có thể tự truy cập website dù không nhận email. Vì vậy, ta muốn biết email tạo thêm bao nhiêu khả năng truy cập so với không gửi, và có nhóm nào hưởng lợi nhiều hơn không. Phần tăng thêm đó gọi là uplift. RQ là viết tắt của Research Question, nghĩa là câu hỏi nghiên cứu.\n\nEm đi theo ba câu hỏi liên kết: RQ1 kiểm tra tác động trung bình của email. RQ2 áp dụng T-Learner để tạo điểm uplift và kiểm tra nhóm điểm cao có tác động quan sát lớn hơn không. RQ3 đối chiếu dự đoán và quan sát trong các nhóm lịch sử mua để thấy chỗ mô hình khớp hoặc không khớp. Bài làm tập trung vào ước lượng và kiểm chứng bằng trực quan hóa.",
    "conclusion": "Em tổng kết theo ba câu hỏi. RQ1 cho thấy cả hai email tăng lượt truy cập trung bình so với không gửi. RQ2 cho thấy mức hữu ích của điểm uplift khác theo chiến dịch; chưa có lợi thế nhất quán trước cả xếp hạng ngẫu nhiên và quy tắc lịch sử. RQ3 cho thấy dự đoán và tác động quan sát chỉ khớp một phần, có nhóm bị đảo thứ tự.\n\nBa giới hạn cần giữ lại: dữ liệu chỉ đến từ một thí nghiệm năm 2008, theo dõi truy cập hai tuần; ta không có nhãn tác động thật của từng người; và chưa đánh giá chi phí, lợi nhuận hay chính sách gửi tối ưu. Vì vậy, mô hình giúp đưa ra giả thuyết về mức hưởng lợi và cần được kiểm chứng. Các điểm dự đoán chưa đủ để khẳng định biết tác động thật của mỗi khách hàng. RF học xác suất, T-Learner lấy chênh lệch, còn biểu đồ giúp đối chiếu với bằng chứng.",
    "thanks": "Em cảm ơn thầy/cô đã lắng nghe. Em xin trả lời các câu hỏi.",
}


def notes(slides):
    path = ROOT / "study/LOI_THUYET_TRINH_15_PHUT.md"
    if not path.exists():
        saved = json.loads((OUT / "slide_manifest.json").read_text(encoding="utf-8"))
        result = {s["number"]: s["notes"] for s in saved["slides"]}
    else:
        source = path.read_text(encoding="utf-8")
        result = {int(m[1]): m[2].strip() for m in re.finditer(
            r"<!-- slide:(\d+) -->\s*(.*?)\s*<!-- /slide -->", source, re.S)}
    if sorted(result) == list(range(1, 18)):
        # Migrate older 17-page notes once, preserving existing explanations.
        result = {s.n: SECTION_NOTES[s.section] if s.section else
                  SECTION_NOTES["thanks"] if s.original_number == 13 else result[s.original_number]
                  for s in slides}
    if sorted(result) != list(range(1, 20)):
        raise ValueError("Expected Vietnamese notes for all 19 slides, including appendices.")
    return result


class Slide:
    def __init__(self, number, subtitle="", source="Hillstrom (2008). Saved project results.", title=None, section=None):
        self.n, self.items = number, []
        self.original_number, self.section = (None if section else number), section
        self.title, self.source = title or TITLES[number-1], source
        self.rect(0, 0, 1920, 1080, WHITE)
        self.text(80, 47, "HILLSTROM EMAIL UPLIFT" if number > 1 else "DATA VISUALIZATION / FINAL PROJECT", 22, GRAY)
        self.text(80, 105, self.title, 60, NAVY, bold=True)
        if subtitle:
            self.text(80, 190, subtitle, 30, GRAY)
        self.text(80, 1025, source, 18, GRAY, width=1630)
        self.text(1770, 1025, f"{number:02d}" + (" / 13" if number <= 13 else " / Q&A"), 21, GRAY)

    def text(self, x, y, text, size=32, color=NAVY, width=None, bold=False, step=0, align="left", link=None):
        self.items.append(dict(kind="text", x=x, y=y, text=str(text), size=size, color=color,
                               width=width, bold=bold, step=step, align=align, link=link))

    def rect(self, x, y, w, h, color=PALE, step=0, stroke=None):
        self.items.append(dict(kind="rect", x=x, y=y, w=w, h=h, color=color, stroke=stroke, step=step))

    def line(self, x1, y1, x2, y2, color=BORDER, lw=2, dash=False, step=0):
        self.items.append(dict(kind="line", x=x1, y=y1, x2=x2, y2=y2, color=color, lw=lw, dash=dash, step=step))

    def dot(self, x, y, color, radius=9, shape="circle", hollow=False, step=0):
        self.items.append(dict(kind="dot", x=x-radius, y=y-radius, w=2*radius, h=2*radius,
                              color=color, shape=shape, hollow=hollow, step=step))

    def arrow(self, x1, y1, x2, y2, color=GRAY, step=0):
        self.line(x1, y1, x2, y2, color, 3, step=step)
        angle = math.atan2(y2-y1, x2-x1)
        for d in [-.5, .5]:
            self.line(x2, y2, x2-16*math.cos(angle+d), y2-16*math.sin(angle+d), color, 3, step=step)

    def box(self, x, y, w, h, title, detail="", color=NAVY, step=0):
        self.rect(x, y, w, h, PALE, step)
        self.rect(x, y, 7, h, color, step)
        self.text(x+25, y+20, title, 34, color, width=w-45, bold=True, step=step)
        if detail:
            self.text(x+25, y+78, detail, 27, NAVY, width=w-45, step=step)

    def takeaway(self, text, step=0):
        self.rect(80, 915, 1760, 70, PALE, step)
        self.text(105, 931, text, 30, NAVY, width=1710, step=step)


def axes(s, x, y, w, h, xmin, xmax, ymin, ymax, xticks, yticks, xlabel, ylabel):
    # y is the top of the plotting rectangle. Return data-to-page coordinates.
    px = lambda v: x+(v-xmin)/(xmax-xmin)*w
    py = lambda v: y+h-(v-ymin)/(ymax-ymin)*h
    for v in yticks:
        s.line(x, py(v), x+w, py(v), BORDER, 1)
        s.text(x-80, py(v)-16, f"{v:g}", 25, GRAY, width=65, align="right")
    for v, label in xticks:
        s.text(px(v)-80, y+h+20, label, 26, NAVY, width=160, align="center")
    s.line(x, y+h, x+w, y+h, GRAY, 2)
    s.text(x, y+h+70, xlabel, 25, GRAY, width=w, align="center")
    s.text(x, y-58, ylabel, 25, GRAY)
    return px, py


def effect_panel(s, d, x, title, group_col, groups, color):
    """Ordered score groups: connected observations and dashed predictions."""
    s.text(x, 280, title, 34, NAVY, bold=True)
    px, py = axes(s, x+80, 390, 630, 365, -.25, len(groups)-.75, -1.5, 12.5,
                  list(enumerate(groups)), [0, 4, 8, 12], "", "Extra visit probability (percentage points)")
    s.line(x+80, py(0), x+710, py(0), GRAY, 2, dash=True)
    part=d.set_index(group_col).loc[groups]
    for i in range(len(groups)-1):
        a,b=part.iloc[i],part.iloc[i+1]
        s.line(px(i),py(a.observed_uplift*100),px(i+1),py(b.observed_uplift*100),color,4)
        s.line(px(i),py(a.mean_predicted_uplift*100),px(i+1),py(b.mean_predicted_uplift*100),NAVY,3,dash=True)
    for i, g in enumerate(groups):
        r = d[d[group_col].eq(g)].iloc[0]
        ox, predx = px(i), px(i)
        s.line(ox, py(r.ci_low*100), ox, py(r.ci_high*100), color, 3)
        for v in [r.ci_low, r.ci_high]: s.line(ox-9, py(v*100), ox+9, py(v*100), color, 2)
        s.dot(ox, py(r.observed_uplift*100), color, 10)
        s.dot(predx, py(r.mean_predicted_uplift*100), NAVY, 11, "diamond", True)
        s.text(px(i)-75, 815, f"{r.observed_uplift*100:.2f} pp", 25, NAVY, width=150, align="center")


def history_panel(s, d, x, title, color):
    """Unordered purchase-history categories: horizontal intervals, no lines."""
    s.text(x, 335, title, 34, NAVY, bold=True)
    left, right=x+220,x+790
    px=lambda v:left+(v+2)/20*(right-left)
    for v in [0,5,10,15]:
        s.line(px(v),405,px(v),785,BORDER,1)
        s.text(px(v)-40,815,str(v),25,GRAY,width=80,align="center")
    s.line(px(0),405,px(0),785,GRAY,2,dash=True)
    s.line(left,800,right,800,GRAY,2)
    for i,group in enumerate(["Men only","Women only","Both"]):
        row=d[d.purchase_group.eq(group)].iloc[0]
        y=445+i*145
        s.text(x,y-18,group,30,NAVY,width=200)
        lo,hi=px(row.ci_low*100),px(row.ci_high*100)
        s.line(lo,y,hi,y,color,3)
        for cap in [lo,hi]:s.line(cap,y-9,cap,y+9,color,3)
        s.dot(px(row.observed_uplift*100),y,color,10)
        s.dot(px(row.mean_predicted_uplift*100),y+30,NAVY,11,"diamond",True)
    s.text(left,862,"Extra visit probability (percentage points)",25,GRAY,width=right-left,align="center")


def qini_panel(s, curves, campaign, x, y, w=670, h=350, show_band=False):
    data = curves[curves.campaign.eq(campaign)]
    is_men = campaign == "Mens E-Mail"
    ymax = 400 if is_men else 300
    px, py = axes(s, x, y, w, h, 0, 100, 0, ymax,
                  [(v, f"{v}%") for v in [0, 50, 100]], list(range(0, ymax+1, 100)),
                  "Selected pair sample", "Adjusted incremental visits")
    for method, color in [("Random targeting", GRAY), ("History rule", ORANGE), ("T-Learner", TEAL)]:
        d = data[data.method.eq(method)].sort_values("fraction_of_pair_sample")
        if method == "Random targeting":
            d=d.iloc[[0,-1]]
        xy = [(px(r.fraction_of_pair_sample*100), py(r.adjusted_incremental_visits)) for r in d.itertuples()]
        for a, b in zip(xy, xy[1:]):
            s.line(*a, *b, color, 4 if method != "Random targeting" else 2, method == "Random targeting")
        if show_band and method == "T-Learner":
            # Draw sparse pointwise interval whiskers to preserve editable marks.
            for r in d.iloc[::10].itertuples():
                s.line(px(r.fraction_of_pair_sample*100), py(r.pointwise_ci_low),
                       px(r.fraction_of_pair_sample*100), py(r.pointwise_ci_high), "#A9CAD8", 2)


def make_slides():
    tables, _, _ = read_results(ROOT)
    slides = []
    s = Slide(1, source="Data: Hillstrom (2008). Technique: Künzel et al. (2019), Breiman (2001).")
    # Preserve the restrained academic cover of the existing design.
    s.text(80, 315, "Visual evaluation of a Random Forest T-Learner", 48, TEAL, width=1600)
    s.text(80, 470, "Estimating the extra visits an email may create", 39, NAVY)
    s.text(80, 710, "Nguyễn Xuân Kiệt", 37, NAVY, bold=True)
    s.text(80, 775, "Student ID 11247306    Class AI66A", 29, GRAY)
    s.text(80, 830, "National Economics University", 29, GRAY)
    slides.append(s)

    s = Slide(2, "Random assignment separates email effects from existing customer interest.")
    for i, (name, count, color) in enumerate(zip(ARM_NAMES, [21306, 21307, 21387], [GRAY, TEAL, PURPLE])):
        s.box(80+i*600, 285, 560, 155, name, f"{count:,} customers", color)
    s.text(80, 490, "64,000 customers with purchases in the previous 12 months", 32)
    s.text(80, 545, "Outcome: website visit within two weeks (0 or 1)", 32)
    s.text(80, 650, "One illustrative customer", 30, bold=True, step=1)
    for i, (name, detail, color) in enumerate(zip(ARM_NAMES, ["Unobserved", "Observed: visit = 1", "Unobserved"], [GRAY, TEAL, PURPLE])):
        s.box(80+i*600, 710, 560, 145, name, detail, color, step=1)
    s.takeaway("Campaign names describe merchandise. They do not identify recipient gender.")
    slides.append(s)

    s = Slide(3, "RQ1: How do visit outcomes differ across the three randomized groups?",
              "Hillstrom (2008). Full sample. Effects: pointwise Newcombe-Wilson 95% confidence intervals.")
    visit = tables["campaign_summary"].query("outcome == 'visit'").set_index("arm")
    eff = tables["average_effects"].query("outcome == 'visit'").set_index("campaign")
    for i, (arm, name, color) in enumerate(zip(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], ARM_NAMES, [GRAY, TEAL, PURPLE])):
        y = 330+170*i; r = visit.loc[arm]
        s.text(80, y, name, 32)
        s.rect(440, y, r["mean"]*100/20*780, 60, color)
        s.text(1250, y+4, f"{r['mean']*100:.2f}%", 39, color, bold=True)
        if i:
            e = eff.loc[arm]
            s.text(1440, y+4, f"+{e.effect*100:.2f} pp", 39, color, bold=True, step=1)
            s.text(1440, y+64, f"95% CI [{e.ci_low*100:.2f}, {e.ci_high*100:.2f}]", 25, GRAY, step=1)
    for value in [0, 5, 10, 15, 20]:
        s.text(440+value/20*780-35, 815, str(value), 25, GRAY, width=70, align="center")
    s.text(440, 865, "Visit rate (%)", 25, GRAY)
    s.takeaway("Positive average effects lead to RQ2: which customer groups benefit more?", 1)
    slides.append(s)

    s = Slide(4, "Uplift = visit probability with email - visit probability without email",
              "Illustrative probabilities. pp = percentage points. No sending-cost optimization is estimated.")
    headers = [(80, "Customer"), (420, "No Email"), (800, "Men's Email"), (1260, "Extra probability")]
    for x, t in headers: s.text(x, 310, t, 31, GRAY)
    for i, row in teaching_cases().iterrows():
        y = 420+190*i
        s.text(80, y, row.customer, 60, NAVY, bold=True)
        s.text(420, y, f"{row.p_control:.0%}", 60, GRAY, step=1)
        s.text(800, y, f"{row.p_mens:.0%}", 60, TEAL)
        s.text(1260, y, f"+{row.uplift_mens*100:.0f} pp", 60, TEAL, bold=True, step=2)
    s.text(80, 815, "A is more likely to visit. B has the larger estimated increase.", 35, NAVY, step=2)
    s.takeaway("Purpose: prioritize customers whose behavior is expected to change more because of email.", 2)
    slides.append(s)

    s = Slide(5, "Preprocessing converts customer information into numeric features the models can use")
    s.box(80, 300, 560, 490, "Customer B", "Illustrative input\n\nrecency = 3 months\nhistory = $180\nmens = 0, womens = 1\nnewbie = 0\nchannel = Web\narea = Urban", TEAL)
    s.arrow(670, 540, 760, 540, step=1)
    s.text(810, 300, "Five numeric / binary features", 34, bold=True, step=1)
    s.text(810, 365, "Pass through unchanged", 32, step=1)
    s.text(810, 450, "One-hot encoding: a 0/1 column per category", 32, bold=True, step=1)
    s.text(810, 510, "Web becomes: Web = 1, Phone = 0, Multichannel = 0", 29, width=980, step=1)
    s.text(810, 600, "7 original features become 11 model inputs", 35, TEAL, bold=True, step=1)
    s.text(810, 720, "Keep visit, conversion and spend out of X", 32, step=2)
    s.text(810, 780, "No missing values need filling", 29, GRAY, step=2)
    s.takeaway("Use information available before the email, so the model cannot see future outcomes.", 2)
    slides.append(s)

    s = Slide(6, "Random Forest (RF) averages decision-tree predictions to estimate visit probability",
              "Illustrative tree, leaf counts and probabilities. The project uses 300 trees per arm.")
    s.box(80, 300, 570, 120, "Customer B", "recency = 3 months", TEAL)
    s.arrow(360, 435, 360, 485, step=1)
    s.box(80, 500, 570, 120, "recency <= 6 months?", "Yes: follow this branch", TEAL, step=1)
    s.arrow(360, 635, 360, 685, step=1)
    s.box(80, 700, 570, 140, "Leaf probability", "30 visits / 100 rows = 30%", TEAL, step=1)
    s.text(810, 300, "Many trees give one probability", 38, bold=True, step=2)
    for i, p in enumerate([28, 30, 32]):
        s.box(810+i*340, 415, 300, 170, f"Tree {i+1}", f"{p}%", TEAL, step=2)
    s.text(810, 655, "(28% + 30% + 32%) / 3 = 30%", 42, TEAL, bold=True, step=3)
    s.text(810, 745, "Why many trees? Their average reduces dependence\non a single tree's particular splits", 30, width=980, step=3)
    s.takeaway("Purpose: learn how customer features relate to visit probability within one email condition.", 3)
    slides.append(s)

    s = Slide(7, "A T-Learner estimates effects by learning a separate outcome model for each condition",
              "Künzel et al. (2019), Breiman (2001). Customer B probabilities are illustrative.")
    s.text(80, 275, "TRAINING: each RF learns from its own group", 33, bold=True)
    for i, (name, color) in enumerate(zip(ARM_NAMES, [GRAY, TEAL, PURPLE])):
        s.box(80+600*i, 345, 560, 130, name+" data", "Customer features + observed visits", color)
    s.text(80, 540, "PREDICTION: the same Customer B enters all three fitted RFs", 33, bold=True, step=1)
    for i, (name, p, color) in enumerate(zip(ARM_NAMES, [10, 30, 18], [GRAY, TEAL, PURPLE])):
        s.box(80+600*i, 610, 560, 135, name+" RF", f"Predicted visit probability: {p}%", color, step=1)
    s.text(80, 800, "Men's uplift: 30% - 10% = 20 pp", 39, TEAL, bold=True, step=2)
    s.text(1030, 800, "Women's: 18% - 10% = 8 pp", 39, PURPLE, bold=True, step=2)
    s.takeaway("Purpose: estimate each email's extra effect and use those estimates to rank customers.", 2)
    slides.append(s)

    s = Slide(8, "Data splitting separates learning from the final check on customers the model has not learned from")
    for x, w, label, count, color in [(80, 1056, "TRAIN 60%", "38,400", TEAL),
                                      (1136, 352, "VALIDATION 20%", "12,800", PURPLE),
                                      (1488, 352, "TEST 20%", "12,800", GRAY)]:
        s.rect(x, 335, w, 160, color)
        s.text(x+25, 360, label, 29, WHITE)
        s.text(x+25, 420, count, 43, WHITE, bold=True)
    s.text(80, 575, "Train: learn patterns from customer features and visits", 34)
    s.text(80, 650, "Validation: choose model settings before the final check", 34, step=1)
    s.text(80, 725, "Test: evaluate the model on data kept out of learning and selection", 34, step=2)
    s.takeaway("After choosing settings, refit on train + validation (80%). Keep test for the final evaluation.", 2)
    slides.append(s)

    s = Slide(9, "Ranking orders customers by predicted extra benefit, then groups them for checking",
              "Illustrative scores and customers. Each campaign has a separate ranking. Ties stay together.")
    ids = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]
    vals = [.01, .02, .03, .05, .06, .07, .10, .13, .16]
    for i, (cid, val) in enumerate(zip(ids, vals)):
        x = 95+i*195
        start = len(s.items)
        s.rect(x, 380, 165, 165, PALE)
        s.text(x+18, 402, cid, 34, bold=True)
        s.text(x+18, 470, f"{val*100:.0f} pp", 32, TEAL)
        initial_slots = [3, 1, 5, 7, 4, 8, 0, 6, 2]
        for item in s.items[start:]:
            item["unsorted_x"] = item["x"] + (initial_slots[i]-i)*195
    for i, name in enumerate(["Low", "Medium", "High"]):
        s.rect(95+585*i, 570, 555, 60, ["#E7EDF2", "#D5E5EC", "#BED9E4"][i], step=1)
        s.text(95+585*i, 580, name+" score", 30, NAVY, width=555, align="center", step=1)
    s.arrow(120, 315, 1780, 315)
    s.text(80, 265, "Lower predicted benefit", 26, GRAY)
    s.text(1370, 265, "Higher predicted benefit", 26, GRAY)
    s.text(80, 690, "Within each tier:", 34, bold=True, step=2)
    s.text(80, 755, "Observed effect = email visit rate - control visit rate", 40, TEAL, step=2)
    s.takeaway("Higher predicted scores should correspond to larger observed group effects.", 2)
    slides.append(s)

    s = Slide(10, "RQ2: Do customers with higher uplift scores show larger observed email effects?",
              "Saved test results. Pointwise Newcombe-Wilson 95% confidence intervals. pp = percentage points.")
    tiers = tables["score_tier_uplift"]
    for campaign, x, color, name in [("Mens E-Mail", 100, TEAL, "Men's Email"), ("Womens E-Mail", 1010, PURPLE, "Women's Email")]:
        effect_panel(s, tiers[tiers.campaign.eq(campaign)], x, name, "tier", ["Low", "Medium", "High"], color)
    s.dot(130, 885, TEAL, 9); s.text(155, 865, "Observed effect + 95% CI", 26)
    s.dot(780, 885, NAVY, 10, "diamond", True); s.text(810, 865, "Model prediction (dashed line)", 26)
    s.takeaway("Women's tiers separate more clearly. Men's predictions exaggerate the separation.")
    slides.append(s)

    s = Slide(11, "A Qini curve tracks extra visits as more customers enter the group, highest scores first",
              "Left: illustrative data. Right: saved Women's test curves. No uncertainty bands here; see Q&A for paired intervals.")
    _, pts = teaching_qini()
    s.text(80, 285, "A small illustration", 33, bold=True)
    s.text(80, 350, "Choose the first 4 of 12 ranked records", 30)
    for i,(value,color,label) in enumerate([(1,TEAL,"Email"),(1,TEAL,"Email"),(0,GRAY,"No Email"),(0,GRAY,"No Email")]):
        cx=150+i*155
        s.dot(cx,450,color,40,step=1)
        s.text(cx-35,428,str(value),36,WHITE,width=70,bold=True,align="center",step=1)
        s.text(cx-70,510,label,25,NAVY,width=140,align="center",step=1)
    s.text(80, 590, "Email: 2 visits. No Email: 0 visits.", 31, step=1)
    s.text(80, 655, "Point: 33.3% selected, 2 extra visits", 32, TEAL, bold=True, step=1)
    s.text(80, 725, "Expand the selected group to form the curve", 28, width=660, step=1)
    s.text(1000, 285, "Women's Email: actual test ranking", 33, bold=True, step=2)
    start = len(s.items)
    qini_panel(s, tables["qini_curves"], "Womens E-Mail", 1060, 400, 650, 285)
    for i, (label, color) in enumerate([("T-Learner", TEAL), ("History rule", ORANGE), ("Random", GRAY)]):
        s.line(990+i*280, 815, 1035+i*280, 815, color, 5)
        s.text(1045+i*280, 797, label, 24)
    for item in s.items[start:]: item["step"] = 2
    s.text(80,855,"History rule: prioritize prior purchases in the advertised product category",27,GRAY,step=2)
    s.takeaway("Purpose: check whether model ranking improves on simpler ways to prioritize customers.", 2)
    slides.append(s)

    s = Slide(12, "RQ3: Compare model predictions with observed effects in familiar purchase-history groups",
              "Saved held-out results. Groups describe prior purchases, not gender. Intervals are pointwise 95% CIs.")
    sub = tables["subgroup_uplift"]
    for campaign, x, color, name in [("Mens E-Mail", 100, TEAL, "Men's Email"), ("Womens E-Mail", 1030, PURPLE, "Women's Email")]:
        history_panel(s, sub[sub.campaign.eq(campaign)], x, name, color)
    s.dot(130, 280, TEAL, 9); s.text(155, 260, "Observed effect + 95% CI", 26)
    s.dot(780, 280, NAVY, 10, "diamond", True); s.text(810, 260, "Model prediction", 26)
    s.takeaway("Men's model reverses the observed ordering of the two single-category groups.")
    slides.append(s)

    s = Slide(13, "The technique is understandable and testable. Its usefulness requires evidence.")
    for i, (label, text) in enumerate([
        ("RQ1", "Both campaigns increase average website visits"),
        ("RQ2", "Ranking evidence varies by campaign and comparator"),
        ("RQ3", "Purchase-history comparisons reveal partial prediction mismatch")]):
        y = 300+i*145
        s.text(80, y, label, 42, TEAL, bold=True)
        s.text(285, y+4, text, 36, width=1500)
    s.text(80, 780, "One 2008 experiment. Two-week visits. No individual-effect labels.\nNo validated profit-maximizing or optimal three-action policy.", 29, GRAY, width=1700)
    s.takeaway("RF learns response probabilities. T-Learner turns their differences into uplift estimates.")
    s.source = SOURCE_CODE_URL
    for item in s.items:
        if item["kind"] == "text" and item["y"] == 1025 and item["x"] == 80:
            item.update(text="Source code: github.com/kietxuan/hillstrom-email-uplift",
                        y=865, size=30, color=TEAL, link=SOURCE_CODE_URL)
    slides.append(s)

    s = Slide(14, "Compare methods using paired Qini differences, rather than overlapping curve bands.",
              "Saved test results. Qini differences: paired 2,000-resample fixed-model bootstrap, exploratory and unadjusted.")
    for campaign, x, name in [("Mens E-Mail", 190, "Men's Email"), ("Womens E-Mail", 1090, "Women's Email")]:
        s.text(x-70, 280, name, 34, bold=True)
        qini_panel(s, tables["qini_curves"], campaign, x, 443, 610, 200, True)
    for i, (label, color) in enumerate([("T-Learner", TEAL), ("History rule", ORANGE), ("Random", GRAY)]):
        s.line(190+i*400, 350, 235+i*400, 350, color, 5)
        s.text(250+i*400, 332, label, 24)
    rows = tables["qini_paired_differences"]
    for x, label in [(80, "Campaign"), (430, "T-Learner minus"), (1020, "Qini difference"), (1370, "95% paired interval")]:
        s.text(x, 755, label, 24, GRAY)
    for i, r in enumerate(rows.itertuples()):
        y=798+i*28
        s.text(80, y, "Men's" if r.campaign == "Mens E-Mail" else "Women's", 23)
        s.text(430, y, r.contrast.replace("T-Learner minus ", ""), 23)
        s.text(1020, y, f"{r.qini_difference:+.4f}", 23)
        s.text(1370, y, f"[{r.ci_low:.4f}, {r.ci_high:.4f}]", 23)
    s.takeaway("Qini coefficient is dimensionless. Curve gain is measured in adjusted incremental visits.")
    slides.append(s)

    s = Slide(15, "The final model uses one shared configuration selected on validation.")
    for i, (v, label) in enumerate([("300", "Trees per arm"), ("6", "Maximum depth"), ("50", "Minimum leaf size")]):
        x = 100+i*600
        s.text(x, 330, v, 88, TEAL, bold=True)
        s.text(x, 450, label, 34)
    s.text(80, 585, "Six candidates: depth {6, 12} × leaf size {50, 150, 300}", 34)
    s.text(80, 660, "Gini chooses tree splits. Qini selects and evaluates uplift rankings.", 34)
    s.text(80, 735, "RF bootstrap builds trees. Evaluation bootstrap estimates uncertainty.", 34)
    s.text(80, 810, "Qini bootstrap holds models fixed and omits fitting/selection uncertainty.", 30, GRAY)
    s.takeaway("Newcombe-Wilson intervals quantify observed rate differences; they do not validate individual effects.")
    slides.append(s)

    actual = json.loads((OUT / "data/actual_customer.json").read_text(encoding="utf-8"))
    p = actual["predictions"]
    s = Slide(16, "The smallest held-out row_id illustrates actual fitted-model inference.",
              "Saved model, row_id 0. Selection ignores outcomes and scores. row_id is a source position, not a customer identifier.")
    s.text(80, 295, "Actual input", 34, bold=True)
    for i, (key, value) in enumerate(actual["features"].items()):
        s.text(80, 365+65*i, f"{key}: {value}", 30)
    for i, (name, key, color) in enumerate(zip(ARM_NAMES, ["control", "mens", "womens"], [GRAY, TEAL, PURPLE])):
        s.box(800, 330+i*160, 980, 130, name, f"Predicted visit probability: {p['p_'+key]*100:.3f}%", color)
    s.text(800, 835, f"Men's: +{p['uplift_mens']*100:.3f} pp     Women's: +{p['uplift_womens']*100:.3f} pp", 36, TEAL, bold=True)
    s.takeaway("These are model estimates. The other two potential outcomes remain unobserved.")
    slides.append(s)

    s = Slide(17, "A hand-worked example uses the same gain formula as the project.",
              "Illustrative data. The three score blocks contain both email and control records. Points follow whole tie blocks.")
    s.text(80, 290, "Selected", 30, GRAY)
    for x, t in [(400, "Email visits / n"), (870, "Control visits / n"), (1370, "Gain")]: s.text(x, 290, t, 30, GRAY)
    for i, r in pts.iterrows():
        y = 390+145*i
        s.text(80, y, f"{int(r.selected)}/12", 42)
        s.text(400, y, f"{int(r.visits_treatment)} / {int(r.n_treatment)}", 42)
        s.text(870, y, f"{int(r.visits_control)} / {int(r.n_control)}", 42)
        s.text(1370, y, f"{r.gain:.0f}", 48, TEAL, bold=True)
    s.text(80, 850, "Gain = email visits - control visits × (email count / control count)", 34)
    s.takeaway("The score determines order. Observed visits and arm counts determine gain.")
    slides.append(s)
    apply_editorial_edits(slides)
    slides = insert_required_sections(slides)
    return slides


def insert_required_sections(slides):
    problem = Slide(2, "Estimate the extra visits due to email, then check the estimates against data.",
                    "Hillstrom (2008). Study scope: estimate and evaluate campaign effects, rather than optimize profit.",
                    title="Problem and Research Questions", section="problem")
    problem.items[1]["text"] = "PROBLEM AND RESEARCH PLAN"
    problem.text(80, 300, "The problem", 36, bold=True)
    problem.text(80, 380, "Some customers would visit even without an email.", 36, width=790)
    problem.text(80, 510, "A high visit probability can hide a small email effect.", 34, width=790)
    problem.text(80, 655, "Goal: estimate each email's extra effect and check which groups benefit more.",
                 34, TEAL, width=790, bold=True)
    problem.text(80, 815, "Uplift = extra visit probability due to email.", 28, GRAY, width=790)
    problem.text(1030, 300, "Three linked research questions", 36, bold=True, width=810)
    for y, label, question in [
        (380, "RQ1 / Explore", "Do emails increase average website visits?"),
        (550, "RQ2 / Evaluate", "Do higher uplift scores identify groups with larger observed effects?"),
        (720, "RQ3 / Interpret", "How do predicted and observed effects vary across purchase-history groups?")]:
        problem.text(1030, y, label, 31, TEAL, bold=True)
        problem.text(1030, y+50, question, 30, width=790)
    problem.takeaway("Study focus: estimate and visually evaluate email effects using a Random Forest T-Learner.")

    conclusion = Slide(14, "What the experiment supports and where the evidence stops.",
                       "Saved test results. Intervals condition on fitted models. No external validation.",
                       title="Conclusion and Limitations", section="conclusion")
    conclusion.items[1]["text"] = "CONCLUSION AND LIMITATIONS"
    conclusion.text(80, 300, "Conclusions", 36, bold=True)
    for y, label, finding in [
        (385, "RQ1", "Both emails increase average website visits."),
        (550, "RQ2", "Ranking performance varies by campaign and comparison method."),
        (715, "RQ3", "Predicted and observed group effects only partly agree.")]:
        conclusion.text(80, y, label, 30, TEAL, bold=True)
        conclusion.text(80, y+45, finding, 32, width=790)
    conclusion.text(1030, 300, "Limits of the evidence", 36, bold=True)
    for y, label, limit in [
        (385, "One experiment", "2008 data and website visits within two weeks."),
        (550, "No individual-effect labels", "We cannot directly verify each person's true uplift."),
        (715, "No validated optimal policy", "Costs and profit were not evaluated.")]:
        conclusion.text(1030, y, label, 30, bold=True, width=790)
        conclusion.text(1030, y+45, limit, 30, width=790)
    conclusion.takeaway("The evidence supports average effects, but not a consistently better targeting rule.")
    result = [slides[0], problem, *slides[1:12], conclusion, *slides[12:]]
    for number, slide in enumerate(result, 1):
        slide.n = number
        for item in slide.items:
            if item["kind"] == "text" and item["x"] == 1770 and item["y"] == 1025:
                item["text"] = f"{number:02d} / {MAIN_SLIDES}" if number <= MAIN_SLIDES else f"{number:02d} / Q&A"
    return result


def apply_editorial_edits(slides):
    """Keep the local exports consistent with the copy edits made in Canva."""
    normalize = lambda text: re.sub(r"\s+", " ", text).strip()
    editorial = json.loads((OUT / "slide_edits.json").read_text(encoding="utf-8"))
    edits = editorial["slides"]
    for edit in edits:
        slide = slides[edit["page"]-1]
        matches = [item for item in slide.items
                   if item["kind"] == "text" and normalize(item["text"]) == normalize(edit["old"])
                   and ("match_x" not in edit or
                        (abs(item["x"]-edit["match_x"]) < 1 and
                         abs(item["y"]-edit["match_y"]) < 1))]
        if len(matches) != 1:
            raise ValueError(f"Editorial edit must match exactly one item: {edit['page']}, {edit['old']}")
        item = matches[0]
        if edit["text"] is None:
            slide.items.remove(item)
            continue
        if item["text"] == slide.title:
            slide.title = edit["text"]
        item["text"] = edit["text"]
        for key in ("x", "y", "width", "size", "color", "link", "bold", "align"):
            if key in edit:
                item[key] = edit[key]
    if editorial.get("thank_you_only"):
        closing = slides[12]
        closing.items = [next(item for item in closing.items if item["kind"] == "rect"),
                         next(item for item in closing.items
                              if item["kind"] == "text" and item["text"] == closing.title)]


def item_html(d):
    kind = d["kind"]
    common = f'position:absolute;left:{d["x"]:.2f}px;top:{d["y"]:.2f}px;'
    attr = f'data-step="{d["step"]}"'
    if "unsorted_x" in d:
        attr += f' data-sorted-x="{d["x"]}" data-unsorted-x="{d["unsorted_x"]}"'
    if kind == "text":
        width = f'width:{d["width"]}px;' if d["width"] else "white-space:pre;"
        style = common+width+f'font-size:{d["size"]}px;line-height:1.23;color:{d["color"]};font-weight:{700 if d["bold"] else 400};text-align:{d["align"]};white-space:pre-wrap;'
        if d.get("link"):
            return f'<a {attr} href="{html.escape(d["link"], quote=True)}" target="_blank" rel="noopener noreferrer" style="{style}text-decoration:underline;">{html.escape(d["text"])}</a>'
        return f'<div {attr} style="{style}">{html.escape(d["text"])}</div>'
    if kind == "rect":
        border = f'border:1px solid {d["stroke"]};' if d["stroke"] else ""
        return f'<div {attr} style="{common}width:{d["w"]}px;height:{d["h"]}px;background:{d["color"]};{border}"></div>'
    if kind == "dot":
        radius = "50%" if d["shape"] == "circle" else "0"
        transform = "transform:rotate(45deg);" if d["shape"] == "diamond" else ""
        fill = WHITE if d["hollow"] else d["color"]
        return f'<div {attr} style="{common}width:{d["w"]}px;height:{d["h"]}px;background:{fill};border:3px solid {d["color"]};border-radius:{radius};{transform}"></div>'
    dx, dy = d["x2"]-d["x"], d["y2"]-d["y"]
    length, angle = math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))
    if d["dash"] and length:
        pieces=[]
        for start in range(0,math.ceil(length),19):
            end=min(start+11,length)
            if end<=start:continue
            a=start/length;b=end/length
            segment={**d,"x":d["x"]+dx*a,"y":d["y"]+dy*a,
                     "x2":d["x"]+dx*b,"y2":d["y"]+dy*b,"dash":False}
            pieces.append(item_html(segment))
        return "".join(pieces)
    # Nonzero filled rectangles survive Canva's import, including vertical
    # uncertainty whiskers. Zero-height CSS borders lose their transforms.
    if abs(dx) < .001:
        top=min(d["y"],d["y2"])
        return f'<div {attr} style="position:absolute;left:{d["x"]:.2f}px;top:{top:.2f}px;width:{d["lw"]}px;height:{abs(dy):.2f}px;background:{d["color"]};"></div>'
    return f'<div {attr} style="{common}width:{length:.2f}px;height:{d["lw"]}px;background:{d["color"]};transform-origin:0 0;transform:rotate({angle:.3f}deg);"></div>'


def write_html(slides, speakers):
    pages = []
    for s in slides:
        note = speakers[s.n]+"\n\nSources: "+s.source
        pages.append(f'<section class="slide" data-document-role="page" data-label="{html.escape(s.title, quote=True)}" data-speaker-notes="{html.escape(note, quote=True)}">'+"\n".join(item_html(d) for d in s.items)+"</section>")
    style = "body{margin:0;font-family:Arial,sans-serif;background:#142f43}.slide{position:relative;width:1920px;height:1080px;background:white;overflow:hidden;box-sizing:border-box}*{box-sizing:border-box}"
    static = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Hillstrom Email Uplift</title><style>'+style+'</style></head><body>'+"\n".join(pages)+"</body></html>"
    (OUT / "canva_import.html").write_text(static, encoding="utf-8")
    # The import is static; the offline version supports genuine click reveals.
    local_style = "body{overflow:hidden}#viewport{position:relative;margin:auto}body.interactive .slide{display:none;transform-origin:top left}body.interactive .slide.current{display:block}body.interactive [data-step].pending{visibility:hidden}nav{position:fixed;bottom:8px;left:0;right:0;display:flex;justify-content:center;gap:12px;align-items:center;font:15px Arial;color:white}button{padding:8px 14px;border:0;border-radius:4px;cursor:pointer}button:focus-visible{outline:3px solid #adcbff}#status{min-width:170px;text-align:center}"
    script = r"""<script>
document.body.classList.add('interactive');
const slides=[...document.querySelectorAll('.slide')]; let page=0,step=0;
function maximum(){return Math.max(...[...slides[page].querySelectorAll('[data-step]')].map(e=>+e.dataset.step));}
function draw(){slides.forEach((s,i)=>s.classList.toggle('current',i===page));slides[page].querySelectorAll('[data-step]').forEach(e=>e.classList.toggle('pending',+e.dataset.step>step));slides[page].querySelectorAll('[data-unsorted-x]').forEach(e=>{e.style.transition=matchMedia('(prefers-reduced-motion: reduce)').matches?'none':'left 650ms ease';e.style.left=(step===0?e.dataset.unsortedX:e.dataset.sortedX)+'px';});document.getElementById('status').textContent=`${page+1} / ${slides.length} · ${step+1} / ${maximum()+1}`;resize();}
function next(){if(step<maximum())step++;else if(page<slides.length-1){page++;step=0;}draw();}
function previous(){if(step>0)step--;else if(page>0){page--;step=maximum();}draw();}
function resize(){const scale=Math.min(innerWidth/1920,(innerHeight-62)/1080);const view=document.getElementById('viewport');view.style.width=1920*scale+'px';view.style.height=1080*scale+'px';slides[page].style.transform=`scale(${scale})`;}
document.getElementById('next').onclick=next;document.getElementById('previous').onclick=previous;
document.getElementById('complete').onclick=()=>{step=maximum();draw();};
document.addEventListener('keydown',e=>{if(['ArrowRight',' ','PageDown'].includes(e.key)){e.preventDefault();next();}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();previous();}if(e.key==='Home'){page=0;step=0;draw();}});
addEventListener('resize',resize);draw();
</script>"""
    offline = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hillstrom: 15-minute presentation</title><style>'+style+local_style+'</style></head><body><main id="viewport">'+"\n".join(pages)+'</main><nav aria-label="Presentation controls"><button id="previous">Previous</button><span id="status" aria-live="polite"></span><button id="next">Next step</button><button id="complete">Show full slide</button></nav>'+script+'</body></html>'
    (OUT / "hillstrom_15min.html").write_text(offline, encoding="utf-8")


def export_pdf(slides):
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.colors import HexColor
    pdfmetrics.registerFont(TTFont("Arial", "C:/Windows/Fonts/arial.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"))
    pdf = canvas.Canvas(str(OUT / "Hillstrom_15min.pdf"), pagesize=(1440, 810))
    pdf.setTitle("Visual Evaluation of Heterogeneous Email Effects Using a Random Forest T-Learner")
    pdf.setAuthor("Nguyễn Xuân Kiệt")
    for s in slides:
        pdf.saveState(); pdf.scale(.75, .75)
        for d in s.items:
            pdf.setFillColor(HexColor(d["color"])); pdf.setStrokeColor(HexColor(d["color"]))
            if d["kind"] == "rect":
                pdf.rect(d["x"], 1080-d["y"]-d["h"], d["w"], d["h"], fill=1, stroke=0)
            elif d["kind"] == "line":
                pdf.setLineWidth(d["lw"]); pdf.setDash([9, 7] if d["dash"] else [])
                pdf.line(d["x"], 1080-d["y"], d["x2"], 1080-d["y2"])
                pdf.setDash([])
            elif d["kind"] == "dot":
                pdf.setLineWidth(3)
                if d["hollow"]: pdf.setFillColor(HexColor(WHITE))
                cx, cy = d["x"]+d["w"]/2, 1080-d["y"]-d["h"]/2
                if d["shape"] == "circle": pdf.circle(cx, cy, d["w"]/2, fill=1, stroke=1)
                else:
                    r = d["w"]/math.sqrt(2)
                    path=pdf.beginPath(); path.moveTo(cx, cy+r); path.lineTo(cx+r, cy); path.lineTo(cx, cy-r); path.lineTo(cx-r, cy); path.close()
                    pdf.drawPath(path, fill=1, stroke=1)
            else:
                font = "Arial-Bold" if d["bold"] else "Arial"
                pdf.setFont(font, d["size"])
                lines=[]
                for original in d["text"].split("\n"):
                    if not d["width"]: lines.append(original); continue
                    line=""
                    for word in original.split():
                        candidate=(line+" "+word).strip()
                        if pdfmetrics.stringWidth(candidate, font, d["size"])>d["width"] and line:
                            lines.append(line); line=word
                        else: line=candidate
                    lines.append(line)
                for i, line in enumerate(lines):
                    x=d["x"]; y=1080-d["y"]-d["size"]*.92-i*d["size"]*1.23
                    if d["align"]=="center": pdf.drawCentredString(x+d["width"]/2, y, line)
                    elif d["align"]=="right": pdf.drawRightString(x+d["width"], y, line)
                    else: pdf.drawString(x, y, line)
                    if d.get("link"):
                        text_width = pdfmetrics.stringWidth(line, font, d["size"])
                        left = x
                        if d["align"] == "center": left += (d["width"]-text_width)/2
                        elif d["align"] == "right": left += d["width"]-text_width
                        pdf.setLineWidth(1)
                        pdf.line(left, y-3, left+text_width, y-3)
                        pdf.linkURL(d["link"], (left, y-4, left+text_width, y+d["size"]),
                                    relative=1, thickness=0)
        pdf.restoreState(); pdf.showPage()
    pdf.save()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pdf", action="store_true", help="Also export vector PDF using reportlab")
    args=parser.parse_args()
    slides=make_slides(); speakers=notes(slides)
    write_html(slides, speakers)
    (OUT / "slide_manifest.json").write_text(json.dumps({
        "main_slides": MAIN_SLIDES, "appendix_slides": 4, "target_seconds": sum(SECONDS),
        "canva_animation": "Static editable pages; offline HTML implements step reveals",
        "slides": [{"number": s.n, "title": s.title, "seconds": SECONDS[s.n-1] if s.n<=MAIN_SLIDES else None,
                    "source_number": s.original_number, "section": s.section,
                    "reveal_steps": max(d["step"] for d in s.items)+1, "notes": speakers[s.n]} for s in slides]
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.pdf: export_pdf(slides)
    print(f"Built {len(slides)} slides: {MAIN_SLIDES} main ({sum(SECONDS)} seconds) + 4 Q&A appendices.")


if __name__ == "__main__": main()
