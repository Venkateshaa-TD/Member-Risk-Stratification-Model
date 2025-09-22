# dash.py — Streamlit frontend (integrated with FastAPI model)
# Instructions:
# 1) Start backend: python -m uvicorn api:app --reload
# 2) Run this file: streamlit run dash.py
# 3) Ensure `requests` is installed: pip install requests

import os
import io
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from email.mime.text import MIMEText

import streamlit as st
import pandas as pd
import altair as alt
import matplotlib.pyplot as plt
import requests

# PDF generation (ReportLab)
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.units import inch

# ------------------- SMTP / EMAIL CONFIG -------------------
SMTP_SENDER = "stratificationcts@gmail.com"
SMTP_PASSWORD = "onop eqnp trjx vdif"  # app password
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465  # SSL

# ------------------- BACKEND (FastAPI) CONFIG -------------------
API_URL = "http://127.0.0.1:8000/predict"
API_ROOT = API_URL.rsplit("/", 1)[0]  # http://127.0.0.1:8000

# ------------------- MOCK API (local display data) -------------------
def fetch_summary():
    return {
        "totalMembers": 50000,
        "highRiskMembers": 2500,
        "totalSpend": 120_000_000,
        "predictedSavings": 8_500_000
    }

def fetch_risk_distribution():
    return pd.DataFrame([
        {"tier": "Very High", "value": 5},
        {"tier": "High", "value": 15},
        {"tier": "Medium", "value": 30},
        {"tier": "Low", "value": 25},
        {"tier": "Very Low", "value": 25},
    ])

def fetch_trend():
    return pd.DataFrame([
        {"days": "30d", "highRisk": 2000},
        {"days": "60d", "highRisk": 1800},
        {"days": "90d", "highRisk": 2200},
    ])

def fetch_roi():
    return pd.DataFrame([
        {"period": "Before", "cost": 1_000_000},
        {"period": "After", "cost": 750_000},
    ])

def fetch_members():
    base = pd.DataFrame([
        {"id": "001", "gmail": "kritad045@rmkcet.ac.in",  "age": 68, "condition": "Diabetes", "tier": "High", "risk30": 0.75, "risk60": 0.60, "risk90": 0.45, "claims": 15000,
         "cholesterol": 210, "hba1c": 8.1, "glucose": 145, "bmi": 27.5, "desynpuf_id": "D001"},
        {"id": "002", "gmail": "venkad099@rmkcet.ac.in","age": 72, "condition": "Heart Failure","tier": "Very High","risk30": 0.90,"risk60": 0.85,"risk90": 0.80,"claims": 25000,
         "cholesterol": 195,"hba1c": 6.9,"glucose": 130,"bmi": 26.1,"desynpuf_id": "D002"},
        # ... etc
    ])
    custom = pd.DataFrame(st.session_state.get("custom_members", []))
    if not custom.empty:
        return pd.concat([base, custom], ignore_index=True)
    return base


def fetch_member_timeline(member_row):
    # member_row expected to have numeric risk30/risk60/risk90 in 0..1
    return pd.DataFrame({
        "days": ["30d", "60d", "90d"],
        "risk": [
            int(member_row.get("risk30", 0.0) * 100),
            int(member_row.get("risk60", 0.0) * 100),
            int(member_row.get("risk90", 0.0) * 100),
        ]
    })

# ------------------- CONDITION-AWARE RISK FACTORS -------------------
def fetch_risk_factors(condition: str) -> pd.DataFrame:
    base_factors = ["Recent ER visits", "A1c trend", "Medication adherence", "Age"]
    condition_map = {
        "Diabetes": {
            "Recent ER visits":        (0.10, "ER visits due to hypo/hyperglycemia"),
            "A1c trend":               (0.25, "HbA1c trending upward, >8.0"),
            "Medication adherence":    (0.18, "PDC < 80% for glucose meds"),
            "Age":                     (0.05, "Age increases baseline diabetes risk")
        },
        "Heart Failure": {
            "Recent ER visits":        (0.22, "ER visits for decompensation/shortness of breath"),
            "A1c trend":               (0.02, "A1c low relevance for heart failure"),
            "Medication adherence":    (0.20, "Missed ACEi/BB doses increases risk"),
            "Age":                     (0.12, "Advanced age increases HF complications")
        },
        "Renal Disease": {
            "Recent ER visits":        (0.15, "ER visits for fluid overload or uremia"),
            "A1c trend":               (0.05, "A1c minor role but still tracked"),
            "Medication adherence":    (0.18, "Non-adherence to renal dosing/diuretics"),
            "Age":                     (0.10, "Age worsens renal progression")
        },
        "Pulmonary": {
            "Recent ER visits":        (0.24, "Frequent exacerbations and ER visits"),
            "A1c trend":               (0.01, "A1c not relevant for pulmonary condition"),
            "Medication adherence":    (0.20, "Poor inhaler/adherence increases exacerbations"),
            "Age":                     (0.08, "Older patients have worse pulmonary reserve")
        },
        "Alzheimer": {
            "Recent ER visits":        (0.12, "ER visits due to confusion/falls"),
            "A1c trend":               (0.03, "A1c generally not primary factor"),
            "Medication adherence":    (0.28, "High impact — missed cognitive meds & safety issues"),
            "Age":                     (0.20, "Age is a major driver of progression")
        }
    }
    default_map = {f: (0.08, "General risk factor; needs clinical review") for f in base_factors}
    factor_rows = []
    cond = condition if isinstance(condition, str) else ""
    mapping = condition_map.get(cond, default_map)
    for f in base_factors:
        impact, desc = mapping.get(f, default_map[f])
        factor_rows.append({"factor": f, "impact": impact, "description": desc})
    return pd.DataFrame(factor_rows)

# ------------------- PRESCRIBE INTERVENTION -------------------
def prescribe_intervention(tier, condition):
    interventions = {
        "Very High": "Immediate care coordination, specialist referral, and weekly follow-ups.",
        "High": "Monthly care manager review, medication optimization, and diet counseling.",
        "Medium": "Routine monitoring, lifestyle guidance, and quarterly check-ins.",
        "Low": "Preventive care reminders and annual check-ups.",
        "Very Low": "Maintain healthy habits, annual wellness visit."
    }
    cond_notes = {
        "Diabetes": "Prioritize glycemic control; reinforce A1c monitoring.",
        "Heart Failure": "Ensure fluid management, daily weight monitoring, and cardiology follow-up.",
        "Renal Disease": "Monitor kidney function closely, adjust medications.",
        "Pulmonary": "Focus on inhaler adherence, pulmonary rehab if needed.",
        "Alzheimer": "Support cognitive care planning, family counseling."
    }
    return interventions.get(tier, "General care plan.") + " " + cond_notes.get(condition, "")

# ------------------- BACKEND / PREDICTION HELPERS -------------------
def backend_is_up() -> bool:
    """
    Probe the API.predict endpoint with a default safe payload.
    Treat any non-connection error (status_code < 500) as 'up'.
    """
    try:
        test_payload = _member_to_payload({})  # build a safe zero payload
        r = requests.post(API_URL, json=test_payload, timeout=2)
        return r.status_code < 500
    except Exception:
        return False

# Ensure a predictions cache exists in session state
if "predictions" not in st.session_state:
    st.session_state["predictions"] = {}

def _member_to_payload(member_row: pd.Series) -> dict:
    """
    Build the payload for the backend predict endpoint from a member row.
    Uses sensible defaults when particular fields are missing.
    """
    if isinstance(member_row, pd.Series):
        d = {k.lower(): v for k, v in member_row.to_dict().items()}
    elif isinstance(member_row, dict):
        d = {k.lower(): v for k, v in member_row.items()}
    else:
        d = {}

    # Simple heuristic to set boolean disease flags from 'condition' text if they aren't present
    cond = str(d.get("condition", "")).lower()
    def has_word(w): return 1 if w in cond else 0

    payload = {
        "AGE": int(d.get("age", 0) or 0),
        "GENDER": int(d.get("gender", 0) or 0),
        "RENAL_DISEASE": int(d.get("renal_disease", has_word("renal") or 0)),
        "PARTA": int(d.get("parta", 0) or 0),
        "PARTB": int(d.get("partb", 0) or 0),
        "HMO": int(d.get("hmo", 0) or 0),
        "PARTD": int(d.get("partd", 0) or 0),
        "ALZHEIMER": int(d.get("alzheimers", has_word("alzheimer") or 0)),
        "HEARTFAILURE": int(d.get("heartfailure", has_word("heart") or 0)),
        "CANCER": int(d.get("cancer", 0) or 0),
        "PULMONARY": int(d.get("pulmonary", has_word("pulmonary") or 0)),
        "OSTEOPOROSIS": int(d.get("osteoporosis", 0) or 0),
        "RHEUMATOID": int(d.get("rheumatoid", 0) or 0),
        "STROKE": int(d.get("stroke", 0) or 0),
        "TE_OUT": float(d.get("te_out", 0.0) or 0.0),
        "TE_CAR": float(d.get("te_car", 0.0) or 0.0),
        "TOTAL_CLAIMS_COST": float(d.get("claims", d.get("total_claims_cost", 0)) or 0.0),
        "IN_ADM": int(d.get("in_adm", 0) or 0),
        "OUT_VISITS": int(d.get("out_visits", 0) or 0),
        "BMI": float(d.get("bmi", 0.0) or 0.0),
        "BP_S": float(d.get("bp_s", 120.0) or 120.0),
        "GLUCOSE": float(d.get("glucose", 0.0) or 0.0),
        "HbA1c": float(d.get("hba1c", d.get("hbA1c", 0.0)) or 0.0),
        "CHOLESTEROL": float(d.get("cholesterol", 0.0) or 0.0),
        "ED_VISITS": int(d.get("ed_visits", 0) or 0),
        "COMOR_COUNT": int(d.get("comor_count", 0) or 0),
        "RX_ADH": float(d.get("rx_adh", d.get("rx_adherence", 0.8)) or 0.8),
    }
    return payload

def get_risk_prediction(member_row: pd.Series, use_cache=True, timeout=6):
    """
    Returns a dict with keys: risk_label, risk_30d, risk_60d, risk_90d on success.
    If the backend is unreachable, returns a friendly string message.
    Caches by member id if available.
    """
    # use 'id' as cache key if available, otherwise fallback to stringified payload
    mid = ""
    try:
        mid = str(member_row.get("id") or member_row.get("ID") or member_row.get("desynpuf_id") or "")
    except Exception:
        mid = ""

    if use_cache and mid and mid in st.session_state["predictions"]:
        return st.session_state["predictions"][mid]

    if not backend_is_up():
        # backend down — show friendly fallback (keep original tier if available)
        fallback = member_row.get("tier", "Unknown")
        msg = f"API unavailable — showing tier: {fallback}"
        if mid and use_cache:
            st.session_state["predictions"][mid] = msg
        return msg

    payload = _member_to_payload(member_row)
    try:
        resp = requests.post(API_URL, json=payload, timeout=timeout)
        # treat non-500 responses as a server response we can parse (200 expected)
        if resp.status_code == 200:
            j = resp.json()
            # standardize keys to what the UI expects (float numbers in 0..1)
            # read raw predictions (the API may return 0..1 or 0..100)
            raw_30 = float(j.get("risk_30d", j.get("risk30", 0.0)))
            raw_60 = float(j.get("risk_60d", j.get("risk60", 0.0)))
            raw_90 = float(j.get("risk_90d", j.get("risk90", 0.0)))

            # Normalize: if model returned 0..100 percentages, convert to 0..1
            if raw_30 > 1:
                raw_30 = raw_30 / 100.0
            if raw_60 > 1:
                raw_60 = raw_60 / 100.0
            if raw_90 > 1:
                raw_90 = raw_90 / 100.0

            result = {
                "risk_label": j.get("risk_label") or j.get("riskLabel") or str(j.get("prediction", "Unknown")),
                "risk_30d": raw_30,
                "risk_60d": raw_60,
                "risk_90d": raw_90,
            }
            if mid and use_cache:
                st.session_state["predictions"][mid] = result
            return result
        else:
            # non-200, return informative string (and cache)
            err = f"API error {resp.status_code}"
            if mid and use_cache:
                st.session_state["predictions"][mid] = err
            return err
    except Exception as e:
        err = f"Connection error: {e}"
        if mid and use_cache:
            st.session_state["predictions"][mid] = err
        return err

# ------------------- PDF REPORT GENERATION (UPDATED to include predicted risk) -------------------
def _make_timeline_plot(timeline_df, out_path):
    plt.figure(figsize=(6, 3.2))
    plt.plot(timeline_df["days"], timeline_df["risk"], marker="o")
    plt.title("Risk Timeline")
    plt.xlabel("Days")
    plt.ylabel("Risk (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def generate_patient_report_pdf(member_row: pd.Series, timeline_df: pd.DataFrame, prescription_text: str, out_path: str, predicted_risk: str = None) -> str:
    img_path = out_path.replace(".pdf", "_timeline.png")
    _make_timeline_plot(timeline_df, img_path)

    doc = SimpleDocTemplate(out_path, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleDark", parent=styles["Title"], textColor=colors.HexColor("#0ea5e9"), fontSize=20, spaceAfter=14)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#111827"))
    normal = ParagraphStyle("normal", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#111827"))

    story = []
    story.append(Paragraph("Risk Stratification – Patient Report", title_style))
    story.append(Paragraph(datetime.now().strftime("%b %d, %Y"), normal))
    story.append(Spacer(1, 10))

    # include predicted risk if present
    pred_text = predicted_risk if predicted_risk else "N/A"
    snap = [
        ["Patient ID", member_row["id"]],
        ["DESYNPUF_ID", member_row.get("desynpuf_id", "")],
        ["Email", member_row["gmail"]],
        ["Age", str(member_row["age"])],
        ["Condition", member_row["condition"]],
        ["Tier", member_row["tier"]],
        ["Predicted Risk", pred_text],
        ["Cholesterol", f"{member_row.get('cholesterol', 'N/A')} mg/dL"],
        ["HbA1c", f"{member_row.get('hba1c', 'N/A')} %"],
        ["Glucose", f"{member_row.get('glucose', 'N/A')} mg/dL"],
        ["BMI", str(member_row.get('bmi', 'N/A'))],
        ["30d Risk", f"{int(member_row.get('risk30',0.0)*100)}%"],
        ["60d Risk", f"{int(member_row.get('risk60',0.0)*100)}%"],
        ["90d Risk", f"{int(member_row.get('risk90',0.0)*100)}%"],
        ["Total Claims", f"₹{member_row.get('claims', 0):,}"]
    ]
    snap_tbl = Table(snap, colWidths=[110, 360])
    snap_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.whitesmoke),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#f8fafc")),
        ("GRID", (0,0), (-1,-1), 0.25, colors.grey),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f8fafc"), colors.HexColor("#eef2ff")])
    ]))
    story.append(snap_tbl)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Risk Timeline", h2))
    story.append(Spacer(1, 4))
    story.append(RLImage(img_path, width=6.5*inch, height=3.2*inch))
    story.append(Spacer(1, 12))

    # Patient-specific risk factors
    factors = fetch_risk_factors(member_row.get("condition", ""))
    story.append(Paragraph("Top Risk Factors", h2))
    story.append(Spacer(1, 4))
    fac_data = [["Factor", "Impact", "Description"]] + [
        [r["factor"], f"{int(r['impact']*100)}%", r["description"]] for _, r in factors.iterrows()
    ]
    fac_tbl = Table(fac_data, colWidths=[150, 70, 260])
    fac_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0ea5e9")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.whitesmoke),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("BACKGROUND", (0,1), (-1,-1), colors.whitesmoke),
        ("GRID", (0,0), (-1,-1), 0.25, colors.grey),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(fac_tbl)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Prescribed Intervention", h2))
    story.append(Spacer(1, 4))
    story.append(Paragraph(prescription_text, normal))

    doc.build(story)

    try:
        os.remove(img_path)
    except Exception:
        pass
    return out_path

# ------------------- EMAIL SENDER -------------------
def send_report_email(recipient_email: str, patient_name: str, pdf_path: str):
    if not recipient_email:
        raise ValueError("No recipient email provided.")
    msg = MIMEMultipart()
    msg["From"] = SMTP_SENDER
    msg["To"] = recipient_email
    msg["Subject"] = f"Your Health Report – {patient_name}"

    body = (
        "Dear Patient,\n\n"
        "Please find attached your latest health report including your risk timeline, "
        "top risk factors, and the prescribed intervention plan.\n\n"
        "Regards,\nCare Team"
    )
    msg.attach(MIMEText(body, "plain"))

    with open(pdf_path, "rb") as f:
        part = MIMEApplication(f.read(), Name=os.path.basename(pdf_path))
    part["Content-Disposition"] = f'attachment; filename="{os.path.basename(pdf_path)}"'
    msg.attach(part)

    with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
        server.login(SMTP_SENDER, SMTP_PASSWORD)
        server.send_message(msg)

# ------------------- STREAMLIT APP -------------------
st.set_page_config(page_title="Risk Stratification Dashboard", layout="wide")

if "page" not in st.session_state:
    st.session_state["page"] = "dashboard"
if "selected_member_id" not in st.session_state:
    st.session_state["selected_member_id"] = None

# ------------------- DASHBOARD -------------------
def dashboard_page():
    if st.session_state["selected_member_id"] is not None:
        show_member_details()
        return

    st.title("🏥 Risk Stratification Dashboard")

    # show a backend health indicator
    if backend_is_up():
        st.success("🔗 Backend connected (predictions available)")
    else:
        st.warning("⚠️ Backend appears offline — predictions will show fallback info. Start FastAPI and reload if needed.")

    # existing Member Input button (keeps current behavior)
    if st.button("➕ Member Input"):
        st.session_state["page"] = "member_input"; st.rerun()

    # NEW: Database Analysis button visible on the main dashboard page
    if st.button("🏥 Database Analysis"):
        st.session_state["page"] = "database_analysis"; st.rerun()

    summary = fetch_summary()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Members", f"{summary['totalMembers']:,}")
    col2.metric("High Risk Members", f"{summary['highRiskMembers']:,}")
    col3.metric("Total Spend", f"₹{summary['totalSpend']:,}")
    col4.metric("Predicted Savings", f"₹{summary['predictedSavings']:,}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Risk Distribution")
        st.altair_chart(alt.Chart(fetch_risk_distribution()).mark_arc().encode(
            theta="value", color="tier", tooltip=["tier", "value"]
        ), use_container_width=True)
    with c2:
        st.subheader("Risk Tier Distribution (Patients)")
        dist_df = fetch_risk_distribution()
        st.altair_chart(alt.Chart(dist_df).mark_bar().encode(
            x=alt.X("tier:N", title="Risk Tier", sort=["Very High","High","Medium","Low","Very Low"]),
            y=alt.Y("value:Q", title="Patients Count"),
            color="tier:N",
            tooltip=["tier", "value"]
        ), use_container_width=True)
    with c3:
        st.subheader("ROI Analysis")
        roi_df = fetch_roi()
        roi_df['period'] = pd.Categorical(roi_df['period'], categories=["Before", "After"], ordered=True)
        roi_df = roi_df.sort_values('period')
        st.bar_chart(roi_df.set_index("period"), use_container_width=True)

    show_member_list()

# ------------------- MEMBER LIST -------------------
def show_member_list():
    st.subheader("📋 Member List")
    members = fetch_members()
    all_tiers = ["Very High", "High", "Medium", "Low", "Very Low"]

    colA, colB, colC, colD, colE = st.columns([3, 2, 2, 2, 1])
    with colA:
        search_term = st.text_input("", placeholder="ID, Gmail, or Condition")
    with colB:
        condition_filter = st.selectbox("", ["All"] + sorted(members["condition"].unique()))
    with colC:
        tier_filter = st.selectbox("", ["All"] + all_tiers)
    with colD:
        sort_option = st.selectbox("", ["30d Risk ↓", "30d Risk ↑", "60d Risk ↓", "90d Risk ↓"])
    with colE:
        reset_clicked = st.button("Reset")

    if reset_clicked:
        search_term, condition_filter, tier_filter, sort_option = "", "All", "All", "30d Risk ↓"

    filtered = members.copy()
    if search_term:
        s = search_term.lower()
        filtered = filtered[
            filtered.apply(
                lambda row: s in str(row["id"]).lower() or s in row["gmail"].lower() or s in row["condition"].lower(),
                axis=1
            )
        ]
    if condition_filter != "All":
        filtered = filtered[filtered["condition"] == condition_filter]
    if tier_filter != "All":
        filtered = filtered[filtered["tier"] == tier_filter]

    if "30d Risk" in sort_option:
        filtered = filtered.sort_values("risk30", ascending="↑" in sort_option)
    elif "60d Risk" in sort_option:
        filtered = filtered.sort_values("risk60", ascending="↑" in sort_option)
    elif "90d Risk" in sort_option:
        filtered = filtered.sort_values("risk90", ascending="↑" in sort_option)

    # Table headers
    cols = st.columns([1.1, 3.2, 1, 2.2, 1.6, 1, 1, 1, 1.1, 1.2])
    headers = ["ID", "Gmail", "Age", "Condition", "Tier", "30d", "60d", "90d", "Details", "Send"]
    for c, h in zip(cols, headers):
        c.markdown(f"**{h}**")

    # Show rows and call prediction for each visible member (cached in session_state)
    for _, row in filtered.iterrows():
        c1, c2, c3, c4, c5, c6, c7, c8, c9, c10 = st.columns([1.1, 3.2, 1, 2.2, 1.6, 1, 1, 1, 1.1, 1.2])
        c1.write(row["id"]); c2.write(row["gmail"]); c3.write(row["age"]); c4.write(row["condition"])
        # get prediction (uses cache and graceful fallback)
        pred = get_risk_prediction(row)

        # If pred is dict, extract label and numeric risk values; otherwise treat as fallback string
        if isinstance(pred, dict):
            label = pred.get("risk_label", "Unknown")
            r30 = pred.get("risk_30d", row.get("risk30", 0.0))
            r60 = pred.get("risk_60d", row.get("risk60", 0.0))
            r90 = pred.get("risk_90d", row.get("risk90", 0.0))
        else:
            label = row.get("tier", "Unknown")
            # if pred is string fallback, keep stored numeric values
            r30 = row.get("risk30", 0.0)
            r60 = row.get("risk60", 0.0)
            r90 = row.get("risk90", 0.0)

        # show tier + predicted risk label
        c5.markdown(f"**{row.get('tier','Unknown')}**  \n<small>Pred: {label}</small>", unsafe_allow_html=True)
        # show numeric predictions (convert to percent)
        try:
            c6.write(f"{int(r30*100)}%")
            c7.write(f"{int(r60*100)}%")
            c8.write(f"{int(r90*100)}%")
        except Exception:
            # if stored values are already percent-like
            c6.write(row.get("risk30", "N/A"))
            c7.write(row.get("risk60", "N/A"))
            c8.write(row.get("risk90", "N/A"))

        if c9.button("Open", key=f"open_{row['id']}"):
            st.session_state["selected_member_id"] = row["id"]
            st.rerun()

        if c10.button("Send", key=f"send_{row['id']}"):
            try:
                prescription = prescribe_intervention(row["tier"], row["condition"])
                timeline_df = fetch_member_timeline(row)
                out_pdf = os.path.join(os.getcwd(), f"patient_report_{row['id']}.pdf")
                # pass predicted risk label into PDF
                pred_label = label if isinstance(pred, dict) else pred
                generate_patient_report_pdf(row, timeline_df, prescription, out_pdf, predicted_risk=pred_label)
                send_report_email(row["gmail"], f"Patient {row['id']}", out_pdf)
                st.success(f"Report sent to {row['gmail']}")
            except Exception as e:
                st.error(f"Failed to send: {e}")

# ------------------- MEMBER DETAILS -------------------
def show_member_details():
    member_id = st.session_state["selected_member_id"]
    member_row = fetch_members()[lambda df: df["id"] == member_id].iloc[0]

    # Header with Email + Age
    st.markdown(f"## 👤 {member_row['gmail']} ({member_row['age']} yrs)")

    # Predicted risk (fetch fresh if not cached)
    pred = get_risk_prediction(member_row)
    if isinstance(pred, dict):
        pred_label = pred.get("risk_label", "Unknown")
    else:
        pred_label = pred
    st.info(f"Predicted Risk: **{pred_label}**")

    # 🔹 Add extended details here
    st.write(f"**DESYNPUF_ID:** {member_row.get('desynpuf_id', 'N/A')}")
    st.write(f"**Condition:** {member_row['condition']}")
    st.write(f"**Tier:** {member_row['tier']}")
    st.write(f"**Cholesterol:** {member_row.get('cholesterol', 'N/A')} mg/dL")
    st.write(f"**HbA1c:** {member_row.get('hba1c', 'N/A')} %")
    st.write(f"**Glucose:** {member_row.get('glucose', 'N/A')} mg/dL")
    st.write(f"**BMI:** {member_row.get('bmi', 'N/A')}")

    # Risks
    st.write(f"**30d Risk:** {int(member_row.get('risk30',0.0)*100)}% | "
             f"**60d:** {int(member_row.get('risk60',0.0)*100)}% | "
             f"**90d:** {int(member_row.get('risk90',0.0)*100)}%")

    # Risk Timeline
    st.write("#### Risk Timeline")
    timeline_df = fetch_member_timeline(member_row)
    st.line_chart(timeline_df.set_index("days"))

    # Top Risk Factors
    st.write("#### Top Risk Factors")
    st.table(fetch_risk_factors(member_row.get("condition", "")))

    # Intervention Plan
    st.write("#### 🩺 Recommended Intervention Plan")
    recommendation = prescribe_intervention(member_row['tier'], member_row['condition'])
    st.info(recommendation)

    if st.button("⬅ Back to Member List"):
        st.session_state["selected_member_id"] = None
        st.rerun()


# ------------------- OTHER PAGES -------------------
def member_input_page():
    st.title("📝 New Member Input")

    if st.button("⬅ Back to Dashboard"):
        st.session_state["page"] = "dashboard"
        st.rerun()

    with st.form("member_form"):
        st.subheader("Demographics")
        desynpuf_id = st.text_input("DESYNPUF_ID")
        member_id = st.text_input("Member ID")
        email = st.text_input("Gmail", placeholder="example@email.com")
        age = st.number_input("Age", min_value=0, max_value=120, value=30, step=1)
        gender = st.selectbox("Gender", ["Male", "Female"], index=0)

        st.subheader("Coverage")
        parta = st.checkbox("Part A")
        partb = st.checkbox("Part B")
        hmo = st.checkbox("HMO")
        partd = st.checkbox("Part D")

        st.subheader("Chronic Diseases")
        renal = st.checkbox("Renal Disease")
        alzheimer = st.checkbox("Alzheimer")
        heartfailure = st.checkbox("Heart Failure")
        cancer = st.checkbox("Cancer")
        pulmonary = st.checkbox("Pulmonary")
        osteoporosis = st.checkbox("Osteoporosis")
        rheumatoid = st.checkbox("Rheumatoid")
        stroke = st.checkbox("Stroke")

        st.subheader("Clinical / Lab Values")
        bmi = st.number_input("BMI", min_value=0.0, max_value=1000.0, value=25.0, format="%.2f")
        bp_s = st.number_input("Systolic BP", min_value=0, max_value=300, value=120, step=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=500, value=100, step=1)
        hba1c = st.number_input("HbA1c (%)", min_value=0.0, max_value=100.0, value=5.5, format="%.2f")
        cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=500, value=180, step=1)

        st.subheader("Utilization / Claims")
        in_adm = st.number_input("Inpatient Admissions", min_value=0, max_value=50, value=0, step=1)
        out_visits = st.number_input("Outpatient Visits", min_value=0, max_value=200, value=0, step=1)
        ed_visits = st.number_input("ED Visits", min_value=0, max_value=50, value=0, step=1)
        claims = st.number_input("Total Claims Cost (₹)", min_value=0, max_value=10**12, value=1000, step=1)
        te_out = st.number_input("Total Outpatient Expenditure (₹)", min_value=0, max_value=10**12, value=0, step=1)
        te_car = st.number_input("Total Carrier Expenditure (₹)", min_value=0, max_value=10**12, value=0, step=1)

        st.subheader("Adherence")
        rx_adh = st.slider("Rx Adherence", min_value=0.0, max_value=1.0, value=0.8, step=0.01)

        submitted = st.form_submit_button("Submit & Predict")

        if submitted:
            if not desynpuf_id or not email:
                st.error("❌ DESYNPUF_ID and Email are required.")
            else:
                # ---------------------------
                # Build condition string dynamically from selected checkboxes
                # ---------------------------
                conditions = []
                if renal:
                    conditions.append("Renal Disease")
                if alzheimer:
                    conditions.append("Alzheimer")
                if heartfailure:
                    conditions.append("Heart Failure")
                if cancer:
                    conditions.append("Cancer")
                if pulmonary:
                    conditions.append("Pulmonary")
                if osteoporosis:
                    conditions.append("Osteoporosis")
                if rheumatoid:
                    conditions.append("Rheumatoid")
                if stroke:
                    conditions.append("Stroke")

                condition_str = ", ".join(conditions) if conditions else "None"
                # ---------------------------

                new_member = {
                    "id": member_id or f"NEW{len(fetch_members())+1:03d}",
                    "desynpuf_id": desynpuf_id,
                    "gmail": email,
                    "age": age,
                    "gender": 1 if gender == "Male" else 0,
                    "condition": condition_str,
                    "tier": "Unknown",
                    "risk30": 0.0,
                    "risk60": 0.0,
                    "risk90": 0.0,
                    "claims": claims,
                    "cholesterol": cholesterol,
                    "hba1c": hba1c,
                    "glucose": glucose,
                    "bmi": bmi,
                    "parta": int(parta),
                    "partb": int(partb),
                    "hmo": int(hmo),
                    "partd": int(partd),
                    "renal_disease": int(renal),
                    "alzheimers": int(alzheimer),
                    "heartfailure": int(heartfailure),
                    "cancer": int(cancer),
                    "pulmonary": int(pulmonary),
                    "osteoporosis": int(osteoporosis),
                    "rheumatoid": int(rheumatoid),
                    "stroke": int(stroke),
                    "bp_s": bp_s,
                    "in_adm": in_adm,
                    "out_visits": out_visits,
                    "ed_visits": ed_visits,
                    "te_out": te_out,
                    "te_car": te_car,
                    "rx_adh": rx_adh
                }

                pred = get_risk_prediction(new_member, use_cache=False)

                if isinstance(pred, dict):
                    new_member["risk30"] = pred.get("risk_30d", 0.0)
                    new_member["risk60"] = pred.get("risk_60d", 0.0)
                    new_member["risk90"] = pred.get("risk_90d", 0.0)
                    new_member["tier"] = pred.get("risk_label", "Unknown")
                    pred_display = f"{new_member['tier']} | 30d={int(new_member['risk30']*100)}% 60d={int(new_member['risk60']*100)}% 90d={int(new_member['risk90']*100)}%"
                else:
                    new_member["tier"] = new_member.get("tier", "Unknown")
                    pred_display = str(pred)

                if "custom_members" not in st.session_state:
                    st.session_state["custom_members"] = []
                st.session_state["custom_members"].append(new_member)

                st.success(f"✅ Prediction complete! {pred_display}")
                st.session_state["page"] = "dashboard"
                st.rerun()
    

def coverage_selection_page():
    st.title("📂 Coverage Selection")
    if st.button("⬅ Back to Member Input"): st.session_state["page"]="member_input"; st.rerun()
    selected = st.multiselect("Coverage options", ["Inpatient","Outpatient","HMO","Payer paid"])
    scheme = st.radio("Insurance Scheme:", ["Basic","Premium"], index=None)
    if st.button("Save Coverage") and (selected and scheme): st.success(f"Saved {selected} | {scheme}")
    if st.button("➡ Proceed to Chronic Diseases"): st.session_state["page"]="chronic_diseases"; st.rerun()

def chronic_diseases_page():
    st.title("🧬 Chronic Diseases")
    if st.button("⬅ Back to Coverage Selection"): st.session_state["page"]="coverage_selection"; st.rerun()
    diseases = [
        "RENAL_DISEASE", "ALZHEIMER", "HEARTFAILURE", "CANCER",
        "PULMONARY", "DIABETES", "OSTEOPOROSIS", "RHEUMATOID", "STROKE"
    ]
    disease_responses = {}
    for d in diseases:
        disease_responses[d] = st.radio(f"{d} (Required)", ["Yes", "No"], index=None, key=f"dis_{d}")
    if st.button("✅ Save"):
        if all(resp is not None for resp in disease_responses.values()):
            st.success("Chronic diseases saved successfully.")
        else:
            st.error("Please answer all required disease fields.")
    if st.button("➡ Proceed to Expenditures"): st.session_state["page"]="expenditures_claims"; st.rerun()

def expenditures_claims_page():
    st.title("💰 Expenditures and Claims")
    col1,col2=st.columns(2)
    if col1.button("⬅ Back to Chronic"): st.session_state["page"]="chronic_diseases"; st.rerun()
    if col2.button("⬅ Back to Dashboard"): st.session_state["page"]="dashboard"; st.rerun()
    inpatient=st.number_input("Inpatient Expenditure",0)
    outpatient=st.number_input("Outpatient Expenditure",0)
    claims=st.number_input("Carrier Claims",0)
    if st.button("✅ Submit"): st.success(f"Submitted: Inpatient {inpatient}, Outpatient {outpatient}, Claims {claims}")

def database_analysis_page():
    import pandas as pd
    import requests
    import streamlit as st

    API_URL = "http://127.0.0.1:8000/predict"

    # Back to dashboard button added here
    if st.button("⬅ Back to Dashboard"):
        st.session_state["page"] = "dashboard"
        st.rerun()

    def get_risk_prediction(member):
        payload = {
            "AGE": int(member["AGE"]),
            "GENDER": int(member["GENDER"]),
            "RENAL_DISEASE": int(member["RENAL_DISEASE"]),
            "PARTA": int(member["PARTA"]),
            "PARTB": int(member["PARTB"]),
            "HMO": int(member["HMO"]),
            "PARTD": int(member["PARTD"]),
            "ALZHEIMER": int(member["ALZHEIMER"]),
            "HEARTFAILURE": int(member["HEARTFAILURE"]),
            "CANCER": int(member["CANCER"]),
            "PULMONARY": int(member["PULMONARY"]),
            "OSTEOPOROSIS": int(member["OSTEOPOROSIS"]),
            "RHEUMATOID": int(member["RHEUMATOID"]),
            "STROKE": int(member["STROKE"]),
            "TE_OUT": float(member["TE_OUT"]),
            "TE_CAR": float(member["TE_CAR"]),
            "TOTAL_CLAIMS_COST": float(member["TOTAL_CLAIMS_COST"]),
            "IN_ADM": int(member["IN_ADM"]),
            "OUT_VISITS": int(member["OUT_VISITS"]),
            "BMI": float(member["BMI"]),
            "BP_S": float(member["BP_S"]),
            "GLUCOSE": float(member["GLUCOSE"]),
            "HbA1c": float(member["HbA1c"]),
            "CHOLESTEROL": float(member["CHOLESTEROL"]),
            "ED_VISITS": int(member["ED_VISITS"]),
            "COMOR_COUNT": int(member["COMOR_COUNT"]),
            "RX_ADH": float(member["RX_ADH"])
        }
        try:
            res = requests.post(API_URL, json=payload)
            if res.status_code == 200:
                return res.json()["risk_label"]
            else:
                return f"⚠️ Error {res.status_code}"
        except Exception as e:
            return f"❌ Connection error: {e}"

    @st.cache_data
    def load_data():
        return pd.read_csv("training_data .csv")   # ⚠️ fix space in filename

    df = load_data()

    st.title("🩺 Patient Risk Dashboard")
    page_size = 10
    total_pages = (len(df) // page_size) + 1

    page = st.number_input("Page", 1, total_pages, 1)
    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    page_df = df.iloc[start_idx:end_idx].copy()

    st.subheader(f"Members (Page {page}/{total_pages})")
    page_df["Predicted_Risk"] = page_df.apply(get_risk_prediction, axis=1)

    st.dataframe(
        page_df[
            ["AGE", "GENDER", "TOTAL_CLAIMS_COST", "IN_ADM", "OUT_VISITS", "Predicted_Risk"]
        ]
    )

    st.subheader("🔍 Check individual member")
    member_idx = st.selectbox("Select Member Index", page_df.index)

    if st.button("Predict Risk for Member"):
        member = page_df.loc[member_idx]
        risk = get_risk_prediction(member)
        st.success(f"Predicted Risk for this member: **{risk}**")
    if st.sidebar.button("🏥 Database Analysis"):
        st.session_state["page"] = "database_analysis"
        st.rerun()


# ------------------- ROUTER -------------------
if st.session_state["page"]=="dashboard": dashboard_page()
elif st.session_state["page"]=="member_input": member_input_page()
elif st.session_state["page"]=="coverage_selection": coverage_selection_page()
elif st.session_state["page"]=="chronic_diseases": chronic_diseases_page()
elif st.session_state["page"]=="expenditures_claims": expenditures_claims_page()
elif st.session_state["page"] == "database_analysis": database_analysis_page()
