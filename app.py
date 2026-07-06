from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_FILE = DATA_DIR / "credit_card_spending_analysis_dataset.xlsx"

app = Flask(__name__)


# -----------------------------
# Utility helpers
# -----------------------------
def find_excel_file() -> Path:
    """Find the Excel dataset inside the data folder."""
    if DEFAULT_FILE.exists():
        return DEFAULT_FILE
    files = sorted(DATA_DIR.glob("*.xlsx"))
    if not files:
        raise FileNotFoundError(
            "No Excel dataset found. Put credit_card_spending_analysis_dataset.xlsx inside the data folder."
        )
    return files[0]


def money(value: float | int | None) -> str:
    """Format Indian Rupee values in a clean dashboard style."""
    if value is None or pd.isna(value):
        return "₹0"
    value = float(value)
    if abs(value) >= 1_00_00_000:
        return f"₹{value / 1_00_00_000:.2f} Cr"
    if abs(value) >= 1_00_000:
        return f"₹{value / 1_00_000:.2f} L"
    if abs(value) >= 1_000:
        return f"₹{value / 1_000:.1f} K"
    return f"₹{value:,.0f}"


def number(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "0"
    return f"{float(value):,.0f}"


def pct(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "0%"
    return f"{float(value):.1f}%"


def clean_value(value: Any) -> Any:
    """Convert numpy/pandas values to JSON-friendly Python values."""
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%d %b %Y")
    return value


# -----------------------------
# Data loading and preparation
# -----------------------------
@lru_cache(maxsize=1)
def load_transactions() -> pd.DataFrame:
    """Load and clean transaction data from the uploaded Excel file."""
    file_path = find_excel_file()
    df = pd.read_excel(file_path, sheet_name="Transactions", engine="openpyxl")

    # Standardize column names just in case Excel has spaces.
    df.columns = [str(col).strip().replace(" ", "_") for col in df.columns]

    # Numeric columns used in the dashboard.
    numeric_cols = [
        "Amount_INR",
        "Cashback_INR",
        "Reward_Points",
        "Credit_Limit_INR",
        "Utilization_Pct",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Convert Excel serial dates or normal dates into pandas datetime.
    if "Transaction_Date" in df.columns:
        if pd.api.types.is_numeric_dtype(df["Transaction_Date"]):
            df["Transaction_Date"] = pd.to_datetime(
                df["Transaction_Date"], unit="D", origin="1899-12-30", errors="coerce"
            )
        else:
            df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"], errors="coerce")

    # Build Month and Month_Date safely for correct sorting in charts.
    if "Transaction_Date" in df.columns:
        df["Month_Date"] = df["Transaction_Date"].dt.to_period("M").dt.to_timestamp()
        df["Month"] = df["Month_Date"].dt.strftime("%b-%Y")
    elif "Month" in df.columns:
        df["Month_Date"] = pd.to_datetime("01-" + df["Month"].astype(str), errors="coerce")
    else:
        df["Month"] = "Unknown"
        df["Month_Date"] = pd.NaT

    # Fill missing categorical values so filters do not break.
    categorical_cols = [
        "Card_Type",
        "Merchant",
        "Category",
        "City",
        "Payment_Channel",
        "International_Txn",
        "Payment_Status",
        "Risk_Flag",
        "Age_Group",
        "Gender",
        "Weekday",
    ]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)

    return df


def get_filter_options(df: pd.DataFrame) -> Dict[str, List[str]]:
    fields = ["Category", "City", "Card_Type", "Payment_Channel", "Risk_Flag", "Gender", "Payment_Status"]
    return {field: sorted(df[field].dropna().unique().tolist()) for field in fields if field in df.columns}


def apply_filters(df: pd.DataFrame, args: Dict[str, str]) -> pd.DataFrame:
    filtered = df.copy()
    mapping = {
        "category": "Category",
        "city": "City",
        "card_type": "Card_Type",
        "payment_channel": "Payment_Channel",
        "risk_flag": "Risk_Flag",
        "gender": "Gender",
        "payment_status": "Payment_Status",
    }

    for query_key, column in mapping.items():
        value = args.get(query_key, "").strip()
        if value and value.lower() != "all" and column in filtered.columns:
            filtered = filtered[filtered[column] == value]

    search_text = args.get("search", "").strip().lower()
    if search_text:
        searchable_columns = [
            "Transaction_ID",
            "Customer_ID",
            "Merchant",
            "Category",
            "City",
            "Card_Type",
            "Payment_Channel",
            "Payment_Status",
            "Risk_Flag",
        ]
        available_cols = [col for col in searchable_columns if col in filtered.columns]
        mask = filtered[available_cols].astype(str).apply(
            lambda row: search_text in " ".join(row).lower(), axis=1
        )
        filtered = filtered[mask]

    return filtered


def top_group(df: pd.DataFrame, group_col: str, value_col: str = "Amount_INR", limit: int = 10) -> Dict[str, List[Any]]:
    if df.empty or group_col not in df.columns or value_col not in df.columns:
        return {"labels": [], "values": []}
    data = (
        df.groupby(group_col, as_index=False)[value_col]
        .sum()
        .sort_values(value_col, ascending=False)
        .head(limit)
    )
    return {
        "labels": data[group_col].astype(str).tolist(),
        "values": [round(float(v), 2) for v in data[value_col].tolist()],
    }


def count_group(df: pd.DataFrame, group_col: str, limit: int = 10) -> Dict[str, List[Any]]:
    if df.empty or group_col not in df.columns:
        return {"labels": [], "values": []}
    data = df[group_col].value_counts().head(limit)
    return {"labels": data.index.astype(str).tolist(), "values": [int(v) for v in data.values]}


def build_dashboard(df: pd.DataFrame) -> Dict[str, Any]:
    total_transactions = len(df)
    total_spend = float(df["Amount_INR"].sum()) if "Amount_INR" in df.columns else 0
    avg_transaction = float(df["Amount_INR"].mean()) if total_transactions and "Amount_INR" in df.columns else 0
    highest_transaction = float(df["Amount_INR"].max()) if total_transactions and "Amount_INR" in df.columns else 0
    total_cashback = float(df["Cashback_INR"].sum()) if "Cashback_INR" in df.columns else 0
    total_rewards = float(df["Reward_Points"].sum()) if "Reward_Points" in df.columns else 0
    high_risk_count = int((df["Risk_Flag"].str.lower() == "high").sum()) if "Risk_Flag" in df.columns else 0
    overdue_count = int((df["Payment_Status"].str.lower() == "overdue").sum()) if "Payment_Status" in df.columns else 0

    if not df.empty and "Month_Date" in df.columns:
        monthly = (
            df.groupby(["Month_Date", "Month"], as_index=False)
            .agg(Transactions=("Transaction_ID", "count"), Spend_INR=("Amount_INR", "sum"), Cashback_INR=("Cashback_INR", "sum"))
            .sort_values("Month_Date")
        )
    else:
        monthly = pd.DataFrame(columns=["Month", "Transactions", "Spend_INR", "Cashback_INR"])

    risk_order = ["Low", "Medium", "High"]
    risk_counts = df["Risk_Flag"].value_counts().reindex(risk_order).dropna() if "Risk_Flag" in df.columns else pd.Series(dtype=int)

    category_stats = (
        df.groupby("Category", as_index=False)
        .agg(Transactions=("Transaction_ID", "count"), Spend_INR=("Amount_INR", "sum"), Avg_Txn_INR=("Amount_INR", "mean"))
        .sort_values("Spend_INR", ascending=False)
        .head(8)
        if not df.empty and "Category" in df.columns
        else pd.DataFrame(columns=["Category", "Transactions", "Spend_INR", "Avg_Txn_INR"])
    )

    recent_columns = [
        "Transaction_ID",
        "Customer_ID",
        "Transaction_Date",
        "Card_Type",
        "Merchant",
        "Category",
        "City",
        "Payment_Channel",
        "Amount_INR",
        "Cashback_INR",
        "Payment_Status",
        "Risk_Flag",
    ]
    available_recent_cols = [col for col in recent_columns if col in df.columns]
    recent_df = df.sort_values("Transaction_Date", ascending=False, na_position="last").head(150)[available_recent_cols].copy()
    if "Transaction_Date" in recent_df.columns:
        recent_df["Transaction_Date"] = recent_df["Transaction_Date"].dt.strftime("%d %b %Y")

    transactions = [
        {key: clean_value(value) for key, value in row.items()}
        for row in recent_df.to_dict(orient="records")
    ]

    return {
        "cards": [
            {"label": "Total Transactions", "value": number(total_transactions), "hint": "Filtered records", "icon": "💳"},
            {"label": "Total Spend", "value": money(total_spend), "hint": "Amount in INR", "icon": "₹"},
            {"label": "Average Transaction", "value": money(avg_transaction), "hint": "Spend per transaction", "icon": "📊"},
            {"label": "Highest Transaction", "value": money(highest_transaction), "hint": "Maximum single spend", "icon": "🚀"},
            {"label": "Total Cashback", "value": money(total_cashback), "hint": "Reward savings", "icon": "🎁"},
            {"label": "Reward Points", "value": number(total_rewards), "hint": "Total points earned", "icon": "⭐"},
            {"label": "High Risk", "value": number(high_risk_count), "hint": "Risk flag = High", "icon": "⚠️"},
            {"label": "Overdue", "value": number(overdue_count), "hint": "Payment status overdue", "icon": "⏰"},
        ],
        "charts": {
            "monthly_spend": {
                "labels": monthly["Month"].astype(str).tolist(),
                "spend": [round(float(v), 2) for v in monthly["Spend_INR"].tolist()],
                "transactions": [int(v) for v in monthly["Transactions"].tolist()],
                "cashback": [round(float(v), 2) for v in monthly["Cashback_INR"].tolist()],
            },
            "category_spend": top_group(df, "Category"),
            "payment_channel": top_group(df, "Payment_Channel"),
            "city_spend": top_group(df, "City"),
            "card_type": top_group(df, "Card_Type"),
            "risk": {"labels": risk_counts.index.astype(str).tolist(), "values": [int(v) for v in risk_counts.values]},
            "gender": count_group(df, "Gender"),
            "weekday": top_group(df, "Weekday"),
        },
        "category_stats": [
            {
                "Category": row["Category"],
                "Transactions": int(row["Transactions"]),
                "Spend_INR": money(row["Spend_INR"]),
                "Avg_Txn_INR": money(row["Avg_Txn_INR"]),
            }
            for row in category_stats.to_dict(orient="records")
        ],
        "transactions": transactions,
        "transaction_count": total_transactions,
        "total_spend_raw": round(total_spend, 2),
    }


# -----------------------------
# Flask routes
# -----------------------------
@app.route("/")
def index():
    all_df = load_transactions()
    filtered_df = apply_filters(all_df, request.args)
    dashboard = build_dashboard(filtered_df)
    filters = get_filter_options(all_df)
    selected = {key: request.args.get(key, "all") for key in [
        "category", "city", "card_type", "payment_channel", "risk_flag", "gender", "payment_status", "search"
    ]}

    return render_template(
        "index.html",
        dashboard=dashboard,
        filters=filters,
        selected=selected,
        chart_data=json.dumps(dashboard["charts"]),
    )


@app.route("/api/summary")
def api_summary():
    all_df = load_transactions()
    filtered_df = apply_filters(all_df, request.args)
    return jsonify(build_dashboard(filtered_df))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "dataset": str(find_excel_file().name), "rows": len(load_transactions())})


if __name__ == "__main__":
    print("Starting Credit Card Spending Dashboard...")
    print("Open this URL in your browser: http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
