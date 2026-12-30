import os
import re
import unicodedata
import ssl
import html
import json
import time
import inspect
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
try:
    from streamlit_sortables import sort_items as _sort_items
except ImportError:
    _sort_items = None
from strategy import (
    DAY_TRADE_BROKERS,
    build_z_tooltip_html,
    simulate_swing_backtest,
    extract_swing_status,
)
from data_engine import (
    DB_DIR,
    SCENARIO_MATRIX,
    STRATEGY_PARAMS,
    SCORE_MODEL_VERSION,
    GEMINI_MODEL_OPTIONS,
    DEFAULT_GEMINI_MODEL,
    check_chip_completeness,
    update_stock_database,
    analyze_main_force,
    compute_daily_health_scores,
    delete_stock_database,
    calculate_main_force_cost,
    fetch_stock_name,
    load_stock_order,
    save_stock_order,
    sync_files_to_github_batch,
)
from scanner import (
    load_market_top10,
    run_market_top10_scan,
    delete_market_top10_date,
    load_concept_cache,
)

TW_TZ = timezone(timedelta(hours=8))

st.set_page_config(page_title="台股主力分點吃貨／出貨追蹤系統", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 2.2rem !important; }
.hero-panel { display: grid; grid-template-columns: 215px 1fr; gap: 18px; background-color: #161b26; border: 1px solid #2e374b; border-radius: 10px; padding: 14px 18px; margin-top: 6px; margin-bottom: 12px; align-items: stretch; }
@media (max-width: 1120px) { .hero-panel { grid-template-columns: 1fr; } .hero-left-col { border-right: none !important; border-bottom: 1px solid #2d364a; padding-right: 0 !important; padding-bottom: 12px; } }
.hero-bull { border-left: 5px solid #ef5350; background: linear-gradient(90deg, rgba(239, 83, 80, 0.10) 0%, #161b26 35%); }
.hero-bear { border-left: 5px solid #26a69a; background: linear-gradient(90deg, rgba(38, 166, 154, 0.10) 0%, #161b26 35%); }
.hero-neutral { border-left: 5px solid #64748b; background: linear-gradient(90deg, rgba(100, 116, 139, 0.10) 0%, #161b26 35%); }
.hero-left-col { border-right: 1px solid #2d364a; padding-right: 16px; display: flex; flex-direction: column; justify-content: space-between; gap: 10px; }
.hero-score-box { padding-bottom: 10px; border-bottom: 1px solid #263044; }
.hero-score-label { font-size: 0.82rem; color: #9aa4b2; display: flex; align-items: center; gap: 4px; margin-bottom: 4px; }
.score-val { font-size: 2.0rem; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.15; }
.score-bar-bg { width: 100%; height: 7px; background-color: #273043; border-radius: 4px; margin: 7px 0 6px 0; overflow: hidden; }
.score-bar-fill { height: 100%; border-radius: 4px; }
.hero-score-sub { font-size: 0.8rem; color: #cbd5e1; font-weight: 600; }
.hero-body-title { font-size: 1.02rem; font-weight: 700; color: #f8fafc; margin-bottom: 5px; }
.hero-body-desc { font-size: 0.85rem; color: #cbd5e1; line-height: 1.5; }
.hero-body-action { font-size: 0.85rem; color: #fde68a; margin-top: 6px; line-height: 1.48; }
.hero-price-box { display: flex; flex-direction: column; justify-content: center; gap: 4px; font-variant-numeric: tabular-nums; }
.hero-price-lbl { font-size: 0.78rem; color: #94a3b8; }
.hero-price-val { font-size: 1.42rem; font-weight: 800; color: #f8fafc; line-height: 1.18; }
.hero-price-sub { font-size: 0.79rem; color: #94a3b8; line-height: 1.4; }
.swing-pill { display: inline-flex; align-items: center; gap: 5px; font-size: 0.78rem; font-weight: 700; padding: 4px 10px; border-radius: 6px; margin-top: 4px; width: fit-content; border: 1px solid transparent; }
.swing-bull { background-color: rgba(239, 83, 80, 0.16); border-color: rgba(239, 83, 80, 0.45); color: #fca5a5; }
.swing-bear { background-color: rgba(38, 166, 154, 0.16); border-color: rgba(38, 166, 154, 0.45); color: #80cbc4; }
.swing-warn { background-color: rgba(245, 158, 11, 0.18); border-color: rgba(245, 158, 11, 0.52); color: #fde68a; }
.swing-info { background-color: rgba(148, 163, 184, 0.14); border-color: rgba(148, 163, 184, 0.35); color: #cbd5e1; }
.score-breakdown-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: 7px; font-size: 0.75rem; font-variant-numeric: tabular-nums; color: #94a3b8; }
.sb-pill { background-color: #111622; border: 1px solid #283247; border-radius: 5px; padding: 2px 7px; }
.sb-pill-sub { color: #a8b5c8; margin-left: 3px; font-size: 0.72rem; }
.trust-bar { background-color: #181d28; border: 1px solid #2f3b52; border-left: 4px solid #38bdf8; border-radius: 8px; padding: 10px 14px; margin-top: 10px; margin-bottom: 6px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; color: #e2e8f0; }
.trust-title { font-weight: 700; font-size: 0.9rem; color: #f8fafc; display: inline-flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.trust-tag { font-size: 0.74rem; color: #cbd5e1; background-color: #232a3b; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
.trust-metrics-wrap { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; font-variant-numeric: tabular-nums; }
.trust-primary { display: inline-flex; align-items: center; gap: 10px; background-color: #111622; border: 1px solid #2b354b; border-radius: 6px; padding: 4px 10px; font-size: 0.92rem; }
.trust-secondary { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 11px; font-size: 0.8rem; color: #94a3b8; }
.trust-lbl { color: #94a3b8; font-size: 0.78rem; margin-right: 3px; }
.aux-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 6px; }
.aux-card { background-color: #161b26; border: 1px solid #2a3347; border-radius: 8px; padding: 10px 13px; font-variant-numeric: tabular-nums; }
.aux-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; gap: 6px; }
.aux-title { font-size: 0.82rem; font-weight: 700; color: #cbd5e1; display: inline-flex; align-items: center; white-space: nowrap; }
.aux-badge { font-size: 0.72rem; font-weight: 700; padding: 2px 7px; border-radius: 4px; white-space: nowrap; }
.aux-main { font-size: 1.03rem; font-weight: 700; color: #f8fafc; line-height: 1.35; }
.aux-sub { font-size: 0.78rem; color: #94a3b8; margin-top: 4px; line-height: 1.4; }
.conc-panel { background-color: #161a23; border: 1px solid #2d3548; border-radius: 10px; padding: 12px 16px; margin-top: 10px; margin-bottom: 10px; }
.conc-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; margin-bottom: 9px; gap: 8px; }
.conc-title { font-size: 0.9rem; font-weight: 700; color: #e2e8f0; display: inline-flex; align-items: center; flex-wrap: wrap; }
.conc-sub-tag { font-size: 0.76rem; color: #94a3b8; background-color: #232938; padding: 2px 8px; border-radius: 4px; margin-left: 8px; font-weight: 400; }
.conc-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.conc-box { background-color: #1e2330; border: 1px solid #2e374b; border-radius: 8px; padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.conc-box-left { display: flex; flex-direction: column; }
.conc-period { font-size: 0.79rem; color: #94a3b8; margin-bottom: 2px; }
.conc-val-row { display: flex; align-items: baseline; gap: 8px; }
.conc-val { font-size: 1.15rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.conc-z { font-size: 0.78rem; font-weight: 600; padding: 1px 6px; border-radius: 4px; background-color: #252d3f; font-variant-numeric: tabular-nums; }
.conc-z-pending { font-size: 0.71rem; color: #64748b; padding: 1px 5px; border-radius: 4px; background-color: rgba(100, 116, 139, 0.14); }
.conc-badge { font-size: 0.77rem; font-weight: 600; padding: 3px 8px; border-radius: 5px; white-space: nowrap; }
.badge-row { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 8px; }
.res-badge { display: inline-flex; align-items: center; gap: 4px; font-size: 0.77rem; font-weight: 600; padding: 3px 9px; border-radius: 999px; border: 1px solid transparent; cursor: help; }
.res-bull { background-color: rgba(239, 83, 80, 0.16); border-color: rgba(239, 83, 80, 0.4); color: #fca5a5; }
.res-bear { background-color: rgba(38, 166, 154, 0.16); border-color: rgba(38, 166, 154, 0.4); color: #80cbc4; }
.res-warn { background-color: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.45); color: #fcd34d; }
.res-orange { background-color: rgba(251, 146, 60, 0.20); border-color: rgba(251, 146, 60, 0.65); color: #fdba74; font-weight: 700; }
.res-info { background-color: rgba(148, 163, 184, 0.14); border-color: rgba(148, 163, 184, 0.35); color: #cbd5e1; }
.mf-panel { background-color: #161b26; border: 1px solid #2d364a; border-radius: 10px; padding: 12px 16px; margin-top: 4px; margin-bottom: 8px; overflow: visible; }
.mf-panel-head { display: grid; grid-template-columns: 1fr 515px; align-items: center; gap: 10px; padding-bottom: 8px; border-bottom: 1px solid #263044; }
@media (max-width: 1120px) { .mf-panel-head { grid-template-columns: 1fr; gap: 5px; } }
.mf-panel-head + .mf-panel-head { padding-top: 8px; }
.mf-panel-status { font-size: 0.94rem; font-weight: 700; color: #f8fafc; display: inline-flex; align-items: center; flex-wrap: wrap; gap: 4px; }
.mf-panel-stats { font-size: 0.8rem; color: #cbd5e1; display: inline-flex; flex-wrap: wrap; align-items: center; gap: 5px; font-variant-numeric: tabular-nums; }
.mf-meta-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 0.8rem; color: #94a3b8; margin: 7px 0 6px 0; font-variant-numeric: tabular-nums; }
.mf-meta-pill { background-color: #111622; border: 1px solid #283247; border-radius: 5px; padding: 2px 8px; color: #cbd5e1; }
.mf-list { margin: 2px 0 4px 4px; overflow: visible; }
.mf-row { display: grid; grid-template-columns: 205px 136px 128px 110px 124px 124px 86px 128px; align-items: center; padding: 5px 0; font-size: 0.88rem; font-variant-numeric: tabular-nums; white-space: nowrap; color: #e2e8f0; border-bottom: 1px dashed rgba(51, 65, 85, 0.45); }
.mf-row-7col { grid-template-columns: 215px 142px 118px 132px 132px 92px 134px; }
.mf-row:last-child { border-bottom: none; }
.mf-name { font-weight: 700; color: #f8fafc; padding-right: 8px; display: inline-flex; align-items: center; gap: 4px; }
.mf-tag-pill { font-size: 0.7rem; font-weight: 600; padding: 1px 5px; border-radius: 4px; background-color: rgba(251, 191, 36, 0.16); color: #fcd34d; }
.mf-cell { display: flex; justify-content: space-between; align-items: center; padding: 0 9px; border-left: 1px solid #334155; }
.mf-lbl { color: #94a3b8; font-size: 0.8rem; margin-right: 5px; display: inline-flex; align-items: center; }
.smart-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; margin: 10px 0 4px 0; }
.smart-panel { background-color: #161b26; border: 1px solid #2b3448; border-radius: 8px; padding: 10px 13px; }
.smart-title { font-size: 0.84rem; font-weight: 700; color: #e2e8f0; margin-bottom: 5px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; }
.smart-summary { font-size: 0.78rem; color: #cbd5e1; background-color: #111622; border: 1px solid #263044; border-radius: 5px; padding: 4px 9px; margin-bottom: 7px; font-variant-numeric: tabular-nums; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; }
.resonance-row td { background-color: rgba(245, 158, 11, 0.14) !important; border-top-color: rgba(245, 158, 11, 0.35) !important; }
.resonance-row td:first-child { border-left: 3px solid #f59e0b; }
.res-pill-gold { display: inline-block; font-size: 0.68rem; font-weight: 700; padding: 1px 6px; border-radius: 4px; background: rgba(245, 158, 11, 0.22); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.55); margin-left: 6px; vertical-align: middle; }
.bt-panel { background-color: #161b26; border: 1px solid #2d364a; border-radius: 10px; padding: 13px 16px; margin-top: 6px; margin-bottom: 10px; }
.bt-sub-title { font-size: 0.87rem; font-weight: 700; color: #f1f5f9; margin: 14px 0 8px 0; }
.bt-verdict { background-color: #111622; border: 1px solid #293349; border-left: 3px solid #f59e0b; border-radius: 6px; padding: 8px 12px; font-size: 0.83rem; color: #e2e8f0; margin-bottom: 10px; line-height: 1.5; }
.bt-signal-strip { background-color: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 6px; padding: 7px 12px; font-size: 0.82rem; color: #e2e8f0; margin-bottom: 10px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
.bt-table { width: 100%; border-collapse: collapse; font-size: 0.81rem; font-variant-numeric: tabular-nums; background-color: #121722; border-radius: 7px; overflow: hidden; }
.bt-table th { background-color: #1f2636; color: #cbd5e1; padding: 8px 9px; text-align: right; font-weight: 600; white-space: nowrap; }
.bt-table th:first-child { text-align: left; }
.bt-table td { padding: 8px 9px; border-top: 1px solid #232b3d; text-align: right; color: #e2e8f0; white-space: nowrap; }
.bt-table td:first-child { text-align: left; font-weight: 700; }
.bt-table-main th:last-child, .bt-table-main td:last-child { text-align: left; font-size: 0.77rem; }
.bt-row-highlight td { background-color: rgba(245, 158, 11, 0.08); }
.bt-row-bh td { background-color: rgba(56, 189, 248, 0.06); border-top: 1px solid #334155; color: #cbd5e1; }
.bt-note { font-size: 0.75rem; color: #94a3b8; margin-top: 8px; line-height: 1.5; }
.trade-table { width: 100%; border-collapse: collapse; font-size: 0.8rem; font-variant-numeric: tabular-nums; background-color: #121722; border-radius: 7px; overflow: hidden; }
.trade-table th { background-color: #1f2636; color: #cbd5e1; padding: 7px 9px; text-align: right; font-weight: 600; white-space: nowrap; }
.trade-table th:nth-child(1), .trade-table th:nth-child(2), .trade-table th:nth-child(3), .trade-table th:nth-child(6), .trade-table th:last-child { text-align: left; }
.trade-table td { padding: 7px 9px; border-top: 1px solid #232b3d; text-align: right; color: #e2e8f0; white-space: nowrap; }
.trade-table td:nth-child(1), .trade-table td:nth-child(2), .trade-table td:nth-child(3), .trade-table td:nth-child(6), .trade-table td:last-child { text-align: left; }
.trade-row-open td { background-color: rgba(251, 191, 36, 0.08); }
.tip-wrap { position: relative; display: inline-flex; align-items: center; cursor: help; margin-left: 4px; color: #94a3b8; font-size: 0.85rem; font-weight: 400; }
.tip-wrap:hover { color: #f8fafc; }
.tip-box { visibility: hidden; opacity: 0; position: absolute; z-index: 99999; width: 340px; background-color: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 7px; padding: 10px 12px; font-size: 0.79rem; font-weight: 400; line-height: 1.55; white-space: normal; text-align: left; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.72); transition: opacity 0.15s ease; pointer-events: none; }
.tip-box-wide { width: 455px; }
.tip-wrap:hover .tip-box { visibility: visible; opacity: 1; }
.tip-right .tip-box { left: 140%; top: 50%; transform: translateY(-50%); }
.tip-left .tip-box { right: 140%; top: 50%; transform: translateY(-50%); }
.tip-down .tip-box { left: -10px; top: 145%; }
.tip-down-left .tip-box { right: -14px; top: 145%; }
.tip-mini-tbl { width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 0.76rem; }
.tip-mini-tbl th { background-color: #1e293b; color: #cbd5e1; padding: 4px 6px; text-align: left; border-bottom: 1px solid #334155; white-space: nowrap; }
.tip-mini-tbl td { padding: 5px 6px; border-bottom: 1px solid #1e293b; color: #e2e8f0; vertical-align: top; line-height: 1.4; }
.cost-banner { background-color: #1a2230; border-left: 4px solid #ff9100; border-radius: 6px; padding: 9px 14px; margin: 6px 0 10px 0; font-size: 0.89rem; color: #e2e8f0; }
.rank-table { width: 100%; border-collapse: collapse; font-size: 0.79rem; background-color: #161922; border-radius: 8px; overflow: hidden; }
.rank-table th { background-color: #222736; color: #cbd5e1; text-align: left; padding: 7px 7px; font-weight: 600; white-space: nowrap; }
.rank-table td { padding: 6px 7px; border-top: 1px solid #262c3d; color: #e2e8f0; font-variant-numeric: tabular-nums; white-space: nowrap; }
.matrix-table { width: 100%; border-collapse: collapse; font-size: 0.83rem; background-color: #141821; }
.matrix-table th { background-color: #1f2533; color: #cbd5e1; text-align: left; padding: 8px 10px; font-weight: 600; }
.matrix-table td { padding: 8px 10px; border-top: 1px solid #262e40; color: #cbd5e1; line-height: 1.5; vertical-align: top; }
.matrix-active-bull td { background-color: rgba(239, 83, 80, 0.14); color: #ffffff; border-top: 1px solid rgba(239, 83, 80, 0.45); border-bottom: 1px solid rgba(239, 83, 80, 0.45); }
.matrix-active-bear td { background-color: rgba(38, 166, 154, 0.14); color: #ffffff; border-top: 1px solid rgba(38, 166, 154, 0.45); border-bottom: 1px solid rgba(38, 166, 154, 0.45); }
.matrix-active-neutral td { background-color: rgba(245, 158, 11, 0.13); color: #ffffff; border-top: 1px solid rgba(245, 158, 11, 0.45); border-bottom: 1px solid rgba(245, 158, 11, 0.45); }
.sidebar-help-box { background-color: #1a1f2b; border: 1px solid #2d3548; border-radius: 6px; padding: 7px 10px; font-size: 0.78rem; color: #94a3b8; line-height: 1.5; margin-bottom: 8px; }
.sidebar-alert-box { background-color: rgba(245, 158, 11, 0.10); border: 1px solid rgba(245, 158, 11, 0.45); border-left: 3px solid #f59e0b; border-radius: 7px; padding: 7px 10px; margin: 2px 0 8px 0; font-size: 0.79rem; color: #e2e8f0; line-height: 1.5; }
.sidebar-alert-title { font-weight: 700; color: #fde68a; margin-bottom: 3px; font-size: 0.8rem; }
.sidebar-alert-row { padding: 1px 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.snap-bar-label { font-size: 0.82rem; color: #94a3b8; padding-top: 8px; font-weight: 600; line-height: 1.4; }
[data-testid="stMarkdownContainer"]:has(.snap-bar-label) { margin-bottom: 0 !important; }
/* 主畫面與圖表標題玩股網技術分析連結 */
.stk-wantgoo-link {
    color: #f8fafc !important;
    text-decoration: none !important;
    border-bottom: 1.5px dashed rgba(148, 163, 184, 0.55);
    transition: color 0.15s ease, border-color 0.15s ease;
}
.stk-wantgoo-link:hover {
    color: #38bdf8 !important;
    border-bottom-color: #38bdf8;
}
/* 左側已存個股清單：波段色點＋股名置左、近3日分數變化全靠右對齊、選中冰藍框、明日訊號琥珀框 */
section[data-testid="stSidebar"] [class*="st-key-sel_"] button {
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    width: 100% !important;
    text-align: left !important;
    padding-left: 9px !important;
    padding-right: 10px !important;
    font-variant-numeric: tabular-nums;
}
section[data-testid="stSidebar"] [class*="st-key-sel_pending_buy_"] button {
    border-color: rgba(239, 83, 80, 0.72) !important;
    background-color: rgba(239, 83, 80, 0.10) !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_pending_sell_"] button,
section[data-testid="stSidebar"] [class*="st-key-sel_pending_"] button {
    border-color: rgba(245, 158, 11, 0.70) !important;
    background-color: rgba(245, 158, 11, 0.09) !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_active_"] button {
    background-color: rgba(56, 189, 248, 0.16) !important;
    border-color: #38bdf8 !important;
    border-left: 4px solid #38bdf8 !important;
    padding-left: 6px !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_active_pending_buy_"] button {
    background-color: rgba(56, 189, 248, 0.16) !important;
    border-color: #ef5350 !important;
    border-left: 4px solid #38bdf8 !important;
    padding-left: 6px !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_active_pending_sell_"] button,
section[data-testid="stSidebar"] [class*="st-key-sel_active_pending_"] button {
    background-color: rgba(56, 189, 248, 0.16) !important;
    border-color: #f59e0b !important;
    border-left: 4px solid #38bdf8 !important;
    padding-left: 6px !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_active_"] button:hover {
    background-color: rgba(56, 189, 248, 0.22) !important;
    border-color: #7dd3fc !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_"] button > *,
section[data-testid="stSidebar"] [class*="st-key-sel_"] button div,
section[data-testid="stSidebar"] [class*="st-key-sel_"] button [data-testid="stMarkdownContainer"] {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_"] button p {
    width: 100% !important;
    max-width: 100% !important;
    flex: 1 1 100% !important;
    min-width: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 6px !important;
    text-align: left !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    margin: 0 !important;
    font-size: 0.93rem !important;
    line-height: 1.35 !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_"] button em {
    font-style: normal !important;
    flex: 1 1 auto !important;
    min-width: 0 !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    white-space: nowrap !important;
    text-align: left !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_"] button strong {
    display: inline-block !important;
    flex: 0 0 auto !important;
    margin-left: auto !important;
    margin-right: 0 !important;
    padding-left: 6px !important;
    min-width: 0 !important;
    font-size: 0.87rem !important;
    font-variant-numeric: tabular-nums !important;
    letter-spacing: 0 !important;
    text-align: right !important;
    white-space: nowrap !important;
}
section[data-testid="stSidebar"] [class*="st-key-sel_"] button strong,
section[data-testid="stSidebar"] [class*="st-key-sel_"] button strong span {
    color: #fbbf24 !important;
}

/* 右側籌碼基準日按鈕：分數置於最左側 */
[class*="st-key-btn_snap_"] button {
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    padding-left: 12px !important;
    padding-right: 10px !important;
    font-variant-numeric: tabular-nums;
}
[class*="st-key-btn_snap_"] button > div {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    text-align: left !important;
}
[class*="st-key-btn_snap_"] button p {
    width: 100% !important;
    text-align: left !important;
    white-space: nowrap !important;
    margin: 0 !important;
}
[class*="st-key-btn_snap_"] button strong {
    display: inline-block;
    min-width: 1.9rem;
    margin-right: 0.5rem;
    text-align: left;
    color: #fbbf24 !important;
}
[class*="st-key-btn_snap_"] button[kind="primary"] strong,
[class*="st-key-btn_snap_"] button[data-testid="stBaseButton-primary"] strong {
    color: #fef08a !important;
}
/* AI 助理按鈕：科技藍紫漸層，與紅色基準日按鈕區隔 */
[class*="st-key-btn_open_ai_modal"] button {
    background: linear-gradient(135deg, #2563eb 0%, #6366f1 100%) !important;
    border: 1px solid #60a5fa !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 2px 10px rgba(59, 130, 246, 0.28);
    transition: all 0.18s ease;
}
[class*="st-key-btn_open_ai_modal"] button:hover {
    background: linear-gradient(135deg, #3b82f6 0%, #818cf8 100%) !important;
    border-color: #93c5fd !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.42);
}
[class*="st-key-btn_open_ai_modal"] button p {
    color: #ffffff !important;
    font-weight: 700 !important;
}
/* 全市場 Top 10 按鈕：琥珀金漸層配純白粗體字，與 AI 助理藍紫按鈕視覺區隔 */
[class*="st-key-btn_open_top10_modal"] button {
    background: linear-gradient(135deg, #b45309 0%, #d97706 100%) !important;
    border: 1px solid #f59e0b !important;
    color: #ffffff !important;
    font-weight: 800 !important;
    box-shadow: 0 2px 10px rgba(217, 119, 6, 0.30);
    transition: all 0.18s ease;
}
[class*="st-key-btn_open_top10_modal"] button:hover {
    background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%) !important;
    border-color: #fbbf24 !important;
    box-shadow: 0 4px 14px rgba(245, 158, 11, 0.44);
}
[class*="st-key-btn_open_top10_modal"] button p {
    color: #ffffff !important;
    font-weight: 800 !important;
}
/* 分數拆解與因子診斷明細表（捲動＋固定表頭） */
.diag-scroll { max-height: 540px; overflow-y: auto; overflow-x: auto; border: 1px solid #263044; border-radius: 8px; background-color: #121722; }
.diag-table { width: 100%; border-collapse: collapse; font-size: 0.78rem; font-variant-numeric: tabular-nums; background-color: #121722; }
.diag-table thead th { position: sticky; top: 0; z-index: 2; background-color: #1f2636; color: #cbd5e1; padding: 7px 8px; text-align: right; font-weight: 600; white-space: nowrap; border-bottom: 1px solid #334155; }
.diag-table thead th:first-child, .diag-table thead th:nth-last-child(2), .diag-table thead th:last-child { text-align: left; }
.diag-table td { padding: 6px 8px; border-top: 1px solid #222a3b; text-align: right; color: #e2e8f0; white-space: nowrap; }
.diag-table td:first-child, .diag-table td:nth-last-child(2), .diag-table td:last-child { text-align: left; }
.diag-row-sig td { background-color: rgba(245, 158, 11, 0.11); }
.diag-row-pending td { background-color: rgba(148, 163, 184, 0.08); color: #94a3b8; }
.tbl-scroll { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; border-radius: 7px; }
.tbl-scroll-hint { display: none; }

/* =====================================================================
   手機與平板自適應排版 (Mobile & Tablet Responsive Layout)
   ===================================================================== */
@media (max-width: 960px) {
    .aux-grid { grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .smart-grid { grid-template-columns: 1fr; gap: 10px; }
}

@media (max-width: 860px) {
    .mf-panel { padding: 10px 11px; }
    .mf-panel-status { display: block; font-size: 0.87rem; line-height: 1.48; }
    .mf-panel-stats { font-size: 0.76rem; }
    .mf-list { margin-left: 0; }
    .mf-row, .mf-row-7col {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 4px 8px;
        white-space: normal;
        padding: 8px 0;
    }
    .mf-name {
        grid-column: 1 / -1;
        padding-bottom: 4px;
        margin-bottom: 2px;
        border-bottom: 1px solid rgba(51, 65, 85, 0.38);
        font-size: 0.9rem;
    }
    .mf-cell {
        border-left: none;
        padding: 3px 6px;
        font-size: 0.8rem;
        background-color: rgba(17, 22, 34, 0.55);
        border-radius: 4px;
    }
    .mf-lbl { font-size: 0.74rem; }
}

@media (max-width: 768px) {
    .block-container { padding: 1.5rem 0.65rem 4.8rem 0.65rem !important; }
    div[data-testid="stDialog"] > div[role="dialog"] {
        width: 96vw !important;
        max-width: 96vw !important;
        padding: 0.9rem 0.7rem !important;
    }
    [data-baseweb="tab-list"] {
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        scrollbar-width: none;
        gap: 4px !important;
    }
    [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
    [data-baseweb="tab"] {
        font-size: 0.82rem !important;
        padding: 6px 10px !important;
        white-space: nowrap !important;
    }
    .conc-grid { grid-template-columns: 1fr; gap: 8px; }
    .conc-panel { padding: 10px 12px; }
    .conc-sub-tag { margin-left: 0; margin-top: 4px; display: inline-block; }
    .conc-val { font-size: 1.05rem; }
    .bt-panel { padding: 10px 11px; }
    .bt-table, .trade-table, .rank-table, .diag-table { font-size: 0.74rem; }
    .bt-table th, .bt-table td,
    .trade-table th, .trade-table td,
    .rank-table th, .rank-table td,
    .diag-table th, .diag-table td { padding: 5px 6px; }
    .diag-scroll { max-height: 400px; }
    .cost-banner { font-size: 0.81rem; padding: 8px 10px; line-height: 1.5; }
    .trust-bar { padding: 8px 10px; gap: 6px; }
    .trust-primary { font-size: 0.84rem; padding: 3px 8px; }
    .trust-secondary { font-size: 0.76rem; gap: 8px; }
    .tbl-scroll-hint {
        display: block;
        font-size: 0.71rem;
        color: #64748b;
        text-align: right;
        margin: 2px 2px 3px 0;
    }

    /* 5 大狀態判讀矩陣在手機改為直式卡片，免左右滑動即可完整閱讀 3 欄 */
    .matrix-table {
        min-width: 0 !important;
        width: 100% !important;
        font-size: 0.79rem;
        background-color: transparent;
    }
    .matrix-table thead { display: none; }
    .matrix-table tbody,
    .matrix-table tr,
    .matrix-table td {
        display: block;
        width: 100% !important;
        box-sizing: border-box;
    }
    .matrix-table tr {
        background-color: #141821;
        border: 1px solid #2b3448;
        border-radius: 8px;
        margin-bottom: 8px;
        overflow: hidden;
    }
    .matrix-table tr:last-child { margin-bottom: 0; }
    .matrix-table tr.matrix-active-bull {
        border: 1px solid rgba(239, 83, 80, 0.55);
        border-left: 4px solid #ef5350;
        background-color: rgba(239, 83, 80, 0.12);
    }
    .matrix-table tr.matrix-active-bear {
        border: 1px solid rgba(38, 166, 154, 0.55);
        border-left: 4px solid #26a69a;
        background-color: rgba(38, 166, 154, 0.12);
    }
    .matrix-table tr.matrix-active-neutral {
        border: 1px solid rgba(245, 158, 11, 0.55);
        border-left: 4px solid #f59e0b;
        background-color: rgba(245, 158, 11, 0.11);
    }
    .matrix-table tr.matrix-active-bull td,
    .matrix-table tr.matrix-active-bear td,
    .matrix-table tr.matrix-active-neutral td {
        background-color: transparent !important;
        border-bottom: none !important;
    }
    .matrix-table td {
        padding: 7px 10px;
        border-top: 1px solid rgba(38, 46, 64, 0.75) !important;
    }
    .matrix-table td:first-child {
        border-top: none !important;
        padding-bottom: 6px;
        font-size: 0.84rem;
    }
    .matrix-table td[data-label]::before {
        content: attr(data-label);
        display: block;
        font-size: 0.71rem;
        font-weight: 700;
        color: #94a3b8;
        margin-bottom: 2px;
    }
    .matrix-table td[data-label="🧭 籌碼解讀與觀察重點"] { color: #fde68a; }

    /* 手機版點擊 ⓘ 說明框改為底部浮動卡片，避免超出螢幕左右邊界 */
    .tip-box, .tip-box-wide {
        position: fixed !important;
        left: 3vw !important;
        right: 3vw !important;
        top: auto !important;
        bottom: 14px !important;
        transform: none !important;
        width: 94vw !important;
        max-width: 94vw !important;
        max-height: 68vh;
        overflow-y: auto;
        z-index: 999999 !important;
        box-shadow: 0 -4px 24px rgba(0, 0, 0, 0.85);
    }
}

@media (max-width: 640px) {
    .hero-panel { padding: 10px 12px; gap: 10px; }
    .hero-left-col {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        align-items: start;
    }
    .hero-score-box {
        border-bottom: none;
        border-right: 1px solid #263044;
        padding-bottom: 0;
        padding-right: 10px;
    }
    .score-val { font-size: 1.55rem; }
    .hero-price-val { font-size: 1.2rem; }
    .hero-body-title { font-size: 0.94rem; }
    .hero-body-desc, .hero-body-action { font-size: 0.81rem; }
    .snap-bar-label { padding: 2px 0 4px 0 !important; margin: 0 !important; font-size: 0.8rem; line-height: 1.4; }

    /* 主畫面多欄按鈕／核取方塊／參數框改為雙欄並排，避免單欄垂直拉得過長 */
    div[data-testid="stHorizontalBlock"] {
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 6px !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        flex: 1 1 calc(50% - 6px) !important;
        min-width: calc(50% - 6px) !important;
        width: auto !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has(.snap-bar-label) {
        flex: 1 1 100% !important;
        min-width: 100% !important;
        margin-bottom: 2px !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([data-testid="stMultiSelect"]),
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([data-testid="stSelectbox"]),
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([data-testid="stTextInput"]),
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([data-testid="stRadio"]),
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has(.rank-table) {
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    /* 長文字核取方塊（籌碼波段燈號）獨佔首列滿版，避免文字被截斷成省略號 */
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([class*="st-key-chk_show_health_regime"]) {
        flex: 1 1 100% !important;
        min-width: 100% !important;
        order: -1;
    }
    /* 隱藏桌面版純佔位空白欄（Streamlit 空欄內仍含空 stVerticalBlock，須以無 stElementContainer 判定） */
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:not(:has([data-testid="stElementContainer"])) {
        display: none !important;
    }
    /* 3 顆基準日按鈕與 3 顆副圖切換按鈕各自壓成單列 3 欄並排 */
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([class*="st-key-btn_snap_"]) {
        flex: 1 1 calc(33.33% - 6px) !important;
        min-width: calc(33.33% - 6px) !important;
    }
    [class*="st-key-btn_snap_"] button {
        padding-left: 6px !important;
        padding-right: 4px !important;
    }
    [class*="st-key-btn_snap_"] button p {
        font-size: 0.74rem !important;
    }
    [class*="st-key-btn_snap_"] button strong {
        min-width: 1.25rem !important;
        margin-right: 0.22rem !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:has([class*="st-key-btn_sub_"]) {
        flex: 1 1 calc(33.33% - 6px) !important;
        min-width: calc(33.33% - 6px) !important;
    }
    [class*="st-key-btn_sub_"] button {
        padding-left: 4px !important;
        padding-right: 4px !important;
    }
    [class*="st-key-btn_sub_"] button p {
        font-size: 0.74rem !important;
        white-space: nowrap !important;
    }

    /* 側邊欄個股列維持單行「個股按鈕 ＋ 右側刪除／上下移按鈕」 */
    section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important;
        gap: 4px !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
        flex: 1 1 auto !important;
        min-width: 0 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:not(:first-child) {
        flex: 0 0 38px !important;
        min-width: 38px !important;
        max-width: 38px !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has([class*="st-key-btn_update_all"]) > div[data-testid="stColumn"] {
        flex: 1 1 48% !important;
        min-width: 0 !important;
        max-width: none !important;
    }
    section[data-testid="stSidebar"] [class*="st-key-sel_"] button {
        padding-left: 7px !important;
        padding-right: 8px !important;
    }
    section[data-testid="stSidebar"] [class*="st-key-sel_"] button p {
        font-size: 0.86rem !important;
    }
    section[data-testid="stSidebar"] [class*="st-key-sel_"] button strong {
        font-size: 0.80rem !important;
    }
}

@media (max-width: 480px) {
    .aux-grid { grid-template-columns: 1fr; gap: 8px; }
}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# AI 助理：100% 封閉資料庫模式（基礎總覽 ＋ Python 確定性查表工具 ＋ temperature=0.0）
# =====================================================================
def get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            pass
    if not key and st.session_state.get("user_gemini_api_key"):
        key = str(st.session_state["user_gemini_api_key"]).strip()
    return key


def _strip_html(text: str) -> str:
    s = re.sub(r"<br\s*/?>", " ", str(text or ""), flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def _safe_num(val, digits: int | None = None):
    try:
        v = float(val)
        if pd.isna(v):
            return None
        if digits is None:
            return int(round(v))
        return round(v, digits)
    except Exception:
        return None



def _build_truncated_3d_trend(
    df_p: pd.DataFrame | None,
    df_h: pd.DataFrame | None,
    anchor_dt: str,
    sc_obj: dict | None = None,
) -> tuple[str, str]:
    """嚴格依截斷至 anchor_dt 的價量與歷史評分序列組裝近 3 日分數變化（避免歷史回放模式洩漏未來分數）"""
    if df_p is None or df_p.empty:
        return "TBD", ""
    h_sc_map: dict[str, int] = {}
    if df_h is not None and not df_h.empty and "health_score" in df_h.columns:
        df_h_cut = df_h[df_h["date"].astype(str) <= anchor_dt]
        for _, r_h in df_h_cut.tail(5).iterrows():
            v_h = pd.to_numeric(r_h.get("health_score"), errors="coerce")
            if pd.notna(v_h):
                h_sc_map[str(r_h["date"])] = int(round(float(v_h)))
    if isinstance(sc_obj, dict) and (not sc_obj.get("is_incomplete")) and sc_obj.get("conviction_score") is not None:
        h_sc_map[anchor_dt] = int(round(float(sc_obj["conviction_score"])))
    rec3_dts = df_p["date"].astype(str).tail(3).tolist()
    pairs_3 = [(d_v, h_sc_map.get(d_v)) for d_v in rec3_dts]
    while len(pairs_3) > 1 and pairs_3[0][1] is None:
        pairs_3.pop(0)
    if pairs_3 and any(sc_p is not None for _, sc_p in pairs_3):
        disp_tk, tip_tk = [], []
        for idx_p, (d_v, sc_p) in enumerate(pairs_3):
            sd = d_v[5:].replace("-", "/") if len(d_v) >= 10 else d_v
            if sc_p is not None:
                disp_tk.append(str(sc_p))
                tip_tk.append(f"{sd}:{sc_p}")
            elif idx_p == len(pairs_3) - 1:
                disp_tk.append("⏳")
                tip_tk.append(f"{sd}:結算中")
            else:
                disp_tk.append("—")
                tip_tk.append(f"{sd}:—")
        return " - ".join(disp_tk), "近3日分數：" + " → ".join(tip_tk)
    return "TBD", ""

def _resolve_saved_stock_id(query: str | None, default_stock: str, saved_list: list) -> str | None:
    """依代號或股名比對已存自選股；空白時回傳目前檢視個股，查無則回傳 None"""
    q = str(query or "").strip()
    if not q:
        return default_stock if default_stock in saved_list else (default_stock or None)
    q_up = q.upper()
    if q_up in saved_list:
        return q_up
    # 精確或前綴比對代號／名稱
    for sid in saved_list:
        mo = _load_stock_meta(sid)
        nm = str(mo.get("stock_name", "")).strip() if isinstance(mo, dict) else ""
        if q_up == sid.upper() or (nm and q == nm) or q == f"{sid} {nm}".strip():
            return sid
    for sid in saved_list:
        mo = _load_stock_meta(sid)
        nm = str(mo.get("stock_name", "")).strip() if isinstance(mo, dict) else ""
        if (nm and q in nm) or (q_up in sid.upper()):
            return sid
    return None


def _fetch_yahoo_live_quote_readonly(
    stock_id: str,
    ref_close: float | None = None,
    market_hint: str = "",
) -> dict:
    """唯讀抓取 Yahoo Finance 台股即時／最新價量（.TW / .TWO 自動判斷，絕不寫入本地資料庫）"""
    code = str(stock_id or "").strip().upper()
    if not code:
        return {"found": False, "error": "缺少股票代號"}

    mh = str(market_hint or "").lower()
    if any(k in mh for k in ("tpex", "otc", "上櫃", ".two")):
        suffixes = [".TWO", ".TW"]
    else:
        suffixes = [".TW", ".TWO"]

    ssl_ctx = ssl.create_default_context()
    ua_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }

    def _parse_chart_api(sym: str) -> dict | None:
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            url = f"https://{host}/v8/finance/chart/{sym}?range=5d&interval=1d"
            try:
                req = urllib.request.Request(url, headers=ua_headers, method="GET")
                with urllib.request.urlopen(req, timeout=4, context=ssl_ctx) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                res_list = ((data.get("chart") or {}).get("result")) or []
                if not res_list:
                    continue
                r0 = res_list[0] or {}
                meta = r0.get("meta") or {}
                ts_list = r0.get("timestamp") or []
                q_list = ((r0.get("indicators") or {}).get("quote")) or []
                q0 = q_list[0] if q_list else {}

                reg_px = meta.get("regularMarketPrice")
                reg_ts = meta.get("regularMarketTime")
                if reg_px is None or float(reg_px) <= 0:
                    continue

                price_v = float(reg_px)
                if reg_ts:
                    dt_tw = datetime.fromtimestamp(int(reg_ts), tz=TW_TZ)
                    q_date = dt_tw.strftime("%Y-%m-%d")
                    q_time = dt_tw.strftime("%Y-%m-%d %H:%M")
                elif ts_list:
                    dt_tw = datetime.fromtimestamp(int(ts_list[-1]), tz=TW_TZ)
                    q_date = dt_tw.strftime("%Y-%m-%d")
                    q_time = dt_tw.strftime("%Y-%m-%d %H:%M")
                else:
                    q_date, q_time = "", ""

                # 取得當日開高低量與昨收
                opens = q0.get("open") or []
                highs = q0.get("high") or []
                lows = q0.get("low") or []
                closes = q0.get("close") or []
                vols = q0.get("volume") or []

                valid_bars = []
                for idx_b, t_b in enumerate(ts_list):
                    c_b = closes[idx_b] if idx_b < len(closes) else None
                    if c_b is None:
                        continue
                    d_b = datetime.fromtimestamp(int(t_b), tz=TW_TZ).strftime("%Y-%m-%d")
                    valid_bars.append({
                        "date": d_b,
                        "open": float(opens[idx_b]) if (idx_b < len(opens) and opens[idx_b] is not None) else None,
                        "high": float(highs[idx_b]) if (idx_b < len(highs) and highs[idx_b] is not None) else None,
                        "low": float(lows[idx_b]) if (idx_b < len(lows) and lows[idx_b] is not None) else None,
                        "close": float(c_b),
                        "volume": float(vols[idx_b]) if (idx_b < len(vols) and vols[idx_b] is not None) else None,
                    })

                last_bar = valid_bars[-1] if valid_bars else {}
                open_v = meta.get("regularMarketOpen")
                if open_v is None and last_bar.get("date") == q_date:
                    open_v = last_bar.get("open")
                high_v = meta.get("regularMarketDayHigh")
                if high_v is None and last_bar.get("date") == q_date:
                    high_v = last_bar.get("high")
                low_v = meta.get("regularMarketDayLow")
                if low_v is None and last_bar.get("date") == q_date:
                    low_v = last_bar.get("low")

                vol_shares = meta.get("regularMarketVolume")
                if (vol_shares is None or float(vol_shares) <= 0) and last_bar.get("date") == q_date:
                    vol_shares = last_bar.get("volume")
                vol_lots = int(round(float(vol_shares) / 1000.0)) if (vol_shares is not None and float(vol_shares) >= 0) else None

                prev_cl = next((b["close"] for b in reversed(valid_bars) if q_date and b["date"] < q_date), None)
                if prev_cl is None and not q_date and len(valid_bars) >= 2:
                    prev_cl = valid_bars[-2]["close"]
                if prev_cl is None:
                    raw_pc = meta.get("previousClose") or meta.get("chartPreviousClose")
                    prev_cl = float(raw_pc) if raw_pc else None

                return {
                    "found": True,
                    "symbol": sym,
                    "quote_date": q_date,
                    "quote_time_tw": q_time,
                    "open": round(float(open_v), 2) if open_v is not None else None,
                    "high": round(float(high_v), 2) if high_v is not None else None,
                    "low": round(float(low_v), 2) if low_v is not None else None,
                    "price": round(price_v, 2),
                    "prev_close": round(float(prev_cl), 2) if prev_cl else None,
                    "volume_lots": vol_lots,
                    "source": f"Yahoo Finance ({sym}｜唯讀即時/最新報價，未寫入資料庫)",
                }
            except Exception:
                continue
        return None

    candidates = []
    for suf in suffixes:
        sym = f"{code}{suf}"
        got = _parse_chart_api(sym)
        if not got:
            continue
        # 若有資料庫收盤參考價，驗證報價是否合理（避開同名/下市錯誤尾碼）
        px_ok = True
        if ref_close and ref_close > 0:
            ratio = got["price"] / float(ref_close)
            px_ok = (0.45 <= ratio <= 2.2)
        candidates.append((px_ok, got.get("quote_date", ""), got))
        if px_ok and got.get("quote_date", "") >= (datetime.now(TW_TZ) - timedelta(days=5)).strftime("%Y-%m-%d"):
            return got

    if candidates:
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]

    return {"found": False, "error": f"Yahoo Finance 無法取得 {code}.TW / {code}.TWO 報價"}


def _build_ai_tool_declarations() -> list[dict]:
    """宣告 6 個 100% 讀取本地資料庫之 Python 確定性查表工具（Gemini Function Calling）"""
    return [
        {
            "name": "query_stock_daily_history",
            "description": (
                "查詢任一已存自選股（預設為目前檢視個股）的歷史逐日價量、籌碼總分、各子因子拆解"
                "（中線趨勢/合力/10&20集中/集保、短線動能/5日廣度/資借、隔日沖濾網）、融資與借券餘額。"
                "凡問到特定日期、超過近 15 日歷史、分數區間篩選或某日為何加減分，必須呼叫此工具。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "stock_id": {"type": "STRING", "description": "股票代號或名稱（例如 6488、華通）；留空預設為目前檢視個股"},
                    "start_date": {"type": "STRING", "description": "起始日期 YYYY-MM-DD（選填）"},
                    "end_date": {"type": "STRING", "description": "結束日期 YYYY-MM-DD（選填）"},
                    "last_n_days": {"type": "INTEGER", "description": "未指定日期區間時取最近 N 個交易日（預設 20，最多 60）"},
                    "min_score": {"type": "INTEGER", "description": "篩選籌碼總分 >= 此值（選填）"},
                    "max_score": {"type": "INTEGER", "description": "篩選籌碼總分 <= 此值（選填）"},
                    "only_signal_days": {"type": "BOOLEAN", "description": "是否僅顯示回測觸發／執行訊號日（適用任一已存自選股）"},
                },
            },
        },
        {
            "name": "query_stock_brokers",
            "description": (
                "查詢任一已存自選股（預設目前個股）的完整追蹤池券商分點與投信買賣超明細、全市場單日前 5 大紀錄。"
                "可查任意分點名稱（含逐日買賣超流水）或指定區間前 N 大買賣超分點。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "stock_id": {"type": "STRING", "description": "股票代號或名稱；留空預設為目前檢視個股"},
                    "broker_keyword": {"type": "STRING", "description": "欲查詢的分點關鍵字（例如 瑞銀、高盛、凱基-台北、投信）；留空回傳區間前 N 大買賣超"},
                    "start_date": {"type": "STRING", "description": "起始日期 YYYY-MM-DD（選填）"},
                    "end_date": {"type": "STRING", "description": "結束日期 YYYY-MM-DD（選填）"},
                    "lookback_days": {"type": "INTEGER", "description": "未指定日期區間時統計最近 N 個交易日（預設 60）"},
                    "include_daily": {"type": "BOOLEAN", "description": "查特定分點時是否附上逐日買賣超序列（最多 30 日，預設 true）"},
                    "top_n": {"type": "INTEGER", "description": "未指定分點時回傳買超／賣超各前幾名（預設 10，最多 25）"},
                },
            },
        },
        {
            "name": "query_stock_full_detail",
            "description": (
                "查詢資料庫中任一已存自選股的完整最新籌碼診斷（含分數拆解、近3日分數變化、三大主力、全體波段合力、"
                "投信、主力廣度、融資、借券、完整集保週序列、集中度、贏家分點與波段策略狀態）。"
                "詢問非當前頁面的其他自選股細節時必須呼叫此工具。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "stock_id": {"type": "STRING", "description": "欲查詢的股票代號或名稱（例如 2313、華通）"},
                },
                "required": ["stock_id"],
            },
        },
        {
            "name": "query_watchlist_screen",
            "description": (
                "以 Python 確定性篩選、排序與統計「全部已存自選股資料庫」。"
                "凡需要跨自選股排名（例如最高分前幾名、集中度最高、投信連買、集保大戶增減、波段持多／明日訊號清單）必須呼叫此工具。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "min_score": {"type": "INTEGER", "description": "篩選最新籌碼分數 >= 此值（選填）"},
                    "max_score": {"type": "INTEGER", "description": "篩選最新籌碼分數 <= 此值（選填）"},
                    "swing_filter": {"type": "STRING", "description": "波段狀態篩選：all（全部）、holding_long（持多）、empty（空手）、pending_signal（明日開盤訊號）"},
                    "sort_by": {"type": "STRING", "description": "排序欄位：score（分數）、conc_5d、conc_20d、wave_20d_ctrl、trust_streak、tdcc_1w"},
                    "ascending": {"type": "BOOLEAN", "description": "是否由小到大排序（預設 false 由大到小）"},
                    "limit": {"type": "INTEGER", "description": "最多回傳幾檔（預設 30）"},
                },
            },
        },
        {
            "name": "query_market_top10_history",
            "description": (
                "查詢本地全市場掃描資料庫（database/market_top10.json，最多近 60 個交易日）與概念股標籤："
                "含「起漲轉折 Top 10 (breakout_top10)」與「強勢鎖碼 Top 10 (top10)」、🔥雙榜共振判定（雙榜且起漲分≥65）與未達門檻原因、"
                "概念股亮燈分級（🔥跨榜亮燈 vs 📌單榜亮燈）、上榜頻率、族群熱點、隔日沖佔比及後 10 日最高收盤績效。"
                "凡問到全市場 Top 10、起漲榜、強勢榜、為何有無🔥雙榜標記、概念股亮燈族群、或某股是否上過 Top 10，必須呼叫此工具。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "board": {"type": "STRING", "description": "榜單別：both（雙榜）、breakout（起漲轉折 Top 10）、strong（強勢鎖碼 Top 10）"},
                    "date": {"type": "STRING", "description": "查詢單一指定日期 YYYY-MM-DD（選填；留空時依 last_n_days 查詢）"},
                    "start_date": {"type": "STRING", "description": "區間起始日期 YYYY-MM-DD（選填）"},
                    "end_date": {"type": "STRING", "description": "區間結束日期 YYYY-MM-DD（選填）"},
                    "stock_query": {"type": "STRING", "description": "搜尋特定股票代號或名稱的上榜歷史紀錄（選填）"},
                    "concept_keyword": {"type": "STRING", "description": "搜尋特定概念股關鍵字，例如 CPO、PCB、矽光子、AI（選填）"},
                    "last_n_days": {"type": "INTEGER", "description": "回看最近 N 個已掃描交易日（預設 5，查歷史統計最多 60）"},
                    "include_post10_stats": {"type": "BOOLEAN", "description": "是否統計區間內上榜個股的後 10 日最高收盤報酬率與勝率（預設 false）"},
                },
            },
        },
        {
            "name": "query_current_stock_backtest_and_factors",
            "description": (
                "查詢目前檢視個股的完整 100% 籌碼波段模擬回測（含全部逐筆交易明細、門檻敏感度對照）、"
                "各分數區間後 5/10/20 日報酬分布，以及各子因子 Spearman Rank IC 有效性診斷。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "strategy_key": {"type": "STRING", "description": "檢視逐筆明細之策略鍵：long_pure（預設 C3 純做多）、both_pure（多空雙向）、short_pure（純放空）"},
                },
            },
        },
        {
            "name": "compare_live_quote_with_chips",
            "description": (
                "將「今日／最新盤中價量（唯讀抓取 Yahoo Finance，不寫入資料庫）」或「使用者指定之假設價位／成交量」，"
                "與本地資料庫最新一個完整籌碼日（昨日／基準日）的主力 VWAP 成本、10/20MA、近5日均量、昨日隔日沖買超與 C3 波段訊號進行確定性數學對照。"
                "凡問到『今天（或晚於基準日的最新交易日，如今日日期）的股價／漲跌停／盤中走勢跟昨日籌碼的關係』或『假設今天漲跌到 XX 元怎麼看』，必須優先呼叫此工具。"
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "stock_id": {"type": "STRING", "description": "股票代號或名稱；留空預設為目前檢視個股"},
                    "assumed_price": {"type": "NUMBER", "description": "使用者口述指定之假設現價／目標價（選填；留空時自動從 Yahoo Finance 唯讀抓取即時/最新報價）"},
                    "assumed_open": {"type": "NUMBER", "description": "使用者口述指定之假設開盤價（選填）"},
                    "assumed_volume_lots": {"type": "INTEGER", "description": "使用者口述指定之假設成交量，單位：張（選填）"},
                },
            },
        },
    ]


def _execute_ai_db_tool(
    tool_name: str,
    args: dict,
    env: dict,
) -> dict:
    """執行本地 Python 確定性查表工具，100% 依據本地資料庫回傳精確 JSON"""
    args = args if isinstance(args, dict) else {}
    target_stock = str(env.get("target_stock") or "")
    valid_anchor_date = str(env.get("valid_anchor_date") or "")
    saved_list = list(env.get("saved_list") or [])

    try:
        # -------------------------------------------------------------
        # Tool 1: query_stock_daily_history
        # -------------------------------------------------------------
        if tool_name == "query_stock_daily_history":
            req_raw = str(args.get("stock_id") or "").strip()
            sid = _resolve_saved_stock_id(req_raw, target_stock, saved_list)
            if not sid:
                return {"found": False, "message": f"自選股資料庫無此標的：{req_raw}"}

            is_cur = (sid == target_stock)
            if is_cur and env.get("df_price_snap") is not None:
                df_p = env["df_price_snap"].copy()
                df_c = env["df_chips_snap"].copy()
                df_a = env["df_aux_snap"].copy() if env.get("df_aux_snap") is not None else None
                df_h = env["df_health"].copy() if env.get("df_health") is not None else None
                sim_cur = env.get("sim_res")
                cutoff_dt = valid_anchor_date
            else:
                ck = _get_stock_cache_key(sid)
                df_p_r, df_c_r, df_a_r, mo = _load_stock_data_cached(sid, ck)
                df_p = df_p_r.sort_values("date").reset_index(drop=True).copy()
                df_c = df_c_r.sort_values("date").reset_index(drop=True).copy()
                df_a = df_a_r.sort_values("date").reset_index(drop=True).copy() if (df_a_r is not None and not df_a_r.empty) else None
                tdcc_h = mo.get("tdcc_history", []) if isinstance(mo, dict) else []
                iss_l = float(mo.get("issued_lots", 0.0) or 0.0) if isinstance(mo, dict) else 0.0
                df_h = _compute_daily_health_cached(sid, ck, df_p, df_c, df_a, tdcc_h, iss_l, SCORE_MODEL_VERSION)
                sim_cur = None
                cutoff_dt = str(df_p["date"].max()) if not df_p.empty else ""

            if df_p.empty:
                return {"found": False, "message": f"{sid} 無歷史價量資料"}

            df_m = df_p[["date", "open", "high", "low", "close", "volume"]].drop_duplicates(subset=["date"], keep="last").copy()
            df_m["date"] = df_m["date"].astype(str)
            if cutoff_dt:
                df_m = df_m[df_m["date"] <= cutoff_dt].reset_index(drop=True)
            df_m["close_num"] = pd.to_numeric(df_m["close"], errors="coerce")
            df_m["pct_1d"] = df_m["close_num"].pct_change() * 100.0

            if df_h is not None and not df_h.empty:
                df_h_c = df_h.drop_duplicates(subset=["date"], keep="last").copy()
                df_h_c["date"] = df_h_c["date"].astype(str)
                df_m = df_m.merge(df_h_c, on="date", how="left")
            if df_a is not None and not df_a.empty:
                extra_a = [c for c in ["date", "conc_10d", "margin_bal", "sbl_bal", "conc_5d", "conc_20d"] if c in df_a.columns and (c == "date" or c not in df_m.columns)]
                if len(extra_a) > 1:
                    df_a_c = df_a[extra_a].drop_duplicates(subset=["date"], keep="last").copy()
                    df_a_c["date"] = df_a_c["date"].astype(str)
                    df_m = df_m.merge(df_a_c, on="date", how="left")

            want_sig_only = bool(args.get("only_signal_days"))
            if want_sig_only and sim_cur is None and df_h is not None and not df_h.empty:
                sim_cur = simulate_swing_backtest(
                    df_price_full=df_p,
                    df_health=df_h,
                    long_entry=int(st.session_state.get("bt_long_entry_std", STRATEGY_PARAMS.get("bull_score_min", 65))),
                    long_exit=int(st.session_state.get("bt_long_exit_std", STRATEGY_PARAMS.get("long_exit_score", 40))),
                    short_entry=int(st.session_state.get("bt_short_entry_std", STRATEGY_PARAMS.get("short_entry_score", 25))),
                    short_exit=int(st.session_state.get("bt_short_exit_std", STRATEGY_PARAMS.get("short_exit_score", 45))),
                    round_trip_cost_pct=float(st.session_state.get("bt_cost_pct", 0.50)),
                    in_confirm_days=int(st.session_state.get("bt_in_confirm_days", STRATEGY_PARAMS.get("long_in_confirm_days", 1))),
                    out_confirm_days=int(st.session_state.get("bt_out_confirm_days", STRATEGY_PARAMS.get("long_out_confirm_days", 2))),
                    short_trend_max=-10,
                    short_stop_loss_pct=float(st.session_state.get("bt_short_sl_pct", 0.0)),
                    long_min_breadth=float(st.session_state.get("bt_long_min_breadth", STRATEGY_PARAMS.get("long_entry_min_breadth", 50.0))),
                    enable_strong_exempt=bool(st.session_state.get("bt_strong_exempt", True)),
                    light_mode=True,
                )

            if sim_cur is not None and isinstance(sim_cur, dict) and sim_cur.get("valid") and df_h is not None and not df_h.empty:
                df_sig = _build_factor_diag_df(df_p, df_h, sim_cur)
                if not df_sig.empty and "signal_tag" in df_sig.columns:
                    df_m = df_m.merge(df_sig[["date", "signal_tag"]].drop_duplicates(subset=["date"], keep="last"), on="date", how="left")

            if "投信" in df_c.columns:
                df_tr = df_c[["date", "投信"]].drop_duplicates(subset=["date"], keep="last").copy()
                df_tr["date"] = df_tr["date"].astype(str)
                df_tr = df_tr.rename(columns={"投信": "trust_net"})
                df_m = df_m.merge(df_tr, on="date", how="left")

            s_dt = str(args.get("start_date") or "").strip()
            e_dt = str(args.get("end_date") or "").strip()
            if s_dt:
                df_m = df_m[df_m["date"] >= s_dt]
            if e_dt:
                df_m = df_m[df_m["date"] <= e_dt]
            if args.get("min_score") is not None and "health_score" in df_m.columns:
                df_m = df_m[pd.to_numeric(df_m["health_score"], errors="coerce") >= float(args["min_score"])]
            if args.get("max_score") is not None and "health_score" in df_m.columns:
                df_m = df_m[pd.to_numeric(df_m["health_score"], errors="coerce") <= float(args["max_score"])]
            if want_sig_only:
                if "signal_tag" not in df_m.columns:
                    return {"found": False, "stock": get_stock_display_label(sid), "message": "該標的尚無有效回測訊號資料（可能仍在暖身期）"}
                df_m = df_m[df_m["signal_tag"].fillna("").astype(str) != ""]

            total_matched = len(df_m)
            if total_matched == 0:
                return {"found": False, "stock": get_stock_display_label(sid), "message": "指定篩選條件下資料庫無符合交易日"}

            last_n = int(args.get("last_n_days") or 20)
            last_n = max(1, min(60, last_n))
            if not s_dt and not e_dt and args.get("min_score") is None and args.get("max_score") is None and not args.get("only_signal_days"):
                df_show = df_m.tail(last_n)
            else:
                df_show = df_m.tail(60)

            sc_valid = pd.to_numeric(df_m["health_score"], errors="coerce").dropna() if "health_score" in df_m.columns else pd.Series(dtype=float)
            rows_out = []
            for _, r in df_show.iterrows():
                item = {
                    "date": str(r["date"]),
                    "close": _safe_num(r.get("close"), 2),
                    "pct_1d": _safe_num(r.get("pct_1d"), 2),
                    "volume": _safe_num(r.get("volume")),
                    "score": _safe_num(r.get("health_score")),
                    "trend": _safe_num(r.get("trend_score")),
                    "trend_wave": _safe_num(r.get("trend_wave")),
                    "trend_conc": _safe_num(r.get("trend_conc")),
                    "trend_tdcc": _safe_num(r.get("trend_tdcc")),
                    "momentum": _safe_num(r.get("momentum_score")),
                    "mom_cb": _safe_num(r.get("mom_conc_breadth")),
                    "mom_cs": _safe_num(r.get("mom_credit_sbl")),
                    "day_trade": _safe_num(r.get("day_trade")),
                    "breadth_5d": _safe_num(r.get("breadth_5d"), 1),
                    "wave_20d_ctrl": _safe_num(r.get("wave_20d_ctrl"), 2),
                    "conc_5d": _safe_num(r.get("conc_5d"), 2),
                    "conc_20d": _safe_num(r.get("conc_20d"), 2),
                    "margin_bal": _safe_num(r.get("margin_bal")),
                    "sbl_bal": _safe_num(r.get("sbl_bal")),
                    "trust_net": _safe_num(r.get("trust_net")),
                    "sub_type": str(r.get("sub_type", "") or ""),
                }
                if "signal_tag" in r and str(r.get("signal_tag") or "").strip():
                    item["signal_tag"] = str(r["signal_tag"])
                rows_out.append(item)

            return {
                "found": True,
                "stock": get_stock_display_label(sid),
                "cutoff_date": cutoff_dt,
                "total_matched_days": total_matched,
                "returned_days": len(rows_out),
                "score_summary": {
                    "valid_days": int(len(sc_valid)),
                    "min": _safe_num(sc_valid.min()) if len(sc_valid) else None,
                    "max": _safe_num(sc_valid.max()) if len(sc_valid) else None,
                    "avg": _safe_num(sc_valid.mean(), 1) if len(sc_valid) else None,
                },
                "rows": rows_out,
            }

        # -------------------------------------------------------------
        # Tool 2: query_stock_brokers
        # -------------------------------------------------------------
        if tool_name == "query_stock_brokers":
            req_raw = str(args.get("stock_id") or "").strip()
            sid = _resolve_saved_stock_id(req_raw, target_stock, saved_list)
            if not sid:
                return {"found": False, "message": f"自選股資料庫無此標的：{req_raw}"}

            is_cur = (sid == target_stock)
            if is_cur and env.get("df_chips_snap") is not None:
                df_c = env["df_chips_snap"].copy()
                mo = env.get("meta_saved") or {}
                b_tags = (env.get("analysis") or {}).get("broker_tags") or {}
                cutoff_dt = valid_anchor_date
            else:
                ck = _get_stock_cache_key(sid)
                df_p_r, df_c_r, _, mo = _load_stock_data_cached(sid, ck)
                df_c = df_c_r.sort_values("date").reset_index(drop=True).copy()
                b_tags = (mo.get("broker_tags") or {}) if isinstance(mo, dict) else {}
                cutoff_dt = str(df_p_r["date"].max()) if (df_p_r is not None and not df_p_r.empty) else ""

            if df_c.empty:
                return {"found": False, "stock": get_stock_display_label(sid), "message": "無分點資料庫紀錄"}

            df_c["date"] = df_c["date"].astype(str)
            if cutoff_dt:
                df_c = df_c[df_c["date"] <= cutoff_dt].reset_index(drop=True)

            s_dt = str(args.get("start_date") or "").strip()
            e_dt = str(args.get("end_date") or "").strip()
            lb = max(1, min(260, int(args.get("lookback_days") or 60)))
            if s_dt or e_dt:
                df_win = df_c.copy()
                if s_dt:
                    df_win = df_win[df_win["date"] >= s_dt]
                if e_dt:
                    df_win = df_win[df_win["date"] <= e_dt]
                win_desc = f"{s_dt or df_c['date'].iloc[0]} ~ {e_dt or df_c['date'].iloc[-1]}"
            else:
                df_win = df_c.tail(lb)
                win_desc = f"近 {len(df_win)} 個交易日（{df_win['date'].iloc[0]} ~ {df_win['date'].iloc[-1]}）" if not df_win.empty else ""

            all_b_cols = [c for c in df_c.columns if c != "date"]
            kw = str(args.get("broker_keyword") or "").strip()

            def _b_tag_str(name: str) -> str:
                ts = list(b_tags.get(name, []) or [])
                if name in DAY_TRADE_BROKERS and not any("隔日沖" in x for x in ts):
                    ts.append("⚡隔日沖")
                return "/".join(ts) if ts else ("投信獨立欄位" if name == "投信" else "一般波段")

            if kw:
                matched_cols = [c for c in all_b_cols if kw in c]
                # 同步檢查全市場單日前 5 大是否有出現此分點
                mkt_hits = []
                dm = mo.get("daily_market_top5") if isinstance(mo, dict) else {}
                if isinstance(dm, dict):
                    for d_k in sorted(dm.keys()):
                        if cutoff_dt and d_k > cutoff_dt:
                            continue
                        if s_dt and d_k < s_dt:
                            continue
                        if e_dt and d_k > e_dt:
                            continue
                        snap_m = dm[d_k] or {}
                        for side_k, side_lbl in (("buyers", "買超前5"), ("sellers", "賣超前5")):
                            for bk, bv in (snap_m.get(side_k) or {}).items():
                                if kw in bk:
                                    mkt_hits.append({"date": d_k, "broker": bk, "side": side_lbl, "net": _safe_num(bv)})

                if not matched_cols and not mkt_hits:
                    return {
                        "found": False,
                        "stock": get_stock_display_label(sid),
                        "tracked_broker_count": len([c for c in all_b_cols if c != "投信"]),
                        "message": f"追蹤池與全市場單日前 5 大紀錄中均查無包含「{kw}」的分點",
                    }

                inc_daily = True if args.get("include_daily") is None else bool(args.get("include_daily"))
                brokers_res = []
                b_anchor_year = str(df_c["date"].iloc[-1])[:4] if not df_c.empty else ""
                b_ytd_mask = df_c["date"].astype(str).str.startswith(b_anchor_year) if b_anchor_year else pd.Series(True, index=df_c.index)
                for col_b in matched_cols[:8]:
                    s_all = pd.to_numeric(df_c[col_b], errors="coerce").fillna(0.0)
                    s_ytd_sub = s_all[b_ytd_mask] if b_ytd_mask.any() else s_all
                    s_win = pd.to_numeric(df_win[col_b], errors="coerce").fillna(0.0) if not df_win.empty else pd.Series(dtype=float)
                    # 計算連買賣天數
                    vals_arr = s_all.to_numpy(dtype=float)
                    streak = 0
                    if len(vals_arr) > 0 and abs(vals_arr[-1]) > 0:
                        sign_last = 1 if vals_arr[-1] > 0 else -1
                        for v_i in reversed(vals_arr):
                            if (v_i > 0 and sign_last > 0) or (v_i < 0 and sign_last < 0):
                                streak += sign_last
                            else:
                                break
                    b_obj = {
                        "broker": col_b,
                        "tag": _b_tag_str(col_b),
                        "window_net": int(round(s_win.sum())) if len(s_win) else 0,
                        "d1": int(round(s_all.tail(1).sum())),
                        "d5": int(round(s_all.tail(5).sum())),
                        "d10": int(round(s_all.tail(10).sum())),
                        "d20": int(round(s_all.tail(20).sum())),
                        "d60": int(round(s_all.tail(60).sum())),
                        "ytd": int(round(s_ytd_sub.sum())),
                        "streak_days": streak,
                    }
                    if inc_daily and not df_win.empty:
                        sub_d = df_win[["date", col_b]].tail(30)
                        b_obj["daily_series"] = [
                            {"date": str(r_d["date"]), "net": int(round(float(pd.to_numeric(r_d[col_b], errors="coerce") or 0.0)))}
                            for _, r_d in sub_d.iterrows()
                        ]
                    brokers_res.append(b_obj)

                return {
                    "found": True,
                    "stock": get_stock_display_label(sid),
                    "window": win_desc,
                    "matched_tracked_brokers": brokers_res,
                    "market_top5_hits": mkt_hits[-20:],
                }

            # 未指定分點：回傳全追蹤池區間買賣超排行 ＋ 全市場單日前 5 大
            pure_cols = [c for c in all_b_cols if c != "投信"]
            top_n = max(1, min(25, int(args.get("top_n") or 10)))
            sums = df_win[pure_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum() if (pure_cols and not df_win.empty) else pd.Series(dtype=float)
            top_buy = [
                {"broker": k, "tag": _b_tag_str(k), "net": int(round(v))}
                for k, v in sums[sums > 0].sort_values(ascending=False).head(top_n).items()
            ]
            top_sell = [
                {"broker": k, "tag": _b_tag_str(k), "net": int(round(v))}
                for k, v in sums[sums < 0].sort_values(ascending=True).head(top_n).items()
            ]
            mkt_snaps = []
            dm = mo.get("daily_market_top5") if isinstance(mo, dict) else {}
            if isinstance(dm, dict):
                cand_d = [d_k for d_k in sorted(dm.keys()) if (not cutoff_dt or d_k <= cutoff_dt) and (not s_dt or d_k >= s_dt) and (not e_dt or d_k <= e_dt)]
                for d_k in cand_d[-10:]:
                    mkt_snaps.append({"date": d_k, "buyers": dm[d_k].get("buyers") or {}, "sellers": dm[d_k].get("sellers") or {}})

            return {
                "found": True,
                "stock": get_stock_display_label(sid),
                "tracked_broker_count": len(pure_cols),
                "window": win_desc,
                "top_buyers": top_buy,
                "top_sellers": top_sell,
                "daily_market_top5": mkt_snaps,
            }

        # -------------------------------------------------------------
        # Tool 3: query_stock_full_detail
        # -------------------------------------------------------------
        if tool_name == "query_stock_full_detail":
            req_raw = str(args.get("stock_id") or "").strip()
            sid = _resolve_saved_stock_id(req_raw, target_stock, saved_list)
            if not sid:
                return {"found": False, "in_watchlist": False, "message": f"自選股資料庫無此標的：{req_raw}（若要查全市場 Top 10 榜單請改用 query_market_top10_history）"}

            ck = _get_stock_cache_key(sid)
            df_p_r, df_c_r, df_a_r, mo = _load_stock_data_cached(sid, ck)
            df_p = df_p_r.sort_values("date").reset_index(drop=True)
            df_c = df_c_r.sort_values("date").reset_index(drop=True)
            df_a = df_a_r.sort_values("date").reset_index(drop=True) if (df_a_r is not None and not df_a_r.empty) else None
            if sid == target_stock and valid_anchor_date:
                df_p = df_p[df_p["date"].astype(str) <= valid_anchor_date].reset_index(drop=True)
                df_c = df_c[df_c["date"].astype(str) <= valid_anchor_date].reset_index(drop=True)
                if df_a is not None:
                    df_a = df_a[df_a["date"].astype(str) <= valid_anchor_date].reset_index(drop=True)

            if df_p.empty:
                return {"found": False, "message": f"{sid} 無有效價量資料"}

            a_dt = str(df_p["date"].iloc[-1])
            tdcc_h = mo.get("tdcc_history", []) if isinstance(mo, dict) else []
            iss_l = float(mo.get("issued_lots", 0.0) or 0.0) if isinstance(mo, dict) else 0.0
            res_a = analyze_main_force(
                df_p.tail(1),
                df_c.tail(1),
                a_dt,
                df_chips_full=df_c,
                df_price_full=df_p,
                concentrations={},
                df_aux_full=df_a,
                tdcc_history=tdcc_h,
                issued_lots=iss_l,
            )
            sc_a = res_a.get("scenario") or {}
            if sid == target_stock and valid_anchor_date:
                sw_a = extract_swing_status(env.get("sim_res"))
                t3_txt, t3_tip = _build_truncated_3d_trend(df_p, env.get("df_health"), a_dt, sc_a)
            else:
                t3_txt, t3_tip = get_stock_sidebar_3d_trend(sid)
                sw_a = get_stock_sidebar_swing(sid)
            close_v = _safe_num(df_p["close"].iloc[-1], 2)
            pct_1d = None
            if len(df_p) >= 2:
                prev_cl = float(df_p["close"].iloc[-2])
                if prev_cl > 0:
                    pct_1d = round((float(df_p["close"].iloc[-1]) - prev_cl) / prev_cl * 100.0, 2)

            return {
                "found": True,
                "stock": get_stock_display_label(sid),
                "anchor_date": a_dt,
                "close": close_v,
                "pct_1d": pct_1d,
                "is_complete": bool((res_a.get("completeness") or {}).get("is_complete", True)),
                "missing_items": (res_a.get("completeness") or {}).get("missing_items") or [],
                "score": _safe_num(sc_a.get("conviction_score")) if not sc_a.get("is_incomplete") else None,
                "trend_3d": t3_tip or t3_txt,
                "scenario_title": sc_a.get("title", ""),
                "scenario_desc": _strip_html(sc_a.get("desc", "")),
                "scenario_action": _strip_html(sc_a.get("action", "")),
                "score_breakdown": sc_a.get("score_breakdown") or {},
                "badges": [b.get("label", "") for b in (sc_a.get("badges") or [])],
                "swing_status": {"label": sw_a.get("badge_label"), "next_signal": sw_a.get("next_signal")},
                "top3_main_forces": {
                    "names": res_a.get("top3_names") or [],
                    "cost_60d": _safe_num(res_a.get("top3_cost"), 2),
                    "pnl_pct": _safe_num(res_a.get("top3_pnl_pct"), 2),
                    "ctrl_5d_pct": _safe_num(res_a.get("top3_5d_ctrl_pct"), 2),
                    "rows": [
                        {
                            "name": r["name"],
                            "d1": r["d1"],
                            "d10": r["d10"],
                            "d20": r["d20"],
                            "net_60d": r["net_60d"],
                            "ytd": r["ytd"],
                            "streak": r["streak"],
                        }
                        for r in (res_a.get("top3_rows") or [])
                    ],
                },
                "wave_agg_info": {
                    k: (res_a.get("wave_agg_info") or {}).get(k)
                    for k in ("broker_count", "net_1d", "net_5d", "net_20d", "net_60d", "ctrl_20d_pct", "ctrl_20d_z", "ctrl_60d_pct", "cost_20d", "pnl_20d_pct", "cum_above_ma20")
                } if isinstance(res_a.get("wave_agg_info"), dict) else None,
                "trust_info": {
                    k: (res_a.get("trust_info") or {}).get(k)
                    for k in ("date", "streak", "d1", "d5", "d20", "ytd", "ctrl_pct", "cost", "pnl_pct")
                } if isinstance(res_a.get("trust_info"), dict) else None,
                "breadth_info": res_a.get("breadth_info"),
                "margin_info": res_a.get("margin_info"),
                "sbl_info": res_a.get("sbl_info"),
                "tdcc_info": res_a.get("tdcc_info"),
                "tdcc_history": [h for h in tdcc_h if str(h.get("date", "")) <= a_dt][-12:] if isinstance(tdcc_h, list) else [],
                "concentrations": res_a.get("concentrations"),
                "winner_brokers": res_a.get("winner_brokers") or [],
                "recent_10d_rising": res_a.get("recent_10d_rising") or {},
            }

        # -------------------------------------------------------------
        # Tool 4: query_watchlist_screen
        # -------------------------------------------------------------
        if tool_name == "query_watchlist_screen":
            if not saved_list:
                return {"found": False, "message": "目前自選股資料庫為空"}

            items = []
            holding_cnt, pending_cnt, bull65_cnt, bear30_cnt = 0, 0, 0, 0
            for sid in saved_list:
                mo = _load_stock_meta(sid)
                if not mo:
                    continue
                s_name = str(mo.get("stock_name", "")).strip()
                sc_str, sub_t = get_stock_sidebar_score_info(sid)
                sc_num = None
                m_sc = re.search(r"(-?\d+)", str(sc_str))
                if m_sc and not str(sc_str).startswith("前日:"):
                    sc_num = int(m_sc.group(1))
                elif m_sc and str(sc_str).startswith("前日:"):
                    sc_num = int(m_sc.group(1))

                sw_o = get_stock_sidebar_swing(sid)
                sw_lbl = str(sw_o.get("badge_label", "") or "")
                sw_pend = bool(sw_o.get("has_pending", False))
                sw_pos = int(sw_o.get("pos", 0) or 0)
                if sw_pos == 1 or "持多" in sw_lbl:
                    holding_cnt += 1
                if sw_pend:
                    pending_cnt += 1
                if sc_num is not None and sc_num >= 65:
                    bull65_cnt += 1
                if sc_num is not None and sc_num <= 30:
                    bear30_cnt += 1

                t3_txt, _ = get_stock_sidebar_3d_trend(sid)
                c_o = mo.get("concentrations") or {}
                w_o = mo.get("wave_agg_info") or {}
                t_o = mo.get("trust_info") or {}
                td_o = mo.get("tdcc_info") or {}
                comp_o = mo.get("completeness") or {}

                items.append({
                    "code": sid,
                    "name": s_name,
                    "anchor_date": comp_o.get("anchor_date") or str(mo.get("last_updated", ""))[:10],
                    "score": sc_num,
                    "score_display": sc_str,
                    "trend_3d": t3_txt,
                    "sub_type": sub_t,
                    "swing_label": sw_lbl,
                    "swing_pos": sw_pos,
                    "has_pending_signal": sw_pend,
                    "next_signal": sw_o.get("next_signal", ""),
                    "conc_5d": _safe_num((c_o.get("d5") or {}).get("pct"), 2),
                    "conc_20d": _safe_num((c_o.get("d20") or {}).get("pct"), 2),
                    "wave_20d_ctrl": _safe_num(w_o.get("ctrl_20d_pct"), 2),
                    "trust_streak": _safe_num(t_o.get("streak")) if t_o else None,
                    "tdcc_1w": _safe_num(td_o.get("whale_1000_chg_1w"), 2) if td_o else None,
                })

            filtered = list(items)
            if args.get("min_score") is not None:
                ms_v = float(args["min_score"])
                filtered = [x for x in filtered if x["score"] is not None and x["score"] >= ms_v]
            if args.get("max_score") is not None:
                mx_v = float(args["max_score"])
                filtered = [x for x in filtered if x["score"] is not None and x["score"] <= mx_v]

            sf = str(args.get("swing_filter") or "all").strip().lower()
            if sf == "holding_long":
                filtered = [x for x in filtered if x["swing_pos"] == 1 or "持多" in x["swing_label"]]
            elif sf == "empty":
                filtered = [x for x in filtered if x["swing_pos"] == 0 and "空手" in x["swing_label"]]
            elif sf == "pending_signal":
                filtered = [x for x in filtered if x["has_pending_signal"]]

            sort_key = str(args.get("sort_by") or "score").strip()
            valid_sort_keys = {"score", "conc_5d", "conc_20d", "wave_20d_ctrl", "trust_streak", "tdcc_1w"}
            if sort_key not in valid_sort_keys:
                sort_key = "score"
            asc = bool(args.get("ascending", False))
            filtered.sort(
                key=lambda x: (x.get(sort_key) is None, (x.get(sort_key) or 0) if asc else -(x.get(sort_key) or 0))
            )

            lim = max(1, min(60, int(args.get("limit") or 30)))
            return {
                "found": True,
                "watchlist_summary": {
                    "total_stocks": len(items),
                    "holding_long_count": holding_cnt,
                    "pending_signal_count": pending_cnt,
                    "score_ge_65_count": bull65_cnt,
                    "score_le_30_count": bear30_cnt,
                },
                "matched_count": len(filtered),
                "sort_by": sort_key,
                "ascending": asc,
                "stocks": filtered[:lim],
            }

        # -------------------------------------------------------------
        # Tool 5: query_market_top10_history
        # -------------------------------------------------------------
        if tool_name == "query_market_top10_history":
            store = load_market_top10()
            history = store.get("history") or {}
            if not history:
                return {"found": False, "message": "本地全市場 Top 10 資料庫（market_top10.json）尚無掃描紀錄"}

            all_dates = sorted(history.keys())
            q_dt = str(args.get("date") or "").strip()
            s_dt = str(args.get("start_date") or "").strip()
            e_dt = str(args.get("end_date") or "").strip()
            board = str(args.get("board") or "both").strip().lower()
            stock_q = str(args.get("stock_query") or "").strip().upper()
            concept_q = str(args.get("concept_keyword") or "").strip().upper()
            inc_post10 = bool(args.get("include_post10_stats") or args.get("include_post5_stats"))

            if q_dt:
                sel_dates = [q_dt] if q_dt in history else []
            elif s_dt or e_dt:
                sel_dates = [d for d in all_dates if (not s_dt or d >= s_dt) and (not e_dt or d <= e_dt)]
            elif stock_q or concept_q:
                n_d = max(1, min(60, int(args.get("last_n_days") or 60)))
                sel_dates = all_dates[-n_d:]
            else:
                n_d = max(1, min(60, int(args.get("last_n_days") or 5)))
                sel_dates = all_dates[-n_d:]

            if not sel_dates:
                return {
                    "found": False,
                    "available_date_range": f"{all_dates[0]} ~ {all_dates[-1]}（共 {len(all_dates)} 日）",
                    "message": f"查無符合日期條件的 Top 10 紀錄（查詢日期：{q_dt or (s_dt + '~' + e_dt)}）",
                }

            concept_cache = load_concept_cache()
            board_keys = (
                ["breakout_top10"] if board == "breakout"
                else (["top10"] if board == "strong" else ["breakout_top10", "top10"])
            )
            highlight_rules = {
                "dual_board_badge": (
                    "同日同時入選「起漲轉折 Top 10」與「強勢鎖碼 Top 10」，且「起漲分 ≥ 65」才會標記 🔥雙榜並列入「雙榜共振個股」"
                    "（若同時入選雙榜但起漲分 < 65，僅屬雙榜重疊、系統刻意不掛 🔥雙榜標記以排除籌碼回落或老多頭）。"
                ),
                "concept_lit_tier": (
                    "當日雙榜依股票代號去重後，同一概念標籤（已正規化去空白/標點與「概念股/概念/族群」尾綴）涵蓋 ≥ 2 檔不同個股即亮燈："
                    "起漲榜與強勢榜皆有成員為「🔥 跨榜亮燈」（高優先級），僅單一榜單內部同概念為「📌 單榜亮燈」。"
                ),
            }

            def _build_day_hl_ctx(rec_d: dict) -> dict:
                hl_d = _analyze_top10_day_highlights(rec_d, concept_cache)
                brk_m = {
                    str(x.get("code", "")).strip(): (i_b, int(x.get("breakout_score", 0) or 0))
                    for i_b, x in enumerate(rec_d.get("breakout_top10") or [], 1)
                    if str((x or {}).get("code", "")).strip()
                }
                str_m = {
                    str(x.get("code", "")).strip(): i_s
                    for i_s, x in enumerate(rec_d.get("top10") or [], 1)
                    if str((x or {}).get("code", "")).strip()
                }
                return {"hl": hl_d, "brk_m": brk_m, "str_m": str_m}

            def _pack_top10_item(it: dict, b_key: str, rank_no: int, day_ctx: dict | None = None) -> dict:
                code_i = str(it.get("code", "")).strip()
                base_cl = float(it.get("close", 0.0) or 0.0)
                p10_m = _extract_post10_metrics(it)
                p10_hc = p10_m["high_close"]
                p10_pct = round((float(p10_hc) - base_cl) / base_cl * 100.0, 2) if (p10_hc is not None and base_cl > 0) else None
                c_tags = ((concept_cache.get(code_i) or {}).get("tags") or it.get("concepts") or [])[:3]

                in_both = False
                is_dual_badge = False
                dual_note = ""
                lit_info_list = []
                if isinstance(day_ctx, dict):
                    hl_d = day_ctx["hl"]
                    brk_m = day_ctx["brk_m"]
                    str_m = day_ctx["str_m"]
                    in_both = (code_i in brk_m) and (code_i in str_m)
                    dual_obj = (hl_d.get("dual_board_map") or {}).get(code_i)
                    if dual_obj:
                        is_dual_badge = True
                        dual_note = (
                            f"🔥雙榜共振（起漲 #{dual_obj['brk_rank']} 起漲分 {dual_obj['brk_score']} ≥ 65 ＋ 強勢 #{dual_obj['str_rank']}）"
                        )
                    elif in_both:
                        b_rk, b_sc_v = brk_m[code_i]
                        s_rk = str_m[code_i]
                        dual_note = (
                            f"同時入選雙榜但未掛 🔥雙榜標記（起漲 #{b_rk} 起漲分 {b_sc_v} < 65 未達雙榜共振門檻；強勢 #{s_rk}）"
                        )
                    lit_meta = hl_d.get("lit_meta_map") or {}
                    seen_lk: set[str] = set()
                    for t_s in c_tags[:2]:
                        t_k = _norm_concept_tag(t_s)
                        if t_k and t_k not in seen_lk and t_k in lit_meta:
                            seen_lk.add(t_k)
                            c_o = lit_meta[t_k]
                            lit_info_list.append({
                                "concept": c_o["name"],
                                "tier": "🔥跨榜亮燈" if c_o.get("is_cross_board") else "📌單榜亮燈",
                                "count": c_o["count"],
                                "dist": c_o.get("dist_label", ""),
                            })

                return {
                    "board": "起漲轉折" if b_key == "breakout_top10" else "強勢鎖碼",
                    "rank": rank_no,
                    "code": code_i,
                    "name": str(it.get("name", "")),
                    "score": _safe_num(it.get("score")),
                    "breakout_score": _safe_num(it.get("breakout_score")),
                    "trend_score": _safe_num(it.get("trend_score")),
                    "momentum_score": _safe_num(it.get("momentum_score")),
                    "breadth_5d": _safe_num(it.get("breadth_5d"), 1),
                    "conc_5d": _safe_num(it.get("conc_5d"), 2),
                    "conc_20d": _safe_num(it.get("conc_20d"), 2),
                    "wave_20d_ctrl": _safe_num(it.get("wave_20d_ctrl"), 2),
                    "close": _safe_num(base_cl, 2),
                    "pct_chg": _safe_num(it.get("pct_chg"), 2),
                    "dt_vol_pct": _safe_num(it.get("dt_vol_pct"), 1),
                    "concepts": c_tags,
                    "in_both_boards": in_both,
                    "is_dual_board_badge": is_dual_badge,
                    "dual_board_note": dual_note,
                    "lit_concepts": lit_info_list,
                    "breakout_tags": list(it.get("breakout_tags") or [])[:3],
                    "post10_high_close": _safe_num(p10_hc, 2) if p10_hc is not None else None,
                    "post10_high_close_pct": p10_pct,
                    "post10_days": p10_m["days"],
                    "post10_locked": p10_m["locked"],
                }

            # 模式 A：查特定股票或特定概念股的上榜紀錄
            if stock_q or concept_q:
                hits = []
                for d_k in reversed(sel_dates):
                    rec_d = history[d_k] or {}
                    day_ctx = _build_day_hl_ctx(rec_d)
                    for bk in board_keys:
                        for rk, it in enumerate(rec_d.get(bk) or [], 1):
                            packed = _pack_top10_item(it, bk, rk, day_ctx=day_ctx)
                            ok_stk = (not stock_q) or (stock_q == packed["code"].upper()) or (stock_q in packed["name"].upper())
                            ok_con = (not concept_q) or any(_norm_concept_tag(concept_q) in _norm_concept_tag(t) for t in packed["concepts"])
                            if ok_stk and ok_con:
                                packed["date"] = d_k
                                hits.append(packed)
                if not hits:
                    return {
                        "found": False,
                        "date_range": f"{sel_dates[0]} ~ {sel_dates[-1]}（共 {len(sel_dates)} 日）",
                        "message": f"在全市場 Top 10 資料庫查無符合條件（stock={stock_q or '不限'}, concept={concept_q or '不限'}）之上榜紀錄",
                    }
                p10_vals = [h["post10_high_close_pct"] for h in hits if h["post10_high_close_pct"] is not None]
                return {
                    "found": True,
                    "date_range": f"{sel_dates[0]} ~ {sel_dates[-1]}（共 {len(sel_dates)} 日）",
                    "highlight_rules": highlight_rules,
                    "total_hits": len(hits),
                    "post10_avg_high_close_pct": round(sum(p10_vals) / len(p10_vals), 2) if p10_vals else None,
                    "hits": hits[:40],
                }

            # 模式 B：單日完整榜單 或 多日榜單＋統計
            freq_map: dict[str, dict] = {}
            concept_freq: dict[str, int] = {}
            concept_freq_raw: dict[str, dict[str, int]] = {}
            post10_records: list[dict] = []
            days_out = []

            for d_k in reversed(sel_dates):
                rec_d = history[d_k] or {}
                day_ctx = _build_day_hl_ctx(rec_d)
                hl_d = day_ctx["hl"]
                day_entry: dict = {
                    "date": d_k,
                    "scan_time": rec_d.get("scan_time", ""),
                    "evaluated_count": rec_d.get("evaluated_count", 0),
                    "day_highlights": {
                        "dual_board_stocks": [
                            {
                                "code": d["code"],
                                "name": d["name"],
                                "brk_rank": d["brk_rank"],
                                "str_rank": d["str_rank"],
                                "brk_score": d["brk_score"],
                            }
                            for d in (hl_d.get("dual_board_list") or [])
                        ],
                        "cross_lit_concepts": [
                            {
                                "concept": c["name"],
                                "count": c["count"],
                                "dist": c.get("dist_label", ""),
                                "stocks": [f"{s['code']}{s['name']}" for s in c["stocks"]],
                            }
                            for c in (hl_d.get("cross_lit_concepts") or [])
                        ],
                        "same_lit_concepts": [
                            {
                                "concept": c["name"],
                                "count": c["count"],
                                "dist": c.get("dist_label", ""),
                                "stocks": [f"{s['code']}{s['name']}" for s in c["stocks"]],
                            }
                            for c in (hl_d.get("same_lit_concepts") or [])
                        ],
                    },
                }
                for bk in board_keys:
                    packed_list = [_pack_top10_item(it, bk, rk, day_ctx=day_ctx) for rk, it in enumerate(rec_d.get(bk) or [], 1)]
                    if len(sel_dates) <= 5:
                        day_entry[bk] = packed_list
                    for pk in packed_list:
                        fm = freq_map.setdefault(
                            pk["code"],
                            {"code": pk["code"], "name": pk["name"], "concepts": pk["concepts"], "breakout_hits": 0, "strong_hits": 0, "dates": []},
                        )
                        if bk == "breakout_top10":
                            fm["breakout_hits"] += 1
                        else:
                            fm["strong_hits"] += 1
                        if d_k not in fm["dates"]:
                            fm["dates"].append(d_k)
                        for ct in pk["concepts"]:
                            ck_n = _norm_concept_tag(ct)
                            if ck_n:
                                concept_freq[ck_n] = concept_freq.get(ck_n, 0) + 1
                                cfr = concept_freq_raw.setdefault(ck_n, {})
                                cfr[ct] = cfr.get(ct, 0) + 1
                        if inc_post10 and pk["post10_high_close_pct"] is not None:
                            post10_records.append({
                                "date": d_k,
                                "board": pk["board"],
                                "code": pk["code"],
                                "name": pk["name"],
                                "post10_high_close_pct": pk["post10_high_close_pct"],
                                "post10_locked": pk["post10_locked"],
                            })
                if len(sel_dates) <= 5:
                    days_out.append(day_entry)

            top_freq = sorted(
                freq_map.values(),
                key=lambda x: (x["breakout_hits"] + x["strong_hits"], x["breakout_hits"]),
                reverse=True,
            )[:15]
            top_concepts = sorted(concept_freq.items(), key=lambda x: -x[1])[:12]

            res_obj: dict = {
                "found": True,
                "available_date_range": f"{all_dates[0]} ~ {all_dates[-1]}（資料庫共 {len(all_dates)} 日）",
                "queried_date_range": f"{sel_dates[0]} ~ {sel_dates[-1]}（共 {len(sel_dates)} 日）",
                "highlight_rules": highlight_rules,
                "top_frequent_stocks": top_freq,
                "top_concepts": [
                    {"concept": min(concept_freq_raw[k].items(), key=lambda x: (-x[1], len(x[0]), x[0]))[0], "appearances": v}
                    for k, v in top_concepts
                ],
            }
            if days_out:
                res_obj["daily_boards"] = days_out
            if inc_post10:
                vals_all = [r["post10_high_close_pct"] for r in post10_records]
                vals_lk = [r["post10_high_close_pct"] for r in post10_records if r["post10_locked"]]
                res_obj["post10_stats"] = {
                    "samples_total": len(vals_all),
                    "avg_high_close_pct": round(sum(vals_all) / len(vals_all), 2) if vals_all else None,
                    "positive_rate_pct": round(sum(1 for v in vals_all if v > 0) / len(vals_all) * 100.0, 1) if vals_all else None,
                    "locked_10d_samples": len(vals_lk),
                    "locked_10d_avg_pct": round(sum(vals_lk) / len(vals_lk), 2) if vals_lk else None,
                    "top5_performers": sorted(post10_records, key=lambda x: -x["post10_high_close_pct"])[:5],
                    "worst5_performers": sorted(post10_records, key=lambda x: x["post10_high_close_pct"])[:5],
                }
            return res_obj

        # -------------------------------------------------------------
        # Tool 6: query_current_stock_backtest_and_factors
        # -------------------------------------------------------------
        if tool_name == "query_current_stock_backtest_and_factors":
            sim_cur = env.get("sim_res")
            df_p = env.get("df_price_snap")
            df_h = env.get("df_health")
            if not isinstance(sim_cur, dict) or not sim_cur.get("valid"):
                return {"found": False, "message": "目前檢視個股有效評分交易日樣本不足，尚無回測與因子診斷資料"}

            sk = str(args.get("strategy_key") or "long_pure").strip()
            strats = sim_cur.get("strategies") or {}
            if sk not in strats:
                sk = "long_pure" if "long_pure" in strats else (sim_cur.get("strategy_order") or list(strats.keys()))[0]

            strat_summary = {}
            for k_s in (sim_cur.get("strategy_order") or []):
                so = strats[k_s]
                strat_summary[k_s] = {
                    "label": so.get("label"),
                    "trade_count": so.get("trade_count"),
                    "win_rate": so.get("win_rate"),
                    "payoff_ratio": so.get("payoff_ratio"),
                    "avg_ret_pct": so.get("avg_ret_pct"),
                    "avg_hold_days": so.get("avg_hold_days"),
                    "total_ret_pct": so.get("total_ret_pct"),
                    "mdd_pct": so.get("mdd_pct"),
                    "next_signal": so.get("next_signal"),
                }

            trades_all = (strats.get(sk) or {}).get("trades") or []
            factor_ic_list = []
            bucket_list = []
            if df_p is not None and df_h is not None and not df_h.empty:
                df_diag = _build_factor_diag_df(df_p, df_h, sim_cur)
                df_v = df_diag[pd.to_numeric(df_diag["health_score"], errors="coerce").notna()].copy()
                if len(df_v) >= 10:
                    for col_f, lbl_f in (
                        ("health_score", "籌碼總分"),
                        ("trend_score", "中線趨勢"),
                        ("trend_wave", "波段合力"),
                        ("trend_conc", "10/20日集中"),
                        ("trend_tdcc", "集保大戶"),
                        ("momentum_score", "短線動能"),
                        ("mom_conc_breadth", "5日集中與廣度"),
                        ("mom_credit_sbl", "融資與借券"),
                        ("day_trade", "隔日沖濾網"),
                    ):
                        if col_f in df_v.columns:
                            sf_s = pd.to_numeric(df_v[col_f], errors="coerce")
                            factor_ic_list.append({
                                "factor": lbl_f,
                                "ic_5d": _calc_rank_ic(sf_s, df_v["fwd_5d"]),
                                "ic_20d": _calc_rank_ic(sf_s, df_v["fwd_20d"]),
                            })
                    s_sc = pd.to_numeric(df_v["health_score"], errors="coerce")
                    for b_nm, sub_b in (
                        ("70~100", df_v[s_sc >= 70]),
                        ("65~69", df_v[(s_sc >= 65) & (s_sc < 70)]),
                        ("46~64", df_v[(s_sc > 45) & (s_sc < 65)]),
                        ("31~45", df_v[(s_sc > 30) & (s_sc <= 45)]),
                        ("0~30", df_v[s_sc <= 30]),
                    ):
                        s20 = pd.to_numeric(sub_b["fwd_20d"], errors="coerce").dropna()
                        s5 = pd.to_numeric(sub_b["fwd_5d"], errors="coerce").dropna()
                        bucket_list.append({
                            "band": b_nm,
                            "days": int(len(sub_b)),
                            "fwd_5d_avg": round(float(s5.mean()), 2) if len(s5) else None,
                            "fwd_20d_avg": round(float(s20.mean()), 2) if len(s20) else None,
                            "fwd_20d_win_rate": round(float((s20 > 0).mean() * 100.0), 1) if len(s20) else None,
                        })

            return {
                "found": True,
                "stock": env.get("stock_title", target_stock),
                "period": f"{sim_cur.get('start_date')} ~ {sim_cur.get('end_date')}（{sim_cur.get('total_days')}日）",
                "summary_text": _strip_html(sim_cur.get("summary_text", "")),
                "buy_and_hold": sim_cur.get("bh"),
                "strategies": strat_summary,
                "selected_strategy_trades": trades_all,
                "threshold_compare": sim_cur.get("threshold_compare") or [],
                "factor_ic": factor_ic_list,
                "score_buckets": bucket_list,
            }

        # -------------------------------------------------------------
        # Tool 7: compare_live_quote_with_chips (方案三：Yahoo Finance 唯讀報價 ＋ 假設價量雙軌對照)
        # -------------------------------------------------------------
        if tool_name == "compare_live_quote_with_chips":
            req_raw = str(args.get("stock_id") or "").strip()
            sid = _resolve_saved_stock_id(req_raw, target_stock, saved_list)
            if not sid:
                return {"found": False, "message": f"自選股資料庫無此標的：{req_raw}（須先加入自選股資料庫才能對照昨日籌碼）"}

            is_cur = (sid == target_stock)
            if is_cur and env.get("df_price_snap") is not None:
                df_p = env["df_price_snap"].copy()
                df_c = env["df_chips_snap"].copy()
                df_a = env["df_aux_snap"].copy() if env.get("df_aux_snap") is not None else None
                mo = env.get("meta_saved") or {}
                res_a = env.get("analysis") or {}
                sw_a = extract_swing_status(env.get("sim_res"))
                a_dt = valid_anchor_date
            else:
                ck = _get_stock_cache_key(sid)
                df_p_r, df_c_r, df_a_r, mo = _load_stock_data_cached(sid, ck)
                df_p = df_p_r.sort_values("date").reset_index(drop=True)
                df_c = df_c_r.sort_values("date").reset_index(drop=True)
                df_a = df_a_r.sort_values("date").reset_index(drop=True) if (df_a_r is not None and not df_a_r.empty) else None
                a_dt = str(df_p["date"].iloc[-1]) if not df_p.empty else ""
                tdcc_h = mo.get("tdcc_history", []) if isinstance(mo, dict) else []
                iss_l = float(mo.get("issued_lots", 0.0) or 0.0) if isinstance(mo, dict) else 0.0
                res_a = analyze_main_force(
                    df_p.tail(1), df_c.tail(1), a_dt,
                    df_chips_full=df_c, df_price_full=df_p,
                    concentrations={}, df_aux_full=df_a,
                    tdcc_history=tdcc_h, issued_lots=iss_l,
                ) if not df_p.empty else {}
                sw_a = get_stock_sidebar_swing(sid)

            if df_p.empty:
                return {"found": False, "message": f"{sid} 本地資料庫無歷史價量紀錄"}

            closes_s = pd.to_numeric(df_p["close"], errors="coerce").dropna()
            vols_s = pd.to_numeric(df_p["volume"], errors="coerce").dropna()
            db_last_date = str(df_p["date"].iloc[-1])
            db_last_close = float(closes_s.iloc[-1]) if len(closes_s) else 0.0
            db_last_vol = int(round(float(vols_s.iloc[-1]))) if len(vols_s) else 0
            ma10_v = round(float(closes_s.tail(10).mean()), 2) if len(closes_s) >= 10 else None
            ma20_v = round(float(closes_s.tail(20).mean()), 2) if len(closes_s) >= 20 else None
            avg_vol_5d = round(float(vols_s.tail(5).mean()), 1) if len(vols_s) >= 1 else None

            assumed_px = args.get("assumed_price")
            assumed_op = args.get("assumed_open")
            assumed_vol = args.get("assumed_volume_lots")

            now_tw_q = datetime.now(TW_TZ)
            today_tw_q = now_tw_q.strftime("%Y-%m-%d")
            is_after_close_today = (
                db_last_date == today_tw_q
                and (now_tw_q.weekday() >= 5 or now_tw_q.hour > 13 or (now_tw_q.hour == 13 and now_tw_q.minute >= 35))
            )
            last_fri_q = (
                (now_tw_q - timedelta(days=now_tw_q.weekday() - 4)).strftime("%Y-%m-%d")
                if now_tw_q.weekday() >= 5
                else ""
            )
            is_weekend_latest_db = bool(last_fri_q and db_last_date >= last_fri_q)

            if assumed_px is not None and float(assumed_px) > 0:
                q_info = {
                    "found": True,
                    "mode": "user_assumed",
                    "source": "使用者口述指定假設價量（未寫入資料庫）",
                    "quote_date": today_tw_q,
                    "quote_time_tw": "假設試算",
                    "open": round(float(assumed_op), 2) if (assumed_op is not None and float(assumed_op) > 0) else None,
                    "high": None,
                    "low": None,
                    "price": round(float(assumed_px), 2),
                    "prev_close": round(db_last_close, 2) if db_last_close > 0 else None,
                    "volume_lots": int(round(float(assumed_vol))) if (assumed_vol is not None and float(assumed_vol) >= 0) else None,
                }
            elif (is_after_close_today or is_weekend_latest_db) and db_last_close > 0:
                # 資料庫已含今日盤後（或週末最新交易日）完整官方收盤價量，直接讀取本地資料免打 Yahoo Finance
                last_r_p = df_p.iloc[-1]
                prev_cl_db = float(closes_s.iloc[-2]) if len(closes_s) >= 2 else None
                q_info = {
                    "found": True,
                    "mode": "local_db_today_close",
                    "source": f"本地官方盤後資料庫 ({db_last_date} 收盤價量｜免外部連線)",
                    "quote_date": db_last_date,
                    "quote_time_tw": f"{db_last_date} 收盤",
                    "open": _safe_num(last_r_p.get("open"), 2),
                    "high": _safe_num(last_r_p.get("high"), 2),
                    "low": _safe_num(last_r_p.get("low"), 2),
                    "price": round(db_last_close, 2),
                    "prev_close": round(prev_cl_db, 2) if (prev_cl_db and prev_cl_db > 0) else None,
                    "volume_lots": db_last_vol,
                }
                if assumed_op is not None and float(assumed_op) > 0:
                    q_info["open"] = round(float(assumed_op), 2)
                if assumed_vol is not None and float(assumed_vol) >= 0:
                    q_info["volume_lots"] = int(round(float(assumed_vol)))
            else:
                mkt_hint = str(mo.get("ticker_suffix") or mo.get("market") or mo.get("yf_symbol") or "") if isinstance(mo, dict) else ""
                q_info = _fetch_yahoo_live_quote_readonly(sid, ref_close=db_last_close, market_hint=mkt_hint)
                if not q_info.get("found"):
                    return {
                        "found": False,
                        "stock": get_stock_display_label(sid),
                        "db_anchor_date": db_last_date,
                        "message": f"無法從 Yahoo Finance 取得最新報價（{q_info.get('error', '連線異常')}）；你也可直接輸入今日股價與成交張數進行假設試算。",
                    }
                q_info["mode"] = "yahoo_live_readonly"
                if assumed_op is not None and float(assumed_op) > 0:
                    q_info["open"] = round(float(assumed_op), 2)
                if assumed_vol is not None and float(assumed_vol) >= 0:
                    q_info["volume_lots"] = int(round(float(assumed_vol)))

            live_px = float(q_info["price"])
            live_open = float(q_info["open"]) if q_info.get("open") is not None else None
            live_vol = int(q_info["volume_lots"]) if q_info.get("volume_lots") is not None else None
            base_ref_px = float(q_info.get("prev_close") or db_last_close or 0.0)
            chg_vs_prev = round(live_px - base_ref_px, 2) if base_ref_px > 0 else None
            pct_vs_prev = round((live_px - base_ref_px) / base_ref_px * 100.0, 2) if base_ref_px > 0 else None
            pct_vs_db_close = round((live_px - db_last_close) / db_last_close * 100.0, 2) if db_last_close > 0 else None

            open_gap_pct = round((live_open - base_ref_px) / base_ref_px * 100.0, 2) if (live_open and base_ref_px > 0) else None
            intraday_from_open_pct = round((live_px - live_open) / live_open * 100.0, 2) if (live_open and live_open > 0) else None

            is_same_day_db = bool(
                q_info.get("mode") in ("yahoo_live_readonly", "local_db_today_close")
                and q_info.get("quote_date")
                and str(q_info.get("quote_date")) == db_last_date
            )
            prev_day_close_for_ma = (
                float(closes_s.iloc[-2]) if (is_same_day_db and len(closes_s) >= 2) else db_last_close
            )

            # 1. 均線位階與穿越檢核
            def _ma_cmp(ma_val: float | None) -> dict | None:
                if not ma_val or ma_val <= 0:
                    return None
                diff_pct = round((live_px - ma_val) / ma_val * 100.0, 2)
                prev_above = (prev_day_close_for_ma >= ma_val) if prev_day_close_for_ma > 0 else None
                now_above = (live_px >= ma_val)
                cross = "維持站上" if (prev_above and now_above) else (
                    "維持跌破" if (prev_above is False and not now_above) else (
                        "今日突破站上" if (prev_above is False and now_above) else (
                            "今日由上跌破" if (prev_above and not now_above) else ("站上" if now_above else "跌破")
                        )
                    )
                )
                return {"ma_value": ma_val, "bias_pct": diff_pct, "status": cross}

            # 2. 量能倍數（盤中自動加計時間線性預估全天量）
            vol_ratio_5d = round(live_vol / avg_vol_5d, 2) if (live_vol is not None and avg_vol_5d and avg_vol_5d > 0) else None
            est_full_vol = None
            est_vol_ratio_5d = None
            now_tw_dt = datetime.now(TW_TZ)
            if q_info.get("mode") == "yahoo_live_readonly" and q_info.get("quote_date") == now_tw_dt.strftime("%Y-%m-%d") and live_vol is not None:
                mins_from_open = (now_tw_dt.hour - 9) * 60 + now_tw_dt.minute
                if 5 <= mins_from_open < 270:
                    est_full_vol = int(round(live_vol * (270.0 / mins_from_open)))
                    if avg_vol_5d and avg_vol_5d > 0:
                        est_vol_ratio_5d = round(est_full_vol / avg_vol_5d, 2)

            # 3. 主力 VWAP 成本即時損益重算
            def _cost_cmp(cost_val: float | None, prev_pnl: float | None = None) -> dict | None:
                if not cost_val or float(cost_val) <= 0:
                    return None
                c_f = float(cost_val)
                now_pnl = round((live_px - c_f) / c_f * 100.0, 2)
                return {
                    "cost": round(c_f, 2),
                    "live_pnl_pct": now_pnl,
                    "live_diff_price": round(live_px - c_f, 2),
                    "prev_db_pnl_pct": _safe_num(prev_pnl, 2),
                    "position_vs_cost": "高於主力成本(主力獲利)" if live_px > c_f else ("跌破主力成本(主力套牢)" if live_px < c_f else "貼平主力成本"),
                }

            top3_cost_v = res_a.get("top3_cost")
            wave_agg_a = res_a.get("wave_agg_info") or {}
            trust_a = res_a.get("trust_info") or {}

            # 4. 昨日隔日沖買超檢核（優先讀全市場單日前 5 大）
            dm_map = mo.get("daily_market_top5") if isinstance(mo, dict) else {}
            dm_last = dm_map.get(db_last_date) if isinstance(dm_map, dict) else None
            prev_buyers_map = (dm_last.get("buyers") or {}) if isinstance(dm_last, dict) else (res_a.get("today_buyers") or {})
            b_tags_a = res_a.get("broker_tags") or (mo.get("broker_tags") if isinstance(mo, dict) else {}) or {}
            prev_dt_buyers = []
            prev_dt_sum = 0
            for bk, bv in prev_buyers_map.items():
                tags_b = b_tags_a.get(bk, []) or []
                if (bk in DAY_TRADE_BROKERS) or any("隔日沖" in str(t) for t in tags_b):
                    iv = int(round(float(bv or 0)))
                    if iv > 0:
                        prev_dt_buyers.append({"broker": bk, "net_lots": iv})
                        prev_dt_sum += iv
            prev_dt_vol_pct = round(prev_dt_sum / db_last_vol * 100.0, 1) if (db_last_vol > 0 and prev_dt_sum > 0) else 0.0

            sc_a = res_a.get("scenario") or {}
            br_a = res_a.get("breadth_info") or {}
            conc_a = res_a.get("concentrations") or {}

            return {
                "found": True,
                "stock": get_stock_display_label(sid),
                "quote": {
                    "source": q_info.get("source"),
                    "mode": q_info.get("mode"),
                    "same_day_as_db": is_same_day_db,
                    "quote_date": q_info.get("quote_date"),
                    "quote_time_tw": q_info.get("quote_time_tw"),
                    "open": live_open,
                    "high": q_info.get("high"),
                    "low": q_info.get("low"),
                    "price": live_px,
                    "prev_close_ref": round(base_ref_px, 2) if base_ref_px > 0 else None,
                    "change": chg_vs_prev,
                    "pct_chg": pct_vs_prev,
                    "pct_vs_db_last_close": pct_vs_db_close,
                    "open_gap_pct": open_gap_pct,
                    "intraday_from_open_pct": intraday_from_open_pct,
                    "volume_lots": live_vol,
                    "db_5d_avg_vol_lots": avg_vol_5d,
                    "vol_ratio_vs_5d": vol_ratio_5d,
                    "intraday_est_full_vol_lots": est_full_vol,
                    "intraday_est_vol_ratio_5d": est_vol_ratio_5d,
                },
                "ma_comparison": {
                    "ma10": _ma_cmp(ma10_v),
                    "ma20_monthly": _ma_cmp(ma20_v),
                },
                "cost_comparison": {
                    "top3_60d_main_forces": _cost_cmp(top3_cost_v, res_a.get("top3_pnl_pct")),
                    "wave_20d_all_brokers": _cost_cmp(wave_agg_a.get("cost_20d"), wave_agg_a.get("pnl_20d_pct")),
                    "trust_60d": _cost_cmp(trust_a.get("cost"), trust_a.get("pnl_pct")),
                },
                "prev_chip_snapshot": {
                    "db_anchor_date": db_last_date,
                    "db_last_close": round(db_last_close, 2),
                    "db_last_vol_lots": db_last_vol,
                    "score": _safe_num(sc_a.get("conviction_score")) if not sc_a.get("is_incomplete") else None,
                    "scenario_title": sc_a.get("title", ""),
                    "score_breakdown": sc_a.get("score_breakdown") or {},
                    "breadth_5d_pct": _safe_num(br_a.get("breadth_5d"), 1),
                    "conc_5d_pct": _safe_num((conc_a.get("d5") or {}).get("pct"), 2),
                    "conc_20d_pct": _safe_num((conc_a.get("d20") or {}).get("pct"), 2),
                    "c3_swing_status": sw_a.get("badge_label"),
                    "c3_next_signal": sw_a.get("next_signal"),
                    "prev_day_trade_buyers": prev_dt_buyers,
                    "prev_day_trade_buy_lots": prev_dt_sum,
                    "prev_day_trade_vol_pct": prev_dt_vol_pct,
                },
                "data_boundary_note": (
                    (
                        f"資料庫已更新至 {db_last_date} 完整盤後籌碼，本次報價日期與資料庫基準日相同，"
                        f"可直接結合 {db_last_date} 已結算籌碼與價量進行解讀。"
                        if not sc_a.get("is_incomplete")
                        else f"資料庫已含 {db_last_date} 價量，但當日盤後籌碼仍在結算中，嚴禁臆測當日盤中買賣分點。"
                    )
                    if is_same_day_db
                    else (
                        "今日僅具備純價量報價（尚未有今日盤後分點、集中度、融資與借券數據），"
                        "僅可針對『今日價量 vs. 資料庫已知昨日籌碼結構』做確定性對照，嚴禁臆測今日盤中是誰在買賣。"
                    )
                ),
            }

        return {"found": False, "message": f"未知的工具名稱：{tool_name}"}
    except Exception as e:
        return {"found": False, "error": f"查詢工具執行異常：{str(e)[:200]}"}


def build_chip_ai_context(
    target_stock: str,
    stock_title: str,
    valid_anchor_date: str,
    period_label: str,
    display_close: float,
    pct_change: float,
    analysis: dict,
    meta_saved: dict,
    df_price_snap: pd.DataFrame,
    df_chips_snap: pd.DataFrame,
    df_aux_snap: pd.DataFrame | None,
    df_health: pd.DataFrame | None,
    sim_res: dict | None,
    saved_list: list,
) -> str:
    """組裝精簡基礎總覽（目前個股核心＋自選股總覽＋最新全市場 Top 10 摘要），其餘深層明細由 Python 確定性工具即時查詢"""
    lines: list[str] = []
    comp = analysis.get("completeness") or {}
    sc = analysis.get("scenario") or {}
    sb = sc.get("score_breakdown") or {}
    broker_tags = analysis.get("broker_tags") or {}
    pure_cols = [c for c in df_chips_snap.columns if c not in ("date", "投信")]
    sw_status = extract_swing_status(sim_res)

    score_str = (
        f"結算中（尚缺：{'、'.join(comp.get('missing_items') or [])}）"
        if not comp.get("is_complete", True)
        else f"{sc.get('conviction_score', 'N/A')} / 100 分"
    )

    lines.extend([
        f"【目前檢視個股核心診斷】{stock_title}（代號 {target_stock}）",
        f"- 籌碼基準日：{valid_anchor_date} ｜ 檢視區間：{period_label} ｜ 最新更新時間：{meta_saved.get('last_updated', 'N/A')}",
        f"- 收盤價：{display_close:,.2f} 元（區間漲跌 {pct_change:+.2f}%）｜ 追蹤純券商分點數：{len(pure_cols)} 家",
        f"- 籌碼健康分數：{score_str} ｜ 狀態定調：{sc.get('title', 'N/A')}",
        f"- 波段策略狀態：{sw_status.get('badge_label', 'N/A')}（{sw_status.get('next_signal', '')}）",
        f"- 狀態說明：{_strip_html(sc.get('desc', ''))}",
        f"- 籌碼解讀：{_strip_html(sc.get('action', ''))}",
    ])

    if sb and comp.get("is_complete", True):
        lines.append(
            f"- 分數拆解（基準 50｜中線趨勢上限±30、短線動能上限±20、隔日沖0~-10）："
            f"中線趨勢(60%) {sb.get('trend_total', 0):+d} "
            f"[波段合力(±16) {sb.get('trend_wave', 0):+d} / 10&20日集中(±10) {sb.get('trend_conc', 0):+d} / 集保(±4) {sb.get('trend_tdcc', 0):+d}] ｜ "
            f"短線動能(40%) {sb.get('momentum_total', 0):+d} "
            f"[5日集中&廣度(±6) {sb.get('mom_conc_breadth', 0):+d} / 融資&借券(±14) {sb.get('mom_credit_sbl', 0):+d}] ｜ "
            f"隔日沖濾網 {sb.get('day_trade', 0):+d}"
        )

    sc_badges = sc.get("badges") or []
    if sc_badges:
        lines.append("- 觸發標籤：" + "；".join(f"{b.get('label', '')}（{b.get('detail', '')}）" for b in sc_badges))

    div_alert = analysis.get("divergence_alert")
    if div_alert:
        lines.append(f"- 價量背離警示：{div_alert.get('title', '')} — {_strip_html(div_alert.get('desc', ''))}")

    # --- 波段主力與全體波段合力 ---
    lines.append("")
    lines.append("【波段三大主力、全體波段合力與投信獨立追蹤】")
    lines.append(f"- 最大波段主力：{_strip_html(analysis.get('main_force_html', 'N/A'))}")
    if analysis.get("main_force_sub_lines"):
        lines.append("- 主力補充：" + " ｜ ".join(_strip_html(x) for x in analysis["main_force_sub_lines"]))
    lines.append(
        f"- 波段(60日)三大主力（{', '.join(analysis.get('top3_names') or [])}）："
        f"本區間合計 {analysis.get('top3_period_net', 0):+,} 張（控盤 {analysis.get('top3_period_ctrl_pct', 0.0):+.1f}%），"
        f"近5日控盤 {analysis.get('top3_5d_ctrl_pct', 0.0):+.1f}%（Z={analysis.get('top3_5d_ctrl_z')}），"
        f"60日合力成本 {analysis.get('top3_cost', 0.0):,.2f} 元（損益 {analysis.get('top3_pnl_pct')}%）"
    )
    for r in (analysis.get("top3_rows") or []):
        wr_s = f"20日勝率 {r['win_rate']:.1f}% (均報 {r['avg_fwd_ret']:+.1f}%)" if r.get("win_rate") is not None else "勝率累積中"
        lines.append(
            f"  * {r['name']}（{'/'.join(r.get('tags') or []) or '波段分點'}）："
            f"近60日 {r['net_60d']:+,}張、今年 {r['ytd']:+,}張、近20日 {r['d20']:+,}張、近10日 {r['d10']:+,}張、"
            f"當日 {r['d1']:+,}張、連買賣 {r['streak']:+d}日、區間控盤 {r['ctrl_pct']:+.1f}%、週轉 {r.get('churn_ratio', 0):.1f}x、{wr_s}"
        )

    wave_agg = analysis.get("wave_agg_info")
    if isinstance(wave_agg, dict):
        ma_s = "站上20日庫存均線" if wave_agg.get("cum_above_ma20") is True else ("跌破20日庫存均線" if wave_agg.get("cum_above_ma20") is False else "貼近均線")
        w_per_seg = (
            f"本區間 {wave_agg.get('period_net', 0):+,}張（控盤 {wave_agg.get('period_ctrl_pct', 0.0):+.1f}%）、"
            if "period_net" in wave_agg
            else ""
        )
        w_cost_seg = (
            f"、20日合力成本 {wave_agg.get('cost_20d', 0.0):,.2f}元"
            if float(wave_agg.get("cost_20d", 0.0) or 0.0) > 0
            else ""
        )
        lines.append(
            f"- 波段(20日)全體主力（排除隔日沖與投信，共 {wave_agg.get('broker_count', 0)} 家）："
            f"{w_per_seg}當日 {wave_agg.get('net_1d', 0):+,}張、近5日 {wave_agg.get('net_5d', 0):+,}張、"
            f"近20日 {wave_agg.get('net_20d', 0):+,}張（控盤 {wave_agg.get('ctrl_20d_pct', 0.0):+.2f}% / Z={wave_agg.get('ctrl_20d_z')}）、"
            f"近60日 {wave_agg.get('net_60d', 0):+,}張（控盤 {wave_agg.get('ctrl_60d_pct', 0.0):+.2f}%）、{ma_s}{w_cost_seg}"
        )

    trust = analysis.get("trust_info")
    if isinstance(trust, dict):
        ph = trust.get("phase") or {}
        lines.append(
            f"- 投信獨立追蹤（不重複計入總分，資料日 {trust.get('date', '')}）："
            f"{ph.get('tier_label', '')} / {ph.get('momentum', '')} ｜ 連買賣 {trust.get('streak', 0):+d}日、"
            f"當日 {trust.get('d1', 0):+,}張、近5日 {trust.get('d5', 0):+,}張、近20日 {trust.get('d20', 0):+,}張、"
            f"今年 {trust.get('ytd', 0):+,}張、60日均價 {trust.get('cost', 0):,.2f}元（損益 {trust.get('pnl_pct')}%）"
        )

    # --- 四大輔助籌碼與全市場集中度 ---
    lines.append("")
    lines.append("【四大輔助籌碼與全市場前 15 大集中度】")
    br = analysis.get("breadth_info")
    if isinstance(br, dict):
        lines.append(
            f"- 主力分點廣度：近5日 {br.get('breadth_5d')}%（{br.get('buy_5d', 0)}買/{br.get('sell_5d', 0)}賣），"
            f"外資5日 {br.get('foreign_breadth_5d')}%（{br.get('foreign_buy_5d', 0)}買/{br.get('foreign_sell_5d', 0)}賣），"
            f"當日廣度 {br.get('breadth_1d')}%，少數硬撐={br.get('few_holding_up', False)}"
        )
    mg = analysis.get("margin_info")
    if isinstance(mg, dict):
        q_map = {1: "主力融資點火", 2: "散戶融資過熱", 3: "融資清洗", 4: "融資退場發散", 0: "信用中性"}
        lines.append(
            f"- 融資融券（象限：{q_map.get(mg.get('quadrant', 0), '中性')}）：餘額 {mg.get('latest_bal', 0):,}張、"
            f"近5日 {mg.get('chg_5d', 0):+,}張（{mg.get('chg_5d_pct', 0.0):+.2f}% / 佔5日量 {mg.get('chg_5d_vol_pct')}%），"
            f"融券 {mg.get('short_bal', 0):,}張、券資比 {mg.get('short_margin_ratio', 0.0):.2f}%"
        )
    sbl = analysis.get("sbl_info")
    if isinstance(sbl, dict):
        lines.append(
            f"- 借券賣出餘額（模式：{sbl.get('sbl_mode', 'neutral')}）：餘額 {sbl.get('latest_bal', 0):,}張、"
            f"當日 {sbl.get('chg_1d', 0):+,}張、近5日 {sbl.get('chg_5d', 0):+,}張（{sbl.get('chg_5d_pct', 0.0):+.2f}% / 佔5日量 {sbl.get('chg_5d_vol_pct')}%）"
        )
    tdcc = analysis.get("tdcc_info")
    if isinstance(tdcc, dict):
        lines.append(
            f"- TDCC 集保大戶（資料日 {tdcc.get('date', '')}，距基準日 {tdcc.get('age_days')}天，逾期={tdcc.get('is_stale')}）："
            f"千張 {tdcc.get('whale_1000_pct', 0):.2f}%（週 {tdcc.get('whale_1000_chg_1w')}%）、"
            f"400張 {tdcc.get('whale_400_pct', 0):.2f}%（週 {tdcc.get('whale_400_chg_1w')}%）、"
            f"總股東 {tdcc.get('total_holders', 0):,}人（週 {tdcc.get('holders_chg_1w')}人）"
        )

    conc = analysis.get("concentrations") or {}
    c_parts = []
    for k_c, lbl_c in (("d5", "5日"), ("d10", "10日"), ("d20", "20日")):
        ci = conc.get(k_c) or {}
        c_parts.append(f"{lbl_c} {ci.get('pct')}% (Z={ci.get('z_score')})")
    lines.append("- 全市場前 15 大籌碼集中度：" + " ｜ ".join(c_parts))

    # --- 排行榜與贏家摘要（全分點與更早日期可由 query_stock_brokers 工具查詢） ---
    lines.append("")
    lines.append("【分點排行榜摘要與贏家雷達（更多分點與逐日明細請呼叫 query_stock_brokers）】")

    def _fmt_dict_rank(d: dict) -> str:
        if not d:
            return "無"
        items = []
        for k, v in d.items():
            tags = broker_tags.get(k, [])
            mark = "⚡" if ((k in DAY_TRADE_BROKERS) or any("隔日沖" in t for t in tags)) else ""
            if any("贏家" in t for t in tags):
                mark += "🏆"
            items.append(f"{k}{mark}({v:+,})")
        return "、".join(items)

    daily_mkt = meta_saved.get("daily_market_top5") if isinstance(meta_saved, dict) else {}
    if isinstance(daily_mkt, dict) and valid_anchor_date in daily_mkt:
        snap_m = daily_mkt[valid_anchor_date] or {}
        lines.append(
            f"- {valid_anchor_date} 全市場真實前5大：買超[{_fmt_dict_rank(snap_m.get('buyers') or {})}] ｜ "
            f"賣超[{_fmt_dict_rank(snap_m.get('sellers') or {})}]"
        )
    else:
        lines.append(f"- {valid_anchor_date} 追蹤池單日買超前5：{_fmt_dict_rank(analysis.get('today_buyers') or {})}")
        lines.append(f"- {valid_anchor_date} 追蹤池單日賣超前5：{_fmt_dict_rank(analysis.get('today_sellers') or {})}")

    lines.append(f"- 近 60 日買超前 5：{_fmt_dict_rank(analysis.get('top_buyers') or {})}")
    lines.append(f"- 近 60 日賣超前 5：{_fmt_dict_rank(analysis.get('top_sellers') or {})}")
    lines.append(f"- 近 10 日新崛起波段分點：{_fmt_dict_rank(analysis.get('recent_10d_rising') or {})}")

    winners = analysis.get("winner_brokers") or []
    if winners:
        w_txt = "；".join(
            f"{w['name']}(20日勝率{w['win_rate']:.0f}%/{w['buy_signals']}次/均報{w['avg_fwd_ret']:+.1f}%/5日{w['net_5d']:+,}/60日{w['net_60d']:+,})"
            for w in winners
        )
        lines.append(f"- 歷史高勝率贏家分點：{w_txt}")

    # --- 近 5 日簡表（完整年度歷史請呼叫 query_stock_daily_history） ---
    if not df_price_snap.empty:
        df_seq = df_price_snap[["date", "close", "volume"]].tail(5).copy()
        df_seq["date"] = df_seq["date"].astype(str)
        if df_health is not None and not df_health.empty:
            df_h_sub = df_health[["date", "health_score", "trend_score", "momentum_score", "sub_type"]].drop_duplicates(subset=["date"], keep="last").copy()
            df_h_sub["date"] = df_h_sub["date"].astype(str)
            df_seq = df_seq.merge(df_h_sub, on="date", how="left")
        lines.append("")
        lines.append(f"【近 5 個交易日摘要（全年度共 {len(df_price_snap)} 交易日，查更早請呼叫 query_stock_daily_history）】")
        lines.append("日期 | 收盤 | 量(張) | 總分 | 趨勢 | 動能 | 狀態")
        for _, r in df_seq.iterrows():
            sc_v = f"{r['health_score']:.0f}" if ("health_score" in r and pd.notna(r["health_score"])) else "結算中"
            tr_v = f"{r['trend_score']:+.0f}" if ("trend_score" in r and pd.notna(r["trend_score"])) else "-"
            mo_v = f"{r['momentum_score']:+.0f}" if ("momentum_score" in r and pd.notna(r["momentum_score"])) else "-"
            lines.append(
                f"{r['date']} | {float(r['close']):,.2f} | {float(r['volume']):,.0f} | {sc_v} | {tr_v} | {mo_v} | {r.get('sub_type', '') or ''}"
            )

    # --- 自選股總覽（跨檔篩選排序或查他股明細可呼叫工具） ---
    if saved_list:
        lines.append("")
        lines.append(f"【全資料庫已存自選股總覽（共 {len(saved_list)} 檔；進階篩選排序請呼叫 query_watchlist_screen，查他股明細請呼叫 query_stock_full_detail）】")
        lines.append("代號名稱 | 基準日 | 籌碼分數 | 近3日 | 波段狀態 | 狀態 | 5日/20日集中% | 投信連買賣")
        for sid in saved_list:
            try:
                if sid == target_stock:
                    # 嚴格與上方【目前檢視個股核心診斷】截斷至 valid_anchor_date 保持一致，避免歷史回放洩漏未來分數
                    s_lbl = stock_title
                    s_dt = valid_anchor_date
                    if comp.get("is_complete", True) and sc.get("conviction_score") is not None:
                        s_sc = str(int(round(float(sc["conviction_score"]))))
                        s_sub = str(sc.get("sub_type", "") or "")
                    else:
                        s_sc = "⏳結算中"
                        s_sub = "結算中"
                    t3_txt, _ = _build_truncated_3d_trend(df_price_snap, df_health, valid_anchor_date, sc)
                    sw_lbl = sw_status.get("badge_label", "-")
                    c5_v = (conc.get("d5") or {}).get("pct")
                    c20_v = (conc.get("d20") or {}).get("pct")
                    c5_s = f"{c5_v:+.1f}%" if c5_v is not None else "-"
                    c20_s = f"{c20_v:+.1f}%" if c20_v is not None else "-"
                    t_st = f"{trust.get('streak', 0):+d}日" if isinstance(trust, dict) else "-"
                    lines.append(f"{s_lbl} | {s_dt} | {s_sc} | {t3_txt} | {sw_lbl} | {s_sub} | {c5_s}/{c20_s} | {t_st}")
                    continue

                mo = _load_stock_meta(sid)
                if not mo:
                    continue
                s_name = str(mo.get("stock_name", "")).strip()
                s_lbl = f"{sid} {s_name}".strip()
                comp_o = mo.get("completeness") or {}
                s_dt = comp_o.get("anchor_date") or str(mo.get("last_updated", ""))[:10]
                s_sc, s_sub = get_stock_sidebar_score_info(sid)
                t3_txt, _ = get_stock_sidebar_3d_trend(sid)
                sw_o = get_stock_sidebar_swing(sid)
                sw_lbl = sw_o.get("badge_label", "-")
                c_o = mo.get("concentrations") or {}
                c5_s = f"{c_o.get('d5', {}).get('pct'):+.1f}%" if c_o.get("d5", {}).get("pct") is not None else "-"
                c20_s = f"{c_o.get('d20', {}).get('pct'):+.1f}%" if c_o.get("d20", {}).get("pct") is not None else "-"
                t_o = mo.get("trust_info") or {}
                t_st = f"{t_o.get('streak', 0):+d}日" if t_o else "-"
                lines.append(f"{s_lbl} | {s_dt} | {s_sc} | {t3_txt} | {sw_lbl} | {s_sub} | {c5_s}/{c20_s} | {t_st}")
            except Exception:
                continue

    # --- 全市場 Top 10 掃描資料庫最新摘要 ---
    try:
        top10_store = load_market_top10()
        t10_hist = top10_store.get("history") or {}
        if t10_hist:
            t10_dates = sorted(t10_hist.keys())
            latest_t10_dt = t10_dates[-1]
            latest_rec = t10_hist[latest_t10_dt] or {}
            brk_items = latest_rec.get("breakout_top10") or []
            str_items = latest_rec.get("top10") or []
            brk_str = "、".join(f"{x.get('code')}{x.get('name')}({x.get('breakout_score')}/{x.get('score')}分)" for x in brk_items[:10]) or "無"
            str_str = "、".join(f"{x.get('code')}{x.get('name')}({x.get('score')}分)" for x in str_items[:10]) or "無"
            latest_hl = _analyze_top10_day_highlights(latest_rec, load_concept_cache())
            dual_str = "、".join(
                f"{d['code']}{d['name']}(起#{d['brk_rank']}/強#{d['str_rank']}·起漲分{d['brk_score']})"
                for d in (latest_hl.get("dual_board_list") or [])
            ) or "無"
            cross_str = "、".join(
                f"{c['name']}×{c['count']}({c.get('dist_label', '')})"
                for c in (latest_hl.get("cross_lit_concepts") or [])
            ) or "無"
            same_str = "、".join(
                f"{c['name']}×{c['count']}({c.get('dist_label', '')})"
                for c in (latest_hl.get("same_lit_concepts") or [])
            ) or "無"
            lines.append("")
            lines.append(f"【全市場 Top 10 掃描資料庫摘要（留存 {t10_dates[0]} ~ {latest_t10_dt} 共 {len(t10_dates)} 日；詳細與歷史統計請呼叫 query_market_top10_history）】")
            lines.append(f"- 最新掃描日（{latest_t10_dt}）起漲轉折 Top 10：{brk_str}")
            lines.append(f"- 最新掃描日（{latest_t10_dt}）強勢鎖碼 Top 10：{str_str}")
            lines.append(f"- 最新掃描日（{latest_t10_dt}）亮點標記：🔥雙榜共振(須雙榜且起漲分≥65)={dual_str} ｜ 🔥跨榜亮燈={cross_str} ｜ 📌單榜亮燈={same_str}")
    except Exception:
        pass

    return "\n".join(lines)


def call_gemini_chip_assistant(
    api_key: str,
    chip_context: str,
    stock_title: str,
    anchor_date: str,
    chat_messages: list[dict],
    selected_model: str | None = None,
    tool_env: dict | None = None,
    status_cb=None,
) -> tuple[str, str | None, list[str]]:
    today_tw_str = datetime.now(TW_TZ).strftime("%Y-%m-%d")
    today_tw_short = today_tw_str[5:].replace("-", "/")
    system_prompt = (
        "你是專屬於「台股主力分點吃貨／出貨追蹤系統」的 100% 封閉資料庫量化分析師。\n"
        "【最高鐵律：100% 依據本地資料庫（＋唯讀即時價量對照）、零腦補、外部新聞與基本面一律拒答】\n"
        "1. **唯一允許之資料來源**：(a) 下方【基礎資料庫總覽】；(b) 【Python 確定性查表工具】實際回傳的數據（包含 `compare_live_quote_with_chips` 唯讀抓取之 Yahoo Finance 今日純價量報價）；(c) 使用者在提問中明確指定的假設股價／成交量。\n"
        "2. **嚴禁使用外部知識與預訓練記憶**：絕對禁止引用任何未出現在上述來源中的資訊，包含但不限於：公司新聞、法說會、營收財報、產品線、客戶傳聞、產業景氣推測、美股／台股大盤背景、或任何未收錄於本地資料庫的個股與分點。\n"
        "3. **拒答與查表分流（嚴防假拒答）**：\n"
        "   - **純外部問題直接拒答**：只有當問題**純粹**詢問新聞、法說會、營收財報、EPS、產品客戶或非籌碼之消息面題材原因，或呼叫工具後確認資料庫無收錄該股票／歷史日期／分點時，才回覆「資料庫無此資料」。\n"
        f"   - **籌碼檢核與今日股價對照絕不可直接拒答**：只要問題是在問「**從資料庫既有日期（如前一日）的籌碼能否看出今日／後續漲跌停的前兆、鬆動跡象或原因**」，或提到晚於基準日的今日日期（如今日 `{today_tw_str}`／`{today_tw_short}`）之股價表現，**必須先呼叫工具查表後客觀作答**：(1) 呼叫 `compare_live_quote_with_chips` 取得 Yahoo Finance 今日唯讀價量並對照前一日主力 VWAP 成本與 10/20MA；(2) 呼叫 `query_stock_brokers`／`query_stock_daily_history` 檢視前一日的實際分點買賣超、隔日沖、融資、借券與分數變動；(3) 明確回答「從既有籌碼看得出哪些鬆動警訊（或籌碼仍偏強、看不出跌停前兆）」，最後再客觀註明「今日盤後籌碼與外部消息面原因資料庫尚未收錄」。\n"
        "4. **確定性查表優先**：\n"
        f"   - 問到「今天（含 `{today_tw_str}`／`{today_tw_short}`）股價／漲跌停／盤中表現跟昨日籌碼的關係」或「假設今天漲跌到 XX 元／量 XX 張怎麼看」→ **必須優先呼叫 `compare_live_quote_with_chips`**，不可因資料庫尚未收錄今日盤後籌碼而拒答。\n"
        "   - 問到特定日期、超過近 5 日歷史、個別分點／逐日分點流水、其他自選股明細、跨自選股排名篩選、回測明細／因子 IC、或全市場 Top 10 歷史與後 10 日表現 → **必須優先呼叫對應的 Python 查詢工具**，絕不可憑印象或心算。\n"
        "5. **今日價量與推論紅線**：今日僅有純價量、**尚無今日盤後分點／融資／借券資料**，嚴禁臆測「今天拉抬是外資買的」或「今天殺盤是某分點倒貨」；僅可客觀陳述「今日價量相對於昨日主力成本／均線／昨日隔日沖籌碼結構之位階與數值變化」，且嚴禁對未標記 `⚡` 的分點臆測隔日沖行為。\n"
        "6. **排版規範**：語氣精煉客觀、直接給結論，善用條列（`- `）與粗體（`**文字**` 內側不可留空格），每個標題與條列務必換行。\n\n"
        f"目前台灣時間今日日期為「{today_tw_str}（{today_tw_short}）」，檢視標的為「{stock_title}」，本地資料庫最新籌碼基準日為「{anchor_date}」。\n"
        "- **若使用者點擊「今日總結」要求產出籌碼總結**：嚴禁複誦畫面已列出的完整清單，全篇精簡控制在 **300～450 字**，完全依據資料庫與數學餘裕計算，輸出以下 3 個標題：\n"
        "### 1. 🔍 資金結構與換手對決\n"
        "- （2 條列）對照「近 60 日三大主力（含成本損益）」、「近 10 日新崛起買盤」、「歷史贏家分點」與「全體波段合力」，點出原主力抱單／調節或新舊換手現況；僅在有 `⚡` 隔日沖或投信顯著表態時順帶引用數值。\n"
        "### 2. 🎯 關鍵轉折與距離觸發試算\n"
        f"- （2 條列）依目前 C3 純做多波段狀態與總分，**精確算出距離下一個觸發門檻還差幾分**（持多看連 {int(STRATEGY_PARAMS.get('long_out_confirm_days', 2))} 日 `<{STRATEGY_PARAMS['long_exit_score']}` 出場；空手看 `≥{STRATEGY_PARAMS['bull_score_min']} 且近5日廣度≥{int(round(STRATEGY_PARAMS['long_entry_min_breadth']))}%` 進場，或強多豁免 `≥{int(STRATEGY_PARAMS.get('strong_exempt_score', 75))} 且20日控盤≥{float(STRATEGY_PARAMS.get('strong_exempt_wave_ctrl', 5.0)):.0f}%` 放寬廣度至 `≥{float(STRATEGY_PARAMS.get('strong_exempt_min_breadth', 40.0)):.0f}%`；若 `≤{STRATEGY_PARAMS['bear_score_max']}` 標註極度偏空／嚴禁抄底警戒區），並嚴格對照現行分數拆解的各項上限餘裕，列出純數學上可推動達標的 1～2 個籌碼因子條件。\n"
        "### 3. 🧭 自選股與全市場位階\n"
        "- （1 條列）引用【自選股總覽】指出本檔在自選股中的分數排位與最強對照標的，並對照【全市場 Top 10 摘要】說明是否上榜。\n"
        "- **若使用者直接提出具體問題**：先判斷是否需呼叫 Python 工具查表；若屬資料庫外之新聞／基本面問題，直接拒答「資料庫無此資料」。\n\n"
        "=== 基礎資料庫總覽 ===\n"
        f"{chip_context}"
    )

    base_contents = []
    for msg in chat_messages[-6:]:
        role = "user" if msg["role"] == "user" else "model"
        txt = str(msg.get("content") or "")
        if base_contents and base_contents[-1]["role"] == role:
            base_contents[-1]["parts"].append({"text": txt})
        else:
            base_contents.append({"role": role, "parts": [{"text": txt}]})
    if base_contents and base_contents[0]["role"] == "model":
        base_contents.insert(
            0,
            {"role": "user", "parts": [{"text": f"請提供 {stock_title}（基準日 {anchor_date}）的今日籌碼總結。"}]},
        )

    ssl_ctx = ssl.create_default_context()
    tool_decls = _build_ai_tool_declarations() if tool_env else []

    base_ids = [m_id for _, m_id in GEMINI_MODEL_OPTIONS]
    primary_model = selected_model if (selected_model and selected_model in base_ids) else DEFAULT_GEMINI_MODEL
    model_priority = [primary_model] + [m for m in base_ids if m != primary_model]
    deadline_ts = time.monotonic() + 55.0

    def _notify(msg_txt: str):
        if callable(status_cb):
            try:
                status_cb(msg_txt)
            except Exception:
                pass

    def _call_once(
        model_name: str,
        cur_contents: list[dict],
        use_thinking_budget: bool = True,
        allow_tools: bool = True,
        has_tool_history: bool = False,
    ) -> dict:
        remain_sec = deadline_ts - time.monotonic()
        if remain_sec <= 1.0:
            raise TimeoutError("整體分析已達 55 秒上限，中止等待")
        req_timeout = max(8.0, min(25.0, remain_sec))

        gen_cfg: dict = {
            "temperature": 0.0,
            "maxOutputTokens": 4096,
        }
        if use_thinking_budget:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 256}

        payload: dict = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": cur_contents,
            "generationConfig": gen_cfg,
        }
        if tool_decls and (allow_tools or has_tool_history):
            payload["tools"] = [{"functionDeclarations": tool_decls}]
            if not allow_tools:
                # 達最後一輪時保留 tools 宣告（避免對話歷史含 functionCall/Response 觸發 HTTP 400），改以 mode=NONE 強制輸出文字結論
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=req_timeout, context=ssl_ctx) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def _run_model_conversation(model_name: str, use_thinking_budget: bool) -> tuple[str, list[str]]:
        loop_contents = [dict(c) for c in base_contents]
        used_tools_log: list[str] = []
        max_rounds = 4

        for round_idx in range(max_rounds):
            allow_t = bool(tool_decls) and (round_idx < max_rounds - 1)
            res_json = _call_once(
                model_name,
                loop_contents,
                use_thinking_budget=use_thinking_budget,
                allow_tools=allow_t,
                has_tool_history=bool(used_tools_log),
            )
            cands = res_json.get("candidates") or []
            if not cands:
                return "", used_tools_log
            content_obj = cands[0].get("content") or {}
            parts = content_obj.get("parts") or []

            fn_calls = [p.get("functionCall") for p in parts if isinstance(p, dict) and p.get("functionCall")]
            if fn_calls and tool_env and allow_t:
                # 完整保留模型回傳的 parts（含 thoughtSignature）以相容 Gemini 思考型模型多輪工具呼叫
                loop_contents.append({"role": "model", "parts": parts})
                resp_parts = []
                for fc in fn_calls:
                    f_name = str(fc.get("name") or "")
                    f_args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                    arg_preview = ", ".join(f"{k}={v}" for k, v in f_args.items() if v not in ("", None, False))
                    call_sig = f"{f_name}({arg_preview})" if arg_preview else f"{f_name}()"
                    used_tools_log.append(call_sig)
                    _notify(f"🛠️ Python 查表：{call_sig}")
                    tool_result = _execute_ai_db_tool(f_name, f_args, tool_env)
                    resp_parts.append({
                        "functionResponse": {
                            "name": f_name,
                            "response": {"result": tool_result},
                        }
                    })
                loop_contents.append({"role": "user", "parts": resp_parts})
                continue

            reply_text = "".join(
                str(p.get("text", ""))
                for p in parts
                if isinstance(p, dict) and (not p.get("thought")) and p.get("text")
            ).strip()
            return reply_text, used_tools_log

        return "", used_tools_log

    err_logs = []
    st.session_state["ai_last_fallback_err"] = ""

    for m_idx, model_name in enumerate(model_priority):
        if time.monotonic() >= deadline_ts - 1.0:
            err_logs.append("整體分析逾時（已達 55 秒上限），提前中止切換備援模型")
            break
        if m_idx == 0:
            _notify(f"🤖 連線 {model_name} 分析中...")
        else:
            _notify(f"🔄 切換備援模型 {model_name} 分析中...")
        try:
            reply_text, tools_used = _run_model_conversation(model_name, use_thinking_budget=True)
            if reply_text:
                if err_logs:
                    st.session_state["ai_last_fallback_err"] = err_logs[0]
                return reply_text, model_name, tools_used
            err_logs.append(f"{model_name}: 回傳空白內容")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore").strip()
            if e.code == 400:
                try:
                    reply_text, tools_used = _run_model_conversation(model_name, use_thinking_budget=False)
                    if reply_text:
                        if err_logs:
                            st.session_state["ai_last_fallback_err"] = err_logs[0]
                        return reply_text, model_name, tools_used
                    err_logs.append(f"{model_name}: 回傳空白內容")
                except urllib.error.HTTPError as e2:
                    err_body2 = e2.read().decode("utf-8", errors="ignore").strip()
                    err_logs.append(f"{model_name} HTTP {e2.code}: {err_body2[:140]}")
                except Exception as e2:
                    err_logs.append(f"{model_name}: {str(e2)[:140]}")
            else:
                err_logs.append(f"{model_name} HTTP {e.code}: {err_body[:140]}")
                if e.code in (429, 503):
                    _notify(f"⚠️ {model_name} 高負載 (HTTP {e.code})，立即切換下一個備援模型...")
        except Exception as e:
            err_logs.append(f"{model_name}: {str(e)[:140]}")
            _notify(f"⚠️ {model_name} 連線異常，切換下一個備援模型...")

    full_err_msg = "\n\n".join(err_logs) if err_logs else "未知連線錯誤"
    return f"⚠️ Gemini API 連線失敗（完整錯誤明細）：\n\n{full_err_msg}\n\n請稍後點擊「📊 今日總結」再試。", None, []


def _close_ai_dialog():
    st.session_state["ai_dialog_open"] = False


try:
    _DIALOG_HAS_ON_DISMISS = "on_dismiss" in inspect.signature(st.dialog).parameters
except Exception:
    _DIALOG_HAS_ON_DISMISS = False

_ai_dialog_deco = (
    st.dialog("🤖 AI助理", width="large", on_dismiss=_close_ai_dialog)
    if _DIALOG_HAS_ON_DISMISS
    else st.dialog("🤖 AI助理", width="large")
)


@_ai_dialog_deco
def show_ai_chip_dialog(
    target_stock: str,
    stock_title: str,
    valid_anchor_date: str,
    period_label: str,
    display_close: float,
    pct_change: float,
    analysis: dict,
    meta_saved: dict,
    df_price_snap: pd.DataFrame,
    df_chips_snap: pd.DataFrame,
    df_aux_snap: pd.DataFrame | None,
    df_health: pd.DataFrame | None,
    sim_res: dict | None,
    saved_list: list,
):
    gemini_key = get_gemini_api_key()
    n_days = len(df_price_snap) if df_price_snap is not None else 0
    n_brokers = len([c for c in df_chips_snap.columns if c not in ("date", "投信")]) if df_chips_snap is not None else 0
    t10_days = len((load_market_top10().get("history") or {}))
    st.caption(
        f"🔒 **100% 資料庫確定性查表（temperature=0.0｜新聞/基本面拒答）** ｜ "
        f"**{stock_title}**（{valid_anchor_date}｜{n_days}日｜{n_brokers}分點）＋ "
        f"**{len(saved_list)} 檔自選股** ＋ **Top 10（{t10_days}日）** ＋ **Yahoo 唯讀報價**"
    )

    if not gemini_key:
        st.warning("🔑 尚未偵測到 `GEMINI_API_KEY`。請貼上 Google AI Studio 金鑰立即啟用（或寫入 Streamlit Secrets：`GEMINI_API_KEY`）：")
        key_in = st.text_input("貼上 Gemini API Key：", type="password", placeholder="AIzaSy...", key="modal_gemini_key_in")
        if key_in and key_in.strip():
            gemini_key = key_in.strip()
            st.session_state["user_gemini_api_key"] = gemini_key
        else:
            return

    saved_sig = tuple((sid, _get_stock_cache_key(sid)) for sid in (saved_list or []))
    top10_path = os.path.join(DB_DIR, "market_top10.json")
    top10_mtime = os.path.getmtime(top10_path) if os.path.exists(top10_path) else 0.0
    sim_p = (sim_res.get("params") or {}) if isinstance(sim_res, dict) else {}
    ctx_cache_key = (
        target_stock,
        valid_anchor_date,
        period_label,
        SCORE_MODEL_VERSION,
        saved_sig,
        round(top10_mtime, 2),
        tuple(sorted(sim_p.items())),
    )
    if st.session_state.get("_ai_ctx_cache_key") == ctx_cache_key and st.session_state.get("_ai_ctx_cache_val"):
        chip_ctx = st.session_state["_ai_ctx_cache_val"]
    else:
        chip_ctx = build_chip_ai_context(
            target_stock=target_stock,
            stock_title=stock_title,
            valid_anchor_date=valid_anchor_date,
            period_label=period_label,
            display_close=display_close,
            pct_change=pct_change,
            analysis=analysis,
            meta_saved=meta_saved,
            df_price_snap=df_price_snap,
            df_chips_snap=df_chips_snap,
            df_aux_snap=df_aux_snap,
            df_health=df_health,
            sim_res=sim_res,
            saved_list=saved_list,
        )
        st.session_state["_ai_ctx_cache_key"] = ctx_cache_key
        st.session_state["_ai_ctx_cache_val"] = chip_ctx

    tool_env = {
        "target_stock": target_stock,
        "stock_title": stock_title,
        "valid_anchor_date": valid_anchor_date,
        "analysis": analysis,
        "meta_saved": meta_saved,
        "df_price_snap": df_price_snap,
        "df_chips_snap": df_chips_snap,
        "df_aux_snap": df_aux_snap,
        "df_health": df_health,
        "sim_res": sim_res,
        "saved_list": saved_list,
    }

    model_ids = [m_id for _, m_id in GEMINI_MODEL_OPTIONS]
    model_labels = {m_id: f"{title} ({m_id})" for title, m_id in GEMINI_MODEL_OPTIONS}
    if "ai_selected_model" not in st.session_state or st.session_state["ai_selected_model"] not in model_ids:
        st.session_state["ai_selected_model"] = DEFAULT_GEMINI_MODEL

    msg_key = f"ai_modal_messages_{target_stock}_{valid_anchor_date}"
    used_model_key = f"ai_modal_model_{target_stock}_{valid_anchor_date}"
    if msg_key not in st.session_state:
        st.session_state[msg_key] = []

    act_c0, act_c1, act_c2, act_c3 = st.columns([0.82, 2.05, 1.05, 0.58])
    act_c0.markdown(
        "<div style='padding-top:8px; font-size:13.5px; color:#cbd5e1; font-weight:600;'>🤖 選擇模型：</div>",
        unsafe_allow_html=True,
    )
    selected_model = act_c1.selectbox(
        "選擇 Gemini 模型",
        options=model_ids,
        format_func=lambda x: model_labels.get(x, x),
        key="ai_selected_model",
        label_visibility="collapsed",
    )
    summary_clicked = act_c2.button("📊 今日總結", key=f"btn_ai_summary_{target_stock}_{valid_anchor_date}", width="stretch", type="primary")
    clear_clicked = act_c3.button("🧹 清除", key=f"btn_ai_clear_{target_stock}_{valid_anchor_date}", width="stretch", help="清除目前對話紀錄")

    if clear_clicked:
        st.session_state[msg_key] = []
        st.session_state.pop(used_model_key, None)
        st.session_state["ai_last_fallback_err"] = ""

    if summary_clicked:
        init_q = (
            f"請針對 {stock_title}（基準日 {valid_anchor_date}）產生精簡版「今日總結」（300～450 字、100% 依據資料庫零腦補），"
            f"直接依規定輸出三段分析："
            f"1. 資金結構與換手對決；"
            f"2. 關鍵轉折與距離觸發試算（算出差幾分觸發）；"
            f"3. 自選股與全市場位階。"
        )
        with st.status(f"正在使用 {model_labels.get(selected_model, selected_model)} 產生今日總結...", expanded=False) as status_box:
            summary_md, used_model, used_tools = call_gemini_chip_assistant(
                gemini_key,
                chip_ctx,
                stock_title,
                valid_anchor_date,
                [{"role": "user", "content": init_q}],
                selected_model=selected_model,
                tool_env=tool_env,
                status_cb=lambda s_msg: status_box.update(label=s_msg),
            )
            status_box.update(
                label=f"✅ 已由 {used_model or selected_model} 完成今日總結" if used_model else "⚠️ 連線失敗",
                state="complete" if used_model else "error",
            )
        st.session_state[used_model_key] = used_model or selected_model
        st.session_state[msg_key] = [{"role": "assistant", "content": summary_md, "tools": used_tools}]

    init_used = st.session_state.get(used_model_key)
    fb_err = st.session_state.get("ai_last_fallback_err", "")
    if st.session_state[msg_key] and init_used and init_used != selected_model:
        reason_txt = f"（原選 `{selected_model}` 跳轉原因：`{fb_err}`）" if fb_err else ""
        st.caption(f"💡 總結由 `{init_used}` 產生{reason_txt}")

    msg_box = st.container(height=410)
    with msg_box:
        for msg in st.session_state[msg_key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("tools"):
                    st.caption("🛠️ Python 查表：" + " → ".join(f"`{t}`" for t in msg["tools"]))

    follow_q = st.chat_input(
        "輸入問題（支援今日即時股價對照昨日籌碼、假設價量試算、分點流水、自選股篩選與 Top 10 歷史）",
        key=f"ai_chat_input_{target_stock}_{valid_anchor_date}",
    )
    if follow_q:
        # 清理先前若因斷線殘留之未回覆孤兒提問，避免重複疊加送出
        clean_history = list(st.session_state[msg_key])
        while clean_history and clean_history[-1].get("role") == "user":
            clean_history.pop()
        req_messages = clean_history + [{"role": "user", "content": follow_q}]

        with msg_box:
            with st.chat_message("user"):
                st.markdown(follow_q)
            with st.chat_message("assistant"):
                with st.status(
                    f"正在透過 Python 查表與 {model_labels.get(selected_model, selected_model)} 分析中...",
                    expanded=False,
                ) as status_box:
                    ans_md, used_follow_model, used_tools = call_gemini_chip_assistant(
                        gemini_key,
                        chip_ctx,
                        stock_title,
                        valid_anchor_date,
                        req_messages,
                        selected_model=selected_model,
                        tool_env=tool_env,
                        status_cb=lambda s_msg: status_box.update(label=s_msg),
                    )
                    status_box.update(
                        label=f"✅ 已由 {used_follow_model or selected_model} 完成分析" if used_follow_model else "⚠️ 連線失敗",
                        state="complete" if used_follow_model else "error",
                    )
                if used_follow_model and used_follow_model != selected_model:
                    fb_follow_err = st.session_state.get("ai_last_fallback_err", "")
                    fb_reason = f"；原因：`{fb_follow_err}`" if fb_follow_err else ""
                    ans_md = f"*（⚠️ `{selected_model}` 暫時無法連線，已自動切換為 `{used_follow_model}` 回覆{fb_reason}）*\n\n{ans_md}"
                st.markdown(ans_md)
                if used_tools:
                    st.caption("🛠️ Python 查表：" + " → ".join(f"`{t}`" for t in used_tools))

        # 僅於取得完整回覆後成對寫入對話紀錄，徹底杜絕斷線殘留孤兒提問
        st.session_state[msg_key] = clean_history + [
            {"role": "user", "content": follow_q},
            {"role": "assistant", "content": ans_md, "tools": used_tools},
        ]


def _close_top10_dialog():
    st.session_state["top10_dialog_open"] = False


try:
    _RERUN_HAS_SCOPE = "scope" in inspect.signature(st.rerun).parameters
except Exception:
    _RERUN_HAS_SCOPE = False

_top10_dialog_deco = (
    st.dialog("🏆 全市場籌碼 Top 10 掃描榜", width="large", on_dismiss=_close_top10_dialog)
    if _DIALOG_HAS_ON_DISMISS
    else st.dialog("🏆 全市場籌碼 Top 10 掃描榜", width="large")
)

_TOP10_HL_PALETTES = [
    ("rgba(245,158,11,0.26)", "#fef08a", "#f59e0b", "rgba(245,158,11,0.34)"),
    ("rgba(14,165,233,0.24)", "#bae6fd", "#38bdf8", "rgba(56,189,248,0.32)"),
    ("rgba(244,63,94,0.24)", "#fecdd3", "#fb7185", "rgba(244,63,94,0.32)"),
    ("rgba(16,185,129,0.24)", "#a7f3d0", "#34d399", "rgba(16,185,129,0.30)"),
]


def _norm_concept_tag(tag: str) -> str:
    s = unicodedata.normalize("NFKC", str(tag or ""))
    s = re.sub(r"[\s\-_‐‑‒–—―/・·\.]+", "", s).upper()
    stripped = re.sub(r"(?:概念股|概念|族群)$", "", s)
    return stripped if len(stripped) >= 2 else s


def _extract_post10_metrics(item: dict) -> dict:
    """
    萃取個股後 10 日最高收盤追蹤數值（優先讀取 post10_* 新欄位；
    若尚未執行新版掃描補算，暫以舊版 post5_* 欄位平滑過渡顯示 X/10）。
    """
    if not isinstance(item, dict):
        return {"high_close": None, "high": None, "low": None, "days": 0, "locked": False, "is_legacy_p5": False}

    has_p10 = (
        item.get("post10_high_close") is not None
        or item.get("post10_last_close") is not None
        or bool(item.get("post10_daily"))
        or int(item.get("post10_days", 0) or 0) > 0
    )
    if has_p10:
        days_v = int(item.get("post10_days", 0) or 0)
        locked_v = bool(item.get("post10_locked", False)) or (days_v >= 10)
        hi_cl = item.get("post10_high_close")
        if hi_cl is None:
            daily_d = item.get("post10_daily")
            if isinstance(daily_d, dict) and daily_d:
                closes_d = [
                    float(v[2])
                    for v in daily_d.values()
                    if isinstance(v, list) and len(v) >= 3 and v[2] is not None
                ]
                if closes_d:
                    hi_cl = max(closes_d)
            if hi_cl is None and item.get("post10_last_close") is not None:
                hi_cl = item.get("post10_last_close")
        return {
            "high_close": float(hi_cl) if hi_cl is not None else None,
            "high": float(item["post10_high"]) if item.get("post10_high") is not None else None,
            "low": float(item["post10_low"]) if item.get("post10_low") is not None else None,
            "days": days_v,
            "locked": locked_v,
            "is_legacy_p5": False,
        }

    # 舊版 post5_* 平滑過渡（下次掃描後自動升級為完整 post10_*）
    p5_days = int(item.get("post5_days", 0) or 0)
    p5_hc = item.get("post5_high_close")
    if p5_hc is None:
        p5_daily = item.get("post5_daily")
        if isinstance(p5_daily, dict) and p5_daily:
            closes_d = [
                float(v[2])
                for v in p5_daily.values()
                if isinstance(v, list) and len(v) >= 3 and v[2] is not None
            ]
            if closes_d:
                p5_hc = max(closes_d)
        if p5_hc is None and item.get("post5_last_close") is not None:
            p5_hc = item.get("post5_last_close")
    if p5_hc is not None and p5_days > 0:
        return {
            "high_close": float(p5_hc),
            "high": float(item["post5_high"]) if item.get("post5_high") is not None else None,
            "low": float(item["post5_low"]) if item.get("post5_low") is not None else None,
            "days": min(p5_days, 9),
            "locked": False,
            "is_legacy_p5": True,
        }

    return {"high_close": None, "high": None, "low": None, "days": 0, "locked": False, "is_legacy_p5": False}


def _analyze_top10_day_highlights(rec: dict, concept_cache: dict) -> dict:
    """
    統一計算單日雙榜亮點（供起漲榜、強勢榜與「✨ 雙榜與亮燈紀錄」分頁共用 100% 相同判定口徑）：
    1. 🔥 雙榜共振：同日同時入選「起漲轉折 Top 10」與「強勢鎖碼 Top 10」，且起漲分 ≥ 65
    2. 🎯 跨榜概念股亮燈：合併當日起漲榜與強勢榜並依「股票代號」去重，只要同一概念標籤涵蓋 ≥ 2 檔不同個股即亮燈
    """
    breakout_top10 = (rec.get("breakout_top10") or []) if isinstance(rec, dict) else []
    strong_top10 = (rec.get("top10") or []) if isinstance(rec, dict) else []

    brk_map: dict[str, tuple[int, dict]] = {}
    for i, it in enumerate(breakout_top10, 1):
        c_code = str((it or {}).get("code", "")).strip()
        if c_code and c_code not in brk_map:
            brk_map[c_code] = (i, it)

    str_map: dict[str, tuple[int, dict]] = {}
    for i, it in enumerate(strong_top10, 1):
        c_code = str((it or {}).get("code", "")).strip()
        if c_code and c_code not in str_map:
            str_map[c_code] = (i, it)

    dual_board_map: dict[str, dict] = {}
    dual_board_list: list[dict] = []
    for c_code, (b_rank, b_item) in brk_map.items():
        b_sc_val = int(b_item.get("breakout_score", 0) or 0)
        if c_code in str_map and b_sc_val >= 65:
            s_rank, _ = str_map[c_code]
            d_obj = {
                "code": c_code,
                "name": str(b_item.get("name", "")),
                "brk_rank": b_rank,
                "str_rank": s_rank,
                "brk_score": b_sc_val,
                "item": b_item,
            }
            dual_board_map[c_code] = d_obj
            dual_board_list.append(d_obj)

    # 依股票代號去重建立當日跨榜聯集（避免同一檔雙榜股被重複計數而誤亮族群燈）
    union_stocks: dict[str, dict] = {}
    for c_code, (b_rank, b_item) in brk_map.items():
        s_rank = str_map[c_code][0] if c_code in str_map else None
        tags_i = ((concept_cache.get(c_code) or {}).get("tags") or b_item.get("concepts") or [])[:2]
        union_stocks[c_code] = {
            "code": c_code,
            "name": str(b_item.get("name", "")),
            "item": b_item,
            "in_brk": True,
            "in_str": s_rank is not None,
            "brk_rank": b_rank,
            "str_rank": s_rank,
            "is_dual": c_code in dual_board_map,
            "tags": [str(t).strip() for t in tags_i if str(t).strip()],
        }
    for c_code, (s_rank, s_item) in str_map.items():
        if c_code in union_stocks:
            continue
        tags_i = ((concept_cache.get(c_code) or {}).get("tags") or s_item.get("concepts") or [])[:2]
        union_stocks[c_code] = {
            "code": c_code,
            "name": str(s_item.get("name", "")),
            "item": s_item,
            "in_brk": False,
            "in_str": True,
            "brk_rank": None,
            "str_rank": s_rank,
            "is_dual": False,
            "tags": [str(t).strip() for t in tags_i if str(t).strip()],
        }

    concept_stocks: dict[str, list[dict]] = {}
    concept_raw_counts: dict[str, dict[str, int]] = {}
    for stk in union_stocks.values():
        seen_tags: set[str] = set()
        for t_str in stk["tags"]:
            t_key = _norm_concept_tag(t_str)
            if t_key and t_key not in seen_tags:
                seen_tags.add(t_key)
                concept_stocks.setdefault(t_key, []).append(stk)
                rc = concept_raw_counts.setdefault(t_key, {})
                rc[t_str] = rc.get(t_str, 0) + 1

    concept_display: dict[str, str] = {
        k: min(rc.items(), key=lambda x: (-x[1], len(x[0]), x[0]))[0]
        for k, rc in concept_raw_counts.items()
    }

    lit_concepts: list[dict] = []
    for t_key, stk_list in concept_stocks.items():
        if len(stk_list) < 2:
            continue
        stk_sorted = sorted(
            stk_list,
            key=lambda s: (
                0 if s["is_dual"] else (1 if s["in_brk"] else 2),
                -(int((s["item"] or {}).get("score", 0) or 0)),
            ),
        )
        both_cnt = sum(1 for s in stk_sorted if s["in_brk"] and s["in_str"])
        only_brk = sum(1 for s in stk_sorted if s["in_brk"] and not s["in_str"])
        only_str = sum(1 for s in stk_sorted if s["in_str"] and not s["in_brk"])
        dist_parts = []
        if both_cnt:
            dist_parts.append(f"雙{both_cnt}")
        if only_brk:
            dist_parts.append(f"起{only_brk}")
        if only_str:
            dist_parts.append(f"強{only_str}")
        lit_concepts.append({
            "key": t_key,
            "name": concept_display[t_key],
            "count": len(stk_sorted),
            "stocks": stk_sorted,
            "both_cnt": both_cnt,
            "only_brk": only_brk,
            "only_str": only_str,
            "is_cross_board": bool(any(s["in_brk"] for s in stk_sorted) and any(s["in_str"] for s in stk_sorted)),
            "dist_label": "·".join(dist_parts),
        })

    # 亮燈分級排序：🔥 跨榜亮燈（起＋強皆有成員）優先於 📌 單榜亮燈（僅單榜內部撞概念）
    lit_concepts.sort(key=lambda x: (0 if x["is_cross_board"] else 1, -x["count"], x["name"]))
    cross_lit_concepts = [c for c in lit_concepts if c["is_cross_board"]]
    same_lit_concepts = [c for c in lit_concepts if not c["is_cross_board"]]
    lit_meta_map: dict[str, dict] = {c["key"]: c for c in lit_concepts}

    _same_board_style = ("rgba(100,116,139,0.20)", "#cbd5e1", "#64748b", "rgba(100,116,139,0.16)")
    dup_style_map: dict[str, tuple[str, str, str, str]] = {}
    cross_idx = 0
    for c_obj in lit_concepts:
        if c_obj["is_cross_board"]:
            dup_style_map[c_obj["key"]] = _TOP10_HL_PALETTES[cross_idx % len(_TOP10_HL_PALETTES)]
            cross_idx += 1
        else:
            dup_style_map[c_obj["key"]] = _same_board_style

    return {
        "dual_board_map": dual_board_map,
        "dual_board_list": dual_board_list,
        "lit_concepts": lit_concepts,
        "cross_lit_concepts": cross_lit_concepts,
        "same_lit_concepts": same_lit_concepts,
        "lit_meta_map": lit_meta_map,
        "dup_style_map": dup_style_map,
        "has_any": bool(dual_board_list or lit_concepts),
    }


@_top10_dialog_deco
def show_market_top10_dialog(saved_list: list):
    store = load_market_top10()
    now_dlg = datetime.now(TW_TZ)
    tw_today_str = now_dlg.strftime("%Y-%m-%d")

    jump_dt = st.session_state.pop("_top10_jump_date", "")
    if jump_dt:
        st.session_state["top10_view_date"] = jump_dt
    jump_notice_dt = st.session_state.pop("_top10_jump_notice", "")

    def _fmt_date_wd(d_str: str) -> str:
        try:
            return f"{d_str} {datetime.strptime(d_str, '%Y-%m-%d').strftime('%A')}"
        except Exception:
            return str(d_str)

    def _fmt_date_wd_short(d_str: str) -> str:
        try:
            return f"{d_str} ({datetime.strptime(d_str, '%Y-%m-%d').strftime('%a')})"
        except Exception:
            return str(d_str)

    def _build_date_options(hist_dict: dict) -> tuple[list[str], list[str]]:
        """合併已留存日期與近 5 個工作日（供漏掃日期直接選擇補掃）"""
        saved_dts = sorted(hist_dict.keys(), reverse=True)
        recent_wd: list[str] = []
        d_cursor = now_dlg
        # 盤中（14:00 前）尚未收盤，不把今日列為「未掃描」預設補掃選項，改從前一個工作日往回列 5 個工作日
        if d_cursor.weekday() < 5 and d_cursor.hour < 14:
            d_cursor = d_cursor - timedelta(days=1)
        for _ in range(14):
            if d_cursor.weekday() < 5:
                recent_wd.append(d_cursor.strftime("%Y-%m-%d"))
                if len(recent_wd) >= 5:
                    break
            d_cursor = d_cursor - timedelta(days=1)
        merged = sorted(set(saved_dts) | set(recent_wd), reverse=True)
        return saved_dts, merged

    pre_history = store.get("history") or {}
    pre_saved_dates, pre_all_dates = _build_date_options(pre_history)
    cur_sel_date = st.session_state.get("top10_view_date")
    if cur_sel_date not in pre_all_dates:
        cur_sel_date = pre_saved_dates[0] if pre_saved_dates else (pre_all_dates[0] if pre_all_dates else "")
    cur_is_saved = bool(cur_sel_date and cur_sel_date in pre_history)

    ctl_l, ctl_mid, ctl_r1, ctl_r2, ctl_r3 = st.columns([0.76, 1.54, 1.14, 1.04, 0.36], vertical_alignment="center")
    with ctl_r1:
        run_now = st.button("🔍 立即手動掃描", key="btn_run_top10_scan_now", type="primary", width="stretch")
    with ctl_r2:
        rescan_lbl = "🔁 重掃此日期" if cur_is_saved else "📥 補掃此日期"
        rescan_help = (
            f"以現行新規則重新掃描 {cur_sel_date}（歷史日期自動啟用防未來模式：停用最新主力5日排行，改加寬該日官方三大通道，並補算後 10 日最高收盤）"
            if cur_is_saved
            else (
                f"以歷史防未來模式精準補掃 {cur_sel_date} 雙榜（僅採用該日官方報價、法人與借券，不混入未來資料）"
                if cur_sel_date
                else "尚無可掃描日期"
            )
        )
        rescan_cur = st.button(
            rescan_lbl,
            key="btn_rescan_top10_view_date",
            type="secondary",
            disabled=not bool(cur_sel_date),
            help=rescan_help,
            width="stretch",
        )
    with ctl_r3:
        ask_del_cur = st.button(
            "🗑️",
            key="btn_ask_del_top10_view_date",
            type="secondary",
            disabled=not cur_is_saved,
            help=f"刪除 {cur_sel_date} 的雙榜歷史紀錄（同步更新至 GitHub）" if cur_is_saved else "此日期尚無留存紀錄",
            width="stretch",
        )

    if ask_del_cur and cur_is_saved:
        st.session_state["_top10_confirm_del_date"] = cur_sel_date

    scan_feedback = None
    pending_del_dt = st.session_state.get("_top10_confirm_del_date", "")
    if pending_del_dt and pending_del_dt != cur_sel_date:
        st.session_state.pop("_top10_confirm_del_date", None)
        pending_del_dt = ""

    if pending_del_dt and pending_del_dt in pre_history and not run_now and not rescan_cur:
        cf_msg, cf_ok, cf_no = st.columns([2.9, 0.95, 0.75], vertical_alignment="center")
        with cf_msg:
            st.warning(f"⚠️ 確定要刪除 **{_fmt_date_wd(pending_del_dt)}** 的雙榜歷史紀錄並同步至 GitHub 嗎？")
        with cf_ok:
            if st.button("✅ 確認刪除", key="btn_confirm_del_top10_date", type="primary", width="stretch"):
                del_res = delete_market_top10_date(pending_del_dt, sync_github=True)
                st.session_state.pop("_top10_confirm_del_date", None)
                if del_res.get("ok"):
                    store = del_res.get("store") or load_market_top10()
                    rem_dates = sorted((store.get("history") or {}).keys(), reverse=True)
                    st.session_state["top10_view_date"] = rem_dates[0] if rem_dates else ""
                    scan_feedback = ("ok", f"🗑️ {del_res.get('message')}")
                else:
                    scan_feedback = ("warn", del_res.get("message", "刪除失敗"))
        with cf_no:
            if st.button("取消", key="btn_cancel_del_top10_date", type="secondary", width="stretch"):
                st.session_state.pop("_top10_confirm_del_date", None)
                if _RERUN_HAS_SCOPE:
                    st.rerun(scope="fragment")
                else:
                    st.rerun()

    if run_now or (rescan_cur and cur_sel_date):
        st.session_state.pop("_top10_confirm_del_date", None)
        is_rescan_mode = bool(rescan_cur and cur_sel_date and not run_now)
        is_backfill_mode = bool(is_rescan_mode and not cur_is_saved)
        override_arg = cur_sel_date if is_rescan_mode else None
        init_txt = (
            f"準備精準補掃 {cur_sel_date} 雙榜..."
            if is_backfill_mode
            else (
                f"準備以最新規則重掃 {cur_sel_date} 雙榜..."
                if is_rescan_mode
                else "準備啟動全市場兩階段雙榜掃描..."
            )
        )
        prog_bar = st.progress(0.0, text=init_txt)
        try:
            scan_res = run_market_top10_scan(
                max_candidates=60,
                top_n=10,
                sync_github=True,
                progress_cb=lambda pct, msg: prog_bar.progress(pct, text=msg),
                target_date_override=override_arg,
            )
            prog_bar.empty()
            if scan_res.get("status") == "no_today_data":
                if is_backfill_mode:
                    scan_feedback = ("warn", f"⏳ 無法補掃 {cur_sel_date}：{scan_res.get('reason', '該日盤後資料尚未齊全或為休市日')}")
                elif is_rescan_mode:
                    scan_feedback = ("warn", f"⏳ 無法重掃 {cur_sel_date}：{scan_res.get('reason', '該日盤後資料尚未齊全')}")
                else:
                    scan_feedback = ("warn", f"⏳ 尚無今日（{scan_res.get('today', tw_today_str)}）資料：{scan_res.get('reason', '上市或上櫃盤後資料尚未完整公布')}")
                store = scan_res.get("store") or store
            else:
                store = scan_res.get("store") or load_market_top10()
                rec = scan_res.get("record") or {}
                st.session_state["top10_view_date"] = rec.get("anchor_date", override_arg or tw_today_str)
                b_cnt = len(rec.get("breakout_top10") or [])
                act_verb = (
                    "補掃完成"
                    if is_backfill_mode
                    else ("已以新規則重掃完成" if is_rescan_mode else "雙榜掃描完成")
                )
                scan_feedback = (
                    "ok",
                    f"{act_verb}！基準日 {_fmt_date_wd(rec.get('anchor_date', ''))}，共評估 {rec.get('evaluated_count')} 檔純市場候選股"
                    f"（起漲轉折上榜 {b_cnt} 檔），耗時 {rec.get('elapsed_sec')} 秒。",
                )
        except Exception as e:
            prog_bar.empty()
            scan_feedback = ("err", f"掃描過程發生異常：{e}")

    history = store.get("history") or {}
    saved_dates, all_date_options = _build_date_options(history)
    latest_saved_dt = saved_dates[0] if saved_dates else ""

    with ctl_l:
        st.markdown(
            "<div style='font-size:13.5px; color:#cbd5e1; font-weight:600;'>📅 榜單日期：</div>",
            unsafe_allow_html=True,
        )

    view_date = ""
    if all_date_options:
        if st.session_state.get("top10_view_date") not in all_date_options:
            st.session_state["top10_view_date"] = latest_saved_dt or all_date_options[0]

        def _fmt_opt_date(d: str) -> str:
            if d not in history:
                return f"{_fmt_date_wd(d)}（尚未掃描）"
            if d == tw_today_str:
                return f"{_fmt_date_wd(d)}（今日）"
            if d == latest_saved_dt:
                return f"{_fmt_date_wd(d)}（最新留存）"
            return _fmt_date_wd(d)

        with ctl_mid:
            view_date = st.selectbox(
                "回看榜單日期",
                options=all_date_options,
                format_func=_fmt_opt_date,
                key="top10_view_date",
                label_visibility="collapsed",
            )
    else:
        with ctl_mid:
            st.caption("尚無留存歷史榜單（最多保留 60 個交易日）")

    if jump_notice_dt:
        st.success(f"📅 榜單日期已切換至 **{_fmt_date_wd(jump_notice_dt)}**，請點選「🚀 起漲轉折 Top 10」或「🔥 強勢鎖碼 Top 10」查看當日完整雙榜。")

    if scan_feedback:
        lvl, msg = scan_feedback
        if lvl == "ok":
            st.success(msg)
        elif lvl == "warn":
            st.warning(msg)
        else:
            st.error(msg)
    elif view_date and view_date not in history:
        st.info(f"📅 **{_fmt_date_wd(view_date)}** 尚未留存掃描紀錄；請點擊右上方「📥 **補掃此日期**」精準補掃該日雙榜。")
    else:
        if now_dlg.weekday() >= 5:
            last_fri_str = (now_dlg - timedelta(days=now_dlg.weekday() - 4)).strftime("%Y-%m-%d")
            if last_fri_str not in history:
                st.info(f"ℹ️ 尚無最近交易日（{_fmt_date_wd(last_fri_str)}）掃描紀錄；可點擊「🔍 立即手動掃描」補掃最新交易日榜單。")
        elif now_dlg.hour < 14:
            prev_wd = now_dlg - timedelta(days=1)
            while prev_wd.weekday() >= 5:
                prev_wd -= timedelta(days=1)
            prev_wd_str = prev_wd.strftime("%Y-%m-%d")
            if prev_wd_str not in history:
                st.info(f"ℹ️ 尚無前一個交易日（{_fmt_date_wd(prev_wd_str)}）掃描紀錄；可點擊「🔍 立即手動掃描」，或在日期選單切換至該日按「📥 補掃此日期」。")
        elif tw_today_str not in history:
            st.info(f"ℹ️ 尚無今日（{_fmt_date_wd(tw_today_str)}）掃描紀錄；待上市與上櫃盤後資料皆公布後可點擊「🔍 立即手動掃描」補掃或更新。")

    if not history:
        return

    has_view_data = bool(view_date and view_date in history)
    data = history[view_date] if has_view_data else {}
    if has_view_data:
        ch = data.get("channel_stats") or {}
        diag = data.get("diagnostics") or {}
        rescan_tag = (
            "（歷史防未來模式）"
            if diag.get("historical_clean_mode")
            else ("（已重掃）" if diag.get("rescanned") else "")
        )
        warn_list = diag.get("warnings") or []
        warn_seg = f" ｜ ⚠️ {'；'.join(str(w) for w in warn_list)}" if warn_list else ""
        st.caption(
            f"掃描時間：**{data.get('scan_time', '-')}{rescan_tag}** ｜ 基準日：**{_fmt_date_wd(data.get('anchor_date', view_date))}** ｜ "
            f"純市場評估 **{data.get('evaluated_count', 0)}/{diag.get('selected', ch.get('selected', '?'))}** 檔"
            f"（上市 {diag.get('twse_ok', '?')} ＋ 上櫃 {diag.get('tpex_ok', '?')}）｜ 已保存 **{len(saved_dates)}/60** 日{warn_seg}"
        )
        drops = diag.get("drops") or {}
        drop_txt = "、".join(f"{k}:{v}" for k, v in drops.items()) if drops else "無異常剔除"
        ratio_seg = (
            f" ＋ 法人佔量({ch.get('ch_ratio_twse', 0)}/{ch.get('ch_ratio_tpex', 0)})"
            if ("ch_ratio_twse" in ch or "ch_ratio_tpex" in ch)
            else ""
        )
        st.caption(
            f"通道明細：主力5日({ch.get('ch_a_twse', 0)}/{ch.get('ch_a_tpex', 0)}){ratio_seg} ＋ "
            f"法人金額({ch.get('ch_b_twse', 0)}/{ch.get('ch_b_tpex', 0)}) ＋ "
            f"收紅量值({ch.get('ch_c_twse', 0)}/{ch.get('ch_c_tpex', 0)}) ｜ 剔除：{drop_txt}"
        )

    concept_cache = load_concept_cache()
    saved_set = set(saved_list or [])
    has_breakout_field = "breakout_top10" in data if has_view_data else False
    breakout_top10 = (data.get("breakout_top10") or []) if has_view_data else []
    strong_top10 = (data.get("top10") or []) if has_view_data else []
    day_hl = _analyze_top10_day_highlights(data, concept_cache) if has_view_data else {
        "dual_board_map": {}, "dual_board_list": [], "lit_concepts": [],
        "cross_lit_concepts": [], "same_lit_concepts": [], "lit_meta_map": {},
        "dup_style_map": {}, "has_any": False,
    }
    dual_board_map = day_hl["dual_board_map"]
    dates_up_to_view = [d for d in sorted(history.keys()) if d <= view_date] if has_view_data else []
    win_10_dates = dates_up_to_view[-10:]

    def _top10_pct_span(val: float | None) -> str:
        if val is None:
            return "—"
        col = "#ef5350" if val > 0 else ("#26a69a" if val < 0 else "#cbd5e1")
        return f'<span style="color:{col}; font-weight:700;">{val:+.1f}%</span>'

    def _fmt_post10_cell(item: dict) -> str:
        base_close = float(item.get("close", 0.0) or 0.0)
        m = _extract_post10_metrics(item)
        p10_hi_close = m["high_close"]
        p10_days = m["days"]
        p10_locked = m["locked"]
        is_legacy_p5 = m["is_legacy_p5"]

        if p10_hi_close is None or p10_days <= 0 or base_close <= 0:
            return '<span title="將於後續 10 個交易日掃描時自動記錄最高收盤價（滿 10 日鎖定，第 11 日起不再變動）" style="color:#64748b; font-size:0.76rem; cursor:help;">追蹤中</span>'

        hc_v = float(p10_hi_close)
        hc_pct = (hc_v - base_close) / base_close * 100.0
        hc_col = "#ef5350" if hc_pct > 0 else ("#26a69a" if hc_pct < 0 else "#cbd5e1")

        win_lbl = "舊5日" if is_legacy_p5 else "10日"
        tip_parts = []
        if m["high"] is not None:
            hi_v = float(m["high"])
            hi_pct = (hi_v - base_close) / base_close * 100.0
            tip_parts.append(f"{win_lbl}最高 {hi_v:,.2f} ({hi_pct:+.1f}%)")
        if m["low"] is not None:
            lo_v = float(m["low"])
            lo_pct = (lo_v - base_close) / base_close * 100.0
            tip_parts.append(f"{win_lbl}最低 {lo_v:,.2f} ({lo_pct:+.1f}%)")
        if is_legacy_p5:
            tip_parts.append("下次掃描自動補滿 10 日")

        tip_attr = html.escape(" ｜ ".join(tip_parts))
        prog_badge = (
            f' <span style="font-size:0.68rem; color:#94a3b8; background:#1e293b; padding:1px 4px; border-radius:3px;">{p10_days}/10</span>'
            if not p10_locked
            else ""
        )
        return (
            f'<span title="{tip_attr}" style="cursor:help;">'
            f'{hc_v:,.2f} <span style="color:{hc_col}; font-weight:700;">({hc_pct:+.1f}%)</span>'
            f'</span>{prog_badge}'
        )

    def _fmt_concept_pills_html(code: str, item: dict, style_map: dict, lit_meta_map: dict | None = None) -> str:
        c_entry = concept_cache.get(code) or {}
        c_tags = c_entry.get("tags") or item.get("concepts") or []
        base_tips = []
        if c_entry.get("industry"):
            base_tips.append(f"產業：{c_entry['industry']}")
        if c_entry.get("source"):
            src_map = {"gemini": "Gemini精煉", "moneydj": "MoneyDJ", "manual": "手動自訂"}
            base_tips.append(f"來源：{src_map.get(c_entry['source'], c_entry['source'])}")
        if not c_tags:
            return '<span style="color:#64748b; font-size:0.76rem;">—</span>'
        tag_pills = []
        for t in c_tags[:2]:
            t_str = str(t).strip()
            t_key = _norm_concept_tag(t_str)
            if t_key in style_map:
                bg_c, txt_c, bd_c, glow_c = style_map[t_key]
                meta_c = (lit_meta_map or {}).get(t_key) or {}
                is_cross = bool(meta_c.get("is_cross_board", True))
                tier_tip = (
                    "🔥 跨榜亮燈（起漲榜＋強勢榜皆有成員，族群接棒共振）"
                    if is_cross
                    else "📌 單榜內亮燈（僅單一榜單內部同概念，無跨榜接棒）"
                )
                pill_tip = html.escape("｜".join([tier_tip] + base_tips))
                if is_cross:
                    tag_pills.append(
                        f'<span title="{pill_tip}" style="cursor:help; font-size:0.73rem; padding:2px 7px; border-radius:4px; '
                        f'background:{bg_c}; color:{txt_c}; border:1px solid {bd_c}; font-weight:700; '
                        f'box-shadow:0 0 8px {glow_c}; white-space:nowrap;">'
                        f'🔥 {html.escape(t_str)}</span>'
                    )
                else:
                    tag_pills.append(
                        f'<span title="{pill_tip}" style="cursor:help; font-size:0.72rem; padding:2px 6px; border-radius:4px; '
                        f'background:{bg_c}; color:{txt_c}; border:1px dashed {bd_c}; font-weight:600; '
                        f'white-space:nowrap;">'
                        f'📌 {html.escape(t_str)}</span>'
                    )
            else:
                c_tip_attr = f' title="{html.escape("｜".join(base_tips))}"' if base_tips else ""
                tag_pills.append(
                    f'<span{c_tip_attr} style="cursor:help; font-size:0.72rem; padding:2px 6px; border-radius:4px; '
                    f'background:rgba(139,92,246,0.12); color:#c4b5fd; border:1px solid rgba(139,92,246,0.28); '
                    f'white-space:nowrap;">{html.escape(t_str)}</span>'
                )
        return " ".join(tag_pills)

    def _fmt_dt_mark_html(item: dict, pct: float) -> str:
        dt_pct_v = float(item.get("dt_vol_pct", 0.0) or 0.0)
        dt_buyers_list = item.get("dt_buyers") or []
        dt_who_txt = f"：{'、'.join(str(x) for x in dt_buyers_list[:4])}" if dt_buyers_list else ""
        sd_pct_v = float(item.get("single_dom_vol_pct", 0.0) or 0.0)
        sd_broker = str(item.get("single_dom_broker", "") or "")
        if dt_pct_v >= 12.0:
            if pct >= 8.0:
                dt_pen_note = "起漲分 -20 / 強勢榜排序 -8｜高度警戒隔日開高倒貨"
            elif pct >= 5.0:
                dt_pen_note = "起漲分 -10 / 強勢榜排序 -8｜留意隔日早盤倒貨震盪"
            else:
                dt_pen_note = "重度隔沖防護·起漲分 -8 / 強勢榜排序 -8｜留意早盤倒貨賣壓"
            dt_warn_tip = html.escape(f"當日隔日沖買超佔全天成交量 {dt_pct_v:.1f}%（{dt_pen_note}）{dt_who_txt}")
            return (
                f' <span title="{dt_warn_tip}" style="cursor:help; font-size:0.68rem; font-weight:700; '
                f'padding:1px 5px; border-radius:4px; background:rgba(239,68,68,0.22); '
                f'color:#fca5a5; border:1px solid rgba(239,68,68,0.55); white-space:nowrap;">⚡隔沖{dt_pct_v:.0f}%</span>'
            )
        if dt_pct_v >= 5.0:
            pen_hi = 12 if dt_pct_v >= 8.0 else 6
            pen_lo = 6 if dt_pct_v >= 8.0 else 3
            if pct >= 8.0:
                dt_pen_note = f"起漲分 -{pen_hi}｜留意隔日開高倒貨"
            elif pct >= 5.0:
                dt_pen_note = f"起漲分 -{pen_lo}｜留意早盤短線震盪"
            else:
                dt_pen_note = "漲幅未達 +5%·起漲分免扣｜留意早盤短線震盪"
            dt_warn_tip = html.escape(f"當日隔日沖買超佔全天成交量 {dt_pct_v:.1f}%（{dt_pen_note}）{dt_who_txt}")
            return (
                f' <span title="{dt_warn_tip}" style="cursor:help; font-size:0.68rem; font-weight:700; '
                f'padding:1px 5px; border-radius:4px; background:rgba(251,146,60,0.20); '
                f'color:#fdba74; border:1px solid rgba(251,146,60,0.52); white-space:nowrap;">⚡隔沖{dt_pct_v:.0f}%</span>'
            )
        if sd_pct_v >= 15.0:
            sd_who = f"（{sd_broker}）" if sd_broker else ""
            if pct >= 8.0:
                sd_pen_note = "起漲分 -8｜留意單日突襲鎖碼隔日倒貨"
            else:
                sd_pen_note = "漲幅未達 +8%·起漲分免扣｜可能為波段大戶／地緣買盤"
            sd_warn_tip = html.escape(f"單一本土分點{sd_who}單日買超佔全天成交量 {sd_pct_v:.1f}%（{sd_pen_note}）")
            return (
                f' <span title="{sd_warn_tip}" style="cursor:help; font-size:0.68rem; font-weight:700; '
                f'padding:1px 5px; border-radius:4px; background:rgba(251,146,60,0.20); '
                f'color:#fdba74; border:1px solid rgba(251,146,60,0.52); white-space:nowrap;">⚡單點{sd_pct_v:.0f}%</span>'
            )
        return ""

    def _fmt_stock_link_html(code: str, name: str) -> str:
        wantgoo_url = f"https://www.wantgoo.com/stock/{code}/technical-chart"
        return (
            f'<a class="top10-stk-link" href="{wantgoo_url}" target="_blank" rel="noopener noreferrer" '
            f'title="開啟玩股網 {html.escape(code)} {html.escape(name)} 技術分析">{html.escape(code)} {html.escape(name)}</a>'
        )

    def _render_top10_board(board_items: list[dict], board_mode: str):
        is_breakout = (board_mode == "breakout")
        hist_key = "breakout_top10" if is_breakout else "top10"

        if not has_view_data:
            st.info(f"📅 **{_fmt_date_wd(view_date)}** 尚未留存掃描紀錄；可點擊右上方「📥 補掃此日期」或切換至「✨ 雙榜與亮燈紀錄」回看歷史亮點。")
            return

        if is_breakout:
            st.caption(
                "📌 **純籌碼起漲轉折規則（無均線乖離限制）**：嚴格鎖定 `籌碼 65～75`（`65～72` 優先起漲、`>75` 歸類至強勢鎖碼榜）、`波段合力≥+6`、`中線趨勢≥+10`（趨勢 +8~+9 須搭配近 5/10 日趨勢翻多 ≥+8）、`主力廣度≥50%`；"
                "依黃金位階 (30) ＋ 中線翻多斜率 (30) ＋ 站穩 65 分第 3~10 日新鮮度 (20) ＋ 集中與動能加速 (20) 評分排序，"
                "並啟用隔日沖階梯防護（隔沖 `≥5%/8%/12%`：漲幅 `+5%~+7.9%` 扣 `3/6/10`、`≥+8%` 扣 `6/12/20`；重度隔沖 `≥12%` 即便漲幅 `<+5%` 仍扣 `8` 分；單一本土分點獨掃 `≥15%` 且漲幅 `≥+8%` 扣 `8` 分）。"
            )
            if not has_breakout_field:
                st.info("ℹ️ 此歷史日期為舊版單榜紀錄，尚未包含「起漲轉折 Top 10」；請切換至「🔥 強勢鎖碼 Top 10」檢視，或點擊右上方重新掃描最新交易日。")
                return
            if not board_items:
                st.warning(f"⏳ {view_date} 候選池中無個股落於 65～75 分起漲轉折區間，可切換至「🔥 強勢鎖碼 Top 10」觀察。")
                return
        else:
            st.caption("📌 **強勢鎖碼風向榜**：鎖定 `籌碼≥65` 且 `主力廣度≥50%`（排除籌碼分歧、不設上限），依 100% 純籌碼健康分數排序，承接 76～100 分主升龍頭與主流族群風向（當日重度隔日沖 `≥12%` 排序降權 `-8` 分，保留原分與紅標警示）。")
            if not board_items:
                st.warning(f"⏳ {view_date} 無有效上榜個股。")
                return

        # 近 10 個已掃描交易日上榜次數（分榜獨立統計）
        hit_dates_map: dict[str, list[str]] = {}
        valid_hist_days = 0
        for d_k in win_10_dates:
            if hist_key in history[d_k]:
                valid_hist_days += 1
            for row_h in (history[d_k].get(hist_key) or []):
                c_h = row_h.get("code")
                if c_h:
                    hit_dates_map.setdefault(c_h, []).append(d_k[5:].replace("-", "/"))
        win_len = max(1, valid_hist_days)

        # 亮燈分級顯示：🔥 跨榜亮燈（起＋強同族群接棒）vs 📌 單榜內亮燈
        cross_lit = day_hl.get("cross_lit_concepts") or []
        same_lit = day_hl.get("same_lit_concepts") or []
        lit_meta_map = day_hl.get("lit_meta_map") or {}
        dup_style_map = day_hl["dup_style_map"]

        if cross_lit or same_lit:
            bar_chunks = []
            if cross_lit:
                c_pills = []
                for c_obj in cross_lit:
                    k = c_obj["key"]
                    bg_c, txt_c, bd_c, glow_c = dup_style_map[k]
                    stk_tip = "跨榜共振亮燈（起漲＋強勢皆有成員）：" + "、".join(
                        f"{s['code']}{s['name']}({'雙榜' if s['is_dual'] else ('起漲' if s['in_brk'] else '強勢')})"
                        for s in c_obj["stocks"]
                    )
                    dist_seg = f' <span style="font-size:0.68rem; opacity:0.85; font-weight:600;">({c_obj["dist_label"]})</span>' if c_obj["dist_label"] else ""
                    c_pills.append(
                        f'<span title="{html.escape(stk_tip)}" style="cursor:help; font-size:0.74rem; padding:2px 8px; border-radius:999px; '
                        f'background:{bg_c}; color:{txt_c}; border:1px solid {bd_c}; font-weight:700; box-shadow:0 0 8px {glow_c};">'
                        f'🔥 {html.escape(c_obj["name"])} ×{c_obj["count"]}{dist_seg}</span>'
                    )
                bar_chunks.append(
                    f'<span style="font-size:0.78rem; color:#fde68a; font-weight:700;">🔥 跨榜亮燈：</span>'
                    + " ".join(c_pills)
                )
            if same_lit:
                s_pills = []
                for c_obj in same_lit:
                    k = c_obj["key"]
                    bg_c, txt_c, bd_c, _ = dup_style_map[k]
                    stk_tip = "單榜內亮燈（僅單一榜單內部同概念，無跨榜接棒）：" + "、".join(
                        f"{s['code']}{s['name']}({'雙榜' if s['is_dual'] else ('起漲' if s['in_brk'] else '強勢')})"
                        for s in c_obj["stocks"]
                    )
                    dist_seg = f' <span style="font-size:0.68rem; opacity:0.85;">({c_obj["dist_label"]})</span>' if c_obj["dist_label"] else ""
                    s_pills.append(
                        f'<span title="{html.escape(stk_tip)}" style="cursor:help; font-size:0.72rem; padding:2px 7px; border-radius:999px; '
                        f'background:{bg_c}; color:{txt_c}; border:1px dashed {bd_c}; font-weight:600;">'
                        f'📌 {html.escape(c_obj["name"])} ×{c_obj["count"]}{dist_seg}</span>'
                    )
                sep_html = '<span style="color:#475569; margin:0 2px;">｜</span>' if cross_lit else ""
                bar_chunks.append(
                    f'{sep_html}<span style="font-size:0.76rem; color:#94a3b8; font-weight:600;">📌 單榜亮燈：</span>'
                    + " ".join(s_pills)
                )
            st.markdown(
                f'<div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin:2px 0 8px 0;">'
                f'  {" ".join(bar_chunks)}'
                f'</div>',
                unsafe_allow_html=True,
            )

        rows_html = []
        for idx, item in enumerate(board_items, 1):
            code = item["code"]
            name = item.get("name", "")
            score = int(item.get("score", 0))
            s_col = "#ef5350" if score >= 70 else ("#fb7185" if score >= 65 else ("#26a69a" if score <= 30 else "#cbd5e1"))
            tr_s = int(item.get("trend_score", 0))
            mo_s = int(item.get("momentum_score", 0))
            dt_s = int(item.get("day_trade_score", 0) or 0)
            br_v = item.get("breadth_5d")
            br_seg = f" / 廣度 {float(br_v):.0f}%" if br_v is not None else ""
            dt_pct_v = float(item.get("dt_vol_pct", 0.0) or 0.0)
            dt_pct_seg = f" / 當日隔沖 {dt_pct_v:.1f}%" if dt_pct_v >= 5.0 else ""
            score_tip = html.escape(f"{item.get('sub_type', '')}（中線趨勢 {tr_s:+d} / 短線動能 {mo_s:+d} / 隔日沖 {dt_s:+d}{br_seg}{dt_pct_seg}）")

            concept_html = _fmt_concept_pills_html(code, item, dup_style_map, lit_meta_map)
            c5_txt = _top10_pct_span(item.get("conc_5d"))
            c20_txt = _top10_pct_span(item.get("conc_20d"))
            w20_txt = _top10_pct_span(item.get("wave_20d_ctrl"))
            pct = float(item.get("pct_chg", 0.0) or 0.0)
            p_col = "#ef5350" if pct > 0 else ("#26a69a" if pct < 0 else "#cbd5e1")
            post10_html = _fmt_post10_cell(item)

            dual_info = dual_board_map.get(str(code).strip())
            if dual_info:
                dual_tip = html.escape(
                    f"雙榜共振：起漲轉折 #{dual_info['brk_rank']}（起漲分 {dual_info['brk_score']}）＋ 強勢鎖碼 #{dual_info['str_rank']}"
                )
                dual_mark = (
                    f' <span title="{dual_tip}" style="cursor:help; font-size:0.68rem; font-weight:700; '
                    f'padding:1px 5px; border-radius:4px; background:rgba(245,158,11,0.22); '
                    f'color:#fde68a; border:1px solid rgba(245,158,11,0.55); white-space:nowrap;">🔥雙榜</span>'
                )
            else:
                dual_mark = ""

            dt_mark = _fmt_dt_mark_html(item, pct)
            saved_mark = ' <span style="font-size:0.68rem; padding:1px 5px; border-radius:4px; background:rgba(56,189,248,0.18); color:#7dd3fc;">已追蹤</span>' if code in saved_set else ""
            stock_link_html = _fmt_stock_link_html(code, name)

            h_dates = hit_dates_map.get(code, [])
            h_cnt = len(h_dates)
            h_tip = html.escape(f"近 {win_len} 個已掃描交易日上榜 {h_cnt} 次（{'、'.join(h_dates)}）")
            if h_cnt >= 3:
                hit_badge = f'<span title="{h_tip}" style="cursor:help; font-size:0.74rem; padding:2px 6px; border-radius:4px; background:rgba(239,83,80,0.20); color:#fca5a5; font-weight:700;">🔥 {h_cnt}次</span>'
            elif h_cnt == 2:
                hit_badge = f'<span title="{h_tip}" style="cursor:help; font-size:0.74rem; padding:2px 6px; border-radius:4px; background:rgba(245,158,11,0.20); color:#fcd34d; font-weight:700;">⚡ 2次</span>'
            else:
                hit_badge = f'<span title="{h_tip}" style="cursor:help; font-size:0.74rem; color:#94a3b8;">1次</span>'

            if is_breakout:
                b_sc = int(item.get("breakout_score", 0) or 0)
                b_col = "#f59e0b" if b_sc >= 75 else ("#fbbf24" if b_sc >= 65 else "#fde68a")
                c10_v = item.get("score_chg_10d")
                c5_v = item.get("score_chg_5d")
                t10_v = item.get("trend_chg_10d")
                t5_v = item.get("trend_chg_5d")
                if "consec_65" in item:
                    c_days_v = int(item.get("consec_65", 0) or 0)
                    c_th_lbl = "65分"
                else:
                    c_days_v = int(item.get("consec_60", 0) or 0)
                    c_th_lbl = "60分"
                b_tags = [str(tg) for tg in (item.get("breakout_tags") or [])[:3] if str(tg).strip()]
                b_tags_seg = f" ｜ 亮點：{' / '.join(b_tags)}" if b_tags else ""
                b_tip = html.escape(
                    (
                        f"10日總分 {c10_v:+d} / 5日總分 {c5_v:+d} ｜ 10日趨勢 {t10_v:+d} / 5日趨勢 {t5_v:+d} ｜ 連站{c_th_lbl} {c_days_v}日"
                        if (c10_v is not None and c5_v is not None and t10_v is not None and t5_v is not None)
                        else f"連站 {c_th_lbl}第 {c_days_v} 日（中線趨勢 {tr_s:+d} / 短線動能 {mo_s:+d}）"
                    )
                    + b_tags_seg
                )
                delta_v = c10_v if c10_v is not None else c5_v
                delta_lbl = "10日" if c10_v is not None else "5日"
                if delta_v is not None:
                    d_col = "#fca5a5" if delta_v > 0 else ("#80cbc4" if delta_v < 0 else "#94a3b8")
                    delta_seg = f' <span title="{delta_lbl}總分變動" style="color:{d_col}; font-size:0.74rem; font-weight:700;">({delta_v:+d})</span>'
                else:
                    delta_seg = ""

                rows_html.append(
                    f'<tr>'
                    f'  <td style="color:#fbbf24; font-weight:800;">#{idx}</td>'
                    f'  <td style="text-align:left;">{stock_link_html}{dual_mark}{dt_mark}{saved_mark}</td>'
                    f'  <td style="text-align:center;">{hit_badge}</td>'
                    f'  <td style="text-align:right; color:{b_col}; font-weight:800; font-size:0.96rem;"><span title="{b_tip}" style="cursor:help; border-bottom:1px dotted rgba(251,191,36,0.5);">{b_sc}</span></td>'
                    f'  <td style="text-align:right; color:{s_col}; font-weight:800;"><span title="{score_tip}" style="cursor:help;">{score}</span>{delta_seg}</td>'
                    f'  <td style="text-align:left;">{concept_html}</td>'
                    f'  <td style="text-align:right;">{c5_txt} / {c20_txt}</td>'
                    f'  <td style="text-align:right;">{float(item.get("close", 0)):,.2f} <span style="color:{p_col}; font-weight:700;">({pct:+.1f}%)</span></td>'
                    f'  <td style="text-align:right;">{post10_html}</td>'
                    f'</tr>'
                )
            else:
                rows_html.append(
                    f'<tr>'
                    f'  <td style="color:#fbbf24; font-weight:800;">#{idx}</td>'
                    f'  <td style="text-align:left;">{stock_link_html}{dual_mark}{dt_mark}{saved_mark}</td>'
                    f'  <td style="text-align:center;">{hit_badge}</td>'
                    f'  <td style="text-align:right; color:{s_col}; font-weight:800; font-size:0.95rem;"><span title="{score_tip}" style="cursor:help; border-bottom:1px dotted rgba(148,163,184,0.45);">{score}</span></td>'
                    f'  <td style="text-align:left;">{concept_html}</td>'
                    f'  <td style="text-align:right;">{c5_txt} / {c20_txt}</td>'
                    f'  <td style="text-align:right;">{w20_txt}</td>'
                    f'  <td style="text-align:right;">{float(item.get("close", 0)):,.2f} <span style="color:{p_col}; font-weight:700;">({pct:+.1f}%)</span></td>'
                    f'  <td style="text-align:right;">{post10_html}</td>'
                    f'</tr>'
                )

        if is_breakout:
            thead_html = (
                '<tr>'
                '  <th>名次</th><th style="text-align:left;">股票</th><th style="text-align:center;">近10日上榜</th><th>起漲分</th>'
                '  <th>籌碼 (10日)</th><th style="text-align:left;">概念股</th>'
                '  <th>5日 / 20日集中</th><th>收盤 (漲跌)</th><th>後10日最高收盤</th>'
                '</tr>'
            )
        else:
            thead_html = (
                '<tr>'
                '  <th>名次</th><th style="text-align:left;">股票</th><th style="text-align:center;">近10日上榜</th><th>籌碼分數</th>'
                '  <th style="text-align:left;">概念股</th><th>5日 / 20日集中</th><th>波段20日控盤</th>'
                '  <th>收盤 (漲跌)</th><th>後10日最高收盤</th>'
                '</tr>'
            )

        st.markdown(
            f'<div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="tbl-scroll"><table class="bt-table"><thead>{thead_html}</thead><tbody>{"".join(rows_html)}</tbody></table></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div style="font-size:0.8rem; color:#94a3b8; margin:10px 0 6px 0;">⚡ 一鍵切換檢視（已追蹤）或加入自選股建檔（新標的）：</div>', unsafe_allow_html=True)
        for row_start in (0, 5):
            chunk = board_items[row_start : row_start + 5]
            if not chunk:
                continue
            btn_cols = st.columns(5)
            for c_idx, item in enumerate(chunk):
                code = item["code"]
                name = item.get("name", "")
                in_db = code in saved_set
                lbl = f"👁️ {code} {name}" if in_db else f"➕ {code} {name}"
                with btn_cols[c_idx]:
                    if st.button(lbl, key=f"btn_top10_pick_{board_mode}_{view_date}_{code}", width="stretch"):
                        st.session_state["top10_dialog_open"] = False
                        if in_db:
                            st.session_state["active_stock"] = code
                        else:
                            st.session_state["pending_add_stock"] = code
                        st.rerun()

    def _render_highlights_history_tab():
        hl_filter = st.radio(
            "篩選歷史亮點類型",
            options=["全部亮點", "僅看 🔥雙榜", "僅看 🔥跨榜亮燈", "僅看 🎯全部亮燈"],
            horizontal=True,
            key="top10_hl_filter",
            label_visibility="collapsed",
        )

        matched_days: list[tuple[str, dict]] = []
        for d_h in sorted(history.keys(), reverse=True):
            hl_d = _analyze_top10_day_highlights(history[d_h], concept_cache)
            if hl_filter == "僅看 🔥雙榜":
                if hl_d["dual_board_list"]:
                    matched_days.append((d_h, hl_d))
            elif hl_filter == "僅看 🔥跨榜亮燈":
                if hl_d.get("cross_lit_concepts"):
                    matched_days.append((d_h, hl_d))
            elif hl_filter == "僅看 🎯全部亮燈":
                if hl_d["lit_concepts"]:
                    matched_days.append((d_h, hl_d))
            else:
                if hl_d["has_any"]:
                    matched_days.append((d_h, hl_d))

        st.caption(
            f"📌 依歷史實證將概念股亮燈分級：**🔥 跨榜亮燈**（起漲榜＋強勢榜皆有成員，族群接棒共振）優先於 **📌 單榜亮燈**（僅單榜內部撞概念）；"
            f"近 **{len(history)}** 個已掃描交易日中共有 **{len(matched_days)}** 日符合條件。"
        )
        if not matched_days:
            st.info("ℹ️ 目前留存歷史中尚未出現符合此篩選條件的交易日。")
            return

        show_dual_sec = hl_filter in ("全部亮點", "僅看 🔥雙榜")
        show_lit_sec = hl_filter in ("全部亮點", "僅看 🔥跨榜亮燈", "僅看 🎯全部亮燈")

        for idx_d, (d_h, hl_d) in enumerate(matched_days):
            dual_list = hl_d["dual_board_list"]
            lit_list = (hl_d.get("cross_lit_concepts") or []) if hl_filter == "僅看 🔥跨榜亮燈" else hl_d["lit_concepts"]
            d_style_map = hl_d["dup_style_map"]
            d_meta_map = hl_d.get("lit_meta_map") or {}

            title_parts = [f"📅 {_fmt_date_wd_short(d_h)}"]
            if dual_list and show_dual_sec:
                title_parts.append(f"🔥 雙榜 {len(dual_list)} 檔")
            if lit_list and show_lit_sec:
                cross_sub = [c for c in lit_list if c.get("is_cross_board")]
                same_sub = [c for c in lit_list if not c.get("is_cross_board")]
                if cross_sub:
                    c_preview = "、".join(f"{c['name']} ×{c['count']}" for c in cross_sub[:3])
                    if len(cross_sub) > 3:
                        c_preview += f" 等{len(cross_sub)}族"
                    title_parts.append(f"🔥 跨榜：{c_preview}")
                if same_sub:
                    s_preview = "、".join(f"{c['name']} ×{c['count']}" for c in same_sub[:2])
                    if len(same_sub) > 2:
                        s_preview += f" 等{len(same_sub)}族"
                    title_parts.append(f"📌 單榜：{s_preview}")

            with st.expander(" ｜ ".join(title_parts), expanded=(idx_d == 0)):
                # 1. 🔥 雙榜共振個股明細
                if dual_list and show_dual_sec:
                    st.markdown('<div style="font-size:0.82rem; font-weight:700; color:#fde68a; margin:2px 0 5px 0;">🔥 雙榜共振個股</div>', unsafe_allow_html=True)
                    d_rows = []
                    for d_obj in dual_list:
                        it = d_obj["item"]
                        code = d_obj["code"]
                        name = d_obj["name"]
                        sc_v = int(it.get("score", 0) or 0)
                        s_col = "#ef5350" if sc_v >= 70 else "#fb7185"
                        b_sc = int(d_obj["brk_score"])
                        pct = float(it.get("pct_chg", 0.0) or 0.0)
                        p_col = "#ef5350" if pct > 0 else ("#26a69a" if pct < 0 else "#cbd5e1")
                        dt_mark = _fmt_dt_mark_html(it, pct)
                        saved_mark = ' <span style="font-size:0.68rem; padding:1px 5px; border-radius:4px; background:rgba(56,189,248,0.18); color:#7dd3fc;">已追蹤</span>' if code in saved_set else ""
                        d_rows.append(
                            f'<tr>'
                            f'  <td style="text-align:left;">{_fmt_stock_link_html(code, name)}{dt_mark}{saved_mark}</td>'
                            f'  <td style="text-align:center; color:#cbd5e1;">起漲 #{d_obj["brk_rank"]} · 強勢 #{d_obj["str_rank"]}</td>'
                            f'  <td style="text-align:right;"><span style="color:#fbbf24; font-weight:800;">{b_sc}</span> / <span style="color:{s_col}; font-weight:800;">{sc_v}</span></td>'
                            f'  <td style="text-align:left;">{_fmt_concept_pills_html(code, it, d_style_map, d_meta_map)}</td>'
                            f'  <td style="text-align:right;">{float(it.get("close", 0)):,.2f} <span style="color:{p_col}; font-weight:700;">({pct:+.1f}%)</span></td>'
                            f'  <td style="text-align:right;">{_fmt_post10_cell(it)}</td>'
                            f'</tr>'
                        )
                    st.markdown(
                        '<div class="tbl-scroll"><table class="bt-table">'
                        '<thead><tr>'
                        '  <th style="text-align:left;">股票</th><th style="text-align:center;">雙榜名次</th>'
                        '  <th>起漲 / 籌碼</th><th style="text-align:left;">概念股</th>'
                        '  <th>入榜收盤 (漲跌)</th><th>後10日最高收盤</th>'
                        '</tr></thead>'
                        f'<tbody>{"".join(d_rows)}</tbody></table></div>',
                        unsafe_allow_html=True,
                    )

                # 2. 🎯 概念股亮燈族群明細（區分 🔥 跨榜亮燈 vs 📌 單榜亮燈）
                if lit_list and show_lit_sec:
                    top_m = "10px" if (dual_list and show_dual_sec) else "2px"
                    st.markdown(f'<div style="font-size:0.82rem; font-weight:700; color:#bae6fd; margin:{top_m} 0 5px 0;">🎯 概念股亮燈族群（🔥 跨榜接棒 ／ 📌 單榜內部）</div>', unsafe_allow_html=True)
                    c_rows = []
                    for c_obj in lit_list:
                        bg_c, txt_c, bd_c, glow_c = d_style_map[c_obj["key"]]
                        is_cross_c = bool(c_obj.get("is_cross_board"))
                        dist_seg = f' <span style="font-size:0.68rem; opacity:0.85;">({c_obj["dist_label"]})</span>' if c_obj["dist_label"] else ""
                        if is_cross_c:
                            c_pill = (
                                f'<span title="跨榜亮燈（起漲榜＋強勢榜皆有成員）" style="cursor:help; font-size:0.73rem; padding:2px 7px; border-radius:4px; '
                                f'background:{bg_c}; color:{txt_c}; border:1px solid {bd_c}; font-weight:700; box-shadow:0 0 8px {glow_c}; white-space:nowrap;">'
                                f'🔥 跨榜·{html.escape(c_obj["name"])} ×{c_obj["count"]}{dist_seg}</span>'
                            )
                        else:
                            c_pill = (
                                f'<span title="單榜亮燈（僅單一榜單內部同概念）" style="cursor:help; font-size:0.72rem; padding:2px 6px; border-radius:4px; '
                                f'background:{bg_c}; color:{txt_c}; border:1px dashed {bd_c}; font-weight:600; white-space:nowrap;">'
                                f'📌 單榜·{html.escape(c_obj["name"])} ×{c_obj["count"]}{dist_seg}</span>'
                            )
                        for s_i, stk in enumerate(c_obj["stocks"]):
                            it = stk["item"]
                            code = stk["code"]
                            name = stk["name"]
                            sc_v = int(it.get("score", 0) or 0)
                            s_col = "#ef5350" if sc_v >= 70 else ("#fb7185" if sc_v >= 65 else "#cbd5e1")
                            pct = float(it.get("pct_chg", 0.0) or 0.0)
                            p_col = "#ef5350" if pct > 0 else ("#26a69a" if pct < 0 else "#cbd5e1")
                            dt_mark = _fmt_dt_mark_html(it, pct)
                            saved_mark = ' <span style="font-size:0.68rem; padding:1px 5px; border-radius:4px; background:rgba(56,189,248,0.18); color:#7dd3fc;">已追蹤</span>' if code in saved_set else ""
                            if stk["is_dual"]:
                                src_badge = f'<span style="font-size:0.70rem; padding:1px 6px; border-radius:4px; background:rgba(245,158,11,0.20); color:#fde68a; border:1px solid rgba(245,158,11,0.48); font-weight:700;">🔥雙榜 #{stk["brk_rank"]}/#{stk["str_rank"]}</span>'
                            elif stk["in_brk"] and stk["in_str"]:
                                src_badge = f'<span style="font-size:0.70rem; padding:1px 6px; border-radius:4px; background:rgba(245,158,11,0.12); color:#fcd34d;">起漲 #{stk["brk_rank"]}·強勢 #{stk["str_rank"]}</span>'
                            elif stk["in_brk"]:
                                src_badge = f'<span style="font-size:0.70rem; padding:1px 6px; border-radius:4px; background:rgba(56,189,248,0.14); color:#7dd3fc;">🚀起漲 #{stk["brk_rank"]}</span>'
                            else:
                                src_badge = f'<span style="font-size:0.70rem; padding:1px 6px; border-radius:4px; background:rgba(239,83,80,0.14); color:#fca5a5;">🔥強勢 #{stk["str_rank"]}</span>'
                            c_rows.append(
                                f'<tr>'
                                f'  <td style="text-align:left;">{c_pill if s_i == 0 else ""}</td>'
                                f'  <td style="text-align:left;">{_fmt_stock_link_html(code, name)}{dt_mark}{saved_mark}</td>'
                                f'  <td style="text-align:center;">{src_badge}</td>'
                                f'  <td style="text-align:right; color:{s_col}; font-weight:800;">{sc_v}</td>'
                                f'  <td style="text-align:right;">{float(it.get("close", 0)):,.2f} <span style="color:{p_col}; font-weight:700;">({pct:+.1f}%)</span></td>'
                                f'  <td style="text-align:right;">{_fmt_post10_cell(it)}</td>'
                                f'</tr>'
                            )
                    st.markdown(
                        '<div class="tbl-scroll"><table class="bt-table">'
                        '<thead><tr>'
                        '  <th style="text-align:left;">亮燈概念</th><th style="text-align:left;">股票</th>'
                        '  <th style="text-align:center;">來源榜單</th><th>籌碼分數</th>'
                        '  <th>入榜收盤 (漲跌)</th><th>後10日最高收盤</th>'
                        '</tr></thead>'
                        f'<tbody>{"".join(c_rows)}</tbody></table></div>',
                        unsafe_allow_html=True,
                    )

                # 3. 一鍵跳轉該日完整雙榜按鈕
                _, jmp_col = st.columns([3.0, 1.5])
                with jmp_col:
                    if st.button(
                        f"📅 切換至 {d_h} 完整雙榜",
                        key=f"btn_hl_jump_{d_h}",
                        type="secondary",
                        width="stretch",
                    ):
                        st.session_state["_top10_jump_date"] = d_h
                        st.session_state["_top10_jump_notice"] = d_h
                        if _DIALOG_HAS_ON_DISMISS:
                            st.session_state["top10_dialog_open"] = True
                        if _RERUN_HAS_SCOPE:
                            st.rerun(scope="fragment")
                        else:
                            st.rerun()

    st.markdown(
        '<style>'
        '.top10-stk-link { color:#f8fafc !important; font-weight:700; text-decoration:none; border-bottom:1px dashed rgba(148,163,184,0.45); transition:color 0.15s, border-color 0.15s; }'
        '.top10-stk-link:hover { color:#38bdf8 !important; border-bottom-color:#38bdf8; }'
        '</style>',
        unsafe_allow_html=True,
    )

    tab_brk, tab_str, tab_hl = st.tabs([
        "🚀 起漲轉折 Top 10",
        "🔥 強勢鎖碼 Top 10",
        "✨ 雙榜與亮燈紀錄",
    ])
    with tab_brk:
        _render_top10_board(breakout_top10, "breakout")
    with tab_str:
        _render_top10_board(strong_top10, "strong")
    with tab_hl:
        _render_highlights_history_tab()

def get_saved_stocks() -> list:
    if not os.path.exists(DB_DIR):
        return []
    raw_ids = [f.split("_")[0] for f in os.listdir(DB_DIR) if f.endswith("_price.csv")]
    return load_stock_order(raw_ids)


def _get_stock_cache_key(stock_id: str) -> str:
    parts = []
    for suffix in ("_price.csv", "_chips.csv", "_aux.csv", "_meta.json"):
        p = os.path.join(DB_DIR, f"{stock_id}{suffix}")
        parts.append(f"{os.path.getmtime(p):.3f}" if os.path.exists(p) else "0")
    return "|".join(parts)


def _get_meta_mtime(stock_id: str) -> float:
    p = os.path.join(DB_DIR, f"{stock_id}_meta.json")
    return os.path.getmtime(p) if os.path.exists(p) else 0.0


@st.cache_data(show_spinner=False)
def _load_stock_meta_cached(stock_id: str, mtime: float) -> dict:
    if mtime <= 0:
        return {}
    meta_path = os.path.join(DB_DIR, f"{stock_id}_meta.json")
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_stock_meta(stock_id: str) -> dict:
    return _load_stock_meta_cached(stock_id, _get_meta_mtime(stock_id))


@st.cache_data(show_spinner=False)
def _load_stock_data_cached(stock_id: str, cache_key: str):
    price_path = os.path.join(DB_DIR, f"{stock_id}_price.csv")
    chips_path = os.path.join(DB_DIR, f"{stock_id}_chips.csv")
    aux_path = os.path.join(DB_DIR, f"{stock_id}_aux.csv")
    meta_path = os.path.join(DB_DIR, f"{stock_id}_meta.json")

    df_price_full = pd.read_csv(price_path)
    df_chips_full = pd.read_csv(chips_path)
    df_aux_full = None
    if os.path.exists(aux_path):
        try:
            df_aux_full = pd.read_csv(aux_path)
        except Exception:
            df_aux_full = None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta_saved = json.load(f)

    return df_price_full, df_chips_full, df_aux_full, meta_saved


@st.cache_data(show_spinner=False)
def _compute_daily_health_cached(
    stock_id: str,
    cache_key: str,
    _df_price_full: pd.DataFrame,
    _df_chips_full: pd.DataFrame,
    _df_aux_full: pd.DataFrame | None,
    _tdcc_history: list,
    issued_lots: float,
    model_ver: str = SCORE_MODEL_VERSION,
) -> pd.DataFrame:
    _ = model_ver
    return compute_daily_health_scores(
        df_price_full=_df_price_full,
        df_chips_full=_df_chips_full,
        df_aux_full=_df_aux_full,
        tdcc_history=_tdcc_history,
        issued_lots=issued_lots,
    )


@st.cache_data(ttl=86400, show_spinner=False)
def _cached_fetch_stock_name(stock_id: str) -> str:
    return fetch_stock_name(stock_id=stock_id)


def get_stock_display_label(stock_id: str) -> str:
    meta_data = _load_stock_meta(stock_id)
    name = str(meta_data.get("stock_name", "")).strip() if meta_data else ""
    if name:
        return f"{stock_id} {name}"

    fetched_name = _cached_fetch_stock_name(stock_id)
    if fetched_name:
        meta_path = os.path.join(DB_DIR, f"{stock_id}_meta.json")
        if os.path.exists(meta_path) and meta_data:
            try:
                meta_copy = dict(meta_data)
                meta_copy["stock_name"] = fetched_name
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta_copy, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        return f"{stock_id} {fetched_name}"

    return stock_id


@st.cache_data(show_spinner=False)
def _get_snap_date_score_cached(
    stock_id: str,
    cache_key: str,
    anchor_date: str,
    model_ver: str = SCORE_MODEL_VERSION,
) -> int | None:
    """計算指定基準日的籌碼健康分數（依檔案 mtime 與評分版本快取，與看板 100% 同口徑）"""
    _ = model_ver
    try:
        df_price_raw, df_chips_raw, df_aux_raw, meta_saved = _load_stock_data_cached(stock_id, cache_key)
        if df_price_raw is None or df_price_raw.empty or df_chips_raw is None or df_chips_raw.empty:
            return None
        df_p_full = df_price_raw.sort_values("date").reset_index(drop=True)
        df_c_full = df_chips_raw.sort_values("date").reset_index(drop=True)
        df_a_full = (
            df_aux_raw.sort_values("date").reset_index(drop=True)
            if (df_aux_raw is not None and not df_aux_raw.empty)
            else None
        )
        df_p_snap = df_p_full[df_p_full["date"].astype(str) <= anchor_date].reset_index(drop=True)
        df_c_snap = df_c_full[df_c_full["date"].astype(str) <= anchor_date].reset_index(drop=True)
        df_a_snap = (
            df_a_full[df_a_full["date"].astype(str) <= anchor_date].reset_index(drop=True)
            if df_a_full is not None
            else None
        )
        if df_p_snap.empty:
            return None

        tdcc_hist = meta_saved.get("tdcc_history", []) if isinstance(meta_saved, dict) else []
        issued_lots = float(meta_saved.get("issued_lots", 0.0) or 0.0) if isinstance(meta_saved, dict) else 0.0

        res = analyze_main_force(
            df_p_snap.tail(1),
            df_c_snap.tail(1),
            anchor_date,
            df_chips_full=df_c_snap,
            df_price_full=df_p_snap,
            concentrations={},
            df_aux_full=df_a_snap,
            tdcc_history=tdcc_hist,
            issued_lots=issued_lots,
        )
        sc = res.get("scenario") if isinstance(res, dict) else None
        if isinstance(sc, dict) and (not sc.get("is_incomplete")):
            score = sc.get("conviction_score")
            if score is not None and not pd.isna(score):
                return int(round(float(score)))
    except Exception:
        pass
    return None


@st.cache_data(show_spinner=False)
def _get_latest_score_and_sub_cached(
    stock_id: str,
    cache_key: str,
    model_ver: str = SCORE_MODEL_VERSION,
) -> tuple[int | None, str, int, bool]:
    """當 _meta.json 屬於舊評分版本時，以現行模型即時重算最新日分數與籌碼結構狀態（依 mtime 與版本快取）"""
    _ = model_ver
    try:
        df_price_raw, df_chips_raw, df_aux_raw, meta_saved = _load_stock_data_cached(stock_id, cache_key)
        if df_price_raw is None or df_price_raw.empty or df_chips_raw is None or df_chips_raw.empty:
            return None, "", 0, True
        df_p_full = df_price_raw.sort_values("date").reset_index(drop=True)
        df_c_full = df_chips_raw.sort_values("date").reset_index(drop=True)
        df_a_full = (
            df_aux_raw.sort_values("date").reset_index(drop=True)
            if (df_aux_raw is not None and not df_aux_raw.empty)
            else None
        )
        latest_dt = str(df_p_full["date"].iloc[-1])
        tdcc_hist = meta_saved.get("tdcc_history", []) if isinstance(meta_saved, dict) else []
        issued_lots = float(meta_saved.get("issued_lots", 0.0) or 0.0) if isinstance(meta_saved, dict) else 0.0

        res = analyze_main_force(
            df_p_full.tail(1),
            df_c_full.tail(1),
            latest_dt,
            df_chips_full=df_c_full,
            df_price_full=df_p_full,
            concentrations={},
            df_aux_full=df_a_full,
            tdcc_history=tdcc_hist,
            issued_lots=issued_lots,
        )
        sc = res.get("scenario") if isinstance(res, dict) else None
        if isinstance(sc, dict) and (not sc.get("is_incomplete")):
            score = sc.get("conviction_score")
            if score is not None and not pd.isna(score):
                return (
                    int(round(float(score))),
                    str(sc.get("sub_type", "") or ""),
                    int(sc.get("id", 0) or 0),
                    False,
                )
    except Exception:
        pass
    return None, "結算中", 0, True


@st.cache_data(show_spinner=False)
def _get_prev_complete_score_cached(
    stock_id: str,
    cache_key: str,
    model_ver: str = SCORE_MODEL_VERSION,
) -> int | None:
    """最新日尚在結算中時，往前回溯最近一個完整結算日並計算健康分數（依檔案 mtime 與版本快取）"""
    _ = model_ver
    try:
        df_price_raw, df_chips_raw, df_aux_raw, meta_saved = _load_stock_data_cached(stock_id, cache_key)
        if df_price_raw is None or df_price_raw.empty or df_chips_raw is None or df_chips_raw.empty:
            return None
        df_p_full = df_price_raw.sort_values("date").reset_index(drop=True)
        df_c_full = df_chips_raw.sort_values("date").reset_index(drop=True)
        df_a_full = (
            df_aux_raw.sort_values("date").reset_index(drop=True)
            if (df_aux_raw is not None and not df_aux_raw.empty)
            else None
        )

        dates = df_p_full["date"].astype(str).tolist()
        if len(dates) < 2:
            return None

        tdcc_hist = meta_saved.get("tdcc_history", []) if isinstance(meta_saved, dict) else []
        issued_lots = float(meta_saved.get("issued_lots", 0.0) or 0.0) if isinstance(meta_saved, dict) else 0.0

        for cand_dt in reversed(dates[-6:-1]):
            comp = check_chip_completeness(df_p_full, df_c_full, df_a_full, anchor_date=cand_dt)
            if not comp.get("is_complete"):
                continue
            df_p_snap = df_p_full[df_p_full["date"].astype(str) <= cand_dt].reset_index(drop=True)
            df_c_snap = df_c_full[df_c_full["date"].astype(str) <= cand_dt].reset_index(drop=True)
            df_a_snap = (
                df_a_full[df_a_full["date"].astype(str) <= cand_dt].reset_index(drop=True)
                if df_a_full is not None
                else None
            )
            res = analyze_main_force(
                df_p_snap.tail(1),
                df_c_snap.tail(1),
                cand_dt,
                df_chips_full=df_c_snap,
                df_price_full=df_p_snap,
                concentrations={},
                df_aux_full=df_a_snap,
                tdcc_history=tdcc_hist,
                issued_lots=issued_lots,
            )
            sc = res.get("scenario") if isinstance(res, dict) else None
            if isinstance(sc, dict) and (not sc.get("is_incomplete")):
                score = sc.get("conviction_score")
                if score is not None and not pd.isna(score):
                    return int(round(float(score)))
    except Exception:
        pass
    return None


@st.cache_data(show_spinner=False)
def _get_sidebar_swing_cached(
    stock_id: str,
    cache_key: str,
    long_entry: int,
    long_exit: int,
    short_entry: int,
    short_exit: int,
    round_trip_cost_pct: float,
    in_confirm_days: int,
    out_confirm_days: int,
    short_stop_loss_pct: float,
    long_min_breadth: float = 50.0,
    enable_strong_exempt: bool = True,
    model_ver: str = SCORE_MODEL_VERSION,
) -> dict:
    """依現行回測參數以輕量模式即時計算 C3 純做多主策略波段狀態，並以 (檔案 mtime + 策略參數 + 版本) 快取"""
    try:
        df_price_raw, df_chips_raw, df_aux_raw, meta_saved = _load_stock_data_cached(stock_id, cache_key)
        if df_price_raw is None or df_price_raw.empty or df_chips_raw is None or df_chips_raw.empty:
            return extract_swing_status(None)
        df_p_full = df_price_raw.sort_values("date").reset_index(drop=True)
        df_c_full = df_chips_raw.sort_values("date").reset_index(drop=True)
        df_a_full = (
            df_aux_raw.sort_values("date").reset_index(drop=True)
            if (df_aux_raw is not None and not df_aux_raw.empty)
            else None
        )
        tdcc_hist = meta_saved.get("tdcc_history", []) if isinstance(meta_saved, dict) else []
        issued_lots = float(meta_saved.get("issued_lots", 0.0) or 0.0) if isinstance(meta_saved, dict) else 0.0
        df_h = _compute_daily_health_cached(
            stock_id=stock_id,
            cache_key=cache_key,
            _df_price_full=df_p_full,
            _df_chips_full=df_c_full,
            _df_aux_full=df_a_full,
            _tdcc_history=tdcc_hist,
            issued_lots=issued_lots,
            model_ver=model_ver,
        )
        sim_r = simulate_swing_backtest(
            df_price_full=df_p_full,
            df_health=df_h,
            long_entry=long_entry,
            long_exit=long_exit,
            short_entry=short_entry,
            short_exit=short_exit,
            round_trip_cost_pct=round_trip_cost_pct,
            in_confirm_days=in_confirm_days,
            out_confirm_days=out_confirm_days,
            short_trend_max=-10,
            short_stop_loss_pct=short_stop_loss_pct,
            long_min_breadth=long_min_breadth,
            enable_strong_exempt=enable_strong_exempt,
            light_mode=True,
        )
        return extract_swing_status(sim_r)
    except Exception:
        return extract_swing_status(None)


def get_stock_sidebar_swing(stock_id: str) -> dict:
    """預設參數時優先讀取 _meta.json 預存 C3 純做多波段狀態（須同時符合現行評分版本與門檻簽章）；否則自動走輕量模式即時重算"""
    def_l_in = int(STRATEGY_PARAMS.get("bull_score_min", 65))
    def_l_out = int(STRATEGY_PARAMS.get("long_exit_score", 40))
    def_l_breadth = float(STRATEGY_PARAMS.get("long_entry_min_breadth", 50.0))
    def_in_c = int(STRATEGY_PARAMS.get("long_in_confirm_days", 1))
    def_out_c = int(STRATEGY_PARAMS.get("long_out_confirm_days", 2))
    def_s_in = int(STRATEGY_PARAMS.get("short_entry_score", 25))
    def_s_out = int(STRATEGY_PARAMS.get("short_exit_score", 45))

    l_in = int(st.session_state.get("bt_long_entry_std", def_l_in))
    l_out = int(st.session_state.get("bt_long_exit_std", def_l_out))
    l_breadth = float(st.session_state.get("bt_long_min_breadth", def_l_breadth))
    s_in = int(st.session_state.get("bt_short_entry_std", def_s_in))
    s_out = int(st.session_state.get("bt_short_exit_std", def_s_out))
    cost_pct = float(st.session_state.get("bt_cost_pct", 0.50))
    in_c_days = int(st.session_state.get("bt_in_confirm_days", def_in_c))
    out_c_days = int(st.session_state.get("bt_out_confirm_days", def_out_c))
    use_exempt = bool(st.session_state.get("bt_strong_exempt", True))
    s_sl = float(st.session_state.get("bt_short_sl_pct", 0.0))

    is_default = (
        l_in == def_l_in
        and l_out == def_l_out
        and abs(l_breadth - def_l_breadth) < 1e-6
        and s_in == def_s_in
        and s_out == def_s_out
        and abs(cost_pct - 0.50) < 1e-9
        and in_c_days == def_in_c
        and out_c_days == def_out_c
        and use_exempt is True
        and abs(s_sl) < 1e-9
    )
    if is_default:
        meta_data = _load_stock_meta(stock_id)
        sw_saved = meta_data.get("swing_status") if isinstance(meta_data, dict) else None
        expected_th = f"L{def_l_in}/{def_l_out}/B{int(round(def_l_breadth))}/E1/I{def_in_c}O{def_out_c}"
        if (
            isinstance(meta_data, dict)
            and meta_data.get("score_model_version") == SCORE_MODEL_VERSION
            and isinstance(sw_saved, dict)
            and sw_saved.get("thresholds") == expected_th
            and "sidebar_dot" in sw_saved
            and "badge_label" in sw_saved
        ):
            return sw_saved

    cache_key = _get_stock_cache_key(stock_id)
    return _get_sidebar_swing_cached(
        stock_id, cache_key, l_in, l_out, s_in, s_out, cost_pct, in_c_days, out_c_days, s_sl, l_breadth, use_exempt, SCORE_MODEL_VERSION
    )


def get_stock_sidebar_score_info(stock_id: str) -> tuple[str, str]:
    """回傳 (側邊欄分數文字, 狀態標籤)；若 _meta.json 為舊評分版本會自動以現行公式快取重算"""
    meta_data = _load_stock_meta(stock_id)
    if not meta_data:
        return "TBD", ""
    try:
        cache_key = _get_stock_cache_key(stock_id)
        if meta_data.get("score_model_version") == SCORE_MODEL_VERSION:
            sc = meta_data.get("scenario")
            if isinstance(sc, dict) and (not sc.get("is_incomplete")):
                score = sc.get("conviction_score")
                if score is not None and not pd.isna(score):
                    return str(int(round(float(score)))), str(sc.get("sub_type", "") or "")
        else:
            live_sc, live_sub, _, is_incomp = _get_latest_score_and_sub_cached(
                stock_id, cache_key, SCORE_MODEL_VERSION
            )
            if (not is_incomp) and live_sc is not None:
                return str(live_sc), live_sub

        prev_score = _get_prev_complete_score_cached(stock_id, cache_key, SCORE_MODEL_VERSION)
        if prev_score is not None:
            return f"前日:{prev_score}", "結算中"
        return "TBD", "結算中"
    except Exception:
        return "TBD", ""


def get_stock_sidebar_score(stock_id: str) -> str:
    """最新日已結算直接顯示分數；結算中自動顯示前一個完整日『前日:XX』，無完整歷史才顯示 TBD"""
    return get_stock_sidebar_score_info(stock_id)[0]


_STRUCTURE_DOT_MAP = {
    1: ("🔴", "1. 波段趨勢強多共振"),
    2: ("🟠", "2. 偏多吸籌／沉澱區"),
    3: ("⚪", "3. 籌碼中性／換手觀望"),
    4: ("🟡", "4. 籌碼分歧／少數硬撐"),
    5: ("🟢", "5. 波段全面發散（大戶撤退）"),
}


def get_stock_sidebar_structure(stock_id: str) -> dict:
    """回傳左側已存個股之最新籌碼結構色點與狀態名稱（對應 5 大籌碼結構矩陣，結算中顯示 ⏳）"""
    meta_data = _load_stock_meta(stock_id)
    if not meta_data:
        return {"dot": "⚪", "scenario_id": 0, "label": "尚無籌碼資料", "is_incomplete": True}
    try:
        sc_id = 0
        is_incomp = True
        sub_t = ""
        if meta_data.get("score_model_version") == SCORE_MODEL_VERSION:
            sc = meta_data.get("scenario")
            if isinstance(sc, dict) and (not sc.get("is_incomplete")):
                sc_id = int(sc.get("id", 0) or 0)
                sub_t = str(sc.get("sub_type", "") or "")
                is_incomp = False
        else:
            cache_key = _get_stock_cache_key(stock_id)
            live_sc, live_sub, live_id, live_incomp = _get_latest_score_and_sub_cached(
                stock_id, cache_key, SCORE_MODEL_VERSION
            )
            if (not live_incomp) and live_sc is not None:
                sc_id = live_id
                sub_t = live_sub
                is_incomp = False

        if is_incomp:
            return {"dot": "⏳", "scenario_id": 0, "label": "籌碼結算中", "is_incomplete": True}
        dot, lbl = _STRUCTURE_DOT_MAP.get(sc_id, ("⚪", sub_t or "籌碼中性"))
        return {"dot": dot, "scenario_id": sc_id, "label": lbl, "is_incomplete": False}
    except Exception:
        return {"dot": "⚪", "scenario_id": 0, "label": "籌碼中性", "is_incomplete": False}


@st.cache_data(show_spinner=False)
def _get_sidebar_3d_scores_cached(
    stock_id: str,
    cache_key: str,
    model_ver: str = SCORE_MODEL_VERSION,
) -> tuple[str, str]:
    """取得個股近 3 個交易日之籌碼健康分數變化（舊→新，例如 77 - 82 - 74），優先讀 _aux.csv 已鎖定分數達成 O(1) 載入"""
    _ = model_ver
    try:
        df_price_raw, df_chips_raw, df_aux_raw, meta_saved = _load_stock_data_cached(stock_id, cache_key)
        if df_price_raw is None or df_price_raw.empty or df_chips_raw is None or df_chips_raw.empty:
            return "TBD", ""

        df_p_full = df_price_raw.sort_values("date").reset_index(drop=True)
        all_dates = df_p_full["date"].astype(str).tolist()
        if not all_dates:
            return "TBD", ""

        recent_dates = all_dates[-3:]
        latest_dt = all_dates[-1]

        # 快速路徑：直接讀取 _aux.csv 中符合現行版本之已鎖定分數
        locked_map: dict[str, int] = {}
        df_a_full = None
        if df_aux_raw is not None and not df_aux_raw.empty:
            df_a_full = df_aux_raw.sort_values("date").reset_index(drop=True)
            if "locked_score_ver" in df_a_full.columns and "locked_health_score" in df_a_full.columns:
                sub_a = df_a_full[df_a_full["date"].astype(str).isin(recent_dates)]
                for _, row_a in sub_a.iterrows():
                    if str(row_a.get("locked_score_ver", "") or "").strip() == SCORE_MODEL_VERSION:
                        v_sc = pd.to_numeric(row_a.get("locked_health_score"), errors="coerce")
                        if pd.notna(v_sc):
                            locked_map[str(row_a["date"])] = int(round(float(v_sc)))

        meta_latest_score: int | None = None
        if isinstance(meta_saved, dict) and meta_saved.get("score_model_version") == SCORE_MODEL_VERSION:
            sc_m = meta_saved.get("scenario")
            if isinstance(sc_m, dict) and (not sc_m.get("is_incomplete")):
                raw_m = sc_m.get("conviction_score")
                if raw_m is not None and not pd.isna(raw_m):
                    meta_latest_score = int(round(float(raw_m)))

        df_c_full = None
        pairs: list[tuple[str, int | None]] = []
        for dt_v in recent_dates:
            if dt_v in locked_map:
                pairs.append((dt_v, locked_map[dt_v]))
                continue
            if df_c_full is None:
                df_c_full = df_chips_raw.sort_values("date").reset_index(drop=True)
            comp_opt = check_chip_completeness(df_p_full, df_c_full, df_a_full, anchor_date=dt_v)
            if not comp_opt.get("is_complete"):
                pairs.append((dt_v, None))
            elif dt_v == latest_dt and meta_latest_score is not None:
                pairs.append((dt_v, meta_latest_score))
            else:
                sc_v = _get_snap_date_score_cached(stock_id, cache_key, dt_v, model_ver)
                pairs.append((dt_v, sc_v))

        # 若前段為暖身期空值則略過；最新日若尚在結算中保留 ⏳
        while len(pairs) > 1 and pairs[0][1] is None:
            pairs.pop(0)

        if all(sc is None for _, sc in pairs):
            fallback_txt = get_stock_sidebar_score(stock_id)
            return fallback_txt, ""

        disp_tokens: list[str] = []
        tip_tokens: list[str] = []
        for idx_p, (dt_v, sc) in enumerate(pairs):
            short_d = dt_v[5:].replace("-", "/") if len(dt_v) >= 10 else dt_v
            if sc is not None:
                disp_tokens.append(str(sc))
                tip_tokens.append(f"{short_d}:{sc}")
            elif idx_p == len(pairs) - 1:
                disp_tokens.append("⏳")
                tip_tokens.append(f"{short_d}:結算中")
            else:
                disp_tokens.append("—")
                tip_tokens.append(f"{short_d}:—")

        trend_txt = " - ".join(disp_tokens)
        tip_txt = "近3日分數：" + " → ".join(tip_tokens)
        return trend_txt, tip_txt
    except Exception:
        return get_stock_sidebar_score(stock_id), ""


def get_stock_sidebar_3d_trend(stock_id: str) -> tuple[str, str]:
    """回傳側邊欄 (近3日分數變化字串, 含日期之懸浮說明)"""
    return _get_sidebar_3d_scores_cached(stock_id, _get_stock_cache_key(stock_id), SCORE_MODEL_VERSION)

def parse_manual_date(text: str, fallback: str) -> str:
    raw = text.strip()
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 8:
        try:
            return datetime.strptime(digits, "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            pass
    m = re.match(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$", raw)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return fallback


def _span_num(val: int, suffix: str = " 張", invert_color: bool = False) -> str:
    if val == 0:
        return f'<span style="color:#cbd5e1; font-weight:700;">0{suffix}</span>'
    is_bull_color = (val < 0) if invert_color else (val > 0)
    color = "#ef5350" if is_bull_color else "#26a69a"
    return f'<span style="color:{color}; font-weight:700;">{val:+,}{suffix}</span>'


def _span_float(val: float, suffix: str = "%", invert_color: bool = False) -> str:
    if abs(val) < 1e-9:
        return f'<span style="color:#cbd5e1; font-weight:700;">0.00{suffix}</span>'
    is_bull_color = (val < 0) if invert_color else (val > 0)
    color = "#ef5350" if is_bull_color else "#26a69a"
    return f'<span style="color:{color}; font-weight:700;">{val:+.2f}{suffix}</span>'


def _span_delta_score(val: int) -> str:
    if val > 0:
        return f'<span style="color:#ef5350; font-weight:700;">{val:+d}</span>'
    elif val < 0:
        return f'<span style="color:#26a69a; font-weight:700;">{val:+d}</span>'
    return '<span style="color:#94a3b8; font-weight:600;">0</span>'


def _span_streak(streak: int) -> str:
    if streak > 0:
        return f'<span style="color:#ef5350; font-weight:700;">連買 {streak} 日</span>'
    elif streak < 0:
        return f'<span style="color:#26a69a; font-weight:700;">連賣 {abs(streak)} 日</span>'
    return '<span style="color:#94a3b8;">持平</span>'


def _span_ctrl(pct: float) -> str:
    color = "#ef5350" if pct > 0 else ("#26a69a" if pct < 0 else "#94a3b8")
    return f'<span style="color:{color}; font-weight:700;">{pct:+.1f}%</span>'


def _span_zscore(z_val: float | None, z_samples: int = 0) -> str:
    if z_val is None:
        if z_samples > 0:
            return f'<span class="conc-z-pending" title="需累積滿 15 個交易日同口徑官方集中度快照才會啟用 Z-Score">Z累積 {z_samples}/15日</span>'
        return ""
    if z_val >= STRATEGY_PARAMS["z_bull_min"]:
        col = "#ef5350"
    elif z_val <= STRATEGY_PARAMS["z_bear_max"]:
        col = "#26a69a"
    else:
        col = "#cbd5e1"
    return f'<span class="conc-z" style="color:{col};">Z:{z_val:+.1f}σ</span>'


def _format_conc_card(label: str, info: dict) -> str:
    pct = info.get("pct") if isinstance(info, dict) else None
    net = info.get("net", 0) if isinstance(info, dict) else 0
    z_val = info.get("z_score") if isinstance(info, dict) else None
    z_samples = int(info.get("z_samples", 0)) if isinstance(info, dict) else 0

    if pct is None:
        return (
            f'<div class="conc-box">'
            f'  <div class="conc-box-left"><span class="conc-period">{label}</span>'
            f'  <span class="conc-val" style="color:#94a3b8;">待更新</span></div>'
            f'  <span class="conc-badge" style="background:#262e40; color:#94a3b8;">尚未公布</span>'
            f'</div>'
        )

    is_z_bull = (z_val is not None and z_val >= STRATEGY_PARAMS["z_bull_min"])
    is_z_bear = (z_val is not None and z_val <= STRATEGY_PARAMS["z_bear_max"])

    if pct >= 10.0 or (pct > 0 and is_z_bull):
        color, badge_bg, badge_txt = "#ef5350", "rgba(239,83,80,0.18)", "🔥 顯著集中"
    elif pct >= 3.0:
        color, badge_bg, badge_txt = "#ef5350", "rgba(239,83,80,0.14)", "📈 偏多吸籌"
    elif pct <= -10.0 or (pct < 0 and is_z_bear):
        color, badge_bg, badge_txt = "#26a69a", "rgba(38,166,154,0.18)", "⚠️ 顯著發散"
    elif pct <= -3.0:
        color, badge_bg, badge_txt = "#26a69a", "rgba(38,166,154,0.14)", "📉 籌碼微散"
    else:
        color, badge_bg, badge_txt = "#cbd5e1", "rgba(148,163,184,0.14)", "⚪ 籌碼中性"

    net_tag = f"（淨額 {net:+,} 張）" if net != 0 else ""
    return (
        f'<div class="conc-box">'
        f'  <div class="conc-box-left">'
        f'    <span class="conc-period">{label}{net_tag}</span>'
        f'    <div class="conc-val-row">'
        f'      <span class="conc-val" style="color:{color};">{pct:+.2f}%</span>'
        f'      {_span_zscore(z_val, z_samples)}'
        f'    </div>'
        f'  </div>'
        f'  <span class="conc-badge" style="background:{badge_bg}; color:{color};">{badge_txt}</span>'
        f'</div>'
    )


def _aux_badge(text: str, level: str) -> str:
    style_map = {
        "bull": ("#fca5a5", "rgba(239,83,80,0.16)"),
        "bear": ("#80cbc4", "rgba(38,166,154,0.16)"),
        "warn": ("#fcd34d", "rgba(245,158,11,0.16)"),
        "info": ("#94a3b8", "#232a3b"),
    }
    col, bg = style_map.get(level, style_map["info"])
    return f'<span class="aux-badge" style="color:{col}; background:{bg};">{text}</span>'


def _render_aux_dashboard(
    breadth_info: dict | None,
    margin_info: dict | None,
    sbl_info: dict | None,
    tdcc_info: dict | None,
    day_word: str = "當日",
) -> str:
    p = STRATEGY_PARAMS

    breadth_tip = (
        "<b>主力分點廣度比（排除隔日沖與無進出分點｜需 ≥ 6 家活躍波段分點才計分）：</b><br>"
        "計算公式：近 5 日淨買超波段分點家數 ÷ (買超家數 ＋ 賣超家數) × 100%。<br>"
        "• <b>🔥 群起共識 (+3分)：</b>5日集中度正且廣度 ≥ 65%（外資共識 ≥ 70% 或連 3 日 ≥ 60% 再 +1分）。<br>"
        "• <b>⚠️ 少數硬撐 (-2分)：</b>5日集中度雖為正，但廣度 ≤ 40%（多數追蹤大戶實為調節偷跑）。<br>"
        "• <b>📉 集體撤退 (-3分)：</b>5日集中度負且廣度 ≤ 35%（外資共識 ≤ 30% 再 -1分）。"
    )
    if breadth_info and breadth_info.get("breadth_5d") is not None:
        b5 = float(breadth_info["breadth_5d"])
        buy5 = int(breadth_info.get("buy_5d", 0) or 0)
        sell5 = int(breadth_info.get("sell_5d", 0) or 0)
        act5 = int(breadth_info.get("active_5d", 0) or 0)
        b1 = breadth_info.get("breadth_1d")
        fb5 = breadth_info.get("foreign_breadth_5d")
        fbuy5 = int(breadth_info.get("foreign_buy_5d", 0) or 0)
        fsell5 = int(breadth_info.get("foreign_sell_5d", 0) or 0)
        fact5 = int(breadth_info.get("foreign_active_5d", 0) or 0)
        few_hold = bool(breadth_info.get("few_holding_up", False))

        f_bull = (fb5 is not None and fact5 >= p["foreign_breadth_min_active"] and fb5 >= p["foreign_breadth_bull_pct"])
        f_bear = (fb5 is not None and fact5 >= p["foreign_breadth_min_active"] and fb5 <= p["foreign_breadth_bear_pct"])

        if act5 < p["breadth_min_active"]:
            b_html, b_col = _aux_badge(f"樣本不足({act5}家)", "info"), "#cbd5e1"
        elif few_hold:
            b_html, b_col = _aux_badge("⚠️ 少數硬撐", "warn"), "#fbbf24"
        elif b5 >= p["breadth_bull_pct"]:
            b_html, b_col = _aux_badge("🌐 外資齊買" if f_bull else "🔥 群起共識", "bull"), "#ef5350"
        elif b5 <= p["breadth_bear_pct"]:
            b_html, b_col = _aux_badge("🌐 外資齊賣" if f_bear else "📉 集體撤退", "bear"), "#26a69a"
        else:
            b_html, b_col = _aux_badge("⚪ 多空分歧", "info"), "#e2e8f0"

        if fact5 > 0 and fb5 is not None:
            f_col = "#ef5350" if fb5 >= p["foreign_breadth_bull_pct"] else ("#26a69a" if fb5 <= p["foreign_breadth_bear_pct"] else "#cbd5e1")
            f_seg = f'外資 <b>{fbuy5}買/{fsell5}賣</b> (<span style="color:{f_col}; font-weight:700;">{fb5:.0f}%</span>)'
        else:
            f_seg = "外資無進出"

        today_seg = f" ｜ {day_word} <b>{b1:.0f}%</b>" if b1 is not None else ""
        breadth_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head">'
            f'    <span class="aux-title">🧭 主力分點廣度<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{breadth_tip}</span></span></span>'
            f'    {b_html}'
            f'  </div>'
            f'  <div class="aux-main">5日 <span style="color:{b_col}; font-weight:700;">{b5:.0f}%</span> <span style="font-size:0.84rem; color:#cbd5e1; font-weight:600;">({buy5}買/{sell5}賣)</span></div>'
            f'  <div class="aux-sub">{f_seg}{today_seg}</div>'
            f'</div>'
        )
    else:
        breadth_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head"><span class="aux-title">🧭 主力分點廣度<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{breadth_tip}</span></span></span>{_aux_badge("⏳ 待更新", "warn")}</div>'
            f'  <div class="aux-main" style="color:#94a3b8;">待更新</div>'
            f'  <div class="aux-sub">尚未公布</div>'
            f'</div>'
        )

    margin_tip = (
        "<b>融資四象限交叉判讀（須通過 5 日變動佔 5 日總量 ≥ 3% 濾網）：</b><br>"
        "• <b>🔥 主力融資點火 (+4分)：</b>融資大增＋集中度正＋本土波段買盤達融資增量 50%（或主力廣度 ≥ 55%）。<br>"
        "• <b>⚠️ 散戶融資過熱 (-7分)：</b>融資大增＋集中度負或主力廣度／本土買盤不足（散戶槓桿擴散）。<br>"
        "• <b>🧹 融資清洗 (+7分)：</b>融資減少＋集中度正或主力廣度 ≥ 60%（散戶停損、主力承接）。<br>"
        "• <b>💨 融資退場發散 (-4分)：</b>融資減少＋集中度轉負且廣度偏弱（原主力融資結帳撤退）。"
    )
    if margin_info:
        m_bal = margin_info["latest_bal"]
        m_5d = margin_info["chg_5d"]
        m_5d_pct = margin_info["chg_5d_pct"]
        m_vol_pct = margin_info.get("chg_5d_vol_pct")
        sm_rat = margin_info["short_margin_ratio"]
        s_bal = margin_info["short_bal"]
        quad = int(margin_info.get("quadrant", 0) or 0)

        if quad == 1:
            m_badge, inv_col = _aux_badge("🔥 主力點火", "bull"), False
        elif quad == 2:
            m_badge, inv_col = _aux_badge("⚠️ 融資過熱", "bear"), True
        elif quad == 3:
            m_badge, inv_col = _aux_badge("🧹 融資清洗", "bull"), True
        elif quad == 4:
            m_badge, inv_col = _aux_badge("💨 融資退場", "bear"), False
        else:
            m_badge, inv_col = _aux_badge("⚪ 信用中性", "info"), True

        vol_seg = f" ｜ 佔量<b>{m_vol_pct:.1f}%</b>" if m_vol_pct is not None else ""
        margin_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head">'
            f'    <span class="aux-title">🧹 融資／券資比<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{margin_tip}</span></span></span>'
            f'    {m_badge}'
            f'  </div>'
            f'  <div class="aux-main">5日 {_span_num(m_5d, "張", invert_color=inv_col)} ({_span_float(m_5d_pct, "%", invert_color=inv_col)})</div>'
            f'  <div class="aux-sub">餘額 <b>{m_bal:,}</b>張{vol_seg} ｜ 券資比 <b style="color:#fbbf24;">{sm_rat:.1f}%</b> ({s_bal:,}張)</div>'
            f'</div>'
        )
    else:
        margin_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head"><span class="aux-title">🧹 融資／券資比<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{margin_tip}</span></span></span>{_aux_badge("⏳ 待更新", "warn")}</div>'
            f'  <div class="aux-main" style="color:#94a3b8;">待更新</div>'
            f'  <div class="aux-sub">尚未公布</div>'
            f'</div>'
        )

    sbl_tip = (
        "<b>外資與機構法人借券賣出餘額（含多空情境修正｜須達 5 日總量 ≥ 3% 濾網）：</b><br>"
        "• <b>🚀 借券回補 (+7分)：</b>偏多或止穩籌碼下借券大減，屬空方認輸回補。<br>"
        "• <b>ℹ️ 獲利回補 (0分)：</b>波段分點與集中度仍偏空時借券大減，屬空軍順勢獲利了結，不予多方加分。<br>"
        "• <b>🐻 空單加壓 (-7分)：</b>借券餘額顯著增加，空方避險／放空壓力升溫（偏多對作時減輕為 -3 分）。"
    )
    if sbl_info:
        sbl_bal = sbl_info["latest_bal"]
        sbl_5d = sbl_info["chg_5d"]
        sbl_pct = sbl_info["chg_5d_pct"]
        sbl_z = sbl_info.get("chg_5d_z")
        sbl_vol_pct = sbl_info.get("chg_5d_vol_pct")
        sbl_1d = sbl_info["chg_1d"]
        sbl_mode = str(sbl_info.get("sbl_mode", "") or "")
        sbl_vol_ok = True if sbl_vol_pct is None else (sbl_vol_pct >= p["credit_vol_ratio_min"])

        if sbl_mode == "profit_cover":
            sbl_badge = _aux_badge("ℹ️ 獲利回補", "info")
            main_sbl_html = f'5日 <span style="color:#cbd5e1; font-weight:700;">{sbl_5d:+,}張</span> (<span style="color:#cbd5e1; font-weight:700;">{sbl_pct:+.2f}%</span>)'
        elif sbl_mode == "bull_cover" or (not sbl_mode and sbl_vol_ok and sbl_5d < 0 and (sbl_pct <= p["sbl_cover_5d_pct"] or (sbl_z is not None and sbl_z <= p["z_bear_max"]))):
            sbl_badge = _aux_badge("🚀 借券回補", "bull")
            main_sbl_html = f'5日 {_span_num(sbl_5d, "張", invert_color=True)} ({_span_float(sbl_pct, "%", invert_color=True)})'
        elif sbl_mode == "bear_surge" or (not sbl_mode and sbl_vol_ok and sbl_5d > 0 and (sbl_pct >= p["sbl_surge_5d_pct"] or (sbl_z is not None and sbl_z >= p["z_bull_min"]))):
            sbl_badge = _aux_badge("🐻 空單加壓", "bear")
            main_sbl_html = f'5日 {_span_num(sbl_5d, "張", invert_color=True)} ({_span_float(sbl_pct, "%", invert_color=True)})'
        else:
            sbl_badge = _aux_badge("⚪ 空單持平", "info")
            main_sbl_html = f'5日 {_span_num(sbl_5d, "張", invert_color=True)} ({_span_float(sbl_pct, "%", invert_color=True)})'

        vol_seg = f" ｜ 佔量<b>{sbl_vol_pct:.1f}%</b>" if sbl_vol_pct is not None else ""
        sbl_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head">'
            f'    <span class="aux-title">🐻 借券賣出餘額<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{sbl_tip}</span></span></span>'
            f'    {sbl_badge}'
            f'  </div>'
            f'  <div class="aux-main">{main_sbl_html}</div>'
            f'  <div class="aux-sub">餘額 <b>{sbl_bal:,}</b>張{vol_seg} ｜ {day_word} {_span_num(sbl_1d, "張", invert_color=True)}</div>'
            f'</div>'
        )
    else:
        sbl_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head"><span class="aux-title">🐻 借券賣出餘額<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{sbl_tip}</span></span></span>{_aux_badge("⏳ 待更新", "warn")}</div>'
            f'  <div class="aux-main" style="color:#94a3b8;">待更新</div>'
            f'  <div class="aux-sub">尚未公布</div>'
            f'</div>'
        )

    tdcc_tip = "集保中心每週五公布之歸戶股權分散表，可破解主力拆單藏分點與匯撥。大戶比率上升且總股東人數減少為標準籌碼集中訊號（納入中線趨勢面 ±4 分；超過 14 天未更新自動歸零不計分）。"
    if tdcc_info:
        w1000 = tdcc_info["whale_1000_pct"]
        w1000_chg = tdcc_info.get("whale_1000_chg_1w")
        w400 = tdcc_info["whale_400_pct"]
        holders = tdcc_info["total_holders"]
        h_chg = tdcc_info.get("holders_chg_1w")
        t_dt = tdcc_info.get("date", "")
        is_stale = bool(tdcc_info.get("is_stale", False))
        chg_txt = _span_float(w1000_chg, "%") if w1000_chg is not None else '<span style="color:#94a3b8;">首週</span>'
        h_chg_txt = _span_num(h_chg, "人", invert_color=True) if h_chg is not None else "—"
        if is_stale:
            t_badge = _aux_badge("⚠️ 逾期 (0分)", "warn")
        elif w1000_chg is not None and w1000_chg >= 0.2 and (h_chg is None or h_chg < 0):
            t_badge = _aux_badge("🐋 大戶增持", "bull")
        elif w1000_chg is not None and w1000_chg <= -0.2 and (h_chg is None or h_chg > 0):
            t_badge = _aux_badge("⚠️ 大戶流出", "bear")
        else:
            t_badge = _aux_badge(t_dt or "每週更新", "info")
        tdcc_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head">'
            f'    <span class="aux-title">🐋 TDCC 集保大戶<span class="tip-wrap tip-down-left">ⓘ<span class="tip-box">{tdcc_tip}</span></span></span>'
            f'    {t_badge}'
            f'  </div>'
            f'  <div class="aux-main">千張 <b>{w1000:.2f}%</b>（週 {chg_txt}）</div>'
            f'  <div class="aux-sub">400張 <b>{w400:.2f}%</b> ｜ 股東 <b>{holders:,}</b>人（{h_chg_txt}）</div>'
            f'</div>'
        )
    else:
        tdcc_card = (
            f'<div class="aux-card">'
            f'  <div class="aux-head"><span class="aux-title">🐋 TDCC 集保大戶<span class="tip-wrap tip-down-left">ⓘ<span class="tip-box">{tdcc_tip}</span></span></span>{_aux_badge("每週更新", "info")}</div>'
            f'  <div class="aux-main" style="color:#94a3b8;">尚無資料</div>'
            f'  <div class="aux-sub">尚未公布</div>'
            f'</div>'
        )

    return f'<div class="aux-grid">{breadth_card}{margin_card}{sbl_card}{tdcc_card}</div>'


def _fmt_bt_pct(val: float | None, neutral_zero: bool = False) -> str:
    if val is None:
        return '<span style="color:#64748b;">—</span>'
    if neutral_zero and abs(val) < 1e-9:
        return '<span style="color:#cbd5e1; font-weight:600;">0.00%</span>'
    col = "#ef5350" if val > 0 else ("#26a69a" if val < 0 else "#cbd5e1")
    return f'<span style="color:{col}; font-weight:700;">{val:+.2f}%</span>'


def _fmt_bt_mdd(val: float | None) -> str:
    if val is None:
        return '<span style="color:#64748b;">—</span>'
    col = "#fca5a5" if val <= -20.0 else ("#fbbf24" if val <= -10.0 else "#80cbc4")
    return f'<span style="color:{col}; font-weight:700;">{val:.1f}%</span>'


def _fmt_bt_pr(trade_count: int, pr: float | None) -> str:
    if trade_count == 0:
        return '<span style="color:#64748b;">—</span>'
    if pr is None:
        return '<span style="color:#ef5350; font-weight:700;">全勝</span>'
    col = "#ef5350" if pr >= 1.5 else ("#fbbf24" if pr >= 1.0 else "#26a69a")
    return f'<span style="color:{col}; font-weight:700;">{pr:.2f}</span>'


def _fmt_bt_wr(trade_count: int, wr: float | None) -> str:
    if wr is None or trade_count == 0:
        return '<span style="color:#64748b;">—</span>'
    col = "#fca5a5" if wr >= 55.0 else ("#80cbc4" if wr < 40.0 else "#cbd5e1")
    return f'<span style="color:{col}; font-weight:700;">{wr:.1f}%</span>'


def _render_swing_summary_html(sim_res: dict) -> str:
    if not sim_res or not sim_res.get("valid"):
        return (
            '<div class="bt-panel">'
            '  <div class="bt-note">目前有效評分交易日樣本不足（需滿 20 日暖身期），尚無法進行籌碼波段模擬回測。</div>'
            '</div>'
        )

    strategies = sim_res["strategies"]
    order = sim_res["strategy_order"]
    bh = sim_res["bh"]
    params = sim_res.get("params") or {}
    l_in = int(params.get("long_entry", 65))
    l_out = int(params.get("long_exit", 40))
    l_breadth = float(params.get("long_min_breadth", 50.0))
    s_in = int(params.get("short_entry", 25))
    s_out = int(params.get("short_exit", 45))
    in_c_days = int(params.get("in_confirm_days", params.get("confirm_days", 1)))
    out_c_days = int(params.get("out_confirm_days", params.get("confirm_days", 2)))
    use_ex = bool(params.get("enable_strong_exempt", True))
    ex_sc = int(params.get("strong_exempt_score", STRATEGY_PARAMS.get("strong_exempt_score", 75)))
    ex_wv = float(params.get("strong_exempt_wave_ctrl", STRATEGY_PARAMS.get("strong_exempt_wave_ctrl", 5.0)))
    ex_br = float(params.get("strong_exempt_min_breadth", STRATEGY_PARAMS.get("strong_exempt_min_breadth", 40.0)))
    main_s = strategies.get("long_pure") or strategies.get("both_pure") or strategies[order[0]]

    rows_html = []
    for k in order:
        s = strategies[k]
        row_cls = "bt-row-highlight" if k == "long_pure" else ""
        cnt_txt = f"{s['trade_count']} 筆" + (" (含持倉)" if s.get("has_open") else "")
        hold_txt = f"{s['avg_hold_days']:.1f} 日" if s.get("avg_hold_days") is not None else "—"
        rows_html.append(
            f'<tr class="{row_cls}">'
            f'  <td>{s["label"]}</td>'
            f'  <td>{cnt_txt}</td>'
            f'  <td>{_fmt_bt_wr(s["trade_count"], s.get("win_rate"))}</td>'
            f'  <td>{_fmt_bt_pr(s["trade_count"], s.get("payoff_ratio"))}</td>'
            f'  <td>{_fmt_bt_pct(s.get("avg_ret_pct"))}</td>'
            f'  <td>{hold_txt}</td>'
            f'  <td>{_fmt_bt_pct(s.get("total_ret_pct"), neutral_zero=True)}</td>'
            f'  <td>{_fmt_bt_mdd(s.get("mdd_pct"))}</td>'
            f'  <td>{s.get("next_signal", "")}</td>'
            f'</tr>'
        )

    rows_html.append(
        f'<tr class="bt-row-bh">'
        f'  <td>📌 同期買進持有 (Buy &amp; Hold)</td>'
        f'  <td>1 筆</td><td>—</td><td>—</td><td>—</td>'
        f'  <td>{sim_res["total_days"]} 日</td>'
        f'  <td>{_fmt_bt_pct(bh.get("total_ret_pct"), neutral_zero=True)}</td>'
        f'  <td>{_fmt_bt_mdd(bh.get("mdd_pct"))}</td>'
        f'  <td>基準對照（{sim_res["start_date"][5:]} ~ {sim_res["end_date"][5:]}）</td>'
        f'</tr>'
    )

    compare_block_html = ""
    cmp_list = sim_res.get("threshold_compare") or []
    if cmp_list:
        cmp_rows = []
        for item in cmp_list:
            row_cls = "bt-row-highlight" if item.get("is_current") else ""
            cur_tag = (
                ' <span style="font-size:0.71rem; padding:1px 6px; border-radius:4px; background:#f59e0b; color:#0f172a; font-weight:700; margin-left:4px;">目前設定</span>'
                if item.get("is_current") else ""
            )
            cnt_txt = f"{item['trade_count']} 筆" + (" (含持倉)" if item.get("has_open") else "")
            hold_txt = f"{item['avg_hold_days']:.1f} 日" if item.get("avg_hold_days") is not None else "—"
            cmp_rows.append(
                f'<tr class="{row_cls}">'
                f'  <td>{item["label"]}{cur_tag}</td>'
                f'  <td>{cnt_txt}</td>'
                f'  <td>{_fmt_bt_wr(item["trade_count"], item.get("win_rate"))}</td>'
                f'  <td>{_fmt_bt_pr(item["trade_count"], item.get("payoff_ratio"))}</td>'
                f'  <td>{_fmt_bt_pct(item.get("avg_ret_pct"))}</td>'
                f'  <td>{hold_txt}</td>'
                f'  <td>{_fmt_bt_pct(item.get("total_ret_pct"), neutral_zero=True)}</td>'
                f'  <td>{_fmt_bt_mdd(item.get("mdd_pct"))}</td>'
                f'</tr>'
            )
        compare_block_html = (
            f'<div class="bt-sub-title">🎯 籌碼門檻敏感度對照（C3 純做多｜尋找最佳進出場與廣度切點）</div>'
            f'<div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="tbl-scroll"><table class="bt-table">'
            f'  <thead><tr><th>門檻組合（做多進/廣度/出）</th><th>交易次數</th><th>勝率</th><th>賺賠比</th><th>單筆均報</th><th>平均持有</th><th>累積淨報酬</th><th>最大回撤 (MDD)</th></tr></thead>'
            f'  <tbody>{"".join(cmp_rows)}</tbody>'
            f'</table></div>'
        )

    ex_rule_seg = (
        f"（若強多 ≥ {ex_sc} 分且 20 日控盤 ≥ {ex_wv:.0f}% 則豁免放寬至廣度 ≥ {ex_br:.0f}%）"
        if (use_ex and l_breadth > 0)
        else ""
    )
    b_rule_txt = f"且近 5 日主力廣度 ≥ {l_breadth:.0f}%{ex_rule_seg}" if l_breadth > 0 else "（不限廣度）"
    rules_note = (
        f"規則說明（100% 籌碼，不含均線）：進場連續 <b>{in_c_days}</b> 日／出場連續 <b>{out_c_days}</b> 日盤後達標 → <b>次日開盤價</b>執行進出，每筆來回扣除 <b>{sim_res['cost_pct']:.2f}%</b> 摩擦成本。"
        f"C3 純做多主策略：總分 ≥ {l_in} 分{b_rule_txt}進場、連 {out_c_days} 日 &lt; {l_out} 分出場（≤ 30 分為偏空警戒區，嚴禁逆勢抄底）；右側同時提供多空雙向與純放空對照組（放空 ≤ {s_in} 分且趨勢 ≤ -10 進場 / &gt; {s_out} 分回補）。"
        "「賺賠比」＝平均獲利交易報酬 ÷ 平均虧損交易幅度（≥ 1.5 代表大賺小賠）。"
    )

    return (
        f'<div class="bt-panel">'
        f'  <div class="bt-verdict">🎯 <b>籌碼波段總結（{sim_res["start_date"]} ~ {sim_res["end_date"]}｜共 {sim_res["total_days"]} 交易日）：</b>{sim_res["summary_text"]}</div>'
        f'  <div class="bt-signal-strip">'
        f'    <span>🧭 <b>C3 純做多主策略目前狀態／次日預告：</b>{main_s["next_signal"]}</span>'
        f'    <span style="font-size:0.76rem; color:#94a3b8;">已含單筆來回摩擦成本 {sim_res["cost_pct"]:.2f}%</span>'
        f'  </div>'
        f'  <div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="tbl-scroll"><table class="bt-table bt-table-main">'
        f'    <thead><tr><th>策略模式</th><th>交易次數</th><th>勝率</th><th>賺賠比</th><th>單筆均報</th><th>平均持有</th><th>累積淨報酬</th><th>最大回撤 (MDD)</th><th>目前狀態／次日開盤訊號</th></tr></thead>'
        f'    <tbody>{"".join(rows_html)}</tbody>'
        f'  </table></div>'
        f'  {compare_block_html}'
        f'  <div class="bt-note">{rules_note}</div>'
        f'</div>'
    )


def _render_trade_list_html(trades: list) -> str:
    if not trades:
        return '<div class="bt-note">此門檻設定於今年度有效區間內尚未觸發任何進場訊號。</div>'

    rows_html = []
    for t in trades:
        is_open = bool(t.get("is_open", False))
        row_cls = "trade-row-open" if is_open else ""
        dir_badge = (
            '<span style="font-size:0.72rem; padding:1px 6px; border-radius:4px; background:rgba(239,83,80,0.16); color:#fca5a5; font-weight:700;">做多</span>'
            if t["direction"] == "做多"
            else '<span style="font-size:0.72rem; padding:1px 6px; border-radius:4px; background:rgba(38,166,154,0.16); color:#80cbc4; font-weight:700;">放空</span>'
        )
        ret = float(t["net_ret_pct"])
        ret_col = "#ef5350" if ret > 0 else ("#26a69a" if ret < 0 else "#cbd5e1")
        exit_dt_txt = f"{t['exit_date']} (收盤)" if is_open else t["exit_date"]
        reason_style = 'style="color:#fbbf24; font-weight:700;"' if is_open else ""
        rows_html.append(
            f'<tr class="{row_cls}">'
            f'  <td style="color:#94a3b8;">#{t["no"]}</td>'
            f'  <td>{dir_badge}</td>'
            f'  <td>{t["entry_date"]}</td>'
            f'  <td>{t["entry_price"]:,.2f}</td>'
            f'  <td>{t["entry_score"]} 分</td>'
            f'  <td>{exit_dt_txt}</td>'
            f'  <td>{t["exit_price"]:,.2f}</td>'
            f'  <td>{t["hold_days"]} 日</td>'
            f'  <td style="color:{ret_col}; font-weight:700;">{ret:+.2f}%</td>'
            f'  <td {reason_style}>{t["exit_reason"]}</td>'
            f'</tr>'
        )

    return (
        f'<div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="tbl-scroll"><table class="trade-table">'
        f'  <thead><tr><th>筆次</th><th>方向</th><th>進場日 (開盤)</th><th>進場價</th><th>觸發分數</th><th>出場日 (開盤)</th><th>出場價</th><th>持有天數</th><th>淨報酬</th><th>出場原因／狀態</th></tr></thead>'
        f'  <tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )


def _render_rank_table(
    title: str,
    data_dict: dict,
    val_color: str,
    empty_msg: str,
    broker_tags: dict | None = None,
) -> str:
    b_tags = broker_tags or {}
    rows = []
    for i, (k, v) in enumerate(data_dict.items()):
        tags = b_tags.get(k, [])
        short_tag = ""
        if (k in DAY_TRADE_BROKERS) or any("隔日沖" in t for t in tags):
            short_tag += ' <span title="高頻隔日沖分點" style="color:#fbbf24;">⚡</span>'
        if any("贏家" in t for t in tags):
            short_tag += ' <span title="歷史高勝率贏家分點" style="color:#f59e0b;">🏆</span>'
        rows.append(
            f'<tr>'
            f'  <td style="width:24px; color:#94a3b8;">#{i+1}</td>'
            f'  <td><b>{k}</b>{short_tag}</td>'
            f'  <td style="text-align:right; color:{val_color}; font-weight:700;">{v:+,} 張</td>'
            f'</tr>'
        )
    rows_html = "".join(rows) or f'<tr><td colspan="3" style="color:#94a3b8;">{empty_msg}</td></tr>'

    return (
        f'<table class="rank-table">'
        f'  <thead><tr><th colspan="3">{title}</th></tr></thead>'
        f'  <tbody>{rows_html}</tbody>'
        f'</table>'
    )


def _build_health_regime_bands(
    dates_series: pd.Series,
    sim_res: dict | None,
) -> tuple[list[tuple[int, int, str]], list[str]]:
    """直接讀取 simulate_swing_backtest 輸出的每日持倉序列，確保主圖紅綠背景與次日開盤進出點 100% 同日對齊"""
    n = len(dates_series)
    if n == 0:
        return [], []

    pos_by_date: dict[str, int] = {}
    if isinstance(sim_res, dict) and sim_res.get("valid"):
        sim_dates = sim_res.get("dates") or []
        strats_d = sim_res.get("strategies") or {}
        main_s = strats_d.get("long_pure") or strats_d.get("both_pure") or {}
        pos_series = main_s.get("pos_series") or []
        if len(sim_dates) == len(pos_series):
            pos_by_date = {str(d): int(p) for d, p in zip(sim_dates, pos_series)}

    regimes = []
    for dt_v in dates_series.astype(str).tolist():
        p_v = pos_by_date.get(dt_v, 0)
        regimes.append("bull" if p_v == 1 else ("bear" if p_v == -1 else "neutral"))

    bands = []
    cur_reg, start_i = None, 0
    for i, reg in enumerate(regimes):
        if reg != cur_reg:
            if cur_reg in ("bull", "bear"):
                bands.append((start_i, i - 1, cur_reg))
            cur_reg, start_i = reg, i
    if cur_reg in ("bull", "bear"):
        bands.append((start_i, n - 1, cur_reg))

    return bands, regimes


def _calc_rank_ic(s_factor: pd.Series, s_ret: pd.Series, min_samples: int = 15) -> float | None:
    """純 Pandas 計算 Spearman Rank IC（排序相關係數，不需 scipy）"""
    df_tmp = pd.DataFrame({
        "f": pd.to_numeric(s_factor, errors="coerce"),
        "r": pd.to_numeric(s_ret, errors="coerce"),
    }).dropna()
    if len(df_tmp) < min_samples:
        return None
    if df_tmp["f"].nunique() < 2 or df_tmp["r"].nunique() < 2:
        return None
    ic = df_tmp["f"].rank().corr(df_tmp["r"].rank())
    return round(float(ic), 3) if pd.notna(ic) else None


def _build_factor_diag_df(
    df_price_full: pd.DataFrame,
    df_health: pd.DataFrame,
    sim_res: dict | None,
) -> pd.DataFrame:
    """組裝「每日分數拆解與後續報酬」總表，並對齊標記回測的觸發日與開盤執行日"""
    if df_price_full is None or df_price_full.empty or df_health is None or df_health.empty:
        return pd.DataFrame()

    df_p = (
        df_price_full[["date", "close"]]
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )
    df_p["date"] = df_p["date"].astype(str)
    df_p["close"] = pd.to_numeric(df_p["close"], errors="coerce")
    df_p["pct_1d"] = df_p["close"].pct_change() * 100.0
    df_p["fwd_5d"] = (df_p["close"].shift(-5) / df_p["close"] - 1.0) * 100.0
    df_p["fwd_10d"] = (df_p["close"].shift(-10) / df_p["close"] - 1.0) * 100.0
    df_p["fwd_20d"] = (df_p["close"].shift(-20) / df_p["close"] - 1.0) * 100.0

    df_h = df_health.drop_duplicates(subset=["date"], keep="last").copy()
    df_h["date"] = df_h["date"].astype(str)
    df_m = df_p.merge(df_h, on="date", how="left")
    df_m["score_chg"] = pd.to_numeric(df_m["health_score"], errors="coerce").diff()

    # 對應波段多空雙向的觸發日 (T) 與實際開盤執行日 (T+1)
    all_dates = df_m["date"].tolist()
    date_to_idx = {d: idx for idx, d in enumerate(all_dates)}
    sig_map: dict[str, list[str]] = {}

    def _add_sig(dt_str: str, label: str):
        if not dt_str:
            return
        lst = sig_map.setdefault(dt_str, [])
        if label not in lst:
            lst.append(label)

    if isinstance(sim_res, dict) and sim_res.get("valid"):
        strats_diag = sim_res.get("strategies") or {}
        both_s = strats_diag.get("long_pure") or strats_diag.get("both_pure") or {}
        trades = both_s.get("trades") or []
        entry_by_date = {str(t["entry_date"]): t for t in trades}
        exit_by_date = {
            str(t["exit_date"]): t
            for t in trades
            if not t.get("is_open", False)
        }

        for t in trades:
            e_dt = str(t["entry_date"])
            e_dir = t["direction"]
            t_no = t["no"]
            prev_exit = exit_by_date.get(e_dt)
            is_rev_entry = (prev_exit is not None) and (prev_exit["no"] != t_no)

            if is_rev_entry:
                exec_lbl = "🔄 執行空翻多" if e_dir == "做多" else "🔄 執行多翻空"
                trig_lbl = "📩 觸發空翻多" if e_dir == "做多" else "📩 觸發多翻空"
            else:
                exec_lbl = "🔴 執行進多" if e_dir == "做多" else "🟢 執行進空"
                trig_lbl = "📩 觸發進多" if e_dir == "做多" else "📩 觸發進空"

            _add_sig(e_dt, exec_lbl)
            if e_dt in date_to_idx and date_to_idx[e_dt] > 0:
                _add_sig(all_dates[date_to_idx[e_dt] - 1], trig_lbl)

            if not t.get("is_open", False):
                x_dt = str(t["exit_date"])
                next_ent = entry_by_date.get(x_dt)
                is_direct_rev = (next_ent is not None) and (next_ent["no"] != t_no)
                if not is_direct_rev:
                    is_sl = "停損" in str(t.get("exit_reason", ""))
                    if is_sl:
                        x_exec_lbl, x_trig_lbl = "🛑 執行空損", "📩 觸發停損"
                    elif e_dir == "做多":
                        x_exec_lbl, x_trig_lbl = "⚪ 執行多出", "📩 觸發多出"
                    else:
                        x_exec_lbl, x_trig_lbl = "⚪ 執行空出", "📩 觸發空出"
                    _add_sig(x_dt, x_exec_lbl)
                    if x_dt in date_to_idx and date_to_idx[x_dt] > 0:
                        _add_sig(all_dates[date_to_idx[x_dt] - 1], x_trig_lbl)

        pa = both_s.get("pending_action")
        end_dt = str(sim_res.get("end_date", "") or "")
        if pa and end_dt:
            pa_map = {
                "enter_long": "📩 觸發明日進多",
                "enter_short": "📩 觸發明日進空",
                "rev_to_long": "📩 觸發明日空翻多",
                "rev_to_short": "📩 觸發明日多翻空",
                "exit": "📩 觸發明日平倉",
            }
            _add_sig(end_dt, pa_map.get(pa, "📩 觸發明日開盤"))

    df_m["signal_tag"] = [
        " ｜ ".join(sig_map.get(d, [])) for d in df_m["date"].tolist()
    ]

    # 僅保留暖身期後（有分數或結算中）的交易日
    has_score_mask = pd.to_numeric(df_m["health_score"], errors="coerce").notna()
    is_pending_mask = df_m["sub_type"].fillna("").astype(str) == "結算中"
    return df_m[has_score_mask | is_pending_mask].reset_index(drop=True)


def _render_factor_ic_table_html(df_diag: pd.DataFrame) -> str:
    """渲染「各子因子有效性與 Rank IC 診斷總表」"""
    df_valid = df_diag[pd.to_numeric(df_diag["health_score"], errors="coerce").notna()].copy()
    if len(df_valid) < 10:
        return '<div class="bt-note">有效評分交易日樣本不足（需滿 10 日），尚無法計算子因子統計。</div>'

    factor_defs = [
        ("health_score", "⭐ 籌碼總分 (0~100)", "total"),
        ("trend_score", "🌊 中線趨勢合計 (±30)", "layer"),
        ("trend_wave", " ├ 全體波段合力 (±16)", "sub"),
        ("trend_conc", " ├ 10/20日集中度 (±10)", "sub"),
        ("trend_tdcc", " └ TDCC 集保大戶 (±4)", "sub"),
        ("momentum_score", "⚡ 短線動能合計 (±20)", "layer"),
        ("mom_conc_breadth", " ├ 5日集中與廣度 (±6)", "sub"),
        ("mom_credit_sbl", " └ 融資與借券 (±14)", "sub"),
        ("day_trade", "⚡ 隔日沖濾網 (0~-10｜趨勢≤0)", "penalty"),
    ]

    def _fmt_ic(v: float | None) -> str:
        if v is None:
            return '<span style="color:#64748b;">—</span>'
        col = "#ef5350" if v >= 0.10 else ("#fca5a5" if v >= 0.03 else ("#26a69a" if v <= -0.10 else "#cbd5e1"))
        return f'<span style="color:{col}; font-weight:700;">{v:+.3f}</span>'

    def _fmt_ret_wr(sub_df: pd.DataFrame, ret_col: str) -> tuple[str, float | None]:
        s = pd.to_numeric(sub_df[ret_col], errors="coerce").dropna()
        n_s = len(s)
        if n_s == 0:
            return '<span style="color:#64748b;">—</span>', None
        avg_v = float(s.mean())
        wr_v = float((s > 0).mean() * 100.0)
        col = "#ef5350" if avg_v > 0 else ("#26a69a" if avg_v < 0 else "#cbd5e1")
        return (
            f'<span style="color:{col}; font-weight:700;">{avg_v:+.1f}%</span> '
            f'<span style="color:#94a3b8; font-size:0.74rem;">({wr_v:.0f}% / {n_s}日)</span>',
            avg_v,
        )

    rows_html = []
    for col, label, kind in factor_defs:
        if col not in df_valid.columns:
            continue
        s_f = pd.to_numeric(df_valid[col], errors="coerce")
        ic_5 = _calc_rank_ic(s_f, df_valid["fwd_5d"])
        ic_20 = _calc_rank_ic(s_f, df_valid["fwd_20d"])

        if kind == "total":
            pos_df = df_valid[s_f >= STRATEGY_PARAMS["bull_score_min"]]
            neg_df = df_valid[s_f <= STRATEGY_PARAMS["bear_score_max"]]
            active_days = int(((s_f >= STRATEGY_PARAMS["bull_score_min"]) | (s_f <= STRATEGY_PARAMS["bear_score_max"])).sum())
        else:
            pos_df = df_valid[s_f > 0]
            neg_df = df_valid[s_f < 0]
            active_days = int((s_f != 0).sum())

        if kind == "penalty":
            pos_txt, pos_avg = '<span style="color:#64748b;">無正分</span>', None
            neg_txt, neg_avg = _fmt_ret_wr(neg_df, "fwd_5d")
            zero_s5 = pd.to_numeric(df_valid[s_f == 0]["fwd_5d"], errors="coerce").dropna()
            zero_avg5 = float(zero_s5.mean()) if len(zero_s5) > 0 else None
            spread_v = (zero_avg5 - neg_avg) if (zero_avg5 is not None and neg_avg is not None) else None
            spread_txt = _fmt_bt_pct(spread_v) if spread_v is not None else '<span style="color:#64748b;">—</span>'
            if len(neg_df) < 3:
                verdict = '<span style="color:#94a3b8;">觸發樣本少</span>'
            elif neg_avg is not None and neg_avg < 0:
                verdict = '<span style="color:#fca5a5; font-weight:700;">🛡️ 避險有效 (後5日走弱)</span>'
            else:
                verdict = '<span style="color:#fcd34d;">⚪ 扣分後仍偏強</span>'
        else:
            pos_txt, pos_avg = _fmt_ret_wr(pos_df, "fwd_20d")
            neg_txt, neg_avg = _fmt_ret_wr(neg_df, "fwd_20d")
            spread_v = (pos_avg - neg_avg) if (pos_avg is not None and neg_avg is not None) else None
            spread_txt = _fmt_bt_pct(spread_v) if spread_v is not None else '<span style="color:#64748b;">—</span>'

            if active_days < 8 or (ic_20 is None and spread_v is None):
                verdict = '<span style="color:#94a3b8;">樣本不足</span>'
            elif (ic_20 is not None and ic_20 >= 0.15) or (spread_v is not None and spread_v >= 5.0):
                verdict = '<span style="color:#ef5350; font-weight:700;">🔥 核心有效</span>'
            elif (ic_20 is not None and ic_20 >= 0.05) or (spread_v is not None and spread_v >= 1.5):
                verdict = '<span style="color:#fca5a5; font-weight:700;">📈 偏有效</span>'
            elif (ic_20 is not None and ic_20 <= -0.10) or (spread_v is not None and spread_v <= -4.0):
                verdict = '<span style="color:#80cbc4; font-weight:700;">⚠️ 偏反指標</span>'
            else:
                verdict = '<span style="color:#cbd5e1;">⚪ 中性／一般</span>'

        row_cls = "bt-row-highlight" if kind == "total" else ("bt-row-bh" if kind == "layer" else "")
        rows_html.append(
            f'<tr class="{row_cls}">'
            f'  <td>{label}</td>'
            f'  <td>{active_days} / {len(df_valid)} 日</td>'
            f'  <td>{_fmt_ic(ic_5)}</td>'
            f'  <td>{_fmt_ic(ic_20)}</td>'
            f'  <td>{pos_txt}</td>'
            f'  <td>{neg_txt}</td>'
            f'  <td>{spread_txt}</td>'
            f'  <td style="text-align:left;">{verdict}</td>'
            f'</tr>'
        )

    return (
        f'<div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="tbl-scroll"><table class="bt-table bt-table-main">'
        f'  <thead><tr>'
        f'    <th>因子項目</th><th>觸發天數</th><th>5日 IC</th><th>20日 IC</th>'
        f'    <th>正分後20日均報 (勝率)</th><th>負分後20日均報 (勝率)</th><th>多空報酬差</th><th>診斷判讀</th>'
        f'  </tr></thead>'
        f'  <tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
        f'<div class="bt-note">'
        f'說明：<b>IC（Spearman 排序相關係數）</b>衡量「當日該項分數高低」與「未來 5／20 個交易日漲跌幅」的一致程度（&gt; +0.10 具領先鑑別力，&lt; -0.10 偏反指標）；'
        f'籌碼總分列之正／負分係對照現行門檻（≥{STRATEGY_PARAMS["bull_score_min"]} 分 vs ≤{STRATEGY_PARAMS["bear_score_max"]} 分）；隔日沖濾網僅為負向扣分，負分欄改顯示其<b>後 5 日均報</b>以驗證短線避險效果。'
        f'</div>'
    )


def _render_score_bucket_table_html(df_diag: pd.DataFrame) -> str:
    """渲染「籌碼分數區間報酬分布表」，輔助檢驗 65 / 40 / 25 / 45 門檻切點"""
    df_valid = df_diag[pd.to_numeric(df_diag["health_score"], errors="coerce").notna()].copy()
    if df_valid.empty:
        return '<div class="bt-note">尚無有效評分資料。</div>'

    s_sc = pd.to_numeric(df_valid["health_score"], errors="coerce")
    total_n = len(df_valid)
    buckets = [
        ("🔥 70 ～ 100 分（強多共振）", df_valid[s_sc >= 70]),
        ("📈 65 ～ 69 分（偏多吸籌／進場帶）", df_valid[(s_sc >= 65) & (s_sc < 70)]),
        ("🟡 60 ～ 64 分（偏多觀察／未達進場）", df_valid[(s_sc >= 60) & (s_sc < 65)]),
        ("⚪ 46 ～ 59 分（中性整理）", df_valid[(s_sc > 45) & (s_sc < 60)]),
        ("🟡 41 ～ 45 分（中性偏弱區）", df_valid[(s_sc > 40) & (s_sc <= 45)]),
        ("🟠 31 ～ 40 分（多方出場帶）", df_valid[(s_sc > 30) & (s_sc <= 40)]),
        ("🟢 26 ～ 30 分（綠燈警戒區）", df_valid[(s_sc > 25) & (s_sc <= 30)]),
        ("🐻 0 ～ 25 分（極度偏空／嚴禁抄底）", df_valid[s_sc <= 25]),
    ]

    def _stat_pair(sub_df: pd.DataFrame, col: str) -> tuple[str, str]:
        s = pd.to_numeric(sub_df[col], errors="coerce").dropna()
        if len(s) == 0:
            return '<span style="color:#64748b;">—</span>', '<span style="color:#64748b;">—</span>'
        avg_v = float(s.mean())
        wr_v = float((s > 0).mean() * 100.0)
        return _fmt_bt_pct(avg_v), _fmt_bt_wr(len(s), wr_v)

    rows_html = []
    for b_lbl, sub_df in buckets:
        cnt = len(sub_df)
        ratio = (cnt / total_n * 100.0) if total_n > 0 else 0.0
        r5, w5 = _stat_pair(sub_df, "fwd_5d")
        r10, _ = _stat_pair(sub_df, "fwd_10d")
        r20, w20 = _stat_pair(sub_df, "fwd_20d")
        rows_html.append(
            f'<tr>'
            f'  <td>{b_lbl}</td>'
            f'  <td>{cnt} 日 ({ratio:.1f}%)</td>'
            f'  <td>{r5}</td>'
            f'  <td>{w5}</td>'
            f'  <td>{r10}</td>'
            f'  <td>{r20}</td>'
            f'  <td>{w20}</td>'
            f'</tr>'
        )

    return (
        f'<div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="tbl-scroll"><table class="bt-table">'
        f'  <thead><tr>'
        f'    <th>籌碼分數區間</th><th>出現天數 (佔比)</th><th>後5日均報</th><th>後5日勝率</th>'
        f'    <th>後10日均報</th><th>後20日均報</th><th>後20日勝率</th>'
        f'  </tr></thead>'
        f'  <tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )


def _render_daily_breakdown_table_html(df_view: pd.DataFrame) -> str:
    """渲染可捲動、固定表頭的「歷史每日分數拆解明細表」"""
    if df_view is None or df_view.empty:
        return '<div class="bt-note">目前篩選條件下查無符合交易日。</div>'

    bull_min = int(STRATEGY_PARAMS.get("bull_score_min", 65))
    strong_bull_min = int(STRATEGY_PARAMS.get("strong_bull_score_min", 70))
    bear_max = int(STRATEGY_PARAMS.get("bear_score_max", 30))

    def _fmt_sub_int(val) -> str:
        if pd.isna(val):
            return '<span style="color:#64748b;">—</span>'
        return _span_delta_score(int(round(float(val))))

    def _fmt_pct_cell(val) -> str:
        if pd.isna(val):
            return '<span style="color:#64748b;">—</span>'
        v = float(val)
        col = "#ef5350" if v > 0 else ("#26a69a" if v < 0 else "#cbd5e1")
        return f'<span style="color:{col}; font-weight:600;">{v:+.1f}%</span>'

    rows_html = []
    for _, r in df_view.iterrows():
        sig_txt = str(r.get("signal_tag", "") or "")
        is_pending = pd.isna(r.get("health_score"))
        row_cls = "diag-row-pending" if is_pending else ("diag-row-sig" if sig_txt else "")

        if is_pending:
            score_cell = '<span style="color:#fbbf24; font-weight:700;">⏳ 結算中</span>'
        else:
            sc_int = int(round(float(r["health_score"])))
            s_col = "#ef5350" if sc_int >= strong_bull_min else ("#fb7185" if sc_int >= bull_min else ("#26a69a" if sc_int <= bear_max else "#e2e8f0"))
            chg_seg = ""
            if pd.notna(r.get("score_chg")) and abs(float(r["score_chg"])) >= 0.5:
                d_sc = int(round(float(r["score_chg"])))
                d_col = "#fca5a5" if d_sc > 0 else "#80cbc4"
                chg_seg = f' <span style="color:{d_col}; font-size:0.72rem;">({d_sc:+d})</span>'
            score_cell = f'<span style="color:{s_col}; font-weight:800;">{sc_int}</span>{chg_seg}'

        cl_txt = f'{float(r["close"]):,.2f}' if pd.notna(r.get("close")) else "—"
        st_txt = html.escape(str(r.get("sub_type", "") or ""))
        sig_html = f'<span style="color:#fde68a; font-weight:700;">{html.escape(sig_txt)}</span>' if sig_txt else '<span style="color:#475569;">—</span>'

        # 懸浮提示顯示該日關鍵原始數值（20日控盤 / 5日廣度 / 5日&20日集中度）
        raw_tips = []
        if pd.notna(r.get("wave_20d_ctrl")):
            raw_tips.append(f"波段20日控盤 {float(r['wave_20d_ctrl']):+.1f}%")
        if pd.notna(r.get("breadth_5d")):
            raw_tips.append(f"5日廣度 {float(r['breadth_5d']):.0f}%")
        if pd.notna(r.get("conc_5d")):
            raw_tips.append(f"5日集中 {float(r['conc_5d']):+.1f}%")
        if pd.notna(r.get("conc_20d")):
            raw_tips.append(f"20日集中 {float(r['conc_20d']):+.1f}%")
        tip_attr = f' title="{html.escape(" ｜ ".join(raw_tips))}"' if raw_tips else ""

        rows_html.append(
            f'<tr class="{row_cls}"{tip_attr}>'
            f'  <td><b>{r["date"]}</b></td>'
            f'  <td>{cl_txt}</td>'
            f'  <td>{_fmt_pct_cell(r.get("pct_1d"))}</td>'
            f'  <td>{_fmt_pct_cell(r.get("fwd_5d"))}</td>'
            f'  <td>{_fmt_pct_cell(r.get("fwd_20d"))}</td>'
            f'  <td>{score_cell}</td>'
            f'  <td style="border-left:1px solid #2b354b;">{_fmt_sub_int(r.get("trend_score"))}</td>'
            f'  <td>{_fmt_sub_int(r.get("trend_wave"))}</td>'
            f'  <td>{_fmt_sub_int(r.get("trend_conc"))}</td>'
            f'  <td>{_fmt_sub_int(r.get("trend_tdcc"))}</td>'
            f'  <td style="border-left:1px solid #2b354b;">{_fmt_sub_int(r.get("momentum_score"))}</td>'
            f'  <td>{_fmt_sub_int(r.get("mom_conc_breadth"))}</td>'
            f'  <td>{_fmt_sub_int(r.get("mom_credit_sbl"))}</td>'
            f'  <td style="border-left:1px solid #2b354b;">{_fmt_sub_int(r.get("day_trade"))}</td>'
            f'  <td>{st_txt}</td>'
            f'  <td>{sig_html}</td>'
            f'</tr>'
        )

    return (
        f'<div class="tbl-scroll-hint">← 左右滑動查看完整欄位 →</div><div class="diag-scroll">'
        f'  <table class="diag-table">'
        f'    <thead><tr>'
        f'      <th>日期</th><th>收盤</th><th>日漲跌</th><th>後5日</th><th>後20日</th>'
        f'      <th>總分 (變動)</th>'
        f'      <th style="border-left:1px solid #334155;">趨勢(±30)</th><th>合力(±16)</th><th>10/20集中(±10)</th><th>集保(±4)</th>'
        f'      <th style="border-left:1px solid #334155;">動能(±20)</th><th>5日/廣度(±6)</th><th>資/借(±14)</th>'
        f'      <th style="border-left:1px solid #334155;">隔日沖</th><th>狀態</th><th>回測訊號（觸發／執行）</th>'
        f'    </tr></thead>'
        f'    <tbody>{"".join(rows_html)}</tbody>'
        f'  </table>'
        f'</div>'
    )


def _parse_stock_codes_input(raw_text: str) -> list[str]:
    """解析單檔或批次輸入之台股代號（支援空白、逗號、頓號、分號或換行分隔，自動去重保序）"""
    tokens = [
        t.strip().upper()
        for t in re.split(r"[\s,，、;；/]+", str(raw_text or "").strip())
        if t.strip()
    ]
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _extract_sortable_labels(raw_val) -> list[str]:
    """相容 streamlit-sortables 回傳的字串清單與 session_state 內部容器 dict 結構"""
    if isinstance(raw_val, dict):
        return [x for x in (raw_val.get("items") or []) if isinstance(x, str)]
    if isinstance(raw_val, list):
        out: list[str] = []
        for item in raw_val:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                for sub in (item.get("items") or []):
                    if isinstance(sub, str):
                        out.append(sub)
        return out
    return []


def _clear_stock_caches() -> None:
    _load_stock_meta_cached.clear()
    _load_stock_data_cached.clear()
    _compute_daily_health_cached.clear()
    _get_snap_date_score_cached.clear()
    _get_latest_score_and_sub_cached.clear()
    _get_prev_complete_score_cached.clear()
    _get_sidebar_swing_cached.clear()
    _get_sidebar_3d_scores_cached.clear()


st.markdown("### 📈 台股籌碼追蹤")
open_ai_modal = False
open_top10_modal = False

tw_now = datetime.now(TW_TZ)
tw_today = tw_now.strftime("%Y-%m-%d")
tw_today_compact = tw_now.strftime("%Y%m%d")
tw_year_start_compact = f"{tw_now.year}0101"

saved_list = get_saved_stocks()
if "active_stock" not in st.session_state:
    st.session_state["active_stock"] = saved_list[0] if saved_list else ""
if "sort_mode" not in st.session_state:
    st.session_state["sort_mode"] = False
if "subchart_mode" not in st.session_state:
    st.session_state["subchart_mode"] = "score"

# 分點統計區間狀態（控制元件置於主畫面副圖下方，於此提前讀取供主圖白框與分頁一同步使用）
range_type = str(st.session_state.get("broker_range_type", "今日"))
custom_start_str = str(st.session_state.get("broker_custom_start", tw_year_start_compact))
custom_end_str = str(st.session_state.get("broker_custom_end", tw_today_compact))

# --- 側邊欄：新增／批次導入個股與已存個股管理（含波段狀態色點與拖拉排序） ---
if st.session_state.pop("clear_add_stock_input", False):
    st.session_state["input_add_stocks"] = ""

with st.sidebar:
    st.header("🔍 新增個股")
    input_stock_raw = st.text_input(
        "輸入台股代號（空白分隔可批次導入）",
        key="input_add_stocks",
        placeholder="單檔或批次，例：2330 2317 6488",
    ).strip()
    btn_add = st.button("➕ 新增／批次導入 (2026/01/02起)", type="primary", width="stretch")

    batch_fb = st.session_state.pop("batch_add_feedback", None)
    if isinstance(batch_fb, dict):
        fb_lines = []
        if batch_fb.get("added"):
            added_lbls = [get_stock_display_label(s) for s in batch_fb["added"]]
            fb_lines.append(f"✅ 成功新增 {len(added_lbls)} 檔：{'、'.join(added_lbls)}")
        if batch_fb.get("skipped"):
            skip_lbls = [get_stock_display_label(s) for s in batch_fb["skipped"]]
            skip_suffix = "（已切換檢視）" if batch_fb.get("switched_only") else ""
            fb_lines.append(f"⏭️ 已存在跳過：{'、'.join(skip_lbls)}{skip_suffix}")
        if batch_fb.get("failed"):
            fb_lines.append(f"❌ 找不到代號（不支援興櫃）：{'、'.join(batch_fb['failed'])}")
        if fb_lines:
            fb_msg = "\n\n".join(fb_lines)
            if batch_fb.get("failed") and not batch_fb.get("added"):
                st.error(fb_msg)
            elif batch_fb.get("failed"):
                st.warning(fb_msg)
            elif batch_fb.get("added"):
                st.success(fb_msg)
            else:
                st.info(fb_msg)

    if btn_add and input_stock_raw:
        req_codes = _parse_stock_codes_input(input_stock_raw)
        if req_codes:
            st.session_state["sort_mode"] = False
            st.session_state.pop("sort_draft_order", None)
            st.session_state.pop("sort_base_ids", None)
            st.session_state.pop("sort_label_to_sid", None)

            saved_set = set(saved_list)
            skipped_codes = [c for c in req_codes if c in saved_set]
            to_add_codes = [c for c in req_codes if c not in saved_set]

            if not to_add_codes:
                st.session_state["active_stock"] = skipped_codes[0]
                st.session_state["clear_add_stock_input"] = True
                st.session_state["batch_add_feedback"] = {
                    "skipped": skipped_codes,
                    "switched_only": (len(req_codes) == 1),
                }
                st.rerun()
            else:
                prog_add = st.progress(0.0, text=f"準備導入 {len(to_add_codes)} 檔個股...")
                added_ids: list[str] = []
                failed_ids: list[str] = []
                batch_add_lbl = (
                    f"✅ 已單次打包同步（批次導入 {len(to_add_codes)} 檔）"
                    if len(to_add_codes) > 1
                    else "✅ 已單次打包同步 4 個檔案至 GitHub database/"
                )
                for idx_a, sid in enumerate(to_add_codes):
                    prog_add.progress(
                        idx_a / len(to_add_codes) * 0.9,
                        text=f"正在建檔 {sid} ({idx_a + 1}/{len(to_add_codes)})...",
                    )
                    ok_a = update_stock_database(
                        sid,
                        incremental_days=None,
                        sync_github=False,
                        github_sync_label=batch_add_lbl,
                    )
                    if ok_a:
                        added_ids.append(sid)
                    else:
                        failed_ids.append(sid)

                if added_ids:
                    cur_order = get_saved_stocks()
                    added_set = set(added_ids)
                    new_order = added_ids + [s for s in cur_order if s not in added_set]
                    save_stock_order(new_order, sync_github=False)

                    if os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
                        prog_add.progress(0.95, text=f"正在打包同步 {len(added_ids)} 檔個股至 GitHub...")
                        file_pairs = []
                        for sid in added_ids:
                            for suffix in ("_price.csv", "_chips.csv", "_aux.csv", "_meta.json"):
                                fname = f"{sid}{suffix}"
                                lp = os.path.join(DB_DIR, fname)
                                if os.path.exists(lp):
                                    file_pairs.append((lp, f"database/{fname}"))
                        order_lp = os.path.join(DB_DIR, "stock_order.json")
                        if os.path.exists(order_lp):
                            file_pairs.append((order_lp, "database/stock_order.json"))

                        c_msg = (
                            f"Add {added_ids[0]} ({tw_today})"
                            if len(added_ids) == 1
                            else f"Batch add {len(added_ids)} stocks ({tw_today})"
                        )
                        ok_batch, batch_msg = sync_files_to_github_batch(file_pairs, commit_message=c_msg)
                        if not ok_batch:
                            for sid in added_ids:
                                meta_p = os.path.join(DB_DIR, f"{sid}_meta.json")
                                if os.path.exists(meta_p):
                                    try:
                                        with open(meta_p, "r", encoding="utf-8") as f:
                                            m_obj = json.load(f)
                                        m_obj["github_sync"] = f"⚠️ {batch_msg}"
                                        with open(meta_p, "w", encoding="utf-8") as f:
                                            json.dump(m_obj, f, ensure_ascii=False, indent=2)
                                    except Exception:
                                        pass

                    _clear_stock_caches()
                    st.session_state["active_stock"] = added_ids[0]
                elif skipped_codes:
                    st.session_state["active_stock"] = skipped_codes[0]

                prog_add.progress(1.0, text="導入作業完成！")
                st.session_state["clear_add_stock_input"] = True
                st.session_state["batch_add_feedback"] = {
                    "added": added_ids,
                    "skipped": skipped_codes,
                    "failed": failed_ids,
                }
                st.rerun()

    st.divider()
    st.subheader(f"📁 已存個股 ({len(saved_list)})")

    if saved_list:
        st.markdown(
            '<div class="sidebar-help-box">'
            '全部更新：近 1 個月滾動更新所有個股（自動收編新主力）<br>'
            '除權息／整年重建：按 ✕ 刪除後重新新增代號'
            '</div>',
            unsafe_allow_html=True,
        )

        col_all_upd, col_sort_btn = st.columns([1.25, 1])
        with col_all_upd:
            if st.button(
                "🔄 全部更新",
                key="btn_update_all",
                help="對所有已存個股執行近 1 個月（22 個交易日）滾動更新並自動收編新主力，結束後單次打包同步至 GitHub",
                width="stretch",
                disabled=st.session_state["sort_mode"],
            ):
                prog = st.progress(0, text="準備批量近 1 個月滾動更新...")
                updated_ids = []
                batch_sync_lbl = f"✅ 已單次打包同步（全部更新 {len(saved_list)} 檔）"
                for idx, sid in enumerate(saved_list):
                    lbl = get_stock_display_label(sid)
                    prog.progress(idx / len(saved_list) * 0.9, text=f"正在滾動更新 {lbl} ({idx+1}/{len(saved_list)})...")
                    if update_stock_database(sid, incremental_days=22, sync_github=False, github_sync_label=batch_sync_lbl):
                        updated_ids.append(sid)

                if updated_ids and os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
                    prog.progress(0.95, text=f"正在單次打包同步 {len(updated_ids)} 檔個股至 GitHub...")
                    file_pairs = []
                    for sid in updated_ids:
                        for suffix in ("_price.csv", "_chips.csv", "_aux.csv", "_meta.json"):
                            fname = f"{sid}{suffix}"
                            lp = os.path.join(DB_DIR, fname)
                            if os.path.exists(lp):
                                file_pairs.append((lp, f"database/{fname}"))

                    ok_batch, batch_msg = sync_files_to_github_batch(
                        file_pairs,
                        commit_message=f"Batch update {len(updated_ids)} stocks ({tw_today})",
                    )
                    if not ok_batch:
                        for sid in updated_ids:
                            meta_p = os.path.join(DB_DIR, f"{sid}_meta.json")
                            if os.path.exists(meta_p):
                                try:
                                    with open(meta_p, "r", encoding="utf-8") as f:
                                        m_obj = json.load(f)
                                    m_obj["github_sync"] = f"⚠️ {batch_msg}"
                                    with open(meta_p, "w", encoding="utf-8") as f:
                                        json.dump(m_obj, f, ensure_ascii=False, indent=2)
                                except Exception:
                                    pass

                _clear_stock_caches()
                prog.progress(1.0, text="全部滾動更新完成！")
                st.rerun()

        with col_sort_btn:
            if not st.session_state["sort_mode"]:
                if st.button("↕️ 排序", key="btn_enter_sort", help="滑鼠拖拉調整自選股排列順序", width="stretch"):
                    st.session_state["sort_mode"] = True
                    st.session_state["sort_base_ids"] = list(saved_list)
                    st.session_state["sort_draft_order"] = list(saved_list)
                    st.session_state["sort_widget_ver"] = int(st.session_state.get("sort_widget_ver", 0)) + 1
                    st.rerun()
            else:
                if st.button("✓ 完成", key="btn_exit_sort", type="primary", help="完成排序並同步儲存", width="stretch"):
                    sort_ver_cur = int(st.session_state.get("sort_widget_ver", 1))
                    w_val = st.session_state.get(f"sortable_stocks_{sort_ver_cur}")
                    lbl_map = st.session_state.get("sort_label_to_sid") or {}
                    draft_ord = None
                    w_labels = _extract_sortable_labels(w_val)
                    if w_labels and lbl_map:
                        mapped = [lbl_map[x] for x in w_labels if x in lbl_map]
                        if len(mapped) == len(saved_list):
                            draft_ord = mapped
                    if not draft_ord:
                        draft_ord = st.session_state.get("sort_draft_order")

                    if isinstance(draft_ord, list) and draft_ord:
                        final_order = [s for s in draft_ord if s in saved_list] + [s for s in saved_list if s not in draft_ord]
                    else:
                        final_order = list(saved_list)
                    save_stock_order(final_order, sync_github=True)
                    st.session_state["sort_mode"] = False
                    st.session_state.pop("sort_draft_order", None)
                    st.session_state.pop("sort_base_ids", None)
                    st.session_state.pop("sort_label_to_sid", None)
                    st.rerun()

        if st.session_state["sort_mode"]:
            if _sort_items is not None:
                st.caption("直接用滑鼠上下拖拉調整順序，完成後按「✓ 完成」同步儲存")
                base_ids = st.session_state.get("sort_base_ids")
                if not isinstance(base_ids, list) or set(base_ids) != set(saved_list) or len(base_ids) != len(saved_list):
                    base_ids = list(saved_list)
                    st.session_state["sort_base_ids"] = base_ids
                    st.session_state["sort_draft_order"] = list(saved_list)
                    st.session_state["sort_widget_ver"] = int(st.session_state.get("sort_widget_ver", 0)) + 1

                sort_ver = int(st.session_state.get("sort_widget_ver", 1))
                base_labels = [f"⠿ {get_stock_display_label(sid)}" for sid in base_ids]
                label_to_sid = dict(zip(base_labels, base_ids))
                st.session_state["sort_label_to_sid"] = label_to_sid

                drag_style = """
                .sortable-component {
                    background-color: transparent !important;
                    padding: 0 !important;
                    margin: 0 !important;
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
                    counter-reset: stock-rank;
                }
                .sortable-container {
                    background-color: transparent !important;
                    margin: 0 !important;
                    padding: 0 !important;
                    width: 100% !important;
                }
                .sortable-container-body {
                    background-color: transparent !important;
                    padding: 0 !important;
                    margin: 0 !important;
                    gap: 5px !important;
                }
                .sortable-item, .sortable-item:hover {
                    background-color: #1e2330 !important;
                    border: 1px solid #334155 !important;
                    border-radius: 6px !important;
                    color: #f1f5f9 !important;
                    font-size: 0.85rem !important;
                    font-weight: 500 !important;
                    padding: 7px 10px !important;
                    margin: 2px 0 !important;
                    width: 100% !important;
                    box-sizing: border-box !important;
                    text-align: left !important;
                    cursor: grab !important;
                    user-select: none !important;
                    counter-increment: stock-rank;
                }
                .sortable-item:hover {
                    border-color: #38bdf8 !important;
                    background-color: #252d3f !important;
                }
                .sortable-item::before {
                    content: counter(stock-rank) ". ";
                    color: #94a3b8;
                    font-weight: 700;
                    margin-right: 4px;
                }
                """
                sorted_labels = _sort_items(
                    base_labels,
                    direction="vertical",
                    custom_style=drag_style,
                    key=f"sortable_stocks_{sort_ver}",
                )
                clean_sorted = _extract_sortable_labels(sorted_labels)
                if clean_sorted:
                    draft_ids = [label_to_sid[lbl] for lbl in clean_sorted if lbl in label_to_sid]
                    if len(draft_ids) == len(base_ids):
                        st.session_state["sort_draft_order"] = draft_ids
            else:
                st.caption("未偵測到 streamlit-sortables 套件，暫以 ↑ / ↓ 調整順序，完成後按「✓ 完成」同步儲存")
                for idx, sid in enumerate(saved_list):
                    display_name = get_stock_display_label(sid)
                    c_name, c_up, c_dn = st.columns([3.4, 0.8, 0.8])
                    with c_name:
                        st.markdown(
                            f'<div style="padding:6px 10px; background:#1e2330; border:1px solid #334155; '
                            f'border-radius:6px; font-size:0.88rem; color:#f1f5f9;">{idx+1}. {display_name}</div>',
                            unsafe_allow_html=True,
                        )
                    with c_up:
                        if st.button("↑", key=f"up_{sid}", disabled=(idx == 0), width="stretch"):
                            new_list = list(saved_list)
                            new_list[idx - 1], new_list[idx] = new_list[idx], new_list[idx - 1]
                            save_stock_order(new_list, sync_github=False)
                            st.session_state["sort_draft_order"] = new_list
                            st.rerun()
                    with c_dn:
                        if st.button("↓", key=f"dn_{sid}", disabled=(idx == len(saved_list) - 1), width="stretch"):
                            new_list = list(saved_list)
                            new_list[idx + 1], new_list[idx] = new_list[idx], new_list[idx + 1]
                            save_stock_order(new_list, sync_github=False)
                            st.session_state["sort_draft_order"] = new_list
                            st.rerun()
        else:
            sidebar_rows = []
            pending_alerts = []
            for sid in saved_list:
                display_name = get_stock_display_label(sid)
                trend_3d_txt, trend_3d_tip = get_stock_sidebar_3d_trend(sid)
                struct_info = get_stock_sidebar_structure(sid)
                sw_info = get_stock_sidebar_swing(sid)
                pa = sw_info.get("pending_action")
                if pa in ("enter_long", "rev_to_long"):
                    pending_kind = "buy"
                    pending_alerts.append(("buy", display_name))
                elif pa == "exit":
                    pending_kind = "sell"
                    pending_alerts.append(("sell", display_name))
                else:
                    pending_kind = ""
                sidebar_rows.append((sid, display_name, trend_3d_txt, trend_3d_tip, struct_info, sw_info, pending_kind))

            if pending_alerts:
                alert_lines = []
                for p_kind, p_name in pending_alerts:
                    if p_kind == "buy":
                        alert_lines.append(
                            f'<div class="sidebar-alert-row">🔺 <b style="color:#fca5a5;">明日買進</b>：{html.escape(p_name)}</div>'
                        )
                    else:
                        alert_lines.append(
                            f'<div class="sidebar-alert-row">📤 <b style="color:#fde68a;">明日賣出</b>：{html.escape(p_name)}</div>'
                        )
                st.markdown(
                    f'<div class="sidebar-alert-box">'
                    f'  <div class="sidebar-alert-title">🔔 明日開盤買賣提醒</div>'
                    f'  {"".join(alert_lines)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            for sid, display_name, trend_3d_txt, trend_3d_tip, struct_info, sw_info, pending_kind in sidebar_rows:
                col_s, col_del = st.columns([4.3, 0.7])
                struct_dot = struct_info.get("dot", "⚪")
                struct_lbl = struct_info.get("label", "")
                help_parts = [f"籌碼結構：{struct_lbl}"] if struct_lbl else []
                if trend_3d_tip:
                    help_parts.append(trend_3d_tip)
                if pending_kind == "buy":
                    help_parts.append(f"🔔 明日開盤買進（{sw_info.get('next_signal', '')}）")
                elif pending_kind == "sell":
                    help_parts.append(f"🔔 明日開盤賣出（{sw_info.get('next_signal', '')}）")
                elif sw_info.get("valid"):
                    help_parts.append(f"波段狀態：{sw_info.get('badge_label', '')}")
                sw_help = "｜".join(help_parts)

                with col_s:
                    is_current = (sid == st.session_state.get("active_stock"))
                    safe_disp_name = display_name.replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*")
                    pend_suffix = " 🔺買" if pending_kind == "buy" else (" 📤賣" if pending_kind == "sell" else "")
                    btn_label = f"{struct_dot} _{safe_disp_name}{pend_suffix}_ **{trend_3d_txt}**"
                    if is_current and pending_kind:
                        btn_key = f"sel_active_pending_{pending_kind}_{sid}"
                    elif is_current:
                        btn_key = f"sel_active_{sid}"
                    elif pending_kind:
                        btn_key = f"sel_pending_{pending_kind}_{sid}"
                    else:
                        btn_key = f"sel_{sid}"
                    if st.button(btn_label, key=btn_key, help=sw_help, width="stretch"):
                        st.session_state["active_stock"] = sid
                        st.rerun()
                with col_del:
                    if st.button("✕", key=f"del_{sid}", help=f"刪除 {display_name} 的所有歷史資料", width="stretch"):
                        with st.spinner(f"正在刪除 {display_name}..."):
                            delete_stock_database(sid)
                            _clear_stock_caches()
                            remaining = get_saved_stocks()
                            st.session_state["active_stock"] = remaining[0] if remaining else ""
                        st.rerun()
    else:
        st.caption("目前 database 尚無資料，請在上方輸入代號新增。")

prev_active_stock = st.session_state.get("active_stock", "").strip()
pending_add_stock = st.session_state.pop("pending_add_stock", "").strip()
if pending_add_stock:
    st.session_state["active_stock"] = pending_add_stock

target_stock = st.session_state.get("active_stock", "").strip()

if target_stock:
    price_path = os.path.join(DB_DIR, f"{target_stock}_price.csv")

    if not os.path.exists(price_path):
        with st.spinner(f"正在抓取 {target_stock} 真實 VWAP 股價、投信持股比、波段分點、歷史集中度、融資借券與集保大戶資料..."):
            ok = update_stock_database(target_stock, incremental_days=None, sync_github=True)
            if not ok:
                fallback_stock = (
                    prev_active_stock
                    if (prev_active_stock and prev_active_stock != target_stock and prev_active_stock in saved_list)
                    else (saved_list[0] if saved_list else "")
                )
                st.session_state["active_stock"] = fallback_stock
                st.error(f"找不到股票代號 `{target_stock}`，請確認是否為正確的上市櫃代號（目前不支援興櫃）。已自動還原回原本個股。")
                st.stop()
            cur_order = get_saved_stocks()
            if target_stock not in cur_order:
                cur_order.insert(0, target_stock)
                save_stock_order(cur_order, sync_github=True)
            _clear_stock_caches()
            st.rerun()

    cache_key = _get_stock_cache_key(target_stock)
    df_price_raw, df_chips_raw, df_aux_raw, meta_saved = _load_stock_data_cached(target_stock, cache_key)
    df_price_full = df_price_raw.sort_values("date").reset_index(drop=True).copy()
    df_chips_full = df_chips_raw.sort_values("date").reset_index(drop=True).copy()
    df_aux_full = df_aux_raw.sort_values("date").reset_index(drop=True).copy() if df_aux_raw is not None else None

    stock_title = get_stock_display_label(target_stock)

    # --- 基準日回放選項（逐日檢核分點／集中度／融資／借券是否齊全） ---
    valid_dates = df_price_full["date"].astype(str).tolist()
    n_valid = len(valid_dates)
    snap_options = []

    is_latest_today = (n_valid > 0 and valid_dates[-1] == tw_today)
    cand_defs = []
    if n_valid >= 3:
        cand_defs.append((-2, "前天" if is_latest_today else "前2日", valid_dates[-3]))
    if n_valid >= 2:
        cand_defs.append((-1, "昨天" if is_latest_today else "前1日", valid_dates[-2]))
    if n_valid >= 1:
        cand_defs.append((0, "今天" if is_latest_today else "最新", valid_dates[-1]))

    for off_v, rel_l, dt_v in cand_defs:
        comp_opt = check_chip_completeness(df_price_full, df_chips_full, df_aux_full, anchor_date=dt_v)
        is_incomp = not comp_opt["is_complete"]
        sc_v = None if is_incomp else _get_snap_date_score_cached(target_stock, cache_key, dt_v)
        snap_options.append((off_v, rel_l, dt_v, is_incomp, sc_v))

    snap_key = f"snap_offset_{target_stock}"
    valid_offsets = [opt[0] for opt in snap_options]
    if snap_key not in st.session_state or st.session_state[snap_key] not in valid_offsets:
        st.session_state[snap_key] = 0

    active_offset = int(st.session_state[snap_key])
    active_snap_item = next(opt for opt in snap_options if opt[0] == active_offset)
    snap_rel_name = active_snap_item[1]
    valid_anchor_date = active_snap_item[2]
    latest_trade_date = str(df_price_full["date"].max())
    day_word = "今日" if (valid_anchor_date == tw_today) else "當日"

    df_price_snap = df_price_full[df_price_full["date"] <= valid_anchor_date].reset_index(drop=True)
    df_chips_snap = df_chips_full[df_chips_full["date"] <= valid_anchor_date].reset_index(drop=True)
    df_aux_snap = (
        df_aux_full[df_aux_full["date"] <= valid_anchor_date].reset_index(drop=True)
        if (df_aux_full is not None and not df_aux_full.empty)
        else None
    )

    min_date = df_price_snap["date"].min()
    max_date = df_price_snap["date"].max()
    days_map = {"今日": 1, "5日": 5, "10日": 10, "20日": 20, "60日": 60}
    range_date_warn = ""

    if range_type in days_map:
        n_days = days_map[range_type]
        df_price = df_price_snap.tail(n_days).copy()
        start_filter = df_price["date"].min()
        end_filter = df_price["date"].max()
        df_chips = df_chips_snap[(df_chips_snap["date"] >= start_filter) & (df_chips_snap["date"] <= end_filter)].copy()
        if n_days == 1:
            period_label = f"今日（{end_filter}）" if valid_anchor_date == tw_today else f"{snap_rel_name}（{end_filter}）"
        else:
            period_label = f"近 {n_days} 日（{start_filter} ~ {end_filter}）"
    elif range_type == "指定日期":
        start_filter = parse_manual_date(custom_start_str, min_date)
        end_filter = min(parse_manual_date(custom_end_str, max_date), max_date)
        if start_filter > end_filter:
            start_filter, end_filter = end_filter, start_filter
            range_date_warn = f"起始日期晚於結束日期（或目前基準日 {max_date}），已自動對調為 `{start_filter} ~ {end_filter}`。"
        df_price = df_price_snap[(df_price_snap["date"] >= start_filter) & (df_price_snap["date"] <= end_filter)].copy()
        df_chips = df_chips_snap[(df_chips_snap["date"] >= start_filter) & (df_chips_snap["date"] <= end_filter)].copy()
        period_label = f"{start_filter} ~ {end_filter}"
    else:
        start_filter, end_filter = min_date, max_date
        df_price = df_price_snap.copy()
        df_chips = df_chips_snap.copy()
        period_label = f"{min_date} ~ {max_date}（全部）"

    if df_price.empty:
        range_date_warn = f"在指定區間 `{start_filter} ~ {end_filter}` 內查無交易資料，已暫改顯示全部區間（`{min_date} ~ {max_date}`）。"
        start_filter, end_filter = min_date, max_date
        df_price = df_price_snap.copy()
        df_chips = df_chips_snap.copy()
        period_label = f"{min_date} ~ {max_date}（全部）"

    display_close = float(df_price.iloc[-1]["close"])
    display_close_label = "最新收盤價" if valid_anchor_date == tw_today else f"{snap_rel_name}收盤價"
    prior_rows = df_price_snap[df_price_snap["date"] < start_filter]
    base_close = float(prior_rows.iloc[-1]["close"]) if not prior_rows.empty else float(df_price.iloc[0]["close"])
    pct_change = ((display_close - base_close) / base_close * 100.0) if base_close else 0.0

    if pct_change > 0:
        pct_html = f'<span style="color:#ef5350; font-weight:700;">▲ {pct_change:+.2f}%</span>'
    elif pct_change < 0:
        pct_html = f'<span style="color:#26a69a; font-weight:700;">▼ {pct_change:+.2f}%</span>'
    else:
        pct_html = '<span style="color:#cbd5e1; font-weight:700;">0.00%</span>'

    tdcc_history_saved = meta_saved.get("tdcc_history", [])
    issued_lots_saved = float(meta_saved.get("issued_lots", 0.0) or 0.0)

    analysis = analyze_main_force(
        df_price,
        df_chips,
        period_label,
        df_chips_full=df_chips_snap,
        df_price_full=df_price_snap,
        concentrations={},
        df_aux_full=df_aux_snap,
        tdcc_history=tdcc_history_saved,
        issued_lots=issued_lots_saved,
    )
    completeness = analysis.get("completeness") or {
        "is_complete": True,
        "missing_items": [],
        "has_broker": True,
        "has_margin": True,
        "has_sbl": True,
        "has_trust": True,
    }
    is_chip_complete = bool(completeness.get("is_complete", True))
    missing_chip_items = completeness.get("missing_items") or []
    has_broker_today = bool(completeness.get("has_broker", True))

    broker_count = len([c for c in df_chips_full.columns if c not in ("date", "投信")])
    concentrations = analysis.get("concentrations") or {}
    scenario = analysis.get("scenario", {})
    broker_tags = analysis.get("broker_tags", {})
    top3_names = analysis.get("top3_names", [])
    winner_brokers = analysis.get("winner_brokers") or []

    # --- 提前計算每日籌碼健康分數與波段回測（供主診斷卡、主走勢圖、回測與因子診斷分頁 100% 同步） ---
    bull_min = int(STRATEGY_PARAMS.get("bull_score_min", 65))
    strong_bull_min = int(STRATEGY_PARAMS.get("strong_bull_score_min", 70))
    bear_max = int(STRATEGY_PARAMS.get("bear_score_max", 30))
    long_exit_default = int(STRATEGY_PARAMS.get("long_exit_score", 40))
    short_entry_default = int(STRATEGY_PARAMS.get("short_entry_score", 25))
    short_exit_default = int(STRATEGY_PARAMS.get("short_exit_score", 45))

    df_health = _compute_daily_health_cached(
        stock_id=target_stock,
        cache_key=cache_key,
        _df_price_full=df_price_full,
        _df_chips_full=df_chips_full,
        _df_aux_full=df_aux_full,
        _tdcc_history=tdcc_history_saved,
        issued_lots=issued_lots_saved,
    )
    has_health_series = (not df_health.empty) and df_health["health_score"].notna().any()
    has_aux_series = (
        df_aux_full is not None
        and (
            ("margin_bal" in df_aux_full.columns and df_aux_full["margin_bal"].notna().any())
            or ("sbl_bal" in df_aux_full.columns and df_aux_full["sbl_bal"].notna().any())
        )
    )

    long_min_breadth_default = float(STRATEGY_PARAMS.get("long_entry_min_breadth", 50.0))
    in_confirm_default = int(STRATEGY_PARAMS.get("long_in_confirm_days", 1))
    out_confirm_default = int(STRATEGY_PARAMS.get("long_out_confirm_days", 2))
    active_bull_in = int(st.session_state.get("bt_long_entry_std", bull_min))
    raw_bull_out = int(st.session_state.get("bt_long_exit_std", long_exit_default))
    active_bull_out = min(raw_bull_out, active_bull_in)
    active_long_breadth = float(st.session_state.get("bt_long_min_breadth", long_min_breadth_default))
    active_bear_in = int(st.session_state.get("bt_short_entry_std", short_entry_default))
    raw_bear_out = int(st.session_state.get("bt_short_exit_std", short_exit_default))
    active_bear_out = max(raw_bear_out, active_bear_in)
    active_cost_pct = float(st.session_state.get("bt_cost_pct", 0.50))
    active_in_confirm = int(st.session_state.get("bt_in_confirm_days", in_confirm_default))
    active_out_confirm = int(st.session_state.get("bt_out_confirm_days", out_confirm_default))
    active_strong_exempt = bool(st.session_state.get("bt_strong_exempt", True))
    active_short_sl = float(st.session_state.get("bt_short_sl_pct", 0.0))

    sim_res = (
        simulate_swing_backtest(
            df_price_full=df_price_full,
            df_health=df_health,
            long_entry=active_bull_in,
            long_exit=raw_bull_out,
            short_entry=active_bear_in,
            short_exit=raw_bear_out,
            round_trip_cost_pct=active_cost_pct,
            in_confirm_days=active_in_confirm,
            out_confirm_days=active_out_confirm,
            short_trend_max=-10,
            short_stop_loss_pct=active_short_sl,
            long_min_breadth=active_long_breadth,
            enable_strong_exempt=active_strong_exempt,
        )
        if has_health_series
        else None
    )

    if valid_anchor_date != latest_trade_date and has_health_series:
        df_h_snap = df_health[df_health["date"].astype(str) <= valid_anchor_date].reset_index(drop=True)
        sim_res_hero = simulate_swing_backtest(
            df_price_full=df_price_snap,
            df_health=df_h_snap,
            long_entry=active_bull_in,
            long_exit=raw_bull_out,
            short_entry=active_bear_in,
            short_exit=raw_bear_out,
            round_trip_cost_pct=active_cost_pct,
            in_confirm_days=active_in_confirm,
            out_confirm_days=active_out_confirm,
            short_trend_max=-10,
            short_stop_loss_pct=active_short_sl,
            long_min_breadth=active_long_breadth,
            enable_strong_exempt=active_strong_exempt,
        )
    else:
        df_h_snap = df_health
        sim_res_hero = sim_res
    swing_status = extract_swing_status(sim_res_hero)

    if broker_count == 0 and meta_saved.get("debug_notes"):
        st.warning(f"⚠️ 分點明細未取得（{'；'.join(meta_saved['debug_notes'])}）")

    # --- 標題列 ---
    updated_str = meta_saved.get("last_updated", "")
    if not is_chip_complete:
        time_badge = f"⏳ {valid_anchor_date} 籌碼結算中（待公布：{'、'.join(missing_chip_items)}）" + (f" ｜ 更新：{updated_str}" if updated_str else "")
    elif valid_anchor_date != latest_trade_date:
        time_badge = f"⏪ 歷史回放基準日：{valid_anchor_date}（{snap_rel_name}｜最新交易日：{latest_trade_date}）"
    else:
        time_badge = f"🕒 更新時間：{updated_str}（最新交易日：{latest_trade_date}）" if updated_str else f"🕒 最新交易日：{latest_trade_date}"

    wantgoo_active_url = f"https://www.wantgoo.com/stock/{target_stock}/technical-chart"
    stock_title_link_html = (
        f'<a class="stk-wantgoo-link" href="{wantgoo_active_url}" target="_blank" rel="noopener noreferrer" '
        f'title="開啟玩股網 {html.escape(stock_title)} 技術分析">{html.escape(stock_title)}</a>'
    )

    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between; gap:8px;">'
        f'  <h4 style="margin:0;">🎯 {stock_title_link_html} 籌碼診斷（{period_label}｜追蹤 {broker_count} 分點）</h4>'
        f'  <span style="font-size:0.84rem; color:#94a3b8;">{time_badge}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if meta_saved.get("github_sync"):
        st.caption(f"雲端資料庫狀態：{meta_saved['github_sync']}")

    # --- 基準日快速切換列（最右側放置市場 Top 10 與 AI 助理按鈕） ---
    spacer_w = max(0.3, 4.5 - 1.6 * len(snap_options))
    snap_cols = st.columns([1.15] + [1.6] * len(snap_options) + [spacer_w, 1.4, 1.2])
    with snap_cols[0]:
        st.markdown('<div class="snap-bar-label">📅 籌碼基準日：</div>', unsafe_allow_html=True)
    for idx_opt, (off_val, rel_lbl, dt_val, is_incomp, sc_val) in enumerate(snap_options):
        short_d = dt_val[5:].replace("-", "/") if len(dt_val) >= 10 else dt_val
        score_prefix = f"**{sc_val}**" if (not is_incomp and sc_val is not None) else "**⏳**"
        btn_txt = f"{score_prefix} {rel_lbl} ({short_d})"
        is_sel = (off_val == active_offset)
        with snap_cols[idx_opt + 1]:
            if st.button(btn_txt, key=f"btn_snap_{target_stock}_{off_val}", type="primary" if is_sel else "secondary", width="stretch"):
                st.session_state[snap_key] = off_val
                st.rerun()
    with snap_cols[-2]:
        open_top10_modal = st.button("🏆 市場Top10", key="btn_open_top10_modal", width="stretch", type="secondary")
    with snap_cols[-1]:
        open_ai_modal = st.button("🤖 AI助理", key="btn_open_ai_modal", width="stretch", type="secondary")

    # =====================================================================
    # 第一屏頂部：核心決策總結看板（整合收盤價、波段持倉燈號與價量背離警示）
    # =====================================================================
    score_tip_html = (
        "<b>100% 純籌碼健康分數（0～100 分｜不含技術面）</b><br>"
        "<span style='color:#94a3b8;'>詳細配分與計算公式見「📋 分數拆解與因子診斷」分頁</span>"
        '<table class="tip-mini-tbl">'
        '  <thead><tr><th>籌碼結構狀態</th><th>對應分數／條件</th><th>一句話含義</th></tr></thead>'
        '  <tbody>'
        f'    <tr><td style="color:#ef5350; font-weight:700; white-space:nowrap;">1. 波段趨勢強多共振</td><td style="white-space:nowrap;"><b>{strong_bull_min} ～ 100 分</b></td><td>波段鎖碼且與短線動能共振（無分歧衝突）。</td></tr>'
        f'    <tr><td style="color:#fb7185; font-weight:700; white-space:nowrap;">2. 偏多吸籌／沉澱區</td><td style="white-space:nowrap;"><b>{bull_min} ～ {strong_bull_min - 1} 分</b></td><td>大資金穩步集中且尚未過熱（做多進場區）。</td></tr>'
        f'    <tr><td style="color:#94a3b8; font-weight:700; white-space:nowrap;">3. 籌碼中性／換手觀望</td><td style="white-space:nowrap;"><b>{bear_max + 1} ～ {bull_min - 1} 分</b></td><td>多空力道互抵，缺乏單邊波段方向。</td></tr>'
        '    <tr><td style="color:#fcd34d; font-weight:700; white-space:nowrap;">4. 籌碼分歧／少數硬撐</td><td style="white-space:nowrap;"><b>跨分數帶優先</b></td><td>趨勢動能對沖、少數硬撐或弱勢隔日沖灌水。</td></tr>'
        f'    <tr><td style="color:#26a69a; font-weight:700; white-space:nowrap;">5. 波段全面發散</td><td style="white-space:nowrap;"><b>0～{bear_max}</b> 或<br><b>31~44 且趨勢≤-12</b></td><td>全體波段主力撤退、籌碼流向散戶。</td></tr>'
        '  </tbody>'
        '</table>'
        f"<div style='margin-top:6px; font-size:0.74rem; color:#fde68a;'>📌 預設 C3 純做多主策略：進{in_confirm_default}日（≥{bull_min} 分且廣度≥{int(round(long_min_breadth_default))}%，強多≥75控盤≥5%豁免廣度≥40%）/ 出{out_confirm_default}日（連{out_confirm_default}日 &lt;{long_exit_default} 分出）</div>"
    )

    complete_opts = [o for o in snap_options if not o[3]]
    if complete_opts:
        last_comp = complete_opts[-1]
        prev_short_d = last_comp[2][5:].replace("-", "/") if len(last_comp[2]) >= 10 else last_comp[2]
        prev_btn_name = f"{last_comp[1]} ({prev_short_d})"
    else:
        prev_btn_name = "前一日"

    sw_cls_map = {"bull": "swing-bull", "bear": "swing-bear", "warn": "swing-warn", "info": "swing-info"}
    sw_pill_cls = sw_cls_map.get(swing_status.get("badge_level", "info"), "swing-info")
    sw_tip_attr = str(swing_status.get("next_signal", "")).replace('"', "&quot;")
    sw_dot_raw = swing_status.get("sidebar_dot", "⚪")
    sw_dot_html = '<span style="color:#26a69a;">▼</span>' if sw_dot_raw == "▼" else sw_dot_raw
    sw_pill_html = (
        f'<div class="swing-pill {sw_pill_cls}" title="{sw_tip_attr}">'
        f'{sw_dot_html} {swing_status.get("badge_label", "波段空手觀望")}'
        f'</div>'
    )
    chip_dt_note = f"基準日：{valid_anchor_date}" if is_chip_complete else f"基準日：{valid_anchor_date}（結算中）"
    hero_price_html = (
        f'<div class="hero-price-box">'
        f'  <div class="hero-price-lbl">{display_close_label}</div>'
        f'  <div class="hero-price-val">{display_close:,.2f} <span style="font-size:0.86rem; font-weight:500; color:#94a3b8;">元</span></div>'
        f'  <div class="hero-price-sub">區間漲跌：{pct_html}<br>{chip_dt_note}</div>'
        f'  {sw_pill_html}'
        f'</div>'
    )

    conv_score = None
    if not is_chip_complete:
        missing_txt = "、".join(missing_chip_items)
        st.markdown(
            f'<div class="hero-panel hero-neutral">'
            f'  <div class="hero-left-col">'
            f'    <div class="hero-score-box">'
            f'      <div class="hero-score-label"><span>籌碼健康分數</span><span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{score_tip_html}</span></span></div>'
            f'      <div class="score-val" style="color:#64748b;">— <span style="font-size:0.88rem; font-weight:500; color:#64748b;">/ 100</span></div>'
            f'      <div class="score-bar-bg"><div class="score-bar-fill" style="width:0%; background:#64748b;"></div></div>'
            f'      <div class="hero-score-sub" style="color:#fbbf24;">⏳ 結算中（籌碼未齊）</div>'
            f'    </div>'
            f'    {hero_price_html}'
            f'  </div>'
            f'  <div>'
            f'    <div class="hero-body-title">⏳ {valid_anchor_date} 籌碼尚未齊全，暫不計算當日分數</div>'
            f'    <div class="hero-body-desc">今日尚缺以下必備日頻籌碼，等待公布：<b style="color:#fbbf24;">{missing_txt}</b>。為避免缺漏項目以空值或 0 張計分造成誤判，待資料齊全並更新後再自動顯示總分與狀態定調。</div>'
            f'    <div class="hero-body-action">💡 已公布之單項資料照常顯示於下方分頁；如需檢視最新完整評分，請點擊上方「<b>{prev_btn_name}</b>」。</div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        conv_score = int(scenario.get("conviction_score", 50))
        sc_id = int(scenario.get("id", 0) or 0)
        if conv_score >= strong_bull_min:
            score_col = "#ef5350"
        elif conv_score >= bull_min:
            score_col = "#fb7185"
        elif conv_score <= bear_max:
            score_col = "#26a69a"
        else:
            score_col = "#94a3b8"

        score_lbl_map = {
            1: f"波段強多共振 (≥{strong_bull_min})",
            2: f"偏多吸籌 ({bull_min}~{strong_bull_min - 1})",
            3: "籌碼中性／換手觀望",
            4: "籌碼分歧／少數硬撐",
            5: f"波段全面發散 (≤{bear_max})" if conv_score <= bear_max else "波段全面發散 (趨勢重挫)",
        }
        score_lbl = score_lbl_map.get(sc_id, scenario.get("sub_type") or "籌碼中性")
        if scenario.get("is_locked"):
            score_lbl = f"{score_lbl} 🔒"

        sc_type = scenario.get("type", "neutral")
        hero_cls = "hero-bull" if sc_type == "bull" else ("hero-bear" if sc_type == "bear" else "hero-neutral")

        sb = scenario.get("score_breakdown") or {}
        breakdown_html = ""
        if sb:
            _fmt_s = lambda v: f"{v:+d}" if v != 0 else "0"
            t_tot = int(sb.get("trend_total", 0))
            t_wave = int(sb.get("trend_wave", 0))
            t_conc = int(sb.get("trend_conc", 0))
            t_tdcc = int(sb.get("trend_tdcc", sb.get("tdcc", sb.get("trend_inst", 0))))
            m_tot = int(sb.get("momentum_total", 0))
            m_cb = int(sb.get("mom_conc_breadth", sb.get("conc_breadth", 0)))
            m_cs = int(sb.get("mom_credit_sbl", sb.get("credit_sbl", 0)))
            dt_val = int(sb.get("day_trade", 0))
            breakdown_html = (
                f'<div class="score-breakdown-row" style="margin-top:4px; margin-bottom:8px;">'
                f'  <span class="sb-pill">基準 <b>{sb.get("base", 50)}</b></span>'
                f'  <span class="sb-pill">🌊 趨勢(60%) {_span_delta_score(t_tot)}'
                f'    <span class="sb-pill-sub">(合力{_fmt_s(t_wave)} · 10/20集中{_fmt_s(t_conc)} · 集保{_fmt_s(t_tdcc)})</span></span>'
                f'  <span class="sb-pill">⚡ 動能(40%) {_span_delta_score(m_tot)}'
                f'    <span class="sb-pill-sub">(5日/廣度{_fmt_s(m_cb)} · 資/借{_fmt_s(m_cs)})</span></span>'
                f'  <span class="sb-pill">隔日沖濾網 {_span_delta_score(dt_val)}</span>'
                f'</div>'
            )

        sc_desc_html = (
            f'<div class="hero-body-desc">'
            f'  <div style="font-weight:700; color:#f8fafc; margin-bottom:2px;">📊 籌碼分數（50 → {conv_score} 分）</div>'
            f'  <div style="padding-left:6px;">{scenario.get("desc", "")}</div>'
            f'</div>'
            if scenario.get("desc")
            else ""
        )
        sc_action_html = (
            f'<div class="hero-body-action">'
            f'  <div style="font-weight:700; color:#fde68a; margin-bottom:2px;">🧭 籌碼格局</div>'
            f'  <div style="padding-left:6px; color:#fef3c7;">{scenario["action"]}</div>'
            f'</div>'
            if scenario.get("action")
            else ""
        )

        badges_html = ""
        sc_badges = list(scenario.get("badges") or [])
        if conv_score < 55:
            s_cl_snap = (
                pd.to_numeric(df_price_snap["close"], errors="coerce").dropna()
                if not df_price_snap.empty
                else pd.Series(dtype=float)
            )
            if len(s_cl_snap) >= 20:
                snap_cl = float(s_cl_snap.iloc[-1])
                ma20_snap = float(s_cl_snap.tail(20).mean())
                ma20_diff_pct = ((snap_cl - ma20_snap) / ma20_snap * 100.0) if ma20_snap > 0 else 0.0
                if snap_cl < ma20_snap:
                    sc_badges.insert(0, {
                        "label": "🚨 月線失守·籌碼<55",
                        "level": "orange",
                        "detail": (
                            f"基準日收盤 {snap_cl:,.2f} 元已跌破月線 20MA（{ma20_snap:,.2f} 元，{ma20_diff_pct:+.2f}%），"
                            f"且籌碼分數 {conv_score} 分（<55），建議留意減碼或出場風控。"
                        ),
                    })
                else:
                    sc_badges.insert(0, {
                        "label": "🛡️ 留意月線·籌碼<55",
                        "level": "warn",
                        "detail": (
                            f"基準日收盤 {snap_cl:,.2f} 元暫守月線 20MA（{ma20_snap:,.2f} 元，距離 {ma20_diff_pct:+.2f}%），"
                            f"但籌碼分數僅 {conv_score} 分（<55），若跌破月線須留意轉弱風險。"
                        ),
                    })
            else:
                sc_badges.insert(0, {
                    "label": "🛡️ 留意月線·籌碼<55",
                    "level": "warn",
                    "detail": f"籌碼分數為 {conv_score} 分（<55），請留意月線支撐（交易日未滿 20 日）。",
                })

        div_alert = analysis.get("divergence_alert")
        if div_alert:
            div_title = str(div_alert.get("title", ""))
            if ("急拉" in div_title) or ("急殺" in div_title):
                div_lvl = "bull" if div_alert.get("type") == "bull" else "warn"
                div_detail = _strip_html(str(div_alert.get("desc", "")))
                sc_badges.append({
                    "label": div_title,
                    "level": div_lvl,
                    "detail": f"{div_detail}（僅作當日價量背離防呆警示，不參與純籌碼評分）",
                })

        if sc_badges:
            cls_map = {"bull": "res-bull", "bear": "res-bear", "warn": "res-warn", "orange": "res-orange", "info": "res-info"}
            pill_list = [
                f'<span class="res-badge {cls_map.get(b.get("level", "info"), "res-info")}" title="{str(b.get("detail", "")).replace(chr(34), "&quot;")}">{b.get("label", "")}</span>'
                for b in sc_badges
            ]
            badges_html = f'<div class="badge-row">{"".join(pill_list)}</div>'

        st.markdown(
            f'<div class="hero-panel {hero_cls}">'
            f'  <div class="hero-left-col">'
            f'    <div class="hero-score-box">'
            f'      <div class="hero-score-label"><span>籌碼健康分數</span><span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{score_tip_html}</span></span></div>'
            f'      <div class="score-val" style="color:{score_col};">{conv_score} <span style="font-size:0.88rem; font-weight:500; color:#94a3b8;">/ 100</span></div>'
            f'      <div class="score-bar-bg"><div class="score-bar-fill" style="width:{conv_score}%; background:{score_col};"></div></div>'
            f'      <div class="hero-score-sub" style="color:{score_col};">{score_lbl}</div>'
            f'    </div>'
            f'    {hero_price_html}'
            f'  </div>'
            f'  <div>'
            f'    <div class="hero-body-title">{scenario.get("title", "")}</div>'
            f'    {breakdown_html}{sc_desc_html}{sc_action_html}{badges_html}'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # =====================================================================
    # 第一屏主視覺：股價、籌碼波段燈號、多空進出點與主力 VWAP 成本線走勢
    # =====================================================================
    st.markdown(
        f'<h4 style="margin:0.4rem 0 0.5rem 0;">📉 {stock_title_link_html} 股價、籌碼波段燈號與主力 VWAP 成本線走勢</h4>',
        unsafe_allow_html=True,
    )

    available_brokers = [c for c in df_chips_full.columns if c != "date"]
    wave_broker_names = [n for n in (analysis.get("wave_broker_names") or []) if n in available_brokers]
    default_selected = [n for n in top3_names if n in available_brokers] or available_brokers[:1]
    winner_names = [w["name"] for w in winner_brokers if w["name"] in available_brokers]

    ms_key = f"ms_{target_stock}"
    if ms_key not in st.session_state:
        st.session_state[ms_key] = default_selected
    else:
        cleaned_sel = [b for b in st.session_state[ms_key] if b in available_brokers]
        if cleaned_sel != st.session_state[ms_key]:
            st.session_state[ms_key] = cleaned_sel or default_selected

    st.markdown(
        '<div style="font-size:0.85rem; color:#cbd5e1; margin-bottom:4px; line-height:1.45;">'
        '選擇要觀察的券商分點或「投信」（預設為近 60 日三大波段主力；點右側可一鍵切換全體波段分點）：'
        '</div>',
        unsafe_allow_html=True,
    )

    col_sel, col_btn0, col_btn1, col_btn2 = st.columns([3.2, 1.15, 1.05, 1.05], vertical_alignment="top")
    with col_btn0:
        if st.button("🌐 全體波段分點", width="stretch", disabled=not bool(wave_broker_names), help="一鍵帶入全部追蹤波段分點（已排除隔日沖與投信，避免與本土分點重複計數）"):
            st.session_state[ms_key] = wave_broker_names
            st.rerun()
    with col_btn1:
        if st.button("⚡ 三大波段主力", width="stretch", disabled=not bool(top3_names)):
            st.session_state[ms_key] = [n for n in top3_names if n in available_brokers]
            st.rerun()
    with col_btn2:
        if st.button("🏆 帶入贏家分點", width="stretch", disabled=not bool(winner_names)):
            st.session_state[ms_key] = winner_names[:3]
            st.rerun()
    with col_sel:
        selected_brokers = st.multiselect(
            "選擇要觀察的券商分點或投信",
            options=available_brokers,
            key=ms_key,
            label_visibility="collapsed",
        )

    c_opt1, c_opt2, c_opt3, c_opt4, c_opt5 = st.columns([0.95, 2.15, 1.00, 1.02, 1.02])
    b_chart_seg = f"·廣度≥{int(round(active_long_breadth))}%" if active_long_breadth > 0 else ""
    with c_opt1:
        show_ma = st.checkbox("顯示 10/20MA", value=True, help="均線僅作主圖視覺對照，已完全排除於籌碼評分與回測之外")
    with c_opt2:
        show_health_regime = st.checkbox(
            f"籌碼波段燈號 (C3純多 ≥{active_bull_in}{b_chart_seg} / 連{active_out_confirm}日<{active_bull_out})",
            value=bool(has_health_series),
            disabled=not bool(has_health_series),
            key="chk_show_health_regime",
            help=(
                f"C3 純做多持倉區塊，直接讀取回測引擎每日持倉序列，與次日開盤進出場點 100% 同日對齊"
                f"（進 {active_in_confirm} 日 / 出 {active_out_confirm} 日確認；強多豁免={'開' if active_strong_exempt else '關'}）。"
            ),
        )
    with c_opt3:
        show_trade_markers = st.checkbox(
            "顯示進出場點",
            value=bool(has_health_series),
            disabled=not bool(has_health_series),
            help="依 C3 純做多主策略（或自訂回測參數），在主圖標註每次進場與出場點位（標記視覺貼齊收盤線）",
        )
    with c_opt4:
        show_cost_60d = st.checkbox("60日波段成本", value=True, help="勾選顯示近 60 日主力 VWAP 波段成本線（橘色虛線）")
    with c_opt5:
        show_cost_ytd = st.checkbox("今年累計成本", value=False, help="勾選顯示今年以來主力 VWAP 累計成本線（粉紅點虛線，可與 60 日同時疊圖比較）")

    if st.session_state["subchart_mode"] == "score" and not has_health_series:
        st.session_state["subchart_mode"] = "flow"
    elif st.session_state["subchart_mode"] == "credit" and not has_aux_series:
        st.session_state["subchart_mode"] = "flow"
    active_sub = st.session_state["subchart_mode"]

    if not selected_brokers:
        st.warning("請至少選擇一個券商分點或「投信」來繪製圖表。")
    else:
        price_cols = [c for c in ["date", "open", "high", "low", "close", "vwap", "adj_factor"] if c in df_price_full.columns]
        df_plot = df_price_full[price_cols].merge(df_chips_full, on="date", how="left")
        chip_merge_cols = [c for c in df_chips_full.columns if c != "date"]
        if chip_merge_cols:
            df_plot[chip_merge_cols] = df_plot[chip_merge_cols].fillna(0.0)

        if has_health_series:
            h_merge_cols = [c for c in ["date", "health_score", "trend_score", "sub_type"] if c in df_health.columns]
            df_plot = df_plot.merge(df_health[h_merge_cols], on="date", how="left")
            if "trend_score" not in df_plot.columns:
                df_plot["trend_score"] = float("nan")
        else:
            df_plot["health_score"], df_plot["trend_score"], df_plot["sub_type"] = float("nan"), float("nan"), ""
        if df_aux_full is not None and not df_aux_full.empty:
            aux_cols = [c for c in ["date", "margin_bal", "sbl_bal"] if c in df_aux_full.columns]
            if len(aux_cols) > 1:
                df_plot = df_plot.merge(df_aux_full[aux_cols], on="date", how="left")

        df_plot["ma10"] = df_plot["close"].rolling(10).mean()
        df_plot["ma20"] = df_plot["close"].rolling(20).mean()

        daily_net = df_plot[selected_brokers].sum(axis=1)
        cum_total = daily_net.cumsum()
        cost_60d_series, latest_cost_60d, latest_inv_60d = (
            calculate_main_force_cost(df_plot, daily_net, window_days=STRATEGY_PARAMS["wave_lookback_days"])
            if show_cost_60d
            else (pd.Series(dtype=float), 0.0, 0.0)
        )
        ytd_plot_start = f"{str(latest_trade_date)[:4]}-01-01"
        ytd_anchor_start = f"{str(valid_anchor_date)[:4]}-01-01"
        cost_ytd_series, latest_cost_ytd, latest_inv_ytd = (
            calculate_main_force_cost(df_plot, daily_net, window_days=None, start_date_min=ytd_plot_start)
            if show_cost_ytd
            else (pd.Series(dtype=float), 0.0, 0.0)
        )

        # 方案 B：主圖保留完整走勢供復盤（搭配黃色基準線），成本橫幅則嚴格對齊所選籌碼基準日
        if valid_anchor_date != latest_trade_date:
            df_plot_anchor = df_plot[df_plot["date"].astype(str) <= valid_anchor_date].reset_index(drop=True)
            daily_net_anchor = df_plot_anchor[selected_brokers].sum(axis=1)
            _, banner_cost_60d, banner_inv_60d = (
                calculate_main_force_cost(df_plot_anchor, daily_net_anchor, window_days=STRATEGY_PARAMS["wave_lookback_days"])
                if show_cost_60d
                else (pd.Series(dtype=float), 0.0, 0.0)
            )
            _, banner_cost_ytd, banner_inv_ytd = (
                calculate_main_force_cost(df_plot_anchor, daily_net_anchor, window_days=None, start_date_min=ytd_anchor_start)
                if show_cost_ytd
                else (pd.Series(dtype=float), 0.0, 0.0)
            )
            banner_close = display_close
            banner_close_lbl = f"基準日 {valid_anchor_date} 收盤價"
        else:
            banner_cost_60d, banner_inv_60d = latest_cost_60d, latest_inv_60d
            banner_cost_ytd, banner_inv_ytd = latest_cost_ytd, latest_inv_ytd
            banner_close = float(df_plot.iloc[-1]["close"])
            banner_close_lbl = "最新有效收盤價"

        is_all_wave_selected = bool(wave_broker_names) and set(selected_brokers) == set(wave_broker_names)
        if len(selected_brokers) == 1:
            target_label = selected_brokers[0]
        elif is_all_wave_selected:
            target_label = f"全體波段分點({len(selected_brokers)}家)合力"
        else:
            target_label = f"所選 {len(selected_brokers)} 個分點合力"

        banner_lines = []
        for is_on, mode_tag, l_cost, l_inv, accent_col in (
            (show_cost_60d, "近 60 日 VWAP 成本", banner_cost_60d, banner_inv_60d, "#ffb74d"),
            (show_cost_ytd, "今年累計 VWAP 成本", banner_cost_ytd, banner_inv_ytd, "#f472b6"),
        ):
            if not is_on:
                continue
            if l_cost > 0 and l_inv > 0:
                sel_pnl = (banner_close - l_cost) / l_cost * 100.0
                pnl_color = "#ef5350" if sel_pnl > 0 else ("#26a69a" if sel_pnl < 0 else "#cbd5e1")
                banner_lines.append(
                    f'💰 <b>{target_label}</b> {mode_tag}：'
                    f'<b style="color:{accent_col};">{l_cost:,.2f} 元</b> ｜ '
                    f'區間剩餘庫存：<b>{int(round(l_inv)):,} 張</b> ｜ '
                    f'對照{banner_close_lbl} ({banner_close:.2f} 元) 帳面損益：'
                    f'<b style="color:{pnl_color};">{sel_pnl:+.2f}%</b>'
                )
            else:
                banner_lines.append(f'💰 <b>{target_label}</b> 在「{mode_tag}」基準下剩餘庫存已歸零（無持有庫存）')

        if banner_lines:
            st.markdown(f'<div class="cost-banner">{"<br>".join(banner_lines)}</div>', unsafe_allow_html=True)

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.19,
            row_heights=[0.56, 0.44],
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        )

        # --- Row 1：單色收盤價折線、選配 10/20MA、主力成本線與波段紅綠背景區塊 ---
        if show_ma:
            fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma10"], name="10MA", legend="legend", line=dict(color="rgba(56, 189, 248, 0.78)", width=1.3), hovertemplate="%{y:,.2f} 元<extra>10MA</extra>"), row=1, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma20"], name="20MA", legend="legend", line=dict(color="rgba(192, 132, 252, 0.85)", width=1.5), hovertemplate="%{y:,.2f} 元<extra>20MA</extra>"), row=1, col=1, secondary_y=False)

        if show_cost_60d and cost_60d_series.notna().any():
            fig.add_trace(go.Scatter(x=df_plot["date"], y=cost_60d_series, name="60日成本", legend="legend", line=dict(color="#FF9100", width=2.2, dash="dash"), connectgaps=False, hovertemplate="%{y:,.2f} 元<extra>" + target_label + " 60日成本</extra>"), row=1, col=1, secondary_y=False)
        if show_cost_ytd and cost_ytd_series.notna().any():
            fig.add_trace(go.Scatter(x=df_plot["date"], y=cost_ytd_series, name="今年成本", legend="legend", line=dict(color="#f472b6", width=2.2, dash="dashdot"), connectgaps=False, hovertemplate="%{y:,.2f} 元<extra>" + target_label + " 今年成本</extra>"), row=1, col=1, secondary_y=False)

        if show_health_regime and has_health_series:
            regime_bands, regime_list = _build_health_regime_bands(df_plot["date"], sim_res)
            reg_label_map = {"bull": "🔴 波段偏多", "bear": "🟢 波段偏空", "neutral": "🟡 空手觀望"}
            price_hover_texts = [
                f"{cl_v:,.2f} 元 ｜ 籌碼 {int(round(sc_v))} 分（{reg_label_map.get(reg_v, '')}）"
                if pd.notna(sc_v)
                else (f"{cl_v:,.2f} 元 ｜ ⏳ 籌碼結算中" if st_v == "結算中" else f"{cl_v:,.2f} 元")
                for cl_v, sc_v, reg_v, st_v in zip(df_plot["close"], df_plot["health_score"], regime_list, df_plot["sub_type"].fillna(""))
            ]
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["close"],
                    name="收盤價",
                    legend="legend",
                    line=dict(color="#FFD700", width=2.6),
                    text=price_hover_texts,
                    hovertemplate="%{text}<extra>收盤／籌碼</extra>",
                ),
                row=1, col=1, secondary_y=False,
            )
            first_dt = df_plot["date"].iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[first_dt],
                    y=[None],
                    mode="markers",
                    marker=dict(symbol="square", size=10, color="rgba(239, 83, 80, 0.55)"),
                    name="波段持多區",
                    legend="legend",
                    hoverinfo="skip",
                ),
                row=1, col=1, secondary_y=False,
            )
            n_plot = len(df_plot)
            for b_start, b_end, b_reg in regime_bands:
                band_color = "rgba(239, 83, 80, 0.13)" if b_reg == "bull" else "rgba(38, 166, 154, 0.13)"
                x0_v = b_start
                if b_end < n_plot - 1:
                    x1_v = b_end + 1
                else:
                    x1_v = (b_end + 0.35) if (b_start == b_end) else b_end
                fig.add_vrect(x0=x0_v, x1=x1_v, fillcolor=band_color, line_width=0, layer="below", row=1, col=1)
        else:
            price_hover_texts = [
                f"{cl_v:,.2f} 元 ｜ 籌碼 {int(round(sc_v))} 分（{st_v}）"
                if pd.notna(sc_v)
                else (f"{cl_v:,.2f} 元 ｜ ⏳ 籌碼結算中" if st_v == "結算中" else f"{cl_v:,.2f} 元")
                for cl_v, sc_v, st_v in zip(df_plot["close"], df_plot["health_score"], df_plot["sub_type"].fillna(""))
            ]
            fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["close"], name="收盤價", legend="legend", line=dict(color="#FFD700", width=2.6), text=price_hover_texts, hovertemplate="%{text}<extra>收盤價</extra>"), row=1, col=1, secondary_y=False)

        fig.update_yaxes(row=1, col=1, secondary_y=True, visible=False)
        if show_trade_markers and isinstance(sim_res, dict) and sim_res.get("valid"):
            strats_chart = sim_res.get("strategies") or {}
            both_trades = (strats_chart.get("long_pure") or strats_chart.get("both_pure") or {}).get("trades") or []
            entry_by_date = {t["entry_date"]: t for t in both_trades}
            close_by_date = dict(zip(df_plot["date"].astype(str), pd.to_numeric(df_plot["close"], errors="coerce")))

            long_in_x, long_in_y = [], []
            short_in_x, short_in_y = [], []
            long_out_x, long_out_y = [], []
            short_out_x, short_out_y = [], []

            for t in both_trades:
                e_dt = t["entry_date"]
                e_px = float(close_by_date.get(e_dt, t["entry_price"]))
                t_no = t["no"]

                if t["direction"] == "做多":
                    long_in_x.append(e_dt)
                    long_in_y.append(e_px)
                else:
                    short_in_x.append(e_dt)
                    short_in_y.append(e_px)

                if not t.get("is_open", False):
                    x_dt = t["exit_date"]
                    next_ent = entry_by_date.get(x_dt)
                    is_direct_rev = (next_ent is not None) and (next_ent["no"] != t_no)
                    if not is_direct_rev:
                        x_px = float(close_by_date.get(x_dt, t["exit_price"]))
                        if t["direction"] == "做多":
                            long_out_x.append(x_dt)
                            long_out_y.append(x_px)
                        else:
                            short_out_x.append(x_dt)
                            short_out_y.append(x_px)

            if long_in_x:
                fig.add_trace(
                    go.Scatter(
                        x=long_in_x,
                        y=long_in_y,
                        mode="markers",
                        name="做多進",
                        legend="legend",
                        marker=dict(symbol="circle", size=13, color="#ff1744", line=dict(width=0)),
                        hoverinfo="skip",
                        cliponaxis=False,
                    ),
                    row=1, col=1, secondary_y=False,
                )
            if long_out_x:
                fig.add_trace(
                    go.Scatter(
                        x=long_out_x,
                        y=long_out_y,
                        mode="markers",
                        name="做多出",
                        legend="legend",
                        marker=dict(symbol="circle", size=13, color="#00e676", line=dict(width=0)),
                        hoverinfo="skip",
                        cliponaxis=False,
                    ),
                    row=1, col=1, secondary_y=False,
                )
            if short_in_x:
                fig.add_trace(
                    go.Scatter(
                        x=short_in_x,
                        y=short_in_y,
                        mode="markers",
                        name="放空進",
                        legend="legend",
                        marker=dict(symbol="triangle-down", size=16, color="#00e676", line=dict(width=0)),
                        hoverinfo="skip",
                        cliponaxis=False,
                    ),
                    row=1, col=1, secondary_y=False,
                )
            if short_out_x:
                fig.add_trace(
                    go.Scatter(
                        x=short_out_x,
                        y=short_out_y,
                        mode="markers",
                        name="放空出",
                        legend="legend",
                        marker=dict(symbol="triangle-up", size=16, color="#ff1744", line=dict(width=0)),
                        hoverinfo="skip",
                        cliponaxis=False,
                    ),
                    row=1, col=1, secondary_y=False,
                )
        fig.update_yaxes(title_text="股價／成本 (元)", row=1, col=1, secondary_y=False, showgrid=True)

        # --- Row 2：依切換按鈕顯示「籌碼分數走勢」／「主力買賣超」／「融資與借券餘額」 ---
        if active_sub == "score" and has_health_series:
            n_rows = len(df_plot)
            fig.add_hrect(y0=active_bull_in, y1=100, fillcolor="rgba(239, 83, 80, 0.08)", line_width=0, layer="below", row=2, col=1)
            fig.add_hrect(y0=0, y1=bear_max, fillcolor="rgba(38, 166, 154, 0.08)", line_width=0, layer="below", row=2, col=1)
            fig.add_trace(
                go.Scatter(x=df_plot["date"], y=df_plot["health_score"], name="籌碼分數", legend="legend2", line=dict(color="#38bdf8", width=2.5), connectgaps=False, hovertemplate="%{y:.0f} 分<extra>籌碼分數</extra>"),
                row=2, col=1, secondary_y=False,
            )
            threshold_lines = [
                (active_bull_in, f"進場(≥{active_bull_in})", "rgba(239, 83, 80, 0.85)", "dash"),
                (active_bull_out, f"出場(<{active_bull_out})", "rgba(251, 146, 60, 0.80)", "dot"),
                (bear_max, f"警戒(≤{bear_max})", "rgba(38, 166, 154, 0.85)", "dash"),
            ]
            for th_val, th_name, th_col, th_dash in threshold_lines:
                fig.add_trace(
                    go.Scatter(x=df_plot["date"], y=[th_val] * n_rows, name=th_name, legend="legend2", line=dict(color=th_col, width=1.35, dash=th_dash), hoverinfo="skip"),
                    row=2, col=1, secondary_y=False,
                )
            fig.update_yaxes(title_text="籌碼分數", range=[0, 102], dtick=20, row=2, col=1, secondary_y=False, showgrid=True)
            fig.update_yaxes(row=2, col=1, secondary_y=True, visible=False)

        elif active_sub == "credit" and has_aux_series:
            if "margin_bal" in df_plot.columns and df_plot["margin_bal"].notna().any():
                fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["margin_bal"], name="融資餘額", legend="legend2", line=dict(color="#f59e0b", width=2.2), connectgaps=True, hovertemplate="%{y:,.0f} 張<extra>融資餘額</extra>"), row=2, col=1, secondary_y=False)
            if "sbl_bal" in df_plot.columns and df_plot["sbl_bal"].notna().any():
                fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["sbl_bal"], name="借券餘額", legend="legend2", line=dict(color="#a78bfa", width=2.2, dash="dot"), connectgaps=True, hovertemplate="%{y:,.0f} 張<extra>借券賣出餘額</extra>"), row=2, col=1, secondary_y=True)
            fig.update_yaxes(title_text="融資餘額 (張)", row=2, col=1, secondary_y=False, showgrid=True, tickformat=",.0f")
            fig.update_yaxes(title_text="借券賣出 (張)", row=2, col=1, secondary_y=True, showgrid=False, tickformat=",.0f")

        else:
            bar_colors = ["#ef5350" if v >= 0 else "#26a69a" for v in daily_net]
            bar_label = f"{target_label} 每日買賣超"
            fig.add_trace(go.Bar(x=df_plot["date"], y=daily_net, name="每日買賣超", legend="legend2", marker_color=bar_colors, opacity=0.85, hovertemplate="%{y:+,.0f} 張<extra>" + bar_label + "</extra>"), row=2, col=1, secondary_y=False)
            line_label = f"{target_label} 累計張數"
            fig.add_trace(go.Scatter(x=df_plot["date"], y=cum_total, name="累計張數", legend="legend2", line=dict(color="#00E5FF", width=2.4), hovertemplate="%{y:+,.0f} 張<extra>" + line_label + "</extra>"), row=2, col=1, secondary_y=True)
            fig.add_hline(y=0, line_width=1, line_color="rgba(255, 255, 255, 0.25)", row=2, col=1)
            fig.update_yaxes(title_text="每日買賣超 (張)", row=2, col=1, secondary_y=False, showgrid=True, zeroline=True, tickformat=",.0f")
            fig.update_yaxes(title_text="統計張數 (累計張)", row=2, col=1, secondary_y=True, showgrid=False, tickformat=",.0f")

        date_list = df_plot["date"].tolist()
        if range_type not in ("全部", "今日") and start_filter != end_filter:
            match_indices = [i for i, d in enumerate(date_list) if start_filter <= d <= end_filter]
            if len(match_indices) >= 2:
                fig.add_vrect(x0=match_indices[0] - 0.5, x1=match_indices[-1] + 0.5, fillcolor="rgba(255, 255, 255, 0.06)", line_width=1, line_dash="dot", line_color="rgba(255, 255, 255, 0.28)")

        if (valid_anchor_date != latest_trade_date) and (valid_anchor_date in date_list):
            fig.add_vline(x=date_list.index(valid_anchor_date), line_width=1.4, line_dash="dash", line_color="rgba(251, 191, 36, 0.75)")

        n_pts = len(df_plot)
        tick_step = max(1, n_pts // 10)
        tick_indices = list(range(0, n_pts, tick_step))
        if (n_pts - 1) not in tick_indices:
            if tick_indices and ((n_pts - 1) - tick_indices[-1]) < max(3, tick_step * 0.5):
                tick_indices[-1] = n_pts - 1
            else:
                tick_indices.append(n_pts - 1)
        tick_vals = [df_plot["date"].iloc[i] for i in tick_indices]
        tick_texts = [d[5:].replace("-", "/") for d in tick_vals]
        fig.update_xaxes(type="category", tickmode="array", tickvals=tick_vals, ticktext=tick_texts, showgrid=False)

        d1_low = float(fig.layout.yaxis.domain[0]) if (fig.layout.yaxis and fig.layout.yaxis.domain) else 0.49
        d2_low = float(fig.layout.yaxis3.domain[0]) if (fig.layout.yaxis3 and fig.layout.yaxis3.domain) else 0.0

        fig.update_layout(
            height=720,
            template="plotly_dark",
            hovermode="x unified",
            margin=dict(l=10, r=10, t=20, b=88),
            legend=dict(orientation="h", yanchor="top", y=d1_low - 0.012, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11), tracegroupgap=2, itemwidth=30),
            legend2=dict(orientation="h", yanchor="top", y=d2_low - 0.072, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11), tracegroupgap=2, itemwidth=30),
        )

        st.plotly_chart(fig, width="stretch", config={"displayModeBar": "hover"})

        # --- 下方副圖三合一快速切換按鈕列（置於副圖正下方） ---
        sub_lbl_col, sub_b1, sub_b2, sub_b3, _ = st.columns([1.0, 1.3, 1.2, 1.35, 1.5])
        with sub_lbl_col:
            st.markdown('<div class="snap-bar-label">🔀 副圖切換：</div>', unsafe_allow_html=True)
        with sub_b1:
            if st.button("📈 籌碼分數走勢", key="btn_sub_score", type="primary" if active_sub == "score" else "secondary", disabled=not bool(has_health_series), width="stretch"):
                st.session_state["subchart_mode"] = "score"
                st.rerun()
        with sub_b2:
            if st.button("📊 主力買賣超", key="btn_sub_flow", type="primary" if active_sub == "flow" else "secondary", width="stretch"):
                st.session_state["subchart_mode"] = "flow"
                st.rerun()
        with sub_b3:
            if st.button("💳 融資／借券餘額", key="btn_sub_credit", type="primary" if active_sub == "credit" else "secondary", disabled=not bool(has_aux_series), width="stretch"):
                st.session_state["subchart_mode"] = "credit"
                st.rerun()

    st.write("")

    # =====================================================================
    # 下方四大深度分頁：分點與主力動向 ／ 信用、集保與籌碼結構 ／ 波段模擬回測 ／ 分數拆解與因子診斷
    # =====================================================================
    tab_brokers, tab_structure, tab_backtest, tab_diag = st.tabs([
        "📊 分點與主力動向",
        "🧩 籌碼結構",
        "🧪 波段模擬回測",
        "📋 分數拆解與因子診斷",
    ])

    # ---------------------------------------------------------------------
    # 分頁一：波段(20日)全體主力 ＋ 波段(60日)三大主力、投信獨立追蹤、排行榜與贏家雷達
    # ---------------------------------------------------------------------
    with tab_brokers:
        # --- 分點統計區間（收於分頁一頂端，僅聯動本分頁區間數據、收盤區間漲跌與主圖白框） ---
        rng_lbl_col, rng_opt_col = st.columns([0.95, 5.4], vertical_alignment="center")
        with rng_lbl_col:
            st.markdown('<div class="snap-bar-label" style="padding-top:2px;">📅 分點區間：</div>', unsafe_allow_html=True)
        with rng_opt_col:
            st.radio(
                "選擇分點統計區間",
                options=["今日", "5日", "10日", "20日", "60日", "全部", "指定日期"],
                index=0,
                horizontal=True,
                key="broker_range_type",
                label_visibility="collapsed",
                help="僅聯動本分頁區間數據、收盤區間漲跌與主圖白框，不影響籌碼總分與波段燈號",
            )
        if st.session_state.get("broker_range_type") == "指定日期":
            _, dt_c1, dt_c2, dt_hint = st.columns([0.95, 1.35, 1.35, 2.7], vertical_alignment="center")
            with dt_c1:
                st.text_input("起始日期 (8碼)", value=tw_year_start_compact, key="broker_custom_start")
            with dt_c2:
                st.text_input("結束日期 (8碼)", value=tw_today_compact, key="broker_custom_end")
            with dt_hint:
                st.caption("請輸入 8 碼數字（例：20260501），按 Enter 套用")
        if range_date_warn:
            st.warning(f"⚠️ {range_date_warn}")
        ctrl5 = float(analysis.get("top3_5d_ctrl_pct", 0.0) or 0.0)
        z5 = analysis.get("top3_5d_ctrl_z")
        flt5 = analysis.get("top3_5d_float_pct")
        z_tip_html = build_z_tooltip_html(stock_title, ctrl5, z5)
        wave_agg_info = analysis.get("wave_agg_info")
        is_single_day_range = (range_type == "今日")

        raw_status_html = analysis.get("status_html", "N/A")
        top3_period_net = int(analysis.get("top3_period_net", 0))
        if "吃貨中" in raw_status_html:
            if is_chip_complete and conv_score is not None and conv_score <= bear_max:
                display_status_html = f'🟡 區間內波段(60日)三大主力逆勢承接（{_span_num(top3_period_net)}｜整體籌碼偏發散）'
            elif z5 is not None and abs(z5) < 1.0:
                display_status_html = f'🟡 區間內波段(60日)三大主力小幅買超（{_span_num(top3_period_net)}｜屬日常波動）'
            else:
                display_status_html = raw_status_html
        else:
            display_status_html = raw_status_html

        if has_broker_today:
            # --- 頂列：區間內波段(20日)全體主力統計（與三大主力同排版） ---
            wave_head_html = ""
            if isinstance(wave_agg_info, dict) and int(wave_agg_info.get("broker_count", 0) or 0) > 0:
                w_cnt = int(wave_agg_info.get("broker_count", 0) or 0)
                w_per_net = int(wave_agg_info.get("period_net", 0) or 0)
                w_per_ctrl = float(wave_agg_info.get("period_ctrl_pct", 0.0) or 0.0)
                w_20d_ctrl = float(wave_agg_info.get("ctrl_20d_pct", 0.0) or 0.0)
                w_20d_z = wave_agg_info.get("ctrl_20d_z")
                w_flt_20d = wave_agg_info.get("float_20d_pct")
                w_cost_20d = float(wave_agg_info.get("cost_20d", 0.0) or 0.0)
                w_pnl_20d = wave_agg_info.get("pnl_20d_pct")
                w_status_html = wave_agg_info.get("status_html") or (
                    f"🔵 區間內波段(20日)全體主力鎖碼觀望（{_span_num(w_per_net)}）({w_cnt}家)"
                )

                w_stat_parts = [f"區間控盤 {_span_ctrl(w_per_ctrl)}", f"近20日控盤 {_span_ctrl(w_20d_ctrl)}"]
                if w_20d_z is not None:
                    w_stat_parts.append(f"Z: <b>{w_20d_z:+.1f}σ</b>")
                if w_flt_20d is not None:
                    w_stat_parts.append(f"佔股本 <b>{w_flt_20d:+.2f}%</b>")
                if w_cost_20d > 0:
                    w_pnl_tip = f' title="帳面損益 {w_pnl_20d:+.2f}%"' if w_pnl_20d is not None else ""
                    w_stat_parts.append(f"<span{w_pnl_tip}>合力成本 <b style='color:#ffb74d;'>{w_cost_20d:,.2f} 元</b></span>")

                w_z_line = (
                    f"目前 <b>{stock_title}</b> 全體波段分點（{w_cnt}家，排除隔日沖與投信）近 20 日控盤率為 <b>{w_20d_ctrl:+.1f}%</b>，"
                    f"對應過去 60 日滾動 Z-Score 為 <b>{w_20d_z:+.2f}σ</b>。"
                    if w_20d_z is not None
                    else f"目前 <b>{stock_title}</b> 全體波段分點（{w_cnt}家，排除隔日沖與投信）近 20 日控盤率為 <b>{w_20d_ctrl:+.1f}%</b>（Z-Score 樣本累積中）。"
                )
                wave_tip_html = (
                    f"{w_z_line}<br><br>"
                    "<b>全體波段主力合力說明：</b><br>"
                    "涵蓋追蹤池內全部非隔日沖分點（買賣兩端合計），是中線趨勢面評分的核心引擎；"
                    "若與下方「波段(60日)三大主力」同向代表大資金高度共振，若背離則須留意少數硬撐或換手接棒。"
                )
                wave_head_html = (
                    f'  <div class="mf-panel-head">'
                    f'    <div class="mf-panel-status">{w_status_html}<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{wave_tip_html}</span></span></div>'
                    f'    <div class="mf-panel-stats">{"｜".join(w_stat_parts)}</div>'
                    f'  </div>'
                )

            # --- 次列：區間內波段(60日)三大主力統計與明細 ---
            top3_ctrl_val = float(analysis.get("top3_period_ctrl_pct", 0.0) or 0.0)
            top3_cost_val = float(analysis.get("top3_cost", 0.0) or 0.0)
            top3_pnl_val = analysis.get("top3_pnl_pct")
            filtered_dt_list = analysis.get("filtered_day_traders") or []
            top3_rows = analysis.get("top3_rows", [])

            stat_parts = [f"區間控盤 {_span_ctrl(top3_ctrl_val)}", f"近5日控盤 {_span_ctrl(ctrl5)}"]
            if z5 is not None:
                stat_parts.append(f"Z: <b>{z5:+.1f}σ</b>")
            if flt5 is not None:
                stat_parts.append(f"佔股本 <b>{flt5:+.2f}%</b>")
            if top3_cost_val > 0:
                pnl_tip = f' title="帳面損益 {top3_pnl_val:+.2f}%"' if top3_pnl_val is not None else ""
                stat_parts.append(f"<span{pnl_tip}>合力成本 <b style='color:#ffb74d;'>{top3_cost_val:,.2f} 元</b></span>")

            meta_pills = []
            if top3_names:
                p1_name = analysis.get("primary_player") or top3_names[0]
                p1_cost_v = float(analysis.get("primary_cost", 0.0) or 0.0)
                p1_cost_seg = f" ｜ 單一均價 <b>{p1_cost_v:,.2f} 元</b>" if p1_cost_v > 0 else ""
                meta_pills.append(f'<span class="mf-meta-pill">👑 最大主力：{analysis.get("main_force_html", p1_name)}{p1_cost_seg}</span>')
            if filtered_dt_list:
                meta_pills.append(f'<span class="mf-meta-pill" style="color:#fcd34d;">⚡ 已過濾短沖：{", ".join(filtered_dt_list[:3])}</span>')
            meta_row_html = f'  <div class="mf-meta-row">{"".join(meta_pills)}</div>' if meta_pills else ""

            if top3_rows:
                ctrl_tip_text = "計算公式：該分點本區間淨買賣超張數 ÷ 本區間總成交量。滑鼠移到分點名稱可查看今年累計張數、週轉係數與歷史 20 日前瞻勝率。"
                row_cls = "mf-row mf-row-7col" if is_single_day_range else "mf-row"
                rows_html = []
                for r in top3_rows:
                    tag_html = "".join([f'<span class="mf-tag-pill">{t}</span>' for t in (r.get("tags") or [])[:1]])
                    wr_txt = f"20日勝率 {r['win_rate']:.1f}%（均報 {r['avg_fwd_ret']:+.1f}%）" if r.get("win_rate") is not None else "勝率樣本累積中"
                    name_title = f"今年累計 {r['ytd']:+,} 張｜60日週轉係數 {r.get('churn_ratio', 0):.1f}x｜{wr_txt}"
                    period_cell = "" if is_single_day_range else f'<div class="mf-cell"><span class="mf-lbl">本區間</span>{_span_num(r["period"])}</div>'
                    rows_html.append(
                        f'<div class="{row_cls}">'
                        f'  <div class="mf-name" title="{name_title}">◦ {r["name"]} {tag_html}</div>'
                        f'  <div class="mf-cell"><span class="mf-lbl">近 60 日</span>{_span_num(r["net_60d"])}</div>'
                        f'  {period_cell}'
                        f'  <div class="mf-cell"><span class="mf-lbl">{day_word}</span>{_span_num(r["d1"])}</div>'
                        f'  <div class="mf-cell"><span class="mf-lbl">近 10 日</span>{_span_num(r["d10"])}</div>'
                        f'  <div class="mf-cell"><span class="mf-lbl">近 20 日</span>{_span_num(r["d20"])}</div>'
                        f'  <div class="mf-cell" style="justify-content:center;">{_span_streak(r["streak"])}</div>'
                        f'  <div class="mf-cell"><span class="mf-lbl">控盤率<span class="tip-wrap tip-left">ⓘ<span class="tip-box">{ctrl_tip_text}</span></span></span>{_span_ctrl(r["ctrl_pct"])}</div>'
                        f'</div>'
                    )
                mf_body_html = f'<div class="mf-list">{"".join(rows_html)}</div>'
            else:
                mf_body_html = '<div style="font-size:0.84rem; color:#94a3b8; padding:6px 4px;">近 60 日追蹤券商分點累計皆為淨賣超（無波段買超主力，屬偏空格局）。</div>'

            st.markdown(
                f'<div class="mf-panel">'
                f'{wave_head_html}'
                f'  <div class="mf-panel-head">'
                f'    <div class="mf-panel-status">{display_status_html}<span class="tip-wrap tip-down">ⓘ<span class="tip-box tip-box-wide">{z_tip_html}</span></span></div>'
                f'    <div class="mf-panel-stats">{"｜".join(stat_parts)}</div>'
                f'  </div>'
                f'{meta_row_html}'
                f'  {mf_body_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            if analysis.get("remark_md"):
                st.markdown(analysis["remark_md"])
        else:
            st.info(f"⏳ {valid_anchor_date} 主力分點明細尚未公布，待盤後分點資料更新後將自動顯示當日主力明細與買賣超排行榜；可先點擊上方「{prev_btn_name}」檢視前一日完整明細。")

        # --- 投信獨立追蹤列（今日模式自動隱藏重複的「區間」數值） ---
        trust_info = analysis.get("trust_info")
        if trust_info:
            trust_tip = (
                "投信下單分散於各大本土券商法人專戶中，其買賣流向已反映於分點明細與全市場集中度；"
                "為避免重複計權，本區採獨立追蹤（不計入籌碼健康總分），專供監控投信連買賣動能與真實持股水位"
                "（0.5%～5% 且 5 日／20 日同步買超時為認養加碼期，10% 以上須留意結帳賣壓）。"
            )
            t_is_pending = bool(trust_info.get("is_pending", False))
            t_day_word = "前日" if t_is_pending else day_word
            t_pend_dt = str(trust_info.get("pending_date", ""))
            t_eff_dt = str(trust_info.get("date", ""))
            t_pend_short = t_pend_dt[5:].replace("-", "/") if len(t_pend_dt) >= 10 else t_pend_dt
            t_eff_short = t_eff_dt[5:].replace("-", "/") if len(t_eff_dt) >= 10 else t_eff_dt
            pending_pill = (
                f'<span class="trust-tag" style="color:#fcd34d; background:rgba(245,158,11,0.16); border:1px solid rgba(245,158,11,0.45);">'
                f'⏳ {t_pend_short} 投信待公布（沿用 {t_eff_short}）</span>'
                if t_is_pending else ""
            )

            phase = trust_info.get("phase") or {}
            tier_style_map = {
                "bull": ("#fca5a5", "rgba(239,83,80,0.14)", "rgba(239,83,80,0.45)"),
                "warn": ("#fcd34d", "rgba(245,158,11,0.15)", "rgba(245,158,11,0.45)"),
                "info": ("#cbd5e1", "#232a3b", "#334155"),
            }
            mom_style_map = {
                "bull": ("#ef5350", "rgba(239,83,80,0.16)", "rgba(239,83,80,0.55)"),
                "bear": ("#26a69a", "rgba(38,166,154,0.16)", "rgba(38,166,154,0.55)"),
                "info": ("#94a3b8", "#232a3b", "#334155"),
            }
            t_col, t_bg, t_bd = tier_style_map.get(phase.get("tier_level", "info"), tier_style_map["info"])
            m_col, m_bg, m_bd = mom_style_map.get(phase.get("momentum_level", "info"), mom_style_map["info"])
            tier_pill = f'<span class="trust-tag" style="color:{t_col}; background:{t_bg}; border:1px solid {t_bd};">{phase.get("tier_label", "")}</span>' if phase.get("tier_label") else ""
            mom_pill = f'<span class="trust-tag" style="color:{m_col}; background:{m_bg}; border:1px solid {m_bd};">{phase.get("momentum", "")}</span>' if phase.get("momentum") else ""
            cost_seg = ""
            if trust_info.get("cost", 0) > 0 and trust_info.get("pnl_pct") is not None:
                p_val = trust_info["pnl_pct"]
                p_col = "#ef5350" if p_val > 0 else ("#26a69a" if p_val < 0 else "#cbd5e1")
                cost_seg = f'<span><span class="trust-lbl">60日均價</span><b style="color:#ffb74d;">{trust_info["cost"]:,.2f}</b> (<span style="color:{p_col}; font-weight:700;">{p_val:+.1f}%</span>)</span>'

            period_trust_seg = "" if (is_single_day_range and not t_is_pending) else f'<span><span class="trust-lbl">區間</span>{_span_num(trust_info["period"])}</span>'
            st.markdown(
                f'<div class="trust-bar">'
                f'  <div class="trust-title">🏦 投信獨立追蹤<span class="tip-wrap tip-right">ⓘ<span class="tip-box">{trust_tip}</span></span>{pending_pill}{tier_pill}{mom_pill}</div>'
                f'  <div class="trust-metrics-wrap">'
                f'    <div class="trust-primary"><span>{_span_streak(trust_info["streak"])}</span><span style="color:#475569;">｜</span><span><span class="trust-lbl">近 5 日</span>{_span_num(trust_info.get("d5", 0))}</span></div>'
                f'    <div class="trust-secondary"><span><span class="trust-lbl">{t_day_word}</span>{_span_num(trust_info["d1"])}</span>{period_trust_seg}<span><span class="trust-lbl">近 20 日</span>{_span_num(trust_info["d20"])}</span><span><span class="trust-lbl">今年</span>{_span_num(trust_info["ytd"])}</span><span><span class="trust-lbl">控盤</span>{_span_ctrl(trust_info["ctrl_pct"])}</span>{cost_seg}</div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if has_broker_today:
            # --- 分點排行榜（明確區隔全市場單日前 5 大 vs 追蹤波段池） ---
            top_buyers_60d = analysis.get("top_buyers", {})
            top_sellers_60d = analysis.get("top_sellers", {})
            ytd_buyers = analysis.get("ytd_top_buyers", {})
            ytd_sellers = analysis.get("ytd_top_sellers", {})
            tracked_today_buyers = analysis.get("today_buyers", {})
            tracked_today_sellers = analysis.get("today_sellers", {})

            daily_mkt_map = meta_saved.get("daily_market_top5", {}) if isinstance(meta_saved, dict) else {}
            mkt_snap = daily_mkt_map.get(valid_anchor_date) if isinstance(daily_mkt_map, dict) else None
            has_mkt_top5 = isinstance(mkt_snap, dict) and bool(mkt_snap.get("buyers") or mkt_snap.get("sellers"))

            short_dt = valid_anchor_date[5:] if len(valid_anchor_date) >= 10 else valid_anchor_date
            if has_mkt_top5:
                today_buyers = mkt_snap.get("buyers") or {}
                today_sellers = mkt_snap.get("sellers") or {}
                today_buy_title = f"🔴 {day_word}全市場買超前 5 大（{short_dt}）"
                today_sell_title = f"🟢 {day_word}全市場賣超前 5 大（{short_dt}）"
            else:
                today_buyers = tracked_today_buyers
                today_sellers = tracked_today_sellers
                today_buy_title = f"🔴 {day_word}追蹤池買超前 5 大（{short_dt}）"
                today_sell_title = f"🟢 {day_word}追蹤池賣超前 5 大（{short_dt}）"

            if top_buyers_60d or top_sellers_60d or today_buyers or today_sellers:
                st.write("")
                col_rank_hdr, col_rank_mode = st.columns([3.6, 1.4])
                with col_rank_hdr:
                    rank_cap = (
                        f"分點排行榜（左側＝全市場單日前 5 大 ｜ 右側＝追蹤池 {broker_count} 家分點 ｜ 🏆＝歷史贏家 ｜ ⚡＝高頻隔日沖）"
                        if has_mkt_top5
                        else f"分點排行榜（追蹤池 {broker_count} 家分點 ｜ 🏆＝歷史贏家 ｜ ⚡＝高頻隔日沖；按「全部更新」後左側自動升級全市場單日前 5 大）"
                    )
                    st.caption(rank_cap)
                with col_rank_mode:
                    rank_mode = st.radio(
                        "右側兩欄口徑",
                        options=["近 60 日波段", "今年累計"],
                        index=0,
                        horizontal=True,
                        label_visibility="collapsed",
                        key="rank_mode_radio",
                    )

                right_buyers = top_buyers_60d if rank_mode == "近 60 日波段" else ytd_buyers
                right_sellers = top_sellers_60d if rank_mode == "近 60 日波段" else ytd_sellers
                right_lbl = "近 60 日" if rank_mode == "近 60 日波段" else "今年"

                col_tb, col_ts, col_yb, col_ys = st.columns(4)
                with col_tb:
                    st.markdown(_render_rank_table(today_buy_title, today_buyers, "#ef5350", f"{day_word}無淨買超分點", broker_tags), unsafe_allow_html=True)
                with col_ts:
                    st.markdown(_render_rank_table(today_sell_title, today_sellers, "#26a69a", f"{day_word}無淨賣超分點", broker_tags), unsafe_allow_html=True)
                with col_yb:
                    st.markdown(_render_rank_table(f"🔴 {right_lbl}追蹤池買超前 5 大", right_buyers, "#ef5350", f"{right_lbl}無淨買超分點", broker_tags), unsafe_allow_html=True)
                with col_ys:
                    st.markdown(_render_rank_table(f"🟢 {right_lbl}追蹤池賣超前 5 大", right_sellers, "#26a69a", f"{right_lbl}無淨賣超分點", broker_tags), unsafe_allow_html=True)

            # --- 贏家分點雷達（含集體動向總結） ＋ 近 10 日新崛起（含雙重共振高亮） ---
            recent_10d_rising = analysis.get("recent_10d_rising") or {}
            if winner_brokers or recent_10d_rising:
                winner_name_set = {w["name"] for w in winner_brokers}
                rising_name_set = set(recent_10d_rising.keys())
                resonance_names = [
                    k for k in recent_10d_rising.keys()
                    if (k in winner_name_set) or any("贏家" in t for t in broker_tags.get(k, []))
                ]
                resonance_set = set(resonance_names)

                if winner_brokers:
                    w_buy_cnt = sum(1 for w in winner_brokers if int(w.get("net_5d", 0) or 0) > 0)
                    w_sell_cnt = sum(1 for w in winner_brokers if int(w.get("net_5d", 0) or 0) < 0)
                    w_5d_sum = sum(int(w.get("net_5d", 0) or 0) for w in winner_brokers)
                    w_60d_sum = sum(int(w.get("net_60d", 0) or 0) for w in winner_brokers)
                    if w_buy_cnt > w_sell_cnt and w_5d_sum > 0:
                        w_mood = '<span style="color:#fca5a5; font-weight:700;">🔥 贏家偏多集結</span>'
                    elif w_sell_cnt > w_buy_cnt and w_5d_sum < 0:
                        w_mood = '<span style="color:#80cbc4; font-weight:700;">⚠️ 贏家逢高調節</span>'
                    else:
                        w_mood = '<span style="color:#cbd5e1; font-weight:600;">⚪ 贏家多空分歧</span>'
                    w_summary_html = (
                        f'<div class="smart-summary">'
                        f'  <span>集體動向（{len(winner_brokers)}家）：近 5 日 <b>{w_buy_cnt} 買 / {w_sell_cnt} 賣</b>（合計 {_span_num(w_5d_sum)}）｜ 60 日 {_span_num(w_60d_sum)}</span>'
                        f'  {w_mood}'
                        f'</div>'
                    )
                else:
                    w_summary_html = ""

                w_rows_list = []
                for w in winner_brokers:
                    is_res_w = w["name"] in rising_name_set
                    tr_cls = ' class="resonance-row"' if is_res_w else ""
                    res_tag = '<span class="res-pill-gold">⚡新崛起共振</span>' if is_res_w else ""
                    w_rows_list.append(
                        f'<tr{tr_cls}>'
                        f'  <td><b>🏆 {w["name"]}</b>{res_tag}</td>'
                        f'  <td style="text-align:right; color:#fbbf24; font-weight:700;">{w["win_rate"]:.0f}% ({w["buy_signals"]}次)</td>'
                        f'  <td style="text-align:right; color:#ef5350;">{w["avg_fwd_ret"]:+.1f}%</td>'
                        f'  <td style="text-align:right;">{_span_num(w["net_5d"], "")}</td>'
                        f'  <td style="text-align:right;">{_span_num(w["net_60d"], "")}</td>'
                        f'</tr>'
                    )
                w_rows = "".join(w_rows_list) or '<tr><td colspan="5" style="color:#94a3b8;">目前歷史樣本尚無同時滿足 20 日勝率 ≥ 60% 且均報 ≥ +3% 之獨立贏家分點</td></tr>'

                if recent_10d_rising:
                    r10_sum = sum(int(v) for v in recent_10d_rising.values())
                    if resonance_names:
                        r10_summary_html = (
                            f'<div class="smart-summary" style="border-color:rgba(245,158,11,0.5); background:rgba(245,158,11,0.08);">'
                            f'  <span style="color:#fde68a;">✨ <b>雙重共振 ({len(resonance_names)} 家)</b>：{", ".join(resonance_names[:3])} 同時為歷史贏家與近 10 日新進買盤</span>'
                            f'</div>'
                        )
                    else:
                        r10_summary_html = (
                            f'<div class="smart-summary">'
                            f'  <span>前 5 大新進買盤合計 {_span_num(r10_sum)}</span>'
                            f'  <span style="color:#94a3b8;">暫無贏家重疊</span>'
                            f'</div>'
                        )
                else:
                    r10_summary_html = ""

                r10_rows_list = []
                for i, (k, v) in enumerate(recent_10d_rising.items()):
                    is_res_r = k in resonance_set
                    tr_cls = ' class="resonance-row"' if is_res_r else ""
                    res_tag = '<span class="res-pill-gold">🏆雙重共振</span>' if is_res_r else ""
                    r10_rows_list.append(
                        f'<tr{tr_cls}>'
                        f'  <td style="width:24px; color:#94a3b8;">#{i+1}</td>'
                        f'  <td><b>{k}</b>{res_tag}</td>'
                        f'  <td style="text-align:right; color:#ef5350; font-weight:700;">{v:+,} 張</td>'
                        f'</tr>'
                    )
                r10_rows = "".join(r10_rows_list) or '<tr><td colspan="3" style="color:#94a3b8;">近 10 日無明顯波段新進買超分點</td></tr>'

                st.write("")
                st.markdown(
                    f'<div class="smart-grid">'
                    f'  <div class="smart-panel">'
                    f'    <div class="smart-title"><span>🏆 歷史高勝率「贏家分點」雷達（獨立事件 20 日回測）</span><span style="font-size:0.74rem; color:#94a3b8;">已排除隔日沖</span></div>'
                    f'    {w_summary_html}'
                    f'    <div class="tbl-scroll"><table class="rank-table"><thead><tr><th>分點名稱</th><th style="text-align:right;">20日勝率</th><th style="text-align:right;">均報酬</th><th style="text-align:right;">近5日(張)</th><th style="text-align:right;">近60日(張)</th></tr></thead><tbody>{w_rows}</tbody></table></div>'
                    f'  </div>'
                    f'  <div class="smart-panel">'
                    f'    <div class="smart-title"><span>🚀 近 10 日新崛起波段分點（換手接棒追蹤）</span><span style="font-size:0.74rem; color:#94a3b8;">已排除隔日沖</span></div>'
                    f'    {r10_summary_html}'
                    f'    <div class="tbl-scroll"><table class="rank-table"><thead><tr><th colspan="3">近 10 日淨買超前 5 大波段分點</th></tr></thead><tbody>{r10_rows}</tbody></table></div>'
                    f'  </div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------------------------
    # 分頁二：四大輔助籌碼儀表板、全市場集中度與 5 大狀態判讀矩陣
    # ---------------------------------------------------------------------
    with tab_structure:
        st.markdown(
            _render_aux_dashboard(
                analysis.get("breadth_info"),
                analysis.get("margin_info"),
                analysis.get("sbl_info"),
                analysis.get("tdcc_info"),
                day_word=day_word,
            ),
            unsafe_allow_html=True,
        )

        conc_tip = (
            "計算公式：（該區間全市場前 15 大買超分點總張數 － 前 15 大賣超分點總張數）÷ 區間總成交量 × 100%。"
            "採區間歸戶重排口徑，並自動保存每日官方快照計算過去 60 個交易日的滾動 Z-Score 標準分數。"
        )
        st.markdown(
            f'<div class="conc-panel">'
            f'  <div class="conc-header"><div class="conc-title">📊 全市場前 15 大籌碼集中度<span class="tip-wrap tip-right">ⓘ<span class="tip-box">{conc_tip}</span></span><span class="conc-sub-tag">短中線全市場視角（基準日：{valid_anchor_date}）</span></div></div>'
            f'  <div class="conc-grid">{_format_conc_card("近 5 日集中度", concentrations.get("d5", {}))}{_format_conc_card("近 10 日集中度", concentrations.get("d10", {}))}{_format_conc_card("近 20 日集中度", concentrations.get("d20", {}))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        matched_id = scenario.get("id", 0) if is_chip_complete else 0
        with st.expander("📖 籌碼結構 5 大狀態判讀矩陣（100% 籌碼｜趨勢 60% ＋ 動能 40%）", expanded=True):
            m_rows = []
            for item in SCENARIO_MATRIX:
                is_match = (item["id"] == matched_id)
                row_cls, badge = "", ""
                if is_match:
                    row_cls = "matrix-active-bull" if item["type"] == "bull" else ("matrix-active-bear" if item["type"] == "bear" else "matrix-active-neutral")
                    badge = '<br><span style="display:inline-block; margin-top:4px; padding:1px 6px; border-radius:4px; background:#f59e0b; color:#0f172a; font-weight:700; font-size:0.75rem;">👈 目前符合</span>'
                sb_txt = item.get("score_band", "")
                if sb_txt:
                    if item["type"] == "bull":
                        sb_style = "background:rgba(239,83,80,0.16); color:#fca5a5; border:1px solid rgba(239,83,80,0.38);"
                    elif item["type"] == "bear":
                        sb_style = "background:rgba(38,166,154,0.16); color:#80cbc4; border:1px solid rgba(38,166,154,0.38);"
                    else:
                        sb_style = "background:rgba(148,163,184,0.14); color:#cbd5e1; border:1px solid rgba(148,163,184,0.32);"
                    score_band_html = f'<br><span style="display:inline-block; margin-top:4px; padding:1px 6px; border-radius:4px; font-size:0.73rem; font-weight:600; line-height:1.35; {sb_style}">{sb_txt}</span>'
                else:
                    score_band_html = ""
                rule_html = item.get("rule_cond") or "；".join(
                    x for x in (item.get("main_cond", ""), item.get("conc_cond", ""), item.get("aux_cond", "")) if x
                )
                m_rows.append(
                    f'<tr class="{row_cls}">'
                    f'  <td style="width:24%; font-weight:700;">{item["name"]}{score_band_html}{badge}</td>'
                    f'  <td style="width:42%;" data-label="📌 系統實際判定條件">{rule_html}</td>'
                    f'  <td style="width:34%;" data-label="🧭 籌碼解讀與觀察重點">{item.get("action", "")}</td>'
                    f'</tr>'
                )
            st.markdown(f'<div class="tbl-scroll"><table class="matrix-table"><thead><tr><th>籌碼結構狀態（對應分數帶）</th><th>系統實際判定條件（含優先順序）</th><th>籌碼解讀與觀察重點</th></tr></thead><tbody>{"".join(m_rows)}</tbody></table></div>', unsafe_allow_html=True)

    # ---------------------------------------------------------------------
    # 分頁三：100% 籌碼波段進出模擬回測與逐筆進出明細
    # ---------------------------------------------------------------------
    with tab_backtest:
        if has_health_series:
            st.markdown(f"#### 🧪 {stock_title} 籌碼波段進出模擬回測（次日開盤進出）")

            p_col1, p_col2, p_col3, p_col4, p_col5, p_col6, p_col7, p_col8, p_col9 = st.columns(9)
            with p_col1:
                bt_long_in = st.number_input("做多進場 (≥)", min_value=45, max_value=85, value=bull_min, step=5, key="bt_long_entry_std")
            with p_col2:
                bt_long_breadth = st.number_input("做多廣度 (≥%)", min_value=0.0, max_value=80.0, value=long_min_breadth_default, step=5.0, format="%.0f", help="做多進場須同時滿足近 5 日波段分點買家佔比達此門檻（預設 50%，濾除少數硬撐假突破；0=不限）", key="bt_long_min_breadth")
            with p_col3:
                bt_long_out = st.number_input("做多出場 (<)", min_value=25, max_value=70, value=long_exit_default, step=5, key="bt_long_exit_std")
            with p_col4:
                bt_in_confirm = st.number_input("進場確認 (日)", min_value=1, max_value=5, value=in_confirm_default, step=1, help="連續 N 個交易日達進場門檻才於次日開盤進場（預設 1 日，即時不遲鈍）", key="bt_in_confirm_days")
            with p_col5:
                bt_out_confirm = st.number_input("出場確認 (日)", min_value=1, max_value=5, value=out_confirm_default, step=1, help="連續 N 個交易日跌破出場門檻才於次日開盤平倉（預設 2 日，防止波段中途單日震盪洗下車）", key="bt_out_confirm_days")
            with p_col6:
                round_trip_cost = st.number_input("交易成本 (%)", min_value=0.0, max_value=2.0, value=0.50, step=0.10, format="%.2f", help="單筆進出合計扣除之手續費與證交稅摩擦成本（預設 0.50%）", key="bt_cost_pct")
            with p_col7:
                bt_short_in = st.number_input("對照放空 (≤)", min_value=15, max_value=50, value=short_entry_default, step=5, help="僅供多空雙向與純放空對照組使用", key="bt_short_entry_std")
            with p_col8:
                bt_short_out = st.number_input("對照回補 (>)", min_value=30, max_value=75, value=short_exit_default, step=5, help="僅供多空雙向與純放空對照組使用", key="bt_short_exit_std")
            with p_col9:
                bt_short_sl = st.number_input("對照空損 (%)", min_value=0.0, max_value=30.0, value=0.0, step=2.0, format="%.0f", help="放空對照組未實現虧損上限（0=關閉）", key="bt_short_sl_pct")

            bt_strong_exempt = st.checkbox(
                "🔥 啟用強多豁免（總分 ≥75 且 20 日波段控盤 ≥5% 時，做多廣度門檻放寬至 ≥40%，避免漏接高度集中飆股）",
                value=True,
                key="bt_strong_exempt",
            )

            if (
                sim_res is None
                or (
                    int(bt_long_in),
                    float(bt_long_breadth),
                    int(bt_long_out),
                    int(bt_short_in),
                    int(bt_short_out),
                    float(round_trip_cost),
                    int(bt_in_confirm),
                    int(bt_out_confirm),
                    bool(bt_strong_exempt),
                    float(bt_short_sl),
                )
                != (
                    active_bull_in,
                    active_long_breadth,
                    raw_bull_out,
                    active_bear_in,
                    raw_bear_out,
                    active_cost_pct,
                    active_in_confirm,
                    active_out_confirm,
                    active_strong_exempt,
                    active_short_sl,
                )
            ):
                sim_res = simulate_swing_backtest(
                    df_price_full=df_price_full,
                    df_health=df_health,
                    long_entry=int(bt_long_in),
                    long_exit=int(bt_long_out),
                    short_entry=int(bt_short_in),
                    short_exit=int(bt_short_out),
                    round_trip_cost_pct=float(round_trip_cost),
                    in_confirm_days=int(bt_in_confirm),
                    out_confirm_days=int(bt_out_confirm),
                    short_trend_max=-10,
                    short_stop_loss_pct=float(bt_short_sl),
                    long_min_breadth=float(bt_long_breadth),
                    enable_strong_exempt=bool(bt_strong_exempt),
                )

            for warn_msg in (sim_res.get("param_warnings") or []):
                st.warning(f"⚠️ 門檻設定提醒：{warn_msg}")

            if sim_res.get("valid"):
                strats = sim_res["strategies"]
                with st.expander("📋 查看籌碼逐筆波段進出明細（含進出場日、次日開盤價、觸發分數與出場原因）", expanded=True):
                    strat_options = sim_res["strategy_order"]
                    sel_strat_key = st.radio(
                        "選擇檢視策略明細",
                        options=strat_options,
                        format_func=lambda k: f"{strats[k]['label']}（{strats[k]['trade_count']} 筆）",
                        index=0,
                        horizontal=True,
                        label_visibility="collapsed",
                        key=f"trade_log_sel_{target_stock}",
                    )
                    st.markdown(_render_trade_list_html(strats[sel_strat_key]["trades"]), unsafe_allow_html=True)

            with st.expander("📊 查看籌碼波段績效總表與門檻敏感度對照", expanded=True):
                st.markdown(_render_swing_summary_html(sim_res), unsafe_allow_html=True)
        else:
            st.info("目前有效評分交易日樣本不足（需滿 20 日暖身期），尚無法進行籌碼波段模擬回測。")

    # ---------------------------------------------------------------------
    # 分頁四：歷史每日分數拆解、子因子有效性診斷與分數區間統計
    # ---------------------------------------------------------------------
    with tab_diag:
        has_breakdown_cols = has_health_series and ("trend_wave" in df_health.columns)
        if not has_health_series:
            st.info("目前有效評分交易日樣本不足（需滿 20 日暖身期），尚無法進行歷史分數拆解與因子診斷。")
        elif not has_breakdown_cols:
            st.warning("偵測到舊版快取尚未包含子因子拆解欄位，請點右上角 `⋮` → `Clear cache`（或右下角 `Manage app` → `Reboot app`）重新載入。")
        else:
            st.markdown(f"#### 📋 {stock_title} 歷史分數拆解與因子有效性診斷")
            st.markdown(
                '<div style="background-color:#161b26; border:1px solid #2d364a; border-left:3px solid #38bdf8; border-radius:8px; padding:10px 14px; margin-bottom:12px; font-size:0.81rem; color:#cbd5e1; line-height:1.65;">'
                '  <div style="color:#f8fafc; font-weight:700; margin-bottom:3px;">📐 100% 籌碼健康分數公式（0～100 分｜趨勢 60% ＋ 動能 40%｜不含技術面）</div>'
                '  <div>• <b>總分架構：</b>以 <b>50 分</b>為多空中性基準，累計加減（最高 ±50 分）：<b>基準 50 ＋ 中線趨勢 (±30) ＋ 短線動能 (±20) ＋ 隔日沖濾網 (0～-10)</b></div>'
                '  <div>• <b>一、中線趨勢面 (±30 分，佔 60%｜平滑線性計分)：</b>全體波段分點合力 20/60 日控盤與庫存均線偏離 (±16) ＋ 全市場 10/20 日中線集中度 (±10) ＋ TDCC 集保大戶週變化 (±4｜逾 14 天不計分)</div>'
                '  <div>• <b>二、短線動能面 (±20 分，佔 40%)：</b>5 日集中度 (±2) ＋ 主力分點廣度比含外資共識 (±4) ＋ 融資四象限 (±7) ＋ 情境借券賣出 (±7；空頭背景回補不加分)</div>'
                '  <div>• <b>三、當日隔日沖灌水濾網（僅中線趨勢 ≤ 0 時扣分）：</b>0 ～ -10 分（中線偏多時僅亮黃色警示不扣分）</div>'
                '  <div style="color:#94a3b8; font-size:0.75rem; margin-top:4px;">※ 歷史已完整結算交易日之分數會自動鎖定於資料庫中，不隨日後新分點入池回改；投信已涵蓋於本土分點與集中度中，改於分頁一獨立追蹤。</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            df_diag = _build_factor_diag_df(df_price_full, df_health, sim_res)

            with st.expander("🎯 籌碼分數區間報酬分布（驗證多空分數帶與 65 / 40 / 25 / 45 門檻切點）", expanded=True):
                st.markdown(_render_score_bucket_table_html(df_diag), unsafe_allow_html=True)

            with st.expander("📊 子因子有效性診斷（各因子分數 vs 未來 5 / 20 日報酬｜自動抓藥）", expanded=True):
                st.markdown(_render_factor_ic_table_html(df_diag), unsafe_allow_html=True)

            with st.expander("🧾 歷史每日分數拆解明細（滑鼠移至任意列可看當日原始控盤、廣度與集中度）", expanded=True):
                f_col1, f_col2, f_col3 = st.columns([2.5, 1.35, 1.15], vertical_alignment="center")
                with f_col1:
                    diag_filter = st.selectbox(
                        "快速篩選條件",
                        options=[
                            "全部交易日",
                            "僅看回測訊號日（觸發／執行）",
                            "分數單日跳動 ≥ 10 分",
                            f"高分多方區 (≥ {bull_min} 分)",
                            f"低分空方區 (≤ {bear_max} 分)",
                        ],
                        index=0,
                        key=f"diag_filter_{target_stock}",
                        label_visibility="collapsed",
                    )
                with f_col2:
                    diag_order = st.radio(
                        "排序方式",
                        options=["最新在前", "最舊在前"],
                        index=0,
                        horizontal=True,
                        key=f"diag_order_{target_stock}",
                        label_visibility="collapsed",
                    )

                df_view = df_diag.copy()
                if diag_filter == "僅看回測訊號日（觸發／執行）":
                    df_view = df_view[df_view["signal_tag"].astype(str) != ""]
                elif diag_filter == "分數單日跳動 ≥ 10 分":
                    df_view = df_view[pd.to_numeric(df_view["score_chg"], errors="coerce").abs() >= 10.0]
                elif diag_filter.startswith("高分多方區"):
                    df_view = df_view[pd.to_numeric(df_view["health_score"], errors="coerce") >= bull_min]
                elif diag_filter.startswith("低分空方區"):
                    df_view = df_view[pd.to_numeric(df_view["health_score"], errors="coerce") <= bear_max]

                if diag_order == "最新在前":
                    df_view = df_view.iloc[::-1].reset_index(drop=True)

                export_col_map = {
                    "date": "日期",
                    "close": "收盤價",
                    "pct_1d": "日漲跌%",
                    "fwd_5d": "後5日報酬%",
                    "fwd_10d": "後10日報酬%",
                    "fwd_20d": "後20日報酬%",
                    "health_score": "籌碼總分",
                    "score_chg": "分數日變動",
                    "trend_score": "中線趨勢(±30)",
                    "trend_wave": "波段合力(±16)",
                    "trend_conc": "10/20日集中(±10)",
                    "trend_tdcc": "集保大戶(±4)",
                    "momentum_score": "短線動能(±20)",
                    "mom_conc_breadth": "5日集中與廣度(±6)",
                    "mom_credit_sbl": "融資與借券(±14)",
                    "day_trade": "隔日沖濾網",
                    "wave_20d_ctrl": "波段20日控盤%",
                    "breadth_5d": "5日主力廣度%",
                    "conc_5d": "5日集中度%",
                    "conc_20d": "20日集中度%",
                    "sub_type": "籌碼狀態",
                    "signal_tag": "回測訊號",
                }
                avail_exp_cols = [c for c in export_col_map.keys() if c in df_view.columns]
                df_export = df_view[avail_exp_cols].rename(columns=export_col_map).copy()
                for num_c in ("日漲跌%", "後5日報酬%", "後10日報酬%", "後20日報酬%"):
                    if num_c in df_export.columns:
                        df_export[num_c] = pd.to_numeric(df_export[num_c], errors="coerce").round(2)
                csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")

                with f_col3:
                    st.download_button(
                        label=f"📥 匯出 CSV ({len(df_view)}筆)",
                        data=csv_bytes,
                        file_name=f"{target_stock}_score_breakdown.csv",
                        mime="text/csv",
                        key=f"dl_diag_csv_{target_stock}",
                        width="stretch",
                    )

                st.markdown(_render_daily_breakdown_table_html(df_view), unsafe_allow_html=True)

    # --- 觸發右上角 AI 助理與市場 Top 10 彈窗（歷史回放模式同步截斷至基準日，避免偷看未來） ---
    cur_ai_ctx_sig = (target_stock, valid_anchor_date)
    if st.session_state.get("_ai_dialog_ctx_sig") != cur_ai_ctx_sig:
        st.session_state["_ai_dialog_ctx_sig"] = cur_ai_ctx_sig
        st.session_state["ai_dialog_open"] = False
        st.session_state["top10_dialog_open"] = False

    if open_ai_modal:
        st.session_state["top10_dialog_open"] = False
        if _DIALOG_HAS_ON_DISMISS:
            st.session_state["ai_dialog_open"] = True
        ai_sim_res = sim_res if (valid_anchor_date == latest_trade_date) else sim_res_hero
        show_ai_chip_dialog(
            target_stock=target_stock,
            stock_title=stock_title,
            valid_anchor_date=valid_anchor_date,
            period_label=period_label,
            display_close=display_close,
            pct_change=pct_change,
            analysis=analysis,
            meta_saved=meta_saved,
            df_price_snap=df_price_snap,
            df_chips_snap=df_chips_snap,
            df_aux_snap=df_aux_snap,
            df_health=df_h_snap,
            sim_res=ai_sim_res,
            saved_list=saved_list,
        )
    elif open_top10_modal or (_DIALOG_HAS_ON_DISMISS and st.session_state.get("top10_dialog_open")):
        st.session_state["ai_dialog_open"] = False
        if _DIALOG_HAS_ON_DISMISS:
            st.session_state["top10_dialog_open"] = True
        show_market_top10_dialog(saved_list)
    elif _DIALOG_HAS_ON_DISMISS and st.session_state.get("ai_dialog_open"):
        ai_sim_res = sim_res if (valid_anchor_date == latest_trade_date) else sim_res_hero
        show_ai_chip_dialog(
            target_stock=target_stock,
            stock_title=stock_title,
            valid_anchor_date=valid_anchor_date,
            period_label=period_label,
            display_close=display_close,
            pct_change=pct_change,
            analysis=analysis,
            meta_saved=meta_saved,
            df_price_snap=df_price_snap,
            df_chips_snap=df_chips_snap,
            df_aux_snap=df_aux_snap,
            df_health=df_h_snap,
            sim_res=ai_sim_res,
            saved_list=saved_list,
        )
else:
    col_empty_msg, col_empty_top10 = st.columns([4.2, 1.3], vertical_alignment="center")
    with col_empty_msg:
        st.info("👈 請在左側輸入上市或上櫃股票代號（例如 `6488`、`2330`）新增建檔，或直接開啟右側「🏆 市場Top10」挑股加入。")
    with col_empty_top10:
        open_top10_modal = st.button("🏆 市場Top10", key="btn_open_top10_modal", width="stretch", type="secondary")
    if open_top10_modal or (_DIALOG_HAS_ON_DISMISS and st.session_state.get("top10_dialog_open")):
        if _DIALOG_HAS_ON_DISMISS:
            st.session_state["top10_dialog_open"] = True
        show_market_top10_dialog(saved_list)
