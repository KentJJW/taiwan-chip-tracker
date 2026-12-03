import os
import re
import json
import time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

from data_engine import (
    DB_DIR,
    DJ_MIRRORS,
    _get_thread_session,
    _fetch_dj_html,
    _get_tw_now,
    _to_clean_float,
    _parse_dj_date,
    check_chip_completeness,
    fetch_price_history,
    fetch_top_brokers,
    fetch_broker_daily_history,
    fetch_rolling_concentrations,
    _fetch_margin_moneydj_fallback,
    _fetch_official_sbl_day_map,
    _get_tdcc_market_map,
    _fetch_tdcc_from_qry_stock,
    analyze_main_force,
    load_stock_order,
    sync_files_to_github_batch,
)

TOP10_FILE = os.path.join(DB_DIR, "market_top10.json")
VALID_STOCK_RE = re.compile(r"^[1-9]\d{3}$")


def load_market_top10() -> dict:
    """讀取本地已儲存的全市場 Top 10 掃描結果"""
    if not os.path.exists(TOP10_FILE):
        return {}
    try:
        with open(TOP10_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _parse_roc_compact_date(raw: str) -> str:
    """解析 7 碼民國日期（例如 1151203）或 8 碼西元日期（20261203）為 YYYY-MM-DD"""
    s = re.sub(r"\D", "", str(raw or "").strip())
    if len(s) == 8:
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    if len(s) == 7:
        return f"{int(s[:3]) + 1911:04d}-{s[3:5]}-{s[5:7]}"
    return _parse_dj_date(raw)


def _calc_pct_change(close_v: float, raw_chg: str) -> float:
    s = str(raw_chg or "").strip()
    if not s or s.upper().startswith("X") or s in ("--", "-", "除權", "除息"):
        return 0.0
    chg = _to_clean_float(s)
    if chg is None:
        return 0.0
    prev_c = close_v - chg
    if prev_c <= 0:
        return 0.0
    return round(chg / prev_c * 100.0, 2)


# =====================================================================
# 第一關：全市場整批資料抓取（TWSE / TPEx 官方盤後表 ＋ MoneyDJ 5日主力）
# =====================================================================
def _fetch_twse_daily_all(session) -> tuple[str, dict[str, dict]]:
    url = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY_ALL?response=json"
    market_date = ""
    out: dict[str, dict] = {}
    try:
        resp = session.get(url, timeout=15, verify=False)
        if resp.status_code != 200:
            return "", {}
        payload = resp.json()
        if payload.get("stat") != "OK" or not payload.get("data"):
            return "", {}
        market_date = _parse_roc_compact_date(payload.get("date", ""))
        for row in payload["data"]:
            if len(row) < 9:
                continue
            code = str(row[0]).strip()
            if not VALID_STOCK_RE.match(code):
                continue
            cl = _to_clean_float(row[7])
            if cl is None or cl <= 0:
                continue
            op = _to_clean_float(row[4]) or cl
            hi = _to_clean_float(row[5]) or cl
            lo = _to_clean_float(row[6]) or cl
            vol_sh = _to_clean_float(row[2]) or 0.0
            val_ntd = _to_clean_float(row[3]) or 0.0
            vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
            if not (lo * 0.99 <= vwap <= hi * 1.01):
                vwap = round((op + hi + lo + cl) / 4.0, 2)
            out[code] = {
                "code": code,
                "name": str(row[1]).strip(),
                "market": ".TW",
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": round(vol_sh / 1000.0),
                "turnover": val_ntd,
                "vwap": vwap,
                "pct_chg": _calc_pct_change(cl, row[8]),
            }
    except Exception:
        pass
    return market_date, out


def _fetch_tpex_daily_all(session) -> tuple[str, dict[str, dict]]:
    market_date = ""
    out: dict[str, dict] = {}

    # 1. 優先使用櫃買中心 OpenAPI（自動回傳最新交易日）
    try:
        url = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
        resp = session.get(url, timeout=15, verify=False)
        if resp.status_code == 200:
            rows = resp.json()
            if isinstance(rows, list) and rows:
                for item in rows:
                    code = str(item.get("SecuritiesCompanyCode", "")).strip()
                    if not VALID_STOCK_RE.match(code):
                        continue
                    cl = _to_clean_float(item.get("Close"))
                    if cl is None or cl <= 0:
                        continue
                    if not market_date and item.get("Date"):
                        market_date = _parse_roc_compact_date(item.get("Date"))
                    op = _to_clean_float(item.get("Open")) or cl
                    hi = _to_clean_float(item.get("High")) or cl
                    lo = _to_clean_float(item.get("Low")) or cl
                    vol_sh = _to_clean_float(item.get("TradingShares")) or 0.0
                    val_ntd = _to_clean_float(item.get("TransactionAmount")) or 0.0
                    vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
                    if not (lo * 0.99 <= vwap <= hi * 1.01):
                        vwap = round((op + hi + lo + cl) / 4.0, 2)
                    out[code] = {
                        "code": code,
                        "name": str(item.get("CompanyName", "")).strip(),
                        "market": ".TWO",
                        "open": op,
                        "high": hi,
                        "low": lo,
                        "close": cl,
                        "volume": round(vol_sh / 1000.0),
                        "turnover": val_ntd,
                        "vwap": vwap,
                        "pct_chg": _calc_pct_change(cl, item.get("Change", "")),
                    }
    except Exception:
        pass

    if out:
        return market_date, out

    # 2. 備援：新版櫃買每日收盤行情 JSON
    now_tw = _get_tw_now()
    for d_back in range(0, 6):
        dt_obj = now_tw - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        y_slash = dt_obj.strftime("%Y/%m/%d")
        ad_dt = dt_obj.strftime("%Y-%m-%d")
        try:
            url = f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={y_slash}&id=&response=json"
            resp = session.get(url, timeout=12, verify=False)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            tables = payload.get("tables") or []
            rows = tables[0].get("data") if (tables and isinstance(tables[0], dict)) else []
            if not rows:
                continue
            for row in rows:
                if len(row) < 9:
                    continue
                code = str(row[0]).strip()
                if not VALID_STOCK_RE.match(code):
                    continue
                cl = _to_clean_float(row[2])
                if cl is None or cl <= 0:
                    continue
                op = _to_clean_float(row[4]) or cl
                hi = _to_clean_float(row[5]) or cl
                lo = _to_clean_float(row[6]) or cl
                vol_sh = _to_clean_float(row[7]) or 0.0
                val_ntd = _to_clean_float(row[8]) or 0.0
                vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
                if not (lo * 0.99 <= vwap <= hi * 1.01):
                    vwap = round((op + hi + lo + cl) / 4.0, 2)
                out[code] = {
                    "code": code,
                    "name": str(row[1]).strip(),
                    "market": ".TWO",
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "volume": round(vol_sh / 1000.0),
                    "turnover": val_ntd,
                    "vwap": vwap,
                    "pct_chg": _calc_pct_change(cl, row[3]),
                }
            if out:
                return ad_dt, out
        except Exception:
            continue

    return market_date, out


def _fetch_twse_insti_net(session, start_date: str) -> dict[str, float]:
    """抓取上市三大法人買賣超股數（若當日未公布自動往前回溯至多 5 天）"""
    base_dt = datetime.strptime(start_date, "%Y-%m-%d")
    for d_back in range(0, 6):
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        ymd = dt_obj.strftime("%Y%m%d")
        url = f"https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json"
        try:
            resp = session.get(url, timeout=12, verify=False)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if payload.get("stat") != "OK" or not payload.get("data"):
                continue
            fields = [str(f).replace(" ", "") for f in (payload.get("fields") or [])]
            idx_net = next((i for i, f in enumerate(fields) if "三大法人買賣超" in f), -1)
            res: dict[str, float] = {}
            for row in payload["data"]:
                if len(row) < 5:
                    continue
                code = str(row[0]).strip()
                if not VALID_STOCK_RE.match(code):
                    continue
                net_sh = _to_clean_float(row[idx_net])
                if net_sh is not None:
                    res[code] = net_sh
            if res:
                return res
        except Exception:
            continue
    return {}


def _fetch_tpex_insti_net(session, start_date: str) -> dict[str, float]:
    """抓取上櫃三大法人買賣超股數（新版 API 優先、舊版備援）"""
    base_dt = datetime.strptime(start_date, "%Y-%m-%d")
    for d_back in range(0, 6):
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        y_slash = dt_obj.strftime("%Y/%m/%d")
        try:
            url = f"https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade?type=Daily&sect=EW&date={y_slash}&id=&response=json"
            resp = session.get(url, timeout=12, verify=False)
            if resp.status_code == 200:
                payload = resp.json()
                tables = payload.get("tables") or []
                if tables and isinstance(tables[0], dict) and tables[0].get("data"):
                    fields = [str(f).replace(" ", "") for f in (tables[0].get("fields") or [])]
                    idx_net = next((i for i, f in enumerate(fields) if "三大法人買賣超" in f), -1)
                    res: dict[str, float] = {}
                    for row in tables[0]["data"]:
                        if len(row) < 5:
                            continue
                        code = str(row[0]).strip()
                        if not VALID_STOCK_RE.match(code):
                            continue
                        net_sh = _to_clean_float(row[idx_net])
                        if net_sh is not None:
                            res[code] = net_sh
                    if res:
                        return res
        except Exception:
            pass

        roc_d = f"{dt_obj.year - 1911:03d}/{dt_obj.month:02d}/{dt_obj.day:02d}"
        try:
            old_url = f"https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php?l=zh-tw&o=json&se=EW&t=D&d={roc_d}"
            resp = session.get(old_url, timeout=10, verify=False)
            if resp.status_code == 200:
                rows = resp.json().get("aaData") or []
                res = {}
                for row in rows:
                    if len(row) < 10:
                        continue
                    code = str(row[0]).strip()
                    if not VALID_STOCK_RE.match(code):
                        continue
                    net_sh = _to_clean_float(row[-1])
                    if net_sh is not None:
                        res[code] = net_sh
                if res:
                    return res
        except Exception:
            continue
    return {}


def _fetch_moneydj_5d_main_buy(session, market_code: str = "0", limit: int = 25, mirror: str = None) -> list[str]:
    """
    抓取 MoneyDJ 主力 5 日買超排行（market_code: '0'=上市, '1'=上櫃）
    自動濾除非 4 碼普通股（剔除所有 0 開頭 ETF、債券與權證）
    """
    paths = [
        f"/z/zg/zg_F_{market_code}_5.djhtm",
        f"/z/zg/zgk_F_{market_code}_5.djhtm",
    ]
    for path in paths:
        is_side_by_side = "zgk_" in path.lower()
        html_txt, _, _ = _fetch_dj_html(session, path, preferred_mirror=mirror, timeout=8)
        if not html_txt:
            continue
        soup = BeautifulSoup(html_txt, "html.parser")
        codes: list[str] = []
        seen: set[str] = set()
        for tr in soup.find_all("tr"):
            tds = tr.find_all("td", recursive=False)
            if len(tds) < 3:
                continue
            search_cells = tds[:4] if is_side_by_side else tds[:3]
            row_html = "".join(str(c) for c in search_cells)
            m_js = re.search(r"GenLink2stk\(['\"]AS([1-9]\d{3})['\"]", row_html)
            code = m_js.group(1) if m_js else ""
            if not code:
                row_txt = " ".join(c.get_text(" ", strip=True) for c in search_cells)
                m_txt = re.search(r"\b([1-9]\d{3})\b", row_txt)
                if m_txt:
                    code = m_txt.group(1)
            if code and VALID_STOCK_RE.match(code) and code not in seen:
                seen.add(code)
                codes.append(code)
                if len(codes) >= limit:
                    break
        if codes:
            return codes
    return []


def run_stage1_funnel(session, max_candidates: int = 55) -> tuple[str, dict[str, dict], list[dict], dict]:
    """
    第一關三路漏斗：
    - 通道 A：MoneyDJ 主力 5 日買超（上市前 25 ＋ 上櫃前 15）
    - 通道 B：官方全市場法人買超金額（上市前 25 ＋ 上櫃前 15）
    - 通道 C：官方當日收紅成交值排行（上市前 15 ＋ 上櫃前 10）
    """
    twse_dt, twse_map = _fetch_twse_daily_all(session)
    tpex_dt, tpex_map = _fetch_tpex_daily_all(session)
    market_date = max([d for d in (twse_dt, tpex_dt) if d], default=_get_tw_now().strftime("%Y-%m-%d"))

    market_map = {}
    market_map.update(twse_map)
    market_map.update(tpex_map)

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_twse_insti = ex.submit(_fetch_twse_insti_net, session, market_date)
        f_tpex_insti = ex.submit(_fetch_tpex_insti_net, session, market_date)
        f_dj_twse = ex.submit(_fetch_moneydj_5d_main_buy, session, "0", 25, DJ_MIRRORS[0])
        f_dj_tpex = ex.submit(_fetch_moneydj_5d_main_buy, session, "1", 15, DJ_MIRRORS[1])
        twse_insti = f_twse_insti.result()
        tpex_insti = f_tpex_insti.result()
        ch_a_twse = f_dj_twse.result()
        ch_a_tpex = f_dj_tpex.result()

    ch_a_list = ch_a_twse + ch_a_tpex

    # 通道 B：法人買超金額（買超股數 × 收盤價）
    twse_b_ranked = sorted(
        [(c, twse_insti[c] * twse_map[c]["close"]) for c in twse_insti if c in twse_map and twse_insti[c] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    tpex_b_ranked = sorted(
        [(c, tpex_insti[c] * tpex_map[c]["close"]) for c in tpex_insti if c in tpex_map and tpex_insti[c] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    ch_b_list = [c for c, _ in twse_b_ranked[:25]] + [c for c, _ in tpex_b_ranked[:15]]

    # 通道 C：當日收紅且高成交金額
    twse_c_ranked = sorted(
        [(c, info["turnover"]) for c, info in twse_map.items() if info["pct_chg"] > 0 and info["turnover"] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    tpex_c_ranked = sorted(
        [(c, info["turnover"]) for c, info in tpex_map.items() if info["pct_chg"] > 0 and info["turnover"] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    ch_c_list = [c for c, _ in twse_c_ranked[:15]] + [c for c, _ in tpex_c_ranked[:10]]

    cand_sources: dict[str, list[str]] = {}
    cand_best_rank: dict[str, int] = {}

    def _register(codes: list[str], tag: str):
        for r_idx, c in enumerate(codes):
            if c not in market_map:
                continue
            cand_sources.setdefault(c, [])
            if tag not in cand_sources[c]:
                cand_sources[c].append(tag)
            cand_best_rank[c] = min(cand_best_rank.get(c, 999), r_idx)

    _register(ch_a_list, "主力5日")
    _register(ch_b_list, "法人金額")
    _register(ch_c_list, "收紅量值")

    # 硬過濾：流動性（≥500張 或 ≥5000萬）＋ 剔除重挫或長黑出貨
    filtered: list[dict] = []
    for code, tags in cand_sources.items():
        info = market_map[code]
        liq_ok = (info["volume"] >= 500) or (info["turnover"] >= 50_000_000)
        if not liq_ok:
            continue
        if info["pct_chg"] <= -3.0:
            continue
        body_pct = ((info["close"] - info["open"]) / info["open"] * 100.0) if info["open"] > 0 else 0.0
        if body_pct <= -4.0 and info["pct_chg"] < 0:
            continue
        filtered.append({
            "code": code,
            "name": info["name"],
            "market": info["market"],
            "sources": tags,
            "channel_hits": len(tags),
            "best_rank": cand_best_rank.get(code, 999),
        })

    # 多通道共振優先，再依原榜名次排序並截斷至上限
    filtered.sort(key=lambda x: (-x["channel_hits"], x["best_rank"]))
    selected = filtered[:max_candidates]

    channel_stats = {
        "ch_a": len(ch_a_list),
        "ch_b": len(ch_b_list),
        "ch_c": len(ch_c_list),
        "after_filter": len(filtered),
        "selected": len(selected),
    }
    return market_date, market_map, selected, channel_stats


# =====================================================================
# 第二關：批次股價 / 官方借券共抓 ＋ 原版 100 分引擎精算
# =====================================================================
def _fetch_batch_yf_prices(
    candidates: list[dict],
    start_date: str,
    end_date: str,
    market_map: dict[str, dict],
    market_date: str,
) -> dict[str, pd.DataFrame]:
    """單次批次抓取所有候選股近 4 個月 OHLCV，若 Yahoo 尚未更新最新日則用官方盤後價補齊"""
    if not candidates:
        return {}

    ticker_to_code = {f"{c['code']}{c['market']}": c["code"] for c in candidates}
    tickers = list(ticker_to_code.keys())
    end_dt = (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    price_dfs: dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            tickers=tickers,
            start=start_date,
            end=end_dt,
            group_by="ticker",
            progress=False,
            auto_adjust=False,
            threads=True,
        )
        if raw is not None and not raw.empty:
            single_mode = len(tickers) == 1
            for tk, code in ticker_to_code.items():
                try:
                    sub = raw.copy() if single_mode else raw[tk].copy()
                    if isinstance(sub.columns, pd.MultiIndex):
                        sub.columns = sub.columns.get_level_values(0)
                    sub = sub.dropna(subset=["Close"]).reset_index()
                    if sub.empty:
                        continue
                    dt_col = "Date" if "Date" in sub.columns else sub.columns[0]
                    adj_col = "Adj Close" if "Adj Close" in sub.columns else "Close"
                    df_p = pd.DataFrame({
                        "date": pd.to_datetime(sub[dt_col]).dt.strftime("%Y-%m-%d"),
                        "open": pd.to_numeric(sub["Open"], errors="coerce"),
                        "high": pd.to_numeric(sub["High"], errors="coerce"),
                        "low": pd.to_numeric(sub["Low"], errors="coerce"),
                        "close": pd.to_numeric(sub["Close"], errors="coerce"),
                        "volume": (pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0) / 1000.0).round(0),
                    })
                    adj_c = pd.to_numeric(sub[adj_col], errors="coerce")
                    df_p["adj_factor"] = (adj_c / df_p["close"].replace(0, np.nan)).round(6).fillna(1.0)
                    df_p["vwap"] = ((df_p["open"] + df_p["high"] + df_p["low"] + df_p["close"]) / 4.0).round(2)
                    df_p = df_p.dropna(subset=["close"]).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                    if not df_p.empty:
                        price_dfs[code] = df_p
                except Exception:
                    continue
    except Exception:
        pass

    # 用第一關官方最新盤後價補齊／校正最新交易日（防 Yahoo Finance 延遲）
    for c in candidates:
        code = c["code"]
        info = market_map.get(code)
        if not info or not market_date:
            continue
        df_p = price_dfs.get(code)
        if df_p is None or df_p.empty:
            continue
        # 剔除可能多出來的未收盤未來列
        df_p = df_p[df_p["date"] <= market_date].reset_index(drop=True)
        off_row = {
            "date": market_date,
            "open": info["open"],
            "high": info["high"],
            "low": info["low"],
            "close": info["close"],
            "volume": float(info["volume"]),
            "adj_factor": float(df_p["adj_factor"].iloc[-1]) if not df_p.empty else 1.0,
            "vwap": info["vwap"],
        }
        if df_p.empty or df_p["date"].iloc[-1] < market_date:
            df_p = pd.concat([df_p, pd.DataFrame([off_row])], ignore_index=True)
        elif df_p["date"].iloc[-1] == market_date:
            for k_col in ("open", "high", "low", "close", "volume", "vwap"):
                df_p.loc[len(df_p) - 1, k_col] = off_row[k_col]
        price_dfs[code] = df_p.sort_values("date").reset_index(drop=True)

    return price_dfs


def _fetch_recent_official_sbl_maps(market_date: str, need_days: int = 7) -> tuple[str, dict[str, dict[str, float]]]:
    """一次抓取近 7 個交易日之全市場上市／上櫃官方借券賣出餘額表，供全體候選股共用（零 FinMind 額度消耗）"""
    base_dt = datetime.strptime(market_date, "%Y-%m-%d")
    cand_dates = []
    for d_back in range(0, 18):
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() < 5:
            cand_dates.append(dt_obj.strftime("%Y-%m-%d"))
        if len(cand_dates) >= 11:
            break

    def _fetch_one(ad_date: str):
        sess = _get_thread_session()
        m_tw = _fetch_official_sbl_day_map(sess, ad_date, ".TW")
        m_otc = _fetch_official_sbl_day_map(sess, ad_date, ".TWO")
        merged = {}
        merged.update(m_tw)
        merged.update(m_otc)
        return ad_date, merged

    date_maps: dict[str, dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for ad_dt, m_day in ex.map(_fetch_one, cand_dates):
            if m_day:
                date_maps[ad_dt] = m_day

    valid_dates = sorted(date_maps.keys())[-need_days:]
    trimmed = {d: date_maps[d] for d in valid_dates}
    latest_sbl_dt = valid_dates[-1] if valid_dates else ""
    return latest_sbl_dt, trimmed


def _build_sbl_df_for_stock(code: str, sbl_date_maps: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows = []
    for dt_k in sorted(sbl_date_maps.keys()):
        if code in sbl_date_maps[dt_k]:
            rows.append({"date": dt_k, "sbl_bal": sbl_date_maps[dt_k][code]})
    if not rows:
        return pd.DataFrame(columns=["date", "sbl_bal"])
    return pd.DataFrame(rows)


def _pack_rank_item(
    code: str,
    name: str,
    market: str,
    anchor_date: str,
    close_val: float,
    pct_chg: float,
    analysis: dict,
    sources: list[str],
    is_saved: bool,
) -> dict | None:
    sc = analysis.get("scenario") or {}
    if sc.get("is_incomplete") or sc.get("conviction_score") is None:
        return None

    score = int(round(float(sc["conviction_score"])))
    sb = sc.get("score_breakdown") or {}
    conc = analysis.get("concentrations") or {}
    wave = analysis.get("wave_agg_info") or {}
    top3_names = analysis.get("top3_names") or []

    return {
        "code": code,
        "name": name,
        "market": market,
        "anchor_date": anchor_date,
        "score": score,
        "trend_score": int(sb.get("trend_total", 0) or 0),
        "momentum_score": int(sb.get("momentum_total", 0) or 0),
        "day_trade_score": int(sb.get("day_trade", 0) or 0),
        "scenario_id": int(sc.get("id", 0) or 0),
        "scenario_type": sc.get("type", "neutral"),
        "sub_type": sc.get("sub_type", ""),
        "conc_5d": conc.get("d5", {}).get("pct"),
        "conc_20d": conc.get("d20", {}).get("pct"),
        "wave_20d_ctrl": wave.get("ctrl_20d_pct"),
        "wave_20d_net": wave.get("net_20d"),
        "close": round(float(close_val), 2),
        "pct_chg": round(float(pct_chg), 2),
        "top_buyer": top3_names[0] if top3_names else "",
        "sources": sources,
        "is_saved": is_saved,
    }


def _evaluate_saved_stock(
    stock_id: str,
    sources: list[str],
    market_map: dict[str, dict],
) -> dict | None:
    """已追蹤自選股直接讀本地檔案計算（免重抓）"""
    p_path = os.path.join(DB_DIR, f"{stock_id}_price.csv")
    c_path = os.path.join(DB_DIR, f"{stock_id}_chips.csv")
    a_path = os.path.join(DB_DIR, f"{stock_id}_aux.csv")
    m_path = os.path.join(DB_DIR, f"{stock_id}_meta.json")
    if not (os.path.exists(p_path) and os.path.exists(c_path) and os.path.exists(m_path)):
        return None
    try:
        df_p = pd.read_csv(p_path).sort_values("date").reset_index(drop=True)
        df_c = pd.read_csv(c_path).sort_values("date").reset_index(drop=True)
        df_a = pd.read_csv(a_path).sort_values("date").reset_index(drop=True) if os.path.exists(a_path) else None
        with open(m_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if df_p.empty or df_c.empty:
            return None

        dates = df_p["date"].astype(str).tolist()
        anchor_dt = ""
        for cand_dt in reversed(dates[-3:]):
            comp = check_chip_completeness(df_p, df_c, df_a, anchor_date=cand_dt)
            if comp.get("is_complete"):
                anchor_dt = cand_dt
                break
        if not anchor_dt:
            return None

        df_p_s = df_p[df_p["date"].astype(str) <= anchor_dt].reset_index(drop=True)
        df_c_s = df_c[df_c["date"].astype(str) <= anchor_dt].reset_index(drop=True)
        df_a_s = df_a[df_a["date"].astype(str) <= anchor_dt].reset_index(drop=True) if df_a is not None else None

        res = analyze_main_force(
            df_p_s.tail(1),
            df_c_s.tail(1),
            anchor_dt,
            df_chips_full=df_c_s,
            df_price_full=df_p_s,
            concentrations={},
            df_aux_full=df_a_s,
            tdcc_history=meta.get("tdcc_history", []),
            issued_lots=float(meta.get("issued_lots", 0.0) or 0.0),
        )
        close_v = float(df_p_s.iloc[-1]["close"])
        prev_v = float(df_p_s.iloc[-2]["close"]) if len(df_p_s) >= 2 else close_v
        pct_v = ((close_v - prev_v) / prev_v * 100.0) if prev_v > 0 else 0.0

        info_m = market_map.get(stock_id) or {}
        name = str(meta.get("stock_name", "")).strip() or info_m.get("name", "")
        mkt = str(meta.get("ticker_suffix", "")).strip() or info_m.get("market", ".TW")
        src_list = list(sources)
        if "自選追蹤" not in src_list:
            src_list.append("自選追蹤")

        return _pack_rank_item(stock_id, name, mkt, anchor_dt, close_v, pct_v, res, src_list, is_saved=True)
    except Exception:
        return None


def _evaluate_new_candidate(
    cand: dict,
    df_price: pd.DataFrame,
    sbl_date_maps: dict[str, dict[str, float]],
    tdcc_market_map: dict[str, dict],
    target_anchor_date: str,
    mirror: str,
) -> tuple[dict | None, dict | None]:
    """
    對非自選股候選標的執行原版 100 分精算（不寫入長期 CSV）：
    回傳 (rank_item, refine_payload) 供後續前 18 名補抓 2 週 TDCC 複算
    """
    code = cand["code"]
    name = cand["name"]
    market = cand["market"]
    session = _get_thread_session()

    if df_price is None or len(df_price) < 20:
        return None, None

    df_p = df_price[df_price["date"].astype(str) <= target_anchor_date].sort_values("date").reset_index(drop=True)
    if len(df_p) < 20:
        return None, None

    start_dt = str(df_p["date"].iloc[0])
    end_dt = str(df_p["date"].iloc[-1])

    # 1. 抓波段分點名單（近 60 日前 24 大 ＋ 近 20 日前 10 大）
    brokers_60, ok_mirror, _ = fetch_top_brokers(session, code, start_dt, end_dt, preferred_mirror=mirror, limit=24) if False else fetch_top_brokers(session, code, start_dt, end_dt, mirror, limit=24)
    active_mirror = ok_mirror or mirror
    b_map = {b["name"]: b for b in brokers_60}

    recent_20_start = str(df_p.tail(20)["date"].iloc[0])
    brokers_20, active_mirror, _ = fetch_top_brokers(session, code, recent_20_start, end_dt, active_mirror, limit=10)
    for b in brokers_20:
        if b["name"] not in b_map:
            b_map[b["name"]] = b
    target_brokers = list(b_map.values())
    if not target_brokers:
        return None, None

    # 2. 併發抓取各分點每日買賣超明細與融資融券
    df_chips = df_p[["date"]].copy()
    with ThreadPoolExecutor(max_workers=6) as ex:
        f_margin = ex.submit(_fetch_margin_moneydj_fallback, session, code, start_dt, end_dt, active_mirror)
        fmap_b = {
            ex.submit(fetch_broker_daily_history, code, b, start_dt, end_dt, active_mirror): b["name"]
            for b in target_brokers
        }
        for fut in as_completed(fmap_b):
            b_name = fmap_b[fut]
            try:
                df_b = fut.result()
                if not df_b.empty and b_name not in df_chips.columns:
                    df_chips = df_chips.merge(df_b, on="date", how="left")
            except Exception:
                continue
        df_margin = f_margin.result()

    pure_cols = [c for c in df_chips.columns if c not in ("date", "投信")]
    if not pure_cols:
        return None, None
    df_chips[pure_cols] = df_chips[pure_cols].fillna(0.0)

    # 3. 確認最新交易日分點與融資是否已公布，若尚未公布則自動退回前 1 個完整交易日
    anchor_idx = len(df_p) - 1
    row_abs = df_chips[pure_cols].abs().sum(axis=1)
    if float(row_abs.iloc[anchor_idx]) <= 0 and float(df_p["volume"].iloc[anchor_idx]) > 0 and anchor_idx >= 1:
        anchor_idx -= 1
    if not df_margin.empty:
        m_max_dt = str(df_margin["date"].max())
        while anchor_idx >= 1 and str(df_p["date"].iloc[anchor_idx]) > m_max_dt:
            anchor_idx -= 1

    df_p_eff = df_p.iloc[: anchor_idx + 1].reset_index(drop=True)
    df_c_eff = df_chips.iloc[: anchor_idx + 1].reset_index(drop=True)
    anchor_dt = str(df_p_eff["date"].iloc[-1])

    # 4. 抓取基準日 5/10/20 日全市場集中度並寫入 df_aux
    conc = fetch_rolling_concentrations(code, df_p_eff, active_mirror)
    df_aux = df_p_eff[["date"]].copy()
    if not df_margin.empty:
        df_aux = df_aux.merge(df_margin, on="date", how="left")
    df_sbl = _build_sbl_df_for_stock(code, sbl_date_maps)
    if not df_sbl.empty:
        df_aux = df_aux.merge(df_sbl, on="date", how="left")
    for k_c, col_c in (("d5", "conc_5d"), ("d10", "conc_10d"), ("d20", "conc_20d")):
        df_aux[col_c] = np.nan
        pct_v = (conc.get(k_c) or {}).get("pct")
        if pct_v is not None:
            df_aux.loc[len(df_aux) - 1, col_c] = pct_v

    tdcc_init = [tdcc_market_map[code]] if code in tdcc_market_map else []

    res = analyze_main_force(
        df_p_eff.tail(1),
        df_c_eff.tail(1),
        anchor_dt,
        df_chips_full=df_c_eff,
        df_price_full=df_p_eff,
        concentrations=conc,
        df_aux_full=df_aux,
        tdcc_history=tdcc_init,
        issued_lots=0.0,
    )

    close_v = float(df_p_eff.iloc[-1]["close"])
    prev_v = float(df_p_eff.iloc[-2]["close"]) if len(df_p_eff) >= 2 else close_v
    pct_v = ((close_v - prev_v) / prev_v * 100.0) if prev_v > 0 else 0.0

    item = _pack_rank_item(code, name, market, anchor_dt, close_v, pct_v, res, cand["sources"], is_saved=False)
    if item is None:
        return None, None

    refine_payload = {
        "code": code,
        "name": name,
        "market": market,
        "anchor_dt": anchor_dt,
        "close_v": close_v,
        "pct_v": pct_v,
        "sources": cand["sources"],
        "df_p_eff": df_p_eff,
        "df_c_eff": df_c_eff,
        "df_aux": df_aux,
        "conc": conc,
        "tdcc_init": tdcc_init,
    }
    return item, refine_payload


def run_market_top10_scan(
    max_candidates: int = 55,
    top_n: int = 10,
    sync_github: bool = True,
    progress_cb=None,
) -> dict:
    """
    執行全市場兩階段漏斗掃描，產出籌碼健康分數 Top 10 並寫入 database/market_top10.json
    """
    t0 = time.time()
    now_tw = _get_tw_now()
    session = _get_thread_session()

    def _emit(pct: float, msg: str):
        if callable(progress_cb):
            progress_cb(min(1.0, max(0.0, pct)), msg)

    _emit(0.05, "第一關：抓取全市場官方盤後價量、法人金額與 MoneyDJ 5 日主力排行...")
    market_date, market_map, selected_cands, ch_stats = run_stage1_funnel(session, max_candidates=max_candidates)

    raw_saved = [f.split("_")[0] for f in os.listdir(DB_DIR) if f.endswith("_price.csv")] if os.path.exists(DB_DIR) else []
    saved_ids = set(load_stock_order(raw_saved))

    cand_sources_map = {c["code"]: c["sources"] for c in selected_cands}
    new_cands = [c for c in selected_cands if c["code"] not in saved_ids]

    _emit(0.15, f"第一關篩出 {len(selected_cands)} 檔候選股（其中 {len(new_cands)} 檔需即時抓分點），正在批次取得股價與官方借券表...")
    start_4m = (datetime.strptime(market_date, "%Y-%m-%d") - timedelta(days=115)).strftime("%Y-%m-%d")

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_yf = ex.submit(_fetch_batch_yf_prices, new_cands, start_4m, market_date, market_map, market_date)
        f_sbl = ex.submit(_fetch_recent_official_sbl_maps, market_date, 7)
        f_tdcc = ex.submit(_get_tdcc_market_map, session)
        price_dfs = f_yf.result()
        latest_sbl_dt, sbl_date_maps = f_sbl.result()
        tdcc_market_map = f_tdcc.result()

    # 若今日借券尚未公布（例如盤中或傍晚掃描），自動對齊最近一個完整借券日期，確保 100% 計分完整
    target_anchor_date = latest_sbl_dt if (latest_sbl_dt and latest_sbl_dt <= market_date) else market_date

    # 針對批次 yf 漏抓的少數標的做單檔備援補抓
    missing_price_cands = [c for c in new_cands if c["code"] not in price_dfs or len(price_dfs[c["code"]]) < 20]
    if missing_price_cands:
        for mc in missing_price_cands[:10]:
            df_fb, _ = fetch_price_history(mc["code"], start_4m, target_anchor_date, preferred_suffix=mc["market"])
            if not df_fb.empty:
                price_dfs[mc["code"]] = df_fb

    scored_items: dict[str, dict] = {}
    refine_map: dict[str, dict] = {}

    # 1. 先納入所有已追蹤自選股（讀本地檔案免網路請求）
    for sid in saved_ids:
        item = _evaluate_saved_stock(sid, cand_sources_map.get(sid, []), market_map)
        if item is not None:
            scored_items[sid] = item

    # 2. 併發精算第一關篩出的非自選候選股（分散至 6 個 MoneyDJ 鏡像站）
    total_new = max(1, len(new_cands))
    done_cnt = 0
    _emit(0.25, f"第二關：開始精算 {len(new_cands)} 檔候選股分點籌碼與集中度（對齊基準日 {target_anchor_date}）...")

    with ThreadPoolExecutor(max_workers=3) as ex:
        fmap = {}
        for idx, cand in enumerate(new_cands):
            mirror = DJ_MIRRORS[idx % len(DJ_MIRRORS)]
            df_p_c = price_dfs.get(cand["code"])
            fut = ex.submit(
                _evaluate_new_candidate,
                cand,
                df_p_c,
                sbl_date_maps,
                tdcc_market_map,
                target_anchor_date,
                mirror,
            )
            fmap[fut] = cand

        for fut in as_completed(fmap):
            cand = fmap[fut]
            done_cnt += 1
            pct_now = 0.25 + 0.60 * (done_cnt / total_new)
            _emit(pct_now, f"第二關精算中 ({done_cnt}/{len(new_cands)})：{cand['code']} {cand['name']}...")
            try:
                item, ref_payload = fut.result()
                if item is not None:
                    scored_items[cand["code"]] = item
                    if ref_payload is not None:
                        refine_map[cand["code"]] = ref_payload
            except Exception:
                continue

    # 3. 針對前 18 名非自選候選股補抓 2 週 TDCC 集保大戶週變化，精修最後 ±4 分
    prelim_sorted = sorted(
        scored_items.values(),
        key=lambda x: (x["score"], x.get("wave_20d_ctrl") or -999, x.get("conc_5d") or -999),
        reverse=True,
    )
    to_refine_codes = [x["code"] for x in prelim_sorted[:18] if x["code"] in refine_map]
    if to_refine_codes:
        _emit(0.88, f"精修前 {len(to_refine_codes)} 名候選股 TDCC 集保大戶週變化...")

        def _refine_one(c_code: str):
            rp = refine_map[c_code]
            sess = _get_thread_session()
            hist_2w = _fetch_tdcc_from_qry_stock(sess, c_code, max_weeks=2)
            by_d = {h["date"]: h for h in (rp["tdcc_init"] + hist_2w) if isinstance(h, dict) and h.get("date")}
            tdcc_hist = sorted(by_d.values(), key=lambda x: x["date"])
            if len(tdcc_hist) < 2:
                return None
            res_ref = analyze_main_force(
                rp["df_p_eff"].tail(1),
                rp["df_c_eff"].tail(1),
                rp["anchor_dt"],
                df_chips_full=rp["df_c_eff"],
                df_price_full=rp["df_p_eff"],
                concentrations=rp["conc"],
                df_aux_full=rp["df_aux"],
                tdcc_history=tdcc_hist,
                issued_lots=0.0,
            )
            return _pack_rank_item(
                rp["code"], rp["name"], rp["market"], rp["anchor_dt"],
                rp["close_v"], rp["pct_v"], res_ref, rp["sources"], is_saved=False,
            )

        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_refine_one, c) for c in to_refine_codes]):
                try:
                    updated_item = fut.result()
                    if updated_item is not None:
                        scored_items[updated_item["code"]] = updated_item
                except Exception:
                    continue

    final_ranked = sorted(
        scored_items.values(),
        key=lambda x: (x["score"], x.get("trend_score", 0), x.get("wave_20d_ctrl") or -999, x.get("conc_5d") or -999),
        reverse=True,
    )
    top_list = final_ranked[:top_n]

    result = {
        "scan_time": now_tw.strftime("%Y-%m-%d %H:%M"),
        "market_date": market_date,
        "anchor_date": target_anchor_date,
        "elapsed_sec": round(time.time() - t0, 1),
        "channel_stats": ch_stats,
        "evaluated_count": len(scored_items),
        "saved_included": len(saved_ids),
        "top10": top_list,
    }

    with open(TOP10_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    is_gha = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if sync_github and not is_gha:
        _emit(0.96, "正在同步掃描結果至 GitHub database/market_top10.json...")
        ok_sync, sync_msg = sync_files_to_github_batch(
            [(TOP10_FILE, "database/market_top10.json")],
            commit_message=f"Update market Top 10 ({target_anchor_date})",
        )
        result["github_sync"] = f"✅ {sync_msg}" if ok_sync else f"⚠️ {sync_msg}"
        with open(TOP10_FILE, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    _emit(1.0, f"掃描完成！耗時 {result['elapsed_sec']} 秒")
    return result


if __name__ == "__main__":
    print("[Market Top 10 Scanner] 開始掃描全市場籌碼健康分數 Top 10...", flush=True)
    res = run_market_top10_scan(
        max_candidates=55,
        top_n=10,
        sync_github=False,
        progress_cb=lambda p, m: print(f"  [{int(p * 100):3d}%] {m}", flush=True),
    )
    print(f"[Market Top 10 Scanner] 完成（基準日 {res['anchor_date']}，共評估 {res['evaluated_count']} 檔，耗時 {res['elapsed_sec']} 秒）：", flush=True)
    for idx, row in enumerate(res.get("top10") or [], 1):
        print(f"  #{idx:2d} {row['code']} {row['name']} | {row['score']}分 ({row['sub_type']}) | 來源: {'/'.join(row['sources'])}", flush=True)
