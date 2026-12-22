import os
import re
import json
import time
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from data_engine import (
    DB_DIR,
    DJ_MIRRORS,
    GEMINI_MODEL_OPTIONS,
    STRATEGY_PARAMS,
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
    compute_daily_health_scores,
    load_stock_order,
    sync_files_to_github_batch,
)

TOP10_FILE = os.path.join(DB_DIR, "market_top10.json")
VALID_STOCK_RE = re.compile(r"^[1-9]\d{3}$")
MAX_HISTORY_DAYS = 60

CONCEPT_CACHE_FILE = os.path.join(DB_DIR, "concept_cache.json")
CONCEPT_GEMINI_MODELS = list(
    dict.fromkeys([m_id for _, m_id in GEMINI_MODEL_OPTIONS] + ["gemini-2.5-flash"])
)


def load_concept_cache() -> dict[str, dict]:
    """讀取 database/concept_cache.json（相容手動編輯的簡易 list 格式與完整 dict 格式）"""
    if not os.path.exists(CONCEPT_CACHE_FILE):
        return {}
    try:
        with open(CONCEPT_CACHE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        out: dict[str, dict] = {}
        for code, val in raw.items():
            c_str = str(code).strip()
            if isinstance(val, list):
                tags = [str(x).strip() for x in val if str(x).strip()][:3]
                if tags:
                    out[c_str] = {"name": "", "tags": tags, "industry": "", "source": "manual"}
            elif isinstance(val, dict):
                tags = [str(x).strip() for x in (val.get("tags") or []) if str(x).strip()][:3]
                if tags:
                    out[c_str] = {
                        "name": str(val.get("name", "")).strip(),
                        "tags": tags,
                        "industry": str(val.get("industry", "")).strip(),
                        "source": str(val.get("source", "manual")).strip() or "manual",
                        "updated_at": str(val.get("updated_at", "")).strip(),
                    }
        return out
    except Exception:
        return {}


def save_concept_cache(cache: dict[str, dict]) -> None:
    os.makedirs(DB_DIR, exist_ok=True)
    ordered = {k: cache[k] for k in sorted(cache.keys())}
    with open(CONCEPT_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)


def _get_scanner_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if not key and st.session_state.get("user_gemini_api_key"):
            key = str(st.session_state["user_gemini_api_key"]).strip()
    except Exception:
        pass
    return key


def _fetch_moneydj_company_profile(code: str, name: str = "", mirror: str = None) -> dict:
    """從 MoneyDJ 基本資料頁 (zca) 抓取產業類別、營收比重與主要業務作為底稿"""
    sess = _get_thread_session()
    html_txt, _, _ = _fetch_dj_html(sess, f"/z/zc/zca/zca_{code}.djhtm", preferred_mirror=mirror, timeout=7)
    profile = {"code": code, "name": name, "industry": "", "rev_mix": "", "business": "", "dj_concepts": []}
    if not html_txt:
        return profile

    soup = BeautifulSoup(html_txt, "html.parser")
    for tr in soup.find_all("tr"):
        tds = tr.find_all(["td", "th"], recursive=False)
        texts = [c.get_text(" ", strip=True) for c in tds]
        for i, t in enumerate(texts):
            clean_t = t.replace(" ", "")
            if i + 1 >= len(texts):
                continue
            val = texts[i + 1].strip()
            if not val or val in ("--", "-"):
                continue
            if ("產業類別" in clean_t or "所屬產業" in clean_t) and not profile["industry"]:
                profile["industry"] = val[:30]
            elif ("營收比重" in clean_t) and not profile["rev_mix"]:
                profile["rev_mix"] = val[:160]
            elif ("主要業務" in clean_t or "營業項目" in clean_t) and not profile["business"]:
                profile["business"] = val[:180]

    # 若頁面含概念股連結 (zge_) 一併擷取
    seen_c: set[str] = set()
    for a in soup.find_all("a", href=True):
        if "zge_" in a["href"].lower():
            c_txt = re.sub(r"概念股$", "", a.get_text(strip=True)).strip()
            if c_txt and c_txt not in seen_c:
                seen_c.add(c_txt)
                profile["dj_concepts"].append(c_txt)
                if len(profile["dj_concepts"]) >= 4:
                    break
    return profile


def _fallback_concepts_from_profile(profile: dict) -> list[str]:
    """無 Gemini Key 或 API 異常時的純 MoneyDJ 降級標籤解析（自動清除殘缺括號）"""
    tags: list[str] = []
    for c in (profile.get("dj_concepts") or []):
        if c not in tags:
            tags.append(c)
        if len(tags) >= 2:
            return tags

    rev_mix = str(profile.get("rev_mix", "") or "")
    rev_mix = re.sub(r"[\(（][^\)）]*[\)）]?", "", rev_mix)
    skip_words = ("其他", "其餘", "商品", "銷貨", "勞務", "收入", "加工", "買賣", "總計")
    for seg in re.split(r"[、，,;；/]+", rev_mix):
        clean_seg = re.sub(r"\d+(?:\.\d+)?%?", "", seg).strip(" ()（）:：-")
        if not clean_seg or any(sw == clean_seg or clean_seg.startswith("其他") for sw in skip_words):
            continue
        if len(clean_seg) > 8:
            clean_seg = clean_seg[:8]
        if clean_seg not in tags:
            tags.append(clean_seg)
        if len(tags) >= 1:
            break

    ind = re.sub(r"業$", "", str(profile.get("industry", "") or "")).strip()
    if ind and ind not in tags and len(tags) < 2:
        tags.append(ind)

    return tags[:2]


def _refine_concepts_with_gemini(api_key: str, profiles: list[dict]) -> dict[str, list[str]]:
    """將缺漏的概念股底稿一次打包交給 Gemini 精煉成每檔 2 個台股盤面主流概念標籤"""
    if not api_key or not profiles:
        return {}

    lines = []
    for p in profiles:
        parts = [f"{p['code']} {p['name']}"]
        if p.get("industry"):
            parts.append(f"產業:{p['industry']}")
        if p.get("dj_concepts"):
            parts.append(f"概念:{'/'.join(p['dj_concepts'][:3])}")
        if p.get("rev_mix"):
            parts.append(f"營收比重:{p['rev_mix'][:90]}")
        elif p.get("business"):
            parts.append(f"業務:{p['business'][:90]}")
        lines.append(" | ".join(parts))

    prompt = (
        "你是專業台股研究員。請根據以下每檔台股的代號、名稱與 MoneyDJ 基本資料，"
        "為每檔個股標註 **2 個最能代表目前台股資金題材的主流概念股標籤**。\n"
        "規則：\n"
        "1. 每個標籤精簡控制在 2～6 個中英文字（例如：AI伺服器、低軌衛星、車用PCB、先進封裝、探針卡、記憶體控制IC、散熱模組、矽光子、生技新藥、航空客運、不鏽鋼通路）。\n"
        "2. 避免空泛大類詞（如：電子零組件、其他電子、製造業），優先寫出具體細分族群或盤面熱門題材。\n"
        "3. 僅回傳純 JSON 物件，key 為 4 碼股票代號字串，value 為 2 個字串的陣列，不要附加任何說明或 markdown。\n\n"
        "清單：\n" + "\n".join(lines)
    )

    for model_name in CONCEPT_GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        for cfg_mode in ("json_no_think", "plain"):
            gen_cfg = {"temperature": 0.1, "maxOutputTokens": 4096}
            if cfg_mode == "json_no_think":
                gen_cfg["responseMimeType"] = "application/json"
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            try:
                resp = requests.post(url, json=payload, timeout=25)
                if resp.status_code == 400 and cfg_mode == "json_no_think":
                    continue
                if resp.status_code != 200:
                    break
                res_json = resp.json()
                cands = res_json.get("candidates") or []
                if not cands:
                    break
                parts_out = cands[0].get("content", {}).get("parts") or []
                txt = "".join(p.get("text", "") for p in parts_out if not p.get("thought")).strip()
                m_obj = re.search(r"\{[\s\S]*\}", txt)
                if not m_obj:
                    break
                parsed = json.loads(m_obj.group(0))
                if not isinstance(parsed, dict):
                    break
                cleaned: dict[str, list[str]] = {}
                for k, v in parsed.items():
                    code_k = str(k).strip()
                    if isinstance(v, list):
                        tags = [str(x).strip()[:10] for x in v if str(x).strip()][:2]
                        if tags:
                            cleaned[code_k] = tags
                if cleaned:
                    return cleaned
            except Exception:
                break
    return {}


def enrich_top10_concepts(top_list: list[dict], upgrade_fallback: bool = True) -> tuple[list[dict], bool]:
    """
    為 Top 10 補齊概念股標籤：
    - 已存在 database/concept_cache.json 且為 gemini/manual 來源者直接複用（0 請求）
    - 若偵測到 GEMINI_API_KEY 且 upgrade_fallback=True，自動將先前 moneydj 降級快取升級為 Gemini 精煉標籤
    """
    if not top_list:
        return top_list, False

    cache = load_concept_cache()
    api_key = _get_scanner_gemini_key()
    today_str = _get_tw_now().strftime("%Y-%m-%d")

    need_items: list[dict] = []
    for item in top_list:
        code = str(item.get("code", "")).strip()
        if not code:
            continue
        cached = cache.get(code)
        if not cached or not cached.get("tags"):
            need_items.append(item)
        elif upgrade_fallback and api_key and cached.get("source") == "moneydj":
            need_items.append(item)

    cache_changed = False
    if need_items:
        profiles: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(5, len(need_items))) as ex:
            fmap = {
                ex.submit(
                    _fetch_moneydj_company_profile,
                    str(it["code"]),
                    str(it.get("name", "")),
                    DJ_MIRRORS[idx % len(DJ_MIRRORS)],
                ): it
                for idx, it in enumerate(need_items)
            }
            for fut in as_completed(fmap):
                it = fmap[fut]
                try:
                    profiles.append(fut.result())
                except Exception:
                    profiles.append({"code": str(it["code"]), "name": str(it.get("name", "")), "industry": "", "rev_mix": "", "business": "", "dj_concepts": []})

        gemini_map = _refine_concepts_with_gemini(api_key, profiles) if api_key else {}

        for prof in profiles:
            c_code = prof["code"]
            if c_code in gemini_map and gemini_map[c_code]:
                tags = gemini_map[c_code]
                src = "gemini"
            else:
                tags = _fallback_concepts_from_profile(prof)
                src = "moneydj"
            if tags:
                cache[c_code] = {
                    "name": prof.get("name", ""),
                    "tags": tags,
                    "industry": prof.get("industry", ""),
                    "source": src,
                    "updated_at": today_str,
                }
                cache_changed = True

        if cache_changed:
            save_concept_cache(cache)

    for item in top_list:
        c_code = str(item.get("code", "")).strip()
        c_entry = cache.get(c_code)
        if c_entry and c_entry.get("tags"):
            item["concepts"] = list(c_entry["tags"][:2])
        else:
            item.setdefault("concepts", [])

    return top_list, cache_changed


def load_market_top10() -> dict:
    """讀取本地已儲存的全市場 Top 10 歷史資料（相容舊版單日格式）"""
    empty_store = {"latest_date": "", "history": {}}
    if not os.path.exists(TOP10_FILE):
        return empty_store
    try:
        with open(TOP10_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return empty_store
        if isinstance(data.get("history"), dict):
            hist = data["history"]
            dates = sorted(hist.keys())
            return {
                "latest_date": data.get("latest_date") or (dates[-1] if dates else ""),
                "history": hist,
                "github_sync": data.get("github_sync", ""),
            }
        # 相容舊版單日格式
        if data.get("top10") and data.get("anchor_date"):
            dt = str(data["anchor_date"])
            return {
                "latest_date": dt,
                "history": {dt: data},
                "github_sync": data.get("github_sync", ""),
            }
    except Exception:
        pass
    return empty_store


def delete_market_top10_date(target_date: str, sync_github: bool = True) -> dict:
    """刪除指定日期的全市場 Top 10 歷史紀錄並同步更新至 GitHub database/market_top10.json"""
    dt_str = str(target_date or "").strip()
    store = load_market_top10()
    history = dict(store.get("history") or {})
    if not dt_str or dt_str not in history:
        return {"ok": False, "message": f"找不到 {dt_str} 的留存紀錄", "store": store}

    history.pop(dt_str, None)
    keep_dates = sorted(history.keys())
    full_store = {
        "latest_date": keep_dates[-1] if keep_dates else "",
        "history": {d: history[d] for d in keep_dates},
        "github_sync": store.get("github_sync", ""),
    }

    os.makedirs(DB_DIR, exist_ok=True)
    with open(TOP10_FILE, "w", encoding="utf-8") as f:
        json.dump(full_store, f, ensure_ascii=False, indent=2)

    sync_note = "已更新本地檔案"
    is_gha = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if sync_github and not is_gha:
        ok_sync, sync_msg = sync_files_to_github_batch(
            [(TOP10_FILE, "database/market_top10.json")],
            commit_message=f"Delete market Top 10 record ({dt_str})",
        )
        full_store["github_sync"] = f"✅ {sync_msg}" if ok_sync else f"⚠️ {sync_msg}"
        with open(TOP10_FILE, "w", encoding="utf-8") as f:
            json.dump(full_store, f, ensure_ascii=False, indent=2)
        sync_note = full_store["github_sync"]

    return {
        "ok": True,
        "deleted_date": dt_str,
        "message": f"已刪除 {dt_str} 雙榜紀錄（{sync_note}）",
        "store": full_store,
    }


def _parse_roc_compact_date(raw: str) -> str:
    """解析民國日期（1151203 / 115/12/3）或西元日期（20261203 / 2026/12/3）為 YYYY-MM-DD"""
    raw_s = str(raw or "").strip()
    m_sep = re.match(r"^(\d{2,4})[/\-.](\d{1,2})[/\-.](\d{1,2})$", raw_s)
    if m_sep:
        y_i, m_i, d_i = int(m_sep.group(1)), int(m_sep.group(2)), int(m_sep.group(3))
        if y_i < 1900:
            y_i += 1911
        return f"{y_i:04d}-{m_i:02d}-{d_i:02d}"
    s = re.sub(r"\D", "", raw_s)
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
# 第一關：全市場整批資料抓取（各子執行緒獨立取得 Thread-Local Session）
# =====================================================================
def _fetch_twse_daily_all(target_today: str, exact_date: str | None = None) -> tuple[str, dict[str, dict]]:
    """抓取上市全市場每日盤後報價（exchangeReport → rwd/MI_INDEX → OpenAPI；指定 exact_date 時僅精準回傳該日）"""
    session = _get_thread_session()
    market_date = ""
    out: dict[str, dict] = {}

    def _query_stock_day_all() -> tuple[str, dict[str, dict]]:
        dt_s = ""
        res_s: dict[str, dict] = {}
        try:
            url = "https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=json"
            resp = session.get(url, timeout=15, verify=False)
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("stat") == "OK" and payload.get("data"):
                    dt_s = _parse_roc_compact_date(payload.get("date", ""))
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
                        res_s[code] = {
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
        return dt_s, res_s

    # 1. 非指定歷史日時優先使用 STOCK_DAY_ALL
    if not exact_date:
        market_date, out = _query_stock_day_all()
        if out and market_date == target_today:
            return market_date, out

    # 2. 證交所 RWD MI_INDEX（依日期精準查詢，動態定位欄位）
    base_dt = datetime.strptime(exact_date or target_today, "%Y-%m-%d")
    day_offsets = [0] if exact_date else list(range(0, 5))
    for d_back in day_offsets:
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        ymd = dt_obj.strftime("%Y%m%d")
        ad_dt = dt_obj.strftime("%Y-%m-%d")
        if (not exact_date) and out and market_date and ad_dt <= market_date:
            return market_date, out
        try:
            url_mi = f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ymd}&type=ALLBUT0999&response=json"
            resp = session.get(url_mi, timeout=15, verify=False)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if payload.get("stat") != "OK":
                continue
            tables = payload.get("tables") or []
            target_tbl = None
            for tbl in tables:
                flds = [str(x).replace(" ", "") for x in (tbl.get("fields") or [])]
                if "證券代號" in flds and "收盤價" in flds and tbl.get("data"):
                    target_tbl = (flds, tbl["data"])
                    break
            if not target_tbl:
                continue
            flds, rows = target_tbl
            idx_code = flds.index("證券代號")
            idx_name = flds.index("證券名稱") if "證券名稱" in flds else 1
            idx_vol = next((i for i, f in enumerate(flds) if "成交股數" in f), 2)
            idx_val = next((i for i, f in enumerate(flds) if "成交金額" in f), 4)
            idx_open = next((i for i, f in enumerate(flds) if "開盤價" in f), 5)
            idx_high = next((i for i, f in enumerate(flds) if "最高價" in f), 6)
            idx_low = next((i for i, f in enumerate(flds) if "最低價" in f), 7)
            idx_close = flds.index("收盤價")
            idx_dir = next((i for i, f in enumerate(flds) if "漲跌(" in f), -1)
            idx_diff = next((i for i, f in enumerate(flds) if "漲跌價差" in f), -1)

            mi_out: dict[str, dict] = {}
            for row in rows:
                if len(row) <= idx_close:
                    continue
                code = str(row[idx_code]).strip()
                if not VALID_STOCK_RE.match(code):
                    continue
                cl = _to_clean_float(row[idx_close])
                if cl is None or cl <= 0:
                    continue
                op = _to_clean_float(row[idx_open]) or cl
                hi = _to_clean_float(row[idx_high]) or cl
                lo = _to_clean_float(row[idx_low]) or cl
                vol_sh = _to_clean_float(row[idx_vol]) or 0.0
                val_ntd = _to_clean_float(row[idx_val]) or 0.0
                vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
                if not (lo * 0.99 <= vwap <= hi * 1.01):
                    vwap = round((op + hi + lo + cl) / 4.0, 2)

                pct_v = 0.0
                if idx_diff >= 0 and len(row) > idx_diff:
                    diff_v = _to_clean_float(row[idx_diff])
                    if diff_v is not None:
                        raw_dir_txt = str(row[idx_dir]) if (idx_dir >= 0 and len(row) > idx_dir) else ""
                        dir_txt = re.sub(r"<[^>]+>", "", raw_dir_txt).strip()
                        if "X" in dir_txt.upper():
                            pct_v = 0.0
                        else:
                            signed_diff = -abs(diff_v) if (("-" in dir_txt) or ("－" in dir_txt)) else abs(diff_v)
                            prev_c = cl - signed_diff
                            pct_v = round(signed_diff / prev_c * 100.0, 2) if prev_c > 0 else 0.0

                mi_out[code] = {
                    "code": code,
                    "name": str(row[idx_name]).strip(),
                    "market": ".TW",
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "volume": round(vol_sh / 1000.0),
                    "turnover": val_ntd,
                    "vwap": vwap,
                    "pct_chg": pct_v,
                }
            if mi_out:
                ret_dt = _parse_roc_compact_date(payload.get("date", ad_dt)) or ad_dt
                if (not exact_date) or (ret_dt == exact_date):
                    return ret_dt, mi_out
        except Exception:
            continue

    if exact_date:
        # 指定日期備援：僅在 STOCK_DAY_ALL 日期精準相符時才採用
        fb_dt, fb_out = _query_stock_day_all()
        if fb_out and fb_dt == exact_date:
            return fb_dt, fb_out
        return "", {}

    if out:
        return market_date, out

    # 3. 最後備援：證交所 OpenAPI（須有明確 Date 欄位才採用）
    try:
        url_open = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
        resp = session.get(url_open, timeout=15, verify=False)
        if resp.status_code == 200:
            rows = resp.json()
            if isinstance(rows, list):
                open_dt = ""
                for item in rows:
                    code = str(item.get("Code", "")).strip()
                    if not VALID_STOCK_RE.match(code):
                        continue
                    cl = _to_clean_float(item.get("ClosingPrice"))
                    if cl is None or cl <= 0:
                        continue
                    if not open_dt and item.get("Date"):
                        open_dt = _parse_roc_compact_date(item.get("Date"))
                    op = _to_clean_float(item.get("OpeningPrice")) or cl
                    hi = _to_clean_float(item.get("HighestPrice")) or cl
                    lo = _to_clean_float(item.get("LowestPrice")) or cl
                    vol_sh = _to_clean_float(item.get("TradeVolume")) or 0.0
                    val_ntd = _to_clean_float(item.get("TradeValue")) or 0.0
                    vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
                    if not (lo * 0.99 <= vwap <= hi * 1.01):
                        vwap = round((op + hi + lo + cl) / 4.0, 2)
                    out[code] = {
                        "code": code,
                        "name": str(item.get("Name", "")).strip(),
                        "market": ".TW",
                        "open": op,
                        "high": hi,
                        "low": lo,
                        "close": cl,
                        "volume": round(vol_sh / 1000.0),
                        "turnover": val_ntd,
                        "vwap": vwap,
                        "pct_chg": _calc_pct_change(cl, item.get("Change", "")),
                    }
                if out and open_dt:
                    return open_dt, out
    except Exception:
        pass

    return market_date, out


def _fetch_tpex_daily_all(target_today: str, exact_date: str | None = None) -> tuple[str, dict[str, dict]]:
    """抓取上櫃全市場每日盤後報價（指定 exact_date 時直接查 dailyQuotes 精準回傳該日）"""
    session = _get_thread_session()
    market_date = ""
    out: dict[str, dict] = {}

    def _query_tpex_openapi() -> tuple[str, dict[str, dict]]:
        dt_o = ""
        res_o: dict[str, dict] = {}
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
                        if not dt_o and item.get("Date"):
                            dt_o = _parse_roc_compact_date(item.get("Date"))
                        op = _to_clean_float(item.get("Open")) or cl
                        hi = _to_clean_float(item.get("High")) or cl
                        lo = _to_clean_float(item.get("Low")) or cl
                        vol_sh = _to_clean_float(item.get("TradingShares")) or 0.0
                        val_ntd = _to_clean_float(item.get("TransactionAmount")) or 0.0
                        vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
                        if not (lo * 0.99 <= vwap <= hi * 1.01):
                            vwap = round((op + hi + lo + cl) / 4.0, 2)
                        res_o[code] = {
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
        return dt_o, res_o

    if not exact_date:
        market_date, out = _query_tpex_openapi()
        if out and market_date == target_today:
            return market_date, out

    base_dt = datetime.strptime(exact_date or target_today, "%Y-%m-%d")
    day_offsets = [0] if exact_date else list(range(0, 5))
    for d_back in day_offsets:
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        ad_dt = dt_obj.strftime("%Y-%m-%d")
        if (not exact_date) and out and market_date and ad_dt <= market_date:
            return market_date, out
        y_slash = dt_obj.strftime("%Y/%m/%d")
        try:
            url = f"https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={y_slash}&id=&response=json"
            resp = session.get(url, timeout=12, verify=False)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            tables = payload.get("tables") or []
            if not (tables and isinstance(tables[0], dict)):
                continue
            rows = tables[0].get("data") or []
            if not rows:
                continue
            raw_pdt = payload.get("date")
            if raw_pdt and exact_date:
                parsed_pdt = _parse_roc_compact_date(str(raw_pdt))
                if parsed_pdt and parsed_pdt != exact_date:
                    continue

            flds = [str(x).replace(" ", "") for x in (tables[0].get("fields") or [])]
            idx_code = next((i for i, f in enumerate(flds) if "代號" in f), 0)
            idx_name = next((i for i, f in enumerate(flds) if "名稱" in f), 1)
            idx_close = next((i for i, f in enumerate(flds) if "收盤" in f), 2)
            idx_chg = next((i for i, f in enumerate(flds) if "漲跌" in f), 3)
            idx_open = next((i for i, f in enumerate(flds) if "開盤" in f), 4)
            idx_high = next((i for i, f in enumerate(flds) if "最高" in f), 5)
            idx_low = next((i for i, f in enumerate(flds) if "最低" in f), 6)
            idx_vol = next((i for i, f in enumerate(flds) if "成交股數" in f), 8)
            idx_val = next((i for i, f in enumerate(flds) if "成交金額" in f), 9)
            min_len = max(idx_code, idx_name, idx_close, idx_chg, idx_open, idx_high, idx_low, idx_vol, idx_val) + 1

            dq_out: dict[str, dict] = {}
            for row in rows:
                if len(row) < min_len:
                    continue
                code = str(row[idx_code]).strip()
                if not VALID_STOCK_RE.match(code):
                    continue
                cl = _to_clean_float(row[idx_close])
                if cl is None or cl <= 0:
                    continue
                op = _to_clean_float(row[idx_open]) or cl
                hi = _to_clean_float(row[idx_high]) or cl
                lo = _to_clean_float(row[idx_low]) or cl
                vol_sh = _to_clean_float(row[idx_vol]) or 0.0
                val_ntd = _to_clean_float(row[idx_val]) or 0.0
                vwap = round(val_ntd / vol_sh, 2) if vol_sh > 0 else round((op + hi + lo + cl) / 4.0, 2)
                if not (lo * 0.99 <= vwap <= hi * 1.01):
                    vwap = round((op + hi + lo + cl) / 4.0, 2)
                dq_out[code] = {
                    "code": code,
                    "name": str(row[idx_name]).strip(),
                    "market": ".TWO",
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "volume": round(vol_sh / 1000.0),
                    "turnover": val_ntd,
                    "vwap": vwap,
                    "pct_chg": _calc_pct_change(cl, row[idx_chg]),
                }
            if dq_out:
                return ad_dt, dq_out
        except Exception:
            continue

    if exact_date:
        fb_dt, fb_out = _query_tpex_openapi()
        if fb_out and fb_dt == exact_date:
            return fb_dt, fb_out
        return "", {}

    return market_date, out


def _fetch_twse_insti_net(target_today: str, exact_date: str | None = None) -> tuple[str, dict[str, float]]:
    """抓取上市三大法人買賣超股數，回傳 (資料日期, {代號: 買賣超股數})"""
    session = _get_thread_session()
    base_dt = datetime.strptime(exact_date or target_today, "%Y-%m-%d")
    day_offsets = [0] if exact_date else list(range(0, 5))
    for d_back in day_offsets:
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        ymd = dt_obj.strftime("%Y%m%d")
        ad_dt = dt_obj.strftime("%Y-%m-%d")
        urls = [
            f"https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json",
            f"https://www.twse.com.tw/fund/T86?response=json&date={ymd}&selectType=ALLBUT0999",
        ]
        for url in urls:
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
                    return ad_dt, res
            except Exception:
                continue
    return "", {}


def _fetch_tpex_insti_net(target_today: str, exact_date: str | None = None) -> tuple[str, dict[str, float]]:
    """
    抓取上櫃三大法人買賣超股數，回傳 (資料日期, {代號: 買賣超股數})。
    多層備援：TPEx OpenAPI → 官網 dailyTrade (GET/POST × EW/AL ＋ 重試) → 舊版 PHP 端點。
    """
    session = _get_thread_session()
    tpex_headers = {
        "Referer": "https://www.tpex.org.tw/zh-tw/mainboard/trading/major-institutional/detail/day.html",
        "X-Requested-With": "XMLHttpRequest",
        "Accept": "application/json, text/javascript, */*; q=0.01",
    }

    def _query_openapi_insti() -> tuple[str, dict[str, float]]:
        dt_o = ""
        res_o: dict[str, float] = {}
        try:
            url_open = "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading"
            resp = session.get(url_open, timeout=15, verify=False)
            if resp.status_code != 200:
                return "", {}
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                return "", {}
            for item in rows:
                if not isinstance(item, dict):
                    continue
                code = str(
                    item.get("SecuritiesCompanyCode")
                    or item.get("Code")
                    or item.get("代號")
                    or ""
                ).strip()
                if not VALID_STOCK_RE.match(code):
                    continue
                if not dt_o:
                    raw_dt = item.get("Date") or item.get("資料日期") or ""
                    if raw_dt:
                        dt_o = _parse_roc_compact_date(str(raw_dt))
                net_sh = None
                for k_try in (
                    "TotalDifference",
                    "ThreeMajorInstitutionalInvestorsNetBuySell",
                    "TotalNetBuySell",
                    "三大法人買賣超股數合計",
                    "三大法人買賣超股數",
                ):
                    if k_try in item:
                        net_sh = _to_clean_float(item.get(k_try))
                        if net_sh is not None:
                            break
                if net_sh is None:
                    for k_any, v_any in item.items():
                        kl = str(k_any).lower()
                        if ("三大法人" in str(k_any) and "買賣超" in str(k_any)) or (
                            "total" in kl and ("diff" in kl or "net" in kl)
                        ):
                            net_sh = _to_clean_float(v_any)
                            if net_sh is not None:
                                break
                if net_sh is None:
                    f_d = _to_clean_float(
                        item.get("ForeignInvestorsIncludeMainlandAreaDifference")
                        or item.get("ForeignInvestorsDifference")
                    )
                    it_d = _to_clean_float(item.get("InvestmentTrustDifference"))
                    dl_d = _to_clean_float(item.get("DealerDifference"))
                    if dl_d is None:
                        d1 = _to_clean_float(item.get("DealerSelfDifference"))
                        d2 = _to_clean_float(item.get("DealerHedgingDifference"))
                        if d1 is not None or d2 is not None:
                            dl_d = (d1 or 0.0) + (d2 or 0.0)
                    if f_d is not None or it_d is not None or dl_d is not None:
                        net_sh = (f_d or 0.0) + (it_d or 0.0) + (dl_d or 0.0)
                if net_sh is not None:
                    res_o[code] = net_sh
        except Exception:
            pass
        return dt_o, res_o

    def _parse_daily_trade_payload(payload: dict, expected_ad_dt: str) -> tuple[str, dict[str, float]]:
        if not isinstance(payload, dict):
            return "", {}
        tables = payload.get("tables") or []
        if not (tables and isinstance(tables[0], dict) and tables[0].get("data")):
            return "", {}
        raw_pdt = payload.get("date") or tables[0].get("date") or ""
        parsed_pdt = _parse_roc_compact_date(str(raw_pdt)) if raw_pdt else ""
        ret_dt = parsed_pdt if re.match(r"^\d{4}-\d{2}-\d{2}$", parsed_pdt) else expected_ad_dt
        if exact_date and ret_dt != exact_date:
            return "", {}
        if parsed_pdt and ret_dt != expected_ad_dt:
            return "", {}
        fields = [str(f).replace(" ", "") for f in (tables[0].get("fields") or [])]
        idx_net = next((i for i, f in enumerate(fields) if "三大法人買賣超" in f), -1)
        res_p: dict[str, float] = {}
        for row in tables[0]["data"]:
            if not isinstance(row, list) or len(row) < 5:
                continue
            code = str(row[0]).strip()
            if not VALID_STOCK_RE.match(code):
                continue
            net_sh = _to_clean_float(row[idx_net])
            if net_sh is not None:
                res_p[code] = net_sh
        return (ret_dt, res_p) if res_p else ("", {})

    # 1. 優先嘗試 TPEx OpenAPI（快且不受官網分頁參數影響；若日期吻合目標日直接回傳）
    open_dt, open_res = _query_openapi_insti()
    if open_res and open_dt:
        if exact_date:
            if open_dt == exact_date:
                return open_dt, open_res
        elif open_dt == target_today:
            return open_dt, open_res

    # 2. 依日期精準查詢官網 dailyTrade（支援重試、GET→POST 與 sect=EW→AL 備援）
    base_dt = datetime.strptime(exact_date or target_today, "%Y-%m-%d")
    day_offsets = [0] if exact_date else list(range(0, 5))
    for d_back in day_offsets:
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() >= 5:
            continue
        y_slash = dt_obj.strftime("%Y/%m/%d")
        ad_dt = dt_obj.strftime("%Y-%m-%d")
        if (not exact_date) and open_res and open_dt and ad_dt <= open_dt:
            return open_dt, open_res

        base_url = "https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade"
        query_plans = (
            ("GET", "EW"),
            ("POST", "EW"),
            ("GET", "AL"),
        )
        for attempt_idx, (method, sect_val) in enumerate(query_plans):
            if attempt_idx > 0:
                time.sleep(0.5)
            params_d = {"type": "Daily", "sect": sect_val, "date": y_slash, "id": "", "response": "json"}
            try:
                if method == "GET":
                    resp = session.get(base_url, params=params_d, headers=tpex_headers, timeout=14, verify=False)
                else:
                    resp = session.post(base_url, data=params_d, headers=tpex_headers, timeout=14, verify=False)
                if resp.status_code == 200:
                    ret_dt, res = _parse_daily_trade_payload(resp.json(), ad_dt)
                    if res:
                        return ret_dt, res
            except Exception:
                continue

        roc_d = f"{dt_obj.year - 1911:03d}/{dt_obj.month:02d}/{dt_obj.day:02d}"
        for se_val in ("EW", "AL"):
            try:
                old_url = f"https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php?l=zh-tw&o=json&se={se_val}&t=D&d={roc_d}"
                resp = session.get(old_url, headers=tpex_headers, timeout=10, verify=False)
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
                        return ad_dt, res
            except Exception:
                continue

    if (not exact_date) and open_res and open_dt:
        return open_dt, open_res
    return "", {}


def _fetch_moneydj_5d_main_buy(market_code: str = "0", limit: int = 25, mirror: str = None) -> list[str]:
    """抓取 MoneyDJ 主力 5 日買超排行（market_code: '0'=上市, '1'=上櫃）"""
    session = _get_thread_session()
    paths = [
        f"/z/zg/zg_F_{market_code}_5.djhtm",
        f"/z/zg/zgk_F_{market_code}_5.djhtm",
        f"/z/zg/zgk.djhtm?A=F&B={market_code}&C=5",
    ]
    for path in paths:
        is_side_by_side = "zgk" in path.lower()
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


# =====================================================================
# 第二關：批次股價 / 上市櫃分流官方借券 ＋ 原版 100 分引擎精算（統一無 Z-Score 公平口徑）
# =====================================================================
def _extract_ticker_df(raw: pd.DataFrame, tk: str, single_mode: bool) -> pd.DataFrame | None:
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            lvl1 = set(raw.columns.get_level_values(1))
            if tk in lvl0:
                sub = raw[tk].copy()
            elif tk in lvl1:
                sub = raw.xs(tk, axis=1, level=1).copy()
            elif single_mode:
                sub = raw.copy()
                if "Close" in lvl1 and "Close" not in lvl0:
                    sub.columns = sub.columns.get_level_values(1)
                else:
                    sub.columns = sub.columns.get_level_values(0)
            else:
                return None
        elif single_mode:
            sub = raw.copy()
        else:
            return None
        if isinstance(sub.columns, pd.MultiIndex):
            sub.columns = sub.columns.get_level_values(0)
        return sub
    except Exception:
        return None


def _fetch_batch_yf_prices(
    candidates: list[dict],
    start_date: str,
    end_date: str,
    market_map: dict[str, dict],
    market_date: str,
) -> dict[str, pd.DataFrame]:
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
                sub = _extract_ticker_df(raw, tk, single_mode)
                if sub is None or sub.empty or "Close" not in sub.columns:
                    continue
                try:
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

    missing_cands = [c for c in candidates if c["code"] not in price_dfs or len(price_dfs[c["code"]]) < 20]
    if missing_cands:
        # 循序補抓極少數缺漏標的，避免多執行緒同時呼叫 yf.download 產生執行緒安全錯置風險
        for mc in missing_cands:
            try:
                df_fb, _ = fetch_price_history(mc["code"], start_date, market_date, preferred_suffix=mc["market"])
                if df_fb is not None and len(df_fb) >= 20:
                    price_dfs[mc["code"]] = df_fb
            except Exception:
                continue

    for c in candidates:
        code = c["code"]
        info = market_map.get(code)
        if not info or not market_date:
            continue
        df_p = price_dfs.get(code)
        if df_p is None or df_p.empty:
            continue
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


def _fetch_recent_official_sbl_maps(
    market_date: str,
    need_days: int = 16,
) -> tuple[dict[str, str], dict[str, dict[str, dict[str, float]]]]:
    """上市（.TW）與上櫃（.TWO）分流抓取近 N 個交易日官方借券賣出餘額表（預設 16 日，支援 10 日轉折斜率）"""
    base_dt = datetime.strptime(market_date, "%Y-%m-%d")
    cand_dates = []
    max_cands = max(11, need_days + 5)
    for d_back in range(0, max_cands * 2 + 6):
        dt_obj = base_dt - timedelta(days=d_back)
        if dt_obj.weekday() < 5:
            cand_dates.append(dt_obj.strftime("%Y-%m-%d"))
        if len(cand_dates) >= max_cands:
            break

    def _fetch_one(ad_date: str):
        sess = _get_thread_session()
        m_tw = _fetch_official_sbl_day_map(sess, ad_date, ".TW")
        m_otc = _fetch_official_sbl_day_map(sess, ad_date, ".TWO")
        return ad_date, m_tw, m_otc

    raw_by_mkt: dict[str, dict[str, dict[str, float]]] = {".TW": {}, ".TWO": {}}
    with ThreadPoolExecutor(max_workers=2) as ex:
        for ad_dt, m_tw, m_otc in ex.map(_fetch_one, cand_dates):
            if m_tw:
                raw_by_mkt[".TW"][ad_dt] = m_tw
            if m_otc:
                raw_by_mkt[".TWO"][ad_dt] = m_otc

    trimmed_by_mkt: dict[str, dict[str, dict[str, float]]] = {}
    latest_by_mkt: dict[str, str] = {}
    for mkt in (".TW", ".TWO"):
        valid_dates = sorted(raw_by_mkt[mkt].keys())[-need_days:]
        trimmed_by_mkt[mkt] = {d: raw_by_mkt[mkt][d] for d in valid_dates}
        latest_by_mkt[mkt] = valid_dates[-1] if valid_dates else ""

    return latest_by_mkt, trimmed_by_mkt


def _build_sbl_df_for_stock(code: str, mkt_sbl_maps: dict[str, dict[str, float]]) -> pd.DataFrame:
    """
    組裝單檔借券餘額序列：官方表已公布日若無該股紀錄即代表借券餘額為 0 張，
    一律補 0.0 避免無借券紀錄之小型股被誤判缺少借券資料
    """
    if not mkt_sbl_maps:
        return pd.DataFrame(columns=["date", "sbl_bal"])
    rows = [
        {"date": dt_k, "sbl_bal": float(mkt_sbl_maps[dt_k].get(code, 0.0))}
        for dt_k in sorted(mkt_sbl_maps.keys())
    ]
    return pd.DataFrame(rows)


def _fill_historical_proxy_conc(
    df_aux: pd.DataFrame,
    df_p: pd.DataFrame,
    df_chips: pd.DataFrame,
) -> pd.DataFrame:
    """
    純市場新股僅當日有 MoneyDJ 官方集中度快照；為計算近 10 日分數／趨勢轉折斜率與連續站穩 60 分天數，
    以追蹤分點池（24~34 家主力）回推歷史列（0..N-2）之前 15 大買賣差佔量比作為代理集中度，
    最後一列（當日）維持官方原值不覆蓋。
    """
    if df_aux is None or df_aux.empty or df_p is None or df_p.empty or df_chips is None or df_chips.empty:
        return df_aux

    pure_cols = [c for c in df_chips.columns if c not in ("date", "投信")]
    if not pure_cols:
        return df_aux

    out = df_aux.reset_index(drop=True).copy()
    n_rows = min(len(out), len(df_p), len(df_chips))
    if n_rows < 6:
        return out

    chips_mat = df_chips.iloc[:n_rows][pure_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    vols = pd.to_numeric(df_p.iloc[:n_rows]["volume"], errors="coerce").fillna(0.0)

    for win, col_c in ((5, "conc_5d"), (10, "conc_10d"), (20, "conc_20d")):
        if col_c not in out.columns:
            out[col_c] = np.nan
        if n_rows <= win:
            continue
        vals = pd.to_numeric(out[col_c], errors="coerce").to_numpy(dtype=float, copy=True)
        roll_c = chips_mat.rolling(win, min_periods=win).sum().to_numpy(dtype=float, copy=True)
        roll_v = vols.rolling(win, min_periods=win).sum().to_numpy(dtype=float, copy=True)
        for i in range(win - 1, n_rows - 1):
            if np.isfinite(vals[i]):
                continue
            v_sum = roll_v[i]
            if not np.isfinite(v_sum) or v_sum <= 0:
                continue
            row_vals = roll_c[i]
            pos = row_vals[row_vals > 0]
            neg = -row_vals[row_vals < 0]
            top_buy = float(np.sort(pos)[-15:].sum()) if pos.size else 0.0
            top_sell = float(np.sort(neg)[-15:].sum()) if neg.size else 0.0
            pct_v = (top_buy - top_sell) / v_sum * 100.0
            vals[i] = round(float(np.clip(pct_v, -50.0, 50.0)), 2)
        out[col_c] = vals

    return out


def _extract_turnaround_from_health(
    df_health: pd.DataFrame | None,
    today_score: int,
    today_trend: int,
) -> dict:
    """由歷史每日籌碼評分序列萃取近 5/10 日總分變動、中線趨勢變動與連續站上 65 分天數"""
    bull_min = int(STRATEGY_PARAMS.get("bull_score_min", 65))
    fallback = {
        "score_chg_5d": None,
        "score_chg_10d": None,
        "trend_chg_5d": None,
        "trend_chg_10d": None,
        "consec_65": 1 if today_score >= bull_min else 0,
    }
    try:
        if df_health is None or df_health.empty or "health_score" not in df_health.columns:
            return fallback

        df_v = df_health[pd.to_numeric(df_health["health_score"], errors="coerce").notna()].reset_index(drop=True)
        if df_v.empty:
            return fallback

        scores = pd.to_numeric(df_v["health_score"], errors="coerce").to_numpy(dtype=float, copy=True)
        trends = (
            pd.to_numeric(df_v["trend_score"], errors="coerce").fillna(0.0).to_numpy(dtype=float, copy=True)
            if "trend_score" in df_v.columns
            else np.zeros(len(scores), dtype=float)
        )
        # 最後一日對齊 analyze_main_force (enable_zscore=False) 之精準分數
        scores[-1] = float(today_score)
        trends[-1] = float(today_trend)

        n = len(scores)
        score_chg_5d = int(round(scores[-1] - scores[-6])) if n >= 6 else None
        score_chg_10d = int(round(scores[-1] - scores[-11])) if n >= 11 else None
        trend_chg_5d = int(round(trends[-1] - trends[-6])) if n >= 6 else None
        trend_chg_10d = int(round(trends[-1] - trends[-11])) if n >= 11 else None

        consec_65 = 0
        for sc_v in reversed(scores):
            if sc_v >= float(bull_min):
                consec_65 += 1
            else:
                break

        return {
            "score_chg_5d": score_chg_5d,
            "score_chg_10d": score_chg_10d,
            "trend_chg_5d": trend_chg_5d,
            "trend_chg_10d": trend_chg_10d,
            "consec_65": consec_65,
        }
    except Exception:
        return fallback


def _compute_breakout_score_and_tags(
    score: int,
    trend_score: int,
    wave_score: int,
    conc_10_20_score: int,
    mom_score: int,
    day_trade_score: int,
    conc_5d: float | None,
    conc_20d: float | None,
    turnaround: dict | None,
    breadth_5d: float | None = None,
    dt_vol_pct: float = 0.0,
    single_dom_vol_pct: float = 0.0,
    pct_chg: float = 0.0,
) -> tuple[int, list[str]]:
    """
    100% 純籌碼「起漲轉折分數 (0~100)」（對齊 C3 純做多策略，不設均線乖離上限）：
    - 入榜門檻：籌碼總分嚴格鎖定 65～75（>75 歸類至強勢鎖碼榜承接）、波段合力 >= +6、
      中線趨勢 >= +10（若趨勢 +8~+9 須搭配近 5/10 日趨勢大翻多 >= +8）、
      近 5 日主力分點廣度 >= 50%（濾除少數主力硬撐之假起漲）
    - 四大計分：黃金起漲位階(30) ＋ 中線翻多斜率(30) ＋ 站穩 65 分第 3~10 日新鮮度(20) ＋ 籌碼紮實與短線加速(20)
    """
    ta = turnaround or {}
    t5 = ta.get("trend_chg_5d")
    t10 = ta.get("trend_chg_10d")
    s5 = ta.get("score_chg_5d")
    s10 = ta.get("score_chg_10d")
    bull_min = int(STRATEGY_PARAMS.get("bull_score_min", 65))
    consec_65 = int(ta.get("consec_65", 1 if score >= bull_min else 0) or 0)

    if t10 is not None and t5 is not None:
        if t10 >= t5:
            t_delta, t_lbl = int(t10), "10日"
        else:
            t_delta, t_lbl = int(t5), "5日"
    elif t10 is not None:
        t_delta, t_lbl = int(t10), "10日"
    elif t5 is not None:
        t_delta, t_lbl = int(t5), "5日"
    else:
        t_delta, t_lbl = 0, "近期"

    s_delta10 = int(s10) if s10 is not None else (int(s5) if s5 is not None else 0)
    min_breadth = float(STRATEGY_PARAMS.get("long_entry_min_breadth", 50.0))
    breadth_ok = True if (min_breadth <= 0.0 or breadth_5d is None) else (float(breadth_5d) >= min_breadth)

    # 入榜防呆：嚴格鎖定 65～75 分（>75 交給強勢鎖碼榜）、剔除 60～64 雜訊帶與主力廣度 <50% 少數硬撐
    if (
        score < bull_min
        or score > 75
        or wave_score < 6
        or trend_score < 8
        or (trend_score < 10 and t_delta < 8)
        or (not breadth_ok)
    ):
        return 0, []

    tags: list[str] = []

    # 1. 黃金起漲位階 (30 分)：65~72 為首波起漲黃金帶 (30)，73~75 為初升擴張帶 (26)
    sc = 30 if bull_min <= score <= 72 else 26

    # 2. 中線趨勢翻多斜率 (30 分)
    if t_delta >= 12:
        sc += 20
        tags.append(f"{t_lbl}趨勢{t_delta:+d}")
    elif t_delta >= 8:
        sc += 14
        tags.append(f"{t_lbl}轉強{t_delta:+d}")
    elif t_delta >= 4:
        sc += 8
    elif t_delta >= 0:
        sc += 3

    if s_delta10 >= 15:
        sc += 10
    elif s_delta10 >= 8:
        sc += 6
    elif s_delta10 >= 3:
        sc += 3

    # 3. 站穩起漲新鮮度 (20 分)：第 3~10 天站穩 65 分爆發力最強，超過 15 天老多頭扣分讓位
    if 3 <= consec_65 <= 10:
        sc += 20
        tags.append(f"站穩第{consec_65}日")
    elif 11 <= consec_65 <= 15:
        sc += 10
    elif 1 <= consec_65 <= 2:
        sc += 6
        tags.append("剛破65線")
    else:  # > 15 天
        sc -= 6

    # 4. 籌碼紮實度與短線加速 (20 分)
    if conc_10_20_score >= 6:
        sc += 8
    elif conc_10_20_score >= 3:
        sc += 4

    if conc_5d is not None and conc_20d is not None:
        if conc_5d > conc_20d and conc_5d >= 2.0:
            sc += 6
            tags.append("5D集中加速")
        elif conc_20d > 0 and conc_5d < 0:
            sc -= 4

    if mom_score >= 4:
        sc += 6
        tags.append("動能點火")
    elif mom_score >= 0:
        sc += 2

    # 5. 方案 B＋重度隔日沖防護：依當日漲幅啟動隔日沖分流階梯扣分 ＋ 單一非黑名單本土分點獨掃安全網（不重複扣分）
    #    - 隔日沖 ≥5%/8%/12%：當日漲幅 ≥+8% 扣 6/12/20；+5%~+7.9% 扣 3/6/10；<+5% 時若重度隔沖 ≥12% 仍扣 8 分
    #    - 單一非黑名單本土分點 ≥15%：僅當日漲幅 ≥+8% 時扣 8 分
    dt_pct_v = float(dt_vol_pct or 0.0)
    sd_pct_v = float(single_dom_vol_pct or 0.0)
    day_pct_v = float(pct_chg or 0.0)
    if dt_pct_v >= 5.0:
        if day_pct_v >= 8.0:
            if dt_pct_v >= 12.0:
                sc -= 20
            elif dt_pct_v >= 8.0:
                sc -= 12
            else:
                sc -= 6
        elif day_pct_v >= 5.0:
            if dt_pct_v >= 12.0:
                sc -= 10
            elif dt_pct_v >= 8.0:
                sc -= 6
            else:
                sc -= 3
        elif dt_pct_v >= 12.0:
            sc -= 8
    elif sd_pct_v >= 15.0 and day_pct_v >= 8.0:
        sc -= 8

    return max(0, min(100, int(round(sc)))), tags[:3]


def _pack_rank_item(
    code: str,
    name: str,
    market: str,
    anchor_date: str,
    close_val: float,
    pct_chg: float,
    analysis: dict,
    sources: list[str],
    turnaround: dict | None = None,
) -> dict | None:
    sc = analysis.get("scenario") or {}
    if sc.get("is_incomplete") or sc.get("conviction_score") is None:
        return None

    score = int(round(float(sc["conviction_score"])))
    sb = sc.get("score_breakdown") or {}
    conc = analysis.get("concentrations") or {}
    wave = analysis.get("wave_agg_info") or {}
    breadth = analysis.get("breadth_info") or {}
    top3_names = analysis.get("top3_names") or []

    trend_sc = int(sb.get("trend_total", 0) or 0)
    wave_sc = int(sb.get("trend_wave", 0) or 0)
    conc_1020_sc = int(sb.get("trend_conc", 0) or 0)
    mom_sc = int(sb.get("momentum_total", 0) or 0)
    dt_sc = int(sb.get("day_trade", 0) or 0)
    c5_pct = conc.get("d5", {}).get("pct")
    c20_pct = conc.get("d20", {}).get("pct")
    raw_b5 = breadth.get("breadth_5d")
    breadth_5d = round(float(raw_b5), 1) if raw_b5 is not None else None

    dt_info = analysis.get("day_trade_info") or {}
    dt_vol_pct = round(float(dt_info.get("dt_vol_pct", 0.0) or 0.0), 1)
    dt_buyers = [str(x) for x in (dt_info.get("dt_buyers") or [])[:4]]
    single_dom_vol_pct = round(float(dt_info.get("single_dom_vol_pct", 0.0) or 0.0), 1)
    single_dom_broker = str(dt_info.get("single_dom_broker", "") or "")

    ta = turnaround or {}
    b_score, b_tags = _compute_breakout_score_and_tags(
        score=score,
        trend_score=trend_sc,
        wave_score=wave_sc,
        conc_10_20_score=conc_1020_sc,
        mom_score=mom_sc,
        day_trade_score=dt_sc,
        conc_5d=c5_pct,
        conc_20d=c20_pct,
        turnaround=ta,
        breadth_5d=breadth_5d,
        dt_vol_pct=dt_vol_pct,
        single_dom_vol_pct=single_dom_vol_pct,
        pct_chg=pct_chg,
    )

    return {
        "code": code,
        "name": name,
        "market": market,
        "anchor_date": anchor_date,
        "score": score,
        "trend_score": trend_sc,
        "trend_wave": wave_sc,
        "trend_conc": conc_1020_sc,
        "momentum_score": mom_sc,
        "day_trade_score": dt_sc,
        "dt_vol_pct": dt_vol_pct,
        "dt_buyers": dt_buyers,
        "single_dom_vol_pct": single_dom_vol_pct,
        "single_dom_broker": single_dom_broker,
        "scenario_id": int(sc.get("id", 0) or 0),
        "scenario_type": sc.get("type", "neutral"),
        "sub_type": sc.get("sub_type", ""),
        "conc_5d": c5_pct,
        "conc_20d": c20_pct,
        "breadth_5d": breadth_5d,
        "wave_20d_ctrl": wave.get("ctrl_20d_pct"),
        "wave_20d_net": wave.get("net_20d"),
        "close": round(float(close_val), 2),
        "pct_chg": round(float(pct_chg), 2),
        "top_buyer": top3_names[0] if top3_names else "",
        "sources": list(sources),
        "score_chg_5d": ta.get("score_chg_5d"),
        "score_chg_10d": ta.get("score_chg_10d"),
        "trend_chg_5d": ta.get("trend_chg_5d"),
        "trend_chg_10d": ta.get("trend_chg_10d"),
        "consec_65": int(ta.get("consec_65", 1 if score >= int(STRATEGY_PARAMS.get("bull_score_min", 65)) else 0) or 0),
        "breakout_score": b_score,
        "breakout_tags": b_tags,
    }


def _try_evaluate_saved_exact_date(
    stock_id: str,
    target_date: str,
    sources: list[str],
    market_map: dict[str, dict],
) -> dict | None:
    """若第一關市場候選股剛好已在自選清單且本地檔已完整更新到今日，直接讀檔加速（採 enable_zscore=False 與純市場新股統一公平口徑）"""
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
        if str(df_p["date"].max()) < target_date:
            return None

        comp = check_chip_completeness(df_p, df_c, df_a, anchor_date=target_date)
        if not comp.get("is_complete"):
            return None

        df_p_s = df_p[df_p["date"].astype(str) <= target_date].reset_index(drop=True)
        df_c_s = df_c[df_c["date"].astype(str) <= target_date].reset_index(drop=True)
        df_a_s = df_a[df_a["date"].astype(str) <= target_date].reset_index(drop=True) if df_a is not None else None
        if df_p_s.empty or str(df_p_s["date"].iloc[-1]) != target_date:
            return None

        tdcc_h = meta.get("tdcc_history", [])
        issued_l = float(meta.get("issued_lots", 0.0) or 0.0)

        res = analyze_main_force(
            df_p_s.tail(1),
            df_c_s.tail(1),
            target_date,
            df_chips_full=df_c_s,
            df_price_full=df_p_s,
            concentrations={},
            df_aux_full=df_a_s,
            tdcc_history=tdcc_h,
            issued_lots=issued_l,
            enable_zscore=False,
            use_locked_score=False,
        )

        sc_obj = res.get("scenario") or {}
        if sc_obj.get("is_incomplete") or sc_obj.get("conviction_score") is None:
            return None
        today_sc = int(round(float(sc_obj["conviction_score"])))
        today_tr = int((sc_obj.get("score_breakdown") or {}).get("trend_total", 0) or 0)

        df_h = None
        try:
            df_h = compute_daily_health_scores(
                df_price_full=df_p_s.tail(75).reset_index(drop=True),
                df_chips_full=df_c_s.tail(75).reset_index(drop=True),
                df_aux_full=df_a_s.tail(75).reset_index(drop=True) if df_a_s is not None else None,
                tdcc_history=tdcc_h,
                issued_lots=issued_l,
                use_locked=False,
            )
        except Exception:
            df_h = None
        turnaround = _extract_turnaround_from_health(df_h, today_sc, today_tr)

        close_v = float(df_p_s.iloc[-1]["close"])
        prev_v = float(df_p_s.iloc[-2]["close"]) if len(df_p_s) >= 2 else close_v
        pct_v = ((close_v - prev_v) / prev_v * 100.0) if prev_v > 0 else 0.0

        info_m = market_map.get(stock_id) or {}
        name = str(meta.get("stock_name", "")).strip() or info_m.get("name", "")
        mkt = str(meta.get("ticker_suffix", "")).strip() or info_m.get("market", ".TW")

        return _pack_rank_item(stock_id, name, mkt, target_date, close_v, pct_v, res, sources, turnaround=turnaround)
    except Exception:
        return None


def _evaluate_candidate_strict_today(
    cand: dict,
    df_price: pd.DataFrame,
    mkt_sbl_maps: dict[str, dict[str, float]],
    tdcc_market_map: dict[str, dict],
    target_date: str,
    mirror: str,
    backup_mirror: str,
) -> tuple[dict | None, dict | None, str]:
    """嚴格針對目標交易日（target_date）執行原版 100 分精算＋10 日起漲轉折評估"""
    code = cand["code"]
    name = cand["name"]
    market = cand["market"]
    session = _get_thread_session()

    if df_price is None or len(df_price) < 20:
        return None, None, "no_price"

    df_p = df_price[df_price["date"].astype(str) <= target_date].sort_values("date").reset_index(drop=True)
    if len(df_p) < 20 or str(df_p["date"].iloc[-1]) != target_date:
        return None, None, "no_price"

    start_dt = str(df_p["date"].iloc[0])
    end_dt = target_date

    brokers_60, ok_mirror, _ = fetch_top_brokers(session, code, start_dt, end_dt, mirror, limit=12, symmetric=True)
    if not brokers_60:
        brokers_60, ok_mirror, _ = fetch_top_brokers(session, code, start_dt, end_dt, backup_mirror, limit=12, symmetric=True)
    active_mirror = ok_mirror or mirror
    b_map = {b["name"]: b for b in brokers_60}

    recent_20_start = str(df_p.tail(20)["date"].iloc[0])
    brokers_20, ok_m2, _ = fetch_top_brokers(session, code, recent_20_start, end_dt, active_mirror, limit=5, symmetric=True)
    if ok_m2:
        active_mirror = ok_m2
    for b in brokers_20:
        if b["name"] not in b_map:
            b_map[b["name"]] = b
    target_brokers = list(b_map.values())
    if not target_brokers:
        return None, None, "no_brokers"

    df_chips = df_p[["date"]].copy()
    with ThreadPoolExecutor(max_workers=3) as ex:
        # 子執行緒不傳入父層 session，改傳 None 讓各 worker 各自使用 Thread-Local Session
        f_margin = ex.submit(_fetch_margin_moneydj_fallback, None, code, start_dt, end_dt, active_mirror)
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
        return None, None, "no_brokers"
    df_chips[pure_cols] = df_chips[pure_cols].fillna(0.0)

    # 嚴格檢核目標交易日分點與融資是否已公布
    today_abs = float(df_chips[pure_cols].iloc[-1].abs().sum())
    if today_abs <= 0 and float(df_p["volume"].iloc[-1]) > 0:
        return None, None, "no_today_broker"
    if df_margin.empty or str(df_margin["date"].max()) < target_date:
        return None, None, "no_today_margin"

    conc = fetch_rolling_concentrations(code, df_p, active_mirror)
    if (conc.get("d5") or {}).get("pct") is None:
        conc_retry = fetch_rolling_concentrations(code, df_p, backup_mirror)
        if (conc_retry.get("d5") or {}).get("pct") is not None:
            conc = conc_retry

    df_aux = df_p[["date"]].copy()
    df_aux = df_aux.merge(df_margin, on="date", how="left")
    df_sbl = _build_sbl_df_for_stock(code, mkt_sbl_maps)
    if not df_sbl.empty:
        df_aux = df_aux.merge(df_sbl, on="date", how="left")
    for k_c, col_c in (("d5", "conc_5d"), ("d10", "conc_10d"), ("d20", "conc_20d")):
        df_aux[col_c] = np.nan
        pct_v = (conc.get(k_c) or {}).get("pct")
        if pct_v is not None:
            df_aux.loc[len(df_aux) - 1, col_c] = pct_v

    tdcc_init = [tdcc_market_map[code]] if code in tdcc_market_map else []

    res = analyze_main_force(
        df_p.tail(1),
        df_chips.tail(1),
        target_date,
        df_chips_full=df_chips,
        df_price_full=df_p,
        concentrations=conc,
        df_aux_full=df_aux,
        tdcc_history=tdcc_init,
        issued_lots=0.0,
        enable_zscore=False,
        use_locked_score=False,
    )

    sc_obj = res.get("scenario") or {}
    if sc_obj.get("is_incomplete") or sc_obj.get("conviction_score") is None:
        missing = (res.get("completeness") or {}).get("missing_items") or ["未知"]
        return None, None, f"incomplete:{'+'.join(missing)}"

    today_sc = int(round(float(sc_obj["conviction_score"])))
    today_tr = int((sc_obj.get("score_breakdown") or {}).get("trend_total", 0) or 0)

    # 以代理歷史集中度補齊過去交易日，計算近 5/10 日總分與中線趨勢轉折斜率
    df_aux_hist = _fill_historical_proxy_conc(df_aux, df_p, df_chips)
    df_h = None
    try:
        df_h = compute_daily_health_scores(
            df_price_full=df_p,
            df_chips_full=df_chips,
            df_aux_full=df_aux_hist,
            tdcc_history=tdcc_init,
            issued_lots=0.0,
            use_locked=False,
        )
    except Exception:
        df_h = None
    turnaround = _extract_turnaround_from_health(df_h, today_sc, today_tr)

    close_v = float(df_p.iloc[-1]["close"])
    prev_v = float(df_p.iloc[-2]["close"]) if len(df_p) >= 2 else close_v
    pct_v = ((close_v - prev_v) / prev_v * 100.0) if prev_v > 0 else 0.0

    item = _pack_rank_item(code, name, market, target_date, close_v, pct_v, res, cand["sources"], turnaround=turnaround)
    if item is None:
        missing = (res.get("completeness") or {}).get("missing_items") or ["未知"]
        return None, None, f"incomplete:{'+'.join(missing)}"

    refine_payload = {
        "code": code,
        "name": name,
        "market": market,
        "anchor_dt": target_date,
        "close_v": close_v,
        "pct_v": pct_v,
        "sources": cand["sources"],
        "df_p_eff": df_p,
        "df_c_eff": df_chips,
        "df_aux": df_aux,
        "conc": conc,
        "tdcc_init": tdcc_init,
        "base_score": today_sc,
        "base_trend": today_tr,
        "turnaround": turnaround,
    }
    return item, refine_payload, "ok"


def _update_history_post10_highs(
    history: dict,
    target_date: str,
    market_map: dict[str, dict],
) -> dict:
    """
    針對歷史榜單（anchor_date < target_date）中尚未鎖定（未滿 10 個交易日）的雙榜個股，
    自動補齊並更新「入榜後 1～10 個交易日」之最高收盤價、最高價、最高價日期、最低價與最新／第 10 日收盤價；
    滿 10 個交易日即鎖定（post10_locked=True），第 11 個交易日起不再變動。
    """
    if not history or not target_date:
        return history

    # 1. 收集所有尚未鎖定之歷史日期與個股清單（並自癒異常鎖定且 post10_high_close 為空之 30 日曆日內紀錄）
    need_tickers: dict[str, str] = {}
    min_hist_date = ""
    open_dates: list[str] = []
    target_dt_obj = datetime.strptime(target_date, "%Y-%m-%d")

    for d_hist, rec in history.items():
        if not isinstance(rec, dict) or d_hist >= target_date:
            continue
        try:
            hist_cal_gap = (target_dt_obj - datetime.strptime(d_hist, "%Y-%m-%d")).days
        except Exception:
            hist_cal_gap = 999
        has_open_item = False
        for board_key in ("top10", "breakout_top10"):
            for it in (rec.get(board_key) or []):
                if not isinstance(it, dict):
                    continue
                has_p10_val = (it.get("post10_high_close") is not None) or (it.get("post10_high") is not None)
                is_finalized = (
                    (it.get("post10_locked") or int(it.get("post10_days", 0) or 0) >= 10)
                    and (has_p10_val or hist_cal_gap > 30)
                )
                if is_finalized:
                    it["post10_locked"] = True
                    it.pop("post10_daily", None)
                    continue
                if it.get("post10_locked") and not has_p10_val:
                    it["post10_locked"] = False
                code = str(it.get("code", "")).strip()
                if not code:
                    continue
                mkt = str(it.get("market") or (market_map.get(code) or {}).get("market") or ".TW")
                need_tickers[code] = mkt
                has_open_item = True
        if has_open_item:
            open_dates.append(d_hist)
            if not min_hist_date or d_hist < min_hist_date:
                min_hist_date = d_hist

    if not need_tickers or not min_hist_date:
        return history

    # 2. 一次批次抓取區間日線（防漏掃日並自動補滿既有歷史榜單 10 日），並準備當日官方 market_map 覆寫 target_date
    yf_by_code: dict[str, dict[str, list[float]]] = {}
    try:
        start_q = (datetime.strptime(min_hist_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        end_q = (datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        ticker_to_code = {f"{c}{m}": c for c, m in need_tickers.items()}
        tickers = list(ticker_to_code.keys())
        raw = yf.download(
            tickers=tickers,
            start=start_q,
            end=end_q,
            group_by="ticker",
            progress=False,
            auto_adjust=False,
            threads=True,
        )
        if raw is not None and not raw.empty:
            single_mode = len(tickers) == 1
            for tk, code in ticker_to_code.items():
                sub = _extract_ticker_df(raw, tk, single_mode)
                if sub is None or sub.empty or "Close" not in sub.columns:
                    continue
                sub = sub.dropna(subset=["Close"]).reset_index()
                if sub.empty:
                    continue
                dt_col = "Date" if "Date" in sub.columns else sub.columns[0]
                dt_strs = pd.to_datetime(sub[dt_col]).dt.strftime("%Y-%m-%d").tolist()
                hi_vals = pd.to_numeric(sub["High"], errors="coerce").tolist() if "High" in sub.columns else []
                lo_vals = pd.to_numeric(sub["Low"], errors="coerce").tolist() if "Low" in sub.columns else []
                cl_vals = pd.to_numeric(sub["Close"], errors="coerce").tolist()
                c_map = yf_by_code.setdefault(code, {})
                for idx_r, d_s in enumerate(dt_strs):
                    if d_s <= min_hist_date or d_s > target_date:
                        continue
                    cl_v = cl_vals[idx_r]
                    if pd.isna(cl_v) or float(cl_v) <= 0:
                        continue
                    hi_v = hi_vals[idx_r] if idx_r < len(hi_vals) and pd.notna(hi_vals[idx_r]) else cl_v
                    lo_v = lo_vals[idx_r] if idx_r < len(lo_vals) and pd.notna(lo_vals[idx_r]) else cl_v
                    c_map[d_s] = [round(float(hi_v), 2), round(float(lo_v), 2), round(float(cl_v), 2)]
    except Exception:
        pass

    official_today: dict[str, list[float]] = {}
    for code in need_tickers:
        info = market_map.get(code)
        if info and float(info.get("close", 0) or 0) > 0:
            cl_o = float(info["close"])
            hi_o = float(info.get("high") or cl_o)
            lo_o = float(info.get("low") or cl_o)
            official_today[code] = [round(hi_o, 2), round(lo_o, 2), round(cl_o, 2)]

    # 彙整全市場實際交易日曆，確保每個歷史榜單嚴格只取後續第 1～10 個交易日（絕不誤收第 11 日）
    all_mkt_dates_set = {d_s for c_m in yf_by_code.values() for d_s in c_m.keys() if d_s <= target_date}
    if official_today:
        all_mkt_dates_set.add(target_date)
    all_mkt_dates = sorted(all_mkt_dates_set)

    for d_hist in open_dates:
        rec = history.get(d_hist)
        if not isinstance(rec, dict):
            continue
        after_dates = [d for d in all_mkt_dates if d_hist < d <= target_date]
        if not after_dates:
            continue

        # 若僅有 target_date 一筆（例如 yf 異常）且距入榜已逾 18 個日曆日，避免把第 11+ 日誤當第 1 日
        cal_gap = (target_dt_obj - datetime.strptime(d_hist, "%Y-%m-%d")).days
        if len(after_dates) == 1 and after_dates[0] == target_date and cal_gap > 18:
            continue

        valid_10_list = after_dates[:10]
        valid_10_set = set(valid_10_list)
        window_complete = (len(after_dates) >= 10)

        for board_key in ("top10", "breakout_top10"):
            for it in (rec.get(board_key) or []):
                if not isinstance(it, dict) or it.get("post10_locked"):
                    continue
                code = str(it.get("code", "")).strip()
                if not code:
                    continue

                # 優先順序：yf 補漏 < 既有官方留存 (prev_daily) < 當日官方報價 (official_today)
                merged: dict[str, list[float]] = {}
                for k_d, v_hlc in (yf_by_code.get(code) or {}).items():
                    if k_d in valid_10_set:
                        merged[k_d] = v_hlc

                prev_daily = it.get("post10_daily")
                if not isinstance(prev_daily, dict):
                    prev_daily = it.get("post5_daily")
                if isinstance(prev_daily, dict):
                    for k_d, v_hlc in prev_daily.items():
                        if k_d in valid_10_set and isinstance(v_hlc, list) and len(v_hlc) >= 3:
                            merged[k_d] = v_hlc[:3]

                if target_date in valid_10_set and code in official_today:
                    merged[target_date] = official_today[code]

                if not merged:
                    # 單次 yf 暫時抓空時保留重試機會，僅在超過 30 日曆日仍完全無報價（如停牌／下市）才鎖定
                    if window_complete and cal_gap > 30:
                        it["post10_locked"] = True
                        it.pop("post10_daily", None)
                    continue

                ordered_days = sorted(merged.keys())[:10]
                best_hi, best_hi_dt = -1.0, ""
                best_hi_close = -1.0
                worst_lo = float("inf")
                for k_d in ordered_days:
                    hi_v, lo_v, cl_v = merged[k_d]
                    if hi_v > best_hi:
                        best_hi = hi_v
                        best_hi_dt = k_d
                    if cl_v > best_hi_close:
                        best_hi_close = cl_v
                    if lo_v < worst_lo:
                        worst_lo = lo_v
                last_close = merged[ordered_days[-1]][2]

                should_lock = (len(ordered_days) >= 10) or (window_complete and (len(ordered_days) >= 6 or cal_gap > 30))
                it["post10_high_close"] = round(float(best_hi_close), 2)
                it["post10_high"] = round(float(best_hi), 2)
                it["post10_high_date"] = best_hi_dt
                it["post10_low"] = round(float(worst_lo), 2)
                it["post10_last_close"] = round(float(last_close), 2)
                it["post10_days"] = 10 if should_lock else len(ordered_days)

                if should_lock:
                    it["post10_locked"] = True
                    it.pop("post10_daily", None)
                else:
                    it["post10_locked"] = False
                    it["post10_daily"] = {k_d: merged[k_d] for k_d in ordered_days}

    return history


def run_market_top10_scan(
    max_candidates: int = 60,
    top_n: int = 10,
    sync_github: bool = True,
    progress_cb=None,
    target_date_override: str | None = None,
) -> dict:
    """
    純市場兩階段漏斗雙榜掃描（保留最近 60 個交易日歷史）：
    - 一次掃描同時產出「🚀 起漲轉折 Top 10（breakout_top10）」與「🔥 強勢鎖碼 Top 10（top10）」
    - 自動鎖定上市與上櫃最新共同交易日 (target_date)，亦支援 target_date_override 精準重掃指定歷史日期
    - 若上市與上櫃最新日期尚未同步，或該交易日籌碼尚未完整公布，回傳 status='no_today_data' 不覆蓋歷史
    """
    t0 = time.time()
    now_tw = _get_tw_now()
    tw_today = now_tw.strftime("%Y-%m-%d")

    override_dt = str(target_date_override or "").strip()
    if override_dt and not re.match(r"^\d{4}-\d{2}-\d{2}$", override_dt):
        override_dt = ""

    def _emit(pct: float, msg: str):
        if callable(progress_cb):
            progress_cb(min(1.0, max(0.0, pct)), msg)

    def _no_today(reason: str, target_dt: str = "") -> dict:
        _emit(1.0, f"暫無法掃描（{reason}）")
        return {
            "status": "no_today_data",
            "today": target_dt or override_dt or tw_today,
            "reason": reason,
            "store": load_market_top10(),
        }

    # --- 1. 取得上市與上櫃盤後報價，並鎖定目標交易日 target_date ---
    if override_dt:
        _emit(0.05, f"第一關：抓取指定重掃日期 {override_dt} 之上市／上櫃盤後報價...")
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_twse = ex.submit(_fetch_twse_daily_all, override_dt, override_dt)
            f_tpex = ex.submit(_fetch_tpex_daily_all, override_dt, override_dt)
            twse_dt, twse_map = f_twse.result()
            tpex_dt, tpex_map = f_tpex.result()

        if not twse_map or not tpex_map or twse_dt != override_dt or tpex_dt != override_dt:
            miss = []
            if not twse_map or twse_dt != override_dt:
                miss.append(f"上市 {override_dt} 盤後報價")
            if not tpex_map or tpex_dt != override_dt:
                miss.append(f"上櫃 {override_dt} 盤後報價")
            return _no_today("查無 " + "、".join(miss) + "（可能為休市日或資料尚未公布）", override_dt)

        target_date = override_dt
        existing_store = load_market_top10()
        existing_hist = existing_store.get("history") or {}
    else:
        _emit(0.05, "第一關：檢查上市／上櫃最新盤後報價日期...")
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_twse = ex.submit(_fetch_twse_daily_all, tw_today)
            f_tpex = ex.submit(_fetch_tpex_daily_all, tw_today)
            twse_dt, twse_map = f_twse.result()
            tpex_dt, tpex_map = f_tpex.result()

        if not twse_map or not tpex_map or not twse_dt or not tpex_dt:
            miss = []
            if not twse_map or not twse_dt:
                miss.append(f"上市盤後報價（最新：{twse_dt or '無'}）")
            if not tpex_map or not tpex_dt:
                miss.append(f"上櫃盤後報價（最新：{tpex_dt or '無'}）")
            return _no_today("缺少 " + "、".join(miss))

        if twse_dt != tpex_dt:
            return _no_today(f"上市（{twse_dt}）與上櫃（{tpex_dt}）最新盤後報價日期尚未同步")

        target_date = twse_dt
        existing_store = load_market_top10()
        existing_hist = existing_store.get("history") or {}

        if (
            target_date != tw_today
            and target_date in existing_hist
            and now_tw.weekday() < 5
            and now_tw.hour >= 14
        ):
            return _no_today(f"今日（{tw_today}）盤後報價尚未公布，最新交易日 {target_date} 已留存", tw_today)

    # 判斷是否為「歷史重掃／補掃」（嚴格早於最近已收盤交易日）以停用無法回溯之 MoneyDJ 5 日主力排行，杜絕未來資料汙染
    if now_tw.weekday() < 5 and now_tw.hour >= 14:
        latest_expected_mkt_dt = tw_today
    else:
        d_chk = now_tw - timedelta(days=1) if now_tw.weekday() < 5 else now_tw
        while d_chk.weekday() >= 5:
            d_chk = d_chk - timedelta(days=1)
        latest_expected_mkt_dt = d_chk.strftime("%Y-%m-%d")
    existing_latest_dt = max(existing_hist.keys()) if existing_hist else ""
    ref_latest_dt = max(latest_expected_mkt_dt, existing_latest_dt) if existing_latest_dt else latest_expected_mkt_dt
    is_historical_scan = bool(override_dt and target_date < ref_latest_dt)

    # --- 2. 檢核 target_date 的上市櫃三大法人及官方借券（最新交易日才同步抓 MoneyDJ 5 日主力，歷史模式停用防未來汙染） ---
    exact_arg = override_dt or None
    if is_historical_scan:
        _emit(0.10, f"第一關（歷史防未來模式）：抓取 {target_date} 上市／上櫃三大法人買超（已停用最新主力5日排行）...")
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_twse_insti = ex.submit(_fetch_twse_insti_net, target_date, exact_arg)
            f_tpex_insti = ex.submit(_fetch_tpex_insti_net, target_date, exact_arg)
            twse_insti_dt, twse_insti = f_twse_insti.result()
            tpex_insti_dt, tpex_insti = f_tpex_insti.result()
        ch_a_twse, ch_a_tpex = [], []
    else:
        _emit(0.10, f"第一關：抓取 {target_date} 上市／上櫃三大法人買超與 MoneyDJ 5 日主力排行...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_twse_insti = ex.submit(_fetch_twse_insti_net, target_date, exact_arg)
            f_tpex_insti = ex.submit(_fetch_tpex_insti_net, target_date, exact_arg)
            f_dj_twse = ex.submit(_fetch_moneydj_5d_main_buy, "0", 25, DJ_MIRRORS[0])
            f_dj_tpex = ex.submit(_fetch_moneydj_5d_main_buy, "1", 15, DJ_MIRRORS[1])

            twse_insti_dt, twse_insti = f_twse_insti.result()
            tpex_insti_dt, tpex_insti = f_tpex_insti.result()
            ch_a_twse = f_dj_twse.result()
            ch_a_tpex = f_dj_tpex.result()

    _emit(0.15, f"第一關：抓取 {target_date} 近 16 日上市／上櫃官方借券餘額...")
    latest_sbl_by_mkt, sbl_by_mkt = _fetch_recent_official_sbl_maps(target_date, 16)

    # 若上市法人與上市櫃借券皆已齊全至 target_date，唯獨上櫃三大法人初次抓取失手，補做一次精準重試
    scan_warnings: list[str] = []
    if (
        (not tpex_insti or tpex_insti_dt != target_date)
        and twse_insti
        and twse_insti_dt == target_date
        and latest_sbl_by_mkt.get(".TW") == target_date
        and latest_sbl_by_mkt.get(".TWO") == target_date
    ):
        time.sleep(0.8)
        retry_dt, retry_map = _fetch_tpex_insti_net(target_date, exact_date=target_date)
        if retry_map and retry_dt == target_date:
            tpex_insti_dt, tpex_insti = retry_dt, retry_map
        else:
            # 盤後借券表均已公布代表上櫃已收盤結算；若櫃買三大法人端點仍暫時異常，降級略過上櫃法人海選通道（不影響第二關 100 分精算）
            tpex_insti = {}
            tpex_insti_dt = target_date
            fb_ch_note = "收紅量值" if is_historical_scan else "主力5日與收紅量值"
            scan_warnings.append(f"上櫃三大法人端點暫時異常，上櫃改以{fb_ch_note}海選")

    miss_chips = []
    if not twse_insti or twse_insti_dt != target_date:
        miss_chips.append(f"上市三大法人（最新：{twse_insti_dt or '無'}）")
    if (not tpex_insti and not scan_warnings) or tpex_insti_dt != target_date:
        miss_chips.append(f"上櫃三大法人（最新：{tpex_insti_dt or '無'}）")
    if latest_sbl_by_mkt.get(".TW") != target_date:
        miss_chips.append(f"上市借券餘額（最新：{latest_sbl_by_mkt.get('.TW') or '無'}）")
    if latest_sbl_by_mkt.get(".TWO") != target_date:
        miss_chips.append(f"上櫃借券餘額（最新：{latest_sbl_by_mkt.get('.TWO') or '無'}）")
    if miss_chips:
        return _no_today(f"{target_date} 尚未公布 " + "、".join(miss_chips), target_date)

    # --- 3. 組裝市場海選池（最新日：主力5日＋法人佔量＋法人金額＋收紅量值；歷史日：停用主力5日並加寬三大官方通道） ---
    market_map = {}
    market_map.update(twse_map)
    market_map.update(tpex_map)

    ch_a_list = ch_a_twse + ch_a_tpex

    # 新增通道「法人佔量」：三大法人買超張數 ÷ 成交張數（限達流動性門檻），抓中小型剛點火起漲股
    twse_ratio_ranked = sorted(
        [
            (c, (twse_insti[c] / 1000.0) / twse_map[c]["volume"])
            for c in twse_insti
            if c in twse_map
            and twse_insti[c] > 0
            and twse_map[c]["volume"] >= 200
            and (twse_map[c]["volume"] >= 500 or twse_map[c]["turnover"] >= 50_000_000)
        ],
        key=lambda x: x[1],
        reverse=True,
    )
    tpex_ratio_ranked = sorted(
        [
            (c, (tpex_insti[c] / 1000.0) / tpex_map[c]["volume"])
            for c in tpex_insti
            if c in tpex_map
            and tpex_insti[c] > 0
            and tpex_map[c]["volume"] >= 200
            and (tpex_map[c]["volume"] >= 500 or tpex_map[c]["turnover"] >= 50_000_000)
        ],
        key=lambda x: x[1],
        reverse=True,
    )
    lim_ratio_twse, lim_ratio_tpex = (26, 18) if is_historical_scan else (18, 12)
    ch_ratio_twse = [c for c, _ in twse_ratio_ranked[:lim_ratio_twse]]
    ch_ratio_tpex = [c for c, _ in tpex_ratio_ranked[:lim_ratio_tpex]]
    ch_ratio_list = ch_ratio_twse + ch_ratio_tpex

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
    lim_b_twse, lim_b_tpex = (22, 14) if is_historical_scan else (16, 10)
    ch_b_twse = [c for c, _ in twse_b_ranked[:lim_b_twse]]
    ch_b_tpex = [c for c, _ in tpex_b_ranked[:lim_b_tpex]]
    ch_b_list = ch_b_twse + ch_b_tpex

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
    lim_c_twse, lim_c_tpex = (16, 12) if is_historical_scan else (12, 8)
    ch_c_twse = [c for c, _ in twse_c_ranked[:lim_c_twse]]
    ch_c_tpex = [c for c, _ in tpex_c_ranked[:lim_c_tpex]]
    ch_c_list = ch_c_twse + ch_c_tpex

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

    _register(ch_a_twse, "主力5日")
    _register(ch_a_tpex, "主力5日")
    _register(ch_ratio_twse, "法人佔量")
    _register(ch_ratio_tpex, "法人佔量")
    _register(ch_b_twse, "法人金額")
    _register(ch_b_tpex, "法人金額")
    _register(ch_c_twse, "收紅量值")
    _register(ch_c_tpex, "收紅量值")

    # 重掃指定歷史日期時，僅在原紀錄非「舊版未防呆重掃」的前提下才保留原榜個股複驗，避免延續先前誤混入未來名單的汙染
    prior_board_codes: list[str] = []
    if override_dt and isinstance(existing_hist.get(override_dt), dict):
        prev_rec = existing_hist[override_dt]
        prev_diag = prev_rec.get("diagnostics") or {}
        prev_is_legacy_contaminated_rescan = bool(
            is_historical_scan
            and prev_diag.get("rescanned")
            and not prev_diag.get("historical_clean_mode")
        )
        if not prev_is_legacy_contaminated_rescan:
            seen_prev: set[str] = set()
            for b_key in ("breakout_top10", "top10"):
                for it_p in (prev_rec.get(b_key) or []):
                    c_p = str((it_p or {}).get("code", "")).strip()
                    if c_p and c_p in market_map and c_p not in seen_prev:
                        seen_prev.add(c_p)
                        prior_board_codes.append(c_p)
                        if c_p not in cand_sources:
                            orig_srcs = [str(s) for s in ((it_p or {}).get("sources") or []) if str(s).strip()]
                            cand_sources[c_p] = orig_srcs or ["原榜複驗"]
                            cand_best_rank[c_p] = 0
    prior_board_set = set(prior_board_codes)

    filtered: list[dict] = []
    for code, tags in cand_sources.items():
        info = market_map[code]
        is_prior = code in prior_board_set
        if not is_prior:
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
            "is_prior": is_prior,
        })

    filtered.sort(key=lambda x: (0 if x["is_prior"] else 1, -x["channel_hits"], x["best_rank"]))
    selected_cands = filtered[:max_candidates]

    ch_stats = {
        "twse_daily": len(twse_map),
        "tpex_daily": len(tpex_map),
        "ch_a": len(ch_a_list),
        "ch_a_twse": len(ch_a_twse),
        "ch_a_tpex": len(ch_a_tpex),
        "ch_ratio": len(ch_ratio_list),
        "ch_ratio_twse": len(ch_ratio_twse),
        "ch_ratio_tpex": len(ch_ratio_tpex),
        "ch_b": len(ch_b_list),
        "ch_b_twse": len(ch_b_twse),
        "ch_b_tpex": len(ch_b_tpex),
        "ch_c": len(ch_c_list),
        "ch_c_twse": len(ch_c_twse),
        "ch_c_tpex": len(ch_c_tpex),
        "after_filter": len(filtered),
        "selected": len(selected_cands),
    }

    # --- 4. 篩出的候選中，若剛好在自選且本地已更新到 target_date 就直接讀檔加速 ---
    raw_saved = [f.split("_")[0] for f in os.listdir(DB_DIR) if f.endswith("_price.csv")] if os.path.exists(DB_DIR) else []
    saved_ids = set(load_stock_order(raw_saved))

    scored_items: dict[str, dict] = {}
    refine_map: dict[str, dict] = {}
    drop_counts: dict[str, int] = {}
    fetch_cands: list[dict] = []

    for cand in selected_cands:
        if cand["code"] in saved_ids:
            reused = _try_evaluate_saved_exact_date(cand["code"], target_date, cand["sources"], market_map)
            if reused is not None:
                scored_items[cand["code"]] = reused
                continue
        fetch_cands.append(cand)

    _emit(0.20, f"第一關篩出 {len(selected_cands)} 檔純市場候選，正在批次取得股價與集保大戶表（基準日 {target_date}）...")
    start_4m = (datetime.strptime(target_date, "%Y-%m-%d") - timedelta(days=115)).strftime("%Y-%m-%d")

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_yf = ex.submit(_fetch_batch_yf_prices, fetch_cands, start_4m, target_date, market_map, target_date)
        f_tdcc = ex.submit(_get_tdcc_market_map, None)
        price_dfs = f_yf.result()
        tdcc_market_map = f_tdcc.result()

    total_fetch = max(1, len(fetch_cands))
    done_cnt = 0
    _emit(0.28, f"第二關：開始精算 {len(fetch_cands)} 檔候選股分點籌碼、集中度與 10 日轉折斜率（基準日 {target_date}）...")

    with ThreadPoolExecutor(max_workers=4) as ex:
        fmap = {}
        for idx, cand in enumerate(fetch_cands):
            mkt = cand["market"]
            mirror = DJ_MIRRORS[idx % len(DJ_MIRRORS)]
            backup_mirror = DJ_MIRRORS[(idx + 3) % len(DJ_MIRRORS)]
            fut = ex.submit(
                _evaluate_candidate_strict_today,
                cand,
                price_dfs.get(cand["code"]),
                sbl_by_mkt.get(mkt, {}),
                tdcc_market_map,
                target_date,
                mirror,
                backup_mirror,
            )
            fmap[fut] = cand

        for fut in as_completed(fmap):
            cand = fmap[fut]
            done_cnt += 1
            pct_now = 0.28 + 0.58 * (done_cnt / total_fetch)
            _emit(pct_now, f"第二關精算中 ({done_cnt}/{len(fetch_cands)})：{cand['code']} {cand['name']}（已成功 {len(scored_items)} 檔）...")
            try:
                item, ref_payload, status_tag = fut.result()
                if item is not None:
                    scored_items[cand["code"]] = item
                    if ref_payload is not None:
                        refine_map[cand["code"]] = ref_payload
                else:
                    drop_counts[status_tag] = drop_counts.get(status_tag, 0) + 1
            except Exception as e:
                k_err = f"err:{type(e).__name__}"
                drop_counts[k_err] = drop_counts.get(k_err, 0) + 1

    # 檢核該交易日上市與上櫃分點籌碼是否皆已公布
    twse_cands_n = sum(1 for c in selected_cands if c["market"] == ".TW")
    tpex_cands_n = sum(1 for c in selected_cands if c["market"] == ".TWO")
    twse_ok_n = sum(1 for x in scored_items.values() if x.get("market") == ".TW")
    tpex_ok_n = sum(1 for x in scored_items.values() if x.get("market") == ".TWO")
    if (twse_cands_n > 0 and twse_ok_n == 0) or (tpex_cands_n > 0 and tpex_ok_n == 0) or not scored_items:
        miss_b = []
        if twse_cands_n > 0 and twse_ok_n == 0:
            miss_b.append("上市分點／融資籌碼")
        if tpex_cands_n > 0 and tpex_ok_n == 0:
            miss_b.append("上櫃分點／融資籌碼")
        drop_diag = "、".join(f"{k}:{v}" for k, v in drop_counts.items())
        diag_suffix = f"（診斷：{drop_diag}）" if drop_diag else ""
        return _no_today(f"{target_date} 尚未公布 " + ("、".join(miss_b) if miss_b else "完整籌碼明細") + diag_suffix, target_date)
    # --- 5. 雙榜前 15 名候選聯集補抓 2 週 TDCC 集保大戶週變化，精修最後 ±4 分 ---
    bull_min_scan = int(STRATEGY_PARAMS.get("bull_score_min", 65))
    min_breadth_scan = float(STRATEGY_PARAMS.get("long_entry_min_breadth", 50.0))

    def _passes_strong_breadth(it: dict) -> bool:
        b5 = it.get("breadth_5d")
        if min_breadth_scan <= 0.0 or b5 is None:
            return True
        return float(b5) >= min_breadth_scan

    def _strong_sort_score(it: dict) -> int:
        # 溫和版重度隔日沖防護：隔沖 ≥12% 排序降權 -8 分，保留真實籌碼總分與紅標警示
        base_sc = int(it.get("score", 0) or 0)
        dt_p = float(it.get("dt_vol_pct", 0.0) or 0.0)
        return base_sc - (8 if dt_p >= 12.0 else 0)

    prelim_strong = sorted(
        [
            x for x in scored_items.values()
            if _passes_strong_breadth(x) and int(x.get("score", 0) or 0) >= (bull_min_scan - 4)
        ],
        key=lambda x: (_strong_sort_score(x), x["score"], x.get("wave_20d_ctrl") or -999, x.get("conc_5d") or -999),
        reverse=True,
    )
    prelim_breakout = sorted(
        [x for x in scored_items.values() if int(x.get("breakout_score", 0) or 0) > 0],
        key=lambda x: (x.get("breakout_score", 0), x["score"], x.get("trend_chg_10d") or -999),
        reverse=True,
    )
    refine_code_set = list(
        dict.fromkeys(
            [x["code"] for x in prelim_strong[:15]] + [x["code"] for x in prelim_breakout[:15]]
        )
    )
    to_refine_codes = [c for c in refine_code_set if c in refine_map]
    if to_refine_codes:
        _emit(0.88, f"精修雙榜前 {len(to_refine_codes)} 名候選股 TDCC 集保大戶週變化...")

        def _refine_one(c_code: str):
            rp = refine_map[c_code]
            sess = _get_thread_session()
            tdcc_anchor = rp["anchor_dt"] if (override_dt and override_dt < tw_today) else None
            hist_2w = _fetch_tdcc_from_qry_stock(sess, c_code, max_weeks=2, anchor_date=tdcc_anchor)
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
                enable_zscore=False,
                use_locked_score=False,
            )
            sc_ref = res_ref.get("scenario") or {}
            if sc_ref.get("is_incomplete") or sc_ref.get("conviction_score") is None:
                return None
            new_sc = int(round(float(sc_ref["conviction_score"])))
            new_tr = int((sc_ref.get("score_breakdown") or {}).get("trend_total", 0) or 0)
            d_sc = new_sc - int(rp.get("base_score", new_sc))
            d_tr = new_tr - int(rp.get("base_trend", new_tr))
            ta_adj = dict(rp.get("turnaround") or {})
            for k_s in ("score_chg_5d", "score_chg_10d"):
                if ta_adj.get(k_s) is not None:
                    ta_adj[k_s] = int(ta_adj[k_s]) + d_sc
            for k_t in ("trend_chg_5d", "trend_chg_10d"):
                if ta_adj.get(k_t) is not None:
                    ta_adj[k_t] = int(ta_adj[k_t]) + d_tr
            if new_sc >= bull_min_scan and int(ta_adj.get("consec_65", 0) or 0) == 0:
                ta_adj["consec_65"] = 1
            elif new_sc < bull_min_scan:
                ta_adj["consec_65"] = 0

            return _pack_rank_item(
                rp["code"], rp["name"], rp["market"], rp["anchor_dt"],
                rp["close_v"], rp["pct_v"], res_ref, rp["sources"], turnaround=ta_adj,
            )

        with ThreadPoolExecutor(max_workers=4) as ex:
            for fut in as_completed([ex.submit(_refine_one, c) for c in to_refine_codes]):
                try:
                    updated_item = fut.result()
                    if updated_item is not None:
                        scored_items[updated_item["code"]] = updated_item
                except Exception:
                    continue

    # --- 6. 同時產出「🔥 強勢鎖碼 Top 10（≥65 且 廣度≥50%）」與「🚀 起漲轉折 Top 10（65～75 且 廣度≥50%）」並合併補齊概念股 ---
    final_strong = sorted(
        [
            x for x in scored_items.values()
            if int(x.get("score", 0) or 0) >= bull_min_scan
            and _passes_strong_breadth(x)
            and int(x.get("scenario_id", 0) or 0) != 4
        ],
        key=lambda x: (_strong_sort_score(x), x["score"], x.get("trend_score", 0), x.get("wave_20d_ctrl") or -999, x.get("conc_5d") or -999),
        reverse=True,
    )
    top_list = [dict(x) for x in final_strong[:top_n]]

    final_breakout = sorted(
        [x for x in scored_items.values() if int(x.get("breakout_score", 0) or 0) > 0],
        key=lambda x: (
            int(x.get("breakout_score", 0) or 0),
            x["score"],
            x.get("trend_chg_10d") if x.get("trend_chg_10d") is not None else -999,
            x.get("wave_20d_ctrl") or -999,
        ),
        reverse=True,
    )
    breakout_list = [dict(x) for x in final_breakout[:top_n]]

    _emit(0.93, "正在為雙榜 Top 10 補齊概念股標籤（MoneyDJ 底稿 ＋ Gemini 精煉）...")
    union_map: dict[str, dict] = {}
    for it in top_list + breakout_list:
        union_map.setdefault(it["code"], dict(it))
    union_enriched, _ = enrich_top10_concepts(list(union_map.values()), upgrade_fallback=True)
    concept_by_code = {it["code"]: list(it.get("concepts") or []) for it in union_enriched}
    for it in top_list:
        it["concepts"] = concept_by_code.get(it["code"], [])
    for it in breakout_list:
        it["concepts"] = concept_by_code.get(it["code"], [])

    day_record = {
        "scan_time": now_tw.strftime("%Y-%m-%d %H:%M"),
        "market_date": target_date,
        "anchor_date": target_date,
        "elapsed_sec": round(time.time() - t0, 1),
        "channel_stats": ch_stats,
        "diagnostics": {
            "selected": len(selected_cands),
            "twse_ok": twse_ok_n,
            "tpex_ok": tpex_ok_n,
            "yf_ok": len(price_dfs),
            "strong_qualified": len(final_strong),
            "breakout_qualified": len(final_breakout),
            "drops": drop_counts,
            "rescanned": bool(override_dt),
            "historical_clean_mode": bool(is_historical_scan),
            "prior_injected": len(prior_board_codes),
            "warnings": scan_warnings,
        },
        "evaluated_count": len(scored_items),
        "top10": top_list,
        "breakout_top10": breakout_list,
    }

    # --- 7. 寫入 60 日滾動歷史檔案（並自動更新歷史榜單「後 10 日最高價」，滿 10 日鎖定） ---
    store = load_market_top10()
    history = dict(store.get("history") or {})
    history[target_date] = day_record
    keep_dates = sorted(history.keys())[-MAX_HISTORY_DAYS:]
    pruned_history = {d: history[d] for d in keep_dates}

    _emit(0.95, "正在更新歷史榜單後 10 日最高價追蹤紀錄（滿 10 日自動鎖定）...")
    if override_dt and target_date < tw_today:
        if now_tw.weekday() >= 5 or now_tw.hour >= 14:
            post10_ref_date = max(keep_dates[-1], tw_today)
        else:
            prev_cal_dt = (now_tw - timedelta(days=1)).strftime("%Y-%m-%d")
            post10_ref_date = max(keep_dates[-1], prev_cal_dt)
        post10_mkt_map = market_map if (post10_ref_date == target_date) else {}
    else:
        post10_ref_date = keep_dates[-1]
        post10_mkt_map = market_map if (post10_ref_date == target_date) else {}
    pruned_history = _update_history_post10_highs(pruned_history, post10_ref_date, post10_mkt_map)

    full_store = {
        "latest_date": keep_dates[-1],
        "history": pruned_history,
        "github_sync": store.get("github_sync", ""),
    }

    with open(TOP10_FILE, "w", encoding="utf-8") as f:
        json.dump(full_store, f, ensure_ascii=False, indent=2)

    is_gha = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if sync_github and not is_gha:
        _emit(0.96, "正在同步雙榜 Top 10 與概念股快取至 GitHub database/...")
        files_to_sync = [(TOP10_FILE, "database/market_top10.json")]
        if os.path.exists(CONCEPT_CACHE_FILE):
            files_to_sync.append((CONCEPT_CACHE_FILE, "database/concept_cache.json"))
        ok_sync, sync_msg = sync_files_to_github_batch(
            files_to_sync,
            commit_message=f"Update market Top 10 dual boards & concepts ({target_date})",
        )
        full_store["github_sync"] = f"✅ {sync_msg}" if ok_sync else f"⚠️ {sync_msg}"
        with open(TOP10_FILE, "w", encoding="utf-8") as f:
            json.dump(full_store, f, ensure_ascii=False, indent=2)

    _emit(1.0, f"雙榜掃描完成（基準日 {target_date}）！耗時 {day_record['elapsed_sec']} 秒")
    return {
        "status": "ok",
        "today": target_date,
        "record": day_record,
        "store": full_store,
    }


if __name__ == "__main__":
    print("[Market Top 10 Scanner] 開始掃描全市場雙榜 Top 10（起漲轉折 ＋ 強勢鎖碼）...", flush=True)
    res = run_market_top10_scan(
        max_candidates=60,
        top_n=10,
        sync_github=False,
        progress_cb=lambda p, m: print(f"  [{int(p * 100):3d}%] {m}", flush=True),
    )
    if res.get("status") != "ok":
        print(f"[Market Top 10 Scanner] 尚無今日資料（{res.get('today')}）：{res.get('reason')}", flush=True)
    else:
        rec = res["record"]
        print(f"[Market Top 10 Scanner] 完成（基準日 {rec['anchor_date']}，共評估 {rec['evaluated_count']} 檔，耗時 {rec['elapsed_sec']} 秒）：", flush=True)
        print("  --- 🚀 起漲轉折 Top 10 ---", flush=True)
        for idx, row in enumerate(rec.get("breakout_top10") or [], 1):
            print(f"  #{idx:2d} {row['code']} {row['name']} | 起漲{row['breakout_score']}分 / 籌碼{row['score']}分 | 標籤: {'/'.join(row.get('breakout_tags') or [])}", flush=True)
        print("  --- 🔥 強勢鎖碼 Top 10 ---", flush=True)
        for idx, row in enumerate(rec.get("top10") or [], 1):
            print(f"  #{idx:2d} {row['code']} {row['name']} | {row['score']}分 ({row['sub_type']}) | 來源: {'/'.join(row['sources'])}", flush=True)
