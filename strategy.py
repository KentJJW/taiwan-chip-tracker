import numpy as np
import pandas as pd

# 知名高頻隔日沖券商分點名單（靜態黑名單；另有動態週轉與反手率偵測）
DAY_TRADE_BROKERS = {
    "凱基-台北",
    "凱基-松山",
    "凱基-站前",
    "凱基-虎尾",
    "凱基-市政",
    "凱基-城中",
    "富邦-建國",
    "富邦-嘉義",
    "富邦-仁愛",
    "元大-土城永寧",
    "元大-竹科",
    "統一-內湖",
    "統一-敦南",
    "群益金鼎-大安",
    "群益金鼎-民權",
    "永豐金-敦南",
    "永豐金-竹北",
    "國票-敦北法人",
    "兆豐-大安",
    "元富-城中",
    "華南永昌-永和",
    "國泰-敦南",
}

# 外資券商分點辨識關鍵字（對應 MoneyDJ 標準分點命名）
FOREIGN_BROKER_KEYWORDS = (
    "美商",
    "港商",
    "新加坡商",
    "瑞銀",
    "高盛",
    "摩根",
    "美林",
    "匯豐",
    "巴黎",
    "花旗",
    "野村",
    "麥格理",
    "大和國泰",
    "德意志",
    "法國興業",
    "瑞士信貸",
    "巴克萊",
)

# 100% 純籌碼策略參數集中管理（趨勢 60% ＋ 動能 40%，已移除投信重複計分）
STRATEGY_PARAMS = {
    # 多空分數預設門檻（主策略為純做多 C3：≥65 且廣度 ≥50% 進[強多≥75且控盤≥5%豁免廣度≥40%] / 連2日 <40 出；≤30 為偏空警戒）
    "bull_score_min": 65,
    "strong_bull_score_min": 70,
    "bear_score_max": 30,
    "long_exit_score": 40,
    "long_entry_min_breadth": 50.0,
    "long_in_confirm_days": 1,
    "long_out_confirm_days": 2,
    "strong_exempt_score": 75,
    "strong_exempt_wave_ctrl": 5.0,
    "strong_exempt_min_breadth": 40.0,
    "short_entry_score": 25,
    "short_exit_score": 45,
    "ma20_zero_buf_pct": 0.15,

    # 滾動視窗、Z-Score 與集保時效門檻
    "wave_lookback_days": 60,
    "zscore_window": 60,
    "z_bull_min": 1.0,
    "z_bear_max": -1.0,
    "tdcc_max_age_days": 14,

    # 全體波段分點合力控盤率門檻（趨勢核心）
    "wave_agg_20d_strong_pct": 4.0,
    "wave_agg_20d_mod_pct": 1.5,
    "wave_agg_20d_mild_pct": 0.3,
    "wave_agg_60d_mod_pct": 1.0,

    # 集中度與前三大波段主力門檻
    "conc_strong_pct": 10.0,
    "conc_mod_pct": 3.0,
    "conc_20d_strong_pct": 8.0,
    "conc_20d_mod_pct": 2.0,
    "conc_10d_strong_pct": 5.0,
    "conc_10d_mod_pct": 1.5,
    "top3_ctrl_strong_pct": 5.0,
    "top3_ctrl_mod_pct": 2.0,
    "top3_min_amount_ntd": 30_000_000.0,

    # 主力分點廣度比（含外資共識）門檻
    "breadth_min_active": 6,
    "breadth_bull_pct": 65.0,
    "breadth_bear_pct": 35.0,
    "breadth_hold_warn_pct": 40.0,
    "breadth_streak_pct": 60.0,
    "breadth_streak_days": 3,
    "foreign_breadth_min_active": 3,
    "foreign_breadth_bull_pct": 70.0,
    "foreign_breadth_bear_pct": 30.0,

    # 信用交易（融資四象限與情境借券）門檻與相對量能防呆
    "credit_vol_ratio_min": 3.0,
    "margin_surge_5d_pct": 5.0,
    "margin_clean_5d_pct": -5.0,
    "margin_dom_buy_ratio": 0.50,
    "margin_quad_bull_breadth": 55.0,
    "margin_quad_clean_breadth": 60.0,
    "margin_quad_bear_breadth": 45.0,
    "sbl_cover_5d_pct": -5.0,
    "sbl_surge_5d_pct": 5.0,
    "short_margin_squeeze_pct": 20.0,

    # 隔日沖動態偵測與當日灌水濾網
    "dt_churn_ratio": 4.0,
    "dt_flip_rate": 0.55,
    "dt_today_vol_warn_pct": 5.0,
    "dt_today_vol_mid_pct": 8.0,
    "dt_today_vol_high_pct": 12.0,

    # 贏家分點獨立事件 20 日回測門檻
    "winner_fwd_days": 20,
    "winner_cooldown_days": 10,
    "winner_min_signals": 3,
    "winner_min_win_rate": 60.0,
    "winner_min_avg_ret": 3.0,
}

# 純籌碼結構 5 大狀態判讀矩陣（100% 撇除技術面均線與漲跌；精簡為 3 欄式真實系統判定規則）
SCENARIO_MATRIX = [
    {
        "id": 1,
        "type": "bull",
        "name": "🔥 1. 波段趨勢強多共振",
        "score_band": "70 ～ 100 分",
        "rule_cond": "<b>總分 ≥ 70</b> 且 <b>中線趨勢 &gt; 0</b>，且未觸發「狀態 4」之任何分歧條件。",
        "action": "籌碼最紮實的主升鎖碼格局；分數未跌破波段出場線（&lt;40）前皆維持偏多視角。",
    },
    {
        "id": 2,
        "type": "bull",
        "name": "📈 2. 偏多吸籌／沉澱區",
        "score_band": "65 ～ 69 分（純做多進場區）",
        "rule_cond": "<b>總分 65 ～ 69</b>，且未觸發「狀態 4」之任何分歧條件（搭配主力廣度 ≥50% 觸發進場；若強多 ≥75 且 20 日控盤 ≥5% 豁免廣度至 ≥40%；出場須連 2 日 &lt;40）。",
        "action": "大資金已偏向集中且尚未過熱；持續觀察趨勢與動能是否擴大進階至強多區（≥70）。",
    },
    {
        "id": 3,
        "type": "neutral",
        "name": "⚪ 3. 籌碼中性／換手觀望",
        "score_band": "31 ～ 64 分",
        "rule_cond": "<b>總分 31 ～ 64</b>，且未觸發「狀態 4（分歧）」或「狀態 5（趨勢重挫）」條件。",
        "action": "多空力道互抵、缺乏明確波段方向；細部對照 41~64 中性整理（60~64 偏多觀察）、31~40 多方出場警戒。",
    },
    {
        "id": 4,
        "type": "neutral",
        "name": "⚡ 4. 籌碼分歧／少數硬撐",
        "score_band": "跨分數帶優先觸發（不限分數）",
        "rule_cond": (
            "<b>符合任一即優先判定（除非已落入狀態 5）：</b><br>"
            "① 趨勢與動能劇烈對沖（兩者皆達 ±8 以上且方向相反）<br>"
            "② 5 日集中度正但主力廣度 ≤ 40%（少數大戶硬撐、多數偷跑）<br>"
            "③ 中線趨勢 ≤ 0 且當日隔日沖佔量 ≥ 8%（扣 ≥6 分）"
        ),
        "action": "表面買盤與全體大戶共識不一致，或中短線拉扯劇烈；須提防撐盤失敗或短線隔日沖回吐賣壓。",
    },
    {
        "id": 5,
        "type": "bear",
        "name": "🟢 5. 波段全面發散（大戶撤退）",
        "score_band": "0 ～ 30 分 ｜ 或 31~44 且趨勢 ≤ -12",
        "rule_cond": (
            "<b>最高空方優先級（符合任一即觸發）：</b><br>"
            "① <b>總分 ≤ 30</b>（極度偏空／嚴禁抄底警戒區）<br>"
            "② <b>總分 &lt; 45 且中線趨勢 ≤ -12</b>（大戶撤退升級警戒）"
        ),
        "action": "波段大資金持續撤離、籌碼明顯不利多方；嚴禁逆勢抄底，須待主力止賣且分數回升再觀察。",
    },
]


def is_foreign_broker(broker_name: str) -> bool:
    """辨識券商分點是否為外資分點"""
    name = str(broker_name or "").strip()
    if not name:
        return False
    return any(kw in name for kw in FOREIGN_BROKER_KEYWORDS)


def compute_rolling_zscore(
    series: pd.Series,
    window: int = 60,
    min_periods: int = 15,
) -> float | None:
    """計算序列最新一筆數值相對於過去 window 期之標準分數 (Z-Score)"""
    if series is None:
        return None
    s_clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(s_clean) < min_periods:
        return None
    sub = s_clean.tail(window).to_numpy(dtype=float)
    std_v = float(np.std(sub))
    if std_v <= 1e-9:
        return 0.0
    return round((float(sub[-1]) - float(np.mean(sub))) / std_v, 2)


def profile_brokers(
    df_price: pd.DataFrame,
    df_chips: pd.DataFrame,
    lookback_days: int = 60,
) -> dict:
    """
    對所有追蹤券商分點（不含「投信」）進行行為畫像：
    - 統計近 1/5/10/20/60 日與今年累計淨買賣超
    - 結合靜態名單與「週轉係數＋隔日反手率」自動標記隔日沖分點
    - 以獨立事件 20 日前瞻報酬回測篩選「🏆 高勝率贏家分點」
    """
    if df_price is None or df_price.empty or df_chips is None or df_chips.empty:
        return {}

    pure_cols = [c for c in df_chips.columns if c not in ("date", "投信")]
    if not pure_cols:
        return {}

    df_p = df_price.sort_values("date").reset_index(drop=True)
    df_m = df_p[["date", "close"]].merge(
        df_chips[["date"] + pure_cols],
        on="date",
        how="left",
    )
    df_m[pure_cols] = df_m[pure_cols].fillna(0.0)

    n = len(df_m)
    close_arr = pd.to_numeric(df_m["close"], errors="coerce").to_numpy(dtype=float)
    vol_arr = (
        pd.to_numeric(df_p["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "volume" in df_p.columns
        else np.zeros(n, dtype=float)
    )

    fwd_days = STRATEGY_PARAMS["winner_fwd_days"]
    cooldown = STRATEGY_PARAMS["winner_cooldown_days"]
    lb_start = max(0, n - lookback_days)
    anchor_year = str(df_m["date"].iloc[-1])[:4] if n >= 1 else ""
    ytd_mask = (
        df_m["date"].astype(str).str.startswith(anchor_year).to_numpy(dtype=bool)
        if anchor_year
        else np.ones(n, dtype=bool)
    )
    if not np.any(ytd_mask):
        ytd_mask = np.ones(n, dtype=bool)

    profiles = {}
    for col in pure_cols:
        arr = pd.to_numeric(df_m[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        arr_lb = arr[lb_start:]

        net_1d = int(round(arr[-1])) if n >= 1 else 0
        net_5d = int(round(arr[-5:].sum())) if n >= 1 else 0
        net_10d = int(round(arr[-10:].sum())) if n >= 1 else 0
        net_20d = int(round(arr[-20:].sum())) if n >= 1 else 0
        net_60d = int(round(arr_lb.sum()))
        net_ytd = int(round(arr[ytd_mask].sum()))

        gross_60d = float(np.abs(arr_lb).sum())
        churn_ratio = round(gross_60d / max(abs(float(net_60d)), 1.0), 2) if gross_60d > 0 else 0.0

        active_days = int((arr_lb != 0).sum())
        buy_days_idx = np.where(arr_lb[:-1] > 0)[0]
        flip_rate = 0.0
        if len(buy_days_idx) >= 5:
            next_vals = arr_lb[buy_days_idx + 1]
            flip_cnt = int((next_vals < 0).sum())
            flip_rate = flip_cnt / len(buy_days_idx)

        is_foreign = is_foreign_broker(col)
        is_static_dt = col in DAY_TRADE_BROKERS
        is_dynamic_dt = (
            (not is_foreign)
            and active_days >= 10
            and churn_ratio >= STRATEGY_PARAMS["dt_churn_ratio"]
            and flip_rate >= STRATEGY_PARAMS["dt_flip_rate"]
        )
        is_day_trader = bool(is_static_dt or is_dynamic_dt)

        win_rate = None
        avg_fwd_ret = None
        buy_signals = 0
        is_winner = False

        if (not is_day_trader) and n > fwd_days + 5:
            pos_vals = arr[arr > 0]
            if len(pos_vals) >= STRATEGY_PARAMS["winner_min_signals"]:
                sig_thresh = max(15.0, float(np.percentile(pos_vals, 65)))
                fwd_rets = []
                last_sig_i = -cooldown - 1
                for i in range(0, n - fwd_days):
                    if i - last_sig_i < cooldown:
                        continue
                    v_i = arr[i]
                    if v_i < sig_thresh:
                        continue
                    if vol_arr[i] > 0 and v_i < 30.0 and (v_i / vol_arr[i] * 100.0) < 0.2:
                        continue
                    c_now = close_arr[i]
                    c_fwd = close_arr[i + fwd_days]
                    if pd.notna(c_now) and pd.notna(c_fwd) and c_now > 0:
                        fwd_rets.append((c_fwd - c_now) / c_now * 100.0)
                        last_sig_i = i

                buy_signals = len(fwd_rets)
                if buy_signals >= STRATEGY_PARAMS["winner_min_signals"]:
                    wins = sum(1 for r in fwd_rets if r > 0)
                    win_rate = round(wins / buy_signals * 100.0, 1)
                    avg_fwd_ret = round(float(np.mean(fwd_rets)), 2)
                    if (
                        win_rate >= STRATEGY_PARAMS["winner_min_win_rate"]
                        and avg_fwd_ret >= STRATEGY_PARAMS["winner_min_avg_ret"]
                    ):
                        is_winner = True

        tags = []
        if is_day_trader:
            tags.append("⚡ 隔日沖")
        if is_winner:
            tags.append("🏆 贏家")
        if is_foreign:
            tags.append("🌐 外資")

        profiles[col] = {
            "name": col,
            "net_1d": net_1d,
            "net_5d": net_5d,
            "net_10d": net_10d,
            "net_20d": net_20d,
            "net_60d": net_60d,
            "net_ytd": net_ytd,
            "churn_ratio": churn_ratio,
            "flip_rate": round(flip_rate, 2),
            "is_foreign": is_foreign,
            "is_day_trader": is_day_trader,
            "is_winner": is_winner,
            "win_rate": win_rate,
            "avg_fwd_ret": avg_fwd_ret,
            "buy_signals": buy_signals,
            "tags": tags,
        }

    return profiles


def select_wave_main_forces(
    profiles: dict,
    top_n: int = 3,
    exclude_day_traders: bool = True,
) -> tuple[list[str], list[str]]:
    """依近 60 日累計淨買超挑選前 top_n 大波段主力，並回傳被濾除的隔日沖分點名單"""
    if not profiles:
        return [], []

    sorted_pos = sorted(
        [v for v in profiles.values() if v.get("net_60d", 0) > 0],
        key=lambda x: x["net_60d"],
        reverse=True,
    )

    top_names = []
    filtered_dt = []
    for item in sorted_pos:
        if exclude_day_traders and item.get("is_day_trader"):
            filtered_dt.append(item["name"])
            continue
        top_names.append(item["name"])
        if len(top_names) >= top_n:
            break

    return top_names, filtered_dt


def compute_wave_aggregate(
    df_price_full: pd.DataFrame,
    df_chips_full: pd.DataFrame,
    profiles: dict | None = None,
) -> dict | None:
    """計算全體波段分點合力（排除隔日沖與投信，涵蓋買賣兩端所有追蹤核心分點）"""
    if df_price_full is None or df_price_full.empty or df_chips_full is None or df_chips_full.empty:
        return None

    pure_cols = [c for c in df_chips_full.columns if c not in ("date", "投信")]
    if not pure_cols:
        return None

    if profiles:
        wave_cols = [c for c in pure_cols if not profiles.get(c, {}).get("is_day_trader", c in DAY_TRADE_BROKERS)]
    else:
        wave_cols = [c for c in pure_cols if c not in DAY_TRADE_BROKERS]
    if not wave_cols:
        wave_cols = pure_cols

    df_p = df_price_full.sort_values("date").reset_index(drop=True)
    df_m = df_p[["date", "volume"]].merge(
        df_chips_full[["date"] + wave_cols],
        on="date",
        how="left",
    )
    df_m[wave_cols] = df_m[wave_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    vol_s = pd.to_numeric(df_m["volume"], errors="coerce").fillna(0.0)

    agg_daily = df_m[wave_cols].sum(axis=1)
    cum_s = agg_daily.cumsum()
    cum_ma20_s = cum_s.rolling(20, min_periods=5).mean()

    net_1d = int(round(float(agg_daily.iloc[-1])))
    net_5d = int(round(float(agg_daily.tail(5).sum())))
    net_10d = int(round(float(agg_daily.tail(10).sum())))
    net_20d = int(round(float(agg_daily.tail(20).sum())))
    net_60d = int(round(float(agg_daily.tail(60).sum())))

    vol_5d = float(vol_s.tail(5).sum())
    vol_20d = float(vol_s.tail(20).sum())
    vol_60d = float(vol_s.tail(60).sum())

    ctrl_5d_pct = round(net_5d / vol_5d * 100.0, 2) if vol_5d > 0 else 0.0
    ctrl_20d_pct = round(net_20d / vol_20d * 100.0, 2) if vol_20d > 0 else 0.0
    ctrl_60d_pct = round(net_60d / vol_60d * 100.0, 2) if vol_60d > 0 else 0.0

    roll_20_net = agg_daily.rolling(20, min_periods=10).sum()
    roll_20_vol = vol_s.rolling(20, min_periods=10).sum().replace(0, np.nan)
    roll_20_ctrl = (roll_20_net / roll_20_vol) * 100.0
    ctrl_20d_z = compute_rolling_zscore(roll_20_ctrl, window=STRATEGY_PARAMS["zscore_window"], min_periods=15)

    cum_now = float(cum_s.iloc[-1])
    cum_ma20 = float(cum_ma20_s.iloc[-1]) if pd.notna(cum_ma20_s.iloc[-1]) else cum_now
    ma_buf_pct = float(STRATEGY_PARAMS.get("ma20_zero_buf_pct", 0.15))
    buf_lots = (vol_20d * ma_buf_pct / 100.0) if (vol_20d > 0 and ma_buf_pct > 0) else 1e-6
    if cum_now > cum_ma20 + buf_lots:
        cum_above_ma20 = True
    elif cum_now < cum_ma20 - buf_lots:
        cum_above_ma20 = False
    else:
        cum_above_ma20 = None
    cum_diff_20d_pct = round((cum_now - cum_ma20) / vol_20d * 100.0, 4) if vol_20d > 0 else 0.0

    return {
        "wave_broker_names": wave_cols,
        "broker_count": len(wave_cols),
        "net_1d": net_1d,
        "net_5d": net_5d,
        "net_10d": net_10d,
        "net_20d": net_20d,
        "net_60d": net_60d,
        "vol_20d": round(vol_20d, 1),
        "ctrl_5d_pct": ctrl_5d_pct,
        "ctrl_20d_pct": ctrl_20d_pct,
        "ctrl_60d_pct": ctrl_60d_pct,
        "ctrl_20d_z": ctrl_20d_z,
        "cum_now": int(round(cum_now)),
        "cum_ma20": int(round(cum_ma20)),
        "cum_above_ma20": cum_above_ma20,
        "cum_diff_20d_pct": cum_diff_20d_pct,
    }


def compute_broker_breadth(
    df_chips_full: pd.DataFrame,
    profiles: dict | None = None,
    lookback_days: int = 5,
) -> dict | None:
    """計算主力分點廣度比（含外資分點共識度）"""
    if df_chips_full is None or df_chips_full.empty:
        return None

    pure_cols = [c for c in df_chips_full.columns if c not in ("date", "投信")]
    if not pure_cols:
        return None

    if profiles:
        wave_cols = [c for c in pure_cols if not profiles.get(c, {}).get("is_day_trader", c in DAY_TRADE_BROKERS)]
    else:
        wave_cols = [c for c in pure_cols if c not in DAY_TRADE_BROKERS]
    if not wave_cols:
        wave_cols = pure_cols

    foreign_cols = [c for c in wave_cols if is_foreign_broker(c)]
    mat = df_chips_full[wave_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if mat.shape[0] == 0:
        return None

    sum_5d = mat[-lookback_days:].sum(axis=0)
    buy_5d = int((sum_5d > 0).sum())
    sell_5d = int((sum_5d < 0).sum())
    active_5d = buy_5d + sell_5d
    breadth_5d = round(buy_5d / active_5d * 100.0, 1) if active_5d > 0 else None

    day_1 = mat[-1]
    buy_1d = int((day_1 > 0).sum())
    sell_1d = int((day_1 < 0).sum())
    active_1d = buy_1d + sell_1d
    breadth_1d = round(buy_1d / active_1d * 100.0, 1) if active_1d > 0 else None

    f_buy_5d = f_sell_5d = f_active_5d = 0
    f_breadth_5d = None
    if foreign_cols:
        f_idx = [wave_cols.index(c) for c in foreign_cols]
        f_sum_5d = sum_5d[f_idx]
        f_buy_5d = int((f_sum_5d > 0).sum())
        f_sell_5d = int((f_sum_5d < 0).sum())
        f_active_5d = f_buy_5d + f_sell_5d
        if f_active_5d > 0:
            f_breadth_5d = round(f_buy_5d / f_active_5d * 100.0, 1)

    high_thresh = STRATEGY_PARAMS["breadth_streak_pct"]
    low_thresh = 100.0 - high_thresh
    high_streak = 0
    low_streak = 0

    for row in mat[::-1]:
        b_i = int((row > 0).sum())
        s_i = int((row < 0).sum())
        a_i = b_i + s_i
        if a_i < 4:
            break
        if (b_i / a_i * 100.0) >= high_thresh:
            high_streak += 1
        else:
            break

    for row in mat[::-1]:
        b_i = int((row > 0).sum())
        s_i = int((row < 0).sum())
        a_i = b_i + s_i
        if a_i < 4:
            break
        if (b_i / a_i * 100.0) <= low_thresh:
            low_streak += 1
        else:
            break

    return {
        "breadth_5d": breadth_5d,
        "buy_5d": buy_5d,
        "sell_5d": sell_5d,
        "active_5d": active_5d,
        "breadth_1d": breadth_1d,
        "buy_1d": buy_1d,
        "sell_1d": sell_1d,
        "active_1d": active_1d,
        "foreign_breadth_5d": f_breadth_5d,
        "foreign_buy_5d": f_buy_5d,
        "foreign_sell_5d": f_sell_5d,
        "foreign_active_5d": f_active_5d,
        "high_streak": high_streak,
        "low_streak": low_streak,
        "total_wave_brokers": len(wave_cols),
    }


def evaluate_trust_phase(trust_info: dict) -> dict:
    """
    方案二「權責分離」判定投信狀態（供獨立追蹤列視覺呈現，不重複計入籌碼總分）：
    - 左標籤 (tier_label)：只顯示客觀持股水位，不帶方向預設立場
    - 右標籤 (momentum)：綜合近 20 日波段、近 5 日與連買賣天數判定真實動向，
      僅於水位 0.5%～5% 且 5 日／20 日同步買超時才標記「認養加碼中」
    """
    if not isinstance(trust_info, dict):
        return {"tier_label": "", "tier_level": "info", "momentum": "", "momentum_level": "info"}

    streak = int(trust_info.get("streak", 0) or 0)
    d5 = int(trust_info.get("d5", 0) or 0)
    d20 = int(trust_info.get("d20", 0) or 0)
    hold_pct = trust_info.get("holding_pct")

    tier_label = ""
    tier_level = "info"
    if hold_pct is not None:
        if hold_pct >= 10.0:
            tier_label = f"⚠️ 高水位警戒 ({hold_pct:.2f}%)"
            tier_level = "warn"
        elif hold_pct > 5.0:
            tier_label = f"中高水位 ({hold_pct:.2f}%)"
        elif hold_pct >= 0.5:
            tier_label = f"中低水位 ({hold_pct:.2f}%)"
        else:
            tier_label = f"低水位 ({hold_pct:.2f}%)"

    is_sweet_spot = (hold_pct is not None) and (0.5 <= hold_pct <= 5.0)
    is_high_tier = (hold_pct is not None) and (hold_pct >= 10.0)

    if d20 > 0 and d5 > 0:
        if is_sweet_spot:
            if streak >= 3:
                momentum = f"🎯 認養加碼中（連買 {streak} 日）"
            elif streak >= 1:
                momentum = "🎯 認養加碼中"
            else:
                momentum = "🎯 認養加碼（今日小調）"
        else:
            if streak >= 3:
                momentum = f"波段加碼（連買 {streak} 日）"
            elif streak >= 1:
                momentum = "波段偏多加碼"
            else:
                momentum = "波段偏多（今日小調）"
        momentum_level = "bull"
    elif d20 < 0 and d5 < 0:
        tag_action = "結帳調節" if is_high_tier else "調節中"
        if streak <= -3:
            momentum = f"連賣 {abs(streak)} 日{tag_action}"
        elif streak <= -1:
            momentum = f"波段{tag_action}"
        elif streak >= 1:
            momentum = f"波段{tag_action}（今日小幅回補）"
        else:
            momentum = f"波段{tag_action}"
        momentum_level = "bear"
    elif d20 < 0 and d5 > 0:
        if streak >= 3:
            momentum = f"止賣轉買（連買 {streak} 日）"
            momentum_level = "bull"
        else:
            momentum = "🔄 止賣轉買觀察"
            momentum_level = "info"
    elif d20 > 0 and d5 < 0:
        if streak <= -3:
            momentum = f"波段轉賣（連賣 {abs(streak)} 日）"
        else:
            momentum = "短線獲利調節"
        momentum_level = "bear"
    else:
        if streak >= 3:
            momentum = f"連買 {streak} 日"
            momentum_level = "bull"
        elif streak <= -3:
            momentum = f"連賣 {abs(streak)} 日"
            momentum_level = "bear"
        elif d5 > 0:
            momentum = "近 5 日偏多小買"
            momentum_level = "bull"
        elif d5 < 0:
            momentum = "近 5 日偏空小賣"
            momentum_level = "bear"
        else:
            momentum = "短線觀望"
            momentum_level = "info"

    return {
        "tier_label": tier_label,
        "tier_level": tier_level,
        "momentum": momentum,
        "momentum_level": momentum_level,
    }


def evaluate_divergence_alert(
    price_5d_pct: float,
    top3_5d: int,
    top3_5d_ctrl_pct: float,
    latest_close: float,
    top3_5d_amount_ntd: float = 0.0,
    top3_5d_ctrl_z: float | None = None,
    conc_5d: float | None = None,
    trust_info: dict | None = None,
    margin_info: dict | None = None,
    sbl_info: dict | None = None,
    wave_agg_info: dict | None = None,
    price_1d_pct: float = 0.0,
    conviction_score: int | None = None,
    top3_1d: int | None = None,
    day_trade_info: dict | None = None,
) -> dict | None:
    """當日即時價量籌碼背離防呆標籤（已移除滯後的 5 日規則，不介入純籌碼健康分數計算）"""
    _ = (
        price_5d_pct,
        top3_5d,
        top3_5d_ctrl_pct,
        latest_close,
        top3_5d_amount_ntd,
        top3_5d_ctrl_z,
        trust_info,
        margin_info,
        sbl_info,
    )
    p = STRATEGY_PARAMS

    agg_1d = wave_agg_info.get("net_1d") if isinstance(wave_agg_info, dict) else None
    dt_vol_pct = float((day_trade_info or {}).get("dt_vol_pct", 0.0) or 0.0)
    dt_buyers = (day_trade_info or {}).get("dt_buyers") or []

    # 1. 當日急拉但籌碼偏空／主力倒貨／隔日沖灌水（誘多出貨警訊）
    if price_1d_pct >= 3.0 and conviction_score is not None and conviction_score <= 40:
        trap_reasons = []
        has_main_sell = False
        has_dt_trap = False
        if top3_1d is not None and top3_1d < 0:
            trap_reasons.append(f"三大波段主力趁拉高倒貨 {top3_1d:+,} 張")
            has_main_sell = True
        if agg_1d is not None and agg_1d < 0:
            trap_reasons.append(f"全體波段分點同步賣超 {agg_1d:+,} 張")
            has_main_sell = True
        if dt_vol_pct >= p["dt_today_vol_warn_pct"]:
            dt_who = f"（{'、'.join(dt_buyers[:2])}）" if dt_buyers else ""
            trap_reasons.append(f"隔日沖買超佔量 {dt_vol_pct:.1f}%{dt_who}")
            has_dt_trap = True

        if trap_reasons or conviction_score <= p["bear_score_max"]:
            reason_txt = "；".join(trap_reasons) if trap_reasons else "中線波段分點仍處發散撤離狀態"
            if has_dt_trap and has_main_sell:
                div_title = "⚠️ 急拉籌碼背離（主力調節／隔日沖拉抬）"
            elif has_dt_trap:
                div_title = "⚠️ 急拉籌碼背離（隔日沖拉抬）"
            else:
                div_title = "⚠️ 急拉籌碼背離（價漲主力調節）"
            return {
                "type": "warn",
                "title": div_title,
                "desc": (
                    f"當日股價大漲 {price_1d_pct:+.2f}%，但籌碼健康分數僅 {conviction_score} 分（{reason_txt}）。"
                    "<br>屬短線拉抬但波段大戶趁機調節結構，須嚴防隔日開高倒貨與追高套牢風險。"
                ),
            }

    # 2. 當日急殺但籌碼偏多／主力逆勢護盤（壓低吸籌警訊）
    if price_1d_pct <= -2.5 and conviction_score is not None and conviction_score >= p["bull_score_min"]:
        dip_reasons = []
        if top3_1d is not None and top3_1d > 0:
            dip_reasons.append(f"三大波段主力逆勢買超 {top3_1d:+,} 張")
        if agg_1d is not None and agg_1d > 0:
            dip_reasons.append(f"全體波段分點同步承接 {agg_1d:+,} 張")
        if conc_5d is not None and conc_5d >= p["conc_mod_pct"]:
            dip_reasons.append(f"5 日集中度維持 {conc_5d:+.2f}%")

        if dip_reasons:
            return {
                "type": "bull",
                "title": "🧲 急殺籌碼護盤（主力壓低吸籌）",
                "desc": (
                    f"當日股價回檔 {price_1d_pct:+.2f}%，但籌碼健康分數維持 {conviction_score} 分（{'；'.join(dip_reasons)}）。"
                    "<br>代表波段大資金逢低承接、並未隨殺盤撤退，可觀察洗盤後止穩力道。"
                ),
            }

    return None


def evaluate_chip_scenario(
    top3_5d: int,
    top3_5d_ctrl_pct: float,
    latest_close: float,
    conc: dict,
    top3_5d_amount_ntd: float = 0.0,
    top3_5d_ctrl_z: float | None = None,
    top3_5d_float_pct: float | None = None,
    trust_info: dict | None = None,
    breadth_info: dict | None = None,
    broker_diff_info: dict | None = None,
    margin_info: dict | None = None,
    sbl_info: dict | None = None,
    tdcc_info: dict | None = None,
    day_trade_info: dict | None = None,
    vol_5d: float = 0.0,
    domestic_top_buy_5d: int = 0,
    wave_agg_info: dict | None = None,
) -> dict:
    """
    100% 純籌碼「趨勢 (60%) ＋ 動能 (40%)」雙層健康評分引擎（基準 50 分，總分 0～100）：
    一、中線趨勢面 (±30 分，佔 60%)：
        1. 全體波段分點合力趨勢 (±16)：20日控盤率/Z-Score (±10) ＋ 累計庫存相對20日均線 (±3) ＋ 60日斜率 (±3)
        2. 中線集中度 10/20日 (±10)：20日集中度 (±6) ＋ 10日集中度 (±4)
        3. TDCC 集保大戶週變化 (±4)：附 14 天過期保護
    二、短線動能面 (±20 分，佔 40%)：
        4. 短線集中度與廣度 (±6)：5日集中度 (±2) ＋ 主力分點廣度比含外資共識 (±4)
        5. 信用交易與情境借券 (±14)：融資四象限 (±7) ＋ 情境修正借券賣出 (±7)
    三、當日隔日沖灌水濾網：僅中線趨勢 ≤ 0 時扣分 0 ～ -10 分（中線偏多時僅亮黃色警示不扣分）
    """
    _ = (latest_close, trust_info, broker_diff_info, vol_5d, top3_5d_amount_ntd, top3_5d_float_pct)
    p = STRATEGY_PARAMS
    badges = []

    c5 = (conc or {}).get("d5", {}).get("pct")
    c5_z = (conc or {}).get("d5", {}).get("z_score")
    c10 = (conc or {}).get("d10", {}).get("pct")
    c20 = (conc or {}).get("d20", {}).get("pct")

    # =========================================================
    # 一、中線趨勢面 (±30 分，佔 60%)
    # =========================================================
    trend_wave_score = 0
    wave_20d_net = None
    wave_20d_ctrl = None
    wave_above_ma20 = None

    if isinstance(wave_agg_info, dict):
        wave_20d_net = int(wave_agg_info.get("net_20d", 0) or 0)
        wave_20d_ctrl = float(wave_agg_info.get("ctrl_20d_pct", 0.0) or 0.0)
        wave_60d_ctrl = float(wave_agg_info.get("ctrl_60d_pct", 0.0) or 0.0)
        wave_above_ma20 = wave_agg_info.get("cum_above_ma20")

        # 平滑線性計分（消除單一門檻跨線跳 6 分懸崖）：20日控盤 (±10) ＋ 庫存均線偏離 (±3) ＋ 60日斜率 (±3)
        lw20 = max(-10.0, min(10.0, wave_20d_ctrl / float(p["wave_agg_20d_strong_pct"]) * 10.0))
        cum_diff_pct = wave_agg_info.get("cum_diff_20d_pct")
        if cum_diff_pct is not None:
            lma = max(-3.0, min(3.0, float(cum_diff_pct) / 0.5 * 3.0))
        else:
            v20_w = float(wave_agg_info.get("vol_20d", 0.0) or 0.0)
            if v20_w > 0 and ("cum_now" in wave_agg_info) and ("cum_ma20" in wave_agg_info):
                lma = max(-3.0, min(3.0, (float(wave_agg_info["cum_now"]) - float(wave_agg_info["cum_ma20"])) / (v20_w * 0.005) * 3.0))
            else:
                lma = 3.0 if wave_above_ma20 is True else (-3.0 if wave_above_ma20 is False else 0.0)
        lw60 = max(-3.0, min(3.0, wave_60d_ctrl / 1.5 * 3.0))
        trend_wave_score = int(round(max(-16.0, min(16.0, lw20 + lma + lw60))))

        if trend_wave_score >= 11:
            badges.append({
                "label": f"🌊 波段合力強多 (20日 {wave_20d_ctrl:+.1f}%)",
                "level": "bull",
                "detail": f"全體波段分點近 20 日合計 {wave_20d_net:+,} 張（控盤 {wave_20d_ctrl:+.1f}%），累計庫存站穩 20 日均線上方。",
            })
        elif trend_wave_score <= -11:
            badges.append({
                "label": f"🌊 波段合力急撤 (20日 {wave_20d_ctrl:+.1f}%)",
                "level": "bear",
                "detail": f"全體波段分點近 20 日合計 {wave_20d_net:+,} 張（控盤 {wave_20d_ctrl:+.1f}%），累計庫存跌破 20 日均線向下。",
            })
    else:
        if top3_5d > 0 and top3_5d_ctrl_pct >= p["top3_ctrl_strong_pct"]:
            trend_wave_score = 12
        elif top3_5d > 0 and top3_5d_ctrl_pct >= p["top3_ctrl_mod_pct"]:
            trend_wave_score = 6
        elif top3_5d < 0 and top3_5d_ctrl_pct <= -p["top3_ctrl_strong_pct"]:
            trend_wave_score = -12
        elif top3_5d < 0 and top3_5d_ctrl_pct <= -p["top3_ctrl_mod_pct"]:
            trend_wave_score = -6

    trend_wave_score = max(-16, min(16, trend_wave_score))

    # 1B. 中線集中度 10日／20日 (±10 分｜平滑線性計分)
    lc20 = max(-6.0, min(6.0, float(c20) / float(p["conc_20d_strong_pct"]) * 6.0)) if c20 is not None else 0.0
    lc10 = max(-4.0, min(4.0, float(c10) / float(p["conc_10d_strong_pct"]) * 4.0)) if c10 is not None else 0.0
    trend_conc_score = int(round(max(-10.0, min(10.0, lc20 + lc10))))

    if c5 is not None and c10 is not None and c20 is not None:
        if c5 > 0 and c10 > 0 and c20 > 0:
            badges.append({
                "label": "🔥 多週期集中共振",
                "level": "bull",
                "detail": f"全市場 5/10/20 日集中度同步為正（{c5:+.1f}% / {c10:+.1f}% / {c20:+.1f}%）。",
            })
        elif c5 < 0 and c10 < 0 and c20 < 0:
            badges.append({
                "label": "📉 多週期連續發散",
                "level": "bear",
                "detail": f"全市場 5/10/20 日集中度同步為負（{c5:+.1f}% / {c10:+.1f}% / {c20:+.1f}%）。",
            })

    trend_conc_score = max(-10, min(10, trend_conc_score))

    # 1C. TDCC 集保大戶週變化 (±4 分｜超過 14 天未更新則過期歸零)
    tdcc_score = 0
    if isinstance(tdcc_info, dict):
        age_days = tdcc_info.get("age_days")
        max_tdcc_age = int(p.get("tdcc_max_age_days", 14))
        is_tdcc_stale = bool(tdcc_info.get("is_stale", False)) or (
            age_days is not None and int(age_days) > max_tdcc_age
        )

        if not is_tdcc_stale:
            w1000_chg = tdcc_info.get("whale_1000_chg_1w")
            w400_chg = tdcc_info.get("whale_400_chg_1w")
            h_chg = tdcc_info.get("holders_chg_1w")

            if w1000_chg is not None:
                if w1000_chg >= 0.5 and (h_chg is None or h_chg < 0):
                    tdcc_score = 4
                    badges.append({
                        "label": f"🐋 集保大戶強吸 (+{w1000_chg:.2f}%)",
                        "level": "bull",
                        "detail": "千張大戶持股比率單週大增且總股東人數減少，歸戶籌碼強烈集中。",
                    })
                elif w1000_chg >= 0.2 and (h_chg is None or h_chg < 0):
                    tdcc_score = 3
                    badges.append({
                        "label": f"🐋 集保大戶增持 (+{w1000_chg:.2f}%)",
                        "level": "bull",
                        "detail": "千張大戶比率上升且散戶總人數減少，確認籌碼往大戶集中。",
                    })
                elif w1000_chg >= 0.2 or (w400_chg is not None and w400_chg >= 0.3 and (h_chg is not None and h_chg < 0)):
                    tdcc_score = 1
                elif w1000_chg <= -0.5 and (h_chg is None or h_chg > 0):
                    tdcc_score = -4
                    badges.append({
                        "label": f"⚠️ 集保大戶大減 ({w1000_chg:+.2f}%)",
                        "level": "bear",
                        "detail": "千張大戶比率單週顯著下滑且股東人數增加，歸戶籌碼明顯發散。",
                    })
                elif w1000_chg <= -0.2 and (h_chg is None or h_chg > 0):
                    tdcc_score = -3
                    badges.append({
                        "label": f"⚠️ 集保大戶流出 ({w1000_chg:+.2f}%)",
                        "level": "bear",
                        "detail": "千張大戶比率下滑且總股東人數增加。",
                    })
                elif w1000_chg <= -0.2 or (w400_chg is not None and w400_chg <= -0.3 and (h_chg is not None and h_chg > 0)):
                    tdcc_score = -1

    tdcc_score = max(-4, min(4, tdcc_score))
    trend_score = max(-30, min(30, trend_wave_score + trend_conc_score + tdcc_score))

    # =========================================================
    # 二、短線動能面 (±20 分，佔 40%｜5日/廣度 ±6 ＋ 資/借 ±14)
    # =========================================================
    conc5_score = 0
    if c5 is not None:
        is_c5_strong_bull = (c5 >= p["conc_strong_pct"]) or (c5 > 0 and c5_z is not None and c5_z >= p["z_bull_min"])
        is_c5_strong_bear = (c5 <= -p["conc_strong_pct"]) or (c5 < 0 and c5_z is not None and c5_z <= p["z_bear_max"])
        if is_c5_strong_bull:
            conc5_score = 2
        elif c5 >= p["conc_mod_pct"]:
            conc5_score = 1
        elif is_c5_strong_bear:
            conc5_score = -2
        elif c5 <= -p["conc_mod_pct"]:
            conc5_score = -1

    breadth_score = 0
    few_holding_up = False
    breadth_valid = False
    b5_pct = None

    if isinstance(breadth_info, dict):
        b5_pct = breadth_info.get("breadth_5d")
        active_5d = int(breadth_info.get("active_5d", 0) or 0)
        buy_5d = int(breadth_info.get("buy_5d", 0) or 0)
        sell_5d = int(breadth_info.get("sell_5d", 0) or 0)
        f5_pct = breadth_info.get("foreign_breadth_5d")
        f5_active = int(breadth_info.get("foreign_active_5d", 0) or 0)
        f5_buy = int(breadth_info.get("foreign_buy_5d", 0) or 0)
        f5_sell = int(breadth_info.get("foreign_sell_5d", 0) or 0)
        high_streak = int(breadth_info.get("high_streak", 0) or 0)

        if b5_pct is not None and active_5d >= p["breadth_min_active"]:
            breadth_valid = True
            has_foreign_bull = (f5_pct is not None and f5_active >= p["foreign_breadth_min_active"] and f5_pct >= p["foreign_breadth_bull_pct"])
            has_foreign_bear = (f5_pct is not None and f5_active >= p["foreign_breadth_min_active"] and f5_pct <= p["foreign_breadth_bear_pct"])

            if c5 is not None and c5 > 0:
                if b5_pct >= p["breadth_bull_pct"]:
                    breadth_score += 3
                    badges.append({
                        "label": f"🧭 主力共識 ({b5_pct:.0f}%)",
                        "level": "bull",
                        "detail": f"近 5 日波段分點 {buy_5d} 買 / {sell_5d} 賣，多數大戶方向一致偏多。",
                    })
                    if has_foreign_bull:
                        breadth_score += 1
                        badges.append({
                            "label": f"🌐 外資齊買 ({f5_buy}買/{f5_sell}賣)",
                            "level": "bull",
                            "detail": f"近 5 日外資分點共識度達 {f5_pct:.0f}%，屬外資集體同步買超。",
                        })
                    elif high_streak >= p["breadth_streak_days"]:
                        breadth_score += 1
                        badges.append({
                            "label": f"🔥 廣度連強 {high_streak} 日",
                            "level": "bull",
                            "detail": f"追蹤波段分點已連續 {high_streak} 個交易日維持 60% 以上偏多共識。",
                        })
                elif b5_pct <= p["breadth_hold_warn_pct"]:
                    breadth_score -= 2
                    few_holding_up = True
                    badges.append({
                        "label": f"⚠️ 少數主力硬撐 ({b5_pct:.0f}%)",
                        "level": "warn",
                        "detail": f"5 日集中度雖為正 ({c5:+.1f}%)，但追蹤波段分點僅 {buy_5d} 買 / {sell_5d} 賣，多數大戶實為調節。",
                    })
            elif c5 is not None and c5 < 0:
                if b5_pct <= p["breadth_bear_pct"]:
                    breadth_score -= 3
                    badges.append({
                        "label": f"📉 主力集體撤退 ({b5_pct:.0f}%)",
                        "level": "bear",
                        "detail": f"近 5 日波段分點僅 {buy_5d} 買 / {sell_5d} 賣，搭配負集中度確認大戶全面撤離。",
                    })
                    if has_foreign_bear:
                        breadth_score -= 1
                        badges.append({
                            "label": f"🌐 外資齊賣 ({f5_buy}買/{f5_sell}賣)",
                            "level": "bear",
                            "detail": f"近 5 日外資分點多方共識僅 {f5_pct:.0f}%，呈現外資集體同步倒貨。",
                        })
            else:
                if b5_pct >= p["breadth_bull_pct"]:
                    breadth_score += 2
                elif b5_pct <= p["breadth_bear_pct"]:
                    breadth_score -= 2

    breadth_score = max(-4, min(4, breadth_score))
    mom_conc_breadth_score = max(-6, min(6, conc5_score + breadth_score))

    # 2B. 融資四象限 (±7 分) ＋ 情境修正借券賣出 (±7 分)
    margin_score = 0
    margin_quadrant = 0
    is_heavy_dt_weak = bool((day_trade_info or {}).get("is_heavy_day_trade", False)) and (trend_score <= 0)

    if isinstance(margin_info, dict):
        m_5d = int(margin_info.get("chg_5d", 0) or 0)
        m_pct = float(margin_info.get("chg_5d_pct", 0.0) or 0.0)
        m_z = margin_info.get("chg_5d_z")
        m_vol_pct = margin_info.get("chg_5d_vol_pct")
        sm_ratio = float(margin_info.get("short_margin_ratio", 0.0) or 0.0)
        dom_buy = int(margin_info.get("domestic_top_buy_5d", domestic_top_buy_5d) or 0)

        m_vol_ok = True if m_vol_pct is None else (m_vol_pct >= p["credit_vol_ratio_min"])
        m_surge = m_vol_ok and m_5d > 0 and (m_pct >= p["margin_surge_5d_pct"] or (m_z is not None and m_z >= p["z_bull_min"]))
        m_drop = m_vol_ok and m_5d < 0 and (m_pct <= p["margin_clean_5d_pct"] or (m_z is not None and m_z <= p["z_bear_max"]))

        if m_surge:
            dom_support = (dom_buy >= m_5d * p["margin_dom_buy_ratio"]) or (breadth_valid and b5_pct >= p["margin_quad_bull_breadth"])
            if (c5 is not None and c5 > 0) and dom_support and (not is_heavy_dt_weak):
                margin_quadrant = 1
                margin_score = 4
                badges.append({
                    "label": f"🔥 主力融資點火 (5日 {m_5d:+,}張)",
                    "level": "bull",
                    "detail": f"融資增加 {m_pct:+.1f}% 且配合正集中度與本土波段買盤／高廣度，研判為大戶槓桿點火。",
                })
            else:
                margin_quadrant = 2
                margin_score = -7
                badges.append({
                    "label": f"⚠️ 散戶融資過熱 (5日 {m_5d:+,}張)",
                    "level": "bear",
                    "detail": f"融資大增 {m_pct:+.1f}%，但集中度轉負或主力廣度不足，籌碼流向高槓桿散戶。",
                })
        elif m_drop:
            if (c5 is not None and c5 > 0) or (breadth_valid and b5_pct >= p["margin_quad_clean_breadth"]):
                margin_quadrant = 3
                margin_score = 7
                badges.append({
                    "label": f"🧹 融資清洗 (5日 {m_5d:+,}張)",
                    "level": "bull",
                    "detail": f"融資減肥 {m_pct:+.1f}% 同時伴隨正集中度或高主力廣度，屬典型散戶停損、主力承接。",
                })
            elif (c5 is not None and c5 < 0) and ((not breadth_valid) or b5_pct <= p["margin_quad_bear_breadth"]):
                margin_quadrant = 4
                margin_score = -4
                badges.append({
                    "label": f"💨 融資退場發散 (5日 {m_5d:+,}張)",
                    "level": "bear",
                    "detail": f"融資減少 {m_pct:+.1f}% 且集中度與廣度同步偏弱，原主力融資結帳退場。",
                })

        if sm_ratio >= p["short_margin_squeeze_pct"]:
            badges.append({
                "label": f"⚡ 高券資比 ({sm_ratio:.1f}%)",
                "level": "info",
                "detail": f"券資比達 {sm_ratio:.1f}%，若籌碼持續集中易形成軋空助燃條件。",
            })

    sbl_score = 0
    sbl_mode = "neutral"
    if isinstance(sbl_info, dict):
        sbl_5d = int(sbl_info.get("chg_5d", 0) or 0)
        sbl_pct = float(sbl_info.get("chg_5d_pct", 0.0) or 0.0)
        sbl_z = sbl_info.get("chg_5d_z")
        sbl_vol_pct = sbl_info.get("chg_5d_vol_pct")
        sbl_vol_ok = True if sbl_vol_pct is None else (sbl_vol_pct >= p["credit_vol_ratio_min"])

        is_bear_chip_context = (trend_wave_score <= -3) or (
            c5 is not None and c5 < 0 and (c10 is None or c10 < 0)
        )

        if sbl_vol_ok and sbl_5d < 0 and (sbl_pct <= p["sbl_cover_5d_pct"] or (sbl_z is not None and sbl_z <= p["z_bear_max"])):
            if is_bear_chip_context:
                sbl_score = 0
                sbl_mode = "profit_cover"
                badges.append({
                    "label": f"ℹ️ 借券獲利回補 (5日 {sbl_5d:+,}張)",
                    "level": "info",
                    "detail": "借券賣出餘額雖下降，但波段分點與集中度仍偏空，研判為空單順勢獲利回補（不予多方加分）。",
                })
            else:
                sbl_score = 7
                sbl_mode = "bull_cover"
                badges.append({
                    "label": f"🚀 借券回補 (5日 {sbl_5d:+,}張/{sbl_pct:+.1f}%)",
                    "level": "bull",
                    "detail": "偏多或止穩籌碼背景下借券餘額顯著減少，空方認輸回補提供籌碼支撐。",
                })
        elif sbl_vol_ok and sbl_5d > 0 and (sbl_pct >= p["sbl_surge_5d_pct"] or (sbl_z is not None and sbl_z >= p["z_bull_min"])):
            sbl_mode = "bear_surge"
            if trend_wave_score >= 6 and c5 is not None and c5 > 0:
                sbl_score = -3
                badges.append({
                    "label": f"⚡ 偏多對作借券增 (5日 {sbl_5d:+,}張)",
                    "level": "warn",
                    "detail": "波段籌碼偏多但借券空單增加，屬多空對作或避險鎖單（減輕扣分，留意軋空）。",
                })
            else:
                sbl_score = -7
                badges.append({
                    "label": f"🐻 借券空單加壓 (5日 {sbl_5d:+,}張/{sbl_pct:+.1f}%)",
                    "level": "bear",
                    "detail": "外資／法人借券賣出餘額顯著增加，空方放空壓力升溫。",
                })

    mom_credit_sbl_score = max(-14, min(14, margin_score + sbl_score))
    momentum_score = max(-20, min(20, mom_conc_breadth_score + mom_credit_sbl_score))

    # =========================================================
    # 三、當日隔日沖灌水濾網（僅中線趨勢 ≤ 0 時扣分 0 ～ -10；中線偏多時僅亮警示不扣分）
    # =========================================================
    raw_before_dt = 50 + trend_score + momentum_score
    dt_score = 0
    dt_vol_pct = float((day_trade_info or {}).get("dt_vol_pct", 0.0) or 0.0)
    dt_buyers = (day_trade_info or {}).get("dt_buyers") or []
    is_bull_biased = (raw_before_dt > 50) or (c5 is not None and c5 > 0) or (trend_wave_score > 0)
    has_dt_alert = is_bull_biased and (dt_vol_pct >= p["dt_today_vol_warn_pct"])

    if has_dt_alert:
        dt_names_txt = "、".join(dt_buyers[:3])
        if trend_score <= 0:
            if dt_vol_pct >= p["dt_today_vol_high_pct"]:
                dt_score = -10
            elif dt_vol_pct >= p["dt_today_vol_mid_pct"]:
                dt_score = -6
            else:
                dt_score = -3
            badges.append({
                "label": f"⚡ 隔日沖介入 ({dt_vol_pct:.1f}%)",
                "level": "warn",
                "detail": f"中線趨勢偏弱 ({trend_score:+d}) 且當日隔日沖熱點（{dt_names_txt}）買超佔成交量 {dt_vol_pct:.1f}%，扣 {dt_score:+d} 分以提防隔日開高倒貨賣壓。",
            })
        else:
            badges.append({
                "label": f"⚡ 隔日沖介入 ({dt_vol_pct:.1f}%｜免扣)",
                "level": "warn",
                "detail": f"當日隔日沖熱點（{dt_names_txt}）買超佔成交量 {dt_vol_pct:.1f}%；因中線波段趨勢偏多 ({trend_score:+d})，僅作短線波動提醒、不扣籌碼總分。",
            })

    conviction_score = int(max(0, min(100, raw_before_dt + dt_score)))

    # =========================================================
    # 判定 5 大純籌碼結構狀態（動態對齊標題與實際觸發條件）
    # =========================================================
    bull_min = p["bull_score_min"]
    strong_bull_min = p["strong_bull_score_min"]
    bear_max = p["bear_score_max"]

    trend_mom_conflict = (
        (trend_score >= 8 and momentum_score <= -8)
        or (trend_score <= -8 and momentum_score >= 8)
    )
    heavy_dt_distortion = dt_score <= -6

    long_exit_min = int(p.get("long_exit_score", 40))
    short_exit_max = int(p.get("short_exit_score", 45))

    def _fmt_sc(v: int) -> str:
        return f"{v:+d}" if v != 0 else "0"

    # --- 動態拆解「籌碼分數」主因與次因 ---
    trend_parts = []
    if wave_20d_net is not None and wave_20d_ctrl is not None:
        ma_seg = "且庫存站上均線" if wave_above_ma20 is True else ("且庫存跌破均線" if wave_above_ma20 is False else "")
        if trend_wave_score >= 6:
            trend_parts.append(f"全體波段分點 20 日買超 {abs(wave_20d_net):,} 張（控盤 {wave_20d_ctrl:+.1f}%）{ma_seg}")
        elif trend_wave_score <= -6:
            trend_parts.append(f"全體波段分點 20 日賣超 {abs(wave_20d_net):,} 張（控盤 {wave_20d_ctrl:+.1f}%）{ma_seg}")
        elif trend_wave_score != 0:
            dir_w = "偏多承接" if trend_wave_score > 0 else "溫和調節"
            trend_parts.append(f"全體波段分點 20 日{dir_w} {wave_20d_net:+,} 張")
    elif trend_wave_score != 0:
        dir_t3 = "買超" if top3_5d >= 0 else "賣超"
        trend_parts.append(f"三大波段主力近 5 日{dir_t3} {abs(top3_5d):,} 張")

    if trend_conc_score >= 3:
        trend_parts.append("10/20 日集中度同步偏多")
    elif trend_conc_score <= -3:
        trend_parts.append("10/20 日集中度同步轉負")
    elif trend_conc_score != 0:
        trend_parts.append(f"10/20 日集中度{'微偏多' if trend_conc_score > 0 else '微偏空'}")

    if tdcc_score >= 3:
        trend_parts.append("集保大戶增持")
    elif tdcc_score <= -3:
        trend_parts.append("集保大戶流出")

    mom_parts = []
    if few_holding_up and b5_pct is not None:
        mom_parts.append(f"主力廣度僅 {b5_pct:.0f}% 呈現少數硬撐")
    elif breadth_score >= 3 and b5_pct is not None:
        mom_parts.append(f"主力廣度達 {b5_pct:.0f}% 齊買")
    elif breadth_score <= -3 and b5_pct is not None:
        mom_parts.append(f"主力廣度僅 {b5_pct:.0f}% 集體撤退")
    elif abs(conc5_score) >= 2 and c5 is not None:
        mom_parts.append(f"5 日集中度 {c5:+.1f}%")

    if margin_quadrant == 1:
        mom_parts.append("主力融資點火")
    elif margin_quadrant == 2:
        mom_parts.append("散戶融資過熱")
    elif margin_quadrant == 3:
        mom_parts.append("融資清洗")
    elif margin_quadrant == 4:
        mom_parts.append("融資退場發散")

    if sbl_mode == "bull_cover":
        mom_parts.append("借券空單回補")
    elif sbl_mode == "bear_surge":
        mom_parts.append("借券空單加壓")

    if dt_score < 0:
        dt_note = f"當日隔日沖佔量 {dt_vol_pct:.1f}%（中線趨勢 ≤ 0，{_fmt_sc(dt_score)}）"
    elif has_dt_alert:
        dt_note = f"隔日沖佔量 {dt_vol_pct:.1f}%（中線偏多免扣，僅提醒）"
    else:
        dt_note = "隔日沖無灌水"

    if heavy_dt_distortion:
        pre_dt_score = int(max(0, min(100, raw_before_dt)))
        hold_seg = f"、主力廣度僅 {b5_pct:.0f}% 少數硬撐（{_fmt_sc(breadth_score)}）" if (few_holding_up and b5_pct is not None) else ""
        desc = (
            f"<b>主要扣分：</b>原本合計可達 {pre_dt_score} 分，但{dt_note}{hold_seg}，將總分拉低至 {conviction_score} 分。"
            f"<br><b>其他因子：</b>中線趨勢（{_fmt_sc(trend_score)}）與短線動能（{_fmt_sc(momentum_score)}）。"
        )
    elif trend_score >= 4 and momentum_score >= 4:
        t_txt = "、".join(trend_parts[:3]) or "中線波段偏多"
        m_txt = "、".join(mom_parts[:2]) or "短線動能偏多"
        desc = (
            f"<b>主要加分：</b>中線波段鎖碼（{_fmt_sc(trend_score)}）— {t_txt}；短線動能同步加分（{_fmt_sc(momentum_score)}）— {m_txt}。"
            f"<br><b>其他因子：</b>{dt_note}。"
        )
    elif trend_score <= -4 and momentum_score <= -4:
        t_txt = "、".join(trend_parts[:3]) or "中線波段偏空"
        m_txt = "、".join(mom_parts[:2]) or "短線動能偏空"
        desc = (
            f"<b>主要扣分：</b>中線波段撤離（{_fmt_sc(trend_score)}）— {t_txt}；短線動能同步偏空（{_fmt_sc(momentum_score)}）— {m_txt}。"
            f"<br><b>其他因子：</b>{dt_note}。"
        )
    elif (trend_score >= 5 and momentum_score <= -4) or (trend_score <= -5 and momentum_score >= 4):
        if trend_score > 0:
            p_main = f"中線波段偏多（{_fmt_sc(trend_score)}）— {'、'.join(trend_parts[:3])}" if trend_parts else f"中線波段偏多（{_fmt_sc(trend_score)}）"
            p_sub = f"短線動能偏空（{_fmt_sc(momentum_score)}）— {'、'.join(mom_parts[:2])}" if mom_parts else f"短線動能偏空（{_fmt_sc(momentum_score)}）"
        else:
            p_main = f"中線波段偏空（{_fmt_sc(trend_score)}）— {'、'.join(trend_parts[:3])}" if trend_parts else f"中線波段偏空（{_fmt_sc(trend_score)}）"
            p_sub = f"短線動能偏多（{_fmt_sc(momentum_score)}）— {'、'.join(mom_parts[:2])}" if mom_parts else f"短線動能偏多（{_fmt_sc(momentum_score)}）"
        desc = f"<b>多空拉扯：</b>{p_main}，與{p_sub}互相抵銷。<br><b>其他因子：</b>{dt_note}。"
    elif abs(trend_score) >= 6:
        t_txt = "、".join(trend_parts[:3])
        t_seg = f"（{_fmt_sc(trend_score)}）— {t_txt}" if t_txt else f"（{_fmt_sc(trend_score)}）"
        m_word = "僅微偏多" if momentum_score > 0 else ("僅微偏空" if momentum_score < 0 else "持平")
        m_extra = f"（{'、'.join(mom_parts[:1])}）" if mom_parts else ""
        if trend_score < 0:
            desc = f"<b>主要扣分：</b>中線波段撤離{t_seg}。<br><b>其他因子：</b>短線動能{m_word}（{_fmt_sc(momentum_score)}）{m_extra}，{dt_note}。"
        else:
            desc = f"<b>主要加分：</b>中線波段吸籌{t_seg}。<br><b>其他因子：</b>短線動能{m_word}（{_fmt_sc(momentum_score)}）{m_extra}，{dt_note}。"
    elif abs(momentum_score) >= 5:
        m_txt = "、".join(mom_parts[:2])
        m_seg = f"（{_fmt_sc(momentum_score)}）— {m_txt}" if m_txt else f"（{_fmt_sc(momentum_score)}）"
        t_word = "略偏多" if trend_score > 0 else ("略偏空" if trend_score < 0 else "持平")
        if momentum_score > 0:
            desc = f"<b>主要加分：</b>短線動能轉強{m_seg}。<br><b>其他因子：</b>中線波段趨勢{t_word}（{_fmt_sc(trend_score)}），{dt_note}。"
        else:
            desc = f"<b>主要扣分：</b>短線動能轉弱{m_seg}。<br><b>其他因子：</b>中線波段趨勢{t_word}（{_fmt_sc(trend_score)}），{dt_note}。"
    else:
        all_p = "、".join((trend_parts[:1] + mom_parts[:1]))
        p_seg = f"（{all_p}）" if all_p else ""
        desc = f"<b>力道溫和：</b>中線趨勢（{_fmt_sc(trend_score)}）與短線動能（{_fmt_sc(momentum_score)}）多空互抵{p_seg}。<br><b>其他因子：</b>{dt_note}。"

    # --- 判定 5 大籌碼結構與「籌碼格局」短條列 ---
    if (
        conviction_score >= strong_bull_min
        and trend_score > 0
        and (not few_holding_up)
        and (not heavy_dt_distortion)
        and (not trend_mom_conflict)
    ):
        sc_id = 1
        sc_type = "bull"
        sub_type = "波段強多共振"
        title = f"🔥 籌碼結構：1. 波段趨勢強多共振（≥{strong_bull_min} 分）"
        if margin_quadrant == 3 or sbl_mode == "bull_cover":
            action = f"<b>大戶齊心、散戶／空單退場</b>｜中短線資金方向高度一致、結構紮實。<br><b>轉折觀察：</b>籌碼分數未跌破波段出場線（&lt;{long_exit_min}）前皆維持偏多視角。"
        elif momentum_score >= 6:
            action = f"<b>趨勢與動能同步點火</b>｜全體波段分點與市場集中度高度共振。<br><b>轉折觀察：</b>籌碼分數未跌破波段出場線（&lt;{long_exit_min}）前皆維持偏多視角。"
        else:
            action = f"<b>中線波段強力鎖碼</b>｜全體波段分點與集中度主導多頭格局，短線動能溫和跟進。<br><b>轉折觀察：</b>籌碼分數未跌破波段出場線（&lt;{long_exit_min}）前皆維持偏多視角。"
    elif conviction_score <= bear_max or (trend_score <= -12 and conviction_score < 45):
        sc_id = 5
        sc_type = "bear"
        sub_type = "波段全面發散"
        if conviction_score <= bear_max:
            title = f"🟢 籌碼結構：5. 波段全面發散（≤{bear_max} 分｜大戶撤退）"
            action = f"<b>中短線同步潰散（嚴禁抄底警戒）</b>｜波段主力持續撤離且籌碼流向散戶，結構明顯不利多方。<br><b>轉折觀察：</b>須等主力止賣且籌碼分數回升轉強（&gt;{short_exit_max}）後再觀察止穩。"
        else:
            title = f"🟢 籌碼結構：5. 波段全面發散（中線趨勢重挫 {trend_score:+d}｜大戶撤退）"
            action = f"<b>中線走空、短線暫歇</b>｜總分 {conviction_score} 雖在中性區間，但中線趨勢已達重挫警戒（{trend_score:+d}），大戶仍在撤退而非築底。<br><b>轉折觀察：</b>須等波段分點停止倒貨、庫存重返 20 日均線後再看止穩。"
    elif few_holding_up or trend_mom_conflict or heavy_dt_distortion:
        sc_id = 4
        sc_type = "neutral"
        sub_type = "籌碼分歧"
        title = "⚡ 籌碼結構：4. 籌碼分歧（趨勢動能衝突／少數硬撐）"
        if heavy_dt_distortion:
            action = f"<b>弱勢隔日沖拉抬灌水</b>｜中線趨勢偏弱且當日隔日沖佔量達 {dt_vol_pct:.1f}%，表面買盤缺乏波段大戶跟進。<br><b>轉折觀察：</b>須提防隔日開高倒貨賣壓。"
        elif few_holding_up:
            action = "<b>表面集中、多數偷跑</b>｜僅少數分點撐住買盤，多數追蹤波段大戶實為調節。<br><b>轉折觀察：</b>須提防單一主力撐盤失敗後的回吐風險。"
        elif trend_score > 0 and momentum_score < 0:
            action = "<b>中線偏多、短線遇壓</b>｜波段大戶庫存結構仍在，但短線動能轉弱調節。<br><b>轉折觀察：</b>留意回檔時波段分點是否續守均線。"
        else:
            action = "<b>中線偏空、短線反彈</b>｜雖有短線資金進場拉抬，但中線波段分點尚未翻多。<br><b>轉折觀察：</b>留意反彈遇壓是否再遭逢高調節。"
    elif conviction_score >= bull_min:
        sc_id = 2
        sc_type = "bull"
        sub_type = "偏多吸籌"
        title = f"📈 籌碼結構：2. 偏多吸籌／沉澱區（{bull_min}～{strong_bull_min - 1} 分）"
        action = f"<b>大資金穩步吸籌、尚未過熱</b>｜中線庫存與集中度逐步往大戶端靠攏。<br><b>轉折觀察：</b>若主力廣度與集中度續擴，有望轉強進入強多共振區（≥{strong_bull_min}）。"
    else:
        sc_id = 3
        sc_type = "neutral"
        sub_type = "籌碼中性"
        title = f"⚪ 籌碼結構：3. 籌碼中性／換手觀望（{bear_max + 1}～{bull_min - 1} 分）"
        if trend_score <= -8:
            action = "<b>中線偏空、短線觀望</b>｜波段主力持續調節，僅因短線動能持平暫未跌破發散線。<br><b>轉折觀察：</b>須留意中線賣壓是否擴大，靜待波段分點止賣轉買。"
        elif trend_score <= -4:
            action = "<b>中性偏弱、整理觀望</b>｜多空力道大致平衡但中線波段略偏調節。<br><b>轉折觀察：</b>靜待全體波段分點重新轉買表態。"
        elif trend_score >= 4:
            action = f"<b>中性偏多、蓄勢待發</b>｜中線波段分點略占上風但短線動能尚未點火。<br><b>轉折觀察：</b>追蹤籌碼分數是否突破做多門檻（≥{bull_min}）。"
        else:
            action = "<b>多空平衡、橫向換手</b>｜大資金尚未展現單邊波段傾向。<br><b>轉折觀察：</b>靜待全體波段分點庫存方向表態。"

    return {
        "id": sc_id,
        "type": sc_type,
        "sub_type": sub_type,
        "title": title,
        "desc": desc,
        "action": action,
        "badges": badges,
        "conviction_score": conviction_score,
        "score_breakdown": {
            "base": 50,
            "trend_total": trend_score,
            "trend_wave": trend_wave_score,
            "trend_conc": trend_conc_score,
            "trend_tdcc": tdcc_score,
            "trend_inst": tdcc_score,
            "momentum_total": momentum_score,
            "mom_conc_breadth": mom_conc_breadth_score,
            "mom_credit_sbl": mom_credit_sbl_score,
            "day_trade": dt_score,
            "conc_breadth": mom_conc_breadth_score,
            "conc_diff": mom_conc_breadth_score,
            "wave_trust": trend_wave_score,
            "credit_sbl": mom_credit_sbl_score,
            "tdcc": tdcc_score,
        },
        "margin_quadrant": margin_quadrant,
        "sbl_mode": sbl_mode,
        "few_holding_up": few_holding_up,
    }



def rebuild_locked_scenario_text(
    conviction_score: int,
    score_breakdown: dict,
    scenario_id: int | None = None,
    sub_type: str = "",
    wave_20d_ctrl: float | None = None,
    breadth_5d: float | None = None,
    conc_5d: float | None = None,
    conc_20d: float | None = None,
) -> dict:
    """
    依據 _aux.csv 已鎖定之歷史分數與子因子拆解，重建 100% 一致的 title / desc / action / id / type / sub_type，
    避免日後新分點入池造成即時重算分數跨過門檻時，看板左側鎖定分數與右側標題／說明互相矛盾。
    """
    p = STRATEGY_PARAMS
    bull_min = int(p.get("bull_score_min", 65))
    strong_bull_min = int(p.get("strong_bull_score_min", 70))
    bear_max = int(p.get("bear_score_max", 30))
    long_exit_min = int(p.get("long_exit_score", 40))
    short_exit_max = int(p.get("short_exit_score", 45))

    sb = score_breakdown or {}
    t_tot = int(sb.get("trend_total", 0) or 0)
    t_wave = int(sb.get("trend_wave", 0) or 0)
    t_conc = int(sb.get("trend_conc", 0) or 0)
    t_tdcc = int(sb.get("trend_tdcc", sb.get("tdcc", 0)) or 0)
    m_tot = int(sb.get("momentum_total", 0) or 0)
    m_cb = int(sb.get("mom_conc_breadth", sb.get("conc_breadth", 0)) or 0)
    m_cs = int(sb.get("mom_credit_sbl", sb.get("credit_sbl", 0)) or 0)
    dt_sc = int(sb.get("day_trade", 0) or 0)

    def _fmt_s(v: int) -> str:
        return f"{v:+d}" if v != 0 else "0"

    if scenario_id is not None and 1 <= int(scenario_id) <= 5:
        sc_id = int(scenario_id)
    else:
        trend_mom_conflict = (t_tot >= 8 and m_tot <= -8) or (t_tot <= -8 and m_tot >= 8)
        heavy_dt = dt_sc <= -6
        if conviction_score <= bear_max or (t_tot <= -12 and conviction_score < 45):
            sc_id = 5
        elif trend_mom_conflict or heavy_dt:
            sc_id = 4
        elif conviction_score >= strong_bull_min and t_tot > 0:
            sc_id = 1
        elif conviction_score >= bull_min:
            sc_id = 2
        else:
            sc_id = 3

    sc_type = "bull" if sc_id in (1, 2) else ("bear" if sc_id == 5 else "neutral")
    default_sub_map = {
        1: "波段強多共振",
        2: "偏多吸籌",
        3: "籌碼中性",
        4: "籌碼分歧",
        5: "波段全面發散",
    }
    clean_sub = str(sub_type or "").strip()
    if not clean_sub or clean_sub.lower() == "nan":
        clean_sub = default_sub_map.get(sc_id, "籌碼中性")

    # 依鎖定子因子組裝精簡拆解說明
    t_parts = []
    if t_wave != 0:
        w_extra = f"（20日控盤 {wave_20d_ctrl:+.1f}%）" if wave_20d_ctrl is not None else ""
        t_parts.append(f"波段合力 {_fmt_s(t_wave)}{w_extra}")
    if t_conc != 0:
        c20_extra = f"（20日 {conc_20d:+.1f}%）" if conc_20d is not None else ""
        t_parts.append(f"10/20日集中 {_fmt_s(t_conc)}{c20_extra}")
    if t_tdcc != 0:
        t_parts.append(f"集保大戶 {_fmt_s(t_tdcc)}")

    m_parts = []
    if m_cb != 0:
        b5_extra = f"（5日廣度 {breadth_5d:.0f}%）" if breadth_5d is not None else (f"（5日 {conc_5d:+.1f}%）" if conc_5d is not None else "")
        m_parts.append(f"5日/廣度 {_fmt_s(m_cb)}{b5_extra}")
    if m_cs != 0:
        m_parts.append(f"融資/借券 {_fmt_s(m_cs)}")

    t_detail = "、".join(t_parts) if t_parts else "力道持平"
    m_detail = "、".join(m_parts) if m_parts else "力道持平"
    dt_detail = f"隔日沖濾網 {_fmt_s(dt_sc)}" if dt_sc < 0 else "隔日沖無扣分"

    desc = (
        f"<b>歷史鎖定拆解：</b>中線趨勢（{_fmt_s(t_tot)}）— {t_detail}；短線動能（{_fmt_s(m_tot)}）— {m_detail}。"
        f"<br><b>其他因子：</b>{dt_detail}（🔒 採該日原始結算鎖定值，不受後續新入池分點回改影響）。"
    )

    if sc_id == 1:
        title = f"🔥 籌碼結構：1. 波段趨勢強多共振（≥{strong_bull_min} 分）"
        action = f"<b>大資金波段鎖碼共振</b>｜中線趨勢（{_fmt_s(t_tot)}）主導偏多結構、籌碼紮實。<br><b>轉折觀察：</b>籌碼分數未跌破波段出場線（&lt;{long_exit_min}）前皆維持偏多視角。"
    elif sc_id == 5:
        if conviction_score <= bear_max:
            title = f"🟢 籌碼結構：5. 波段全面發散（≤{bear_max} 分｜大戶撤退）"
            action = f"<b>中短線同步潰散（嚴禁抄底警戒）</b>｜波段主力持續撤離且籌碼流向散戶，結構明顯不利多方。<br><b>轉折觀察：</b>須等主力止賣且籌碼分數回升轉強（&gt;{short_exit_max}）後再觀察止穩。"
        else:
            title = f"🟢 籌碼結構：5. 波段全面發散（中線趨勢重挫 {t_tot:+d}｜大戶撤退）"
            action = f"<b>中線走空、短線暫歇</b>｜總分 {conviction_score} 雖在中性區間，但中線趨勢已達重挫警戒（{t_tot:+d}），大戶仍在撤退而非築底。<br><b>轉折觀察：</b>須等波段分點停止倒貨、庫存重返 20 日均線後再看止穩。"
    elif sc_id == 4:
        title = "⚡ 籌碼結構：4. 籌碼分歧（趨勢動能衝突／少數硬撐）"
        if dt_sc <= -6:
            action = f"<b>弱勢隔日沖拉抬灌水</b>｜中線趨勢偏弱且當日隔日沖濾網扣 {dt_sc:+d} 分，表面買盤缺乏波段大戶跟進。<br><b>轉折觀察：</b>須提防隔日開高倒貨賣壓。"
        elif t_tot > 0 and m_tot < 0:
            action = "<b>中線偏多、短線遇壓</b>｜波段大戶庫存結構仍在，但短線動能轉弱調節。<br><b>轉折觀察：</b>留意回檔時波段分點是否續守均線。"
        elif t_tot < 0 and m_tot > 0:
            action = "<b>中線偏空、短線反彈</b>｜雖有短線資金進場拉抬，但中線波段分點尚未翻多。<br><b>轉折觀察：</b>留意反彈遇壓是否再遭逢高調節。"
        else:
            action = "<b>表面集中、共識不足</b>｜少數分點撐盤與多數波段大戶動向分歧。<br><b>轉折觀察：</b>須提防撐盤失敗後的回吐風險。"
    elif sc_id == 2:
        title = f"📈 籌碼結構：2. 偏多吸籌／沉澱區（{bull_min}～{strong_bull_min - 1} 分）"
        action = f"<b>大資金穩步吸籌、尚未過熱</b>｜中線庫存與集中度逐步往大戶端靠攏。<br><b>轉折觀察：</b>若主力廣度與集中度續擴，有望轉強進入強多共振區（≥{strong_bull_min}）。"
    else:
        title = f"⚪ 籌碼結構：3. 籌碼中性／換手觀望（{bear_max + 1}～{bull_min - 1} 分）"
        if t_tot <= -8:
            action = "<b>中線偏空、短線觀望</b>｜波段主力持續調節，僅因短線動能持平暫未跌破發散線。<br><b>轉折觀察：</b>須留意中線賣壓是否擴大，靜待波段分點止賣轉買。"
        elif t_tot >= 4:
            action = f"<b>中性偏多、蓄勢待發</b>｜中線波段分點略占上風但短線動能尚未點火。<br><b>轉折觀察：</b>追蹤籌碼分數是否突破做多門檻（≥{bull_min}）。"
        else:
            action = "<b>多空平衡、橫向換手</b>｜大資金尚未展現單邊波段傾向。<br><b>轉折觀察：</b>靜待全體波段分點庫存方向表態。"

    return {
        "id": sc_id,
        "type": sc_type,
        "sub_type": clean_sub,
        "title": title,
        "desc": desc,
        "action": action,
    }

def simulate_swing_backtest(
    df_price_full: pd.DataFrame,
    df_health: pd.DataFrame,
    long_entry: int = 65,
    long_exit: int = 40,
    short_entry: int = 25,
    short_exit: int = 45,
    round_trip_cost_pct: float = 0.5,
    confirm_days: int | None = None,
    short_trend_max: int = -10,
    short_stop_loss_pct: float = 0.0,
    long_min_breadth: float = 50.0,
    light_mode: bool = False,
    in_confirm_days: int | None = None,
    out_confirm_days: int | None = None,
    enable_strong_exempt: bool = True,
    strong_exempt_score: int | None = None,
    strong_exempt_wave_ctrl: float | None = None,
    strong_exempt_min_breadth: float | None = None,
) -> dict:
    """
    100% 純籌碼波段進出模擬回測引擎（次日開盤進出｜不含均線｜主策略為 C3 純做多）：
    - long_min_breadth: 做多進場須同時滿足近 5 日主力分點廣度 >= long_min_breadth（預設 50%，濾除少數主力硬撐假突破；0=關閉）
    - enable_strong_exempt: 強多豁免（預設開啟：當總分 >= 75 且波段 20 日控盤 >= 5% 時，進場廣度門檻放寬至 >= 40%）
    - in_confirm_days / out_confirm_days: 進場／出場各自獨立之連續確認天數（預設進 1 日、出 2 日「快進防洗」；若僅傳舊參數 confirm_days 則兩者共用）
    - short_trend_max / short_stop_loss_pct: 供多空雙向與純放空對照組使用
    - light_mode: 僅計算 long_pure（C3 純做多主策略），供側邊欄色點與 meta 存檔快速更新
    - 策略輸出 pos_series（每日實際持倉 1/-1/0），供主圖波段底色與進出點 100% 同日對齊
    """
    param_warnings = []
    eff_long_exit = int(long_exit)
    eff_short_exit = int(short_exit)
    def_in_c = int(STRATEGY_PARAMS.get("long_in_confirm_days", 1))
    def_out_c = int(STRATEGY_PARAMS.get("long_out_confirm_days", 2))
    if in_confirm_days is None and out_confirm_days is None and confirm_days is not None:
        eff_in_confirm = max(1, int(confirm_days))
        eff_out_confirm = max(1, int(confirm_days))
    else:
        eff_in_confirm = max(1, int(in_confirm_days if in_confirm_days is not None else (confirm_days if confirm_days is not None else def_in_c)))
        eff_out_confirm = max(1, int(out_confirm_days if out_confirm_days is not None else def_out_c))
    eff_min_breadth = max(0.0, float(long_min_breadth))
    eff_use_exempt = bool(enable_strong_exempt)
    eff_exempt_score = int(strong_exempt_score if strong_exempt_score is not None else STRATEGY_PARAMS.get("strong_exempt_score", 75))
    eff_exempt_wave = float(strong_exempt_wave_ctrl if strong_exempt_wave_ctrl is not None else STRATEGY_PARAMS.get("strong_exempt_wave_ctrl", 5.0))
    eff_exempt_breadth = max(0.0, float(strong_exempt_min_breadth if strong_exempt_min_breadth is not None else STRATEGY_PARAMS.get("strong_exempt_min_breadth", 40.0)))

    if eff_long_exit > long_entry:
        param_warnings.append(
            f"做多出場分數 ({long_exit}) 高於做多進場分數 ({long_entry})，已自動防呆收斂為 {long_entry} 分，避免區間內無限進出洗盤。"
        )
        eff_long_exit = int(long_entry)
    if eff_short_exit < short_entry:
        param_warnings.append(
            f"放空出場分數 ({short_exit}) 低於放空進場分數 ({short_entry})，已自動防呆收斂為 {short_entry} 分，避免區間內無限進出洗盤。"
        )
        eff_short_exit = int(short_entry)
    if short_entry >= long_entry:
        param_warnings.append(
            f"放空進場分數 (≤{short_entry}) 高於或等於做多進場分數 (≥{long_entry})，多空雙向對照策略無法同時成立。"
        )

    empty_res = {
        "valid": False,
        "dates": [],
        "start_date": "",
        "end_date": "",
        "total_days": 0,
        "cost_pct": round_trip_cost_pct,
        "params": {
            "long_entry": long_entry,
            "long_exit": eff_long_exit,
            "long_min_breadth": eff_min_breadth,
            "short_entry": short_entry,
            "short_exit": eff_short_exit,
            "confirm_days": eff_in_confirm,
            "in_confirm_days": eff_in_confirm,
            "out_confirm_days": eff_out_confirm,
            "enable_strong_exempt": eff_use_exempt,
            "strong_exempt_score": eff_exempt_score,
            "strong_exempt_wave_ctrl": eff_exempt_wave,
            "strong_exempt_min_breadth": eff_exempt_breadth,
            "short_trend_max": short_trend_max,
            "short_stop_loss_pct": short_stop_loss_pct,
        },
        "param_warnings": param_warnings,
        "bh": {"total_ret_pct": 0.0, "mdd_pct": 0.0, "equity_curve": []},
        "strategies": {},
        "strategy_order": [],
        "threshold_compare": [],
        "summary_text": "",
    }
    if df_price_full is None or df_price_full.empty or df_health is None or df_health.empty:
        return empty_res

    price_cols = ["date", "close"] + (["open"] if "open" in df_price_full.columns else [])
    health_cols = ["date", "health_score"]
    for opt_c in ("trend_score", "breadth_5d", "wave_20d_ctrl"):
        if opt_c in df_health.columns:
            health_cols.append(opt_c)

    df = (
        df_price_full[price_cols]
        .sort_values("date")
        .merge(df_health[health_cols], on="date", how="left")
        .reset_index(drop=True)
    )
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce") if "open" in df.columns else df["close"]
    df["open"] = df["open"].where(df["open"] > 0, df["close"])
    df["health_score"] = pd.to_numeric(df["health_score"], errors="coerce")
    df["trend_score"] = pd.to_numeric(df["trend_score"], errors="coerce") if "trend_score" in df.columns else np.nan
    df["breadth_5d"] = pd.to_numeric(df["breadth_5d"], errors="coerce") if "breadth_5d" in df.columns else np.nan
    df["wave_20d_ctrl"] = pd.to_numeric(df["wave_20d_ctrl"], errors="coerce") if "wave_20d_ctrl" in df.columns else np.nan

    valid_idx = df.index[df["health_score"].notna() & df["close"].notna() & (df["close"] > 0)].tolist()
    if len(valid_idx) < 5:
        return empty_res

    start_i = int(valid_idx[0])
    sub = df.iloc[start_i:].reset_index(drop=True)
    n = len(sub)

    dates = sub["date"].astype(str).tolist()
    open_arr = sub["open"].to_numpy(dtype=float)
    close_arr = sub["close"].to_numpy(dtype=float)
    score_arr = sub["health_score"].to_numpy(dtype=float)
    trend_arr = sub["trend_score"].to_numpy(dtype=float)
    breadth_arr = sub["breadth_5d"].to_numpy(dtype=float)
    wave_arr = sub["wave_20d_ctrl"].to_numpy(dtype=float)

    base_px = close_arr[0] if close_arr[0] > 0 else 1.0
    bh_curve = (100.0 * (close_arr / base_px)).tolist()
    bh_np = np.array(bh_curve, dtype=float)
    bh_peak = np.maximum.accumulate(bh_np)
    bh_mdd = round(float(((bh_np - bh_peak) / np.where(bh_peak > 0, bh_peak, 1.0) * 100.0).min()), 2)
    bh_total_ret = round(float(bh_np[-1] - 100.0), 2)

    cost_dec = max(0.0, float(round_trip_cost_pct)) / 100.0
    half_cost = cost_dec / 2.0
    sl_dec = (float(short_stop_loss_pct) / 100.0) if (short_stop_loss_pct and float(short_stop_loss_pct) > 0) else 0.0

    def _run_pure_sim(
        key: str,
        label: str,
        mode: str,
        l_in: int,
        l_out: int,
        s_in: int,
        s_out: int,
        min_breadth: float = eff_min_breadth,
        in_c: int = eff_in_confirm,
        out_c: int = eff_out_confirm,
        use_exempt: bool = eff_use_exempt,
    ) -> dict:
        safe_l_out = min(l_out, l_in)
        safe_s_out = max(s_out, s_in)

        pos = 0
        entry_idx = -1
        entry_px = 0.0
        entry_date = ""
        entry_score = 0.0
        realized_eq = 100.0
        pending_action = None  # (act_type, act_reason, sig_sc, is_short_sl)
        trades = []
        eq_curve = []
        pos_series = []

        cnt_long_in = 0
        cnt_long_out = 0
        cnt_short_in = 0
        cnt_short_out = 0
        short_sl_locked = False

        b_tag = f"·廣度≥{min_breadth:.0f}%" if min_breadth > 0 else ""

        for i in range(n):
            exec_px = float(open_arr[i]) if (pd.notna(open_arr[i]) and open_arr[i] > 0) else float(close_arr[i])

            if pending_action is not None:
                act_type, act_reason, sig_sc, is_short_sl = pending_action

                if act_type in ("exit", "rev_to_short", "rev_to_long") and pos != 0:
                    raw_ret = ((exec_px - entry_px) / entry_px) if pos == 1 else ((entry_px - exec_px) / entry_px)
                    net_ret = raw_ret - cost_dec
                    realized_eq = max(0.0, realized_eq * (1.0 + net_ret))
                    trades.append({
                        "no": len(trades) + 1,
                        "direction": "做多" if pos == 1 else "放空",
                        "entry_date": entry_date,
                        "entry_price": round(entry_px, 2),
                        "entry_score": int(round(entry_score)),
                        "exit_date": dates[i],
                        "exit_price": round(exec_px, 2),
                        "hold_days": int(i - entry_idx),
                        "net_ret_pct": round(net_ret * 100.0, 2),
                        "exit_reason": act_reason,
                        "is_open": False,
                    })
                    pos = 0
                    if is_short_sl:
                        short_sl_locked = True
                        cnt_short_in = 0

                if act_type in ("enter_long", "rev_to_long"):
                    pos = 1
                    entry_idx = i
                    entry_px = exec_px
                    entry_date = dates[i]
                    entry_score = sig_sc
                    short_sl_locked = False
                elif act_type in ("enter_short", "rev_to_short"):
                    pos = -1
                    entry_idx = i
                    entry_px = exec_px
                    entry_date = dates[i]
                    entry_score = sig_sc

                pending_action = None

            pos_series.append(int(pos))

            cl_i = float(close_arr[i])
            if pos == 0:
                eq_curve.append(round(realized_eq, 2))
            elif pos == 1:
                unr = (cl_i - entry_px) / entry_px - half_cost
                eq_curve.append(round(max(0.0, realized_eq * (1.0 + unr)), 2))
            else:
                unr = (entry_px - cl_i) / entry_px - half_cost
                eq_curve.append(round(max(0.0, realized_eq * (1.0 + unr)), 2))

            sc_i = score_arr[i]
            tr_i = trend_arr[i]
            b5_i = breadth_arr[i]
            wv_i = wave_arr[i]
            if pd.isna(sc_i):
                continue

            if short_sl_locked and sc_i > s_in:
                short_sl_locked = False

            breadth_exempt_hit = False
            if min_breadth <= 0.0 or pd.isna(b5_i):
                breadth_long_ok = True
            elif float(b5_i) >= min_breadth:
                breadth_long_ok = True
            elif (
                use_exempt
                and (float(sc_i) >= eff_exempt_score)
                and (not pd.isna(wv_i))
                and (float(wv_i) >= eff_exempt_wave)
                and (float(b5_i) >= eff_exempt_breadth)
            ):
                breadth_long_ok = True
                breadth_exempt_hit = True
            else:
                breadth_long_ok = False

            trend_short_ok = True if pd.isna(tr_i) else (tr_i <= short_trend_max)
            cond_long_in = (
                (mode in ("long_only", "both"))
                and (sc_i >= l_in)
                and breadth_long_ok
                and (l_in > s_in or mode == "long_only")
            )
            cond_long_out = sc_i < safe_l_out
            cond_short_in = (
                (not short_sl_locked)
                and (mode in ("short_only", "both"))
                and (sc_i <= s_in)
                and trend_short_ok
                and (l_in > s_in or mode == "short_only")
            )
            cond_short_out = sc_i > safe_s_out

            cnt_long_in = cnt_long_in + 1 if cond_long_in else 0
            cnt_long_out = cnt_long_out + 1 if cond_long_out else 0
            cnt_short_in = cnt_short_in + 1 if cond_short_in else 0
            cnt_short_out = cnt_short_out + 1 if cond_short_out else 0

            can_long = cnt_long_in >= in_c
            can_short = cnt_short_in >= in_c
            in_prefix = f"連{in_c}日" if in_c > 1 else "盤後"
            out_prefix = f"連{out_c}日" if out_c > 1 else "盤後"
            long_in_tag = (
                f"·強多豁免(≥{eff_exempt_score}/控{eff_exempt_wave:.0f}%/廣{eff_exempt_breadth:.0f}%)"
                if breadth_exempt_hit
                else b_tag
            )

            if pos == 1:
                if can_short:
                    pending_action = ("rev_to_short", f"{in_prefix}翻空 (≤{s_in}且趨勢≤{short_trend_max})", sc_i, False)
                elif cnt_long_out >= out_c:
                    pending_action = ("exit", f"{out_prefix}轉弱 (<{safe_l_out})", sc_i, False)
            elif pos == -1:
                short_unr_raw = (entry_px - cl_i) / entry_px if entry_px > 0 else 0.0
                hit_short_sl = (sl_dec > 0.0) and (short_unr_raw <= -sl_dec)
                if can_long:
                    pending_action = ("rev_to_long", f"{in_prefix}翻多 (≥{l_in}{long_in_tag})", sc_i, False)
                elif hit_short_sl:
                    pending_action = ("exit", f"放空停損 (≤-{short_stop_loss_pct:.0f}%)", sc_i, True)
                elif cnt_short_out >= out_c:
                    pending_action = ("exit", f"{out_prefix}轉強 (>{safe_s_out})", sc_i, False)
            else:
                if can_long:
                    pending_action = ("enter_long", f"{in_prefix} ≥{l_in}分{long_in_tag}", sc_i, False)
                elif can_short:
                    pending_action = ("enter_short", f"{in_prefix} ≤{s_in}分且趨勢≤{short_trend_max}", sc_i, False)

        has_open = False
        open_dir_txt = "空手觀望（停損待反彈解鎖）" if (short_sl_locked and mode != "long_only") else "空手觀望"
        open_ret_pct = None
        if pos != 0:
            has_open = True
            last_cl = float(close_arr[-1])
            raw_unr = ((last_cl - entry_px) / entry_px) if pos == 1 else ((entry_px - last_cl) / entry_px)
            net_unr = raw_unr - half_cost
            open_ret_pct = round(net_unr * 100.0, 2)
            dir_str = "做多" if pos == 1 else "放空"
            warn_cnt = cnt_long_out if pos == 1 else cnt_short_out
            warn_seg = (
                f"｜轉弱觀察 {warn_cnt}/{out_c}日"
                if (pending_action is None and out_c > 1 and warn_cnt > 0)
                else ""
            )
            open_dir_txt = f"持有{dir_str}中（{entry_date[5:]}進場｜未實現 {open_ret_pct:+.1f}%{warn_seg}）"
            trades.append({
                "no": len(trades) + 1,
                "direction": dir_str,
                "entry_date": entry_date,
                "entry_price": round(entry_px, 2),
                "entry_score": int(round(entry_score)),
                "exit_date": dates[-1],
                "exit_price": round(last_cl, 2),
                "hold_days": int((n - 1) - entry_idx),
                "net_ret_pct": open_ret_pct,
                "exit_reason": "持倉中 (未實現)",
                "is_open": True,
            })

        pending_act_type = None
        pending_act_reason = ""
        next_signal_txt = open_dir_txt
        if mode == "both" and l_in <= s_in:
            next_signal_txt = "⚠️ 門檻重疊（放空進場 ≥ 做多進場）"
        elif pending_action is not None:
            pa_type, pa_reason, _, _ = pending_action
            pending_act_type = pa_type
            pending_act_reason = pa_reason
            if pa_type == "enter_long":
                next_signal_txt = f"🔴 盤後觸發做多（{pa_reason}｜次日開盤進場）"
            elif pa_type == "enter_short":
                next_signal_txt = f"🟢 盤後觸發放空（{pa_reason}｜次日開盤放空）"
            elif pa_type == "exit":
                next_signal_txt = f"🟡 盤後觸發平倉（{pa_reason}｜次日開盤出場）"
            elif pa_type == "rev_to_short":
                next_signal_txt = f"🟢 盤後多翻空（{pa_reason}｜次日開盤反手）"
            elif pa_type == "rev_to_long":
                next_signal_txt = f"🔴 盤後空翻多（{pa_reason}｜次日開盤反手）"

        eq_np = np.array(eq_curve, dtype=float)
        peak_np = np.maximum.accumulate(eq_np)
        mdd_pct = round(float(((eq_np - peak_np) / np.where(peak_np > 0, peak_np, 1.0) * 100.0).min()), 2)
        total_ret_pct = round(float(eq_np[-1] - 100.0), 2)

        n_trades = len(trades)
        if n_trades > 0:
            rets_list = [t["net_ret_pct"] for t in trades]
            wins = [r for r in rets_list if r > 0]
            losses = [r for r in rets_list if r <= 0]
            win_rate = round(len(wins) / n_trades * 100.0, 1)
            avg_ret = round(float(np.mean(rets_list)), 2)
            avg_win = round(float(np.mean(wins)), 2) if wins else 0.0
            avg_loss = round(abs(float(np.mean(losses))), 2) if losses else 0.0
            avg_hold = round(float(np.mean([t["hold_days"] for t in trades])), 1)
            if wins and losses and avg_loss > 1e-9:
                payoff_ratio = round(avg_win / avg_loss, 2)
                profit_factor = round(sum(wins) / abs(sum(losses)), 2)
            elif wins and not losses:
                payoff_ratio = None
                profit_factor = None
            else:
                payoff_ratio = 0.0
                profit_factor = 0.0
        else:
            win_rate = avg_ret = avg_win = avg_loss = avg_hold = None
            payoff_ratio = profit_factor = None

        return {
            "key": key,
            "label": label,
            "mode": mode,
            "trade_count": n_trades,
            "has_open": has_open,
            "current_pos": int(pos),
            "pending_action": pending_act_type,
            "pending_reason": pending_act_reason,
            "open_entry_date": entry_date if pos != 0 else "",
            "open_ret_pct": open_ret_pct,
            "win_rate": win_rate,
            "avg_ret_pct": avg_ret,
            "avg_win_pct": avg_win,
            "avg_loss_pct": avg_loss,
            "payoff_ratio": payoff_ratio,
            "profit_factor": profit_factor,
            "total_ret_pct": total_ret_pct,
            "mdd_pct": mdd_pct,
            "avg_hold_days": avg_hold,
            "next_signal": next_signal_txt,
            "equity_curve": eq_curve,
            "pos_series": pos_series,
            "trades": trades,
        }

    b_lbl = f"·廣度≥{eff_min_breadth:.0f}%" if eff_min_breadth > 0 else ""
    if light_mode:
        strat_defs = [
            ("long_pure", f"🔴 C3 純做多主策略（≥{long_entry}{b_lbl} 進 / <{eff_long_exit} 出）", "long_only"),
        ]
    else:
        strat_defs = [
            ("long_pure", f"🔴 C3 純做多主策略（≥{long_entry}{b_lbl} 進 / <{eff_long_exit} 出）", "long_only"),
            ("both_pure", f"⚡ 多空雙向對照（多≥{long_entry}{b_lbl} / 空≤{short_entry}）", "both"),
            ("short_pure", f"🟢 純放空對照（≤{short_entry} 進 / >{eff_short_exit} 出）", "short_only"),
        ]

    strategies = {}
    order = []
    for s_key, s_lbl, s_mode in strat_defs:
        strategies[s_key] = _run_pure_sim(
            s_key, s_lbl, s_mode, long_entry, eff_long_exit, short_entry, eff_short_exit, eff_min_breadth
        )
        order.append(s_key)

    threshold_compare = []
    summary_text = ""
    if not light_mode:
        presets = [
            ("C3 升級主案（進1/出2｜≥65·廣度≥50%+強多豁免 / <40）", 65, 40, 50.0, 1, 2, True),
            ("舊版對照（進1/出1｜≥65·廣度≥50% / <40）", 65, 40, 50.0, 1, 1, False),
            ("雙2日確認（進2/出2｜≥65·廣度≥50%+強多豁免 / <40）", 65, 40, 50.0, 2, 2, True),
            ("純多不限廣度（進1/出2｜≥65 進 / <40 出）", 65, 40, 0.0, 1, 2, False),
            ("嚴格做多（進1/出2｜≥70·廣度≥50% 進 / <40 出）", 70, 40, 50.0, 1, 2, False),
        ]
        for idx_p, (p_lbl, p_li, p_lo, p_mb, p_ic, p_oc, p_ex) in enumerate(presets):
            res_p = _run_pure_sim(
                f"preset_{idx_p}", p_lbl, "long_only", p_li, p_lo, short_entry, eff_short_exit, p_mb,
                in_c=p_ic, out_c=p_oc, use_exempt=p_ex,
            )
            threshold_compare.append({
                "label": p_lbl,
                "long_entry": p_li,
                "long_exit": p_lo,
                "long_min_breadth": p_mb,
                "in_confirm_days": p_ic,
                "out_confirm_days": p_oc,
                "enable_strong_exempt": p_ex,
                "short_entry": short_entry,
                "short_exit": eff_short_exit,
                "is_current": (
                    p_li == long_entry
                    and p_lo == eff_long_exit
                    and abs(p_mb - eff_min_breadth) < 1e-6
                    and p_ic == eff_in_confirm
                    and p_oc == eff_out_confirm
                    and (p_mb <= 0.0 or p_ex == eff_use_exempt)
                ),
                "trade_count": res_p["trade_count"],
                "has_open": res_p["has_open"],
                "win_rate": res_p["win_rate"],
                "payoff_ratio": res_p["payoff_ratio"],
                "avg_ret_pct": res_p["avg_ret_pct"],
                "avg_hold_days": res_p["avg_hold_days"],
                "total_ret_pct": res_p["total_ret_pct"],
                "mdd_pct": res_p["mdd_pct"],
            })

        main_s = strategies["long_pure"]
        both_s = strategies["both_pure"]
        pr_txt = "全勝" if (main_s["payoff_ratio"] is None and main_s["trade_count"] > 0) else (
            f"{main_s['payoff_ratio']:.2f}" if main_s["payoff_ratio"] is not None else "—"
        )
        ex_lbl = f"+強多豁免" if (eff_use_exempt and eff_min_breadth > 0) else ""
        summary_text = (
            f"C3 純籌碼純做多主策略（進{eff_in_confirm}日/出{eff_out_confirm}日｜≥{long_entry}分{b_lbl}{ex_lbl} 進 / &lt;{eff_long_exit}分 出）"
            f"累積淨報酬 <b>{main_s['total_ret_pct']:+.1f}%</b>"
            f"（交易 {main_s['trade_count']} 筆｜賺賠比 <b>{pr_txt}</b>｜MDD <b>{main_s['mdd_pct']:.1f}%</b>），"
            f"對照多空雙向 <b>{both_s['total_ret_pct']:+.1f}%</b>、"
            f"同期買進持有 <b>{bh_total_ret:+.1f}%</b>（MDD {bh_mdd:.1f}%）。"
        )

    return {
        "valid": True,
        "dates": dates,
        "start_date": dates[0],
        "end_date": dates[-1],
        "total_days": n,
        "cost_pct": round_trip_cost_pct,
        "params": {
            "long_entry": long_entry,
            "long_exit": eff_long_exit,
            "long_min_breadth": eff_min_breadth,
            "short_entry": short_entry,
            "short_exit": eff_short_exit,
            "confirm_days": eff_in_confirm,
            "in_confirm_days": eff_in_confirm,
            "out_confirm_days": eff_out_confirm,
            "enable_strong_exempt": eff_use_exempt,
            "strong_exempt_score": eff_exempt_score,
            "strong_exempt_wave_ctrl": eff_exempt_wave,
            "strong_exempt_min_breadth": eff_exempt_breadth,
            "short_trend_max": short_trend_max,
            "short_stop_loss_pct": short_stop_loss_pct,
        },
        "param_warnings": param_warnings,
        "bh": {
            "total_ret_pct": bh_total_ret,
            "mdd_pct": bh_mdd,
            "equity_curve": bh_curve,
        },
        "strategies": strategies,
        "strategy_order": order,
        "threshold_compare": threshold_compare,
        "summary_text": summary_text,
    }


def extract_swing_status(sim_res: dict | None) -> dict:
    """從波段模擬回測結果萃取最新持倉與次日開盤訊號（以 C3 純做多主策略為準，供左側色點與主診斷卡共用）"""
    default_status = {
        "valid": False,
        "state": "unknown",
        "pos": 0,
        "pending_action": None,
        "has_pending": False,
        "sidebar_dot": "⚪",
        "badge_label": "波段資料累積中",
        "badge_level": "info",
        "next_signal": "資料累積中",
        "anchor_date": "",
        "entry_date": "",
        "open_ret_pct": None,
        "thresholds": "",
    }
    if not isinstance(sim_res, dict) or not sim_res.get("valid"):
        return default_status

    strats = sim_res.get("strategies") or {}
    main_s = strats.get("long_pure") or strats.get("both_pure")
    if not isinstance(main_s, dict):
        return default_status

    params = sim_res.get("params") or {}
    in_c = int(params.get("in_confirm_days", params.get("confirm_days", 1)))
    out_c = int(params.get("out_confirm_days", params.get("confirm_days", 2)))
    ex_flag = "E1" if params.get("enable_strong_exempt", False) else "E0"
    th_sig = (
        f"L{int(params.get('long_entry', 65))}/{int(params.get('long_exit', 40))}/"
        f"B{int(round(float(params.get('long_min_breadth', 50.0))))}/"
        f"{ex_flag}/I{in_c}O{out_c}"
    )

    pos = int(main_s.get("current_pos", 0) or 0)
    pa = main_s.get("pending_action")
    open_ret = main_s.get("open_ret_pct")
    entry_dt = str(main_s.get("open_entry_date", "") or "")
    anchor_dt = str(sim_res.get("end_date", "") or "")
    next_sig = str(main_s.get("next_signal", "") or "")

    ret_seg = f" {open_ret:+.1f}%" if open_ret is not None else ""
    if pa == "enter_long":
        state, dot, lbl, lvl = "pending_long", "🔺", "明日開盤進多", "bull"
    elif pa == "rev_to_long":
        state, dot, lbl, lvl = "pending_long", "🔺", "明日開盤進多", "bull"
    elif pa == "enter_short":
        state, dot, lbl, lvl = "pending_short", "▼", "明日開盤放空", "bear"
    elif pa == "rev_to_short":
        state, dot, lbl, lvl = "pending_short", "▼", "明日開盤多翻空", "bear"
    elif pa == "exit":
        state, dot, lbl, lvl = "pending_exit", "🟡", "明日開盤平倉", "warn"
    elif pos == 1:
        state, dot, lbl, lvl = "long", "🔴", f"波段持多中{ret_seg}", "bull"
    elif pos == -1:
        state, dot, lbl, lvl = "short", "🟢", f"波段持空中{ret_seg}", "bear"
    else:
        state, dot, lbl, lvl = "neutral", "⚪", "波段空手觀望", "info"

    return {
        "valid": True,
        "state": state,
        "pos": pos,
        "pending_action": pa,
        "has_pending": pa is not None,
        "sidebar_dot": dot,
        "badge_label": lbl,
        "badge_level": lvl,
        "next_signal": next_sig,
        "anchor_date": anchor_dt,
        "entry_date": entry_dt,
        "open_ret_pct": open_ret,
        "thresholds": th_sig,
    }


def build_z_tooltip_html(stock_title: str, ctrl5: float, z5: float | None) -> str:
    """建立「三大波段主力近 5 日控盤率與 60 日 Z-Score」懸浮說明 HTML"""
    z_line = (
        f"目前 <b>{stock_title}</b> 近 5 日三大波段主力控盤率為 <b>{ctrl5:+.1f}%</b>，"
        f"對應過去 60 日滾動 Z-Score 為 <b>{z5:+.2f}σ</b>。"
        if z5 is not None
        else f"目前 <b>{stock_title}</b> 近 5 日三大波段主力控盤率為 <b>{ctrl5:+.1f}%</b>（Z-Score 樣本累積中）。"
    )
    return (
        f"{z_line}<br><br>"
        "<b>為什麼要搭配 60 日 Z-Score？</b><br>"
        "不同個股成交量體質差異極大，透過標準分數可自動校準該檔股票的「平常波動尺度」：<br>"
        "• <b>Z ≥ +1.0σ：</b>主力近 5 日買超力道顯著高於過去 60 日常態（強勢吸籌）。<br>"
        "• <b>-1.0σ &lt; Z &lt; +1.0σ：</b>屬於該股日常正常換手波動。<br>"
        "• <b>Z ≤ -1.0σ：</b>主力近 5 日賣超力道顯著異常（積極出貨）。"
    )
