import numpy as np
import pandas as pd

# 知名高頻隔日沖券商分點名單（靜態黑名單；另有動態週轉與反手率偵測）
DAY_TRADE_BROKERS = {
    "凱基-台北",
    "凱基-松山",
    "凱基-站前",
    "凱基-虎尾",
    "凱基-市政",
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
    # 多空分數預設門檻（實測嚴進寬出 60/40/30/50 最佳）
    "bull_score_min": 60,
    "strong_bull_score_min": 70,
    "bear_score_max": 30,
    "long_exit_score": 40,
    "short_exit_score": 50,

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

# 純籌碼結構 5 大狀態判讀矩陣（100% 撇除技術面均線與漲跌；投信改為獨立觀察不重複計分）
SCENARIO_MATRIX = [
    {
        "id": 1,
        "type": "bull",
        "name": "🔥 1. 波段趨勢強多共振",
        "main_cond": "全體波段分點 20/60 日合力明確偏多，累計庫存站上 20 日庫存均線",
        "conc_cond": "10/20 日中線集中度與 5 日集中度同向偏多 ＋ 主力廣度 ≥ 65%（大戶／外資齊心）",
        "aux_cond": "融資清洗或點火、多頭借券回補或集保大戶增持；純籌碼分數 ≥ 70",
        "action": "趨勢面與動能面高度共振，屬籌碼最紮實的主升鎖碼格局。",
    },
    {
        "id": 2,
        "type": "bull",
        "name": "📈 2. 偏多吸籌／沉澱區",
        "main_cond": "全體波段分點合力轉正或庫存穩步墊高，大戶籌碼逐步由空翻多",
        "conc_cond": "中線集中度溫和偏正或止跌收斂，主力廣度未跌破 40%（無少數硬撐跡象）",
        "aux_cond": "常見融資清洗或集保大戶緩步承接；純籌碼分數 60 ～ 69",
        "action": "大資金已開始偏向集中且尚未過熱，持續追蹤集中度與外資廣度是否擴大。",
    },
    {
        "id": 3,
        "type": "neutral",
        "name": "⚪ 3. 籌碼中性／換手觀望",
        "main_cond": "全體波段分點 20 日淨進出幅度不大，累計庫存貼近 20 日均線橫向整理",
        "conc_cond": "10/20 日集中度介於 -2% ～ +2%，主力廣度落於 40% ～ 65% 中性區間",
        "aux_cond": "趨勢面與動能面互相抵銷，大資金未展現壓倒性方向；純籌碼分數 31 ～ 59",
        "action": "籌碼處於正常換手與平衡期，缺乏明確波段方向，宜等待主力庫存方向表態。",
    },
    {
        "id": 4,
        "type": "neutral",
        "name": "⚡ 4. 籌碼分歧／少數硬撐",
        "main_cond": "中線趨勢（全體波段分點）與短線動能方向衝突，或當日隔日沖佔比過高（≥ 8%）",
        "conc_cond": "5 日集中度為正但主力廣度 ≤ 40%（少數大戶硬撐、多數大戶偷跑），或外資與本土對作",
        "aux_cond": "常見散戶融資過熱、隔日沖拉高灌水，或僅少數分點逆勢承接",
        "action": "表面買盤與全體波段分點共識不一致，須提防單一主力撐盤失敗或隔日沖短線獲利了結。",
    },
    {
        "id": 5,
        "type": "bear",
        "name": "🟢 5. 波段全面發散（大戶撤退）",
        "main_cond": "全體波段分點 20/60 日合力持續倒貨，累計庫存跌破 20 日庫存均線向下",
        "conc_cond": "10/20 日與 5 日集中度轉負 ＋ 主力廣度 ≤ 35%（大戶／外資集體撤退）",
        "aux_cond": "散戶融資過熱、借券加壓或集保大戶流出（空頭背景借券回補不加分）；純籌碼分數 ≤ 30 或中線趨勢重挫",
        "action": "趨勢與動能同步偏空發散，大資金持續撤離且流向散戶，籌碼結構明顯不利多方。",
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

    profiles = {}
    for col in pure_cols:
        arr = pd.to_numeric(df_m[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        arr_lb = arr[lb_start:]

        net_1d = int(round(arr[-1])) if n >= 1 else 0
        net_5d = int(round(arr[-5:].sum())) if n >= 1 else 0
        net_10d = int(round(arr[-10:].sum())) if n >= 1 else 0
        net_20d = int(round(arr[-20:].sum())) if n >= 1 else 0
        net_60d = int(round(arr_lb.sum()))
        net_ytd = int(round(arr.sum()))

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
    cum_above_ma20 = bool(cum_now > cum_ma20) if abs(cum_now - cum_ma20) > 1e-6 else None

    return {
        "wave_broker_names": wave_cols,
        "broker_count": len(wave_cols),
        "net_1d": net_1d,
        "net_5d": net_5d,
        "net_10d": net_10d,
        "net_20d": net_20d,
        "net_60d": net_60d,
        "ctrl_5d_pct": ctrl_5d_pct,
        "ctrl_20d_pct": ctrl_20d_pct,
        "ctrl_60d_pct": ctrl_60d_pct,
        "ctrl_20d_z": ctrl_20d_z,
        "cum_now": int(round(cum_now)),
        "cum_ma20": int(round(cum_ma20)),
        "cum_above_ma20": cum_above_ma20,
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
    """價量籌碼背離視覺警示條（純視覺參考，不介入純籌碼健康分數計算）"""
    _ = (latest_close, trust_info, margin_info, sbl_info)
    p = STRATEGY_PARAMS
    amt_ok = (top3_5d_amount_ntd == 0.0) or (abs(top3_5d_amount_ntd) >= p["top3_min_amount_ntd"] * 0.5)

    agg_1d = wave_agg_info.get("net_1d") if isinstance(wave_agg_info, dict) else None
    agg_5d = wave_agg_info.get("net_5d") if isinstance(wave_agg_info, dict) else None
    agg_bull_ok = True if agg_5d is None else (agg_5d > 0)
    agg_bear_ok = True if agg_5d is None else (agg_5d < 0)

    dt_vol_pct = float((day_trade_info or {}).get("dt_vol_pct", 0.0) or 0.0)
    dt_buyers = (day_trade_info or {}).get("dt_buyers") or []

    # 1. 當日急拉但籌碼偏空／主力倒貨／隔日沖灌水（誘多出貨警訊）
    if price_1d_pct >= 3.0 and conviction_score is not None and conviction_score <= 40:
        trap_reasons = []
        if top3_1d is not None and top3_1d < 0:
            trap_reasons.append(f"三大波段主力趁拉高倒貨 {top3_1d:+,} 張")
        if agg_1d is not None and agg_1d < 0:
            trap_reasons.append(f"全體波段分點同步賣超 {agg_1d:+,} 張")
        if dt_vol_pct >= p["dt_today_vol_warn_pct"]:
            dt_who = f"（{'、'.join(dt_buyers[:2])}）" if dt_buyers else ""
            trap_reasons.append(f"隔日沖買超佔量 {dt_vol_pct:.1f}%{dt_who}")

        if trap_reasons or conviction_score <= p["bear_score_max"]:
            reason_txt = "；".join(trap_reasons) if trap_reasons else "中線波段分點仍處發散撤離狀態"
            return {
                "type": "warn",
                "title": "⚠️ 急拉籌碼背離（主力調節／隔日沖拉抬）",
                "desc": (
                    f"當日股價大漲 {price_1d_pct:+.2f}%，但籌碼健康分數僅 {conviction_score} 分（{reason_txt}）。"
                    "<br>屬短線拉抬但波段大戶趁機調節結構，須嚴防隔日開高倒貨與追高套牢風險。"
                ),
            }

    # 2. 近 5 日價漲籌碼散（空方頂背離）
    if (
        price_5d_pct >= 3.0
        and (top3_5d < 0 or (agg_5d is not None and agg_5d < 0))
        and agg_bear_ok
        and (
            (conc_5d is not None and conc_5d <= -p["conc_mod_pct"])
            or (conviction_score is not None and conviction_score <= 35)
        )
    ):
        conc_seg = f"且全市場 5 日集中度為 {conc_5d:+.2f}%" if conc_5d is not None else ""
        score_seg = f"（健康分數 {conviction_score} 分）" if conviction_score is not None else ""
        return {
            "type": "bear",
            "title": "⚠️ 價漲籌碼散（空方頂背離）",
            "desc": (
                f"近 5 日股價上漲 {price_5d_pct:+.2f}%，但全體波段分點逢高調節{conc_seg}{score_seg}。"
                "<br>代表大資金正趁拉抬派發籌碼，追高風險顯著升高。"
            ),
        }

    # 3. 當日急殺但籌碼偏多／主力逆勢護盤（壓低吸籌警訊）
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

    # 4. 近 5 日價跌籌碼收（多方底背離）
    if (
        price_5d_pct <= -3.0
        and top3_5d > 0
        and agg_bull_ok
        and amt_ok
        and (
            top3_5d_ctrl_pct >= p["top3_ctrl_mod_pct"]
            or (top3_5d_ctrl_z is not None and top3_5d_ctrl_z >= p["z_bull_min"])
            or (conviction_score is not None and conviction_score >= p["bull_score_min"])
        )
        and (conc_5d is not None and conc_5d >= p["conc_mod_pct"])
    ):
        return {
            "type": "bull",
            "title": "🧲 價跌籌碼收（多方底背離）",
            "desc": (
                f"近 5 日股價回檔 {price_5d_pct:+.2f}%，但全體波段分點與三大主力同步買超"
                f"且全市場 5 日集中度達 {conc_5d:+.2f}%。"
                "<br>代表大資金趁拉回承接籌碼，可留意下方承接力道與止穩訊號。"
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
        4. 短線集中度與廣度 (±10)：5日集中度 (±4) ＋ 主力分點廣度比含外資共識 (±6)
        5. 信用交易與情境借券 (±10)：融資四象限 (±5) ＋ 情境修正借券賣出 (±5)
    三、當日隔日沖灌水濾網（偏多時單向扣分 0 ～ -10 分）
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
        wave_20d_z = wave_agg_info.get("ctrl_20d_z")
        wave_above_ma20 = wave_agg_info.get("cum_above_ma20")
        wave_60d_net = int(wave_agg_info.get("net_60d", 0) or 0)

        if wave_20d_ctrl >= p["wave_agg_20d_strong_pct"] or (
            wave_20d_ctrl >= p["wave_agg_20d_mod_pct"] and wave_20d_z is not None and wave_20d_z >= p["z_bull_min"]
        ):
            trend_wave_score += 10
        elif wave_20d_ctrl >= p["wave_agg_20d_mod_pct"]:
            trend_wave_score += 6
        elif wave_20d_ctrl >= p["wave_agg_20d_mild_pct"]:
            trend_wave_score += 2
        elif wave_20d_ctrl <= -p["wave_agg_20d_strong_pct"] or (
            wave_20d_ctrl <= -p["wave_agg_20d_mod_pct"] and wave_20d_z is not None and wave_20d_z <= p["z_bear_max"]
        ):
            trend_wave_score -= 10
        elif wave_20d_ctrl <= -p["wave_agg_20d_mod_pct"]:
            trend_wave_score -= 6
        elif wave_20d_ctrl <= -p["wave_agg_20d_mild_pct"]:
            trend_wave_score -= 2

        if wave_above_ma20 is True:
            trend_wave_score += 3
        elif wave_above_ma20 is False:
            trend_wave_score -= 3

        if wave_60d_net > 0 and wave_60d_ctrl >= p["wave_agg_60d_mod_pct"]:
            trend_wave_score += 3
        elif wave_60d_net > 0:
            trend_wave_score += 1
        elif wave_60d_net < 0 and wave_60d_ctrl <= -p["wave_agg_60d_mod_pct"]:
            trend_wave_score -= 3
        elif wave_60d_net < 0:
            trend_wave_score -= 1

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

    # 1B. 中線集中度 10日／20日 (±10 分)
    trend_conc_score = 0
    if c20 is not None:
        if c20 >= p["conc_20d_strong_pct"]:
            trend_conc_score += 6
        elif c20 >= p["conc_20d_mod_pct"]:
            trend_conc_score += 4
        elif c20 > 0:
            trend_conc_score += 1
        elif c20 <= -p["conc_20d_strong_pct"]:
            trend_conc_score -= 6
        elif c20 <= -p["conc_20d_mod_pct"]:
            trend_conc_score -= 4
        elif c20 < 0:
            trend_conc_score -= 1

    if c10 is not None:
        if c10 >= p["conc_10d_strong_pct"]:
            trend_conc_score += 4
        elif c10 >= p["conc_10d_mod_pct"]:
            trend_conc_score += 2
        elif c10 > 0:
            trend_conc_score += 1
        elif c10 <= -p["conc_10d_strong_pct"]:
            trend_conc_score -= 4
        elif c10 <= -p["conc_10d_mod_pct"]:
            trend_conc_score -= 2
        elif c10 < 0:
            trend_conc_score -= 1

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
    # 二、短線動能面 (±20 分，佔 40%)
    # =========================================================
    conc5_score = 0
    if c5 is not None:
        is_c5_strong_bull = (c5 >= p["conc_strong_pct"]) or (c5 > 0 and c5_z is not None and c5_z >= p["z_bull_min"])
        is_c5_strong_bear = (c5 <= -p["conc_strong_pct"]) or (c5 < 0 and c5_z is not None and c5_z <= p["z_bear_max"])
        if is_c5_strong_bull:
            conc5_score = 4
        elif c5 >= p["conc_mod_pct"]:
            conc5_score = 2
        elif c5 > 0:
            conc5_score = 1
        elif is_c5_strong_bear:
            conc5_score = -4
        elif c5 <= -p["conc_mod_pct"]:
            conc5_score = -2
        elif c5 < 0:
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
                    breadth_score += 4
                    badges.append({
                        "label": f"🧭 主力共識 ({b5_pct:.0f}%)",
                        "level": "bull",
                        "detail": f"近 5 日波段分點 {buy_5d} 買 / {sell_5d} 賣，多數大戶方向一致偏多。",
                    })
                    if has_foreign_bull:
                        breadth_score += 2
                        badges.append({
                            "label": f"🌐 外資齊買 ({f5_buy}買/{f5_sell}賣)",
                            "level": "bull",
                            "detail": f"近 5 日外資分點共識度達 {f5_pct:.0f}%，屬外資集體同步買超。",
                        })
                    elif high_streak >= p["breadth_streak_days"]:
                        breadth_score += 2
                        badges.append({
                            "label": f"🔥 廣度連強 {high_streak} 日",
                            "level": "bull",
                            "detail": f"追蹤波段分點已連續 {high_streak} 個交易日維持 60% 以上偏多共識。",
                        })
                elif b5_pct <= p["breadth_hold_warn_pct"]:
                    breadth_score -= 3
                    few_holding_up = True
                    badges.append({
                        "label": f"⚠️ 少數主力硬撐 ({b5_pct:.0f}%)",
                        "level": "warn",
                        "detail": f"5 日集中度雖為正 ({c5:+.1f}%)，但追蹤波段分點僅 {buy_5d} 買 / {sell_5d} 賣，多數大戶實為調節。",
                    })
            elif c5 is not None and c5 < 0:
                if b5_pct <= p["breadth_bear_pct"]:
                    breadth_score -= 4
                    badges.append({
                        "label": f"📉 主力集體撤退 ({b5_pct:.0f}%)",
                        "level": "bear",
                        "detail": f"近 5 日波段分點僅 {buy_5d} 買 / {sell_5d} 賣，搭配負集中度確認大戶全面撤離。",
                    })
                    if has_foreign_bear:
                        breadth_score -= 2
                        badges.append({
                            "label": f"🌐 外資齊賣 ({f5_buy}買/{f5_sell}賣)",
                            "level": "bear",
                            "detail": f"近 5 日外資分點多方共識僅 {f5_pct:.0f}%，呈現外資集體同步倒貨。",
                        })
            else:
                if b5_pct >= p["breadth_bull_pct"]:
                    breadth_score += 3
                elif b5_pct <= p["breadth_bear_pct"]:
                    breadth_score -= 3

    breadth_score = max(-6, min(6, breadth_score))
    mom_conc_breadth_score = max(-10, min(10, conc5_score + breadth_score))

    # 2B. 融資四象限 (±5 分) ＋ 情境修正借券賣出 (±5 分)
    margin_score = 0
    margin_quadrant = 0
    is_heavy_dt = bool((day_trade_info or {}).get("is_heavy_day_trade", False))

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
            if (c5 is not None and c5 > 0) and dom_support and (not is_heavy_dt):
                margin_quadrant = 1
                margin_score = 3
                badges.append({
                    "label": f"🔥 主力融資點火 (5日 {m_5d:+,}張)",
                    "level": "bull",
                    "detail": f"融資增加 {m_pct:+.1f}% 且配合正集中度與本土波段買盤／高廣度，研判為大戶槓桿點火。",
                })
            else:
                margin_quadrant = 2
                margin_score = -5
                badges.append({
                    "label": f"⚠️ 散戶融資過熱 (5日 {m_5d:+,}張)",
                    "level": "bear",
                    "detail": f"融資大增 {m_pct:+.1f}%，但集中度轉負或主力廣度不足，籌碼流向高槓桿散戶。",
                })
        elif m_drop:
            if (c5 is not None and c5 > 0) or (breadth_valid and b5_pct >= p["margin_quad_clean_breadth"]):
                margin_quadrant = 3
                margin_score = 5
                badges.append({
                    "label": f"🧹 融資清洗 (5日 {m_5d:+,}張)",
                    "level": "bull",
                    "detail": f"融資減肥 {m_pct:+.1f}% 同時伴隨正集中度或高主力廣度，屬典型散戶停損、主力承接。",
                })
            elif (c5 is not None and c5 < 0) and ((not breadth_valid) or b5_pct <= p["margin_quad_bear_breadth"]):
                margin_quadrant = 4
                margin_score = -3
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
                sbl_score = 5
                sbl_mode = "bull_cover"
                badges.append({
                    "label": f"🚀 借券回補 (5日 {sbl_5d:+,}張/{sbl_pct:+.1f}%)",
                    "level": "bull",
                    "detail": "偏多或止穩籌碼背景下借券餘額顯著減少，空方認輸回補提供籌碼支撐。",
                })
        elif sbl_vol_ok and sbl_5d > 0 and (sbl_pct >= p["sbl_surge_5d_pct"] or (sbl_z is not None and sbl_z >= p["z_bull_min"])):
            sbl_mode = "bear_surge"
            if trend_wave_score >= 6 and c5 is not None and c5 > 0:
                sbl_score = -2
                badges.append({
                    "label": f"⚡ 偏多對作借券增 (5日 {sbl_5d:+,}張)",
                    "level": "warn",
                    "detail": "波段籌碼偏多但借券空單增加，屬多空對作或避險鎖單（減輕扣分，留意軋空）。",
                })
            else:
                sbl_score = -5
                badges.append({
                    "label": f"🐻 借券空單加壓 (5日 {sbl_5d:+,}張/{sbl_pct:+.1f}%)",
                    "level": "bear",
                    "detail": "外資／法人借券賣出餘額顯著增加，空方放空壓力升溫。",
                })

    mom_credit_sbl_score = max(-10, min(10, margin_score + sbl_score))
    momentum_score = max(-20, min(20, mom_conc_breadth_score + mom_credit_sbl_score))

    # =========================================================
    # 三、當日隔日沖灌水濾網（偏多時單向扣分 0 ～ -10 分）
    # =========================================================
    raw_before_dt = 50 + trend_score + momentum_score
    dt_score = 0
    dt_vol_pct = float((day_trade_info or {}).get("dt_vol_pct", 0.0) or 0.0)
    dt_buyers = (day_trade_info or {}).get("dt_buyers") or []
    is_bull_biased = (raw_before_dt > 50) or (c5 is not None and c5 > 0) or (trend_wave_score > 0)

    if is_bull_biased and dt_vol_pct >= p["dt_today_vol_warn_pct"]:
        if dt_vol_pct >= p["dt_today_vol_high_pct"]:
            dt_score = -10
        elif dt_vol_pct >= p["dt_today_vol_mid_pct"]:
            dt_score = -6
        else:
            dt_score = -3
        dt_names_txt = "、".join(dt_buyers[:3])
        badges.append({
            "label": f"⚡ 隔日沖介入 ({dt_vol_pct:.1f}%)",
            "level": "warn",
            "detail": f"當日隔日沖熱點（{dt_names_txt}）買超佔成交量 {dt_vol_pct:.1f}%，提防隔日開高倒貨賣壓。",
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
    short_exit_max = int(p.get("short_exit_score", 50))

    # --- 動態拆解「籌碼分數」主因與次因 ---
    trend_parts = []
    if wave_20d_net is not None and wave_20d_ctrl is not None:
        ma_seg = "且庫存站上均線" if wave_above_ma20 is True else ("且庫存跌破均線" if wave_above_ma20 is False else "")
        if trend_wave_score >= 6:
            trend_parts.append(f"全體波段分點 20 日買超 {wave_20d_net:+,} 張（控盤 {wave_20d_ctrl:+.1f}%）{ma_seg}")
        elif trend_wave_score <= -6:
            trend_parts.append(f"全體波段分點 20 日賣超 {wave_20d_net:+,} 張（控盤 {wave_20d_ctrl:+.1f}%）{ma_seg}")
        elif trend_wave_score != 0:
            dir_w = "偏多承接" if trend_wave_score > 0 else "溫和調節"
            trend_parts.append(f"全體波段分點 20 日{dir_w} {wave_20d_net:+,} 張")
    elif trend_wave_score != 0:
        dir_t3 = "買超" if top3_5d >= 0 else "賣超"
        trend_parts.append(f"三大波段主力近 5 日{dir_t3} {top3_5d:+,} 張")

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
    elif breadth_score >= 4 and b5_pct is not None:
        mom_parts.append(f"主力廣度達 {b5_pct:.0f}% 齊買")
    elif breadth_score <= -4 and b5_pct is not None:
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

    dt_note = f"當日隔日沖佔量 {dt_vol_pct:.1f}%（{dt_score:+d}）" if dt_score < 0 else "隔日沖無灌水"

    if heavy_dt_distortion:
        pre_dt_score = int(max(0, min(100, raw_before_dt)))
        hold_seg = f"、主力廣度僅 {b5_pct:.0f}% 少數硬撐（{breadth_score:+d}）" if (few_holding_up and b5_pct is not None) else ""
        desc = (
            f"<b>主要扣分：</b>原本合計可達 {pre_dt_score} 分，但{dt_note}{hold_seg}，將總分拉低至 {conviction_score} 分。"
            f"<br><b>其他因子：</b>中線趨勢（{trend_score:+d}）與短線動能（{momentum_score:+d}）。"
        )
    elif trend_score >= 4 and momentum_score >= 4:
        t_txt = "、".join(trend_parts[:2]) or "中線波段偏多"
        m_txt = "、".join(mom_parts[:2]) or "短線動能偏多"
        desc = (
            f"<b>主要加分：</b>中線波段鎖碼（{trend_score:+d}）— {t_txt}；短線動能同步加分（{momentum_score:+d}）— {m_txt}。"
            f"<br><b>其他因子：</b>{dt_note}。"
        )
    elif trend_score <= -4 and momentum_score <= -4:
        t_txt = "、".join(trend_parts[:2]) or "中線波段偏空"
        m_txt = "、".join(mom_parts[:2]) or "短線動能偏空"
        desc = (
            f"<b>主要扣分：</b>中線波段撤離（{trend_score:+d}）— {t_txt}；短線動能同步偏空（{momentum_score:+d}）— {m_txt}。"
            f"<br><b>其他因子：</b>{dt_note}。"
        )
    elif (trend_score >= 5 and momentum_score <= -4) or (trend_score <= -5 and momentum_score >= 4):
        if trend_score > 0:
            p_main = f"中線波段偏多（{trend_score:+d}）— {'、'.join(trend_parts[:2])}" if trend_parts else f"中線波段偏多（{trend_score:+d}）"
            p_sub = f"短線動能偏空（{momentum_score:+d}）— {'、'.join(mom_parts[:2])}" if mom_parts else f"短線動能偏空（{momentum_score:+d}）"
        else:
            p_main = f"中線波段偏空（{trend_score:+d}）— {'、'.join(trend_parts[:2])}" if trend_parts else f"中線波段偏空（{trend_score:+d}）"
            p_sub = f"短線動能偏多（{momentum_score:+d}）— {'、'.join(mom_parts[:2])}" if mom_parts else f"短線動能偏多（{momentum_score:+d}）"
        desc = f"<b>多空拉扯：</b>{p_main}，與{p_sub}互相抵銷。<br><b>其他因子：</b>{dt_note}。"
    elif abs(trend_score) >= 6:
        t_txt = "、".join(trend_parts[:2])
        t_seg = f"（{trend_score:+d}）— {t_txt}" if t_txt else f"（{trend_score:+d}）"
        m_word = "僅微偏多" if momentum_score > 0 else ("僅微偏空" if momentum_score < 0 else "持平")
        m_extra = f"（{'、'.join(mom_parts[:1])}）" if mom_parts else ""
        if trend_score < 0:
            desc = f"<b>主要扣分：</b>中線波段撤離{t_seg}。<br><b>其他因子：</b>短線動能{m_word}（{momentum_score:+d}）{m_extra}，{dt_note}。"
        else:
            desc = f"<b>主要加分：</b>中線波段吸籌{t_seg}。<br><b>其他因子：</b>短線動能{m_word}（{momentum_score:+d}）{m_extra}，{dt_note}。"
    elif abs(momentum_score) >= 5:
        m_txt = "、".join(mom_parts[:2])
        m_seg = f"（{momentum_score:+d}）— {m_txt}" if m_txt else f"（{momentum_score:+d}）"
        t_word = "略偏多" if trend_score > 0 else ("略偏空" if trend_score < 0 else "持平")
        if momentum_score > 0:
            desc = f"<b>主要加分：</b>短線動能轉強{m_seg}。<br><b>其他因子：</b>中線波段趨勢{t_word}（{trend_score:+d}），{dt_note}。"
        else:
            desc = f"<b>主要扣分：</b>短線動能轉弱{m_seg}。<br><b>其他因子：</b>中線波段趨勢{t_word}（{trend_score:+d}），{dt_note}。"
    else:
        all_p = "、".join((trend_parts[:1] + mom_parts[:1]))
        p_seg = f"（{all_p}）" if all_p else ""
        desc = f"<b>力道溫和：</b>中線趨勢（{trend_score:+d}）與短線動能（{momentum_score:+d}）多空互抵{p_seg}。<br><b>其他因子：</b>{dt_note}。"

    # --- 判定 5 大籌碼結構與「籌碼格局」短條列 ---
    if conviction_score >= strong_bull_min and trend_score > 0 and (not few_holding_up):
        sc_id = 1
        sc_type = "bull"
        sub_type = "波段強多共振"
        title = f"🔥 籌碼結構：1. 波段趨勢強多共振（≥{strong_bull_min} 分）"
        if margin_quadrant == 3 or sbl_mode == "bull_cover":
            action = f"<b>大戶齊心、散戶／空單退場</b>｜中短線資金方向高度一致、結構紮實。<br><b>轉折觀察：</b>籌碼分數未跌破波段出場線（&lt;{long_exit_min}）前皆維持偏多視角。"
        else:
            action = f"<b>趨勢與動能同步點火</b>｜全體波段分點與市場集中度高度共振。<br><b>轉折觀察：</b>籌碼分數未跌破波段出場線（&lt;{long_exit_min}）前皆維持偏多視角。"
    elif conviction_score <= bear_max or (trend_score <= -12 and conviction_score < 45):
        sc_id = 5
        sc_type = "bear"
        sub_type = "波段全面發散"
        if conviction_score <= bear_max:
            title = f"🟢 籌碼結構：5. 波段全面發散（≤{bear_max} 分｜大戶撤退）"
            action = f"<b>中短線同步潰散</b>｜波段主力持續撤離且籌碼流向散戶，結構明顯不利多方。<br><b>轉折觀察：</b>須等籌碼分數回升突破空方出場線（&gt;{short_exit_max}）與主力止賣。"
        else:
            title = f"🟢 籌碼結構：5. 波段全面發散（中線趨勢重挫 {trend_score:+d}｜大戶撤退）"
            action = f"<b>中線走空、短線暫歇</b>｜總分 {conviction_score} 雖在中性區間，但中線趨勢已達重挫警戒（{trend_score:+d}），大戶仍在撤退而非築底。<br><b>轉折觀察：</b>須等波段分點停止倒貨、庫存重返 20 日均線後再看止穩。"
    elif few_holding_up or trend_mom_conflict or heavy_dt_distortion:
        sc_id = 4
        sc_type = "neutral"
        sub_type = "籌碼分歧"
        title = "⚡ 籌碼結構：4. 籌碼分歧（趨勢動能衝突／少數硬撐）"
        if heavy_dt_distortion:
            action = f"<b>隔日沖拉抬灌水</b>｜當日隔日沖佔量達 {dt_vol_pct:.1f}%，表面買盤缺乏波段大戶跟進。<br><b>轉折觀察：</b>須提防隔日開高倒貨賣壓。"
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
        if trend_score <= -4:
            action = "<b>中性偏弱、整理觀望</b>｜多空力道大致平衡但中線波段略偏調節。<br><b>轉折觀察：</b>靜待全體波段分點重新轉買表態。"
        elif trend_score >= 4:
            action = f"<b>中性偏多、蓄勢待發</b>｜中線波段分點略占上風但短線動能尚未點火。<br><b>轉折觀察：</b>追蹤籌碼分數是否突破做多門檻（≥{bull_min}）。"
        else:
            action = "<b>多空平衡、量縮換手</b>｜大資金尚未展現單邊波段傾向。<br><b>轉折觀察：</b>靜待全體波段分點庫存方向表態。"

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


def compute_score_backtest(
    df_price_full: pd.DataFrame,
    df_health: pd.DataFrame,
    horizons: tuple[int, ...] = (5, 10, 20),
) -> dict:
    """保留向下相容之純籌碼分數區間固定天期回測函式"""
    empty_res = {"rows": [], "filter_rows": [], "total_scored_days": 0, "verdict": ""}
    if df_price_full is None or df_price_full.empty or df_health is None or df_health.empty:
        return empty_res

    bull_min = STRATEGY_PARAMS["bull_score_min"]
    strong_bull_min = STRATEGY_PARAMS["strong_bull_score_min"]
    bear_max = STRATEGY_PARAMS["bear_score_max"]

    df = (
        df_price_full[["date", "close"]]
        .sort_values("date")
        .merge(df_health[["date", "health_score"]], on="date", how="left")
        .reset_index(drop=True)
    )
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["health_score"] = pd.to_numeric(df["health_score"], errors="coerce")
    for h in horizons:
        df[f"fwd_{h}d"] = (df["close"].shift(-h) / df["close"] - 1.0) * 100.0

    scored = df.dropna(subset=["health_score"]).copy()
    if scored.empty:
        return empty_res

    buckets = [
        (f"≥ {strong_bull_min} 分（強力共振）", "bull", lambda d: d["health_score"] >= strong_bull_min),
        (f"{bull_min} ～ {strong_bull_min - 1} 分（偏多吸籌）", "warn", lambda d: (d["health_score"] >= bull_min) & (d["health_score"] < strong_bull_min)),
        (f"{bear_max + 1} ～ {bull_min - 1} 分（中性分歧）", "info", lambda d: (d["health_score"] > bear_max) & (d["health_score"] < bull_min)),
        (f"≤ {bear_max} 分（明顯偏空）", "bear", lambda d: d["health_score"] <= bear_max),
    ]
    rows = []
    for label, level, cond_fn in buckets:
        sub = scored[cond_fn(scored)]
        row_item = {"label": label, "level": level, "days": int(len(sub)), "stats": {}}
        for h in horizons:
            rets = sub[f"fwd_{h}d"].dropna()
            cnt = int(len(rets))
            row_item["stats"][h] = {
                "count": cnt,
                "long_wr": round(float((rets > 0).mean()) * 100.0, 1) if cnt > 0 else None,
                "short_wr": round(float((rets < 0).mean()) * 100.0, 1) if cnt > 0 else None,
                "avg_ret": round(float(rets.mean()), 2) if cnt > 0 else None,
            }
        rows.append(row_item)

    return {"rows": rows, "filter_rows": [], "total_scored_days": int(len(scored)), "verdict": ""}


def simulate_swing_backtest(
    df_price_full: pd.DataFrame,
    df_health: pd.DataFrame,
    long_entry: int = 60,
    long_exit: int = 40,
    short_entry: int = 30,
    short_exit: int = 50,
    round_trip_cost_pct: float = 0.5,
    confirm_days: int = 1,
    short_trend_max: int = -10,
    short_stop_loss_pct: float = 0.0,
) -> dict:
    """
    100% 純籌碼波段進出模擬回測引擎（次日開盤進出｜不含均線）：
    - confirm_days: 連續 N 日達標才觸發進出場，過濾單日鋸齒雜訊
    - short_trend_max: 放空須同時滿足中線趨勢面 <= short_trend_max（預設 -10）
    - short_stop_loss_pct: 放空收盤未實現虧損達此上限時，次日開盤強制回補防軋空（0=關閉）
    """
    param_warnings = []
    eff_long_exit = int(long_exit)
    eff_short_exit = int(short_exit)
    eff_confirm = max(1, int(confirm_days))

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
            f"放空進場分數 (≤{short_entry}) 高於或等於做多進場分數 (≥{long_entry})，多空雙向策略無法同時成立，請調低放空進場或調高做多進場。"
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
            "short_entry": short_entry,
            "short_exit": eff_short_exit,
            "confirm_days": eff_confirm,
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
    health_cols = ["date", "health_score"] + (["trend_score"] if "trend_score" in df_health.columns else [])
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
    if "trend_score" in df.columns:
        df["trend_score"] = pd.to_numeric(df["trend_score"], errors="coerce")
    else:
        df["trend_score"] = np.nan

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
    ) -> dict:
        safe_l_out = min(l_out, l_in)
        safe_s_out = max(s_out, s_in)

        pos = 0
        entry_idx = -1
        entry_px = 0.0
        entry_date = ""
        entry_score = 0.0
        realized_eq = 100.0
        pending_action = None
        trades = []
        eq_curve = []

        # 連續達標天數計數器（抗單日鋸齒）
        cnt_long_in = 0
        cnt_long_out = 0
        cnt_short_in = 0
        cnt_short_out = 0

        for i in range(n):
            exec_px = float(open_arr[i]) if (pd.notna(open_arr[i]) and open_arr[i] > 0) else float(close_arr[i])

            if pending_action is not None:
                act_type, act_reason, sig_sc = pending_action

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

                if act_type in ("enter_long", "rev_to_long"):
                    pos = 1
                    entry_idx = i
                    entry_px = exec_px
                    entry_date = dates[i]
                    entry_score = sig_sc
                elif act_type in ("enter_short", "rev_to_short"):
                    pos = -1
                    entry_idx = i
                    entry_px = exec_px
                    entry_date = dates[i]
                    entry_score = sig_sc

                pending_action = None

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
            if pd.isna(sc_i):
                continue

            # 更新各條件連續達標天數
            trend_short_ok = True if pd.isna(tr_i) else (tr_i <= short_trend_max)
            cond_long_in = (mode in ("long_only", "both")) and (sc_i >= l_in) and (l_in > s_in or mode == "long_only")
            cond_long_out = sc_i < safe_l_out
            cond_short_in = (mode in ("short_only", "both")) and (sc_i <= s_in) and trend_short_ok and (l_in > s_in or mode == "short_only")
            cond_short_out = sc_i > safe_s_out

            cnt_long_in = cnt_long_in + 1 if cond_long_in else 0
            cnt_long_out = cnt_long_out + 1 if cond_long_out else 0
            cnt_short_in = cnt_short_in + 1 if cond_short_in else 0
            cnt_short_out = cnt_short_out + 1 if cond_short_out else 0

            can_long = cnt_long_in >= eff_confirm
            can_short = cnt_short_in >= eff_confirm

            if pos == 1:
                if can_short:
                    pending_action = ("rev_to_short", f"連{eff_confirm}日翻空 (≤{s_in}且趨勢≤{short_trend_max})", sc_i)
                elif cnt_long_out >= eff_confirm:
                    pending_action = ("exit", f"連{eff_confirm}日轉弱 (<{safe_l_out})", sc_i)
            elif pos == -1:
                short_unr_raw = (entry_px - cl_i) / entry_px if entry_px > 0 else 0.0
                hit_short_sl = (sl_dec > 0.0) and (short_unr_raw <= -sl_dec)
                if can_long:
                    pending_action = ("rev_to_long", f"連{eff_confirm}日翻多 (≥{l_in})", sc_i)
                elif hit_short_sl:
                    pending_action = ("exit", f"放空停損 (≤-{short_stop_loss_pct:.0f}%)", sc_i)
                elif cnt_short_out >= eff_confirm:
                    pending_action = ("exit", f"連{eff_confirm}日轉強 (>{safe_s_out})", sc_i)
            else:
                if can_long:
                    pending_action = ("enter_long", f"連{eff_confirm}日 ≥{l_in} 分", sc_i)
                elif can_short:
                    pending_action = ("enter_short", f"連{eff_confirm}日 ≤{s_in} 分且趨勢≤{short_trend_max}", sc_i)

        has_open = False
        open_dir_txt = "空手觀望"
        open_ret_pct = None
        if pos != 0:
            has_open = True
            last_cl = float(close_arr[-1])
            raw_unr = ((last_cl - entry_px) / entry_px) if pos == 1 else ((entry_px - last_cl) / entry_px)
            net_unr = raw_unr - half_cost
            open_ret_pct = round(net_unr * 100.0, 2)
            dir_str = "做多" if pos == 1 else "放空"
            open_dir_txt = f"持有{dir_str}中（{entry_date[5:]}進場｜未實現 {open_ret_pct:+.1f}%）"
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
            pa_type, pa_reason, _ = pending_action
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
            "trades": trades,
        }

    strat_defs = [
        ("both_pure", f"⚡ 純籌碼多空雙向（多≥{long_entry} / 空≤{short_entry}）", "both"),
        ("long_pure", f"🔴 純籌碼純做多（≥{long_entry} 進 / <{eff_long_exit} 出）", "long_only"),
        ("short_pure", f"🟢 純籌碼純放空（≤{short_entry} 進 / >{eff_short_exit} 出）", "short_only"),
    ]

    strategies = {}
    order = []
    for s_key, s_lbl, s_mode in strat_defs:
        strategies[s_key] = _run_pure_sim(
            s_key, s_lbl, s_mode, long_entry, eff_long_exit, short_entry, eff_short_exit
        )
        order.append(s_key)

    presets = [
        ("嚴進寬出主案（多≥60/<40 ｜ 空≤30/>50）", 60, 40, 30, 50),
        ("寬鬆標準（多≥55/<40 ｜ 空≤35/>50）", 55, 40, 35, 50),
        ("中庸偏多（多≥60/<45 ｜ 空≤35/>50）", 60, 45, 35, 50),
        ("嚴格做多（多≥65/<45 ｜ 空≤35/>50）", 65, 45, 35, 50),
        ("極端共振（多≥70/<45 ｜ 空≤30/>50）", 70, 45, 30, 50),
    ]
    threshold_compare = []
    for idx_p, (p_lbl, p_li, p_lo, p_si, p_so) in enumerate(presets):
        res_p = _run_pure_sim(f"preset_{idx_p}", p_lbl, "both", p_li, p_lo, p_si, p_so)
        threshold_compare.append({
            "label": p_lbl,
            "long_entry": p_li,
            "long_exit": p_lo,
            "short_entry": p_si,
            "short_exit": p_so,
            "is_current": (
                p_li == long_entry and p_lo == eff_long_exit and p_si == short_entry and p_so == eff_short_exit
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

    main_s = strategies["both_pure"]
    long_s = strategies["long_pure"]
    short_s = strategies["short_pure"]
    pr_txt = "全勝" if (main_s["payoff_ratio"] is None and main_s["trade_count"] > 0) else (
        f"{main_s['payoff_ratio']:.2f}" if main_s["payoff_ratio"] is not None else "—"
    )
    sl_tag = f"｜放空停損 -{short_stop_loss_pct:.0f}%" if sl_dec > 0 else ""
    summary_text = (
        f"純籌碼多空雙向（連{eff_confirm}日確認｜多≥{long_entry} / 空≤{short_entry}且趨勢≤{short_trend_max}{sl_tag}）"
        f"累積淨報酬 <b>{main_s['total_ret_pct']:+.1f}%</b>"
        f"（交易 {main_s['trade_count']} 筆｜賺賠比 <b>{pr_txt}</b>｜MDD <b>{main_s['mdd_pct']:.1f}%</b>），"
        f"其中純做多 <b>{long_s['total_ret_pct']:+.1f}%</b>、純放空 <b>{short_s['total_ret_pct']:+.1f}%</b>，"
        f"對比同期買進持有 <b>{bh_total_ret:+.1f}%</b>（MDD {bh_mdd:.1f}%）。"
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
            "short_entry": short_entry,
            "short_exit": eff_short_exit,
            "confirm_days": eff_confirm,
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
    """從波段模擬回測結果萃取最新持倉與次日開盤訊號，供左側清單色點與主診斷卡共用"""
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
    }
    if not isinstance(sim_res, dict) or not sim_res.get("valid"):
        return default_status

    main_s = (sim_res.get("strategies") or {}).get("both_pure")
    if not isinstance(main_s, dict):
        return default_status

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
        state, dot, lbl, lvl = "pending_long", "🔺", "明日開盤空翻多", "bull"
    elif pa == "enter_short":
        state, dot, lbl, lvl = "pending_short", "🔻", "明日開盤放空", "bear"
    elif pa == "rev_to_short":
        state, dot, lbl, lvl = "pending_short", "🔻", "明日開盤多翻空", "bear"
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
