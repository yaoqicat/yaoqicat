# app.py 修复版（适配新版本 Streamlit）
# 主要修复：
# - 替换 st.experimental_rerun -> st.rerun
# - 用 streamlit-autorefresh 实现未平仓页自动刷新
# - 移除 experimental_set_query_params
#
# 启动：streamlit run app.py
# 数据库存储：./data/trading_coach.db

import os
import sqlite3
import uuid
import time
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests

# 自动刷新组件（没有也不报错）
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

# 可选学习模块
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import brier_score_loss
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

# 行情（优先 TQSDK）
TQ_AVAILABLE = False
try:
    from tqsdk import TqApi, TqAuth
    TQ_AVAILABLE = True
except Exception:
    pass

APP_TITLE = "📈 私人交易教练（国内期货·网页版）"
DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "trading_coach.db")

st.set_page_config(page_title=APP_TITLE, layout="wide")
os.makedirs(DATA_DIR, exist_ok=True)

# 常见期货合约乘数（请按需核对）
CONTRACT_MULTIPLIER = {
    "SHFE.rb": 10, "SHFE.hc": 10, "SHFE.ru": 10, "SHFE.cu": 5, "SHFE.al": 5,
    "DCE.i": 100, "DCE.j": 100, "DCE.jm": 60, "DCE.m": 10, "DCE.p": 10,
    "CZCE.MA": 10, "CZCE.TA": 5, "INE.sc": 1000,
}

# ============ 数据库 ============
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        username TEXT UNIQUE NOT NULL,
        password_hash BLOB NOT NULL,
        created_at TEXT NOT NULL
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS trades (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        contract TEXT NOT NULL,
        side TEXT NOT NULL,
        qty REAL NOT NULL,
        multiplier REAL NOT NULL,
        entry_price REAL NOT NULL,
        stop_price REAL,
        target_price REAL,
        open_time TEXT NOT NULL,
        exit_price REAL,
        close_time TEXT,
        setup_tag TEXT,
        behavior_tags TEXT,
        notes TEXT,
        pnl REAL,
        r REAL,
        hold_minutes REAL,
        commission REAL,
        fees REAL
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS alerts (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        ts TEXT NOT NULL,
        message TEXT NOT NULL
    )
    """)
    conn.commit()
    conn.close()

# ============ 用户与安全 ============
import bcrypt
def hash_password(pw: str) -> bytes:
    return bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt())
def check_password(pw: str, hashed: bytes) -> bool:
    try:
        return bcrypt.checkpw(pw.encode("utf-8"), hashed)
    except Exception:
        return False
def create_user(username: str, password: str) -> bool:
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO users (id, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (str(uuid.uuid4()), username, hash_password(password), datetime.now().isoformat()),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()
def authenticate(username: str, password: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT id, username, password_hash FROM users WHERE username=?", (username,))
    row = cur.fetchone()
    conn.close()
    if row and check_password(password, row[2]):
        return {"id": row[0], "username": row[1]}
    return None

# ============ 行情与指标 ============
class QuoteService:
    def __init__(self, provider: str = "tqsdk", tq_user: Optional[str] = None, tq_pass: Optional[str] = None):
        self.provider = provider if (provider == "tqsdk" and TQ_AVAILABLE) else "none"
        self.api = None
        if self.provider == "tqsdk":
            try:
                self.api = TqApi(auth=TqAuth(tq_user, tq_pass)) if tq_user and tq_pass else TqApi()
            except Exception as e:
                st.warning(f"TQSDK 初始化失败：{e}。实时行情不可用。")
                self.provider = "none"

    def get_last(self, contract: str) -> Optional[float]:
        if self.provider != "tqsdk" or self.api is None:
            return None
        try:
            q = self.api.get_quote(contract)
            self.api.wait_update(deadline=time.time() + 1.5)
            return float(q.last_price) if q.last_price else None
        except Exception:
            return None

    def get_kline(self, contract: str, duration_sec: int = 60, length: int = 240) -> Optional[pd.DataFrame]:
        if self.provider != "tqsdk" or self.api is None:
            return None
        try:
            ks = self.api.get_kline_serial(contract, duration_sec, data_length=length)
            self.api.wait_update(deadline=time.time() + 1.5)
            try:
                df = ks.to_dataframe()
            except Exception:
                df = pd.DataFrame(ks)
            if df is None or df.empty:
                return None
            df = df.rename(columns={'datetime':'datetime','open':'open','high':'high','low':'low','close':'close'})
            if "datetime" in df.columns:
                df["datetime"] = pd.to_datetime(df["datetime"], unit="ns", errors="coerce")
            return df[["datetime","open","high","low","close"]].dropna()
        except Exception:
            return None

    def close(self):
        try:
            if self.api:
                self.api.close()
        except Exception:
            pass

def side_sign(side: str) -> int:
    return 1 if side in ["多","long","buy","Buy"] else -1
def infer_multiplier(contract: str) -> float:
    for k,v in CONTRACT_MULTIPLIER.items():
        if contract.startswith(k):
            return float(v)
    return 1.0
def compute_pnl(entry: float, price: float, qty: float, side: str, multiplier: float) -> float:
    return (price - entry) * side_sign(side) * qty * multiplier
def compute_r(pnl: float, entry: float, stop: Optional[float], qty: float, mult: float) -> Optional[float]:
    if not stop or stop <= 0:
        return None
    risk_abs = abs(entry - stop) * qty * mult
    return None if risk_abs <= 0 else pnl / risk_abs
def compute_atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    if df is None or len(df) < period + 2:
        return None
    close_prev = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - close_prev).abs(),
        (df["low"] - close_prev).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean().iloc[-1]
    return float(atr) if pd.notna(atr) else None

# ============ 数据读写 ============
def add_trade(user_id: str, data: Dict[str, Any]) -> str:
    conn = get_conn()
    tid = str(uuid.uuid4())
    conn.execute("""
    INSERT INTO trades (
      id, user_id, symbol, contract, side, qty, multiplier, entry_price, stop_price, target_price,
      open_time, exit_price, close_time, setup_tag, behavior_tags, notes, pnl, r, hold_minutes, commission, fees
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        tid, user_id, data["symbol"], data["contract"], data["side"], data["qty"], data["multiplier"],
        data["entry_price"], data.get("stop_price"), data.get("target_price"),
        data["open_time"], None, None, data.get("setup_tag",""), data.get("behavior_tags",""), data.get("notes",""),
        None, None, None, data.get("commission"), data.get("fees")
    ))
    conn.commit()
    conn.close()
    return tid

def close_trade(user_id: str, trade_id: str, exit_price: float):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT entry_price, stop_price, qty, side, multiplier, open_time FROM trades WHERE id=? AND user_id=?",
                (trade_id, user_id))
    row = cur.fetchone()
    if not row:
        conn.close()
        return False, "未找到该交易"
    entry, stop, qty, side, mult, open_time = row
    pnl = compute_pnl(entry, exit_price, qty, side, mult)
    r = compute_r(pnl, entry, stop, qty, mult)
    hold_minutes = None
    try:
        hold_minutes = (datetime.now() - datetime.fromisoformat(open_time)).total_seconds()/60.0
    except Exception:
        pass
    conn.execute("""
    UPDATE trades SET exit_price=?, close_time=?, pnl=?, r=?, hold_minutes=? WHERE id=? AND user_id=?
    """, (exit_price, datetime.now().isoformat(), pnl, r, hold_minutes, trade_id, user_id))
    conn.commit()
    conn.close()
    return True, {"pnl": pnl, "r": r}

def load_trades(user_id: str) -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT * FROM trades WHERE user_id=? ORDER BY datetime(open_time) ASC",
        conn, params=(user_id,)
    )
    conn.close()
    if not df.empty:
        for col in ["open_time","close_time"]:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def log_alert(user_id: str, message: str):
    conn = get_conn()
    conn.execute("INSERT INTO alerts (id, user_id, ts, message) VALUES (?, ?, ?, ?)",
                 (str(uuid.uuid4()), user_id, datetime.now().isoformat(), message))
    conn.commit()
    conn.close()

# ============ 规则与建议 ============
def normalize_tags(text: Optional[str]) -> List[str]:
    if not isinstance(text, str):
        return []
    return [t.strip() for t in text.strip().replace("，",",").split(",") if t.strip()]

def evaluate_rules(df: pd.DataFrame) -> Dict[str, List[str]]:
    alerts, insights = [], []
    if df.empty:
        return {"alerts": alerts, "insights": insights}
    closed = df[df["exit_price"].notna()].copy()

    # 规则1：连续3笔“冲动交易”且均亏损
    if not closed.empty:
        recent3 = closed.sort_values("close_time").tail(3)
        if len(recent3) == 3:
            cond_impulse = all(["冲动" in normalize_tags(x) for x in recent3["behavior_tags"]])
            cond_loss = all([p < 0 for p in recent3["pnl"]])
            if cond_impulse and cond_loss:
                alerts.append("连续3笔‘冲动交易’且均亏损：建议立即暂停交易、复盘原因，并降低当日频率。")

    # 规则2：上午10点前胜率 < 30%（样本≥10）
    if not closed.empty:
        closed["open_hour"] = closed["open_time"].dt.hour
        morning = closed[closed["open_hour"] < 10]
        if len(morning) >= 10:
            wr = (morning["pnl"] > 0).mean()
            if wr < 0.3:
                alerts.append(f"上午10点前最近{len(morning)}笔交易胜率仅 {wr:.0%}，请控制风险或减少该时段交易。")

    # 建议1：按策略标签平均R
    tmp = closed.dropna(subset=["r"])
    if not tmp.empty:
        grp = tmp.groupby("setup_tag")["r"].agg(["count","mean"]).sort_values("mean", ascending=False).head(3)
        for tag, row in grp.iterrows():
            if tag and str(tag).strip():
                insights.append(f"策略‘{tag}’：平均R={row['mean']:.2f}（样本{int(row['count'])}），可重点关注/复盘该模式。")

    # 建议2：持仓>4小时 vs <=4小时
    if not closed.empty and "hold_minutes" in closed.columns:
        long_hold = closed[closed["hold_minutes"] > 240]
        short_hold = closed[closed["hold_minutes"] <= 240]
        if len(long_hold) >= 8 and len(short_hold) >= 8:
            win_long = (long_hold["pnl"] > 0).mean()
            win_short = (short_hold["pnl"] > 0).mean()
            if win_long < win_short:
                insights.append(f"持仓>4小时胜率 {win_long:.0%} 低于短持 {win_short:.0%}，考虑采用时间止损或分批止盈。")

    return {"alerts": alerts, "insights": insights}

def recommend_exits(entry: float, side: str, atr: Optional[float], rr: float = 2.5, atr_k: float = 2.0) -> Dict[str, Optional[float]]:
    if atr is None or atr <= 0:
        return {"stop": None, "target": None}
    stop_dist = atr_k * atr
    target_dist = rr * stop_dist
    sgn = side_sign(side)
    return {"stop": entry - sgn * stop_dist, "target": entry + sgn * target_dist}

def generate_trade_level_coaching(trade_row: pd.Series, history: pd.DataFrame, kline: Optional[pd.DataFrame]) -> List[str]:
    tips = []
    side = trade_row["side"]
    setup = trade_row.get("setup_tag", "")
    entry = trade_row["entry_price"]
    atr = compute_atr(kline, period=14) if kline is not None else None
    rec = recommend_exits(entry, side, atr)
    if rec["stop"] and rec["target"]:
        tips.append(f"基于近14期ATR：建议止损≈{rec['stop']:.2f}，建议止盈≈{rec['target']:.2f}（ATR×2止损，RR≈2.5）。")
    elif atr:
        tips.append(f"ATR≈{atr:.2f}，可考虑 ATR×2 作为初始止损。")

    if not history.empty and setup:
        peer = history[(history["setup_tag"]==setup) & history["exit_price"].notna()]
        if len(peer) >= 10:
            win_peer = peer[peer["pnl"]>0]
            if not win_peer.empty and "hold_minutes" in win_peer.columns:
                ht = win_peer["hold_minutes"].median()
                if pd.notna(ht):
                    tips.append(f"‘{setup}’盈利单中位持仓≈{ht:.0f}分钟，可作时间止盈/分批参考。")
            loss_peer = peer[peer["pnl"]<=0]
            if not loss_peer.empty and "hold_minutes" in loss_peer.columns:
                ht_l = loss_peer["hold_minutes"].median()
                if pd.notna(ht_l):
                    tips.append(f"同策略亏损单中位持仓≈{ht_l:.0f}分钟，若到此仍无发展可考虑时间止损。")

    btags = normalize_tags(trade_row.get("behavior_tags",""))
    if "冲动" in btags:
        tips.append("检测到‘冲动’标签：建议降低仓位或等待更成熟信号。")
    if "复仇" in btags:
        tips.append("检测到‘复仇’标签：建议当日剩余时间设定交易上限或暂停。")
    return tips

# ============ 推送 ============
def push_wechat(push_token: str, title: str, content: str) -> bool:
    if not push_token:
        return False
    try:
        r = requests.post(
            "https://www.pushplus.plus/send",
            json={"token": push_token, "title": title, "content": content, "template": "txt"},
            timeout=6,
        )
        return r.status_code == 200
    except Exception:
        return False

# ============ 图表 ============
def plot_kline_with_levels(df: pd.DataFrame, entry: Optional[float]=None, stop: Optional[float]=None, target: Optional[float]=None, title: str="K线"):
    if df is None or df.empty:
        st.info("暂无K线数据")
        return
    fig = go.Figure(data=[go.Candlestick(
        x=df["datetime"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="K线"
    )])
    shapes = []
    if entry:
        shapes.append(dict(type="line", xref="x", yref="y",
                           x0=df["datetime"].iloc[0], x1=df["datetime"].iloc[-1],
                           y0=entry, y1=entry, line=dict(color="blue", dash="dot")))
    if stop:
        shapes.append(dict(type="line", xref="x", yref="y",
                           x0=df["datetime"].iloc[0], x1=df["datetime"].iloc[-1],
                           y0=stop, y1=stop, line=dict(color="red", dash="dash")))
    if target:
        shapes.append(dict(type="line", xref="x", yref="y",
                           x0=df["datetime"].iloc[0], x1=df["datetime"].iloc[-1],
                           y0=target, y1=target, line=dict(color="green", dash="dash")))
    fig.update_layout(title=title, xaxis_rangeslider_visible=False, shapes=shapes, height=420)
    st.plotly_chart(fig, use_container_width=True)

# ============ 页面 ============
init_db()
if "user" not in st.session_state:
    st.session_state.user = None

def login_view():
    st.title(APP_TITLE)
    with st.expander("使用说明（首次必读）", expanded=True):
        st.write("- 本工具用于交易复盘与行为教练，内容仅供教育与研究，不构成投资建议。")
        st.write("- 国内期货实时数据需 TQSDK 账号（侧边栏设置）。")
        st.write("- 你的数据保存在本地/云端持久盘的 SQLite 数据库中。")
    tab_login, tab_register = st.tabs(["登录", "注册新用户"])
    with tab_login:
        username = st.text_input("用户名")
        password = st.text_input("密码", type="password")
        if st.button("登录"):
            user = authenticate(username, password)
            if user:
                st.session_state.user = user
                st.success("登录成功！")
                st.rerun()  # 替代 experimental_rerun
            else:
                st.error("用户名或密码错误")
    with tab_register:
        username = st.text_input("设置用户名", key="reg_user")
        password = st.text_input("设置密码", type="password", key="reg_pwd")
        if st.button("注册"):
            ok = create_user(username, password)
            if ok:
                st.success("注册成功，请返回登录")
            else:
                st.error("用户已存在或注册失败")

def app_view():
    user = st.session_state.user
    st.sidebar.success(f"已登录：{user['username']}")
    if st.sidebar.button("退出登录"):
        st.session_state.user = None
        st.rerun()  # 替代 experimental_rerun

    # 设置
    st.sidebar.header("设置")
    st.sidebar.caption("实时行情建议使用 TQSDK")
    use_tqsdk = st.sidebar.checkbox("启用 TQSDK 实时行情", value=True if TQ_AVAILABLE else False, disabled=not TQ_AVAILABLE)
    tq_user = st.sidebar.text_input("TQSDK 用户（可选）") if use_tqsdk else None
    tq_pass = st.sidebar.text_input("TQSDK 密码（可选）", type="password") if use_tqsdk else None
    push_token = st.sidebar.text_input("PushPlus Token（用于微信推送）", type="password")
    auto_refresh = st.sidebar.checkbox("自动刷新持仓盈亏（每20秒）", value=False)

    # 行情服务
    if "qs" not in st.session_state or st.session_state.get("qs_provider") != ("tqsdk" if use_tqsdk else "none"):
        try:
            if "qs" in st.session_state and st.session_state["qs"]:
                st.session_state["qs"].close()
        except Exception:
            pass
        st.session_state["qs"] = QuoteService("tqsdk" if use_tqsdk else "none", tq_user, tq_pass)
        st.session_state["qs_provider"] = "tqsdk" if use_tqsdk else "none"
    qs: QuoteService = st.session_state["qs"]

    # 数据
    df = load_trades(user["id"])
    open_df = df[df["exit_price"].isna()].copy()
    closed_df = df[df["exit_price"].notna()].copy()

    tab_dash, tab_new, tab_open, tab_analy, tab_rules = st.tabs(["📊 总览", "📝 录入/复盘", "🔴 未平仓", "🧠 教练与建议", "🚨 预警与推送"])

    with tab_dash:
        st.subheader("账户与表现")
        c1, c2, c3, c4, c5 = st.columns(5)
        realized = closed_df["pnl"].sum() if not closed_df.empty else 0.0
        unreal = 0.0
        if not open_df.empty and qs:
            for _, r in open_df.iterrows():
                last = qs.get_last(r["contract"])
                if last:
                    unreal += compute_pnl(r["entry_price"], last, r["qty"], r["side"], r["multiplier"])
        total = realized + unreal
        c1.metric("已实现盈亏", f"{realized:.2f}")
        c2.metric("未实现盈亏", f"{unreal:.2f}")
        c3.metric("账户合计（估算）", f"{total:.2f}")
        if not closed_df.empty:
            wr = (closed_df["pnl"] > 0).mean()
            avg_r = closed_df["r"].dropna().mean() if "r" in closed_df.columns else np.nan
            gains = closed_df[closed_df["pnl"]>0]["pnl"].sum()
            losses = abs(closed_df[closed_df["pnl"]<=0]["pnl"].sum()) or 1
            pf = gains / losses
            c4.metric("胜率", f"{wr:.0%}")
            c5.metric("平均R / PF", f"{(avg_r if not np.isnan(avg_r) else 0):.2f} / {pf:.2f}")
        else:
            c4.metric("胜率", "-")
            c5.metric("平均R / PF", "-")

        st.markdown("— 按策略/时段/品种拆解")
        if not df.empty:
            df["hour"] = df["open_time"].dt.hour
            agg = df[df["exit_price"].notna()].groupby(["setup_tag","symbol","hour"])["pnl"].agg(["count","mean","sum"]).reset_index()
            st.dataframe(agg, use_container_width=True)
        st.caption("提示：这里的统计用于识别你的高优势子集。")

    with tab_new:
        st.subheader("录入新交易（每次交易后填）")
        with st.form("new_trade_form"):
            c1, c2, c3 = st.columns(3)
            symbol = c1.text_input("自定义品种（如 rb、i、MA）")
            contract = c2.text_input("行情合约（如 SHFE.rb2401、DCE.i2401）")
            side = c3.selectbox("方向", ["多", "空"])
            c4, c5, c6 = st.columns(3)
            qty = c4.number_input("手数", min_value=1.0, value=1.0, step=1.0)
            entry_price = c5.number_input("入场价", min_value=0.0, value=0.0, step=0.01, format="%.4f")
            mult_input = c6.number_input("合约乘数（留空自动推断）", min_value=0.0, value=0.0, step=1.0)
            c7, c8, c9 = st.columns(3)
            stop_price = c7.number_input("止损价（可选）", min_value=0.0, value=0.0, step=0.01, format="%.4f")
            target_price = c8.number_input("目标价（可选）", min_value=0.0, value=0.0, step=0.01, format="%.4f")
            setup_tag = c9.text_input("策略标签（如 突破关键阻力位）")
            behavior_tags = st.text_input("行为标签（逗号分隔，如 冲动, 追单）")
            notes = st.text_area("备注/交易意图（可选）")
            submitted = st.form_submit_button("保存并生成分析")

            if submitted:
                if not symbol or not contract or entry_price <= 0:
                    st.error("请至少填写：自定义品种、行情合约、入场价")
                else:
                    mult = mult_input if mult_input > 0 else infer_multiplier(contract)
                    tid = add_trade(user["id"], {
                        "symbol": symbol,
                        "contract": contract,
                        "side": side,
                        "qty": qty,
                        "multiplier": mult,
                        "entry_price": entry_price,
                        "stop_price": (stop_price if stop_price>0 else None),
                        "target_price": (target_price if target_price>0 else None),
                        "open_time": datetime.now().isoformat(),
                        "setup_tag": setup_tag,
                        "behavior_tags": behavior_tags,
                        "notes": notes
                    })
                    st.success(f"已记录交易！ID: {tid}")

                    qs_local: QuoteService = st.session_state["qs"]
                    kline = qs_local.get_kline(contract, 60, 240) if use_tqsdk else None
                    st.markdown("— 交易级建议")
                    tips = generate_trade_level_coaching(pd.Series({
                        "side": side,
                        "setup_tag": setup_tag,
                        "behavior_tags": behavior_tags,
                        "entry_price": entry_price
                    }), load_trades(user["id"]), kline)
                    for t in tips:
                        st.success("💡 " + t)
                    if kline is not None:
                        rec = recommend_exits(entry_price, side, compute_atr(kline))
                        plot_kline_with_levels(kline, entry_price, rec.get("stop"), rec.get("target"), title=f"{contract} 分钟K线（含建议线）")

        st.divider()
        st.subheader("平仓/修改标签")
        with st.form("close_trade_form"):
            cid = st.text_input("交易ID（要平仓的）")
            px = st.number_input("平仓价", min_value=0.0, value=0.0, step=0.01, format="%.4f")
            new_tags = st.text_input("补充/修改行为标签（可选）")
            do = st.form_submit_button("更新为已平仓")
            if do:
                ok, msg = close_trade(user["id"], cid, px)
                if ok:
                    if new_tags:
                        conn = get_conn()
                        conn.execute("UPDATE trades SET behavior_tags=? WHERE id=? AND user_id=?", (new_tags, cid, user["id"]))
                        conn.commit()
                        conn.close()
                    st.success(f"已平仓：PNL={msg['pnl']:.2f}" + (f", R={msg['r']:.2f}" if msg['r'] is not None else ""))
                else:
                    st.error(msg)

        st.divider()
        st.subheader("当前未平仓")
        df = load_trades(user["id"])
        open_df = df[df["exit_price"].isna()]
        st.dataframe(open_df[["id","symbol","contract","side","qty","entry_price","stop_price","target_price","open_time","setup_tag","behavior_tags"]], use_container_width=True)

    with tab_open:
        st.subheader("未平仓与实时盈亏")
        if auto_refresh:
            st.caption("已开启自动刷新（每20秒）")
            if st_autorefresh:
                st_autorefresh(interval=20000, key=f"price-refresh-{user['id']}")
            else:
                st.info("未安装 streamlit-autorefresh。请执行：pip install streamlit-autorefresh")

        if open_df.empty:
            st.info("暂无未平仓")
        else:
            rows = []
            for _, r in open_df.iterrows():
                last = qs.get_last(r["contract"]) if use_tqsdk else None
                u_pnl = compute_pnl(r["entry_price"], last, r["qty"], r["side"], r["multiplier"]) if last else None
                rows.append({
                    "id": r["id"], "symbol": r["symbol"], "contract": r["contract"], "side": r["side"],
                    "qty": r["qty"], "入场": r["entry_price"], "最新": last, "未实现PNL": u_pnl,
                    "策略": r.get("setup_tag",""), "行为": r.get("behavior_tags",""), "开仓时间": r["open_time"]
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            choice = st.selectbox("选择一个未平仓合约查看K线", options=[r["contract"] for _, r in open_df.iterrows()])
            if choice:
                kl = qs.get_kline(choice, 60, 240) if use_tqsdk else None
                r = open_df[open_df["contract"]==choice].iloc[0]
                plot_kline_with_levels(kl, r["entry_price"], r["stop_price"], r["target_price"], title=f"{choice} 分钟K线（含入场/止损/目标）")

    with tab_analy:
        st.subheader("教练大脑：数据化复盘与建议")
        if closed_df.empty:
            st.info("你还没有已平仓交易，先多记录几笔再来看洞见。")
        else:
            c1, c2, c3, c4 = st.columns(4)
            wr = (closed_df["pnl"] > 0).mean()
            avg_r = closed_df["r"].dropna().mean()
            pf = closed_df[closed_df["pnl"]>0]["pnl"].sum() / (abs(closed_df[closed_df["pnl"]<=0]["pnl"].sum()) or 1)
            c1.metric("胜率", f"{wr:.0%}")
            c2.metric("平均R", f"{avg_r:.2f}" if not np.isnan(avg_r) else "-")
            c3.metric("利润因子PF", f"{pf:.2f}")
            c4.metric("已平仓笔数", f"{len(closed_df)}")

            st.markdown("— 按策略/时段/品种的胜率与期望值")
            tmp = closed_df.copy()
            tmp["hour"] = tmp["open_time"].dt.hour
            grp = tmp.groupby(["setup_tag","symbol","hour"]).agg(
                胜率=("pnl", lambda s: (s>0).mean()),
                平均R=("r", "mean"),
                样本数=("pnl", "count"),
                总盈亏=("pnl", "sum")
            ).reset_index().sort_values("平均R", ascending=False)
            st.dataframe(grp, use_container_width=True)

            out = evaluate_rules(df)
            if out["insights"]:
                st.subheader("数据驱动建议")
                for tip in out["insights"]:
                    st.success("💡 " + tip)

            if SKLEARN_OK and len(closed_df) >= 100:
                st.markdown("— 学习模块（实验）：预测更高价值子集")
                model_df = closed_df.dropna(subset=["pnl"]).copy()
                model_df["label"] = (model_df["pnl"] >= 0).astype(int)
                model_df["hour"] = model_df["open_time"].dt.hour
                feats = ["setup_tag","symbol","side","hour"]
                X = model_df[feats].copy(); y = model_df["label"].values
                pre = ColumnTransformer([
                    ("cat", OneHotEncoder(handle_unknown="ignore"), ["setup_tag","symbol","side"]),
                    ("passth","passthrough",["hour"])
                ])
                clf = Pipeline(steps=[("pre", pre), ("lr", LogisticRegression(max_iter=1000))])
                clf.fit(X, y)
                prob = clf.predict_proba(X)[:,1]
                brier = brier_score_loss(y, prob)
                st.write(f"模型校准(Brier)：{brier:.3f}（越低越好）")
            else:
                st.caption("提示：累计≥100笔已平仓后，可启用学习模块（需安装 scikit-learn）。")

    with tab_rules:
        st.subheader("预警与推送")
        out = evaluate_rules(df)
        if out["alerts"]:
            for a in out["alerts"]:
                st.error("⚠️ " + a)
                log_alert(user["id"], a)
            if st.button("推送到微信"):
                ok = push_wechat(push_token, "交易预警", "\n".join(out["alerts"]))
                st.success("已推送到微信") if ok else st.warning("推送失败，请检查 PushPlus Token")
        else:
            st.info("当前无预警触发。")
        st.caption("在行为标签中使用：冲动、复仇、追单、提前止盈 等，帮助系统识别行为模式。")

if "user" not in st.session_state or st.session_state.user is None:
    login_view()
else:
    app_view()