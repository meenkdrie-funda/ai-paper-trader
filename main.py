import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DATA_DIR = Path("data")
DOCS_DATA_DIR = Path("docs/data")
CONFIG_PATH = Path("config.json")
SUPPORTED_CCY = {"EUR", "USD"}


class TradeDecision(BaseModel):
    ticker: str
    action: Literal["BUY", "SELL", "HOLD"]
    quantity: int = Field(ge=0, description="Aantal gehele aandelen (0 bij HOLD)")
    stop_loss_eur: float = Field(ge=0, description="Stoploss in EUR, onder de huidige koers")
    take_profit_eur: float = Field(ge=0, description="Take-profit in EUR, boven de huidige koers")
    reasoning_nl: str = Field(description="Korte, concrete motivatie in het Nederlands")


class DailyPlan(BaseModel):
    market_summary_nl: str
    decisions: list[TradeDecision]


def clean(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def load_json(path, default):
    if Path(path).exists():
        return clean(json.loads(Path(path).read_text(encoding="utf-8")))
    return default


def save_json_both(filename, payload):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    content = json.dumps(clean(payload), indent=2, ensure_ascii=False, allow_nan=False)
    (DATA_DIR / filename).write_text(content, encoding="utf-8")
    shutil.copyfile(DATA_DIR / filename, DOCS_DATA_DIR / filename)


def get_eur_usd_rate():
    for _ in range(3):
        try:
            hist = yf.Ticker("EURUSD=X").history(period="5d")
            if not hist.empty:
                return float(hist["Close"].iloc[-1])
        except Exception:
            time.sleep(2)
    return 1.08


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 2) if pd.notna(val) else 50.0


def extract_headlines(ticker_obj, limit=6):
    out = []
    try:
        for item in (ticker_obj.news or [])[:limit]:
            c = item.get("content") or item
            title = c.get("title")
            if not title:
                continue
            date = (c.get("pubDate") or c.get("displayTime") or "")[:10]
            if not date and item.get("providerPublishTime"):
                date = datetime.fromtimestamp(item["providerPublishTime"], timezone.utc).strftime("%Y-%m-%d")
            summary = (c.get("summary") or c.get("description") or "")[:240]
            out.append({"date": date, "title": title, "summary": summary})
    except Exception:
        pass
    return out


def fetch_history(t):
    for attempt in range(3):
        try:
            h = t.history(period="1y").dropna(subset=["Close"])
            if not h.empty:
                return h
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return pd.DataFrame()


def guess_currency(sym):
    return "EUR" if sym.endswith((".AS", ".DE", ".PA", ".MI", ".MC", ".BR")) else "USD"


def pct(a, b):
    return round((a / b - 1) * 100, 2) if b else 0.0


def fetch_market_data(tickers, eurusd, today):
    market = {}
    for sym in tickers:
        try:
            t = yf.Ticker(sym)
            hist = fetch_history(t)
            if hist.empty or len(hist) < 20:
                print(f"Geen data voor {sym}")
                continue
            try:
                currency = (t.fast_info.get("currency") or guess_currency(sym)).upper()
            except Exception:
                currency = guess_currency(sym)
            if currency not in SUPPORTED_CCY:
                print(f"Valuta {currency} van {sym} wordt niet ondersteund; overgeslagen")
                continue
            fx = 1.0 if currency == "EUR" else (1.0 / eurusd)
            close = hist["Close"] * fx
            price = round(float(close.iloc[-1]), 2)
            last_bar = str(hist.index[-1].date())
            market[sym] = {
                "price_eur": price,
                "currency_orig": currency,
                "last_bar_date": last_bar,
                "tradable_today": last_bar == today,
                "change_5d_pct": pct(price, float(close.iloc[-6])) if len(close) > 6 else 0.0,
                "change_1m_pct": pct(price, float(close.iloc[-22])) if len(close) > 22 else 0.0,
                "below_52w_high_pct": pct(price, float(close.max())),
                "sma50_eur": round(float(close.rolling(50).mean().iloc[-1]), 2) if len(close) >= 50 else price,
                "sma200_eur": round(float(close.rolling(200).mean().iloc[-1]), 2) if len(close) >= 200 else price,
                "rsi14": compute_rsi(close, 14),
                "volume": int(hist["Volume"].iloc[-1]),
                "volume_avg20": int(hist["Volume"].tail(20).mean()),
                "headlines": extract_headlines(t),
            }
        except Exception as exc:
            print(f"Fout bij ophalen {sym}: {exc}")
    return market


def total_equity(portfolio):
    pos_val = sum(p["quantity"] * p["current_price_eur"] for p in portfolio["positions"].values())
    return portfolio["cash_eur"] + pos_val


def execute_sell(portfolio, trades, sym, qty, price, today, reason, cfg):
    pos = portfolio["positions"].get(sym)
    if not pos:
        return
    qty = min(qty, pos["quantity"])
    if qty <= 0:
        return
    gross = qty * price
    cost = round(cfg["fixed_fee_eur"] + gross * cfg["spread_pct"], 2)
    pnl = round((price - pos["avg_price_eur"]) * qty - cost, 2)
    portfolio["cash_eur"] = round(portfolio["cash_eur"] + gross - cost, 2)
    portfolio["closed_trades_total"] += 1
    if pnl > 0:
        portfolio["closed_trades_won"] += 1
    pos["quantity"] -= qty
    if pos["quantity"] == 0:
        del portfolio["positions"][sym]
    trades.append({"date": today, "ticker": sym, "action": "SELL", "quantity": qty,
                   "price_eur": price, "cost_eur": cost, "realized_pnl_eur": pnl,
                   "reasoning_nl": reason})


def execute_buy(portfolio, trades, dec, price, today, cfg):
    sym = dec.ticker
    fee, spread = cfg["fixed_fee_eur"], cfg["spread_pct"]
    equity = total_equity(portfolio)
    existing = portfolio["positions"][sym]["quantity"] * price if sym in portfolio["positions"] else 0.0
    max_add = max(0.0, equity * cfg["max_position_pct"] - existing)
    q_risk = int(max_add // price)
    q_cash = int(max(0.0, portfolio["cash_eur"] - fee) // (price * (1 + spread)))
    qty = min(dec.quantity, q_risk, q_cash)
    if qty <= 0:
        return
    gross = qty * price
    cost = round(fee + gross * spread, 2)
    if gross + cost > portfolio["cash_eur"]:
        return
    sl, tp = dec.stop_loss_eur, dec.take_profit_eur
    floor_sl = price * (1 - cfg["max_stop_loss_pct"])
    if not (0 < sl < price):
        sl = price * (1 - cfg["default_stop_loss_pct"])
    sl = round(max(sl, floor_sl), 2)
    tp = round(tp if tp > price else price * (1 + cfg["default_take_profit_pct"]), 2)
    portfolio["cash_eur"] = round(portfolio["cash_eur"] - gross - cost, 2)
    if sym in portfolio["positions"]:
        pos = portfolio["positions"][sym]
        new_qty = pos["quantity"] + qty
        pos["avg_price_eur"] = round((pos["avg_price_eur"] * pos["quantity"] + gross) / new_qty, 2)
        pos["quantity"] = new_qty
        pos["current_price_eur"] = price
        pos["stop_loss_eur"], pos["take_profit_eur"] = sl, tp
    else:
        portfolio["positions"][sym] = {"quantity": qty, "avg_price_eur": price,
                                       "current_price_eur": price,
                                       "stop_loss_eur": sl, "take_profit_eur": tp}
    trades.append({"date": today, "ticker": sym, "action": "BUY", "quantity": qty,
                   "price_eur": price, "cost_eur": cost, "realized_pnl_eur": None,
                   "reasoning_nl": dec.reasoning_nl})


def enforce_exits(portfolio, trades, market, today, cfg):
    for sym in list(portfolio["positions"]):
        m = market.get(sym)
        pos = portfolio["positions"][sym]
        if not m or not m["tradable_today"]:
            continue
        price = m["price_eur"]
        sl, tp = pos.get("stop_loss_eur") or 0, pos.get("take_profit_eur") or 0
        reason = None
        if sl and price <= sl:
            reason = f"Automatische stop-loss: koers EUR {price:.2f} is gezakt tot of onder EUR {sl:.2f}."
        elif tp and price >= tp:
            reason = f"Automatische take-profit: koers EUR {price:.2f} heeft het doel van EUR {tp:.2f} bereikt."
        if reason:
            execute_sell(portfolio, trades, sym, pos["quantity"], price, today, reason, cfg)


def ask_gemini(models, cfg, portfolio, market, today, day_nr):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY ontbreekt.")
    client = genai.Client(api_key=api_key)
    snapshot = {
        "cash_eur": portfolio["cash_eur"],
        "totale_waarde_eur": round(total_equity(portfolio), 2),
        "posities": portfolio["positions"],
    }
    prompt = f"""
Je bent een gedisciplineerde portefeuillebeheerder in een 90-daagse paper-trading test. Vandaag is {today} (dag {day_nr} van 90).
Het doel is de benchmark verslaan, niet zo vaak mogelijk handelen. HOLD is een volwaardige keuze.

Regels:
- Startkapitaal EUR {cfg['starting_cash_eur']}. Maximaal {int(cfg['max_position_pct']*100)}% van de totale waarde per aandeel.
- Geen short-selling, geen hefboom, alleen hele aandelen en alleen met beschikbare cash.
- Kosten per trade: EUR {cfg['fixed_fee_eur']} + {cfg['spread_pct']*100:.2f}% spread. Handel dus niet voor kleine verschillen.
- Elke koop krijgt een stoploss (maximaal {int(cfg['max_stop_loss_pct']*100)}% onder de koers) en take-profit. Het systeem voert die automatisch uit.
- Tickers met tradable_today=false hebben vandaag geen verse koers: kies daarvoor HOLD.
- Weeg nieuws op datum en gewicht (let op: koppen zijn soms oud of al verwerkt in de koers). Kijk ook naar change_5d_pct, change_1m_pct en below_52w_high_pct: een daling met slecht nieuws is geen automatisch koopsignaal.
- Geef voor ELKE ticker in de marktdata een beslissing met korte Nederlandse onderbouwing.

Portefeuille:
{json.dumps(snapshot, indent=2)}

Marktdata (EUR):
{json.dumps(market, indent=2, ensure_ascii=False)}
"""
    last_exc = None
    for model in models:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DailyPlan, temperature=0.2))
                print(f"Gemini-model gebruikt: {model}")
                return DailyPlan.model_validate_json(resp.text)
            except Exception as exc:
                last_exc = exc
                print(f"Gemini-fout ({model}, poging {attempt+1}): {exc}")
                time.sleep(5)
    raise last_exc


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg.setdefault("max_stop_loss_pct", 0.15)
    cfg.setdefault("default_stop_loss_pct", 0.08)
    cfg.setdefault("default_take_profit_pct", 0.20)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    source = os.environ.get("GITHUB_EVENT_NAME", "local")

    portfolio = load_json(DATA_DIR / "portfolio.json", {
        "cash_eur": cfg["starting_cash_eur"], "positions": {}, "last_updated": None,
        "market_summary_nl": "", "closed_trades_won": 0, "closed_trades_total": 0})
    trades = load_json(DATA_DIR / "trades.json", [])
    history = load_json(DATA_DIR / "history.json", [])

    eurusd = get_eur_usd_rate()
    tickers = list(dict.fromkeys(cfg["watchlist"] + list(portfolio["positions"].keys())
                                 + [cfg["benchmark_ticker"]]))
    market = fetch_market_data(tickers, eurusd, today)
    if not market:
        raise RuntimeError("Geen marktdata kunnen ophalen.")

    for sym, pos in portfolio["positions"].items():
        if sym in market:
            pos["current_price_eur"] = market[sym]["price_eur"]

    enforce_exits(portfolio, trades, market, today, cfg)

    models = [cfg["gemini_model"]] + cfg.get("gemini_fallback_models", [])
    day_nr = len({h["date"] for h in history} | {today})
    ai_market = {k: v for k, v in market.items() if k in cfg["watchlist"] or k in portfolio["positions"]}
    try:
        plan = ask_gemini(models, cfg, portfolio, ai_market, today, day_nr)
        portfolio["market_summary_nl"] = plan.market_summary_nl
        portfolio.pop("last_ai_error", None)
        decisions = sorted(plan.decisions, key=lambda d: 0 if d.action == "SELL" else 1)
    except Exception as exc:
        print(f"Gemini niet beschikbaar: {exc}")
        portfolio["last_ai_error"] = str(exc)[:300]
        portfolio["market_summary_nl"] = "AI-analyse vandaag niet beschikbaar; alleen automatische stop-loss/take-profit is gecontroleerd."
        decisions = []

    for dec in decisions:
        m = market.get(dec.ticker)
        if not m or not m["tradable_today"] or dec.action == "HOLD" or dec.quantity <= 0:
            continue
        if dec.action == "SELL":
            execute_sell(portfolio, trades, dec.ticker, dec.quantity, m["price_eur"], today,
                         dec.reasoning_nl, cfg)
        elif dec.action == "BUY":
            execute_buy(portfolio, trades, dec, m["price_eur"], today, cfg)

    portfolio["last_updated"] = today
    portfolio["last_run_source"] = source
    equity_now = round(total_equity(portfolio), 2)

    bm = market.get(cfg["benchmark_ticker"])
    bm_price = bm["price_eur"] if bm else None
    if bm_price is not None and not math.isfinite(bm_price):
        bm_price = None
    prior = [h for h in history if h["date"] != today and h.get("benchmark_raw_eur")]
    base = prior[0]["benchmark_raw_eur"] if prior else bm_price
    bm_norm = round(cfg["starting_cash_eur"] * bm_price / base, 2) if bm_price and base else cfg["starting_cash_eur"]
    if not bm_price and prior:
        bm_norm = history[-1]["benchmark_value_eur"]

    history = [h for h in history if h["date"] != today]
    history.append({"date": today, "total_value_eur": equity_now, "cash_eur": portfolio["cash_eur"],
                    "benchmark_value_eur": bm_norm, "benchmark_raw_eur": bm_price})

    save_json_both("portfolio.json", portfolio)
    save_json_both("trades.json", trades)
    save_json_both("history.json", history)
    print(f"Run voltooid op {today}. Portefeuillewaarde: EUR {equity_now:.2f}")


if __name__ == "__main__":
    main()
