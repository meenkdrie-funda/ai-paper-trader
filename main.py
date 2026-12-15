import json
import os
import shutil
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


class TradeDecision(BaseModel):
    ticker: str
    action: Literal["BUY", "SELL", "HOLD"]
    quantity: int = Field(ge=0, description="Aantal gehele aandelen (0 bij HOLD)")
    stop_loss_eur: float = Field(ge=0, description="Richtlijn stoploss in EUR")
    take_profit_eur: float = Field(ge=0, description="Richtlijn take-profit in EUR")
    reasoning_nl: str = Field(description="Korte, concrete motivatie in het Nederlands")


class DailyPlan(BaseModel):
    market_summary_nl: str
    decisions: list[TradeDecision]


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json_both(filename: str, payload):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, ensure_ascii=False)
    (DATA_DIR / filename).write_text(content, encoding="utf-8")
    shutil.copyfile(DATA_DIR / filename, DOCS_DATA_DIR / filename)


def get_eur_usd_rate() -> float:
    try:
        hist = yf.Ticker("EURUSD=X").history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return 1.08


def compute_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return round(float(val), 2) if pd.notna(val) else 50.0


def extract_headlines(ticker_obj: yf.Ticker, limit: int = 3) -> list[str]:
    headlines = []
    try:
        for item in (ticker_obj.news or [])[:limit]:
            title = item.get("title") or item.get("content", {}).get("title")
            if title:
                headlines.append(title)
    except Exception:
        pass
    return headlines


def fetch_market_data(tickers: list[str], eurusd: float) -> dict:
    market = {}
    for sym in tickers:
        try:
            t = yf.Ticker(sym)
            hist = t.history(period="1y")
            if hist.empty or len(hist) < 20:
                continue

            currency = (t.fast_info.get("currency") or "USD").upper()
            fx = 1.0 if currency == "EUR" else (1.0 / eurusd)

            close = hist["Close"] * fx
            price = round(float(close.iloc[-1]), 2)
            sma50 = round(float(close.rolling(50).mean().iloc[-1]), 2) if len(close) >= 50 else price
            sma200 = round(float(close.rolling(200).mean().iloc[-1]), 2) if len(close) >= 200 else sma50
            rsi14 = compute_rsi(close, 14)
            vol_now = int(hist["Volume"].iloc[-1])
            vol_avg20 = int(hist["Volume"].tail(20).mean())

            market[sym] = {
                "price_eur": price,
                "currency_orig": currency,
                "sma50_eur": sma50,
                "sma200_eur": sma200,
                "rsi14": rsi14,
                "volume": vol_now,
                "volume_avg20": vol_avg20,
                "headlines": extract_headlines(t),
            }
        except Exception as exc:
            print(f"Fout bij ophalen {sym}: {exc}")
    return market


def ask_gemini(model: str, config: dict, portfolio: dict, market: dict) -> DailyPlan:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY ontbreekt in environment variables.")

    client = genai.Client(api_key=api_key)
    prompt = f"""
Je bent een gedisciplineerde kwantitatieve portefeuillebeheerder voor een 90-daagse paper-trading test.
Analyseer onderstaande koersdata (alles in EUR), technische indicatoren, nieuws en huidige posities.

Regels:
- Startkapitaal was €{config['starting_cash_eur']}.
- Maximaal {int(config['max_position_pct']*100)}% van de totale portefeuillewaarde per aandeel.
- Geen short-selling, geen hefboom. Alleen hele aandelen kopen als er genoeg vrije cash is.
- Transactiekosten zijn €{config['fixed_fee_eur']} + {config['spread_pct']*100:.2f}% spread per trade; handel dus niet onnodig (HOLD is prima).
- Geef voor ELKE ticker in de marktdata een beslissing (BUY, SELL of HOLD) met een korte, heldere onderbouwing in het Nederlands.

Huidige portefeuille:
{json.dumps(portfolio, indent=2)}

Marktdata vandaag:
{json.dumps(market, indent=2)}
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DailyPlan,
            temperature=0.2,
        ),
    )
    return DailyPlan.model_validate_json(response.text)


def main():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    portfolio = load_json(
        DATA_DIR / "portfolio.json",
        {
            "cash_eur": config["starting_cash_eur"],
            "positions": {},
            "last_updated": None,
            "market_summary_nl": "",
            "closed_trades_won": 0,
            "closed_trades_total": 0,
        },
    )
    trades = load_json(DATA_DIR / "trades.json", [])
    history = load_json(DATA_DIR / "history.json", [])

    eurusd = get_eur_usd_rate()
    all_tickers = list(dict.fromkeys(config["watchlist"] + list(portfolio["positions"].keys())))
    market = fetch_market_data(all_tickers, eurusd)
    if not market:
        raise RuntimeError("Geen marktdata kunnen ophalen.")

    bm_ticker = config["benchmark_ticker"]
    bm_data = fetch_market_data([bm_ticker], eurusd).get(bm_ticker)
    bm_price = bm_data["price_eur"] if bm_data else None

    for sym, pos in portfolio["positions"].items():
        if sym in market:
            pos["current_price_eur"] = market[sym]["price_eur"]

    def total_equity() -> float:
        pos_val = sum(p["quantity"] * p["current_price_eur"] for p in portfolio["positions"].values())
        return portfolio["cash_eur"] + pos_val

    plan = ask_gemini(config["gemini_model"], config, portfolio, market)
    portfolio["market_summary_nl"] = plan.market_summary_nl

    fee_fixed = config["fixed_fee_eur"]
    spread = config["spread_pct"]
    max_pct = config["max_position_pct"]

    ordered_decisions = sorted(plan.decisions, key=lambda d: 0 if d.action == "SELL" else 1)

    for dec in ordered_decisions:
        sym = dec.ticker
        if sym not in market or dec.action == "HOLD" or dec.quantity <= 0:
            continue

        price = market[sym]["price_eur"]

        if dec.action == "SELL":
            if sym not in portfolio["positions"]:
                continue
            pos = portfolio["positions"][sym]
            qty = min(dec.quantity, pos["quantity"])
            if qty <= 0:
                continue

            gross = qty * price
            cost = round(fee_fixed + gross * spread, 2)
            net = gross - cost
            realized_pnl = round((price - pos["avg_price_eur"]) * qty - cost, 2)

            portfolio["cash_eur"] = round(portfolio["cash_eur"] + net, 2)
            portfolio["closed_trades_total"] += 1
            if realized_pnl > 0:
                portfolio["closed_trades_won"] += 1

            pos["quantity"] -= qty
            if pos["quantity"] == 0:
                del portfolio["positions"][sym]

            trades.append({
                "date": today,
                "ticker": sym,
                "action": "SELL",
                "quantity": qty,
                "price_eur": price,
                "cost_eur": cost,
                "realized_pnl_eur": realized_pnl,
                "reasoning_nl": dec.reasoning_nl,
            })

        elif dec.action == "BUY":
            equity = total_equity()
            existing_val = (
                portfolio["positions"][sym]["quantity"] * price
                if sym in portfolio["positions"]
                else 0.0
            )
            max_allowed_add = max(0.0, (equity * max_pct) - existing_val)
            max_qty_risk = int(max_allowed_add // price)
            max_qty_cash = int(max(0.0, portfolio["cash_eur"] - fee_fixed) // (price * (1 + spread)))
            qty = min(dec.quantity, max_qty_risk, max_qty_cash)

            if qty <= 0:
                continue

            gross = qty * price
            cost = round(fee_fixed + gross * spread, 2)
            total_spend = gross + cost
            if total_spend > portfolio["cash_eur"]:
                continue

            portfolio["cash_eur"] = round(portfolio["cash_eur"] - total_spend, 2)

            if sym in portfolio["positions"]:
                pos = portfolio["positions"][sym]
                new_qty = pos["quantity"] + qty
                pos["avg_price_eur"] = round(
                    ((pos["avg_price_eur"] * pos["quantity"]) + gross) / new_qty, 2
                )
                pos["quantity"] = new_qty
                pos["current_price_eur"] = price
                pos["stop_loss_eur"] = dec.stop_loss_eur
                pos["take_profit_eur"] = dec.take_profit_eur
            else:
                portfolio["positions"][sym] = {
                    "quantity": qty,
                    "avg_price_eur": price,
                    "current_price_eur": price,
                    "stop_loss_eur": dec.stop_loss_eur,
                    "take_profit_eur": dec.take_profit_eur,
                }

            trades.append({
                "date": today,
                "ticker": sym,
                "action": "BUY",
                "quantity": qty,
                "price_eur": price,
                "cost_eur": cost,
                "realized_pnl_eur": None,
                "reasoning_nl": dec.reasoning_nl,
            })

    portfolio["last_updated"] = today
    equity_now = round(total_equity(), 2)

    if history and bm_price and history[0].get("benchmark_raw_eur"):
        bm_norm = round(config["starting_cash_eur"] * (bm_price / history[0]["benchmark_raw_eur"]), 2)
    else:
        bm_norm = config["starting_cash_eur"]

    history = [h for h in history if h["date"] != today]
    history.append({
        "date": today,
        "total_value_eur": equity_now,
        "cash_eur": portfolio["cash_eur"],
        "benchmark_value_eur": bm_norm,
        "benchmark_raw_eur": bm_price,
    })

    save_json_both("portfolio.json", portfolio)
    save_json_both("trades.json", trades)
    save_json_both("history.json", history)
    print(f"Run voltooid op {today}. Portefeuillewaarde: €{equity_now:.2f}")


if __name__ == "__main__":
    main()
