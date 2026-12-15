import json, os, shutil, sys, time
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data")
CFG = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))


def load(name, default):
    p = os.path.join(D, name)
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if d else default
    except Exception:
        return default


def save(name, data):
    os.makedirs(D, exist_ok=True)
    with open(os.path.join(D, name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


_fx = {}
def to_eur_factor(cur):
    """Geeft deler: prijs_eur = prijs / factor"""
    if cur == "EUR":
        return 1.0
    sub = 1.0
    if cur == "GBp":
        cur, sub = "GBP", 100.0
    if cur not in _fx:
        h = yf.Ticker(f"EUR{cur}=X").history(period="5d")
        _fx[cur] = float(h["Close"].dropna().iloc[-1])
    return _fx[cur] * sub


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def news(t):
    out = []
    try:
        for n in (t.news or [])[:5]:
            c = n.get("content", n)
            title = c.get("title")
            if title:
                out.append(title)
    except Exception:
        pass
    return out


def market_data(tk):
    t = yf.Ticker(tk)
    h = t.history(period="2y")
    if len(h) < 30:
        return None
    try:
        cur = t.fast_info.get("currency", "EUR")
    except Exception:
        cur = "EUR"
    f = to_eur_factor(cur)
    c = h["Close"]
    return {
        "ticker": tk,
        "date": h.index[-1].strftime("%Y-%m-%d"),
        "price": round(float(c.iloc[-1]) / f, 2),
        "sma50": round(float(c.rolling(50).mean().iloc[-1]) / f, 2) if len(c) >= 50 else None,
        "sma200": round(float(c.rolling(200).mean().iloc[-1]) / f, 2) if len(c) >= 200 else None,
        "rsi14": round(float(rsi(c).iloc[-1]), 1),
        "change_5d_pct": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2),
        "volume": int(h["Volume"].iloc[-1]),
        "avg_volume_20d": int(h["Volume"].tail(20).mean()),
        "news": news(t),
    }


def ask_gemini(market, pf, total):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""Je bent een voorzichtige, rationele aandelenanalist voor een PAPER TRADING experiment (virtueel geld, EUR).
Regels: alleen kopen met beschikbare cash ({pf['cash']:.2f} EUR), geen short, geen hefboom,
max {CFG['max_position_pct']}% van de totale portefeuille ({total:.2f} EUR) per positie,
transactiekosten {CFG['fee_fixed']} EUR + {CFG['fee_spread_pct']}% per trade (dus niet te vaak handelen).
Alle prijzen zijn in EUR. Aantal aandelen moet een geheel getal zijn.

OPENSTAANDE POSITIES:
{json.dumps(pf['positions'], ensure_ascii=False)}

MARKTDATA PER TICKER (koers, SMA50/200, RSI14, volume, nieuws):
{json.dumps(market, ensure_ascii=False)}

Geef voor ELKE ticker precies één beslissing. Antwoord ALLEEN met geldige JSON in dit formaat:
{{"decisions":[{{"ticker":"...","action":"BUY|SELL|HOLD","shares":0,
"stop_loss_pct":8,"take_profit_pct":15,"reason":"korte, heldere onderbouwing in het Nederlands"}}]}}
Bij HOLD is shares 0. Bij SELL maximaal het aantal dat je bezit."""
    for attempt in range(3):
        try:
            r = client.models.generate_content(
                model=CFG["model"],
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.3),
            )
            return json.loads(r.text)["decisions"]
        except Exception as e:
            print("Gemini fout:", e)
            time.sleep(10 * (attempt + 1))
    return []


def main():
    force = "--force" in sys.argv
    pf = load("portfolio.json", {})
    if not pf:
        pf = {"cash": CFG["start_capital"], "positions": {}}
    trades = load("trades.json", [])
    hist = load("history.json", [])

    market, prices = [], {}
    for tk in CFG["watchlist"]:
        try:
            m = market_data(tk)
            if m:
                market.append(m)
                prices[tk] = m["price"]
        except Exception as e:
            print("Data fout", tk, e)
    if not market:
        sys.exit("Geen marktdata")

    mkt_date = max(m["date"] for m in market)
    if hist and hist[-1]["date"] == mkt_date and not force:
        print("Vandaag al verwerkt / beurs gesloten:", mkt_date)
        return

    def px(tk):
        return prices.get(tk, pf["positions"].get(tk, {}).get("last_price", 0))

    def total_value():
        return pf["cash"] + sum(p["shares"] * px(k) for k, p in pf["positions"].items())

    fee = lambda v: CFG["fee_fixed"] + v * CFG["fee_spread_pct"] / 100

    def sell(tk, n, reason):
        p = pf["positions"].get(tk)
        if not p or n <= 0:
            return
        n = min(n, p["shares"])
        price = px(tk)
        gross = n * price
        cost = fee(gross)
        pnl = gross - cost - n * p["avg_price"]
        pf["cash"] += gross - cost
        p["shares"] -= n
        if p["shares"] == 0:
            del pf["positions"][tk]
        trades.append({"date": mkt_date, "ticker": tk, "action": "SELL", "shares": n,
                       "price": price, "cost": round(cost, 2), "pnl": round(pnl, 2), "reason": reason})

    def buy(tk, n, sl, tp, reason):
        price = px(tk)
        if price <= 0 or n <= 0:
            return
        held = pf["positions"].get(tk, {}).get("shares", 0)
        cap = CFG["max_position_pct"] / 100 * total_value()
        n = min(n, int((cap - held * price) // price))
        while n > 0 and n * price + fee(n * price) > pf["cash"]:
            n -= 1
        if n <= 0:
            return
        cost = fee(n * price)
        pf["cash"] -= n * price + cost
        p = pf["positions"].setdefault(tk, {"shares": 0, "avg_price": 0.0})
        p["avg_price"] = (p["avg_price"] * p["shares"] + n * price + cost) / (p["shares"] + n)
        p["shares"] += n
        p["stop_loss"] = round(price * (1 - sl / 100), 2)
        p["take_profit"] = round(price * (1 + tp / 100), 2)
        trades.append({"date": mkt_date, "ticker": tk, "action": "BUY", "shares": n,
                       "price": price, "cost": round(cost, 2), "pnl": None, "reason": reason})

    for tk, p in list(pf["positions"].items()):
        pr = px(tk)
        if p.get("stop_loss") and pr <= p["stop_loss"]:
            sell(tk, p["shares"], f"Automatische stop-loss geraakt ({pr} <= {p['stop_loss']})")
        elif p.get("take_profit") and pr >= p["take_profit"]:
            sell(tk, p["shares"], f"Automatische take-profit geraakt ({pr} >= {p['take_profit']})")

    pos_info = {k: {"shares": v["shares"], "avg_price": round(v["avg_price"], 2),
                    "stop_loss": v.get("stop_loss"), "take_profit": v.get("take_profit")}
                for k, v in pf["positions"].items()}
    decisions = ask_gemini(market, {"cash": pf["cash"], "positions": pos_info}, total_value())

    valid = set(prices)
    for d in decisions:
        if d.get("ticker") in valid and d.get("action") == "SELL":
            sell(d["ticker"], int(d.get("shares", 0)), d.get("reason", ""))
    for d in decisions:
        if d.get("ticker") in valid and d.get("action") == "BUY":
            buy(d["ticker"], int(d.get("shares", 0)),
                float(d.get("stop_loss_pct") or CFG["default_stop_loss_pct"]),
                float(d.get("take_profit_pct") or CFG["default_take_profit_pct"]),
                d.get("reason", ""))

    for k, p in pf["positions"].items():
        p["last_price"] = px(k)
        p["avg_price"] = round(p["avg_price"], 4)
    pf["cash"] = round(pf["cash"], 2)

    bench = yf.Ticker(CFG["benchmark"]).history(period="5d")["Close"].dropna()
    tv = round(total_value(), 2)
    hist.append({"date": mkt_date, "total_value": tv, "cash": pf["cash"],
                 "benchmark": round(float(bench.iloc[-1]), 2)})
    pf["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pf["start_capital"] = CFG["start_capital"]
    pf["test_days"] = CFG["test_days"]

    save("portfolio.json", pf)
    save("trades.json", trades)
    save("history.json", hist)
    os.makedirs(os.path.join(ROOT, "docs", "data"), exist_ok=True)
    for f in ("portfolio.json", "trades.json", "history.json"):
        shutil.copy(os.path.join(D, f), os.path.join(ROOT, "docs", "data", f))
    print("Klaar", mkt_date, "waarde", tv)


if __name__ == "__main__":
    main()
