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


def to_int(x):
    try:
        return max(0, int(float(x)))
    except (TypeError, ValueError):
        return 0


def to_pct(x, default):
    try:
        v = float(x)
        return v if 0 < v < 500 else default
    except (TypeError, ValueError):
        return default


_fx = {}
def to_eur_factor(cur):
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


def atr(h, n=14):
    pc = h["Close"].shift(1)
    tr = pd.concat([h["High"] - h["Low"], (h["High"] - pc).abs(), (h["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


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
    h = t.history(period="2y").dropna(subset=["Close"])
    if len(h) < 30:
        return None
    try:
        cur = t.fast_info.get("currency", "EUR")
    except Exception:
        cur = "EUR"
    f = to_eur_factor(cur)
    c = h["Close"]
    price = float(c.iloc[-1]) / f
    sma50 = float(c.rolling(50).mean().iloc[-1]) / f if len(c) >= 50 else None
    sma200 = float(c.rolling(200).mean().iloc[-1]) / f if len(c) >= 200 else None
    a = float(atr(h).iloc[-1]) / f
    vol = h["Volume"].fillna(0)
    return {
        "ticker": tk,
        "date": h.index[-1].strftime("%Y-%m-%d"),
        "price": round(price, 2),
        "sma50": round(sma50, 2) if sma50 else None,
        "sma200": round(sma200, 2) if sma200 else None,
        "above_sma200": bool(sma200 and price > sma200),
        "rsi14": round(float(rsi(c).iloc[-1]), 1),
        "atr14": round(a, 2),
        "atr_pct": round(a / price * 100, 2),
        "change_5d_pct": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2),
        "change_20d_pct": round(float(c.iloc[-1] / c.iloc[-21] - 1) * 100, 2),
        "volume": int(vol.iloc[-1]),
        "avg_volume_20d": int(vol.tail(20).mean()),
        "news": news(t),
    }


def ask_gemini(market, pf, total, recent):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""Je bent een voorzichtige, rationele aandelenanalist voor een PAPER TRADING experiment (virtueel geld, EUR).
Doel: het rendement van de markt verslaan met beperkte drawdown. Strategie: volg trends, laat winnaars lopen, kap verliezen vroeg.
Voorkeur voor HOLD tenzij er een duidelijke reden is; elke trade kost {CFG['fee_fixed']} EUR + {CFG['fee_spread_pct']}%. Wissel niet heen en weer.
Regels: alleen kopen met beschikbare cash ({pf['cash']:.2f} EUR), geen short, geen hefboom,
max {CFG['max_position_pct']}% van de portefeuille ({total:.2f} EUR) per positie, max {CFG['max_positions']} posities.
Python-vangnet (je hoeft hier niet op te letten, het wordt automatisch afgedwongen): geen nieuwe koop onder de SMA200,
aantal wordt begrensd op {CFG['risk_per_trade_pct']}% portefeuillerisico per trade met een stop van {CFG['atr_stop_mult']}x ATR14 (trailing),
stop-loss wordt automatisch uitgevoerd, geen herkoop binnen {CFG['cooldown_days']} dagen na verkoop.
Alle prijzen zijn in EUR. Aantal aandelen is een geheel getal.

OPENSTAANDE POSITIES (incl. huidige stop_loss):
{json.dumps(pf['positions'], ensure_ascii=False)}

LAATSTE TRADES:
{json.dumps(recent, ensure_ascii=False)}

MARKTDATA PER TICKER:
{json.dumps(market, ensure_ascii=False)}

Geef voor ELKE ticker precies een beslissing. Antwoord ALLEEN met geldige JSON in dit formaat:
{{"decisions":[{{"ticker":"...","action":"BUY|SELL|HOLD","shares":0,
"take_profit_pct":20,"reason":"korte, heldere onderbouwing in het Nederlands"}}]}}
Bij HOLD is shares 0. Bij SELL maximaal het aantal dat je bezit."""
    for attempt in range(3):
        try:
            r = client.models.generate_content(
                model=CFG["model"],
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.3),
            )
            return json.loads(r.text)["decisions"], True
        except Exception as e:
            print("Gemini fout:", e)
            time.sleep(10 * (attempt + 1))
    return [], False


def main():
    force = "--force" in sys.argv
    pf = load("portfolio.json", {})
    if not pf:
        pf = {"cash": CFG["start_capital"], "positions": {}}
    trades = load("trades.json", [])
    hist = load("history.json", [])

    market, prices, atrs, above = [], {}, {}, {}
    for tk in CFG["watchlist"]:
        try:
            m = market_data(tk)
            if m:
                market.append(m)
                prices[tk] = m["price"]
                atrs[tk] = m["atr14"]
                above[tk] = m["above_sma200"]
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

    def recently_sold(tk):
        s = [t for t in trades if t["ticker"] == tk and t["action"] == "SELL"]
        if not s:
            return False
        return (pd.Timestamp(mkt_date) - pd.Timestamp(s[-1]["date"])).days < CFG["cooldown_days"]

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

    def buy(tk, n, tp, reason):
        price, a = px(tk), atrs.get(tk)
        if price <= 0 or n <= 0 or not a:
            return
        total = total_value()
        held = pf["positions"].get(tk, {}).get("shares", 0)
        wanted = n
        n = min(n, int((CFG["max_position_pct"] / 100 * total - held * price) // price))
        stop_dist = CFG["atr_stop_mult"] * a
        n = min(n, int((total * CFG["risk_per_trade_pct"] / 100) // stop_dist))
        usable = pf["cash"] - CFG["min_cash_pct"] / 100 * total
        while n > 0 and n * price + fee(n * price) > usable:
            n -= 1
        if n <= 0:
            return
        if n < wanted:
            reason += f" [Python-limiet: {wanted} -> {n} aandelen]"
        cost = fee(n * price)
        pf["cash"] -= n * price + cost
        p = pf["positions"].setdefault(tk, {"shares": 0, "avg_price": 0.0})
        p["avg_price"] = (p["avg_price"] * p["shares"] + n * price + cost) / (p["shares"] + n)
        p["shares"] += n
        p["stop_loss"] = max(p.get("stop_loss") or 0, round(price - stop_dist, 2))
        p["take_profit"] = round(price * (1 + tp / 100), 2)
        trades.append({"date": mkt_date, "ticker": tk, "action": "BUY", "shares": n,
                       "price": price, "cost": round(cost, 2), "pnl": None, "reason": reason})

    for tk, p in list(pf["positions"].items()):
        pr = px(tk)
        if p.get("stop_loss") and pr <= p["stop_loss"]:
            sell(tk, p["shares"], f"Automatische (trailing) stop-loss geraakt ({pr} <= {p['stop_loss']})")
    for tk, p in pf["positions"].items():
        a = atrs.get(tk)
        if a:
            p["stop_loss"] = max(p.get("stop_loss") or 0, round(px(tk) - CFG["atr_stop_mult"] * a, 2))

    peak = max([CFG["start_capital"]] + [h["total_value"] for h in hist])
    halted = total_value() < peak * (1 - CFG["max_drawdown_halt_pct"] / 100)

    pos_info = {k: {"shares": v["shares"], "avg_price": round(v["avg_price"], 2),
                    "stop_loss": v.get("stop_loss"), "take_profit": v.get("take_profit")}
                for k, v in pf["positions"].items()}
    decisions, ok = ask_gemini(market, {"cash": pf["cash"], "positions": pos_info}, total_value(), trades[-10:])

    valid = set(prices)
    for d in decisions:
        if d.get("ticker") in valid and d.get("action") == "SELL":
            sell(d["ticker"], to_int(d.get("shares")), d.get("reason", ""))
    if halted:
        print("Drawdown-stop actief: geen nieuwe aankopen")
    else:
        for d in decisions:
            tk = d.get("ticker")
            if tk not in valid or d.get("action") != "BUY":
                continue
            if CFG["require_above_sma200"] and not above.get(tk):
                continue
            if recently_sold(tk):
                continue
            if tk not in pf["positions"] and len(pf["positions"]) >= CFG["max_positions"]:
                continue
            buy(tk, to_int(d.get("shares")), to_pct(d.get("take_profit_pct"), 20), d.get("reason", ""))

    for k, p in pf["positions"].items():
        p["last_price"] = px(k)
        p["avg_price"] = round(p["avg_price"], 4)
    pf["cash"] = round(pf["cash"], 2)

    bt = yf.Ticker(CFG["benchmark"])
    bh = bt.history(period="1mo").dropna(subset=["Close"])
    bh = bh[bh.index.strftime("%Y-%m-%d") <= mkt_date]
    try:
        bcur = bt.fast_info.get("currency", "USD")
    except Exception:
        bcur = "USD"
    bench_eur = float(bh["Close"].iloc[-1]) / to_eur_factor(bcur)

    tv = round(total_value(), 2)
    hist.append({"date": mkt_date, "total_value": tv, "cash": pf["cash"],
                 "benchmark": round(bench_eur, 2), "gemini_ok": ok, "halted": halted})
    pf["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pf["start_capital"] = CFG["start_capital"]
    pf["test_days"] = CFG["test_days"]

    save("portfolio.json", pf)
    save("trades.json", trades)
    save("history.json", hist)
    os.makedirs(os.path.join(ROOT, "docs", "data"), exist_ok=True)
    for f in ("portfolio.json", "trades.json", "history.json"):
        shutil.copy(os.path.join(D, f), os.path.join(ROOT, "docs", "data", f))
    print("Klaar", mkt_date, "waarde", tv, "gemini_ok", ok)


if __name__ == "__main__":
    main()
