import json, os, shutil, sys, time
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data")
CFG = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))

SUFFIX_CUR = {".AS": "EUR", ".DE": "EUR", ".PA": "EUR", ".BR": "EUR", ".MI": "EUR", ".MC": "EUR",
              ".HE": "EUR", ".F": "EUR", ".CO": "DKK", ".ST": "SEK", ".L": "GBp", ".SW": "CHF"}
BOOKS = [("ai", ""), ("control", "control_")]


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


def currency(tk):
    for s, c in SUFFIX_CUR.items():
        if tk.endswith(s):
            return c
    return "USD"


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


def news(tk):
    out = []
    try:
        for n in (yf.Ticker(tk).news or [])[:5]:
            c = n.get("content", n)
            title = c.get("title")
            if title:
                out.append(title)
    except Exception:
        pass
    return out


def metrics(tk, h):
    h = h.dropna(subset=["Close"])
    if len(h) < 60:
        return None
    f = to_eur_factor(currency(tk))
    c = h["Close"]
    price = float(c.iloc[-1]) / f
    sma50 = float(c.rolling(50).mean().iloc[-1]) / f
    sma200 = float(c.rolling(200).mean().iloc[-1]) / f if len(c) >= 200 else None
    a = float(atr(h).iloc[-1]) / f
    vol = h["Volume"].fillna(0)

    def ret(n):
        return float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 if len(c) > n else None

    r20, r60, r120 = ret(20), ret(60), ret(120)
    rs = float(rsi(c).iloc[-1])
    score = 0.5 * (r60 or 0) + 0.3 * (r20 or 0) + 0.2 * (r120 if r120 is not None else (r60 or 0))
    if rs > 85:
        score -= 15
    return {
        "ticker": tk,
        "date": h.index[-1].strftime("%Y-%m-%d"),
        "price": round(price, 2),
        "open": round(float(h["Open"].iloc[-1]) / f, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2) if sma200 else None,
        "above_sma50": bool(price > sma50),
        "above_sma200": bool(sma200 and price > sma200),
        "rsi14": round(rs, 1),
        "atr14": round(a, 2),
        "atr_pct": round(a / price * 100, 2),
        "ret_20d_pct": round(r20, 1) if r20 is not None else None,
        "ret_60d_pct": round(r60, 1) if r60 is not None else None,
        "ret_120d_pct": round(r120, 1) if r120 is not None else None,
        "momentum_score": round(score, 1),
        "volume_vs_avg": round(float(vol.iloc[-1]) / max(float(vol.tail(20).mean()), 1), 2),
        "turnover_eur": round(float(vol.tail(20).mean()) * price),
    }


def ask_gemini(market, pf, total, recent):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""Je bent een agressieve maar gedisciplineerde momentum-trader voor een PAPER TRADING experiment (virtueel geld, EUR).
Doel: de markt (S&P 500) met flinke marge verslaan. Universum: large caps, groeiaandelen en small/mid caps. Je krijgt een shortlist van de sterkste momentum-aandelen (momentum_score = gewogen 20/60/120-daags rendement, alleen boven SMA200) plus je huidige posities.
Strategie: koop sterke trends (hoge score, boven SMA50 en SMA200, volumebevestiging via volume_vs_avg, ondersteunend nieuws), laat winnaars lopen, verkoop bij trendbreuk (onder SMA50 met negatief nieuws, uitputting RSI > 85 met afnemend volume). Wees selectief: liever 4-8 overtuigende posities dan veel kleine. Wissel niet heen en weer.
Kosten: {CFG['fee_fixed']} EUR per trade plus spread (0,1% bij large caps tot 0,8% bij small caps).
LET OP: orders die je nu geeft worden uitgevoerd tegen de OPENINGSKOERS van de volgende beursdag.
Regels: geen short, geen hefboom, cash beschikbaar {pf['cash']:.2f} EUR, portefeuillewaarde {total:.2f} EUR, max {CFG['max_positions']} posities.
Python-vangnet (wordt automatisch afgedwongen): positiegrootte begrensd op {CFG['risk_per_trade_pct']}% portefeuillerisico met trailing stop van {CFG['atr_stop_mult']}x ATR14, max positiegrootte per liquiditeitsklasse, geen koop onder SMA200, drawdown-stop, {CFG['cooldown_days']} dagen cooldown na verkoop.
Alle prijzen in EUR. Aantal aandelen is een geheel getal.

OPENSTAANDE POSITIES (incl. stop_loss):
{json.dumps(pf['positions'], ensure_ascii=False)}

LAATSTE TRADES:
{json.dumps(recent, ensure_ascii=False)}

MARKTDATA:
{json.dumps(market, ensure_ascii=False)}

Geef voor ELKE ticker in de marktdata precies een beslissing. Antwoord ALLEEN met geldige JSON:
{{"decisions":[{{"ticker":"...","action":"BUY|SELL|HOLD","shares":0,
"take_profit_pct":30,"reason":"korte, heldere onderbouwing in het Nederlands"}}]}}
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


class Book:
    def __init__(self, pf, trades, hist, M, date):
        self.pf, self.trades, self.hist, self.M, self.date = pf, trades, hist, M, date

    def px(self, tk):
        m = self.M.get(tk)
        return m["price"] if m else self.pf["positions"].get(tk, {}).get("last_price", 0)

    def total(self):
        return self.pf["cash"] + sum(p["shares"] * self.px(k) for k, p in self.pf["positions"].items())

    def tier(self, tk):
        t = self.M.get(tk, {}).get("turnover_eur", 0)
        for x in CFG["tiers"]:
            if t >= x["min_turnover"]:
                return x
        return CFG["tiers"][-1]

    def fee(self, v, tk):
        return CFG["fee_fixed"] + v * self.tier(tk)["spread_pct"] / 100

    def recently_sold(self, tk):
        s = [t for t in self.trades if t["ticker"] == tk and t["action"] == "SELL"]
        if not s:
            return False
        return (pd.Timestamp(self.date) - pd.Timestamp(s[-1]["date"])).days < CFG["cooldown_days"]

    def sell(self, tk, n, reason, price):
        p = self.pf["positions"].get(tk)
        if not p or n <= 0:
            return
        n = min(n, p["shares"])
        gross = n * price
        cost = self.fee(gross, tk)
        pnl = gross - cost - n * p["avg_price"]
        self.pf["cash"] += gross - cost
        p["shares"] -= n
        if p["shares"] == 0:
            del self.pf["positions"][tk]
        self.trades.append({"date": self.date, "ticker": tk, "action": "SELL", "shares": n,
                            "price": price, "cost": round(cost, 2), "pnl": round(pnl, 2), "reason": reason})

    def buy(self, tk, n, tp, reason, price):
        m = self.M.get(tk)
        if not m or price <= 0 or n <= 0:
            return
        a = m["atr14"]
        total = self.total()
        held = self.pf["positions"].get(tk, {}).get("shares", 0)
        wanted = n
        n = min(n, int((self.tier(tk)["max_position_pct"] / 100 * total - held * price) // price))
        stop_dist = CFG["atr_stop_mult"] * a
        n = min(n, int((total * CFG["risk_per_trade_pct"] / 100) // stop_dist))
        usable = self.pf["cash"] - CFG["min_cash_pct"] / 100 * total
        while n > 0 and n * price + self.fee(n * price, tk) > usable:
            n -= 1
        if n <= 0:
            return
        if n < wanted:
            reason += f" [Python-limiet: {wanted} -> {n} aandelen]"
        cost = self.fee(n * price, tk)
        self.pf["cash"] -= n * price + cost
        p = self.pf["positions"].setdefault(tk, {"shares": 0, "avg_price": 0.0})
        p["avg_price"] = (p["avg_price"] * p["shares"] + n * price + cost) / (p["shares"] + n)
        p["shares"] += n
        p["stop_loss"] = max(p.get("stop_loss") or 0, round(price - stop_dist, 2))
        p["take_profit"] = round(price * (1 + tp / 100), 2)
        self.trades.append({"date": self.date, "ticker": tk, "action": "BUY", "shares": n,
                            "price": price, "cost": round(cost, 2), "pnl": None, "reason": reason})

    def morning(self):
        pf = self.pf
        pending = sorted(pf.get("pending", []), key=lambda o: o["action"] != "SELL")
        for o in pending:
            tk = o["ticker"]
            m = self.M.get(tk)
            if not m:
                continue
            tag = f"[uitgevoerd op opening {self.date}] "
            if o["action"] == "SELL":
                self.sell(tk, o["shares"], tag + o["reason"], m["open"])
            else:
                self.buy(tk, o["shares"], o["tp"], tag + o["reason"], m["open"])
        pf["pending"] = []
        for tk, p in list(pf["positions"].items()):
            pr = self.px(tk)
            if p.get("stop_loss") and pr <= p["stop_loss"]:
                self.sell(tk, p["shares"], f"Automatische (trailing) stop-loss geraakt ({pr} <= {p['stop_loss']})", pr)
        for tk, p in pf["positions"].items():
            m = self.M.get(tk)
            if m:
                p["stop_loss"] = max(p.get("stop_loss") or 0, round(self.px(tk) - CFG["atr_stop_mult"] * m["atr14"], 2))

    def halted(self):
        peak = max([CFG["start_capital"]] + [h["total_value"] for h in self.hist])
        return self.total() < peak * (1 - CFG["max_drawdown_halt_pct"] / 100)

    def place(self, decisions, valid, eligible_set):
        pf = self.pf
        orders = []
        for d in decisions:
            tk = d.get("ticker")
            if tk in valid and d.get("action") == "SELL" and tk in pf["positions"]:
                n = to_int(d.get("shares")) or pf["positions"][tk]["shares"]
                orders.append({"ticker": tk, "action": "SELL", "shares": n, "tp": 0,
                               "reason": d.get("reason", ""), "placed": self.date})
        slots = CFG["max_positions"] - len(pf["positions"])
        if not self.halted():
            for d in decisions:
                tk = d.get("ticker")
                n = to_int(d.get("shares"))
                if tk not in valid or d.get("action") != "BUY" or n <= 0:
                    continue
                if tk not in eligible_set or self.recently_sold(tk):
                    continue
                if tk not in pf["positions"]:
                    if slots <= 0:
                        continue
                    slots -= 1
                orders.append({"ticker": tk, "action": "BUY", "shares": n,
                               "tp": to_pct(d.get("take_profit_pct"), 30),
                               "reason": d.get("reason", ""), "placed": self.date})
        pf["pending"] = orders
        return orders

    def finalize(self, bench, extra):
        pf = self.pf
        for k, p in pf["positions"].items():
            p["last_price"] = self.px(k)
            p["avg_price"] = round(p["avg_price"], 4)
        pf["cash"] = round(pf["cash"], 2)
        tv = round(self.total(), 2)
        entry = {"date": self.date, "total_value": tv, "cash": pf["cash"], "benchmark": bench}
        entry.update(extra)
        self.hist.append(entry)
        pf["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        pf["start_capital"] = CFG["start_capital"]
        pf["test_days"] = CFG["test_days"]
        return tv


def control_decisions(book, elig, short):
    k = CFG.get("control_positions", 5)
    rank = {m["ticker"]: i for i, m in enumerate(elig)}
    out, keep = [], 0
    for tk in book.pf["positions"]:
        m = book.M.get(tk)
        if not m:
            continue
        if not m["above_sma200"] or not m["above_sma50"]:
            out.append({"ticker": tk, "action": "SELL", "shares": 0,
                        "reason": "Regelsysteem: trendbreuk (onder SMA50 of SMA200)"})
        elif rank.get(tk, 999) >= 2 * k:
            out.append({"ticker": tk, "action": "SELL", "shares": 0,
                        "reason": f"Regelsysteem: momentumrang gezakt naar {rank.get(tk, 999) + 1}"})
        else:
            keep += 1
    total = book.total()
    for m in elig[:k]:
        if keep >= k:
            break
        tk = m["ticker"]
        if tk in book.pf["positions"] or not m["above_sma50"] or m["rsi14"] >= 85:
            continue
        n = int(0.18 * total / m["price"])
        out.append({"ticker": tk, "action": "BUY", "shares": n, "take_profit_pct": 30,
                    "reason": f"Regelsysteem: top-{k} momentum (score {m['momentum_score']}), boven SMA50 en SMA200, RSI {m['rsi14']}"})
        keep += 1
    return out


def main():
    force = "--force" in sys.argv
    state = {}
    for name, pre in BOOKS:
        pf = load(pre + "portfolio.json", {})
        if not pf:
            pf = {"cash": CFG["start_capital"], "positions": {}}
        pf.setdefault("positions", {})
        state[name] = (pf, load(pre + "trades.json", []), load(pre + "history.json", []))

    held = [k for n, _ in BOOKS for k in state[n][0]["positions"]]
    tickers = list(dict.fromkeys(CFG["universe"] + held))
    raw = yf.download(tickers, period="2y", group_by="ticker", auto_adjust=True, threads=True, progress=False)
    M = {}
    for tk in tickers:
        try:
            m = metrics(tk, raw[tk])
            if m:
                M[tk] = m
        except Exception as e:
            print("Data fout", tk, e)
    if not M:
        sys.exit("Geen marktdata")

    mkt_date = max(m["date"] for m in M.values())
    M = {k: v for k, v in M.items() if v["date"] == mkt_date}
    active = [n for n, _ in BOOKS if force or not (state[n][2] and state[n][2][-1]["date"] == mkt_date)]
    if not active:
        print("Al verwerkt / beurs gesloten:", mkt_date)
        return

    bt = yf.Ticker(CFG["benchmark"])
    bh = bt.history(period="1mo").dropna(subset=["Close"])
    bh = bh[bh.index.strftime("%Y-%m-%d") <= mkt_date]
    bench = round(float(bh["Close"].iloc[-1]) / to_eur_factor("USD"), 2)

    elig = [m for m in M.values() if m["above_sma200"] and m["turnover_eur"] >= CFG["min_turnover_eur"]]
    elig.sort(key=lambda m: -m["momentum_score"])
    short = [m["ticker"] for m in elig[:CFG["shortlist_size"]]]
    shortlist = [{"ticker": m["ticker"], "price": m["price"], "score": m["momentum_score"],
                  "rsi": m["rsi14"], "r20": m["ret_20d_pct"]} for m in elig[:CFG["shortlist_size"]]]

    for name, pre in BOOKS:
        if name not in active:
            continue
        pf, trades, hist = state[name]
        book = Book(pf, trades, hist, M, mkt_date)
        book.morning()
        extra = {}
        if name == "ai":
            focus = list(dict.fromkeys(short + [k for k in pf["positions"] if k in M]))
            market = []
            for tk in focus:
                m = {k: v for k, v in M[tk].items() if k != "open"}
                m["news"] = news(tk)
                market.append(m)
            pos_info = {k: {"shares": v["shares"], "avg_price": round(v["avg_price"], 2),
                            "stop_loss": v.get("stop_loss"), "take_profit": v.get("take_profit")}
                        for k, v in pf["positions"].items()}
            decisions, ok = ask_gemini(market, {"cash": pf["cash"], "positions": pos_info}, book.total(), trades[-10:])
            extra = {"gemini_ok": ok}
        else:
            focus = list(dict.fromkeys(short + [k for k in pf["positions"] if k in M]))
            decisions = control_decisions(book, elig, short)
        extra["halted"] = book.halted()
        orders = book.place(decisions, set(focus), set(short))
        pf["shortlist"] = shortlist
        tv = book.finalize(bench, extra)
        save(pre + "portfolio.json", pf)
        save(pre + "trades.json", trades)
        save(pre + "history.json", hist)
        print("Klaar", name, mkt_date, "waarde", tv, "orders", len(orders))

    os.makedirs(os.path.join(ROOT, "docs", "data"), exist_ok=True)
    for _, pre in BOOKS:
        for f in ("portfolio.json", "trades.json", "history.json"):
            src = os.path.join(D, pre + f)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(ROOT, "docs", "data", pre + f))


if __name__ == "__main__":
    main()
