"""市場因子研究：用真實價格檢驗「各種市場訊號能不能贏過一直抱著」。
規則全部事先寫死、月底收盤決定、下個月執行，含交易成本；前後兩半期間都要贏才算通過。"""
import json, os, time, io, urllib.request
import numpy as np, pandas as pd, yfinance as yf
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'data')
os.makedirs(OUT, exist_ok=True)
COST = 0.001425 * 0.6 * 2 + 0.001  # 台股手續費 6 折來回＋ETF 證交稅 0.1%（每次換手）
TICK = {'0050.TW': '元大台灣50（0050）', '^GSPC': '美國標普500', 'GC=F': '黃金', 'BTC-USD': '比特幣', 'TLT': '美國20年以上公債', '^VIX': 'VIX', 'TWD=X': '美元兌台幣', '^SOX': '費城半導體', '0056.TW': '元大高股息（0056）'}
FRED = {'T10Y2Y': '美債10年減2年利差', 'DFF': '聯準會基準利率'}

def fred(sid):
    with urllib.request.urlopen(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', timeout=60) as r:
        d = pd.read_csv(io.BytesIO(r.read()), index_col=0, parse_dates=True, na_values='.')
    return d.iloc[:, 0].dropna()

CLEAN = []
def clean(px):
    """資料清理：Yahoo 偶有錯價。規則事先寫死並記錄每一筆被剔除的資料。
    ① 價格須在合理區間（美元兌台幣 20–50）② 單日漲跌超過該資產合理上限、且隔天幾乎完全反轉者視為錯價 ③ 剔除後以前值補。"""
    px = px.copy()
    lim = {'0050.TW': 0.11, '0056.TW': 0.11}
    # ⓪ 未還原的分割：單日價格剛好變成 1/k（k=2..10，誤差 3% 內）且之後沒有回來 → 把之前的價格除以 k
    for c in lim:
        v = px[c].dropna(); r = v / v.shift(1)
        for d, x in r.items():
            for k in range(2, 11):
                if abs(x * k - 1) < 0.03:
                    px.loc[px.index < d, c] = px.loc[px.index < d, c] / k
                    CLEAN.append([c, d.strftime('%Y-%m-%d'), round(float(x), 4), f'價格突然變 1/{k}，判定為資料源未還原的股票分割，之前價格除以 {k}'])
    rng = {'TWD=X': (20, 50)}
    for c in px:
        s = px[c]
        if c in rng:
            bad = s[(s < rng[c][0]) | (s > rng[c][1])]
            for d, v in bad.items(): CLEAN.append([c, d.strftime('%Y-%m-%d'), round(float(v), 4), '超出合理區間'])
            s = s.mask((s < rng[c][0]) | (s > rng[c][1]))
        if c in lim:
            v = s.dropna(); r = v.pct_change(fill_method=None); r2 = r.shift(-1)
            bad = v[(r.abs() > lim[c]) & ((r + r2).abs() < lim[c] / 2)]
            for d, x in bad.items(): CLEAN.append([c, d.strftime('%Y-%m-%d'), round(float(x), 4), f'單日變動 {r[d]*100:.1f}% 且隔天反轉'])
            s = s.mask(s.index.isin(bad.index))
        px[c] = s
    return px

def load():
    px = yf.download(list(TICK), start='2000-01-01', progress=False, auto_adjust=True)['Close']
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = clean(px)
    f = {k: fred(k) for k in FRED}
    return px, f

def stats(r, rf=0.0):
    r = r.dropna()
    if len(r) < 12: return None
    eq = (1 + r).cumprod(); yrs = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / yrs) - 1; dd = (eq / eq.cummax() - 1).min(); vol = r.std() * np.sqrt(12)
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return {'cagr': round(cagr * 100, 2), 'mdd': round(dd * 100, 1), 'vol': round(vol * 100, 1), 'sharpe': round((r.mean() * 12) / vol, 2) if vol else 0,
            'worst': round(yr.min() * 100, 1), 'worstY': int(yr.idxmin()), 'total': round((eq.iloc[-1] - 1) * 100), 'from': r.index[0].strftime('%Y-%m'), 'to': r.index[-1].strftime('%Y-%m'), 'n': len(r)}

def main():
    px, fr = load()
    m = px.resample('ME').last()
    usd = m['TWD=X'].ffill()
    ret = m.pct_change(fill_method=None)
    # 換成台幣報酬（美元資產）
    twd = {}
    for k in ['^GSPC', 'GC=F', 'BTC-USD', 'TLT']: twd[k] = (m[k] * usd).pct_change()
    twd['0050.TW'] = ret['0050.TW']; twd['0056.TW'] = ret['0056.TW']; twd['USD'] = usd.pct_change()
    assets = {}
    names = {'0050.TW': TICK['0050.TW'], '0056.TW': TICK['0056.TW'], '^GSPC': '美國標普500（指數，不含股息，台幣計）', 'GC=F': '黃金期貨（台幣計）', 'BTC-USD': '比特幣（台幣計）', 'TLT': '美國20年以上公債 ETF（台幣計）', 'USD': '持有美元現金（只算匯率）'}
    for k, s in twd.items():
        st = stats(s.dropna())
        if st: assets[k] = dict(st, name=names[k])
    # 共同期間比較（2015 起，所有資產都有）
    common = pd.DataFrame(twd).loc['2015-01-01':].dropna()
    cmp = {k: stats(common[k]) for k in common}
    # ---------- 因子測試：訊號在則持有 0050，否則持有現金（0 報酬）----------
    base = ret['0050.TW'].dropna(); idx = base.index
    p50 = m['0050.TW']
    vix = m['^VIX']; curve = fr['T10Y2Y'].resample('ME').last(); sox = m['^SOX']; spx = m['^GSPC']
    usd3 = usd.pct_change(3)
    sig = {
        'ma10': ('0050 站上 10 個月均線才持有', (p50 > p50.rolling(10).mean()), 'Faber（2007）〈A Quantitative Approach to Tactical Asset Allocation〉的 10 個月均線法，套用在 0050'),
        'mom12': ('0050 過去 12 個月漲才持有', (p50.pct_change(12) > 0), '時間序列動能（本文分析）'),
        'sox10': ('費城半導體站上 10 個月均線才持有', (sox > sox.rolling(10).mean()), '台股權重大多是半導體（本文分析）'),
        'spx10': ('美股標普500站上 10 個月均線才持有', (spx > spx.rolling(10).mean()), '美股領先台股的說法（本文分析）'),
        'vix': ('VIX 低於 30 才持有（恐慌時退場）', (vix < 30), '恐慌指數（本文分析）'),
        'vixbuy': ('VIX 高於 25 才持有（恐慌時進場）', (vix > 25), '別人恐懼我貪婪（本文分析）'),
        'curve': ('美債殖利率曲線沒有倒掛才持有', (curve > 0), '利差倒掛被視為衰退前兆（本文分析）'),
        'usd': ('台幣近 3 個月沒有大貶（美元漲幅 < 3%）才持有', (usd3 < 0.03), '外資匯出常伴隨台幣貶值（本文分析）'),
    }
    res = {}
    for k, (name, s, why) in sig.items():
        s = s.reindex(idx).shift(1)  # 用上個月底的訊號決定這個月
        ok = s.notna()
        hold = s[ok].astype(bool); r = base[ok]
        strat = r.where(hold, 0.0)
        sw = hold.astype(int).diff().abs().fillna(0); strat = strat - sw * COST / 2
        bh = r
        half = len(r) // 2
        A = stats(strat); B = stats(bh)
        a1, b1 = stats(strat.iloc[:half]), stats(bh.iloc[:half]); a2, b2 = stats(strat.iloc[half:]), stats(bh.iloc[half:])
        win_cagr = A['cagr'] > B['cagr']; win_sh = A['sharpe'] > B['sharpe'] and A['mdd'] > B['mdd']
        robust = (a1['sharpe'] > b1['sharpe']) and (a2['sharpe'] > b2['sharpe'])
        verdict = '賺得比抱著多' if win_cagr and robust else '報酬較少但跌得少' if win_sh and robust else '沒有贏'
        cur = s.dropna(); now = sig[k][1].dropna()
        res[k] = {'name': name, 'why': why, 's': A, 'bh': B, 'h1': [a1, b1], 'h2': [a2, b2], 'inv': round(hold.mean() * 100), 'trades': int(sw.sum()),
                  'verdict': verdict, 'robust': bool(robust), 'now': bool(now.iloc[-1]) if len(now) else None, 'nowAt': now.index[-1].strftime('%Y-%m') if len(now) else ''}
    # 各資產套用同一條 10 個月均線規則（台幣計）
    trend = {}
    lv = {'0050.TW': m['0050.TW'], '^GSPC': m['^GSPC'] * usd, 'GC=F': m['GC=F'] * usd, 'BTC-USD': m['BTC-USD'] * usd, 'TLT': m['TLT'] * usd, '0056.TW': m['0056.TW']}
    for k, lvl in lv.items():
        lvl = lvl.dropna(); r = lvl.pct_change(fill_method=None).dropna(); sg = (lvl > lvl.rolling(10).mean()).reindex(r.index).shift(1)
        ok = sg.notna() & lvl.rolling(10).mean().reindex(r.index).shift(1).notna(); h = sg[ok].astype(bool); rr = r[ok]
        sw = h.astype(int).diff().abs().fillna(0); st = rr.where(h, 0.0) - sw * COST / 2
        half = len(rr) // 2; A, B = stats(st), stats(rr)
        rob = stats(st.iloc[:half])['sharpe'] > stats(rr.iloc[:half])['sharpe'] and stats(st.iloc[half:])['sharpe'] > stats(rr.iloc[half:])['sharpe']
        trend[k] = {'name': names[k], 's': A, 'bh': B, 'robust': bool(rob), 'inv': round(h.mean() * 100), 'trades': int(sw.sum()), 'now': bool(lvl.iloc[-1] > lvl.rolling(10).mean().iloc[-1])}
        print('trend', k, A['cagr'], B['cagr'], A['mdd'], B['mdd'], A['sharpe'], B['sharpe'], rob)
    # 今天的狀態
    last = {'0050': round(float(p50.dropna().iloc[-1]), 2), 'ma10': round(float(p50.rolling(10).mean().dropna().iloc[-1]), 2), 'vix': round(float(px['^VIX'].dropna().iloc[-1]), 2),
            'curve': round(float(fr['T10Y2Y'].iloc[-1]), 2), 'curveAt': fr['T10Y2Y'].index[-1].strftime('%Y-%m-%d'), 'usdtwd': round(float(px['TWD=X'].dropna().iloc[-1]), 3), 'fed': round(float(fr['DFF'].iloc[-1]), 2),
            'pxAt': px['0050.TW'].dropna().index[-1].strftime('%Y-%m-%d')}
    # 圖：各資產台幣累積報酬（2015 起，月）
    eq = (1 + common).cumprod()
    chart = {'dates': [d.strftime('%Y-%m') for d in eq.index], 'series': {k: [round(float(v), 4) for v in eq[k]] for k in eq}}
    json.dump({'at': int(time.time() * 1000), 'cost': COST, 'assets': assets, 'cmp': cmp, 'cmpFrom': common.index[0].strftime('%Y-%m'), 'factors': res, 'trend': trend, 'now': last, 'chart': chart, 'names': names,
               'clean': CLEAN, 'src': {'price': 'Yahoo Finance（yfinance，月底收盤，已含股息調整）', 'fred': 'FRED（美國聖路易聯準銀行）T10Y2Y、DFF'}}, open(os.path.join(OUT, 'factors.json'), 'w'), ensure_ascii=False)
    for k, v in res.items(): print(k, v['verdict'], v['s']['cagr'], 'vs', v['bh']['cagr'], 'mdd', v['s']['mdd'], v['bh']['mdd'], 'sh', v['s']['sharpe'], v['bh']['sharpe'], 'robust', v['robust'], 'now', v['now'])
    for k, v in cmp.items(): print(k, v)

if __name__ == '__main__': main()
