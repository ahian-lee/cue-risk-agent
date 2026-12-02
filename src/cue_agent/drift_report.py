"""Reconstruct business decisions and summarize instrumented online receipts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .online import outcomes


def summarize(directory):
    directory=Path(directory)
    rows=[json.loads(p.read_text()) for p in sorted(directory.glob("cal-*.json"))]
    points=[]
    for scope in ("all","high","drift","disagreement"):
        for arm in ("local","rule","always","cue"):
            for run in sorted({r["run"] for r in rows}):
                sel=[r for r in rows if r["arm"]==arm and r["run"]==run and
                     (scope=="all" or scope=="high" and r["high"] or r.get("high_"+scope,False))]
                if not sel:continue
                y,s,a=[],[],[];aps=[]
                for r in sel:
                    labels=np.asarray(r["labels"]);scores=np.asarray(r["scores"])
                    alerts=scores>r["threshold"]
                    y.extend(labels);s.extend(scores);a.extend(alerts)
                    aps.append(outcomes(labels,scores,alerts)['ap'])
                stats=outcomes(y,s,a)
                known=[r['tokens'] for r in sel if r['tokens'] is not None]
                points.append(dict(scope=scope,arm=arm,run=run,windows=len(sel),macro_ap=np.mean(aps)
                                   if None not in aps else None,requests=sum(r['requests'] for r in sel),
                                   mean_tokens=np.mean(known) if len(known)==len(sel) else None,
                                   known_tokens=sum(known),unknown_usage=len(sel)-len(known),
                                   latency_ms=np.mean([r['elapsed_ms'] for r in sel]),
                                   http_ms=np.mean([r['http_ms'] for r in sel]),**stats))
    result=pd.DataFrame(points)
    summary=result.groupby(['scope','arm']).agg({c:['mean','std'] for c in (
        'windows','ap','macro_ap','tp','fp','recall','fpr','requests','mean_tokens','unknown_usage','latency_ms','http_ms')})
    for key,g in result.groupby(['scope','arm']):
        if g.mean_tokens.isna().any():
            summary.loc[key,('mean_tokens','mean')]=np.nan
            summary.loc[key,('mean_tokens','std')]=np.nan
    return result,summary


def verify(directory, *, expected_windows=None):
    directory=Path(directory)
    rows=[json.loads(f.read_text()) for f in directory.glob('cal-*.json')]
    frame = pd.DataFrame(rows)
    expected = expected_windows if expected_windows is not None else (8 if directory.name.startswith("v5_market") else 9)
    if set(frame.run) != set(range(3)) or set(frame.window) != set(range(expected)):
        raise ValueError("missing development window or run")
    if len(rows) != expected * 3 * 4:
        raise ValueError("incomplete experiment")
    replies = [r["response_id"] for r in rows if r["response_id"] is not None]
    if len(set(replies)) != len(replies):
        raise ValueError("provider receipt reused")
    grouped=frame.groupby(['window','run'])
    for _,g in grouped:
        if len(g)!=4 or set(g.arm)!={'local','rule','always','cue'} or len(set(map(tuple,g.labels)))!=1:
            raise ValueError("incomplete or mismatched four-arm comparison")
    for r in rows:
        if r['status'] in ('local','reuse') and (r['requests']!=0 or r['tokens']!=0):
            raise ValueError("a skipped window contains a provider request")
        if r['status']=='timeout_local' and (r['scores']!=r['local_scores'] or r['threshold']!=r['local_threshold']):
            raise ValueError("fallback differs from frozen local score or threshold")
    runs,summary=summarize(directory)
    for filename,frame,index in [('runs.csv',runs,False),('summary.csv',summary,True)]:
        if frame.to_csv(index=index).encode()!=(directory/filename).read_bytes():
            raise ValueError(f"V5 receipt mismatch: {filename}")
    print('byte-identical V5 development runs and summary')


def verdict(runs):
    checks={}
    for scope in ('all','high'):
        table=runs[runs.scope==scope].groupby('arm').mean(numeric_only=True)
        if set(table.index)!={'local','cue','rule','always'}:
            checks[scope+'_support']=False
            continue
        cue=table.loc['cue'];peers=table.loc[['local','rule']]
        for metric in ('ap','recall'):
            checks[scope+'_'+metric]=bool(cue[metric]>peers[metric].max())
        checks[scope+'_fpr']=bool(cue.fpr<peers.fpr.min())
    all_rows=runs[runs.scope=='all'].groupby('arm').mean(numeric_only=True)
    checks['requests_vs_rule']=bool(all_rows.loc['cue','requests']<=all_rows.loc['rule','requests'])
    for metric in ('requests','latency_ms'):
        checks['half_'+metric]=bool(all_rows.loc['cue',metric]<=.5*all_rows.loc['always',metric])
    return checks


DEVELOPMENT = ("v5_online_dev", "v5_budget_dev", "v5_reuse_dev", "v5_market_dev", "v5_market_rich",
               "v5_market_micro", "v5_market_refresh")
NAMES = {"local": "Pure Local Ensemble", "rule": "Simple Rule Router",
         "always": "Always-LLM", "cue": "CUE-Router"}


def public_table(summary, scope):
    fields = ("ap", "macro_ap", "recall", "fpr", "tp", "fp", "requests", "mean_tokens", "latency_ms")
    rows = ["| Policy | Pooled AP | Macro AP | Recall (%) | FPR (%) | TP | FP | HTTP calls | Tokens/window | ms/window |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, name in NAMES.items():
        cells = [name]
        for field in fields:
            pair = summary.loc[(scope, arm), field]
            if field in ("recall", "fpr"):
                pair = pair * 100
            digits = 4 if field in ("ap", "macro_ap") else 2 if field in ("recall", "fpr") else 1
            cells.append(f"{pair['mean']:.{digits}f} ± {pair['std']:.{digits}f}")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def verify_publication():
    for name in DEVELOPMENT:
        verify(Path("outputs") / name)
    _, summary = summarize(Path("outputs/v5_market_refresh"))
    for document in ("README.md", "README_CN.md", "RESULTS.md", "AI_HANDOFF/02_REPORT.md"):
        contents = Path(document).read_text()
        for scope in ("all", "high"):
            if public_table(summary, scope) not in contents:
                raise ValueError(f"published table differs: {document} {scope}")
    for path in ("outputs/v5_alerts.svg", "docs/v5_alerts.svg"):
        if Path(path).read_bytes() != alert_figure(summary).encode():
            raise ValueError(f"published figure differs: {path}")
    print("verified public V5 development tables and figure from four-arm receipts")


def alert_figure(summary):
    """Mean alert counts at the historical operating point, using a shared scale."""
    from math import ceil
    records = summary.loc["high"]
    limit = ceil(records.loc[:, [("tp","mean"), ("fp","mean")]].max().max()/50)*50
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 278" role="img">',
              '<title>True and false alerts in flagged development windows</title>',
              '<rect width="650" height="278" fill="white"/>',
              '<g font-family="sans-serif" fill="#192c38">',
              '<text x="16" y="26" font-size="19">Alerts in flagged Mt. Gox windows</text>',
              '<text x="16" y="49" font-size="13">Development · mean of 3 runs · green: true alerts · orange: false alerts</text>']
    for i, (arm, label) in enumerate(NAMES.items()):
        y = 76 + 48*i
        pieces.append(f'<text x="16" y="{y+12}" font-size="14">{label}</text>')
        for j, (col,color) in enumerate((("tp","#137863"),("fp","#b9531f"))):
            value = records.loc[arm,(col,"mean")]
            width = 365*value/limit
            top = y+16*j
            pieces += [f'<rect x="172" y="{top}" width="{width:.2f}" height="12" fill="{color}"/>',
                       f'<text x="{178+width:.2f}" y="{top+11}" font-size="12">{value:.1f}</text>']
    return "\n".join([*pieces, "</g></svg>", ""])
