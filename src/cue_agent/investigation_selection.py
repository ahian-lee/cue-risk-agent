"""Choose between two predeclared policies using validation receipts only."""
import argparse
import json
from pathlib import Path
import pandas as pd


def choose(original, stable):
    rows=[]
    for name,p in (("original",original),("stable",stable)):
        d=json.loads((p/"criteria.json").read_text())
        b=pd.read_csv(p/"paired_intervals.csv").query("block==2")
        rows.append((all(v["protocol"] and v["restraint"] for v in d.values()),
                    float(b.macro_AP_change.mean()),name))
    return max(rows)[2]


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original",type=Path);ap.add_argument("stable",type=Path)
    args=ap.parse_args()
    print(choose(args.original,args.stable))
