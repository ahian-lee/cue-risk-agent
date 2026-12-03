"""Fetch a disjoint earlier development slice, never the published reserve."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

URL = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/b3e6a1ae-465e-4106-986e-a7c6b777e020"
SIZE = 986063630
MIB = 1024 ** 2


def download():
    out = Path("data/gox_earlier_dev.csv")
    if out.exists():
        raise FileExistsError(out)
    cache = Path("data/gox_earlier_chunks")
    cache.mkdir(exist_ok=True)
    def read(bounds):
        start, end = bounds
        dest = cache / f"{start}-{end}.bin"
        if dest.is_file() and dest.stat().st_size == end-start+1:
            return dest.read_bytes()
        for attempt in range(4):
            try:
                req = Request(URL + f"?offset={start}&attempt={attempt}", headers={"Range": f"bytes={start}-{end}"})
                with urlopen(req, timeout=40) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                        raise ValueError("source did not honor the requested range")
                    data = response.read(end-start+2)
                if len(data) != end-start+1:
                    raise ValueError("short read")
                dest.write_bytes(data)
                return data
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                sleep(attempt + 1)
    ranges = [(a, a+MIB//4-1) for a in range(SIZE-64*MIB, SIZE-32*MIB, MIB//4)]
    with ThreadPoolExecutor(8) as pool:
        header, *chunks = pool.map(read, [(0,4095), *ranges])
    body = b"".join(chunks).split(b"\n", 1)[1].rsplit(b"\n", 1)[0]
    cols = list(pd.read_csv("data/gox_v5_history_dev.csv", nrows=0).columns)
    frame = pd.read_csv(BytesIO(header.splitlines()[0]+b"\n"+body), usecols=[
        "time_since_last_trade" if c == "time" else c for c in cols])
    gaps = frame.pop("time_since_last_trade").to_numpy()
    if not np.isfinite(gaps).all() or min(gaps) < 0:
        raise ValueError("invalid chronological gaps")
    frame["time"] = gaps.cumsum()
    frame = frame[(frame.time > frame.time.iloc[0]) & (frame.time < frame.time.iloc[-1])]
    frame[cols].to_csv(out, index=False, mode="x")
    print("earlier development trades", len(frame))


if __name__ == "__main__":
    download()
