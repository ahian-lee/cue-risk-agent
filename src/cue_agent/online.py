"""One online routing decision. Skip before opening a connection; never retry."""
from dataclasses import dataclass, asdict
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import socket
from time import perf_counter
from urllib.parse import urlsplit
import numpy as np
from sklearn.metrics import average_precision_score


@dataclass
class Receipt:
    status: str = "local"
    requests: int = 0
    tokens: int | None = 0
    elapsed_ms: float = 0.
    http_ms: float = 0.
    requested_model: str | None = None
    response_model: str | None = None
    response_id: str | None = None
    plan: dict | None = None


def serve(decide, local, adapt, config, prompt, timeout=30):
    """local/adapt each return (scores, previously determined threshold)."""
    start = perf_counter()
    selected = local()
    receipt = Receipt()
    if decide():
        cfg = config()
        receipt.requested_model = cfg["CUE_MODEL"]
        url = urlsplit(cfg["OPENAI_BASE_URL"])
        conn_type = {"https": HTTPSConnection, "http": HTTPConnection}[url.scheme]
        conn = conn_type(url.hostname, url.port, timeout=timeout)
        body = dict(model=cfg["CUE_MODEL"], max_tokens=4096, reasoning_effort="low",
                    messages=[dict(role="user",content=prompt)],temperature=.7)
        begin = perf_counter()
        receipt.tokens = None
        try:
            conn.connect()
            receipt.requests = 1
            conn.request("POST",url.path.rstrip("/")+"/chat/completions",json.dumps(body),
                         {"Authorization":"Bearer "+cfg["OPENAI_API_KEY"],"Content-Type":"application/json"})
            response = conn.getresponse()
            raw = response.read()
            receipt.http_ms = (perf_counter()-begin)*1000
            if response.status != 200:
                receipt.status = f"http_{response.status}_local"
            else:
                data = json.loads(raw)
                receipt.tokens = data["usage"]["total_tokens"]
                if type(receipt.tokens) is not int or receipt.tokens < 1:
                    receipt.tokens = None
                    raise ValueError("invalid billed usage")
                receipt.response_model = data.get("model")
                receipt.response_id = data["id"]
                choice = data["choices"][0]
                if choice["finish_reason"] != "stop":
                    raise ValueError("incomplete plan")
                receipt.plan = json.loads(choice["message"]["content"].strip().removeprefix("```json").removesuffix("```"))
                selected,accepted = adapt(receipt.plan,selected)
                receipt.status = "adapted" if accepted else "validation_local"
        except (socket.timeout, TimeoutError):
            receipt.status = "timeout_local"
        except (OSError,HTTPException):
            receipt.status = "transport_local"
        except (KeyError,IndexError,TypeError,ValueError):
            receipt.status = "invalid_response_local"
        finally:
            if not receipt.http_ms:
                receipt.http_ms = (perf_counter()-begin)*1000
            conn.close()
    receipt.elapsed_ms = (perf_counter()-start)*1000
    return selected, asdict(receipt)


def threshold(y, score):
    negatives=np.asarray(score)[np.asarray(y)==0]
    if not len(negatives):
        raise ValueError("no historical negatives")
    return float(np.quantile(negatives,.99,method="higher"))


def outcomes(labels,scores,alerts):
    y=np.asarray(labels,dtype=bool)
    alerts=np.asarray(alerts,dtype=bool)
    tp=int((alerts & y).sum())
    fp=int((alerts & ~y).sum())
    return dict(ap=average_precision_score(y,scores) if y.any() else None,
                tp=tp,fp=fp,recall=tp/y.sum() if y.any() else None,
                fpr=fp/(~y).sum() if (~y).any() else None)
