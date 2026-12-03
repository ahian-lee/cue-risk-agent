"""Three-action read-only investigator. Target trades are outside the tool state."""
from dataclasses import dataclass, field
import json
from time import perf_counter

import numpy as np
from .online import outcomes, threshold

RECIPES=("compact","rich","regularized","forest")
SYSTEM = """You are a risk-model investigator. Diagnose the supplied closed-window summary, then return ONE JSON object per turn, no prose. Investigate in at most 3 actions:
1. {"action":"read","view":"errors"} for high-score false positives and missed fraud, or {"action":"read","view":"history"} for feature drift and comparative historical statistics.
2. {"action":"verify","recipe":"rich"} to test one alternative on a separate historical sandbox; permitted recipes compact, rich, regularized, forest. Never verify the incumbent.
3. {"action":"adopt"} only when the sandbox reports supported positive net gain, nonnegative AP change and acceptable false alerts. Otherwise {"action":"rollback"}. You can rollback early on any step. No other tools, fields or data access. The business utility is AP + (TP - 4*FP)/N."""


def unique_fields(pairs):
    result=dict(pairs)
    if len(result)!=len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),5) if np.isfinite(obj) else None
    return obj


def compact(y, score, cut):
    r=outcomes(y,score,score>cut)
    return dict(ap=r["ap"],tp=r["tp"],fp=r["fp"],utility=None if r["ap"] is None else
                float(r["ap"]+(r["tp"]-4*r["fp"])/len(y)))


@dataclass
class Evidence:
    domain: str
    inc: str
    profile: dict
    evidence: dict
    ey: np.ndarray
    es: dict
    vy: np.ndarray
    vs: dict
    spans: tuple  # last fit/calibration, read start/end, sandbox start/end, next target timestamp
    def __post_init__(self):
        f,a,b,c,d,target=self.spans
        if not f<a<=b<c<=d<target:
            raise ValueError("non-causal evidence boundaries")

    def verify(self, recipe):
        if recipe not in RECIPES or recipe==self.inc:
            raise ValueError("invalid candidate")
        if not len(self.vy) or len(np.unique(self.ey))<2 or len(np.unique(self.vy))<2:
            return dict(supported=False,safe=False,reason="insufficient labeled classes")
        before,after=[compact(self.vy,self.vs[k],threshold(self.ey,self.es[k])) for k in (self.inc,recipe)]
        gain=after["utility"]-before["utility"]
        fp_rise=(after["fp"]-before["fp"])/sum(self.vy==0)
        safe=bool(gain>0 and after["ap"]>=before["ap"] and fp_rise<=.002)
        out=dict(supported=True,incumbent=before,candidate=after,net_gain=gain,delta_fpr=fp_rise)
        if self.profile.get("version")=="stable":
            mid=len(self.vy)//2
            if len(np.unique(self.vy[mid:]))==2:
                last=[compact(self.vy[mid:],self.vs[k][mid:],threshold(self.ey,self.es[k]))
                      for k in (self.inc,recipe)]
                out["recent_net_gain"]=last[1]["utility"]-last[0]["utility"]
                safe=safe and out["recent_net_gain"]>=0
        return rounded(dict(out,safe=bool(safe)))


@dataclass
class Session:
    env: Evidence
    trace: list = field(default_factory=list)
    selected: str | None = None
    proposed: str | None = None
    safe: bool = False

    def dialogue(self):
        instructions=SYSTEM
        if self.env.profile.get("version")=="stable":
            instructions+=" Stop early when prior label support is insufficient. After reading, prioritize alternatives with corroborated recent and pooled gains. An empty shortlist supports stopping."
        msgs=[dict(role="system",content=instructions),dict(role="user",content=json.dumps(self.env.profile))]
        for row in self.trace:
            msgs.extend([dict(role="assistant",content=row["raw"]),
                         dict(role="user",content=json.dumps(row["observation"]))])
        return msgs

    def step(self,raw):
        if self.selected is not None or len(self.trace)>=3:
            raise RuntimeError("investigation has ended")
        begin=perf_counter()
        fmt=legal=False
        error=None
        try:
            obj=json.loads(raw,object_pairs_hook=unique_fields)
            fmt=isinstance(obj,dict)
            if not fmt:
                raise ValueError("expected an object")
            step=len(self.trace)
            if obj=={"action":"rollback"}:
                self.selected=self.env.inc
                answer={"result":"rollback"}
            elif step==0 and set(obj)=={"action","view"} and obj["action"]=="read" and obj["view"] in ("errors","history"):
                answer=self.env.evidence[obj["view"]]
            elif step==1 and set(obj)=={"action","recipe"} and obj["action"]=="verify":
                answer=self.env.verify(obj["recipe"])
                self.proposed=obj["recipe"]
                self.safe=answer["safe"]
            elif step==2 and obj=={"action":"adopt"}:
                self.selected=self.proposed if self.safe else self.env.inc
                answer={"result":"adopt" if self.safe else "guard_rollback"}
            else:
                raise ValueError("invalid tool, phase or fields")
            legal=True
        except (ValueError,TypeError) as exc:
            self.selected=self.env.inc
            error=str(exc)
            answer={"result":"invalid_rollback","error":error}
        self.trace.append(dict(raw=raw,observation=answer,format_ok=fmt,legal=legal,
                               tool_ms=(perf_counter()-begin)*1000))
        return answer


def demonstrate(env):
    session=Session(env)
    def emit(obj):
        return session.step(json.dumps(obj,separators=(",",":")))
    if env.profile.get("prior_support")=="insufficient":
        emit(dict(action="rollback"))
        return session
    view="errors" if env.profile["previous_false_alerts"] else "history"
    obs=emit(dict(action="read",view=view))
    if "shortlist" in obs:
        if obs["shortlist"]:
            best=obs["shortlist"][0]
            trial=emit(dict(action="verify",recipe=best))
            emit(dict(action="adopt" if trial["safe"] else "rollback"))
        else:
            emit(dict(action="rollback"))
        return session
    valid=[k for k in RECIPES if k!=env.inc and obs["recipes"][k]["utility"] is not None]
    incumbent_score=obs["recipes"][env.inc]["utility"]
    weak=valid and incumbent_score is not None and max(obs["recipes"][k]["utility"] for k in valid)<=incumbent_score
    if not valid or weak and env.profile["peak_drift"]<1.:
        emit(dict(action="rollback"))
    else:
        best=max(valid,key=lambda k:obs["recipes"][k]["utility"])
        trial=emit(dict(action="verify",recipe=best))
        emit(dict(action="adopt" if trial["safe"] else "rollback"))
    if not all(t["legal"] for t in session.trace) or session.selected is None:
        raise ValueError("invalid demonstration")
    return session
