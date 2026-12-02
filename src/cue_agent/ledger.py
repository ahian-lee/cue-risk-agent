"""Strictly forward predictors for the author's Ethereum transaction annotations."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import expit,logit

# Every arm can propose any recipe. Identifiers and annotation sources are excluded.
RECIPES = [(family, derived, leaf) for family in ("boost","forest")
           for derived in (False,True) for leaf in (5,20,60)]
DEFAULT = RECIPES.index(("boost",False,20))


def design(frame, methods, derived):
    cols = ["value","gas","price","nonce","size","kind"]
    x = np.log1p(frame[cols].to_numpy(dtype=float))
    method = frame.method.fillna("0x")
    indicator = (method.to_numpy()[:,None] == methods[None,:]).astype(float)
    if derived:
        fee = frame.price * frame.gas / 1e9
        more = np.column_stack([np.log1p(frame.value / (fee + 1e-12)),
                                np.log1p(frame.gas / (1+frame["size"])),
                                frame.gas % 1000, frame["size"] % 32])
        x = np.column_stack([x,more])
    return np.column_stack([x,indicator])


def fit_bank(train, validation, target):
    if not train.block.max()<validation.block.min()<=validation.block.max()<target.block.min():
        raise ValueError("model fitting, score calibration and target must be time disjoint")
    methods=train.method.value_counts().head(64).index.to_numpy()
    predictions=[]
    for family, derived, leaf in RECIPES:
        matrices=[design(f,methods,derived) for f in (train,validation,target)]
        if family=="boost":
            model=LGBMClassifier(n_estimators=100,num_leaves=31,min_child_samples=leaf,
                                 random_state=71,n_jobs=4,verbosity=-1,deterministic=True,force_col_wise=True)
        else:
            model=ExtraTreesClassifier(n_estimators=100,min_samples_leaf=leaf,n_jobs=4,random_state=71)
        model.fit(matrices[0],train.label)
        val, test=[logit(np.clip(model.predict_proba(x)[:,1],1e-7,1-1e-7)) for x in matrices[1:]]
        calibrator=LogisticRegression().fit(val[:,None],validation.label)
        slope=max(.01,calibrator.coef_[0,0])
        predictions.append(expit(calibrator.intercept_[0]+slope*test))
    return np.stack(predictions)


def divide(frame, fractions):
    cuts=[frame.block.searchsorted(frame.block.iloc[int(len(frame)*f)]) for f in fractions]
    return [
        frame.iloc[a:b].reset_index(drop=True) for a,b in zip([0,*cuts],[*cuts,len(frame)])]
