"""Public dependency subset: function bodies copied from the project helper.
Only functions needed by the included replacement study are distributed.
The historical study still requires separate authorized data and provenance.
"""
import hashlib
import json
import numpy as np

def require(ok,message):
    if not ok:raise ValueError(message)


def hash_state(model):
    import torch
    h=hashlib.sha256()
    for name,x in sorted(model.state_dict().items()):
        v=x.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(json.dumps(list(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def binary_metrics(labels,probabilities):
    from sklearn.metrics import (accuracy_score,average_precision_score,balanced_accuracy_score,
        confusion_matrix,precision_recall_curve,roc_auc_score,auc)
    y=np.asarray(labels);p=np.asarray(probabilities)
    require(y.ndim==p.ndim==1 and len(y)==len(p)>0 and set(y.tolist())=={0,1}
            and np.isfinite(p).all() and bool(((p>=0)&(p<=1)).all()),'Finite aligned binary probabilities required')
    pred=p>=.5;precision,recall,_=precision_recall_curve(y,p)
    return {'accuracy':float(accuracy_score(y,pred)),
        'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'roc_auc':float(roc_auc_score(y,p)), 'average_precision':float(average_precision_score(y,p)),
        'pr_auc':float(auc(recall,precision)), 'confusion':confusion_matrix(y,pred,labels=[0,1]).tolist()}


def balanced_orders(modes,rounds,seed=20261204):
    """Every arm occurs once per round; private ordering ignores predictions."""
    require(rounds>0 and len(set(modes))==len(modes)>0,'Unique modes and positive rounds required')
    rng=np.random.default_rng(seed)
    return [list(rng.permutation(list(modes))) for _ in range(rounds)]


def summarize_times(records):
    require(bool(records),'No timing records')
    result={'trials':len(records)}
    for key in ('wall_ms','cuda_ms','peak_allocated_MiB','incremental_peak_allocated_MiB'):
        a=np.asarray([r[key] for r in records],dtype=np.float64)
        require(np.isfinite(a).all() and bool((a>=0).all()),'Invalid resource sample')
        result[key+'_median']=float(np.median(a))
        result[key+'_q25']=float(np.quantile(a,.25));result[key+'_q75']=float(np.quantile(a,.75))
    return result

