import numpy as np
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from fairlearn.metrics import demographic_parity_difference,equalized_odds_difference
import torch

def multiclass_eod(y_true,y_pred,sensitive_features):
    eod_per_class={}
    for c in np.unique(y_true):
        y_true_bin=(y_true==c).astype(int)
        y_pred_bin=(y_pred==c).astype(int)
        try: eod=equalized_odds_difference(y_true_bin,y_pred_bin,sensitive_features=sensitive_features)
        except: eod=None
        eod_per_class[str(c)] = float(eod) if eod is not None else None
    valid=[v for v in eod_per_class.values() if v is not None]
    return eod_per_class,{"mean":float(np.mean(valid)) if valid else 0.0,"max":float(np.max(valid)) if valid else 0.0,"min":float(np.min(valid)) if valid else 0.0}

def comprehensive_validation(model,loader_val,device,args):
    model.eval()
    all_preds,all_labels,all_groups,all_feats=[],[],[],[]
    val_loss=0.0
    with torch.no_grad():
        for images,labels,group_attrs in loader_val:
            images,labels=images.to(device),labels.to(device)
            logits,_,proj,feat=model(images)
            val_loss+=F.cross_entropy(logits,labels).item()
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_groups.append(group_attrs.numpy())
            all_feats.append(feat.cpu().numpy())
    y_true=np.concatenate(all_labels);y_pred=np.concatenate(all_preds)
    groups=np.concatenate(all_groups);features=np.concatenate(all_feats)
    acc=(y_true==y_pred).mean()
    val_loss/=max(1,len(loader_val))
    try:
        dpd=demographic_parity_difference(y_true,y_pred,sensitive_features=groups[:,0])
        _,eod_summary=multiclass_eod(y_true,y_pred,sensitive_features=groups[:,0])
        eod_mean=eod_summary["mean"]
        bal_acc=balanced_accuracy_score(y_true,y_pred)
        group_means=[features[groups[:,0]==g].mean(axis=0) for g in np.unique(groups[:,0]) if (groups[:,0]==g).sum()>0]
        feature_fairness=float(np.std([gm.mean() for gm in group_means])) if len(group_means)>1 else 0.0
    except Exception:
        dpd,eod_mean,bal_acc,feature_fairness=0.0,0.0,acc,0.0
    return {"accuracy":acc,"balanced_accuracy":bal_acc,"dpd":dpd,"eod_mean":eod_mean,"feature_fairness":feature_fairness,"val_loss":val_loss}
