"""Classification metrics on an explicitly specified valid domain."""
import numpy as np

def classification_scores(reference,prediction,body_class,valid):
    ref=np.asarray(reference);pred=np.asarray(prediction);mask=np.asarray(valid,dtype=bool)
    if ref.shape!=pred.shape or ref.shape!=mask.shape or not mask.any(): raise ValueError("shapes or evaluation domain invalid")
    ref=ref[mask];pred=pred[mask]; k=int(body_class)
    if np.any((ref<1)|(ref>k)|(pred<1)|(pred>k)):raise ValueError("classes outside evaluation range")
    weighted=0.0
    for c in range(1,k+1):
        a=ref==c;b=pred==c;union=np.count_nonzero(a|b)
        if union: weighted+=float(np.count_nonzero(a))/len(ref)*float(np.count_nonzero(a&b))/union
    a=ref==k;b=pred==k;u=np.count_nonzero(a|b)
    return {"accuracy":float(np.mean(ref==pred)),"fwiou":weighted,"body_iou":float(np.count_nonzero(a&b)/u) if u else float("nan")}
