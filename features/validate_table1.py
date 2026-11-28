"""Check that the released Run-1 feature files reproduce Table 1 ('All' column):
keep approx_dup_count==1, drop base-reproduced memorized rows, rebalance to 1:3, 5-fold CV GradientBoosting on the 6 features."""
import numpy as np, pandas as pd, glob, os, sys
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from multiprocessing import Pool
F=["zlib_entropy","base_ppl","base_loss_variance","gradient_norm","one_step_abs_change","one_step_rel_change"]
def run(f):
    d=pd.read_parquet(f); d=d[(d.approx_dup_count==1)&~((d.label==1)&d.base_reproduced)]
    pos=d[d.label==1]; neg=d[d.label==0]; neg=neg.sample(n=min(len(neg),3*len(pos)),random_state=42); d=pd.concat([pos,neg])
    X=d[F].replace([np.inf,-np.inf],np.nan).fillna(0).values; y=d.label.values
    p=cross_val_predict(make_pipeline(StandardScaler(),GradientBoostingClassifier(n_estimators=200,max_depth=5,learning_rate=0.1,subsample=0.8,random_state=42)),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),method="predict_proba")[:,1]
    return os.path.basename(f)[:-8], len(pos), roc_auc_score(y,p)
if __name__=="__main__":
    fs=sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),"*.parquet")))
    with Pool(6) as pool:
        for name,n,auc in pool.map(run,fs): print(f"{name:28} n_mem {n:6}  AUC(All) {auc:.3f}")
