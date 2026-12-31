# Does removing age make the model fairer?  Run: python age_check.py
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from features import load_data
from train import build_pipeline, find_threshold, total_cost
X,y=load_data()
# judged on out-of-fold predictions over several splits, not on one small test set
for name,drop in [("with age",[]),("without age",["age"])]:
    res=[]
    for seed in range(5):
        cv=StratifiedKFold(5,shuffle=True,random_state=seed)
        Z=X.drop(columns=drop)
        m=CalibratedClassifierCV(build_pipeline(RandomForestClassifier(100,min_samples_leaf=2,max_features=.3,class_weight="balanced",random_state=seed,n_jobs=-1),Z),method="sigmoid",cv=5)
        p=cross_val_predict(m,Z,y,cv=cv,method="predict_proba")[:,1]
        t=min([i/100 for i in range(10,91)],key=lambda t: total_cost(y,(p>=t).astype(int)))
        f=p>=t; good=y==0
        res.append([roc_auc_score(y,p),total_cost(y,f.astype(int)),f[good&(X.age<30)].mean(),f[good&(X.age>=30)&(X.age<=45)].mean(),f[good&(X.age>45)].mean()])
    print(name,dict(zip(["auc","cost","fp_under30","fp_30_45","fp_over45"],np.mean(res,0).round(3))))
