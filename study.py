# %% [markdown]
# # Predicting Academic Failure Risk in Secondary Education
# **Student:** Aysel Yusifova | **Group:** [enter group number]
#
# UCI Student Performance (Cortez, 2008), Portuguese-language course. https://doi.org/10.24432/C5TG7T (CC BY 4.0).
# Run all cells in order in Python 3.11+ with numpy, pandas, scikit-learn and matplotlib. The included data file is used; if absent, it is downloaded from UCI. Outputs are saved in `results/`.
#
# Research question: can non-grade and non-attendance predictors identify students whose final grade is below 10/20? The positive class indicates potential need for supportive review, not a high-stakes decision. Average precision (AP) is the primary measure; F2 prioritizes recall in threshold choice.
# %%
from pathlib import Path
import io, json, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     cross_val_predict, cross_val_score, learning_curve)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
                             fbeta_score, f1_score, accuracy_score, confusion_matrix, precision_recall_curve)
from sklearn.inspection import permutation_importance

SEED = 42
OUT = Path('results'); OUT.mkdir(exist_ok=True)
DATA = Path('data/student-por.csv')
if not DATA.exists():
    DATA.parent.mkdir(exist_ok=True)
    url = 'https://archive.ics.uci.edu/static/public/320/student+performance.zip'
    with urllib.request.urlopen(url) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    with zipfile.ZipFile(io.BytesIO(outer.read('student.zip'))) as inner:
        DATA.write_bytes(inner.read('student-por.csv'))
df = pd.read_csv(DATA, sep=';')
print('Raw shape:', df.shape, '| scikit-learn:', sklearn_version)
# Define target; exclude same-year grades and uncertain-timing absences.
# Exclude selected intrusive personal variables as a design decision.
excluded = ['G1','G2','G3','absences','sex','health','Dalc','Walc','romantic']
X = df.drop(columns=excluded)
y = (df['G3'] < 10).astype(int)
# An untouched test set, then a validation set distinct from the training CV folds.
X_dev, X_test, y_dev, y_test = train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
X_train,X_val,y_train,y_val = train_test_split(X_dev,y_dev,test_size=.25,stratify=y_dev,random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
num = X_train.select_dtypes(include='number').columns.tolist()
cat = X_train.select_dtypes(exclude='number').columns.tolist()
print('Train/validation/test sizes:', len(X_train),len(X_val),len(X_test))
print('Predictors:',len(num),'numeric +',len(cat),'categorical')
# %% [markdown]
# ## 1. Exploratory analysis (training partition only)
# No test data are examined here. Numeric features are mostly bounded ordinal questionnaire responses. Keep unusual but valid values; use median/mode imputation as a safeguard, no data-driven deletion, one-hot encoding for nominal categories, and scaling for distance/linear models.
# %%
eda = dict(raw_rows=len(df), raw_cols=df.shape[1], train=len(X_train), validation=len(X_val),
           test=len(X_test), train_positive=int(y_train.sum()), validation_positive=int(y_val.sum()),
           numeric=len(num), categorical=len(cat), missing=int(X_train.isna().sum().sum()),
           duplicates=int(pd.concat([X_train,y_train.rename('target')],axis=1).duplicated().sum()))
summary=X_train[num].describe().T
summary.to_csv(OUT/'numeric_summary.csv')
print('Training EDA:',eda); print(summary.round(2).to_string())
rates = pd.DataFrame({'prior_failures':X_train['failures'],'risk':y_train}).groupby('prior_failures').risk.agg(['mean','size'])
rates.to_csv(OUT/'prior_failure_rates.csv')
print('Risk rate by prior failures:\n',rates)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':150})
def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white')
    plt.show()
    plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9,3.1))
counts=y_train.value_counts().reindex([0,1])
ax[0].bar(['No risk','At risk'],counts,color=['#38566f','#d97745'])
for i,v in enumerate(counts): ax[0].text(i,v+5,str(v),ha='center')
ax[0].set_ylim(0,max(counts)*1.15); ax[0].set_ylabel('Training records'); ax[0].set_title('A. Class imbalance')
ax[1].bar(rates.index.astype(str),rates['mean']*100,color='#3a7d80')
for i,(p,n) in enumerate(zip(rates['mean'],rates['size'])): ax[1].text(i,p*100+2,f'n={n}',ha='center',fontsize=8)
ax[1].set_ylim(0,100); ax[1].set_xlabel('Prior failures'); ax[1].set_ylabel('At-risk rate (%)'); ax[1].set_title('B. Prior failures and risk')
save(fig,'eda')
# %% [markdown]
# ## 2. Baseline and four model families
# Every model uses the same split, CV folds, AP objective and six grid candidates (except the fixed dummy). Logistic regression assumes an additive log-odds relationship; KNN assumes nearby cases have similar labels; trees learn interactions but can overfit; forests average trees but may be costly and less transparent.
# %%
def preprocess(scale=True):
    steps=[('impute',SimpleImputer(strategy='median'))]
    if scale: steps.append(('scale', StandardScaler()))
    return ColumnTransformer([('num',Pipeline(steps),num),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                         ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
def make_pipe(est,scale=True):
    return Pipeline([('prep',preprocess(scale)),('model',est)])
def scores(y_true,probs,t=.5):
    pred=(probs>=t).astype(int)
    return dict(AP=float(average_precision_score(y_true,probs)),AUC=float(roc_auc_score(y_true,probs)),
                Precision=float(precision_score(y_true,pred,zero_division=0)),Recall=float(recall_score(y_true,pred,zero_division=0)),
                F1=float(f1_score(y_true,pred,zero_division=0)),F2=float(fbeta_score(y_true,pred,beta=2,zero_division=0)),
                Accuracy=float(accuracy_score(y_true,pred)))
specs={
 'Logistic regression':(make_pipe(LogisticRegression(max_iter=2000,random_state=SEED)),{'model__C':[.01,.1,.3,1,3,10]}),
 'KNN':(make_pipe(KNeighborsClassifier()),{'model__n_neighbors':[5,11,21],'model__weights':['uniform','distance']}),
 'Decision tree':(make_pipe(DecisionTreeClassifier(random_state=SEED),False),{'model__max_depth':[2,4,7],'model__min_samples_leaf':[5,15]}),
 'Random forest':(make_pipe(RandomForestClassifier(n_estimators=150,random_state=SEED,n_jobs=1),False),{'model__max_depth':[3,6,None],'model__min_samples_leaf':[2,8]})
}
baseline=make_pipe(DummyClassifier(strategy='prior'),False)
baseline_cv=cross_val_score(baseline,X_train,y_train,cv=cv,scoring='average_precision')
baseline.fit(X_train,y_train)
rows=[{'Model':'Dummy prior','CV mean':baseline_cv.mean(),'CV SD':baseline_cv.std(),
       **scores(y_val,baseline.predict_proba(X_val)[:,1]),'Fit seconds':0.0,'Parameters':'fixed prior'}]
fitted={}
for name,(pipe,grid) in specs.items():
    search=GridSearchCV(pipe,grid,cv=cv,scoring='average_precision',n_jobs=1,refit=True,return_train_score=True)
    search.fit(X_train,y_train)
    ix=search.best_index_
    fitted[name]=search.best_estimator_
    rows.append({'Model':name,'CV mean':search.best_score_,'CV SD':search.cv_results_['std_test_score'][ix],
                 **scores(y_val,search.predict_proba(X_val)[:,1]),'Fit seconds':search.cv_results_['mean_fit_time'][ix],
                 'Parameters':str(search.best_params_)})
comparison=pd.DataFrame(rows)
comparison.to_csv(OUT/'model_comparison.csv',index=False)
print(comparison.round(3).to_string(index=False))
fig,ax=plt.subplots(figsize=(8.5,3.3))
xx=np.arange(len(comparison))
ax.bar(xx-.18,comparison['CV mean'],.36,yerr=comparison['CV SD'],capsize=3,label='5-fold CV mean ± SD',color='#38566f')
ax.bar(xx+.18,comparison.AP,.36,label='Validation AP',color='#3a7d80')
ax.axhline(comparison.AP.iloc[0],color='#d97745',linestyle='--',linewidth=1)
ax.set_xticks(xx,['Dummy','Logistic','KNN','Tree','Forest']); ax.set_ylabel('Average precision'); ax.set_ylim(0,1)
ax.legend(loc='upper left',frameon=False,fontsize=9); ax.set_title('Model comparison (higher is better)')
save(fig,'comparison')
# %% [markdown]
# ## 3. Twist: imbalance study
# Compare ordinary logistic regression, balanced class weights, random oversampling, and threshold tuning. To isolate the imbalance method, all logistic variants use the same tuned C. Resampling occurs only inside fit, so CV holdouts are untouched. Thresholds use training out-of-fold probabilities, never validation or test labels. AP ranks the models; F2 determines the alert threshold (recall receives greater weight).
# %%
class OversampledLogistic(ClassifierMixin,BaseEstimator):
    def __init__(self,C=1.0,random_state=42):
        self.C=C; self.random_state=random_state
    def fit(self,X,y):
        rng=np.random.default_rng(self.random_state)
        y=np.asarray(y); X=np.asarray(X)
        classes, counts=np.unique(y,return_counts=True)
        idx=np.concatenate([rng.choice(np.where(y==c)[0],size=counts.max(),replace=True) if n<counts.max() else np.where(y==c)[0] for c,n in zip(classes,counts)])
        rng.shuffle(idx)
        self.model_=LogisticRegression(C=self.C,max_iter=2000,random_state=self.random_state).fit(X[idx],y[idx])
        self.classes_=self.model_.classes_; self.n_features_in_=X.shape[1]
        return self
    def predict_proba(self,X): return self.model_.predict_proba(X)
    def predict(self,X): return self.model_.predict(X)
C=fitted['Logistic regression'].get_params()['model__C']
weighted=make_pipe(LogisticRegression(C=C,class_weight='balanced',max_iter=2000,random_state=SEED))
oversampled=make_pipe(OversampledLogistic(C=C,random_state=SEED))
candidates={**fitted,'Logistic weighted':weighted,'Logistic oversampled':oversampled}
def best_threshold(labels,probs):
    grid=np.linspace(.05,.95,91)
    f=np.array([scores(labels,probs,t)['F2'] for t in grid])
    return float(grid[f.argmax()])
twist_rows=[]; cand_rows=[]; thresholds={}; val_probs={}; oof_probs={}
for name,model in candidates.items():
    oof=cross_val_predict(model,X_train,y_train,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    oof_probs[name]=oof
    thresholds[name]=best_threshold(y_train,oof)
    model.fit(X_train,y_train)
    p=model.predict_proba(X_val)[:,1]; val_probs[name]=p
    result=scores(y_val,p,thresholds[name])
    cand_rows.append({'Model':name,'Threshold':thresholds[name],**result})
    if name.startswith('Logistic'):
        for t,method in [(.5,'Default'),(thresholds[name],'OOF tuned')]:
            twist_rows.append({'Method':name,'Threshold strategy':method,'Threshold':t,**scores(y_val,p,t)})
twist=pd.DataFrame(twist_rows); ranking=pd.DataFrame(cand_rows).sort_values('AP',ascending=False)
twist.to_csv(OUT/'twist.csv',index=False); ranking.to_csv(OUT/'candidate_ranking.csv',index=False)
print('Imbalance strategies:\n',twist.round(3).to_string(index=False))
print('All candidates ranked by validation AP:\n',ranking.round(3).to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(9,3.5))
for name,color in zip(['Logistic regression','Logistic weighted','Logistic oversampled'],['#38566f','#d97745','#3a7d80']):
    p,r,_=precision_recall_curve(y_val,val_probs[name]); ax[0].plot(r,p,label=name.replace('Logistic ','').capitalize(),color=color,lw=2)
ax[0].axhline(y_val.mean(),ls='--',color='gray',label='No-skill'); ax[0].set(xlabel='Recall',ylabel='Precision',title='A. Validation PR curves',xlim=(0,1),ylim=(0,1.04)); ax[0].legend(fontsize=8,frameon=False)
short=['Standard','Weighted','Oversampled']; xx=np.arange(3)
a=twist[twist['Threshold strategy']=='Default']; b=twist[twist['Threshold strategy']=='OOF tuned']
ax[1].bar(xx-.18,a.F2,.36,label='Default .50',color='#38566f');ax[1].bar(xx+.18,b.F2,.36,label='OOF tuned',color='#3a7d80')
ax[1].set_xticks(xx,short,rotation=12);ax[1].set(ylabel='F2',title='B. Threshold impact',ylim=(0,1));ax[1].legend(fontsize=8,frameon=False)
save(fig,'twist')
# %% [markdown]
# ## 4. Interpretation before test
# Choose the maximum validation AP; thresholds were fixed using only training OOF predictions. Learning curve uses the original training split. Permutation importance measures validation AP loss from shuffling an original feature; negative values may reflect noise. No causal interpretation is justified.
# %%
winner=ranking.iloc[0]['Model']; chosen=candidates[winner]; threshold=thresholds[winner]
print('Locked model:',winner,'threshold:',threshold)
sizes,tr,va=learning_curve(chosen,X_train,y_train,cv=cv,scoring='average_precision',train_sizes=[.3,.5,.7,1.0],shuffle=True,random_state=SEED,n_jobs=1)
lc=pd.DataFrame({'Size':sizes,'Train mean':tr.mean(1),'Train SD':tr.std(1),'CV mean':va.mean(1),'CV SD':va.std(1)})
lc.to_csv(OUT/'learning_curve.csv',index=False);print(lc.round(3).to_string(index=False))
fig,ax=plt.subplots(figsize=(7,3.6))
for k,color in [('Train','#38566f'),('CV','#3a7d80')]:
    ax.plot(sizes,lc[k+' mean'],marker='o',color=color,label=k)
    ax.fill_between(sizes,lc[k+' mean']-lc[k+' SD'],lc[k+' mean']+lc[k+' SD'],color=color,alpha=.16)
ax.set(xlabel='Samples per fit',ylabel='Average precision',title='Learning curve: '+winner,ylim=(0,1.04));ax.legend(frameon=False)
save(fig,'learning_curve')
pi=permutation_importance(chosen,X_val,y_val,scoring='average_precision',n_repeats=20,random_state=SEED,n_jobs=1)
importance=pd.DataFrame({'Feature':X_val.columns,'Mean':pi.importances_mean,'SD':pi.importances_std}).sort_values('Mean',ascending=False)
importance.to_csv(OUT/'importance.csv',index=False);print(importance.head(10).round(3).to_string(index=False))
top=importance.head(8).iloc[::-1]
fig,ax=plt.subplots(figsize=(7,3.5));ax.barh(top.Feature,top.Mean,xerr=top.SD,color='#3a7d80',alpha=.9,capsize=3);ax.axvline(0,color='gray',lw=1)
ax.set(xlabel='Validation AP decrease (mean ± SD)',title='Permutation importance: top eight')
save(fig,'importance')
# %% [markdown]
# ## 5. One final holdout evaluation
# Only after locking the model, threshold and analyses, refit on train + validation. Score the untouched test set once. All metrics, confusion matrix and error examples use this single set of predictions. No changes are made after seeing these results.
# %%
final=clone(chosen).fit(X_dev,y_dev)
prob=final.predict_proba(X_test)[:,1]
pred=(prob>=threshold).astype(int)
final_metrics=scores(y_test,prob,threshold)
cm=confusion_matrix(y_test,pred,labels=[0,1])
print('Final holdout metrics:',json.dumps(final_metrics,indent=2)); print('Confusion matrix:\n',cm)
test_counts={'TN':int(cm[0,0]),'FP':int(cm[0,1]),'FN':int(cm[1,0]),'TP':int(cm[1,1])}
test_rows=X_test[['failures','studytime','higher','schoolsup']].copy()
test_rows['Actual']=y_test; test_rows['Predicted']=pred; test_rows['Score']=prob
test_rows['Type']=np.where((y_test==1)&(pred==0),'FN',np.where((y_test==0)&(pred==1),'FP','Correct'))
errors=test_rows[test_rows.Type!='Correct'].copy()
errors.to_csv(OUT/'errors.csv',index=False)
examples=pd.concat([errors[errors.Type=='FN'].sort_values('Score').head(3),errors[errors.Type=='FP'].sort_values('Score',ascending=False).head(3)])
examples.to_csv(OUT/'error_examples.csv',index=False);print('Example errors:\n',examples.round(3).to_string(index=False))
print('Error-group summaries:\n',test_rows.groupby('Type')[['failures','studytime','Score']].mean().round(3))
test_rows.groupby('Type')[['failures','studytime','Score']].mean().to_csv(OUT/'error_summary.csv')
fig,ax=plt.subplots(figsize=(4.3,3.1)); ax.imshow(cm,cmap='Blues')
for i in range(2):
    for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=22,color='white' if cm[i,j]>cm.max()/2 else '#17354c')
ax.set_xticks([0,1],['No risk','At risk']);ax.set_yticks([0,1],['No risk','At risk']);ax.set(xlabel='Predicted',ylabel='Actual',title='Final holdout confusion matrix')
save(fig,'confusion')
with open(OUT/'summary.json','w') as f:
    json.dump({'eda':eda,'winner':winner,'threshold':threshold,'final':final_metrics,'counts':test_counts,
               'sklearn':sklearn_version,'numpy':np.__version__,'pandas':pd.__version__},f,indent=2)
# %% [markdown]
# ## 6. Conclusion and limitations
# Compare the primary AP score against the no-skill risk prevalence; distinguish ranking from the operational threshold. Examine false-negative and false-positive cases rather than asserting a causal mechanism. These are two Portuguese schools, not a representative Azerbaijani dataset; questionnaire timing and self-report bias limit early prediction, and subgroup fairness and external validation are required before any operational pilot. Use only for human-reviewed supportive interventions.
