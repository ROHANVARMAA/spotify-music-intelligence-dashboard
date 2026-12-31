"""Artist-disjoint evaluation for historical FMA listen count, on log1p scale."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR/'data/fma_small.csv.gz'
FEATURES = ['duration_seconds','spectral_centroid','spectral_bandwidth','spectral_rolloff','zero_crossing_rate','mfcc_1','mfcc_2']
TARGET = 'listens'
CATEGORICAL = ['track_genre']
REQUIRED = ['track_id','track_name','artists','artist_id',*CATEGORICAL,*FEATURES,TARGET]

def load_dataset(path=DATASET_PATH):
    df = pd.read_csv(path)
    missing = set(REQUIRED)-set(df)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df[REQUIRED].copy()
    for col in FEATURES+[TARGET]: df[col] = pd.to_numeric(df[col],errors='coerce')
    df = df.replace([np.inf,-np.inf],np.nan).dropna().drop_duplicates('track_id')
    df = df[(df[TARGET]>=0)&(df.duration_seconds>0)].reset_index(drop=True)
    if len(df)<30 or df.artist_id.nunique()<6: raise ValueError('At least 30 valid tracks and six artists required.')
    return df

def split_data(df):
    first = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
    rest,test = next(first.split(df,groups=df.artist_id))
    second = GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43)
    tr,va = next(second.split(df.iloc[rest],groups=df.iloc[rest].artist_id))
    return rest[tr],rest[va],test

def make_model(est):
    prep = ColumnTransformer([('numeric',StandardScaler(),FEATURES),
                              ('genre',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATEGORICAL)])
    return Pipeline([('features',prep),('model',est)])

def metrics(actual,pred):
    pred=np.maximum(pred,0)
    return {'MAE (log)':mean_absolute_error(actual,pred),
            'RMSE (log)':np.sqrt(mean_squared_error(actual,pred)),
            'R² (log)':r2_score(actual,pred)}

def fit_models(df):
    train,val,test=split_data(df)
    X=df[FEATURES+CATEGORICAL]; y=np.log1p(df[TARGET])
    estimators={
        'Median baseline':DummyRegressor(strategy='median'),
        'Ridge regression':Ridge(alpha=10),
        'Random forest':RandomForestRegressor(n_estimators=100,min_samples_leaf=8,random_state=42,n_jobs=2),
        'Histogram gradient boosting':HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,l2_regularization=1,random_state=42),
    }
    validation=[]; fitted={}
    for name,est in estimators.items():
        model=make_model(est).fit(X.iloc[train],y.iloc[train])
        fitted[name]=model
        validation.append({'Model':name,**metrics(y.iloc[val],model.predict(X.iloc[val]))})
    table=pd.DataFrame(validation).sort_values('MAE (log)').reset_index(drop=True)
    winner=table.iloc[0]['Model']
    model=fitted[winner]
    combined=np.concatenate([train,val])
    model.fit(X.iloc[combined],y.iloc[combined])
    test_pred=np.maximum(model.predict(X.iloc[test]),0)
    baseline = make_model(DummyRegressor(strategy='median')).fit(X.iloc[combined],y.iloc[combined])
    baseline_metrics = metrics(y.iloc[test],baseline.predict(X.iloc[test]))
    heldout = metrics(y.iloc[test],test_pred)
    improvement = 1 - heldout['MAE (log)']/baseline_metrics['MAE (log)']
    return {'model':model,'winner':winner,'validation':table,
            'test':heldout,'test_baseline':baseline_metrics,'test_improvement':improvement,'split_sizes':[len(train),len(val),len(test)],
            'test_actual':y.iloc[test].to_numpy(),'test_predictions':test_pred}

def predict_listens(model, track):
    return float(np.expm1(np.clip(model.predict(track[FEATURES+CATEGORICAL])[0],0,20)))

if __name__=='__main__':
    df=load_dataset(); result=fit_models(df)
    print(result['validation'].to_string(index=False)); print('Winner:',result['winner'])
    print('Held-out test:',result['test']); print('Split sizes:',result['split_sizes'])
