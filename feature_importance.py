"""Export held-out permutation importance for the selected model."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from train_model import load_dataset, fit_models, split_data, FEATURES, CATEGORICAL
if __name__=='__main__':
    df=load_dataset(); result=fit_models(df); _,_,test=split_data(df)
    x=df.iloc[test][FEATURES+CATEGORICAL]; y=np.log1p(df.iloc[test].listens)
    scores=permutation_importance(result['model'],x,y,scoring='neg_mean_absolute_error',n_repeats=5,random_state=42,n_jobs=2)
    imp=pd.Series(scores.importances_mean,index=x.columns).sort_values()
    ax=imp.plot.barh(figsize=(9,5),color='#35b995',title='Held-out permutation importance')
    ax.set_xlabel('Increase in log MAE after shuffling'); plt.tight_layout()
    plt.savefig(Path(__file__).parent/'feature_importance.png',dpi=160)
