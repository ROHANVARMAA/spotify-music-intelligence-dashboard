"""Independent evaluation of content retrieval and regression diagnostics."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from train_model import FEATURES, split_data


def benchmark_retrieval(df, k=10, seed=42):
    """Genre agreement on unseen artists, not user preference or relevance."""
    train, val, test = split_data(df)
    reference = df.iloc[np.r_[train, val]]
    queries = df.iloc[test]
    if not 1 <= k <= len(reference):
        raise ValueError('k must be between 1 and the reference catalog size')
    scaler = StandardScaler().fit(reference[FEATURES])
    X = scaler.transform(reference[FEATURES])
    Q = scaler.transform(queries[FEATURES])
    labels = reference.track_genre.to_numpy()
    truth = queries.track_genre.to_numpy()
    results = []
    for label, metric in [('Euclidean neighbors', 'euclidean'), ('Cosine neighbors', 'cosine')]:
        idx = NearestNeighbors(n_neighbors=k, metric=metric, n_jobs=2).fit(X).kneighbors(Q, return_distance=False)
        hits = labels[idx] == truth[:, None]
        results.append({'Method': label, 'Genre match @K': float(hits.mean()), 'Hit rate @K': float(hits.any(axis=1).mean())})
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(len(reference), k, replace=False) for _ in range(len(queries))])
    hits = labels[idx] == truth[:, None]
    results.append({'Method': 'Random baseline', 'Genre match @K': float(hits.mean()), 'Hit rate @K': float(hits.any(axis=1).mean())})
    return {'metrics': pd.DataFrame(results), 'queries':len(queries), 'reference':len(reference), 'k':k}


def regression_diagnostics(df, result):
    """Describe untouched test errors, using group bootstrap for MAE uncertainty."""
    _, _, test = split_data(df)
    actual, predicted = result['test_actual'], result['test_predictions']
    table = pd.DataFrame({'Genre':df.iloc[test].track_genre.to_numpy(),
                          'Artist':df.iloc[test].artist_id.to_numpy(),
                          'Absolute error':np.abs(actual-predicted),
                          'Residual':actual-predicted})
    by_genre = table.groupby('Genre',as_index=False).agg(Tracks=('Absolute error','size'), MAE=('Absolute error','mean'), Bias=('Residual','mean'))
    by_genre = by_genre.sort_values('MAE',ascending=False)
    groups = table.groupby('Artist')['Absolute error'].agg(['sum','size']).to_numpy()
    rng = np.random.default_rng(42)
    indices = rng.integers(0,len(groups),size=(500,len(groups)))
    samples=groups[indices].sum(axis=1)
    interval = np.quantile(samples[:,0]/samples[:,1],[.025,.975])
    return {'by_genre':by_genre,'mae_interval':interval,'residuals':table.Residual.to_numpy(),'artists':len(groups)}

if __name__=='__main__':
    from train_model import load_dataset, fit_models
    df=load_dataset()
    model=fit_models(df)
    print('Held-out baseline:',model['test_baseline'])
    print('Baseline improvement:', model['test_improvement'])
    diag=regression_diagnostics(df,model)
    print('MAE uncertainty interval:',diag['mae_interval'])
    print(diag['by_genre'].to_string(index=False))
    rec=benchmark_retrieval(df)
    print(f"Retrieval: {rec['queries']} queries, {rec['reference']} reference tracks, K={rec['k']}")
    print(rec['metrics'].to_string(index=False))
