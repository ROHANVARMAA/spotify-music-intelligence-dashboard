"""Local, deterministic retrieval and natural-language analytics; no external APIs."""
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from train_model import FEATURES

def recommend(df, track_id, count=8, same_genre=False):
    query=df.loc[df.track_id==track_id]
    if query.empty: raise ValueError('Unknown track')
    scaler=StandardScaler().fit(df[FEATURES])
    candidates=df[df.track_id!=track_id]
    if same_genre: candidates=candidates[candidates.track_genre==query.iloc[0].track_genre]
    if candidates.empty: return candidates.assign(distance=pd.Series(dtype=float))
    nn=NearestNeighbors(n_neighbors=min(count,len(candidates))).fit(scaler.transform(candidates[FEATURES]))
    dist,idx=nn.kneighbors(scaler.transform(query[FEATURES]))
    return candidates.iloc[idx[0]].assign(distance=dist[0])

EXAMPLES={
 'genres':['top genres by median listens','which genre is most popular','compare music genres','most listened genre'],
 'artists':['top artists','who has most listens','popular musicians','artist rankings'],
 'tracks':['most played songs','top tracks','most listened track','popular songs'],
 'summary':['how many tracks','dataset summary','number of artists','catalog size','how many genres'],
 'correlations':['which feature correlates with listens','audio feature correlation','relationship between audio features and plays'],
 'duration':['average song duration','how long are songs','median track length'],
 'model':['how accurate is the model','machine learning model performance','what is r squared','prediction error'],
}
CORPUS=[(intent,q) for intent,qs in EXAMPLES.items() for q in qs]
VECTORIZER=TfidfVectorizer(ngram_range=(1,2),stop_words='english').fit([q for _,q in CORPUS])
MATRIX=VECTORIZER.transform([q for _,q in CORPUS])

def assistant(question,df,result=None):
    """Route supported questions by TF-IDF similarity; calculate answers from data."""
    question=question.strip().lower()
    if not question: return 'Enter a question about the catalog.',None
    scores=cosine_similarity(VECTORIZER.transform([question]),MATRIX)[0]
    i=int(scores.argmax())
    if scores[i]<.15: return 'I could not match that to a supported analysis. Try a question about tracks, artists, genres, duration, correlations or model performance.',None
    intent=CORPUS[i][0]
    if intent=='summary':
        return f'This selection contains {len(df):,} tracks, {df.artist_id.nunique():,} artists and {df.track_genre.nunique()} genres.',None
    if intent=='duration': return f'Median track duration is {df.duration_seconds.median()/60:.2f} minutes.',None
    if intent=='genres':
        data=df.groupby('track_genre').listens.agg(['median','count']).sort_values('median',ascending=False).head(10).reset_index()
        return f'{data.iloc[0].track_genre} has the highest median historical listens in this selection. The table also gives track counts.',data
    if intent=='artists':
        data=df.groupby('artists').listens.agg(['sum','count']).sort_values('sum',ascending=False).head(10).reset_index()
        return 'Here are the artists ranked by total historical listens in this selection, with their track counts.',data
    if intent=='tracks':
        return 'Here are the ten tracks with the most historical listens in this selection.',df.nlargest(10,'listens')[['track_name','artists','track_genre','listens']]
    if intent=='correlations':
        data=df[FEATURES].assign(log_listens=np.log1p(df.listens)).corr(numeric_only=True)['log_listens'].drop('log_listens').dropna()
        data=data.reindex(data.abs().sort_values(ascending=False).index).rename('Pearson r').reset_index(names='Feature')
        return 'These are correlations with log-transformed listens, not causal effects.',data
    if result:
        return f"The selected model is {result['winner']}; its artist-disjoint test MAE is {result['test']['MAE (log)']:.3f} on log1p listens.",None
    return 'Run the model evaluation page to view measured performance.',None


def export_catalog(df):
    """Return CSV with attribution retained alongside each selected record."""
    return df.assign(
        source='FMA-small',
        attribution='Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst, Xavier Bresson (2017)',
        source_url='https://github.com/mdeff/fma',
        license_url='https://creativecommons.org/licenses/by/4.0/',
        changes='Selected fields, joined by track ID, cleaned, rounded, filtered for export',
    ).to_csv(index=False)
