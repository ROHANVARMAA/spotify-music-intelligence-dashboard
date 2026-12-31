"""Music Intelligence Lab: transparent music data science and ML."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from train_model import load_dataset, fit_models, predict_listens, FEATURES
from intelligence import recommend, assistant

st.set_page_config(page_title='Music Intelligence Lab',page_icon='🎧',layout='wide')
st.markdown("""<style>
.block-container{max-width:1440px;padding-top:2.4rem;padding-bottom:3rem}
[data-testid="stMetric"]{background:#1b2330;border:1px solid #334154;border-radius:14px;padding:16px}
[data-testid="stMetricValue"]{color:#62e6c1}
[data-testid="stSidebar"]{border-right:1px solid #334154}
h1,h2,h3{letter-spacing:-.035em}
</style>""",unsafe_allow_html=True)
COLORS=['#62e6c1','#9c8bff','#efb87b','#76b5ed','#ef91ae','#91a9cc','#b2db78','#f7d66b']
def style(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=10,r=10,t=25,b=10),font=dict(color='#e7edf6'),legend_title=None)
    return fig
def chart(fig): st.plotly_chart(style(fig),use_container_width=True)
@st.cache_data
def catalog(): return load_dataset()
@st.cache_resource
def model_results(): return fit_models(catalog())
df=catalog()
track_labels=dict(zip(df.track_id,df.track_name+' — '+df.artists))
with st.sidebar:
    st.markdown('### MUSIC / LAB')
    st.caption('Independent music analytics')
    page=st.radio('Navigate',['Overview','Explore catalog','Model lab','Find similar tracks','Ask the data','Data & methodology'],label_visibility='collapsed')
    st.divider()
    genres=st.multiselect('Genre filter',sorted(df.track_genre.unique()),default=[])
    st.caption('Filters apply to exploration and analytics, not model training.')
    st.divider()
    st.caption('Free Music Archive • CC BY 4.0 metadata · historical snapshot')
view=df[df.track_genre.isin(genres)] if genres else df
st.caption('MUSIC INTELLIGENCE LAB   /   '+page.upper())
st.title(page if page!='Overview' else 'Discover the patterns behind music.')
st.caption('Independent research dashboard • FMA metadata and independently extracted audio descriptors • not affiliated with Spotify')
if page=='Overview':
    st.write('Explore the catalog, understand observed listening patterns and compare machine learning models.')
    cols=st.columns(4)
    for col,label,value in zip(cols,['Tracks','Artists','Genres','Median listens'],[f'{len(view):,}',f'{view.artist_id.nunique():,}',str(view.track_genre.nunique()),f'{view.listens.median():,.0f}']):
        col.metric(label,value)
    left,right=st.columns([1.1,1])
    with left:
        st.subheader('Listening distribution')
        chart(px.histogram(view.assign(log_listens=np.log1p(view.listens)),x='log_listens',nbins=35,color_discrete_sequence=[COLORS[0]],labels={'log_listens':'log(1 + historical listens)'}))
    with right:
        st.subheader('Genre composition')
        g=view.groupby('track_genre').size().reset_index(name='tracks').sort_values('tracks')
        chart(px.bar(g,y='track_genre',x='tracks',orientation='h',color='track_genre',color_discrete_sequence=COLORS,labels={'track_genre':'Genre'}).update_layout(showlegend=False))
    st.subheader('Median listens by genre')
    g=view.groupby('track_genre').listens.agg(['median','count']).reset_index().sort_values('median',ascending=False)
    chart(px.bar(g,x='track_genre',y='median',hover_data=['count'],color='track_genre',color_discrete_sequence=COLORS,labels={'track_genre':'Genre','median':'Median listens'}).update_layout(showlegend=False))
elif page=='Explore catalog':
    search=st.text_input('Search track or artist',placeholder='Search the catalog')
    filtered=view[view.track_name.str.contains(search,case=False,regex=False)|view.artists.str.contains(search,case=False,regex=False)] if search else view
    sort=st.selectbox('Sort by',['listens','track_name','duration_seconds'])
    st.dataframe(filtered.sort_values(sort,ascending=sort=='track_name')[['track_name','artists','track_genre','duration_seconds','listens']],use_container_width=True,hide_index=True)
    st.download_button('Export filtered rows',filtered.to_csv(index=False),file_name='music-lab-selection.csv',mime='text/csv')
    if not filtered.empty:
        st.subheader('Audio features and listening')
        feature=st.selectbox('Audio descriptor',FEATURES,index=1)
        sample=filtered.sample(min(len(filtered),2500),random_state=42).assign(log_listens=lambda x:np.log1p(x.listens))
        chart(px.scatter(sample,x=feature,y='log_listens',color='track_genre',hover_name='track_name',color_discrete_sequence=COLORS,opacity=.60))
        st.subheader('Feature correlations')
        corr=filtered[FEATURES].assign(log_listens=np.log1p(filtered.listens)).corr()
        chart(px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale='RdBu_r',aspect='auto'))
elif page=='Model lab':
    st.write('Compare three trained regression models against a median baseline. Artists are disjoint across training, validation and testing.')
    with st.spinner('Training and evaluating models…'): result=model_results()
    st.subheader('Validation leaderboard')
    st.dataframe(result['validation'].style.format({'MAE (log)':'{:.3f}','RMSE (log)':'{:.3f}','R² (log)':'{:.3f}'}),hide_index=True,use_container_width=True)
    st.caption('Selection uses validation MAE only. The selected model is refit on train + validation, then evaluated on the untouched test artists.')
    st.subheader('Held-out test · '+result['winner'])
    cols=st.columns(3)
    for col,(name,value) in zip(cols,result['test'].items()): col.metric(name,f'{value:.3f}')
    st.caption('Split sizes (train / validation / test): '+' / '.join(map(str,result['split_sizes'])))
    st.caption('All metrics use log(1 + listens). These are historical associations, not forecasts or Spotify popularity scores.')
    fig=px.scatter(x=result['test_actual'],y=result['test_predictions'],labels={'x':'Observed log listens','y':'Predicted log listens'},color_discrete_sequence=[COLORS[0]],opacity=.45)
    xmax=max(result['test_actual'].max(),result['test_predictions'].max()); fig.add_trace(go.Scatter(x=[0,xmax],y=[0,xmax],mode='lines',name='Perfect fit',line=dict(color='#9c8bff',dash='dash')))
    chart(fig)
    st.subheader('Estimate historical listening count')
    sel=st.selectbox('Choose a real track as feature input',view.track_id.tolist(),format_func=track_labels.__getitem__)
    row=df[df.track_id==sel]
    st.metric('Estimated listens (back-transformed)',f'{predict_listens(result["model"],row):,.0f}')
    st.caption('This is a model estimate of a historical count, not a future listening forecast. Selected catalog rows may be training examples.')
elif page=='Find similar tracks':
    st.write('Find neighbors using standardized independent audio descriptors and track duration.')
    sel=st.selectbox('Reference track',view.track_id.tolist(),format_func=track_labels.__getitem__)
    same=st.checkbox('Restrict to the same genre',value=False)
    k=st.slider('Recommendations',3,20,8)
    neighbors=recommend(df,sel,k,same)
    st.dataframe(neighbors[['track_name','artists','track_genre','listens','distance']],hide_index=True,use_container_width=True)
    st.caption('Smaller Euclidean distance means greater similarity; not a personalized or streaming recommendation.')
elif page=='Ask the data':
    st.write('Ask a natural-language question. A local TF-IDF retrieval model matches supported questions, then computes the answer directly from the selected data.')
    q=st.text_input('Ask a catalog question',placeholder='Which genre is most popular?')
    st.caption('Try: top tracks • top artists • dataset summary • audio feature correlation • median track length • prediction error')
    if q:
        answer,table=assistant(q,view,model_results() if any(term in q.lower() for term in ('model','prediction','r squared','accuracy','performance')) else None)
        st.info(answer)
        if table is not None: st.dataframe(table,hide_index=True,use_container_width=True)
    st.caption('This is an offline retrieval-based NLP assistant, not a generative LLM. It does not invent facts or call paid APIs.')
else:
    st.subheader('Dataset & provenance')
    st.markdown('The bundled table is derived from **FMA-small**, an open research collection. Source: [Defferrard et al., FMA](https://github.com/mdeff/fma), metadata under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No audio, lyrics, Spotify API data, or Echo Nest features are included. Track counts refer to this historical subset, not Spotify.')
    st.write('The original repository was preserved on archive/v1-original. The upgrade uses FMA because Spotify’s developer terms restrict ML training on Spotify content.')
    st.markdown('**Optional Spotify CSV explorer (descriptive only)**')
    st.caption('Upload a local CSV you have permission to analyze. This file is not sent to the learning models, recommender or assistant.')
    upload=st.file_uploader('Spotify metadata CSV',type='csv')
    if upload:
        try:
            supplied=pd.read_csv(upload)
            needed={'track_name','artists','track_genre','popularity'}
            if not needed.issubset(supplied): st.error('CSV must have track_name, artists, track_genre and popularity.')
            else:
                supplied['popularity']=pd.to_numeric(supplied.popularity,errors='coerce')
                st.metric('Uploaded tracks',f'{len(supplied):,}')
                st.dataframe(supplied[['track_name','artists','track_genre','popularity']].head(100),hide_index=True)
                chart(px.bar(supplied.groupby('track_genre').popularity.median().nlargest(20).reset_index(),x='track_genre',y='popularity',color_discrete_sequence=[COLORS[0]]))
        except Exception as e: st.error(f'Could not read CSV: {e}')
    st.subheader('Limitations')
    st.write('Historical listens depend on exposure, release age, platform curation and many factors absent from audio features. The model does not estimate causal effects, future demand or a Spotify popularity score.')
