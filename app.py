"""Music Intelligence Lab: transparent music data science and ML."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from train_model import load_dataset, fit_models, predict_listens, FEATURES
from intelligence import recommend, assistant, export_catalog
from evaluation import benchmark_retrieval, regression_diagnostics

st.set_page_config(page_title='Music Intelligence Lab',page_icon='🎧',layout='wide')
st.markdown("""<style>
.block-container{max-width:1440px;padding-top:2.2rem;padding-bottom:4rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.36rem .5rem;border-radius:8px;transition:background .15s}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#273344}
[data-testid="stMetric"]{min-height:110px}
[data-testid="stMetricLabel"]{color:#a8b7c8}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
[data-testid="stPlotlyChart"]{background:#171e29;border:1px solid #293646;border-radius:14px;padding:8px}
[data-testid="stDownloadButton"] button{border-radius:9px;background:#243a39;border-color:#36665d}
[data-testid="stCaptionContainer"]{line-height:1.5}
@media(max-width:700px){.block-container{padding-top:1.5rem}.stPlotlyChart{padding:2px}}

[data-testid="stMetric"]{background:#1b2330;border:1px solid #334154;border-radius:14px;padding:16px}
[data-testid="stMetricValue"]{color:#62e6c1}
[data-testid="stSidebar"]{border-right:1px solid #334154}
h1,h2,h3{letter-spacing:-.035em}
</style>""",unsafe_allow_html=True)
COLORS=['#62e6c1','#9c8bff','#efb87b','#76b5ed','#ef91ae','#91a9cc','#b2db78','#f7d66b']
def style(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=20,r=16,t=22,b=18),font=dict(color='#e7edf6'),legend_title=None,hoverlabel=dict(bgcolor='#253348',font_color='#e7edf6'),xaxis=dict(gridcolor='#293646'),yaxis=dict(gridcolor='#293646'))
    return fig
def chart(fig): st.plotly_chart(style(fig),use_container_width=True)
@st.cache_data
def catalog(): return load_dataset()
@st.cache_resource
def model_results(): return fit_models(catalog())
@st.cache_data
def retrieval_results(): return benchmark_retrieval(catalog())
@st.cache_data
def diagnostic_results(): return regression_diagnostics(catalog(),model_results())
df=catalog()
track_labels=dict(zip(df.track_id,df.track_name+' — '+df.artists))
with st.sidebar:
    st.markdown('### Music Intelligence Lab')
    st.caption('RESEARCH CATALOG  /  8 GENRES')
    page=st.radio('Navigate',['Overview','Explore catalog','Model lab','Find similar tracks','Ask the data','Data & methodology'],label_visibility='collapsed')
    st.divider()
    genres=st.multiselect('Genre filter',sorted(df.track_genre.unique()),default=[])
    st.caption('Filter the catalog and reference tracks. Model training and retrieval benchmarks always use the full dataset.')
    st.divider()
    st.markdown('FMA metadata · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)')
    st.caption('Defferrard, Benzi, Vandergheynst and Bresson (2017)')
view=df[df.track_genre.isin(genres)] if genres else df
st.caption('MUSIC INTELLIGENCE LAB   /   '+page.upper())
st.title(page if page!='Overview' else 'Music, measured.')
st.caption('Explore historical listening patterns in the Free Music Archive catalog. Independent research project.')
if page=='Overview':
    if genres:
        st.info('Showing '+', '.join(genres)+'. Clear the genre selection to explore the full catalog.')
    st.caption('8,000 licensed tracks · measured historical listens, not live streaming activity.')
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
    st.caption(f'{len(filtered):,} matching tracks')
    st.dataframe(filtered.sort_values(sort,ascending=sort=='track_name')[['track_name','artists','track_genre','duration_seconds','listens']],use_container_width=True,hide_index=True,column_config={'track_name':'Track','artists':'Artist','track_genre':'Genre','duration_seconds':st.column_config.NumberColumn('Duration (s)',format='%d'),'listens':st.column_config.NumberColumn('Historical listens',format='%d')})
    st.download_button('Export filtered rows (CSV)',export_catalog(filtered),file_name='fma-catalog-selection.csv',mime='text/csv')
    st.caption('The CSV includes source, attribution, license and transformation information.')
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
    diag=diagnostic_results()
    c1,c2,c3=st.columns(3)
    c1.metric('Held-out baseline MAE',f"{result['test_baseline']['MAE (log)']:.3f}")
    c2.metric('MAE reduction vs baseline',f"{result['test_improvement']:.1%}")
    c3.metric('95% bootstrap MAE interval',f"{diag['mae_interval'][0]:.3f}–{diag['mae_interval'][1]:.3f}")
    st.caption(f"Interval: 500 bootstrap resamples of {diag['artists']:,} held-out artists (clustered by artist).")

    fig=px.scatter(x=result['test_actual'],y=result['test_predictions'],labels={'x':'Observed log listens','y':'Predicted log listens'},color_discrete_sequence=[COLORS[0]],opacity=.45)
    xmax=max(result['test_actual'].max(),result['test_predictions'].max()); fig.add_trace(go.Scatter(x=[0,xmax],y=[0,xmax],mode='lines',name='Perfect fit',line=dict(color='#9c8bff',dash='dash')))
    chart(fig)
    with st.expander('Error analysis by genre',expanded=True):
        c1,c2=st.columns(2)
        with c1:
            chart(px.bar(diag['by_genre'],x='MAE',y='Genre',orientation='h',hover_data=['Tracks','Bias'],color_discrete_sequence=[COLORS[1]],labels={'MAE':'Mean absolute log error'}))
        with c2:
            chart(px.histogram(x=diag['residuals'],nbins=30,color_discrete_sequence=[COLORS[0]],labels={'x':'Actual − predicted log listens'}))
        st.caption('Error varies by genre. Residuals above zero indicate underprediction; this is descriptive, not a fairness certification.')
    st.subheader('Estimate historical listening count')
    sel=st.selectbox('Choose a real track as feature input',view.track_id.tolist(),format_func=track_labels.__getitem__)
    row=df[df.track_id==sel]
    st.metric('Estimated listens (back-transformed)',f'{predict_listens(result["model"],row):,.0f}')
    st.caption('This is a model estimate of a historical count, not a future listening forecast. Selected catalog rows may be training examples.')
elif page=='Find similar tracks':
    st.write('Search for a reference track to find neighbors by standardized audio descriptors and duration. No listening-history profile is required.')
    sel=st.selectbox('Reference track',view.track_id.tolist(),format_func=track_labels.__getitem__)
    same=st.checkbox('Restrict to the same genre',value=False)
    k=st.slider('Recommendations',3,20,8)
    neighbors=recommend(df,sel,k,same)
    st.dataframe(neighbors[['track_name','artists','track_genre','listens','distance']],hide_index=True,use_container_width=True,column_config={'track_name':'Track','artists':'Artist','track_genre':'Genre','listens':'Historical listens','distance':st.column_config.NumberColumn('Distance',format='%.3f')})
    st.caption('Smaller Euclidean distance means greater similarity. Recommendations can include different genres.')
    st.divider()
    st.subheader('How well does retrieval work?')
    with st.spinner('Evaluating audio-based retrieval…'):
        bench=retrieval_results()
    recalls=bench['metrics']
    chart(px.bar(recalls,x='Genre match @K',y='Method',orientation='h',color='Method',color_discrete_sequence=[COLORS[0],COLORS[1],'#758499'],labels={'Genre match @K':'Same-genre fraction in top 10'}).update_layout(showlegend=False,xaxis_tickformat='.0%'))
    st.dataframe(recalls.style.format({'Genre match @K':'{:.1%}','Hit rate @K':'{:.1%}'}),hide_index=True,use_container_width=True,column_config={'Genre match @K':'Genre match @10','Hit rate @K':'At least one match @10'})
    st.caption(f"{bench['queries']:,} unseen-artist queries, {bench['reference']:,} reference tracks. Scaling is fitted on reference tracks only; genre is never an input. Genre agreement is a proxy, not personalized relevance. Random retrieval is the comparison baseline.")

elif page=='Ask the data':
    st.write('Ask a natural-language question. A local TF-IDF retrieval model matches supported questions, then computes the answer directly from the selected data.')
    q=st.text_input('Ask a catalog question',placeholder='Which genre is most popular?')
    st.caption('Try: top tracks • top artists • dataset summary • audio feature correlation • median track length • prediction error')
    if q:
        answer,table=assistant(q,view,model_results() if any(term in q.lower() for term in ('model','prediction','r squared','accuracy','performance')) else None)
        st.info(answer)
        if table is not None: st.dataframe(table,hide_index=True,use_container_width=True)
    st.caption('Local question routing (TF-IDF) and computed catalog statistics. No generative AI or external API.')
else:
    st.subheader('Dataset & provenance')
    st.markdown('The bundled table is derived from **FMA-small**, an open research collection. Source: [Defferrard et al., FMA](https://github.com/mdeff/fma), metadata under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No audio, lyrics, Spotify API data, or Echo Nest features are included. Track counts refer to this historical subset, not Spotify.')
    st.markdown('**Citation:** Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst and Xavier Bresson. [FMA: A Dataset for Music Analysis](https://arxiv.org/abs/1612.01840), ISMIR 2017.')
    st.write('The data was filtered to FMA-small, selected fields were joined by track ID, incomplete and invalid records were removed, and numeric values were rounded. Source information and the license are included with CSV exports.')
    st.write('This dashboard uses only bundled FMA metadata, with no external music-service integration or visitor data uploads. It is independent and is not endorsed by Spotify or FMA.')
    st.subheader('Limitations')
    st.write('Historical listens depend on exposure, release age, platform curation and many factors absent from audio features. The model does not estimate causal effects, future demand or a Spotify popularity score.')
