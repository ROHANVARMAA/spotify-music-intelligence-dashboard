"""Music Intelligence Lab — an independent music analytics and ML dashboard."""
from html import escape
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import load_dataset, fit_models, predict_listens, FEATURES
from intelligence import recommend, assistant, export_catalog
from evaluation import benchmark_retrieval, regression_diagnostics

st.set_page_config(page_title="Music Intelligence Lab", page_icon="🎧", layout="wide")
st.markdown("""<style>
:root{--ink:#eaf1ff;--muted:#a9b7ca;--edge:#2b3546;--panel:#151c28;--accent:#a7f3ca}
.block-container{max-width:1500px;padding:3.85rem 3.4rem 4rem}
[data-testid="stSidebar"]{border-right:1px solid #273143}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.55rem .55rem;border-radius:9px;transition:background .15s}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#222e3e}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#263b39;border-left:3px solid #a7f3ca}
[data-testid="stMetric"]{min-height:116px;background:linear-gradient(140deg,#182333,#151c28);border:1px solid #303c4e;border-radius:14px;padding:16px 20px}
[data-testid="stMetricLabel"]{color:#b4c1d4}
[data-testid="stMetricValue"]{color:#a7f3ca;letter-spacing:-.04em}
[data-testid="stDataFrame"]{border:1px solid #303c4e;border-radius:10px;overflow:hidden}
[data-testid="stPlotlyChart"]{background:#151c28;border:1px solid #2b3546;border-radius:14px;padding:9px}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border-radius:10px;min-height:44px;font-weight:600}
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover{border-color:#a7f3ca}
[data-testid="stCaptionContainer"]{line-height:1.5}
[data-testid="stTabs"] button{font-size:.98rem;font-weight:600;padding:.7rem}
h1,h2,h3{letter-spacing:-.035em}
.hero{padding:30px 30px 27px;border:1px solid #34485a;border-radius:19px;background:radial-gradient(ellipse at 95% 0%,#213d41 0%,transparent 65%),linear-gradient(115deg,#202c40,#111925 76%);margin-bottom:8px}
.hero .kicker{font-size:11px;font-weight:750;letter-spacing:.14em;color:#a7f3ca;margin:0 0 12px}
.hero h1{font-size:clamp(30px,4.2vw,52px);line-height:1.04;letter-spacing:-.045em;margin:0 0 13px;font-weight:720;color:#f1f6ff}
.hero p{font-size:15px;line-height:1.6;color:#b9c7db;margin:0;max-width:680px}
.pagehead{padding:4px 0 10px}
.pagehead h1{font-size:clamp(27px,3.2vw,40px);margin:0 0 8px;color:#f0f5fc;font-weight:700}
.pagehead p{margin:0;color:#a9b7ca;font-size:15px;line-height:1.55}
.navbrand{font-size:21px;letter-spacing:-.04em;line-height:1.12;font-weight:750;color:#eef5ff;margin-bottom:5px}
.navbrand span{color:#a7f3ca}
.navsub{font-size:12px;color:#a9b7ca;margin-bottom:18px}
@media(max-width:900px){.block-container{padding-left:1.4rem;padding-right:1.4rem}.hero{padding:24px}.hero p{font-size:14px}}
@media(max-width:600px){.block-container{padding:3.4rem 1rem 3rem}.hero{padding:22px 18px}[data-testid="stMetric"]{min-height:90px;padding:12px}[data-testid="stPlotlyChart"]{padding:1px}}
</style>""", unsafe_allow_html=True)

ACCENT = "#a7f3ca"
COLORS = ["#a7f3ca","#a993f1","#f1bb80","#78aee8","#efa1bd","#8ea6cc","#b8d984","#f3d880"]
PAGES = ["Overview", "Explore catalog", "Model lab", "Find similar tracks", "Ask the data", "Data & methodology"]
FEATURE_NAMES = { "duration_seconds":"Duration (s)", "spectral_centroid":"Spectral centroid", "spectral_bandwidth":"Spectral bandwidth", "spectral_rolloff":"Spectral rolloff", "zero_crossing_rate":"Zero crossing rate", "mfcc_1":"MFCC 1", "mfcc_2":"MFCC 2" }

@st.cache_data
def catalog():
    return load_dataset()

@st.cache_resource
def model_results_v3():
    return fit_models(catalog())

@st.cache_data
def retrieval_results_v3():
    return benchmark_retrieval(catalog())

@st.cache_data
def diagnostic_results_v3():
    return regression_diagnostics(catalog(), model_results_v3())

df = catalog()
track_labels = dict(zip(df.track_id, df.track_name + " — " + df.artists))
GENRE_COLORS = dict(zip(sorted(df.track_genre.unique()), COLORS))


def chart(fig, height=330):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=16,r=16,t=22,b=18),
        font=dict(color="#dce7f7",size=12), legend_title=None,
        hoverlabel=dict(bgcolor="#26354a",font_color="#eaf1ff"),
        xaxis=dict(gridcolor="#2b3546",zerolinecolor="#35445b"),
        yaxis=dict(gridcolor="#2b3546",zerolinecolor="#35445b"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})


def heading(title, subtitle):
    st.markdown(f'<div class="pagehead"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)


def go_to(page):
    st.session_state["page"] = page


def reset_genres():
    st.session_state["genre_filter"] = []


def table(data, **kwargs):
    st.dataframe(data, use_container_width=True, hide_index=True, **kwargs)


with st.sidebar:
    st.markdown('<div class="navbrand">Music Intelligence <span>Lab</span></div><div class="navsub">Free Music Archive · research dataset</div>', unsafe_allow_html=True)
    page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    genres = st.multiselect("Genre filter", sorted(df.track_genre.unique()), key="genre_filter")
    if genres:
        st.button("Clear filters", on_click=reset_genres, use_container_width=True)
    st.caption("Filters apply to catalog views and reference tracks. Model evaluation always uses the full catalog.")
    st.divider()
    st.markdown("[FMA dataset](https://github.com/mdeff/fma) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
    st.caption("Defferrard, Benzi, Vandergheynst and Bresson (2017)")

view = df[df.track_genre.isin(genres)] if genres else df

if page == "Overview":
    st.markdown("""<div class="hero"><div class="kicker">MUSIC INTELLIGENCE LAB · FMA RESEARCH CATALOG</div>
    <h1>Music data, made meaningful.</h1><p>Explore historical listening patterns, compare machine learning models,
    and find similar tracks using independent audio descriptors.</p></div>""", unsafe_allow_html=True)
    actions = st.columns(3)
    for col, label, dest in zip(actions, ["Explore the catalog","Compare ML models","Find similar tracks"], ["Explore catalog","Model lab","Find similar tracks"]):
        col.button(label, on_click=go_to, args=(dest,), use_container_width=True)
    if genres:
        st.info("Filtered to " + ", ".join(genres) + ".")
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Tracks","Artists","Genres","Median listens"],
          [f"{len(view):,}",f"{view.artist_id.nunique():,}",str(view.track_genre.nunique()),f"{view.listens.median():,.0f}"]):
        col.metric(label, value)
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Listening distribution")
        chart(px.histogram(view.assign(log_listens=np.log1p(view.listens)), x="log_listens", nbins=35,
            color_discrete_sequence=[ACCENT], labels={"log_listens":"log(1 + historical listens)"}))
    with right:
        st.subheader("Median listens by genre")
        g = view.groupby("track_genre").listens.agg(["median","count"]).reset_index().sort_values("median")
        chart(px.bar(g, x="median",y="track_genre",orientation="h",color="track_genre",
            color_discrete_map=GENRE_COLORS,hover_data=["count"],labels={"track_genre":"Genre","median":"Median listens"}).update_layout(showlegend=False))
    st.subheader("Catalog highlights")
    a,b=st.columns([1.05,1])
    with a:
        st.markdown("**Most listened tracks**")
        top=view.nlargest(8,"listens")[["track_name","artists","track_genre","listens"]]
        table(top,column_config={"track_name":"Track","artists":"Artist","track_genre":"Genre","listens":st.column_config.NumberColumn("Listens",format="%d")})
    with b:
        st.markdown("**Genre composition**")
        composition=view.groupby("track_genre").size().reset_index(name="tracks")
        chart(px.bar(composition,x="track_genre",y="tracks",color="track_genre",color_discrete_map=GENRE_COLORS,
            labels={"track_genre":"Genre","tracks":"Tracks"}).update_layout(showlegend=False),height=280)
    st.caption("The FMA-small research subset is balanced by genre. These are historical counts, not current streaming statistics.")

elif page == "Explore catalog":
    heading("Explore catalog","Search and filter the FMA catalog, compare audio descriptors, or export attributed results.")
    search_col, sort_col = st.columns([2,1])
    search = search_col.text_input("Search track or artist", placeholder="Track or artist name")
    sort = sort_col.selectbox("Sort by",["Most listened","Track A–Z","Longest duration"])
    sort_field = {"Most listened":"listens","Track A–Z":"track_name","Longest duration":"duration_seconds"}[sort]
    filtered = view[view.track_name.str.contains(search,case=False,regex=False)|view.artists.str.contains(search,case=False,regex=False)] if search else view
    filtered=filtered.sort_values(sort_field,ascending=sort=="Track A–Z")
    if filtered.empty:
        st.info("No matches. Try a different search or clear your genre filters.")
    else:
        controls=st.columns([2,1,1])
        controls[0].caption(f"{len(filtered):,} matching tracks")
        size=controls[1].selectbox("Rows per page",[25,50,100],index=1)
        total=(len(filtered)+size-1)//size
        n=controls[2].selectbox("Page",range(1,total+1))
        shown=filtered.iloc[(n-1)*size:n*size]
        table(shown[["track_name","artists","track_genre","duration_seconds","listens"]],column_config={
            "track_name":"Track","artists":"Artist","track_genre":"Genre","duration_seconds":st.column_config.NumberColumn("Duration (s)",format="%d"),"listens":st.column_config.NumberColumn("Historical listens",format="%d")})
        st.download_button("Export all matching tracks (CSV)",export_catalog(filtered),file_name="fma-catalog-selection.csv",mime="text/csv")
        st.caption("CSV includes source, attribution, license and transformation details.")
        st.subheader("Audio features and listening")
        feature=st.selectbox("Audio descriptor",FEATURES,index=1,format_func=FEATURE_NAMES.__getitem__)
        sample=filtered.sample(min(len(filtered),2500),random_state=42).assign(log_listens=lambda x:np.log1p(x.listens))
        chart(px.scatter(sample,x=feature,y="log_listens",color="track_genre",hover_name="track_name",
            color_discrete_map=GENRE_COLORS,opacity=.60,labels={feature:FEATURE_NAMES[feature],"track_genre":"Genre","log_listens":"Log listens"}),height=390)
        with st.expander("Feature correlations"):
            corr=filtered[FEATURES].assign(log_listens=np.log1p(filtered.listens)).corr().rename(index=FEATURE_NAMES,columns=FEATURE_NAMES)
            chart(px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale="RdBu_r",aspect="auto"),height=425)

elif page == "Model lab":
    heading("Model lab","Evaluate regression models on artists withheld from training. Compare results, errors and track estimates.")
    with st.spinner("Training and evaluating models…"):
        result=model_results_v3()
        diag=diagnostic_results_v3()
    cols=st.columns(3)
    cols[0].metric("Held-out MAE (log)",f"{result['test']['MAE (log)']:.3f}")
    cols[1].metric("Error reduction",f"{result['test_improvement']:.1%}")
    cols[2].metric("Held-out tracks",f"{result['split_sizes'][2]:,}")
    summary,diagnostics,predict=st.tabs(["Model comparison","Error analysis","Estimate listens"])
    with summary:
        st.subheader("Validation leaderboard")
        table(result["validation"].style.format({"MAE (log)":"{:.3f}","RMSE (log)":"{:.3f}","R² (log)":"{:.3f}"}))
        st.caption("Selection uses validation MAE only. The selected model is refit on train + validation, then evaluated on untouched test artists.")
        st.subheader("Held-out test · "+result["winner"])
        cols=st.columns(3)
        cols[0].metric("RMSE (log)",f"{result['test']['RMSE (log)']:.3f}")
        cols[1].metric("R² (log)",f"{result['test']['R² (log)']:.3f}")
        cols[2].metric("Median baseline MAE",f"{result['test_baseline']['MAE (log)']:.3f}")
        st.caption("Train / validation / test: "+" / ".join(f"{n:,}" for n in result["split_sizes"])+" tracks. All metrics use log(1 + listens).")
        actual,pred=result["test_actual"],result["test_predictions"]
        fig=px.scatter(x=actual,y=pred,labels={"x":"Observed log listens","y":"Predicted log listens"},color_discrete_sequence=[ACCENT],opacity=.45)
        xmax=max(actual.max(),pred.max())
        fig.add_trace(go.Scatter(x=[0,xmax],y=[0,xmax],mode="lines",name="Perfect fit",line=dict(color="#a993f1",dash="dash")))
        chart(fig,height=380)
    with diagnostics:
        st.metric("95% bootstrap MAE interval",f"{diag['mae_interval'][0]:.3f}–{diag['mae_interval'][1]:.3f}")
        st.caption(f"500 bootstrap resamples of {diag['artists']:,} held-out artists (clustered by artist).")
        c1,c2=st.columns(2)
        with c1:
            st.subheader("Error by genre")
            chart(px.bar(diag["by_genre"],x="MAE",y="Genre",orientation="h",hover_data=["Tracks","Bias"],color_discrete_sequence=[COLORS[1]],labels={"MAE":"Mean absolute log error"}))
        with c2:
            st.subheader("Residual distribution")
            chart(px.histogram(x=diag["residuals"],nbins=30,color_discrete_sequence=[ACCENT],labels={"x":"Actual − predicted log listens"}))
        st.caption("Residuals above zero indicate underprediction. Genre error analysis is descriptive, not a fairness certification.")
    with predict:
        st.subheader("Estimate historical listening count")
        sel=st.selectbox("Choose a real track as feature input",view.track_id.tolist(),format_func=track_labels.__getitem__)
        row=df[df.track_id==sel]
        st.metric("Estimated listens (back-transformed)",f"{predict_listens(result['model'],row):,.0f}")
        st.caption("Historical model estimate, not a future forecast. Selected catalog rows may be training examples.")

elif page == "Find similar tracks":
    heading("Find similar tracks","Discover content-based matches from audio descriptors and duration. No listener profile is required.")
    results_tab,bench_tab=st.tabs(["Recommendations","Retrieval evaluation"])
    with results_tab:
        sel=st.selectbox("Reference track",view.track_id.tolist(),format_func=track_labels.__getitem__)
        row=df.loc[df.track_id==sel].iloc[0]
        st.caption(f"Selected genre: {row.track_genre} · Duration: {row.duration_seconds:g} seconds")
        config=st.columns([1,1])
        same=config[0].checkbox("Restrict to the same genre",value=False)
        k=config[1].slider("Number of recommendations",3,20,8)
        neighbors=recommend(df,sel,k,same)
        table(neighbors[["track_name","artists","track_genre","listens","distance"]],column_config={"track_name":"Track","artists":"Artist","track_genre":"Genre","listens":"Historical listens","distance":st.column_config.NumberColumn("Distance",format="%.3f")})
        st.caption("Smaller Euclidean distance indicates greater similarity; matches can span different genres.")
    with bench_tab:
        st.subheader("Retrieval benchmark")
        with st.spinner("Evaluating audio-based retrieval…"):
            bench=retrieval_results_v3()
        recalls=bench["metrics"]
        chart(px.bar(recalls,x="Genre match @K",y="Method",orientation="h",color="Method",color_discrete_sequence=[ACCENT,COLORS[1],"#758499"],labels={"Genre match @K":"Same-genre fraction in top 10"}).update_layout(showlegend=False,xaxis_tickformat=".0%"))
        table(recalls.style.format({"Genre match @K":"{:.1%}","Hit rate @K":"{:.1%}"}),column_config={"Genre match @K":"Genre match @10","Hit rate @K":"At least one match @10"})
        st.caption(f"{bench['queries']:,} unseen-artist queries · {bench['reference']:,} reference tracks. Scaling is fitted on reference tracks only; genre is not an input. Genre agreement is a proxy, not personalized relevance.")

elif page == "Ask the data":
    heading("Ask the data","Get computed answers about the selected catalog using a local natural-language retrieval model.")
    q=st.text_input("Ask a catalog question",placeholder="Which genre is most popular?")
    st.caption("Try: top tracks · top artists · dataset summary · audio feature correlation · median track length · prediction error")
    if q:
        answer,data=assistant(q,view,model_results_v3() if any(term in q.lower() for term in ("model","prediction","r squared","accuracy","performance")) else None)
        st.info(answer)
        if data is not None:
            table(data)
    st.caption("TF-IDF question routing and computed statistics. No generative AI or external API.")

else:
    heading("Data & methodology","Source, license, evaluation method and limits of the research catalog.")
    st.subheader("Dataset & provenance")
    st.markdown("The bundled table is derived from **FMA-small**. Source: [Defferrard et al., FMA](https://github.com/mdeff/fma), metadata under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No audio, lyrics, Spotify API data or Echo Nest features are included.")
    st.markdown("**Citation:** Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst and Xavier Bresson. [FMA: A Dataset for Music Analysis](https://arxiv.org/abs/1612.01840), ISMIR 2017.")
    st.write("The data was filtered to FMA-small, joined by track ID, cleaned, and numeric values rounded. Source information and license are included with CSV exports.")
    st.write("This independent dashboard uses only bundled FMA metadata, no external music-service integration or visitor data uploads. Not endorsed by Spotify or FMA.")
    st.subheader("Limitations")
    st.write("Historical listens depend on exposure, release age, curation and many factors absent from audio features. The model does not estimate causal effects, future demand or Spotify popularity. Genre agreement is a proxy, not actual listener preferences.")
