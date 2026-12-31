# Music Intelligence Lab
[Live dashboard](https://rohan-music-intelligence.streamlit.app/) · Music data science, regression, recommendations and NLP

An independent, reproducible analytics application for investigating historical listening activity in a licensed music catalog. The original Spotify dashboard remains available on [archive/v1-original](https://github.com/ROHANVARMAA/spotify-music-intelligence-dashboard/tree/archive/v1-original).

## What you can do
- Explore 8,000 tracks, 2,309 artists and 8 genres with filterable statistics, interactive charts and CSV exports.
- Compare a baseline and three regression models, inspect held-out predictions, and estimate historical listen counts from audio descriptors and genre.
- Discover similar tracks with standardized nearest-neighbor distance.
- Ask catalog questions in natural language using a local TF-IDF NLP assistant that computes answers from the data rather than generating unsupported claims.
- Optionally inspect your own permitted Spotify metadata CSV descriptively, separate from any ML.

## Run locally
Python 3.11 or 3.12 recommended. No API tokens or paid services are required.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The bundled compressed dataset is ready to use. The **Model lab** trains models on demand and caches the evaluation.

## Reproducible evaluation

```bash
pip install -r requirements-dev.txt
python train_model.py
pytest -q
```

Target: `log(1 + historical FMA listens)`. Features: duration, six independently extracted audio descriptors, top-level genre. Artist-disjoint train/validation/test partition counts: **4,531 / 1,758 / 1,711 tracks**. Preprocessing is fitted on training data; model selection uses validation MAE; the winner is refitted on train + validation and tested on unseen artists.

| Model | Validation MAE ↓ | Validation RMSE ↓ | Validation R² ↑ |
|---|---:|---:|---:|
| Ridge regression | 0.578 | 0.764 | 0.363 |
| Histogram gradient boosting | 0.583 | 0.773 | 0.347 |
| Random forest | 0.584 | 0.769 | 0.355 |
| Median baseline | 0.762 | 0.959 | -0.005 |

**Held-out ridge regression:** MAE 0.584, RMSE 0.757, R² 0.319 (log scale). These are measured results from the supplied catalog using scikit-learn 1.8.0. They are not classification accuracy percentages. Historical exposure, release age and platform curation are not controlled; these estimates are not forecasts or causal claims. Recommendations are content-based, not personalized; no user-interaction relevance benchmark is available. The assistant is a bounded retrieval-based NLP system, not a generative LLM.

## Data and attribution

Dataset: Free Music Archive (FMA-small), derived from the official [FMA release](https://github.com/mdeff/fma), metadata distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data documentation](data/README.md) for citation, source and transformations. No audio files, lyrics, Echo Nest data or Spotify content are redistributed or used for training.

The legacy repository name refers to the original Spotify project. Spotify's [developer terms](https://developer.spotify.com/terms) restrict ML training with Spotify content; this upgrade uses independently licensed FMA data instead. Not affiliated with Spotify or FMA.

## Deployment
The [public demo](https://rohan-music-intelligence.streamlit.app/) runs on Streamlit Community Cloud from `main` using `app.py` and Python 3.13. No API keys or paid services are required. The free instance may sleep after inactivity. Model metrics may vary slightly across dependency versions; the table above records the local evaluation.

## Repository layout
- `app.py` — Streamlit dashboard
- `train_model.py` — preprocessing, group splits, regression and evaluation
- `intelligence.py` — nearest-neighbor retrieval and NLP analytics
- `prepare_data.py` — reproducible source metadata transformation
- `feature_importance.py` — held-out permutation importance
- `data/` — attributed dataset
- `tests/` — data, ML, recommender, assistant and dashboard smoke tests
