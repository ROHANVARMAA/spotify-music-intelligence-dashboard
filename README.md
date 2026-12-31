# Music Intelligence Lab
**[Open the live dashboard](https://rohan-music-intelligence.streamlit.app/)** · Python · Streamlit · scikit-learn · Plotly

An independent, reproducible analytics application for investigating historical listening activity in a licensed music catalog. The original Spotify dashboard remains available on [archive/v1-original](https://github.com/ROHANVARMAA/spotify-music-intelligence-dashboard/tree/archive/v1-original).

## What you can do
- Explore 8,000 tracks, 2,309 artists and 8 genres with interactive charts, paginated search, genre filters and attributed CSV exports.
- Compare a baseline and three regression models, inspect held-out residuals and genre-level errors, and estimate historical listen counts from audio descriptors and genre.
- Discover similar tracks and compare audio-feature retrieval methods against a random baseline.
- Ask catalog questions in natural language using TF-IDF retrieval and computed summaries.
- Download filtered data with the FMA source, attribution, license and transformation details included in the CSV.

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
python evaluation.py
pytest -q
```

Target: `log(1 + historical FMA listens)`. Features: duration, six independently extracted audio descriptors, top-level genre. Artist-disjoint train/validation/test partition counts: **4,531 / 1,758 / 1,711 tracks**. Preprocessing is fitted on training data; model selection uses validation MAE; the winner is refitted on train + validation and tested on unseen artists.

| Model | Validation MAE ↓ | Validation RMSE ↓ | Validation R² ↑ |
|---|---:|---:|---:|
| Ridge regression | 0.578 | 0.764 | 0.363 |
| Histogram gradient boosting | 0.583 | 0.773 | 0.347 |
| Random forest | 0.584 | 0.769 | 0.355 |
| Median baseline | 0.762 | 0.959 | -0.005 |

**Held-out ridge regression:** MAE 0.584, RMSE 0.757, R² 0.319 (log scale). The held-out median baseline MAE is 0.732, a 20.2% reduction in MAE. The artist-clustered 95% bootstrap interval for ridge MAE is 0.533–0.648 (500 bootstrap resamples). The dashboard also shows residuals and genre-specific error. These results were measured using scikit-learn 1.8.0. They are not classification accuracy percentages. Historical exposure, release age and platform curation are not controlled; estimates are not forecasts or causal claims.

## Recommendation benchmark

Compare top-10 retrieval with standardized audio descriptors (genre excluded). The reference catalog contains 6,289 tracks; 1,711 queries come from unseen artists. Scaling is fitted on the reference catalog only.

| Retrieval method | Genre match @10 | At least one genre match @10 |
|---|---:|---:|
| Euclidean neighbors | 24.7% | 78.6% |
| Cosine neighbors | 23.0% | 76.9% |
| Random baseline | 12.2% | 72.9% |

Genre match @10 is the fraction of retrieved tracks sharing the query genre, averaged across queries. It is a coarse proxy for musical similarity, not a measure of listener satisfaction or personalized recommendation accuracy. The assistant uses TF-IDF intent retrieval rather than a generative LLM.

## Data and attribution

Dataset: Free Music Archive (FMA-small), derived from the official [FMA release](https://github.com/mdeff/fma), metadata distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data documentation](data/README.md) for citation, source and transformations. No audio files, lyrics, Echo Nest data or Spotify content are redistributed or used for training.

The repository name is retained for continuity with the original project and existing deployment. The application uses only the bundled FMA metadata; it does not integrate with Spotify, accept Spotify uploads, or use Spotify content for analytics or model training. This is an independent project, not affiliated with or endorsed by Spotify or FMA.

## Deployment
The [public demo](https://rohan-music-intelligence.streamlit.app/) runs on Streamlit Community Cloud from `main` using `app.py` and Python 3.13. No API keys or paid services are required. The free instance may sleep after inactivity. Model metrics may vary slightly across dependency versions; the table above records the local evaluation.

## Repository layout
- `app.py` — Streamlit dashboard
- `train_model.py` — preprocessing, group splits, regression and evaluation
- `intelligence.py` — nearest-neighbor retrieval and NLP analytics
- `evaluation.py` — held-out baseline comparison, artist-clustered uncertainty, genre error diagnostics and retrieval benchmark
- `prepare_data.py` — reproducible source metadata transformation
- `feature_importance.py` — held-out permutation importance
- `data/` — attributed dataset
- `tests/` — data, ML, recommender, assistant and dashboard smoke tests
