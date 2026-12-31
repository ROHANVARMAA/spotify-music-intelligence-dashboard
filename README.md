# Spotify Music Intelligence Dashboard

A Python and Streamlit project for exploring track popularity, genres, artists, and audio features, with a random forest regression model for estimating track popularity.

## Features

- Track, artist, and genre summaries
- Popularity distributions and genre and artist comparisons
- Interactive audio-feature visualizations and genre exploration
- Popularity prediction using seven audio features
- Held-out R² and mean absolute error (MAE), plus model feature importance

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Interactive Streamlit dashboard |
| `train_model.py` | Dataset loading, random forest training, and evaluation |
| `feature_importance.py` | Export a feature importance chart |
| `requirements.txt` | Python dependencies |

## Dataset

The dataset is **not included in this repository**. To run the dashboard, supply a CSV named `dataset.csv` in the repository root with the following columns:

- `track_name`, `artists`, `track_genre`, `popularity`
- `danceability`, `energy`, `valence`, `tempo`, `acousticness`, `speechiness`, `liveness`

The training script requires numeric, non-missing model features and popularity values. Use a dataset you have permission to download and use.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate`. On first launch, the app trains and saves `spotify_model.pkl`; later launches reuse the saved model. When replacing the dataset, retrain the model before running the dashboard.

To train separately and export a feature importance plot:

```bash
python train_model.py
python feature_importance.py
```

## Method and limitations

A random forest regressor uses an 80/20 train-test split with a fixed random seed. The model estimates popularity from audio characteristics, which do not capture all factors influencing listener behavior. Performance depends on the dataset; no benchmark score is reported here because the original dataset is not included.
