import numpy as np
import pytest
from train_model import load_dataset, split_data, fit_models, predict_listens
from intelligence import recommend, assistant

@pytest.fixture(scope='module')
def catalog(): return load_dataset()

def test_dataset(catalog):
    assert len(catalog)>1000
    assert catalog.track_id.is_unique
    assert catalog.listens.ge(0).all()

def test_artist_disjoint(catalog):
    parts=split_data(catalog)
    groups=[set(catalog.iloc[p].artist_id) for p in parts]
    assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
    assert sum(map(len,parts))==len(catalog)

def test_recommendation(catalog):
    t=catalog.iloc[0]; rec=recommend(catalog,t.track_id,8,True)
    assert len(rec)==8 and t.track_id not in rec.track_id.values
    assert rec.track_genre.eq(t.track_genre).all()
    assert rec.distance.is_monotonic_increasing

def test_assistant(catalog):
    answer,table=assistant('top tracks',catalog)
    assert table.iloc[0].listens==catalog.listens.max()
    assert assistant('dataset summary',catalog)[0].startswith('This selection')
    assert assistant('zzzzzz unlikely',catalog)[1] is None

def test_training(catalog):
    result=fit_models(catalog)
    assert len(result['validation'])==4
    assert np.isfinite(list(result['test'].values())).all()
    assert predict_listens(result['model'],catalog.iloc[[0]])>=0
