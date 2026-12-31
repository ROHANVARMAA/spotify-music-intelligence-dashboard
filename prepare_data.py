"""Create the bundled FMA-small table from independently licensed metadata.
No audio or Echo Nest/Spotify content is used.
"""
import argparse
import csv
from pathlib import Path
import pandas as pd

AUDIO = {
    'spectral_centroid': ('spectral_centroid','mean','01'),
    'spectral_bandwidth': ('spectral_bandwidth','mean','01'),
    'spectral_rolloff': ('spectral_rolloff','mean','01'),
    'zero_crossing_rate': ('zcr','mean','01'),
    'mfcc_1': ('mfcc','mean','01'),
    'mfcc_2': ('mfcc','mean','02'),
}

def prepare(source, output):
    source = Path(source)
    tracks = pd.read_csv(source/'tracks.csv', header=[0,1], index_col=0, low_memory=False)
    tracks = tracks[tracks[('set','subset')]=='small']
    out = pd.DataFrame({
        'track_id': tracks.index,
        'track_name': tracks[('track','title')].values,
        'artists': tracks[('artist','name')].values,
        'artist_id': tracks[('artist','id')].values,
        'track_genre': tracks[('track','genre_top')].values,
        'duration_seconds': tracks[('track','duration')].values,
        'listens': tracks[('track','listens')].values,
    }).set_index('track_id')
    with (source/'features.csv').open(newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = list(zip(next(reader),next(reader),next(reader)))
        indices = [headers.index(v) for v in AUDIO.values()]
        next(reader)  # index-name row
        wanted = set(out.index)
        rows = [[int(r[0]), *[float(r[i]) for i in indices]] for r in reader if int(r[0]) in wanted]
    features = pd.DataFrame(rows,columns=['track_id',*AUDIO]).set_index('track_id')
    out = out.join(features,how='inner').dropna()
    out = out[(out.listens>=0)&(out.duration_seconds>0)]
    output = Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(output, compression={'method':'gzip','mtime':0},float_format='%.6g')
    print(f'Prepared {len(out):,} tracks, {out.artist_id.nunique():,} artists, {out.track_genre.nunique()} genres.')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--out',default='data/fma_small.csv.gz')
    a=p.parse_args(); prepare(a.source,a.out)
