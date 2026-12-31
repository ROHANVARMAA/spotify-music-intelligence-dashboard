# Dataset provenance

**Source:** FMA: A Dataset for Music Analysis, Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst and Xavier Bresson, 18th ISMIR Conference, 2017.
- [Official repository and data release](https://github.com/mdeff/fma)
- [Paper](https://arxiv.org/abs/1612.01840)
- [Metadata archive](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip)
- [Metadata license: CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

This derivative contains the 8,000 FMA-small tracks. The preparation script joins official `tracks.csv` with independent librosa-derived `features.csv` by track ID, selects the title, artist and artist ID, top-level genre, duration, historical listen count, and mean spectral centroid, bandwidth, rolloff, zero crossing rate and first two MFCC coefficients. It removes incomplete rows and invalid duration/listen values, rounds numeric output to six significant digits and gzip-compresses it. No audio, lyrics or third-party Echo Nest data is included.

To reproduce, download the official metadata archive, extract only `tracks.csv` and `features.csv` into a local directory, then run:

```bash
python prepare_data.py path/to/fma_metadata
```

The bundled file is licensed CC BY 4.0, with attribution to the above authors. Historical FMA listen counts are not Spotify popularity or streaming figures.

CSV exports from the dashboard include the original FMA attribution, source URL, CC BY 4.0 license URL and a description of the transformations, along with the selected data rows.
