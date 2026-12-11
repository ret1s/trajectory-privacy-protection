# GeoI-BQ · HK261 manuscript

The two layouts share one English manuscript, figure set and bibliography. Hanh Ngo-Minh is the first author. Phan Trong Nhan is the sole corresponding author (nhanpt@hcmut.edu.vn). Both authors carry the two HCMUT and VNU-HCM affiliations.

## Overleaf

Upload the packaged source archive. Select **main.tex** for the A4 two-column edition (at least eight pages) or **single_column.tex** for the wider A4 single-column layout (150 mm text width). The supplied LLNCS 2.24 class and splncs04 bibliography style are shared by both. Compile with XeLaTeX and BibTeX. Edit the content inputs once to update both layouts.

The worked analysis follows the effect of common support, the session counters and an informative prior. The experimental discussion compares three cache windows using the frozen results and explains which original metrics apply to which output contracts. The separate supplement is available in the [archived English package](../artifacts/papers/geoi_bq_20261116_v1/).

## Repository build

    python experiments/build_hk261_paper_20261119.py --tectonic /path/to/tectonic
    python experiments/build_hk261_paper_20261119.py --check

The PDFs, editable archive and validation receipts are written to [the English delivery folder](../artifacts/papers/geoi_bq_hk261_20261119_v1/).
