# cembio-range-expansion

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Project studying tbacterial interactions in a spatial context

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         src and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── src   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes src a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------


## Reproducing the analysis

1. Create the two conda environments (`make create_environment`):
   ```
   conda env create -f environment.yml           # cembio-range-expansion: everything except worm segmentation
   conda env create -f environment-wormyolo.yml  # wormyolo: wormYOLO training/inference and napari annotation
   ```
   `environment*.yml` pin the packages the code imports. The exact package sets used on the lab PC
   (Windows x64) are in `environments/*.win-64.lock.yml`.
2. Build the reaction–diffusion solvers with `make solver`, which runs
   `g++ -O3 -std=c++17 src/ReactionDiffusion/src/<solver>.cpp -o src/ReactionDiffusion/<solver>.exe`
   for each solver the `3.xx` notebooks call (two-species fits and simulations:
   `range_expansion_2sp_strang_k_only_no_density_cap`; three-species: `range_expansion_3sp_strang_no_density_cap`;
   `3.01.7`: `range_expansion_2sp` from `range_expansion_2sp_adaptive.cpp`). The executables used for the
   published fits were built on Windows with MinGW-w64 g++ 16.2.0.
3. Run the notebooks in each `notebooks/<assay>/` folder in numeric order:
   `0.xx` exploratory, `1.xx` processing and quantification, `2.xx` figures and tables,
   `3.xx` simulation and inference. Notebooks with the `wormyolo-napari` kernel
   (`gut_colonization` 0.11, 0.31, 1.09–1.12, 1.20, 2.04–2.06; `range_expansions` 1.03) use the
   `wormyolo` environment; all others use `cembio-range-expansion`.

The wormYOLO checkpoint used for worm segmentation (`gut_colonization/1.12`) is
`models/wormyolo/2026-09-16_11-28-46_cembio_gut_colonization_bbbc010_assisted_pretrain_combined_dataset/weights/best.pt`.

## License

Code in this repository is released under the MIT License (see `LICENSE`).

wormYOLO (https://github.com/1490560350/WormYOLO-Count), a fork of Ultralytics YOLO, is licensed
under AGPL-3.0. It is installed separately into the `wormyolo` environment and is not
redistributed here.
