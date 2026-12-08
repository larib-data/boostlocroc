# boostlocroc: automated detection of loss and return of consciousness based on electro-encephalograms

[![PyPI](https://img.shields.io/pypi/v/boostlocroc)](https://pypi.org/project/boostlocroc/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24976265.svg)](https://doi.org/10.5281/zenodo.24976265)

This repository contains a Python package. It implements an off-the-shelf method to automatically detect times of loss of consciousness (LoC) and return of consciousness (RoC) on intraoperative EEG during general anesthesia. 

The detection is made by fitting an activation function to the outputs of the gradient boosting model trained on the Power Spectral Density (PSD) of 30-second epochs of EEG signal, see [paper](https://ieeexplore.ieee.org/abstract/document/10199018). 


## Installation
Install the package from PyPI:
```
pip install boostlocroc
```
To also install the packages needed to run the quickstart notebook:
```
pip install "boostlocroc[examples]"
```

To install from source (for development), clone the [GitHub repository](https://github.com/larib-data/boostlocroc) and run:
```
cd boostlocroc
pip install -e .
```
Once that's done, you can import and use the package functions in your Python files; see [`quickstart.ipynb`](https://github.com/larib-data/boostlocroc/blob/main/quickstart.ipynb) for an example.

## Quickstart
See [`quickstart.ipynb`](https://github.com/larib-data/boostlocroc/blob/main/quickstart.ipynb) on how to load the trained model on an EEG recording taken from the [VitalDB](https://vitaldb.net/) dataset. The expected data type is .fif. Example recordings are in the `data/` folder of the GitHub repository (they are not shipped with the PyPI package).

## Project structure
File to go to if you're here to apply the paper's algorithm without modifying its parameters or method:
- The main functions are in the `src/boostlocroc/main.py` file; all the code you need is here. 

Files to go to if you want to take a look under the hood:
- The code for preprocessing is in `src/boostlocroc/utils/preprocessing.py`. 
- The code for extracting EEG features before applying the model is in the `src/boostlocroc/eeg_features.py` file.
- The code for visualization is in the `src/boostlocroc/vis.py` file. 
- The `src/boostlocroc/model_weights/` folder contains the models used for prediction. The ONNX model (`voting_model.onnx`) is primary and used off-the-shelf.

Files to go to if you feel like digging through archives: 
- The scikit-learn models are not used off-the-shelf and are kept for archival purposes.
They could be helpful if you try to train your own model.
- The `src/boostlocroc/archive/` folder contains code used for the [paper](https://ieeexplore.ieee.org/abstract/document/10199018). The code in this folder is now deprecated. This code is just for information and is not expected to run smoothly.

## Citing this work
If this package was helpful to you, please cite it: \
O. Saint Aubin, I. Khemir, J. Perdereau, C. Touchard, F. Vallée and J. Cartailler, "Repurposing electroencephalographic signal for automatic segmentation of intra-operative periods under general anesthesia," IEEE EUROCON 2023 - 20th International Conference on Smart Technologies, Torino, Italy, 2023, pp. 286-290, doi: 10.1109/EUROCON56442.2023.10199018.
```
@INPROCEEDINGS{aubin2023repurposing,
  author={Saint Aubin, O. and Khemir, I. and Perdereau, J. and Touchard, C. and Vallée, F. and Cartailler, J.},
  booktitle={IEEE EUROCON 2023 - 20th International Conference on Smart Technologies}, 
  title={Repurposing electroencephalographic signal for automatic segmentation of intra-operative periods under general anesthesia}, 
  year={2023},
  volume={},
  number={},
  pages={286-290},
  doi={10.1109/EUROCON56442.2023.10199018}}
  ```

To cite the software itself, use its Zenodo DOI: [10.5281/zenodo.24976265](https://doi.org/10.5281/zenodo.24976265). This DOI always points to the latest version; each release also has its own DOI, listed on the [Zenodo record](https://doi.org/10.5281/zenodo.24976265). GitHub's "Cite this repository" button (generated from `CITATION.cff`) gives the citation in APA and BibTeX formats.
