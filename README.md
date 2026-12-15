# templateflow-notebooks
Notebooks showcasing TemplateFlow functionality

## Requirements

The notebooks use the TemplateFlow 2.0 file names, which need `templateflow` 26.0 or newer
(Python 3.13 or newer): `pip install "templateflow>=26.0"`.

Each notebook also needs:

* `01_Quickstart.ipynb`: `pandas`.
* `02_Visualization.ipynb`: `matplotlib`, `nilearn` and `niworkflows`.
* `03_TemplateVersions.ipynb`: DataLad (`pip install "templateflow[datalad]>=26.0"`) and
  git-annex.

The notebooks run in Jupyter, and some of their cells run `bash`.
