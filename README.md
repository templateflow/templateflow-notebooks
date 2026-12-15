# templateflow-notebooks
Notebooks showcasing TemplateFlow functionality

## Requirements

The notebooks use the TemplateFlow 2.0 file names, which need `templateflow` 26.0 or newer
(Python 3.13 or newer). Until 26.0.0 is released, install its pre-release with
`pip install --pre templateflow`.

Each notebook also needs:

* `01_Quickstart.ipynb`: `pandas`.
* `02_Visualization.ipynb`: `matplotlib`, `nilearn` and `niworkflows`.
* `03_TemplateVersions.ipynb`: DataLad (`pip install --pre "templateflow[datalad]"`) and
  git-annex.

The notebooks run in Jupyter, and some of their cells run `bash`.
