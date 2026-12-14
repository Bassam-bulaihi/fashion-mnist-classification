# Fashion-MNIST Classification: Classic ML vs. Deep Learning

CS432 Artificial Intelligence semester project. It compares a **Random Forest**, an **SVM (PCA + RBF kernel)** and a **Convolutional Neural Network** for classifying 28×28 grayscale clothing images into 10 categories.

## Results (10,000-image held-out test set)

| Model | Test accuracy | Macro F1 | Training time (CPU) |
|---|---|---|---|
| Random Forest | 88.14% | 0.880 | 7 s |
| SVM (PCA-50 + RBF) | 89.59% | 0.895 | 8 s |
| **CNN (Keras, from scratch)** | **93.21%** | **0.931** | 85 s |

![Accuracy comparison](figures/accuracy_comparison.png)

*Shirt* is the hardest class for every model. It is most often confused with T-shirt/top, Coat and Pullover.

![Confusion matrices](figures/confusion_matrices.png)

## Problem statement

Online retailers must assign a category to every product photo before it can be listed. Can a model classify a product image into one of 10 clothing categories automatically, and does a CNN meaningfully beat classic ML algorithms?

## Dataset

[Fashion-MNIST on Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) (Xiao, Rasul & Vollgraf, 2017):

- 70,000 grayscale 28×28 images in 10 balanced classes (60,000 train / 10,000 test).
- CSV format: one `label` column plus 784 pixel columns.
- MIT licence. It contains only product photos and no personal data.

## Project structure

```
notebooks/
  01_eda_preprocessing.ipynb     data checks, visualisation, normalisation, train/val split
  02_classic_ml.ipynb            Random Forest and SVM, tuned with 3-fold GridSearchCV
  03_cnn_and_comparison.ipynb    CNN training (early stopping) and final test evaluation
figures/                         all plots used in the report
results/                         metrics as JSON/CSV
report/report.pdf                project report
report/build_report.py           regenerates the PDF from results/
slides/index.html                presentation (open in a browser)
slides/make_assets.py            exports real model outputs for the slides
```

## Presentation

Open `slides/index.html` in a browser. Every visual is drawn from real model outputs.

- **← / →** or **Space**: navigate
- **N**: show or hide speaker notes
- **E**: edit text in place. Edits are saved in your browser; **Ctrl+S** downloads an edited copy.
- Add `?static` to the URL for a motion-free version (for printing or exporting).

## How to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# Download the data (needs a Kaggle API token)
kaggle datasets download -d zalando-research/fashionmnist -p data --unzip

# Run the notebooks in order
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_classic_ml.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_cnn_and_comparison.ipynb

python report/build_report.py
python slides/make_assets.py
```

Everything runs on a CPU in about 5 minutes. Random seeds are fixed at 42.

## References

- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
- Abadi, M., et al. (2016). *TensorFlow: A System for Large-Scale Machine Learning.* OSDI.
- Breiman, L. (2001). *Random Forests.* Machine Learning 45.
- Cortes, C., & Vapnik, V. (1995). *Support-Vector Networks.* Machine Learning 20.
- LeCun, Y., et al. (1998). *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE 86.
