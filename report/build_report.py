"""Build report/report.pdf from the saved results and figures.

Run after the three notebooks:  python report/build_report.py
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

# ---------------------------------------------------------------- settings
STUDENTS = [("Bassam Al-bulaihi", "441109004"), ("Osama Al-meshal", "422113105")]
COURSE = "CS432 – Artificial Intelligence"
REPO_URL = "https://github.com/Bassam-bulaihi/fashion-mnist-classification"

ROOT = Path(__file__).resolve().parent.parent
FIG, RES = ROOT / "figures", ROOT / "results"
summary = json.loads((RES / "summary.json").read_text())
res = {r["Model"]: r for r in summary["test_results"]}
classic = summary["classic"]
RF, SVM, CNN = res["Random Forest"], res["SVM (PCA-50 + RBF)"], res["CNN"]
pct = lambda x: f"{x * 100:.2f}%"
conf = summary["top_confusions"]

# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=10.5,
                      leading=14, alignment=TA_JUSTIFY, spaceAfter=5)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=2)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13,
                    spaceBefore=10, spaceAfter=4, keepWithNext=1, textColor=colors.HexColor("#1F3A5F"))
h2 = ParagraphStyle("h2", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=11,
                    spaceBefore=6, spaceAfter=3, keepWithNext=1)
caption = ParagraphStyle("cap", parent=body, fontSize=9, leading=11, alignment=TA_CENTER,
                         textColor=colors.HexColor("#444444"), spaceAfter=8)
title = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17, leading=21)
sub = ParagraphStyle("sub", parent=body, alignment=TA_CENTER, fontSize=10.5)
ref = ParagraphStyle("ref", parent=body, fontSize=9.5, leading=12, leftIndent=14, firstLineIndent=-14)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
B = lambda items: [story.append(Paragraph(i, bullet, bulletText="•")) for i in items]


def fig(name, width_cm, text):
    path = FIG / name
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    story.append(KeepTogether([img, Paragraph(text, caption)]))


# ---------------------------------------------------------------- title
P("Classifying Clothing Images with Classic Machine Learning and Deep Learning", title)
P(" &nbsp;&nbsp;|&nbsp;&nbsp; ".join(f"{n} ({i})" for n, i in STUDENTS), sub)
P(COURSE, sub)
P(f'Code &amp; notebooks: <link href="{REPO_URL}" color="blue">{REPO_URL}</link>', sub)
story.append(Spacer(1, 6))

P(f"<b>Abstract.</b> We compare three algorithms for classifying 28×28 grayscale product images "
  f"into ten clothing categories using the Fashion-MNIST dataset from Kaggle: a Random Forest, a "
  f"Support Vector Machine with an RBF kernel (after PCA), and a Convolutional Neural Network (CNN) "
  f"trained from scratch. On the 10,000-image held-out test set the CNN reaches "
  f"<b>{pct(CNN['Test accuracy'])}</b> accuracy, against {pct(SVM['Test accuracy'])} for the SVM and "
  f"{pct(RF['Test accuracy'])} for the Random Forest. <i>Shirt</i> is the hardest class "
  f"for every model, because it is easily confused with similar upper-body garments. We also discuss the ethical and social "
  f"implications of automating product classification.")

# ---------------------------------------------------------------- 1
P("1. Introduction and Problem Statement", h1)
P("Online retailers list thousands of new products every day, and each product photo must be "
  "assigned a category (e.g. <i>dress</i>, <i>sneaker</i>, <i>bag</i>) before it can be searched, "
  "filtered or recommended. Manual tagging is slow, costly and inconsistent between workers. "
  "Image classification is a natural fit for automating this step.")
P("<b>Problem statement:</b> given a 28×28 grayscale image of a fashion product, predict which of "
  "10 categories it belongs to, and determine whether a deep learning model (CNN) offers a "
  "meaningful improvement over classic machine learning algorithms (Random Forest, SVM) in "
  "accuracy, and at what computational cost.")

# ---------------------------------------------------------------- 2
P("2. Dataset", h1)
P("2.1 Source and features", h2)
P("We use <b>Fashion-MNIST</b> (Xiao, Rasul &amp; Vollgraf, 2017), published by Zalando Research and "
  "downloaded from Kaggle (Zalando Research, n.d.) with the Kaggle command-line tool. "
  "It contains 70,000 grayscale images of Zalando product photos, split into 60,000 training and "
  "10,000 test images. Kaggle provides them as CSV files where each row holds a <b>label</b> (0–9) "
  "and <b>784 features</b>, the intensities (0–255) of the 28×28 pixels. The ten classes are "
  "T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot, with "
  "exactly 6,000 training and 1,000 test images each, so the data is perfectly balanced.")
fig("mean_images.png", 16.5, "Figure 1. Average image of each class. Upper-body garments (T-shirt, "
    "Pullover, Coat, Shirt) have very similar silhouettes.")
P("2.2 Pre-processing", h2)
B(["<b>Quality checks:</b> no missing values, all pixel values within 0–255, all ten labels present. "
   "We found 43 duplicate rows in the training set and 10 test images that are pixel-identical to a "
   "training image. Both are too few (under 0.1%) to affect the results, so they were left in to keep "
   "the official split comparable with other work.",
   "<b>Normalisation:</b> pixel values divided by 255 to lie in [0, 1], which helps the distance-based "
   "SVM and the gradient-based CNN converge.",
   "<b>Splitting:</b> 10,000 of the 60,000 training images are held out as a stratified "
   "<b>validation set</b> (random seed 42), leaving 50,000 for training. The 10,000 Kaggle test "
   "images are kept untouched until the final evaluation.",
   "<b>Model-specific steps:</b> the SVM uses PCA to reduce the 784 pixels to 50 components; the CNN "
   "reshapes each row back to a 28×28×1 image so convolutions can use the spatial layout."])
P("2.3 Ethical use of the data", h2)
P("The images show only products on a plain background, not people, so the dataset contains no "
  "personal or sensitive information and no consent issues arise. It is publicly released under the "
  "MIT licence for research use, and it is cited in the references.")

# ---------------------------------------------------------------- 3
P("3. Methodology", h1)
P("3.1 Algorithms and why they were chosen", h2)
B(["<b>Random Forest</b> (Breiman, 2001): an ensemble of decision trees trained on bootstrap samples "
   "with random feature subsets. It needs no scaling, resists over-fitting, trains in parallel and "
   "is easy to explain, which makes it a strong <i>baseline</i>.",
   "<b>Support Vector Machine, RBF kernel</b> (Cortes &amp; Vapnik, 1995): finds the boundary with the "
   "widest margin between classes while allowing some training errors (a soft margin, controlled by C), and the RBF kernel allows non-linear boundaries. For ten classes, scikit-learn trains one SVM per pair of classes (45 in total) and predicts the class that wins the most pairwise votes. It was among the best "
   "classic methods for image data before deep learning. Because training cost grows roughly "
   "quadratically with the number of samples, we first apply PCA (50 components) to keep training "
   "feasible on a laptop CPU. The 50 components keep about 86% of the pixel variance (Figure 2).",
   "<b>Convolutional Neural Network</b> (LeCun et al., 1998): flattening an image discards which pixels "
   "are neighbours. A CNN learns small filters that detect local patterns (edges, collars, soles) "
   "anywhere in the image and combines them into higher-level shapes. This spatial inductive bias "
   "is why CNNs are the standard approach to image classification."])
fig("pca_variance.png", 12, "Figure 2. Cumulative variance explained by PCA. The dashed line marks the "
    "50 components used by the SVM.")
P("3.2 Training, validation and testing", h2)
rfp, svp = classic["Random Forest"]["params"], classic["SVM (PCA-50 + RBF)"]["params"]
B([f"<b>Hyper-parameter tuning (classic models):</b> <i>GridSearchCV</i> with <b>3-fold "
   f"cross-validation</b> on a 10,000-image subset of the training set. Random Forest grid: "
   f"n_estimators ∈ {{100, 200}}, max_depth ∈ {{20, None}}. Best: n_estimators = "
   f"{rfp['n_estimators']}, max_depth = {rfp['max_depth']}. SVM grid: C ∈ {{1, 5, 10}}, "
   f"γ ∈ {{scale, 0.05}}. Best: C = {svp['svc__C']}, γ = {svp['svc__gamma']}. The best "
   f"configuration was then refitted on all 50,000 training images.",
   f"<b>CNN:</b> a custom network designed for this project from standard Keras layers: two "
   f"convolutional blocks, each with two 3×3 convolution layers (32 filters in block 1, 64 in block 2, "
   f"ReLU) followed by 2×2 max-pooling and 25% dropout; then a dense layer of 128 neurons with 50% "
   f"dropout and a 10-neuron softmax output layer, i.e. 4 convolution layers, 1 dense layer and 1 "
   f"output layer ({summary['cnn_params']:,} parameters, trained from scratch with no pre-trained "
   f"weights). "
   f"Adam optimiser (Kingma &amp; Ba, 2015), dropout (Srivastava et al., 2014), cross-entropy loss, batch size 128, up to 20 epochs with <b>early stopping</b> on "
   f"validation loss (patience 3, best weights restored). Training stopped after "
   f"{summary['cnn_epochs']} epochs.",
   "<b>Validation:</b> the 10,000-image validation set was used for the CNN's early stopping and to "
   "check every model's accuracy before testing. It was <i>not</i> used to choose the Random Forest "
   "or SVM settings; those came from cross-validation on the training data.",
   "<b>Testing:</b> each final model was evaluated <b>once</b> on the untouched 10,000-image test "
   "set. We report accuracy, macro-averaged F1, per-class F1, confusion matrices and training time. "
   "Training time is the final fit only (the grid search is not included), measured once on the "
   "same CPU; the Random Forest used all CPU cores while the SVM uses one. All random seeds are fixed "
   "(42); TensorFlow on a CPU can still differ very slightly between runs."])
P("3.3 Tools", h2)
P("Python 3.12, scikit-learn (Pedregosa et al., 2011), TensorFlow/Keras (Abadi et al., 2016), "
  "pandas, NumPy, Matplotlib and Seaborn. The work is organised in three Jupyter notebooks (EDA and "
  "pre-processing, classic ML, CNN and comparison) and version-controlled on GitHub. All training "
  "ran on a laptop CPU, with no GPU. Exact library versions are pinned in requirements.txt.")

# ---------------------------------------------------------------- 4
P("4. Results", h1)
rows = [["Model", "Test accuracy", "Macro F1", "Training time", "Inference (10k imgs)"]]
for name in ["Random Forest", "SVM (PCA-50 + RBF)", "CNN"]:
    r = res[name]
    rows.append([name, pct(r["Test accuracy"]), f"{r['Macro F1']:.4f}",
                 f"{r['Train time (s)']:.0f} s", f"{r['Inference on 10k (s)']:.2f} s"])
t = Table(rows, colWidths=[4.6 * cm, 2.8 * cm, 2.4 * cm, 2.8 * cm, 3.6 * cm])
t.setStyle(TableStyle([
    ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9.5), ("FONT", (0, 1), (-1, -1), "Times-Roman", 10),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONT", (0, 3), (-1, 3), "Times-Bold", 10),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F3F7")]),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
    ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
story.append(KeepTogether([t, Spacer(1, 3),
                           Paragraph("Table 1. Results on the 10,000-image held-out test set.", caption)]))
P(f"The CNN is the most accurate model ({pct(CNN['Test accuracy'])}), "
  f"{(CNN['Test accuracy'] - SVM['Test accuracy']) * 100:.1f} percentage points above the SVM and "
  f"{(CNN['Test accuracy'] - RF['Test accuracy']) * 100:.1f} points above the Random Forest. The "
  f"validation accuracy during tuning closely matched the final test accuracy for every model, which "
  f"indicates that the models are not over-fitted to the validation data. For context, the dataset "
  f"authors' benchmark (Xiao et al., 2017) reports 89.7% for an RBF SVM and 87.3% for the best "
  f"Random Forest, so our classic baselines are competitive.")
fig("cnn_training_curves.png", 16, "Figure 3. CNN loss and accuracy per epoch. Training and validation "
    "curves stay close (validation is briefly higher early on because dropout is active only during "
    "training). Validation loss stops improving after about epoch 12, so early stopping ends training.")
fig("per_class_f1.png", 16, "Figure 4. F1-score per class on the test set. All models do well on "
    "footwear, bags and trousers; <i>Shirt</i> is the hardest class for every model.")
fig("confusion_matrices.png", 16.5, "Figure 5. Confusion matrices for the SVM and the CNN (rows: true "
    "class, columns: predicted class).")

# ---------------------------------------------------------------- 5
P("5. Discussion", h1)
P("<b>Where the models fail.</b> The most frequent CNN errors are " +
  ", ".join(f"{a} → {b} ({n})" for a, b, n in conf[:3]) +
  ". These garments share the same silhouette at 28×28 resolution, and the details that separate "
  "them (buttons, collars, fabric) are mostly lost after downscaling. Some misclassified images are "
  "ambiguous even to a human, and a few labels look doubtful (Figure 6: an image labelled "
  "<i>Trouser</i> shows a full outfit), so part of the remaining error may be label noise rather "
  "than model error.")
fig("cnn_mistakes.png", 14, "Figure 6. Examples of test images the CNN got wrong, with the true label, "
    "the prediction and the CNN's confidence.")
P(f"<b>Accuracy versus cost.</b> The CNN gains accuracy because convolutions exploit spatial "
  f"structure, but it took about {CNN['Train time (s)'] / RF['Train time (s)']:.0f}× longer to train "
  f"than the Random Forest ({CNN['Train time (s)']:.0f} s vs. {RF['Train time (s)']:.0f} s on the "
  f"same CPU). The SVM is competitive once PCA compresses the pixels into 50 components, and it trains quickly, but it is "
  f"the slowest at prediction ({SVM['Inference on 10k (s)']:.1f} s per 10,000 images), because every "
  f"prediction is compared against thousands of stored support vectors. The Random Forest is the "
  f"fastest at prediction ({RF['Inference on 10k (s)']:.2f} s). Its training time is close to the "
  f"SVM's, and a single measurement cannot separate them. In a real deployment the choice depends on how much an error "
  f"costs compared with how much compute is available.")
P("<b>Limitations.</b> The images are small, grayscale, centred and shot on a clean background, "
  "unlike real catalogue or user-uploaded photos. A production system would need colour, "
  "higher-resolution data and probably transfer learning from a large pre-trained network. "
  "Hyper-parameter searches were kept small because of the CPU-only time budget: the best SVM value "
  "(C = 10) is the largest one tried, so a wider search might gain a little, and the CNN "
  "architecture was not tuned. Each model was trained once, so small differences (such as training "
  "time) are not statistically tested.")

# ---------------------------------------------------------------- 6
P("6. Ethical Considerations", h1)
B(["<b>Data consent and privacy:</b> the dataset has no people and no personal data, and its MIT licence "
   "permits this use. A real system trained on user-uploaded photos would need consent and must strip "
   "faces and metadata.",
   "<b>Bias in categories:</b> the ten classes reflect one Western retailer's catalogue. Garments from "
   "other cultures (e.g. thobe, abaya, sari) have no class and would be forced into a wrong one. A "
   "deployed model must be tested on diverse products before release.",
   "<b>Transparency and accountability:</b> the model is confidently wrong on ambiguous items. "
   "Low-confidence predictions should be routed to a human reviewer, and sellers should be able to "
   "correct a wrong label.",
   "<b>Environmental cost:</b> the CNN used more compute than the classic models for a few points of "
   "accuracy. At web scale, that trade-off has a real energy cost and should be justified.",
   "<b>Academic integrity:</b> the dataset, libraries and methods are cited below, and no "
   "pre-trained models were used."])

# ---------------------------------------------------------------- 7
P("7. Social Implications", h1)
P("Automated product tagging lowers the cost of listing products online, which particularly helps "
  "small sellers who cannot afford manual cataloguing, and it makes products easier to find through "
  "search and accessibility tools (e.g. screen readers describing a product). On the other hand, it "
  "reduces demand for manual data-entry and tagging jobs, so workers may need re-skilling, for example "
  "as reviewers of uncertain AI decisions. Because the same technology underpins recommendation "
  "systems, errors or biases in classification can shape what products, and whose products, "
  "customers get to see. Responsible deployment therefore means keeping humans in the loop, "
  "monitoring performance across product types, and being open with sellers about how automated "
  "decisions are made.")

# ---------------------------------------------------------------- 8
P("8. Conclusion", h1)
P(f"We built and compared three classifiers on Fashion-MNIST. A small CNN trained from scratch on a "
  f"CPU reached {pct(CNN['Test accuracy'])} test accuracy, outperforming the SVM "
  f"({pct(SVM['Test accuracy'])}) and Random Forest ({pct(RF['Test accuracy'])}). On this dataset, "
  f"the model that exploits spatial structure clearly outperformed the pixel-based ones, in line with "
  f"the wider literature on image classification (LeCun et al., 1998). All models struggle to "
  f"separate visually similar tops. Future work: data augmentation, deeper networks or transfer "
  f"learning, and testing on more diverse, real-world product photos.")

# ---------------------------------------------------------------- refs
P("References", h1)
for r in [
    "Xiao, H., Rasul, K., &amp; Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for "
    "Benchmarking Machine Learning Algorithms. arXiv:1708.07747.",
    "Zalando Research. Fashion MNIST [Dataset]. Kaggle. "
    "https://www.kaggle.com/datasets/zalando-research/fashionmnist",
    "Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5–32.",
    "Cortes, C., &amp; Vapnik, V. (1995). Support-Vector Networks. <i>Machine Learning</i>, 20(3), 273–297.",
    "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-Based Learning Applied to "
    "Document Recognition. <i>Proceedings of the IEEE</i>, 86(11), 2278–2324.",
    "Srivastava, N., et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. "
    "<i>JMLR</i>, 15, 1929–1958.",
    "Kingma, D. P., &amp; Ba, J. (2015). Adam: A Method for Stochastic Optimization. <i>ICLR</i>.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <i>JMLR</i>, 12, 2825–2830.",
    "Abadi, M., et al. (2016). TensorFlow: A System for Large-Scale Machine Learning. <i>OSDI</i>.",
]:
    P(r, ref)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2 * cm, 1.2 * cm, "CS432 Semester Project – Fashion-MNIST Classification")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


out = ROOT / "report" / "report.pdf"
doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Fashion-MNIST Classification – CS432 Project", author=" & ".join(n for n, _ in STUDENTS))
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", out, "-", doc.page, "pages")
