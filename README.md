# Eigenfaces: PCA for Face Reconstruction, Recognition, and Identification
 
Final project for the AI course (Dimensionality Reduction & Classification). We use PCA to extract **eigenfaces** from the AT&T face database and apply them to face reconstruction, face vs. non-face recognition, and face identification. As a bonus method, we compare eigenfaces against **Fisherfaces** (PCA followed by LDA).
 
## Dataset
 
AT&T (ORL) face database: 400 grayscale images of 40 subjects (10 each), 112 x 92 pixels.
The dataset is provided on Canvas and is **not included in this repo**.
 
Download `att_faces.zip` from Canvas and unzip it so the folder layout is:
 
```
FinalProject/
├── att_faces/
│   ├── s1/   (1.pgm ... 10.pgm)
│   ├── s2/
│   └── ... s40/
├── load_data.py
├── misclassified.png   (saved by the script)
├── comparison.png      (saved by the script)
├── requirements.txt
└── README.md
```
 
## Setup and running
 
Requires Python 3.
 
```bash
python3 -m venv venv
source venv/bin/activate # Windows: venv\Scripts\activate
pip install -r requirements.txt
python3 load_data.py
```
 
Run it from the folder that contains `att_faces/`. The script opens several matplotlib windows in sequence; **close each plot window to let it continue**. Results are also printed to the terminal.
A fixed random seed makes the output reproducible. The script saves two figures in the current folder: `misclassified.png` and `comparison.png`.
 
## What the script does
 
| Section | Task | Description |
|---|---|---|
| 1 to 2 | Setup | Loads all 400 images into a matrix `X` (400 x 10304) with labels `y`; computes and shows the mean face |
| 3 | 1a | PCA on all 400 images; plots the first 10 eigenfaces, per-component and cumulative explained variance, and the number of components needed for 90% / 95% variance |
| 4 | 1b | Reconstructs 5 faces from different subjects using k = 5, 10, 25, 50, 100, 200 eigenfaces; plots mean squared reconstruction error vs. k over all 400 images |
| 5 | 2 | Splits by subject: train = 35 subjects x 8 images (280); test A = remaining 2 images of those 35 (70); test B = all 10 images of the 5 held-out subjects (50). PCA is refit on the training set only |
| 6 to 7 | 2a | Face vs. non-face: a test image is classified as a face if its PCA reconstruction error is below a threshold (600). Evaluated on test A, test B, random noise, and 5 real non-face photos from scikit-image |
| 8 | 2b | Face identification: project faces onto the top k eigenfaces and classify with 1-nearest-neighbor; accuracy on test A for k = 5, 10, 20, 50, 100, 200 |
| 9 | 2b | Shows the test A images identified wrongly (at k = 50) next to the person they were mistaken for and the true person; saved as `misclassified.png` |
| 10 to 11 | Bonus | Fisherfaces: PCA to k_pca dimensions, then LDA (uses the subject labels), then 1-nearest-neighbor. Compared with the eigenfaces baseline for k_pca = 20, 40, 60, 100, 150, 200; plot saved as `comparison.png` |
 
## Results
 
**Dimensionality reduction (PCA on all 400 images)**
 
| Quantity | Value |
|---|---|
| Components for 90% / 95% of variance | 111 / 191 |
 
**Face vs. non-face (PCA fit on training set, threshold = 600)**
 
| Quantity | Value |
|---|---|
| Mean reconstruction error: train / test A / test B / noise | 33.6 / 296.3 / 365.4 / 5406.1 |
| Classified as face: test A / test B / noise | 100% / 94% / 0% |
| Real non-face images classified as face | 1 of 5 (the cat photo) |
 
**Face identification, eigenfaces + 1-nearest-neighbor (test A, 70 images of the 35 known subjects)**
 
| k (eigenfaces) | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| Accuracy | 84.3% | 97.1% | 95.7% | 95.7% | 95.7% | 95.7% |
 
At k = 50, 3 of the 70 test images are identified wrongly; they are shown in `misclassified.png`.
 
**Bonus: Fisherfaces + 1-nearest-neighbor (test A)**
 
| k_pca (PCA components before LDA) | 20 | 40 | 60 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|
| Accuracy | 97.1% | 97.1% | 100% | 97.1% | 97.1% | 98.6% |
 
The comparison plot is in `comparison.png`. Test A has only 70 images, so one image changes the accuracy by about 1.4 percentage points; the Fisherfaces and eigenfaces results differ by 1 to 3 images. Figures and analysis are in the project report.
 
## Method notes
 
- Eigenfaces are the principal components of the mean-centered face images, reshaped to 112 x 92.
- Reconstruction from k components: `mean + (x - mean) @ V_k.T @ V_k`.
- Face vs. non-face uses mean squared reconstruction error; the threshold was chosen from the test A error range and checked against test B and the non-face images.
- Identification uses Euclidean distance between feature vectors (1-nearest-neighbor). Test B subjects are not in the training set, so identification is evaluated on test A only.
- Fisherfaces: PCA first reduces the images to k_pca dimensions (LDA cannot be fit directly on 10304 pixels with 280 training images), then LDA finds at most 34 directions (35 subjects - 1) that separate different people, then 1-nearest-neighbor classifies in that space.
- All PCA and LDA models used for Task 2 are fit on the training set only, so test images never influence them.
 
## Use of Generative AI
 
As required by the course policy, Generative AI (Claude, by Anthropic) was used for the following:
 
- Troubleshooting code (environment setup, errors while running the script).
- Adding explanatory comments to the code and drafting this README.
 
The experimental results and their analysis are our own.
 
## Authors
 
Safia Nassiri and Nathan Hector
