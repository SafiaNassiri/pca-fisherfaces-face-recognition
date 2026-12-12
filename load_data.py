"""
Eigenfaces project: dimensionality reduction (PCA) and classification on the AT&T face database (40 subjects x 10 images, 112 x 92 grayscale).

Sections
    0. Imports and setup
    1. Load the dataset
    2. Mean face and centering
    3. Task 1a: eigenfaces and variance analysis
    4. Task 1b: face reconstruction
    5. Task 2: train/test split
    6. Task 2a: face vs. non-face recognition (reconstruction error)
    7. Task 2a (continued): real non-face images
    8. Task 2b: face identification (not added yet)

Run from the folder that contains att_faces/:
    python3 load_data.py
Note: plt.show() blocks, so close each plot window to continue.
"""

# 0. Imports and setup
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from skimage import data, color, transform

np.random.seed(0)


# 1. Load the dataset
# Test to see if ONE image will load correctly (kept for debugging)
# img = Image.open("att_faces/s1/1.pgm")
# arr = np.array(img)
# print(arr.shape)
# plt.imshow(arr, cmap="gray")
# plt.show()

images = []
labels = []

# Folders are att_faces/s1 ... s40, each with 1.pgm ... 10.pgm.
# range() excludes its upper bound, hence 41 and 11.
for subject in range(1, 41):        # subjects 1 to 40
    for img_num in range(1, 11):    # images 1 to 10
        path = f"att_faces/s{subject}/{img_num}.pgm"
        img = Image.open(path)
        arr = np.array(img)              # 112 x 92 array of pixel values
        images.append(arr.flatten())     # flatten to a 1D vector (10304 pixels)
        labels.append(subject - 1)   # labels 0 to 39

# X: one row per image, one column per pixel -> shape (400, 10304)
# y: subject label (0 to 39) for each row     -> shape (400,)
X = np.array(images)
y = np.array(labels)

print(X.shape, y.shape)


# 2. Mean face and centering
# Average each pixel across all 400 faces (axis=0 = down the rows).
mean_face = X.mean(axis=0)
print(mean_face.shape)

plt.imshow(mean_face.reshape(112, 92), cmap="gray")   # reshape: height, width
plt.title("Mean face")
plt.show()

# Subtract the mean face from every image. PCA finds directions of variation around the mean, so the data must be centered. (sklearn's PCA also centers internally, so X_centered is mainly here for illustration.)
X_centered = X - mean_face
print(X_centered.shape)


# 3. Task 1a: eigenfaces and variance analysis
# PCA on ALL 400 images, used only for Task 1 (eigenfaces + reconstruction).
# Task 2 uses a separate PCA fit on the training images only (see section 5).
pca = PCA(n_components=200)
pca.fit(X)

# Each row of components_ is one eigenface (a 10304-long vector).
print(pca.components_.shape)

# Show the first 10 eigenfaces (reshaped back into 112 x 92 images).
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(pca.components_[i].reshape(112, 92), cmap="gray")
    ax.set_title(f"Eigenface {i+1}")
    ax.axis("off")
plt.show()

# How important is each eigenface? explained_variance_ratio_ is the fraction of total variance captured by each component; cumsum gives the running total.
var_ratio = pca.explained_variance_ratio_
cum_var = np.cumsum(var_ratio)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(var_ratio)             # variance ratio per component
ax1.set_title("Explained variance per component")
ax1.set_xlabel("Component")

ax2.plot(cum_var)             # cumulative variance
ax2.set_title("Cumulative explained variance")
ax2.set_xlabel("Number of components")
plt.show()

# First index where the cumulative variance reaches the target (+1 because indices start at 0 but we want a count of components).
print("Components for 90% variance:", np.argmax(cum_var >= 0.90) + 1)
print("Components for 95% variance:", np.argmax(cum_var >= 0.95) + 1)


# 4. Task 1b: face reconstruction with PCA
# Reconstruction from the top k eigenfaces:
#   weights = (x - mean) @ V_k.T      (project the face onto k eigenfaces)
#   recon   = mean + weights @ V_k    (rebuild the face from those weights)

# one image from 5 different subjects
face_idx = [0, 90, 190, 290, 390]
k_values = [5, 10, 25, 50, 100, 200]   # numbers of eigenfaces to try

# Grid: one row per face, first column = original, then one column per k.
fig, axes = plt.subplots(len(face_idx), len(k_values) + 1, figsize=(14, 12))

for row, idx in enumerate(face_idx):
    x = X[idx]
    axes[row, 0].imshow(x.reshape(112, 92), cmap="gray")
    axes[row, 0].set_title("Original")
    axes[row, 0].axis("off")

    for col, k in enumerate(k_values):
        V_k = pca.components_[:k]               # top k eigenfaces, shape (k, 10304)
        weights = (x - mean_face) @ V_k.T       # shape (k,)
        recon = mean_face + weights @ V_k       # back to 10304 pixels
        axes[row, col + 1].imshow(recon.reshape(112, 92), cmap="gray")
        axes[row, col + 1].set_title(f"k={k}")
        axes[row, col + 1].axis("off")

plt.show()

# Quantify reconstruction quality: mean squared error over all 400 faces for different numbers of eigenfaces. (This reuses the name k_values with a new list; the grid above is already finished, so that is fine.)
# The matrix form reconstructs all 400 images at once.
k_values = [1, 5, 10, 25, 50, 75, 100, 150, 200]
mse_list = []

for k in k_values:
    V_k = pca.components_[:k]
    X_recon = mean_face + (X - mean_face) @ V_k.T @ V_k
    mse = np.mean((X - X_recon) ** 2)
    mse_list.append(mse)

plt.plot(k_values, mse_list, marker="o")
plt.xlabel("Number of eigenfaces (k)")
plt.ylabel("Mean squared error")
plt.title("Reconstruction error vs. k")
plt.show()

# 5. Task 2: train/test split
# Split by SUBJECT as the assignment requires:
#   train  : 35 subjects x first 8 images        (280 images)
#   testA  : the other 2 images of those 35      ( 70 images)
#   testB  : all 10 images of the 5 held-out subjects (50 images)
train_idx, testA_idx, testB_idx = [], [], []

for i in range(len(y)):
    subject = y[i]
    img_num = i % 10          # position within the subject, 0 to 9

    if subject < 35:          # the 35 "known" subjects
        if img_num < 8:      # first 8 images
            train_idx.append(i)
        else:
            testA_idx.append(i)
    else:                      # the 5 held-out subjects
        testB_idx.append(i)

X_train, y_train = X[train_idx], y[train_idx]
X_testA, y_testA = X[testA_idx], y[testA_idx]
X_testB, y_testB = X[testB_idx], y[testB_idx]

print(X_train.shape, X_testA.shape, X_testB.shape)

# Refit PCA on the TRAINING images only, so the test images never influence
# the eigenfaces (avoids leaking test data into training).
# 200 components is the most we use here (the training set has 280 images).
pca_train = PCA(n_components=200, random_state=0)
pca_train.fit(X_train)


# 6. Task 2a: face vs. non-face recognition
# Idea: a real face is well represented by the eigenfaces (smallreconstruction error); a non-face is not (large error). A threshold on the error decides "face" or "not face".
def recon_error(images):
    proj = pca_train.transform(images)               # project into eigenface space
    recon = pca_train.inverse_transform(proj)        # map back to pixel space
    return np.mean((images - recon) ** 2, axis=1)   # one error per image

# Easy non-face test set: 50 images of random pixel noise (values 0 to 255).
X_noise = np.random.randint(0, 256, size=(50, 10304)).astype(float)

err_train = recon_error(X_train)
err_testA = recon_error(X_testA)
err_testB = recon_error(X_testB)
err_noise = recon_error(X_noise)

# Mean error per group. Train error is much lower than test error because the
# PCA was fit on those exact images, so it is not used to pick the threshold.
print("train:", err_train.mean())
print("testA:", err_testA.mean())
print("testB:", err_testB.mean())
print("noise:", err_noise.mean())

# Spread of the errors per group, used to choose the threshold.
for name, e in [("testA", err_testA), ("testB", err_testB), ("noise", err_noise)]:
    print(name, "min", e.min(), "median", np.median(e), "95th pct", np.percentile(e, 95), "max", e.max())

# Threshold chosen just above the largest testA error and far below the smallest noise error. testA was used to pick it, so testB is the fairer check (it contains people the PCA never saw).
threshold = 600

# Fraction of each group with error below the threshold (= classified as face).
print("testA classified as face:", np.mean(err_testA < threshold))
print("testB classified as face:", np.mean(err_testB < threshold))
print("noise classified as face:", np.mean(err_noise < threshold))

# 7. Task 2a (continued): real non-face images
# Noise is an easy non-face, so also test real photos from scikit-image.
raw_images = [data.camera(), data.coins(), data.astronaut(), data.chelsea(), data.coffee()]

nonface_list = []
for im in raw_images:
    if im.ndim == 3:
        im = color.rgb2gray(im)             # color to grayscale (0 to 1 range)
        im = im * 255                       # match the 0 to 255 range of the faces
    # Resize to the face image size (squashes the aspect ratio).
    im = transform.resize(im, (112, 92), preserve_range=True)   # height, width
    nonface_list.append(im.flatten())

X_nonface = np.array(nonface_list)
err_nonface = recon_error(X_nonface)
print("non-face errors:", err_nonface)
print("classified as face:", np.mean(err_nonface < threshold))

# 8. Task 2b: face identification
# TODO: add the identification code here (project test faces into eigenface
# space with pca_train and classify them against the 35 training subjects).