"""
Eigenfaces project: dimensionality reduction (PCA) and classification on the AT&T face database (40 people x 10 photos each, 112 x 92 grayscale).
 
What this script does, in order:
    0.  Imports and setup
    1.  Load the dataset
    2.  Mean face and centering
    3.  Task 1a: eigenfaces and how important each one is
    4.  Task 1b: rebuilding (reconstructing) faces from eigenfaces
    5.  Task 2:  split into train / test sets
    6.  Task 2a: face vs. non-face (using reconstruction error)
    7.  Task 2a (continued): real non-face photos
    8.  Task 2b: face identification (which person is it?)
    9.  Look at the faces that were identified wrongly
    10. Bonus: Fisherfaces (PCA followed by LDA) at one setting
    11. Bonus: Fisherfaces vs. eigenfaces for several settings
 
How to run (from the folder that contains att_faces/): python3 load_data.py
 
Notes:
    - Every plt.show() pauses the script until you close the plot window.
    - The script also saves two figures in the current folder: misclassified.png (section 9) and comparison.png (section 11).
"""
 
# 0. Imports and setup
import numpy as np                  # arrays and math
import matplotlib.pyplot as plt     # plots
from PIL import Image               # reads the .pgm image files
from sklearn.decomposition import PCA                 # PCA (eigenfaces)
from sklearn.neighbors import KNeighborsClassifier    # nearest-neighbor classifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # LDA (bonus)
from skimage import data, color, transform            # sample photos + image tools
 
# Fix the random seed so the random noise images are the same every run.
# This makes the printed results repeatable.
np.random.seed(0)
 
 
# 1. Load the dataset
# Quick test that ONE image loads correctly (kept for debugging):
# img = Image.open("att_faces/s1/1.pgm")
# arr = np.array(img)
# print(arr.shape)
# plt.imshow(arr, cmap="gray")
# plt.show()
 
images = [] # will hold one flattened image per entry
labels = [] # will hold the person's number for each image
 
# The folders are att_faces/s1 ... s40, and each has 1.pgm ... 10.pgm.
# range(1, 41) gives 1..40 because range() stops BEFORE the last number (same reason for 11 below).
for subject in range(1, 41):        # subjects 1 to 40
    for img_num in range(1, 11):    # images 1 to 10
        path = f"att_faces/s{subject}/{img_num}.pgm"
        img = Image.open(path)
        arr = np.array(img) # 112 x 92 grid of pixel values
        images.append(arr.flatten()) # flatten to a 1D vector (10304 pixels)
        labels.append(subject - 1) # labels 0 to 39
 
# X: one row per image, one column per pixel -> shape (400, 10304)
# y: which person each row is (0 to 39) -> shape (400,)
X = np.array(images)
y = np.array(labels)
 
print(X.shape, y.shape)
 
 
# 2. Mean face and centering
# Average every pixel over all 400 faces. axis=0 means "go down the rows", so we get one average value per pixel.
mean_face = X.mean(axis=0)
print(mean_face.shape)
 
# Turn the 10304-long vector back into a 112 x 92 picture to look at it.
plt.imshow(mean_face.reshape(112, 92), cmap="gray") # reshape: height, width
plt.title("Mean face")
plt.show()
 
# Subtract the mean face from every image. PCA looks at how faces differ from the average, so the data needs to be centered around it.
# (sklearn's PCA also does this itself, so X_centered is mostly here to show the idea.)
X_centered = X - mean_face
print(X_centered.shape)
 
 
# 3. Task 1a: eigenfaces and how important each one is
# Run PCA on ALL 400 images. This PCA is only used for Task 1 (eigenfaces and reconstruction). Task 2 uses a different PCA that is trained on the training images only (see section 5).
pca = PCA(n_components=200) # keep the 200 most important components
pca.fit(X)
 
# Each row of components_ is one eigenface: a 10304-long vector.
print(pca.components_.shape)
 
# Show the first 10 eigenfaces. Each one is reshaped back to 112 x 92.
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(pca.components_[i].reshape(112, 92), cmap="gray")
    ax.set_title(f"Eigenface {i+1}")
    ax.axis("off")
plt.show()
 
# How much of the variation in the data does each eigenface capture?
# explained_variance_ratio_ is the fraction for each component.
# cumsum adds them up, so cum_var[i] = total captured by the first i+1.
var_ratio = pca.explained_variance_ratio_
cum_var = np.cumsum(var_ratio)
 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(var_ratio) # variance ratio per component
ax1.set_title("Explained variance per component")
ax1.set_xlabel("Component")
 
ax2.plot(cum_var) # cumulative variance
ax2.set_title("Cumulative explained variance")
ax2.set_xlabel("Number of components")
plt.show()
 
# Find the first position where the running total reaches 90% / 95%.
# The +1 is because Python counts from 0 but we want a number of components.
print("Components for 90% variance:", np.argmax(cum_var >= 0.90) + 1)
print("Components for 95% variance:", np.argmax(cum_var >= 0.95) + 1)
 
 
# 4. Task 1b: face reconstruction with PCA
# Idea: a face can be rebuilt from the mean face plus a weighted mix of
# the top k eigenfaces. More eigenfaces = a closer copy of the original.
#   weights = (x - mean) @ V_k.T (how much of each eigenface the face has)
#   recon   = mean + weights @ V_k (rebuild the face from those weights)
 
# One image from 5 different people.
face_idx = [0, 90, 190, 290, 390]
k_values = [5, 10, 25, 50, 100, 200] # how many eigenfaces to try
 
# Grid of plots: one row per face. First column is the original, then one column for each value of k.
fig, axes = plt.subplots(len(face_idx), len(k_values) + 1, figsize=(14, 12))
 
for row, idx in enumerate(face_idx):
    x = X[idx]
    axes[row, 0].imshow(x.reshape(112, 92), cmap="gray")
    axes[row, 0].set_title("Original")
    axes[row, 0].axis("off")
 
    for col, k in enumerate(k_values):
        V_k = pca.components_[:k] # top k eigenfaces, shape (k, 10304)
        weights = (x - mean_face) @ V_k.T # shape (k,)
        recon = mean_face + weights @ V_k # back to 10304 pixels
        axes[row, col + 1].imshow(recon.reshape(112, 92), cmap="gray")
        axes[row, col + 1].set_title(f"k={k}")
        axes[row, col + 1].axis("off")
 
plt.show()
 
# Now measure the reconstruction error with a number instead of by eye.
# For each k, rebuild ALL 400 faces at once (matrix form of the formula above) and compute the mean squared error against the originals.
# (k_values is reused here with a new list; the grid above is finished, so that is fine.)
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
# The assignment splits by PERSON, not randomly:
#   train : 35 people x their first 8 images (280 images)
#   testA : the other 2 images of those same 35 ( 70 images)
#   testB : all 10 images of the 5 left-out people ( 50 images)
# testA = new photos of people the model knows.
# testB = people the model has never seen.
train_idx, testA_idx, testB_idx = [], [], []
 
for i in range(len(y)):
    subject = y[i]
    img_num = i % 10 # position within the subject, 0 to 9
 
    if subject < 35: # the 35 "known" subjects
        if img_num < 8: # first 8 images
            train_idx.append(i)
        else:
            testA_idx.append(i)
    else: # the 5 held-out subjects
        testB_idx.append(i)
 
# Use the index lists to pick out the rows of X and y.
X_train, y_train = X[train_idx], y[train_idx]
X_testA, y_testA = X[testA_idx], y[testA_idx]
X_testB, y_testB = X[testB_idx], y[testB_idx]
 
print(X_train.shape, X_testA.shape, X_testB.shape)
 
# Train a NEW PCA on the training images only. This keeps the test images from influencing the eigenfaces (otherwise the test would be unfair).
# 200 components is the most we use (the training set has 280 images).
pca_train = PCA(n_components=200, random_state=0)
pca_train.fit(X_train)
 
 
# 6. Task 2a: face vs. non-face recognition
# Idea: a real face is rebuilt well from the eigenfaces (small error).
# Something that is not a face is rebuilt badly (large error).
# A threshold on the error decides "face" or "not a face".
def recon_error(images):
    proj = pca_train.transform(images) # images -> eigenface weights
    recon = pca_train.inverse_transform(proj) # weights -> images again
    return np.mean((images - recon) ** 2, axis=1) # one error per image
 
# An easy "non-face" test set: 50 images of random noise (pixels 0 to 255).
X_noise = np.random.randint(0, 256, size=(50, 10304)).astype(float)
 
# Compute the error for every image in each group.
err_train = recon_error(X_train)
err_testA = recon_error(X_testA)
err_testB = recon_error(X_testB)
err_noise = recon_error(X_noise)
 
# Average error per group. The train error is far lower than the test errors because the PCA was fit on those exact images, so we do NOT use it to pick the threshold.
print("train:", err_train.mean())
print("testA:", err_testA.mean())
print("testB:", err_testB.mean())
print("noise:", err_noise.mean())
 
# Look at the spread of errors in each group (smallest, middle, 95th percentile, largest). This helps us choose the threshold.
for name, e in [("testA", err_testA), ("testB", err_testB), ("noise", err_noise)]:
    print(name, "min", e.min(), "median", np.median(e), "95th pct", np.percentile(e, 95), "max", e.max())
 
# The threshold: just above the biggest testA error and far below the smallest noise error. Because testA helped us pick it, testB is the fairer check (it has people the PCA never saw).
threshold = 600
 
# An image counts as a "face" if its error is below the threshold.
# np.mean of True/False gives the fraction classified as face.
print("testA classified as face:", np.mean(err_testA < threshold))
print("testB classified as face:", np.mean(err_testB < threshold))
print("noise classified as face:", np.mean(err_noise < threshold))
 
 
# 7. Task 2a (continued): real non-face images
# Noise is an easy non-face, so we also test real photos that come with
# scikit-image (a cameraman, coins, an astronaut, a cat, a coffee cup).
raw_images = [data.camera(), data.coins(), data.astronaut(), data.chelsea(), data.coffee()]
 
nonface_list = []
for im in raw_images:
    if im.ndim == 3:
        im = color.rgb2gray(im) # color to grayscale (0 to 1 range)
        im = im * 255 # match the 0 to 255 range of the faces
    # Resize to the same size as the face images (this squashes the shape).
    im = transform.resize(im, (112, 92), preserve_range=True) # height, width
    nonface_list.append(im.flatten()) # flatten, same as the faces
 
X_nonface = np.array(nonface_list)
err_nonface = recon_error(X_nonface)
print("non-face errors:", err_nonface)
print("classified as face:", np.mean(err_nonface < threshold))
 
 
# 8. Task 2b: face identification
# Goal: given a face photo, say WHICH of the 35 known people it is.
# Method: turn each image into eigenface weights (a short vector), then match each test image to the closest training image (1-nearest neighbor).
# We repeat this with different numbers of eigenfaces to see how many we need. We only test on testA, because testB people are not in the training set, so the classifier could never name them correctly.
k_list = [5, 10, 20, 50, 100, 200] # numbers of eigenfaces to try
acc_list = [] # accuracy for each k
 
for k_pc in k_list:
    # project images into eigenface space and keep only the top k_pc weights
    Z_train = pca_train.transform(X_train)[:, :k_pc]
    Z_testA = pca_train.transform(X_testA)[:, :k_pc]
 
    # 1-nearest neighbor: each test image gets the label of the single closest training image.
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(Z_train, y_train)
 
    pred = clf.predict(Z_testA) # predicted person for each test image
    acc = np.mean(pred == y_testA) # fraction predicted correctly
    acc_list.append(acc)
    print(f"k={k_pc}: identification accuracy = {acc}")
 
plt.plot(k_list, acc_list, marker="o")
plt.xlabel("Number of eigenfaces (k)")
plt.ylabel("Identification accuracy")
plt.title("Identification accuracy vs. k")
plt.show()
 
 
# 9. Look at the faces that were identified wrongly
# After the loop above, pred holds the results for k=200, so we re-run the classifier at one chosen k (here 50) to get predictions for that k.
k_pc = 50
Z_train = pca_train.transform(X_train)[:, :k_pc]
Z_testA = pca_train.transform(X_testA)[:, :k_pc]
clf = KNeighborsClassifier(n_neighbors=1)
clf.fit(Z_train, y_train)
pred = clf.predict(Z_testA)
 
# Positions of the test images whose predicted person is not the true person.
wrong = np.where(pred != y_testA)[0]
print("Number wrong:", len(wrong))
 
# One row per wrong image, three columns: the test image, the person it was mistaken for, and the real person.
fig, axes = plt.subplots(len(wrong), 3, figsize=(8, 3 * len(wrong)))
for row, i in enumerate(wrong):
    test_img = X_testA[i]
    # The pictures in the 2nd and 3rd columns are just the FIRST training image of each person (a quick visual reference).
    predicted_img = X_train[y_train == pred[i]][0] # the person it picked
    true_img = X_train[y_train == y_testA[i]][0] # the real person
 
    for col, (img, title) in enumerate([(test_img, "Test image"),
                                        (predicted_img, "Predicted"),
                                        (true_img, "True person")]):
        axes[row, col].imshow(img.reshape(112, 92), cmap="gray")
        axes[row, col].set_title(title)
        axes[row, col].axis("off")
 
# Save the figure as an image for the report (must come BEFORE plt.show(), because the figure is cleared once the window is closed).
plt.savefig("misclassified.png", dpi=150, bbox_inches="tight")
plt.show()
 
 
# 10. Bonus: Fisherfaces (PCA followed by LDA) at one setting
# Idea: PCA keeps the directions with the MOST variation, including things that have nothing to do with who the person is (expression, head tilt, glasses). 
# LDA uses the labels to find directions that push DIFFERENT people apart and pull photos of the SAME person together. 
# We run PCA first to shrink the data, because LDA cannot handle 10304 pixels with only 280 training images.
k_pca = 100 # how many eigenfaces (PCA components) to keep before LDA
 
# Step 1: PCA weights, keeping only the top k_pca eigenfaces.
Z_train = pca_train.transform(X_train)[:, :k_pca]
Z_testA = pca_train.transform(X_testA)[:, :k_pca]
 
# Step 2: LDA. With 35 people it can find at most 35 - 1 = 34 directions.
lda = LinearDiscriminantAnalysis(n_components=34)
lda.fit(Z_train, y_train) # LDA needs the labels (supervised)
F_train = lda.transform(Z_train) # "Fisherface" features for training images
F_testA = lda.transform(Z_testA) # same transform applied to test images
 
# Step 3: same 1-nearest-neighbor classifier as before, on the new features.
clf = KNeighborsClassifier(n_neighbors=1)
clf.fit(F_train, y_train)
pred_lda = clf.predict(F_testA)
print("Fisherfaces accuracy:", np.mean(pred_lda == y_testA))
 
 
# 11. Bonus: Fisherfaces vs. eigenfaces for several settings
# One value of k_pca is not enough to judge a method, so we try several and look at all of them (not just the best one).
k_pca_list = [20, 40, 60, 100, 150, 200]
acc_lda_list = [] # Fisherfaces accuracy for each k_pca
 
for k_pca in k_pca_list:
    Z_train = pca_train.transform(X_train)[:, :k_pca]
    Z_testA = pca_train.transform(X_testA)[:, :k_pca]
 
    # min(34, k_pca): LDA cannot use more directions than it has input dimensions, so for small k_pca (like 20) we cap it at k_pca.
    lda = LinearDiscriminantAnalysis(n_components=min(34, k_pca))
    lda.fit(Z_train, y_train)
    F_train = lda.transform(Z_train)
    F_testA = lda.transform(Z_testA)
 
    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(F_train, y_train)
    pred_lda = clf.predict(F_testA)
 
    acc = np.mean(pred_lda == y_testA)
    acc_lda_list.append(acc)
    print(f"k_pca={k_pca}: Fisherfaces accuracy = {acc}")
 
# Plot both methods on the same axes (blue = eigenfaces from section 8, orange = Fisherfaces from this section).
plt.plot(k_list, acc_list, marker="o", label="Eigenfaces + 1-NN")
plt.plot(k_pca_list, acc_lda_list, marker="o", label="Fisherfaces + 1-NN")
plt.xlabel("Number of PCA components (k)")
plt.ylabel("Identification accuracy")
plt.title("Eigenfaces vs. Fisherfaces")
plt.legend()
plt.savefig("comparison.png", dpi=150, bbox_inches="tight") # for the report
plt.show()
 