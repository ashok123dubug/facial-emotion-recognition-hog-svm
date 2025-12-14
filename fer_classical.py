import os
import cv2
import glob
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    hinge_loss,
)

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def list_images(root: str, exts=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    return files

def load_haar_cascade():
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade. Check OpenCV installation.")
    return face_cascade

def detect_and_crop_face(gray_img: np.ndarray, face_cascade, padding: float = 0.15):
    faces = face_cascade.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

    pad_w = int(w * padding)
    pad_h = int(h * padding)
    x0 = max(0, x - pad_w)
    y0 = max(0, y - pad_h)
    x1 = min(gray_img.shape[1], x + w + pad_w)
    y1 = min(gray_img.shape[0], y + h + pad_h)
    return gray_img[y0:y1, x0:x1]

def preprocess_image(path: str, face_cascade, out_size: int = 48):
    bgr = cv2.imread(path)
    if bgr is None:
        return None, False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    face = detect_and_crop_face(gray, face_cascade)
    used_face = True
    if face is None:
        face = gray
        used_face = False

    face = cv2.resize(face, (out_size, out_size), interpolation=cv2.INTER_AREA)
    face = face.astype(np.float32) / 255.0
    return face, used_face

def augment_image(img: np.ndarray):
    aug_imgs = []
    aug_imgs.append(cv2.flip(img, 1))

    angle = random.uniform(-10, 10)
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    aug_imgs.append(rot)

    factor = random.uniform(0.85, 1.15)
    bright = np.clip(img * factor, 0.0, 1.0)
    aug_imgs.append(bright.astype(np.float32))
    return aug_imgs

def augment_training_set(X_train, y_train, per_image_aug: int = 2):
    X_aug = [x for x in X_train]
    y_aug = [y for y in y_train]
    for x, y in zip(X_train, y_train):
        augs = augment_image(x)
        random.shuffle(augs)
        for i in range(min(per_image_aug, len(augs))):
            X_aug.append(augs[i])
            y_aug.append(y)
    return np.array(X_aug), np.array(y_aug)

def hog_features(imgs: np.ndarray,
                 pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2),
                 orientations=9):
    feats = []
    for img in imgs:
        f = hog(
            img,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            transform_sqrt=True,
            feature_vector=True
        )
        feats.append(f)
    return np.array(feats, dtype=np.float32)

def save_confusion_matrix(y_true, y_pred, labels, out_path: str, title: str):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_learning_curves(estimator, X, y, out_path: str, title: str):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator,
        X, y,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        train_sizes=np.linspace(0.2, 1.0, 5),
        shuffle=True,
        random_state=42
    )
    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)

    fig = plt.figure(figsize=(7, 5))
    plt.plot(train_sizes, train_mean, marker="o", label="Training accuracy")
    plt.plot(train_sizes, test_mean, marker="o", label="Testing accuracy")
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_hinge_loss_curve(best_model, X_train, y_train, X_test, y_test, out_path: str, title: str):
    params = best_model.get_params()
    best_C = params.get("clf__C", 1.0)
    best_gamma = params.get("clf__gamma", "scale")

    Cs = sorted(set([best_C / 10, best_C / 3, best_C, best_C * 3, best_C * 10]))
    Cs = [c for c in Cs if c > 0]

    classes = np.unique(np.concatenate([y_train, y_test]))
    class_to_int = {c: i for i, c in enumerate(classes)}
    ytr = np.array([class_to_int[v] for v in y_train])
    yte = np.array([class_to_int[v] for v in y_test])

    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    for C in Cs:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=C,
                gamma=best_gamma,
                class_weight="balanced",
                probability=False,
                random_state=42
            ))
        ])
        model.fit(X_train, y_train)
        df_train = model.decision_function(X_train)
        df_test = model.decision_function(X_test)

        tr_loss = hinge_loss(ytr, df_train, labels=list(range(len(classes))))
        te_loss = hinge_loss(yte, df_test, labels=list(range(len(classes))))

        train_losses.append(tr_loss)
        test_losses.append(te_loss)

        train_accs.append(accuracy_score(y_train, model.predict(X_train)))
        test_accs.append(accuracy_score(y_test, model.predict(X_test)))

    fig = plt.figure(figsize=(7, 5))
    plt.plot(Cs, train_losses, marker="o", label="Training hinge loss")
    plt.plot(Cs, test_losses, marker="o", label="Testing hinge loss")
    plt.xscale("log")
    plt.title(title)
    plt.xlabel("C (log scale)")
    plt.ylabel("Hinge loss")
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

    fig2 = plt.figure(figsize=(7, 5))
    plt.plot(Cs, train_accs, marker="o", label="Training accuracy")
    plt.plot(Cs, test_accs, marker="o", label="Testing accuracy")
    plt.xscale("log")
    plt.title(title.replace("Loss", "Accuracy"))
    plt.xlabel("C (log scale)")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path.replace(".png", "_accuracy.png"), dpi=200)
    plt.close(fig2)

def save_three_predictions(images, true_labels, pred_labels, out_path: str):
    n = len(images)
    idxs = list(range(n))
    random.shuffle(idxs)

    chosen = []
    used_preds = set()
    for i in idxs:
        p = pred_labels[i]
        if p not in used_preds:
            chosen.append(i)
            used_preds.add(p)
        if len(chosen) == 3:
            break

    if len(chosen) < 3:
        chosen = idxs[:3]

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, i in zip(axes, chosen):
        ax.imshow(images[i], cmap="gray")
        ax.axis("off")
        ax.set_title(f"True: {true_labels[i]}\nPred: {pred_labels[i]}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

def load_dataset_from_folders(dataset_root: str, labels: list, out_size: int = 48):
    face_cascade = load_haar_cascade()
    X, y = [], []
    face_used_count = 0
    total = 0

    for lab in labels:
        folder = os.path.join(dataset_root, lab)
        if not os.path.isdir(folder):
            print(f"[WARN] Missing folder for label '{lab}': {folder}")
            continue
        for img_path in list_images(folder):
            total += 1
            img, used_face = preprocess_image(img_path, face_cascade, out_size=out_size)
            if img is None:
                continue
            if used_face:
                face_used_count += 1
            X.append(img)
            y.append(lab)

    if len(X) == 0:
        raise RuntimeError(f"No images loaded from {dataset_root}. Check folder structure and file types.")

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print(f"[INFO] Loaded {len(X)} images from {dataset_root}")
    print(f"[INFO] Face detection succeeded on {face_used_count}/{total} images ({(face_used_count/max(total,1))*100:.1f}%)")
    return X, y

def train_and_evaluate(dataset_root: str, results_dir: str, dataset_name: str,
                       labels: list, out_size: int = 48,
                       do_augmentation: bool = True, per_image_aug: int = 2):

    ensure_dir(results_dir)

    X_img, y = load_dataset_from_folders(dataset_root, labels=labels, out_size=out_size)

    X_train_img, X_test_img, y_train, y_test = train_test_split(
        X_img, y, test_size=0.2, stratify=y, random_state=42
    )

    if do_augmentation:
        X_train_img, y_train = augment_training_set(X_train_img, y_train, per_image_aug=per_image_aug)
        print(f"[INFO] After augmentation: train samples = {len(X_train_img)}")

    print("[INFO] Extracting HOG features...")
    X_train = hog_features(X_train_img)
    X_test = hog_features(X_test_img)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=42))
    ])

    param_grid = {
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", 0.01, 0.001, 0.0001]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("[INFO] GridSearchCV for SVM...")
    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )
    gs.fit(X_train, y_train)

    best_model = gs.best_estimator_
    print(f"[INFO] Best params: {gs.best_params_}")
    print(f"[INFO] Best CV accuracy: {gs.best_score_:.4f}")

    y_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)

    print(f"\n===== {dataset_name} TEST RESULTS =====")
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", report)

    with open(os.path.join(results_dir, f"{dataset_name}_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Best Params: {gs.best_params_}\n")
        f.write(f"Best CV Accuracy: {gs.best_score_:.4f}\n")
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write(report)

    used_labels = [lab for lab in labels if lab in np.unique(y)]
    save_confusion_matrix(
        y_true=y_test,
        y_pred=y_pred,
        labels=used_labels,
        out_path=os.path.join(results_dir, f"{dataset_name}_confusion_matrix.png"),
        title=f"{dataset_name} - Confusion Matrix (HOG + SVM)"
    )

    plot_learning_curves(
        estimator=best_model,
        X=np.vstack([X_train, X_test]),
        y=np.concatenate([y_train, y_test]),
        out_path=os.path.join(results_dir, f"{dataset_name}_accuracy_learning_curve.png"),
        title=f"{dataset_name} - Accuracy Learning Curve"
    )

    plot_hinge_loss_curve(
        best_model=best_model,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        out_path=os.path.join(results_dir, f"{dataset_name}_hinge_loss_curve.png"),
        title=f"{dataset_name} - Loss Curve (Hinge Loss vs C)"
    )

    save_three_predictions(
        images=X_test_img,
        true_labels=y_test,
        pred_labels=y_pred,
        out_path=os.path.join(results_dir, f"{dataset_name}_three_predictions.png")
    )

    print(f"\n[INFO] Saved outputs to: {results_dir}")

def main():
    parser = argparse.ArgumentParser(description="Classical FER: HOG + SVM (no deep learning)")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default="DATASET")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--img_size", type=int, default=48)
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--aug_per_image", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    labels = ["neutral", "angry", "happy", "surprise", "sad", "fear"]

    train_and_evaluate(
        dataset_root=args.dataset_root,
        results_dir=args.results_dir,
        dataset_name=args.dataset_name,
        labels=labels,
        out_size=args.img_size,
        do_augmentation=(not args.no_aug),
        per_image_aug=args.aug_per_image
    )

if __name__ == "__main__":
    main()
