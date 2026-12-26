import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
import torch
from torchvision import models, transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def build_backbone(device: str):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    return model, weights


def build_preprocess(weights, grayscale: bool):
    steps = []
    if grayscale:
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps.extend([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(steps)


def extract_embedding(img_path: Path, model, preprocess, device: str):
    try:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        print(f"[WARN] ข้ามไฟล์เสีย: {img_path} ({exc})")
        return None

    x = preprocess(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(x).squeeze(0).cpu().numpy()
    norm = np.linalg.norm(emb) + 1e-12
    return emb / norm


def load_dataset(dataset_dir: Path, model, preprocess, device: str):
    X, y, files = [], [], []
    if not dataset_dir.exists():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ dataset: {dataset_dir}")

    for hero_dir in sorted(dataset_dir.iterdir()):
        if not hero_dir.is_dir() or hero_dir.name.startswith("."):
            continue
        for img_path in sorted(hero_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            emb = extract_embedding(img_path, model, preprocess, device)
            if emb is not None:
                X.append(emb)
                y.append(hero_dir.name)
                files.append(f"{hero_dir.name}/{img_path.name}")

    if not X:
        raise RuntimeError("ไม่พบภาพที่ใช้งานได้ใน dataset/")
    return np.array(X), y, files


def run_experiment(
    project_dir: Path,
    model,
    weights,
    device: str,
    grayscale: bool = False,
    n_neighbors: int = 1,
):
    mode_name = "grayscale" if grayscale else "rgb"
    preprocess = build_preprocess(weights, grayscale=grayscale)

    X_train, y_train, train_files = load_dataset(
        project_dir / "dataset", model, preprocess, device
    )
    k = min(n_neighbors, len(X_train))
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    knn.fit(X_train, y_train)

    test_dir = project_dir / "test_skins"
    rows = []
    if test_dir.exists():
        for img_path in sorted(test_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            emb = extract_embedding(img_path, model, preprocess, device)
            if emb is None:
                continue

            query = emb.reshape(1, -1)
            pred = knn.predict(query)[0]
            dists, idxs = knn.kneighbors(query, n_neighbors=min(3, len(X_train)))

            top_matches = [
                {
                    "file": train_files[i],
                    "hero": y_train[i],
                    "cosine_distance": round(float(d), 4),
                }
                for d, i in zip(dists[0], idxs[0])
            ]

            rows.append({
                "mode": mode_name,
                "test_file": img_path.name,
                "predicted_hero": pred,
                "top1_distance": top_matches[0]["cosine_distance"],
                "top3_json": json.dumps(top_matches, ensure_ascii=False),
            })

            print(f"[{mode_name.upper()}] {img_path.name} -> {pred}")
            for m in top_matches:
                print(
                    f"   ใกล้ {m['file']} ({m['hero']}) | dist={m['cosine_distance']:.4f}"
                )

    outputs_dir = project_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    out_csv = outputs_dir / f"predictions_{mode_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "mode",
                "test_file",
                "predicted_hero",
                "top1_distance",
                "top3_json",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"บันทึกผลไว้ที่: {out_csv}\n")


def plot_confusion_pair(rgb_df: pd.DataFrame, gray_df: pd.DataFrame, out_path: Path):
    """ต้องมีคอลัมน์ true_hero และ predicted_hero ในทั้งสองไฟล์"""
    if "true_hero" not in rgb_df.columns or "true_hero" not in gray_df.columns:
        print("[SKIP] ยังไม่มีคอลัมน์ true_hero จึงข้าม Confusion Matrix")
        return

    rgb_valid = rgb_df.dropna(subset=["true_hero", "predicted_hero"]).copy()
    gray_valid = gray_df.dropna(subset=["true_hero", "predicted_hero"]).copy()
    if rgb_valid.empty or gray_valid.empty:
        print("[SKIP] ไม่มีแถวที่มี ground truth ครบ จึงข้าม Confusion Matrix")
        return

    labels = sorted(
        set(rgb_valid["true_hero"])
        | set(rgb_valid["predicted_hero"])
        | set(gray_valid["true_hero"])
        | set(gray_valid["predicted_hero"])
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, df, title in [
        (axes[0], rgb_valid, "RGB"),
        (axes[1], gray_valid, "Grayscale"),
    ]:
        cm = (
            confusion_matrix(
                df["true_hero"], df["predicted_hero"], labels=labels, normalize="true"
            )
            * 100
        )
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(f"{title} Confusion Matrix\nRow-normalized (%)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_yticklabels(labels)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                color = "white" if val >= 55 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=9)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Actual class (%)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"บันทึก Confusion Matrix ที่: {out_path}")


def plot_distance_comparison(rgb_df: pd.DataFrame, gray_df: pd.DataFrame, out_path: Path):
    merged = rgb_df.merge(gray_df, on="test_file", suffixes=("_rgb", "_gray"))
    if merged.empty:
        print("[SKIP] ไม่พบไฟล์ที่ตรงกันระหว่าง RGB และ Grayscale")
        return

    x = np.arange(len(merged))
    w = 0.26 if len(merged) == 1 else 0.36
    fig_w = 6.5 if len(merged) == 1 else max(9, len(merged) * 1.5)

    fig, ax = plt.subplots(figsize=(fig_w, 4.5))
    b1 = ax.bar(x - w / 2, merged["top1_distance_rgb"], width=w, label="RGB")
    b2 = ax.bar(x + w / 2, merged["top1_distance_gray"], width=w, label="Grayscale")
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(merged["test_file"], rotation=20, ha="right")
    ax.set_xlim(-0.7, len(merged) - 0.3)
    ymax = max(merged["top1_distance_rgb"].max(), merged["top1_distance_gray"].max())
    ax.set_ylim(0, ymax * 1.2)
    ax.set_ylabel("Top-1 Cosine Distance (lower = closer)")
    ax.set_title("RoV Skin KNN: RGB vs Grayscale Distance")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"บันทึกกราฟระยะทางที่: {out_path}")


def save_summary_markdown(rgb_df: pd.DataFrame, gray_df: pd.DataFrame, out_path: Path):
    merged = rgb_df.merge(gray_df, on="test_file", suffixes=("_rgb", "_gray"))
    lines = [
        "| test_file | RGB pred | RGB dist | Grayscale pred | Grayscale dist |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in merged.iterrows():
        lines.append(
            f"| {r['test_file']} | {r['predicted_hero_rgb']} | {r['top1_distance_rgb']:.4f} "
            f"| {r['predicted_hero_gray']} | {r['top1_distance_gray']:.4f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"บันทึกตารางสรุปที่: {out_path}")


def evaluate_outputs(outputs_dir: Path):
    rgb_path = outputs_dir / "predictions_rgb.csv"
    gray_path = outputs_dir / "predictions_grayscale.csv"
    if not rgb_path.exists() or not gray_path.exists():
        print("[SKIP] ไม่พบไฟล์ predictions CSV สำหรับสร้างกราฟ")
        return

    rgb_df = pd.read_csv(rgb_path)
    gray_df = pd.read_csv(gray_path)

    gt_path = outputs_dir / "ground_truth.csv"
    if gt_path.exists():
        gt_df = pd.read_csv(gt_path)
        rgb_df = rgb_df.merge(gt_df, on="test_file", how="left")
        gray_df = gray_df.merge(gt_df, on="test_file", how="left")

    plot_distance_comparison(rgb_df, gray_df, outputs_dir / "rgb_vs_grayscale_distance.png")
    plot_confusion_pair(rgb_df, gray_df, outputs_dir / "skin_confusion_matrices.png")
    save_summary_markdown(rgb_df, gray_df, outputs_dir / "summary_table.md")


def main():
    project_dir = Path(__file__).resolve().parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, weights = build_backbone(device)

    run_experiment(project_dir, model, weights, device, grayscale=False, n_neighbors=1)
    run_experiment(project_dir, model, weights, device, grayscale=True, n_neighbors=1)
    evaluate_outputs(project_dir / "outputs")


if __name__ == "__main__":
    main()