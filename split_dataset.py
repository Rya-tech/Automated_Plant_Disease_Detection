import random
import shutil
from pathlib import Path

SOURCE = Path("dataset/original")
DEST = Path("dataset/split")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(
            "Put the extracted PlantVillage class folders inside dataset/original"
        )

    # A class folder is any directory containing images directly.
    class_dirs = [
        p for p in SOURCE.rglob("*")
        if p.is_dir() and any(
            f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS for f in p.iterdir()
        )
    ]
    if not class_dirs:
        raise RuntimeError(
            f"No class folders with images found in {SOURCE.resolve()}. "
            "Check that PlantVillage has been extracted."
        )

    random.seed(SEED)
    if DEST.exists():
        shutil.rmtree(DEST)

    total = 0
    for class_dir in sorted(class_dirs):
        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        random.shuffle(images)
        n = len(images)
        if n < 3:
            print(f"Skipping {class_dir.name}: fewer than 3 images")
            continue

        n_train = max(1, int(n * TRAIN_RATIO))
        n_valid = max(1, int(n * VALID_RATIO))
        if n_train + n_valid >= n:
            n_train = n - 2
            n_valid = 1

        splits = {
            "train": images[:n_train],
            "valid": images[n_train:n_train + n_valid],
            "test": images[n_train + n_valid:]
        }

        for split_name, split_images in splits.items():
            target = DEST / split_name / class_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for image in split_images:
                shutil.copy2(image, target / image.name)

        total += n
        print(
            f"{class_dir.name}: train={len(splits['train'])}, "
            f"valid={len(splits['valid'])}, test={len(splits['test'])}"
        )

    print(f"\nFinished. Total images processed: {total}")
    print(f"Split folders created at: {DEST.resolve()}")

if __name__ == "__main__":
    main()
