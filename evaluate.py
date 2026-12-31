import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.preprocessing.image import ImageDataGenerator

MODEL_PATH = Path("models/plant_disease_model.keras")
TEST_DIR = Path("dataset/split/test")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the model first: python train.py")
    model = tf.keras.models.load_model(MODEL_PATH)

    with open("models/class_names.json", encoding="utf-8") as f:
        class_names = json.load(f)

    generator = ImageDataGenerator().flow_from_directory(
        TEST_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False, classes=class_names
    )
    loss, accuracy = model.evaluate(generator, verbose=1)
    probabilities = model.predict(generator, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = generator.classes

    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.45),
                                    max(8, len(class_names) * 0.40)))
    display.plot(ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
    plt.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    plt.savefig("outputs/confusion_matrix.png", dpi=200)
    print("Confusion matrix saved to outputs/confusion_matrix.png")

if __name__ == "__main__":
    main()
