import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
HEAD_EPOCHS = 10
FINE_TUNE_EPOCHS = 10
DATA_DIR = Path("dataset/split")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def main():
    train_dir = DATA_DIR / "train"
    valid_dir = DATA_DIR / "valid"
    if not train_dir.exists() or not valid_dir.exists():
        raise FileNotFoundError("Run: python split_dataset.py before training.")

    train_datagen = ImageDataGenerator(
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.10,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=(0.8, 1.2)
    )
    eval_datagen = ImageDataGenerator()

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=True
    )
    valid_gen = eval_datagen.flow_from_directory(
        valid_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False
    )

    num_classes = train_gen.num_classes
    if num_classes < 2:
        raise ValueError("At least two disease classes are required.")
    if train_gen.class_indices != valid_gen.class_indices:
        raise ValueError("Training and validation class folders do not match.")

    class_names = [name for name, index in
                   sorted(train_gen.class_indices.items(), key=lambda item: item[1])]
    with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    # EfficientNetB0 includes its own input rescaling; provide RGB pixels in [0, 255].
    base = EfficientNetB0(
        weights="imagenet", include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.30)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "plant_disease_model.keras",
            monitor="val_accuracy", save_best_only=True
        )
    ]

    print("\nStage 1: Training classification head")
    model.fit(
        train_gen, validation_data=valid_gen, epochs=HEAD_EPOCHS,
        callbacks=callbacks
    )

    print("\nStage 2: Fine-tuning top layers of EfficientNetB0")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.fit(
        train_gen, validation_data=valid_gen, epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks
    )

    # Save the final model; checkpoint above also retains the best validation model.
    model.save(MODEL_DIR / "plant_disease_model.keras")
    print("\nTraining complete. Model saved in models/plant_disease_model.keras")

if __name__ == "__main__":
    main()
