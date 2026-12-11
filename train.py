import os
import json
import kagglehub
import numpy as np
import tensorflow as tf
from keras import layers, models
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)


def localizar_carpeta_clases(base_path: str) -> dict[str, str]:
    """Busca las carpetas de clases de papa (early blight, late blight, healthy)."""
    candidatos = []
    for root, dirs, _ in os.walk(base_path):
        lower_dirs = {
            d.lower().replace("___", "_").replace("__", "_").replace(" ", "_"): os.path.join(root, d)
            for d in dirs
        }
        # Normalizamos nombres como 'potato_early_blight' -> 'early_blight'
        clases_norm = {}
        for k, ruta in lower_dirs.items():
            limpio = k.replace("potato_", "")
            if limpio in {"early_blight", "late_blight", "healthy"}:
                clases_norm[limpio] = ruta

        if len(clases_norm) >= 2:
            candidatos.append((len(clases_norm), clases_norm))

    if not candidatos:
        raise FileNotFoundError(f"No se encontraron carpetas de clases en: {base_path}")

    candidatos.sort(key=lambda x: x[0], reverse=True)
    return candidatos[0][1]


def cargar_rutas_y_etiquetas(mapa_clases: dict[str, str]):
    nombres_clases = sorted(mapa_clases.keys())
    label_to_idx = {nombre: idx for idx, nombre in enumerate(nombres_clases)}

    filepaths = []
    labels = []
    extensiones_validas = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    for nombre_clase in nombres_clases:
        carpeta = mapa_clases[nombre_clase]
        for fname in sorted(os.listdir(carpeta)):
            if fname.lower().endswith(extensiones_validas):
                filepaths.append(os.path.join(carpeta, fname))
                labels.append(label_to_idx[nombre_clase])

    return np.array(filepaths), np.array(labels, dtype=np.int32), nombres_clases


def crear_dataset(paths: np.ndarray, labels: np.ndarray, training: bool = False) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _cargar(p, y):
        raw = tf.io.read_file(p)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32)
        return img, y

    ds = ds.map(_cargar, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(buffer_size=min(len(paths), 2000), seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def construir_modelo(num_clases: int):
    data_augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.15),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_clases, activation="softmax", name="salida_multiclase")(x)

    model = models.Model(inputs, outputs, name="cnn_enfermedades_papa")
    return model, base_model


def main():
    print("1. Descargando dataset liviano de hojas de papa desde KaggleHub...")
    dataset_path = kagglehub.dataset_download("aarishasifkhan/plantvillage-potato-disease-dataset")
    print("Ruta descargada:", dataset_path)

    mapa_clases = localizar_carpeta_clases(dataset_path)
    filepaths, labels, nombres_clases = cargar_rutas_y_etiquetas(mapa_clases)
    num_clases = len(nombres_clases)

    print(f"Clases detectadas ({num_clases}): {nombres_clases}")
    print(f"Total de imágenes cargadas: {len(filepaths)}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        filepaths, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    train_ds = crear_dataset(X_train, y_train, training=True)
    val_ds = crear_dataset(X_val, y_val, training=False)
    test_ds = crear_dataset(X_test, y_test, training=False)

    model, base_model = construir_modelo(num_clases)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
    ]

    print("\n2. Entrenamiento Fase 1 (Transfer Learning)...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=callbacks)

    print("\n3. Entrenamiento Fase 2 (Fine-Tuning)...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=callbacks)

    print("\n4. Evaluando en Test...")
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    acc_test = float(accuracy_score(y_test, y_pred))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred).tolist()
    reporte_str = classification_report(y_test, y_pred, target_names=nombres_clases, digits=4)

    print(f"Accuracy en Test : {acc_test * 100:.2f}%")
    print(f"F1-Score (Macro) : {f1_macro * 100:.2f}%")
    print("\nReporte de Clasificación:\n", reporte_str)
    print("Matriz de Confusión:\n", np.array(cm))

    modelo_path = os.path.join(ARTIFACT_DIR, "modelo_cultivos.keras")
    clases_path = os.path.join(ARTIFACT_DIR, "clases.json")
    metricas_path = os.path.join(ARTIFACT_DIR, "metricas_test.json")

    model.save(modelo_path)
    with open(clases_path, "w", encoding="utf-8") as f:
        json.dump(nombres_clases, f, ensure_ascii=False, indent=2)

    with open(metricas_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy_test": acc_test,
                "f1_macro_test": f1_macro,
                "confusion_matrix": cm,
                "classes": nombres_clases,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nListo. Artefactos guardados en '{ARTIFACT_DIR}/'.")


if __name__ == "__main__":
    main()
