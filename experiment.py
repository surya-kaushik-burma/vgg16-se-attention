"""Recovered and reformatted from the Fall 2026 VGG16 SE experiment report."""
from pathlib import Path
import csv
import gc
import tarfile
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions

SEED = 42
TRAIN_PER_CLASS, VAL_PER_CLASS = 30, 12
EPOCHS, BATCH_SIZE = 2, 8
LEARNING_RATE = 5e-4
OUT = Path("assignment3_results")
CLASSES = {
    "n01440764": "tench", "n02102040": "English springer",
    "n02979186": "cassette player", "n03000684": "chain saw",
    "n03028079": "church", "n03394916": "French horn",
    "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888257": "parachute",
}
WNIDS = sorted(CLASSES)
POSITIONS = [
    ("input", "block1_conv1", "Before conv1-1"),
    ("pool1", "block2_conv1", "After pool1"),
    ("pool2", "block3_conv1", "After pool2"),
    ("pool3", "block4_conv1", "After pool3"),
    ("pool4", "block5_conv1", "After pool4"),
    ("pool5", "flatten", "After pool5"),
]

def get_data():
    url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
    archive = Path(tf.keras.utils.get_file(fname="imagenette2-160.tgz", origin=url,
                                          cache_subdir="datasets"))
    root = archive.parent / "imagenette2-160"
    if not (root / "train").is_dir() or not (root / "val").is_dir():
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(path=archive.parent, filter="data")
    if not (root / "train").is_dir() or not (root / "val").is_dir():
        raise FileNotFoundError(root)
    return root

def sample_files(root, split, per_class, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for label, wnid in enumerate(WNIDS):
        files = sorted((root / split / wnid).glob("*.JPEG"))
        if len(files) < per_class:
            raise ValueError(f"{split}/{wnid} has only {len(files)} images")
        for j in rng.choice(len(files), per_class, replace=False):
            samples.append((str(files[j]), label))
    rng.shuffle(samples)
    return samples

def load_image(filename, label):
    pixels = tf.io.decode_jpeg(tf.io.read_file(filename), channels=3)
    pixels = tf.image.resize(pixels, (224, 224), antialias=True)
    return preprocess_input(tf.cast(pixels, tf.float32)), label

def make_dataset(samples, shuffle=False):
    paths = [p for p, _ in samples]
    labels = np.array([y for _, y in samples], "int32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(len(samples), seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def imagenet_ids():
    entries = decode_predictions(np.eye(1000, dtype="float32"), top=1)
    dictionary = {entry[0][0]: i for i, entry in enumerate(entries)}
    return np.array([dictionary[wnid] for wnid in WNIDS], dtype="int32")

class SE(layers.Layer):
    """Channel attention with near-identity initialized gates."""
    def build(self, shape):
        self.channels = int(shape[-1])
        self.gap = layers.GlobalAveragePooling2D()
        self.reduce = layers.Dense(max(self.channels // 16, 4), activation="relu")
        self.expand = layers.Dense(self.channels, activation="sigmoid",
                                   kernel_initializer="zeros",
                                   bias_initializer=tf.keras.initializers.Constant(3.0))
        super().build(shape)

    def call(self, x):
        weights = self.expand(self.reduce(self.gap(x)))
        return x * tf.reshape(weights, (-1, 1, 1, self.channels))

def select_ten(p1000, indices):
    p = tf.gather(p1000, indices, axis=-1)
    return p / (tf.reduce_sum(p, axis=-1, keepdims=True) + 1e-10)

def make_variant(vgg, key, before_name, indices):
    image = layers.Input((224, 224, 3), name="image_" + key)
    x = image
    before, after = None, None
    for layer in vgg.layers[1:]:
        if layer.name == before_name:
            before = x
            x = SE(name="se_" + key)(x)
            after = x
        x = layer(x)
    if before is None:
        raise ValueError("Missing insertion point: " + before_name)
    full = Model(image, x)
    conditional = layers.Lambda(lambda scores: select_ten(scores, indices),
                                output_shape=(10,))(x)
    training = Model(image, conditional)
    probe = Model(image, [before, after])
    trainable = int(sum(np.prod(w.shape) for w in training.trainable_weights))
    if trainable < 1:
        raise RuntimeError("SE weights were not trainable")
    return training, full, probe, trainable

def evaluate(p1000, labels, indices):
    raw = float(np.mean(p1000.argmax(1) == indices[labels]))
    selected = p1000[:, indices]
    norm = selected / np.maximum(selected.sum(1, keepdims=True), 1e-10)
    ten_way = float(np.mean(norm.argmax(1) == labels))
    loss = float(-np.mean(np.log(np.maximum(norm[np.arange(len(labels)), labels], 1e-10))))
    return raw, ten_way, loss

def plot_features(probe, rgb_samples, x_samples, name):
    raw_maps, after_maps = probe.predict(x_samples, batch_size=2, verbose=0)
    fig, axes = plt.subplots(4, 3, figsize=(10, 11.5))
    for i, (rgb, original, changed) in enumerate(zip(rgb_samples, raw_maps, after_maps)):
        old = np.mean(np.abs(original), axis=-1)
        new = np.mean(np.abs(changed), axis=-1)
        common_max = max(old.max(), new.max(), 1e-8)
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title("Input image")
        axes[i, 1].imshow(old, cmap="viridis", vmin=0, vmax=common_max)
        axes[i, 1].set_title("Before SE")
        axes[i, 2].imshow(new, cmap="viridis", vmin=0, vmax=common_max)
        axes[i, 2].set_title("After SE (same color scale)")
        for a in axes[i]:
            a.axis("off")
    fig.suptitle("Feature-map comparison: " + name + "\nMean absolute channel activation")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(OUT / ("feature_maps_" + name + ".png"), dpi=150)
    plt.close(fig)

def csv_write(filename, records):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

def plot_accuracy(rows):
    names = [r["position"] for r in rows]
    arr = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ax.bar(arr-.18, [100*r["raw_1000_top1"] for r in rows], .36, label="Raw 1000-way")
    ax.bar(arr+.18, [100*r["conditional_10_top1"] for r in rows], .36, label="Conditional 10-way")
    ax.set_xticks(arr, names)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Validation accuracy (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_comparison.png", dpi=170)
    plt.close(fig)

def run_experiment():
    OUT.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    print("TensorFlow:", tf.__version__, "GPU:", tf.config.list_physical_devices("GPU"))
    root = get_data()
    train_files = sample_files(root, "train", TRAIN_PER_CLASS, SEED)
    val_files = sample_files(root, "val", VAL_PER_CLASS, SEED+1)
    train_ds = make_dataset(train_files, shuffle=True)
    validation_ds = make_dataset(val_files)
    val_images = validation_ds.map(lambda x, y: x)
    labels = np.array([y for _, y in val_files], dtype="int32")
    vgg = VGG16(weights="imagenet", include_top=True)
    vgg.trainable = False
    vgg.summary()
    summary_text = []
    vgg.summary(print_fn=lambda line, **kw: summary_text.append(line))
    (OUT / "vgg16_model_summary.txt").write_text("\n".join(summary_text), encoding="utf-8")
    ids = imagenet_ids()
    base = vgg.predict(val_images, verbose=1)
    raw, cond, ce = evaluate(base, labels, ids)
    rows = [dict(position="baseline", location="No attention", trainable_SE_params=0,
                 epochs=0, seconds=0.0, raw_1000_top1=raw, conditional_10_top1=cond,
                 loss_10way=ce)]
    chosen = [next((p,y) for p,y in val_files if y == cl) for cl in range(4)]
    rgb = [np.asarray(Image.open(p).convert("RGB").resize((224,224))) for p,_ in chosen]
    x = preprocess_input(np.stack(rgb).astype("float32"))
    idx = [val_files.index(row) for row in chosen]
    details = []
    def record_predictions(name, probs):
        for i, (path, label) in enumerate(chosen):
            prediction = decode_predictions(probs[idx[i]:idx[i]+1], top=1)[0][0]
            details.append(dict(position=name, image=Path(path).name,
                                correct_class=CLASSES[WNIDS[label]], top1_label=prediction[1],
                                top1_score=float(prediction[2]),
                                true_class_1000_score=float(probs[idx[i], ids[label]])))
    record_predictions("baseline", base)
    for name, insert_before, caption in POSITIONS:
        training, full, probe, n_params = make_variant(vgg, name, insert_before, ids)
        training.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                         loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
        start = time.time()
        training.fit(train_ds, validation_data=validation_ds, epochs=EPOCHS, verbose=2)
        seconds = round(time.time()-start, 1)
        probs = full.predict(val_images, verbose=1)
        raw, cond, ce = evaluate(probs, labels, ids)
        rows.append(dict(position=name, location=caption, trainable_SE_params=n_params,
                         epochs=EPOCHS, seconds=seconds, raw_1000_top1=raw,
                         conditional_10_top1=cond, loss_10way=ce))
        plot_features(probe, rgb, x, name)
        record_predictions(name, probs)
        del training, full, probe
        gc.collect()
    fig, axes = plt.subplots(4, 2, figsize=(10,11))
    for i,(path,label) in enumerate(chosen):
        axes[i,0].imshow(rgb[i]); axes[i,0].axis("off")
        axes[i,0].set_title("True class: " + CLASSES[WNIDS[label]])
        lines = [f"{r['position']}: {r['top1_label']} ({r['top1_score']:.1%})"
                 for r in details if r["image"] == Path(path).name]
        axes[i,1].text(0,.98,"\n".join(lines), va="top", fontsize=9)
        axes[i,1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "four_image_predictions.png", dpi=155)
    plt.close(fig)
    csv_write("comparison_by_position.csv", rows)
    csv_write("four_image_predictions.csv", details)
    plot_accuracy(rows)
    return rows

if __name__ == "__main__":
    run_experiment()
