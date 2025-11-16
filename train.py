import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.datasets import cifar10

from models.lenet import build_lenet
from models.minivgg import build_minivgg
from models.custom_model import build_custom

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_train, x_test = x_train/255.0, x_test/255.0

models_dict = {
    "lenet": build_lenet(),
    "minivgg": build_minivgg(),
    "custom": build_custom(),
}

for name, model in models_dict.items():
    print(f"\nTreinando modelo: {name}")

    model.compile(
        optimizer=optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.2)
    model.save(f"{name}.h5")

    print(f"Modelo {name} salvo!\n")
