import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from sklearn.metrics import classification_report
from utils import plot_confusion_matrix

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_test = x_test/255.0

models = ["lenet.h5", "minivgg.h5", "custom.h5"]

for m in models:
    print("\nAvaliando:", m)
    model = tf.keras.models.load_model(m)

    preds = model.predict(x_test)
    y_pred = preds.argmax(axis=1)
    y_true = y_test.flatten()

    print(classification_report(y_true, y_pred))

    plot_confusion_matrix(y_true, y_pred, f"Matriz - {m}", f"cm_{m}.png")
