import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from drawapp import DrawApp


def main():
    # Načtení dat
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Tvar (N, 28, 28, 1) a normalizace do rozsahu 0.0-1.0
    X_train = X_train.reshape((-1, 28, 28, 1)).astype("float32") / 255
    X_test = X_test.reshape((-1, 28, 28, 1)).astype("float32") / 255

    # One-hot encoding výstupů
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    # Architektura sítě
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # Augmentace: aktivní jen při tréninku, při predikci se vypíná
        layers.RandomRotation(0.08),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1),

        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    # Kompilace modelu
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Trénink
    model.fit(X_train, y_train, epochs=12, batch_size=64, validation_split=0.1)

    # Vyhodnocení
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Testovací přesnost: {test_acc:.4f}")

    DrawApp(model)


if __name__ == "__main__":
    main()
