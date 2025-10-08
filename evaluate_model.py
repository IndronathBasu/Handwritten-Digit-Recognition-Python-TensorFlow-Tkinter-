# evaluate_model.py
import tensorflow as tf

MODEL_PATH = "mnist_cnn_model.keras"

def evaluate_model():
    # Load test data
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    # Load saved model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"\n📈 Test Accuracy: {test_acc * 100:.2f}%")
    print(f"📉 Test Loss: {test_loss:.4f}")

if __name__ == "__main__":
    evaluate_model()
