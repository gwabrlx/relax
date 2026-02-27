import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

# -------------------------------
# Fake Model That Always Predicts "relax"
# -------------------------------

# Create a simple dummy model
model = Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Lambda(lambda x: tf.zeros((tf.shape(x)[0], 5)))  # 5 classes
])

# -------------------------------
# Export to TFLite
# -------------------------------
print("🔹 Creating always-relax model...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("image_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Model created! It will always predict index 0.")