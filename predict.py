import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model('deepfake_model.keras')

img = image.load_img('test.jpg', target_size=(128,128))
img_array = image.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

# Same class order as training (dataset/train/Fake, dataset/train/Real): Fake=0, Real=1.
# Sigmoid output is P(Real).
p_real = float(prediction[0][0])

if p_real > 0.5:
    print(f"Real Image ✅ (P(real): {p_real:.2f})")
else:
    print(f"Fake Image ❌ (P(fake): {1 - p_real:.2f})")