import os
from PIL import Image
from tensorflow.keras.datasets import fashion_mnist

# Load dataset
(x_train, _), (x_test, _) = fashion_mnist.load_data()

base_dir = "fashion_dataset"

# Create folders
os.makedirs(os.path.join(base_dir, "train"), exist_ok=True)
os.makedirs(os.path.join(base_dir, "test"), exist_ok=True)

# Save train images
for i, img_array in enumerate(x_train):
    img = Image.fromarray(img_array)
    img.save(os.path.join(base_dir, "train", f"{i}.png"))

# Save test images
for i, img_array in enumerate(x_test):
    img = Image.fromarray(img_array)
    img.save(os.path.join(base_dir, "test", f"{i}.png"))

print("All images saved.")