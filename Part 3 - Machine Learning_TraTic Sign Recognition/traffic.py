import cv2
import numpy as np
import os
import sys
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import random

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    data_dir = sys.argv[1]

    # Get image arrays and labels for all image files
    print("Loading data...")
    images, labels = load_data(data_dir)
    print("Data loaded.")

    # Split data into training and testing sets
    labels = tf.keras.utils.to_categorical(labels, NUM_CATEGORIES)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE, random_state=42
    )

    # Normalize the pixel values
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    print("Training model...")
    model.fit(x_train, y_train, epochs=EPOCHS)

    # Evaluate neural network performance
    print("Evaluating model...")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f"Model accuracy: {accuracy:.4f}")

    # Generate predictions for analysis
    predictions_proba = model.predict(x_test)
    predictions_classes = np.argmax(predictions_proba, axis=1)
    true_classes = np.argmax(y_test, axis=1)

    # Output directory for plots
    output_dir = "output_plots"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Plot Confusion Matrix
    print("Generating confusion matrix...")
    cm = confusion_matrix(true_classes, predictions_classes)
    fig, ax = plt.subplots(figsize=(15, 15))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(i) for i in range(NUM_CATEGORIES)])
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation='vertical')
    plt.title('Traffic Sign Confusion Matrix')
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close(fig)
    print(f"Confusion matrix saved to {cm_path}")

    # 2. Visual Inspection
    print("Generating visual inspection plot...")
    num_samples = 9
    indices = random.sample(range(len(x_test)), num_samples)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        idx = indices[i]
        # x_test is normalized, so we need to multiply by 255 to display if it's float. 
        # imshow handles [0, 1] floats automatically, but we convert back to 0-255 uint8 just to be safe if desired, 
        # however matplotlib imshow works fine with floats in [0, 1].
        # BGR to RGB conversion for correct colors in matplotlib
        img_rgb = cv2.cvtColor((x_test[idx] * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        pred_label = predictions_classes[idx]
        true_label = true_classes[idx]
        color = 'green' if pred_label == true_label else 'red'
        ax.set_title(f"True: {true_label}, Pred: {pred_label}", color=color)
        ax.axis('off')
    
    plt.tight_layout()
    visual_path = os.path.join(output_dir, "visual_inspection.png")
    plt.savefig(visual_path)
    plt.close(fig)
    print(f"Visual inspection plot saved to {visual_path}")

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    """
    Load image data from directory `data_dir`.

    Assume `data_dir` has one directory named after each category, numbered
    0 through NUM_CATEGORIES - 1. Inside each category directory will be some
    number of image files.

    Return tuple `(images, labels)`. `images` should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. `labels` should
    be a list of integer labels, representing the categories for each of the
    corresponding `images`.
    """
    images = []
    labels = []

    for i in range(NUM_CATEGORIES):
        category_dir = os.path.join(data_dir, str(i))
        if not os.path.isdir(category_dir):
            print(f"Warning: Category directory {category_dir} not found.")
            continue
        
        for filename in os.listdir(category_dir):
            filepath = os.path.join(category_dir, filename)
            
            # Read image using OpenCV
            img = cv2.imread(filepath)
            
            if img is not None:
                # Resize image
                img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                images.append(img_resized)
                labels.append(i)
            else:
                print(f"Warning: Could not read image {filepath}")

    return (images, labels)


def get_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    `input_shape` of the first layer is `(IMG_WIDTH, IMG_HEIGHT, 3)`.
    The output layer should have `NUM_CATEGORIES` units, one for each category.
    """
    model = tf.keras.models.Sequential([
        # Convolutional layer. Learn 32 filters using a 3x3 kernel
        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu", input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)
        ),

        # Max-pooling layer, using 2x2 pool size
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Second convolutional layer
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),

        # Second max-pooling layer
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Flatten units
        tf.keras.layers.Flatten(),

        # Add a hidden layer with dropout
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),

        # Add an output layer with output units for all categories
        tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax")
    ])

    # Compile the model
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    main()
