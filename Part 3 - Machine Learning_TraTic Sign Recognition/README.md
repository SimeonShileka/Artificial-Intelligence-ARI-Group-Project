# Traffic Sign Recognition (Part 3)

This project implements an Artificial Intelligence model to recognize and classify German Traffic signs from photographs using deep learning (Convolutional Neural Networks). 

The model is trained on the German Traffic Sign Recognition Benchmark (GTSRB) dataset, which contains over 50,000 images belonging to 43 different sign categories.

## Prerequisites

Before running the script, ensure you have Python installed along with the required dependencies. You can install the necessary packages using `pip`:

```bash
pip install tensorflow opencv-python scikit-learn matplotlib
```

## Dataset Structure

The script expects the GTSRB dataset to be located in a folder (e.g., `gtsrb`) within the same directory as the script. The structure of this folder must contain 43 subfolders, named `0` through `42`, each representing a specific traffic sign category. Inside each subfolder should be the JPEG/PPM images of that category.

Example structure:
```text
part3/
├── gtsrb/
│   ├── 0/
│   ├── 1/
│   ├── ...
│   └── 42/
└── traffic.py
```

## Usage

To train the model and evaluate its accuracy, run `traffic.py` from the command line, providing the path to the dataset folder. You can optionally provide a second argument to save the trained model.

**Syntax:**
```bash
python traffic.py data_directory [model.h5]
```

**Example (Train and Save):**
```bash
python traffic.py gtsrb model.h5
```

### What the script does:
1. **Loads and Preprocesses Data**: Reads the images, resizes them to 30x30 pixels, normalizes pixel values to a [0, 1] scale, and assigns numerical labels.
2. **Splits Data**: Divides the dataset into training (60%) and testing (40%) sets.
3. **Trains the Model**: Constructs and trains a Convolutional Neural Network (CNN) over 10 epochs.
4. **Evaluates**: Tests the model on the unseen test data and prints the final accuracy.
5. **Generates Visualizations**: Creates a confusion matrix and a visual inspection plot (showing randomly selected test images with their true and predicted labels) in an `output_plots` directory.
6. **Saves Model**: If a filename (like `model.h5`) was provided, it saves the trained model to disk for future use.

## Model Architecture and Performance

The Neural Network uses the following architecture:
- Convolutional layer (32 filters, 3x3 kernel, ReLU)
- Max-pooling layer (2x2)
- Convolutional layer (64 filters, 3x3 kernel, ReLU)
- Max-pooling layer (2x2)
- Flatten layer
- Dense layer (128 units, ReLU) with 50% Dropout
- Output Dense layer (43 units, Softmax)

The model typically achieves **~98% accuracy** on the test dataset after 10 epochs of training.
