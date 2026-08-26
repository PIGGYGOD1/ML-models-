# Digit AI: Handwritten Digit Recognition with Incremental Learning

An interactive, end-to-end handwritten digit recognition system built with Python, PyTorch, and Tkinter. This project is trained on the classic MNIST dataset and features a real-time drawing canvas interface that enables live classification, confidence scores, and an **incremental learning loop** that refines the model dynamically based on corrected user drawings.

---

## Table of Contents
1. [Overview & Features](#overview--features)
2. [Neural Network Architecture](#neural-network-architecture)
3. [Image Preprocessing Pipeline](#image-preprocessing-pipeline)
4. [Incremental Learning Pipeline](#incremental-learning-pipeline)
5. [Project Structure](#project-structure)
6. [Technology Stack](#technology-stack)
7. [Installation & Setup](#installation--setup)
8. [Usage Guide](#usage-guide)
   - [Training the Model](#training-the-model)
   - [Running the Interactive GUI](#running-the-interactive-gui)
   - [Running CLI Predictions](#running-cli-predictions)
9. [Future Improvements](#future-improvements)
10. [License](#license)

---

## Overview & Features

This project provides a robust workflow for training, evaluating, and interacting with a handwritten digit classifier:

* **High Accuracy:** Reaches **~97.25% test accuracy** on the MNIST dataset within 5 training epochs.
* **Interactive Tkinter Drawing Canvas:** Draw digits directly in a window and watch the model predict them in real time.
* **Confidence Analysis:** Predicts the target digit along with percentage confidence and a distribution graph of scores for all digits (0-9).
* **Human-in-the-Loop Incremental Learning:** Correct the model when it makes a mistake. The drawing is stored locally (in `feedback_data.pt`) and used to fine-tune the model directly from the GUI (with replay buffers to avoid catastrophic forgetting).

---

## Neural Network Architecture

The model is a PyTorch-based Multilayer Perceptron (MLP) designed for fast CPU training and evaluation:

```
      28×28 Grayscale Image
              ↓
           Flatten
              ↓
         784 inputs
              ↓
     Linear (784 → 128)
              ↓
       ReLU Activation
              ↓
      Linear (128 → 10)
              ↓
   Digit Predictions (Logits)
```

---

## Image Preprocessing Pipeline

To translate a mouse drawing (on a 400x400 canvas) into a recognizable MNIST-like format (28x28 centered grayscale), the following preprocessing pipeline is executed:

1. **Bounding Box Crop:** Clips empty outer margins of the drawing to focus directly on the digit boundaries.
2. **Stroke Thicken (MaxFilter):** Applies a custom dilation filter to thicken mouse-skeletals, making them visually resemble MNIST pen-strokes.
3. **Proportional Rescale:** Resizes the box-bound digit to fit within a $20 \times 20$ square while maintaining the original aspect ratio.
4. **Black Canvas Center:** Places the resized $20 \times 20$ digit in the exact center of a $28 \times 28$ black canvas.
5. **Normalization & Tensor Conversion:** Divides pixel values by 255 to map them into the range $[0.0, 1.0]$. The array is then loaded as a PyTorch float tensor with batch and channel dimensions of `(1, 1, 28, 28)`.

---

## Incremental Learning Pipeline

When the model misclassifies a drawn digit, the user can correct it. The model dynamically integrates this corrective feedback:

```
        User draws digit on canvas
                   ↓
         Model predicts & displays
                   ↓
         User confirms or corrects
                   ↓
    Corrected example is saved locally (feedback_data.pt)
                   ↓
    User triggers "Train on My Data" in GUI
                   ↓
    Model fine-tunes on corrections (lr = 0.0001)
    + Replays old MNIST samples (prevents forgetting)
                   ↓
    Updated weights saved to disk (mnist_model.pth)
```

---

## Project Structure

```
Digit-AI/
│
├── src/
│   ├── interface.py      # Tkinter-based interactive drawing GUI
│   ├── predict.py        # Command-line prediction and model validation tool
│   ├── preprocessing.py  # Centralized PIL/NumPy image preprocessing utilities
│   └── model.py          # PyTorch NeuralNetwork definition
│
├── training/
│   └── train.py          # MNIST model training and verification script
│
├── experiments/
│   ├── battle.py         # Sandbox logistic regression experiment
│   └── firstML.py        # Sandbox linear regression experiment
│
├── assets/
│   └── README.md         # Assets folder readme
│
├── .gitignore            # Git exclusions (local data, cache, models)
├── README.md             # Project documentation (this file)
├── requirements.txt      # Python dependencies
└── LICENSE               # MIT License
```

---

## Technology Stack

* **Machine Learning:** PyTorch, torchvision, Scikit-learn
* **Graphics/UI:** PIL (Pillow), Tkinter
* **Data Processing & Plotting:** NumPy, Matplotlib

---

## Installation & Setup

1. Make sure you have python 3.8+ installed.
2. Clone this repository to your local drive.
3. Open your terminal in the root directory and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Guide

### Training the Model
To train the neural network on the full MNIST dataset (which downloads automatically to `data/` if not present):
```bash
python training/train.py
```
This runs for 5 epochs, displays some test visualizations (mistakes the model made), and saves the trained weights into `mnist_model.pth` in the project root.

### Running the Interactive GUI
To launch the interactive Tkinter application:
```bash
python src/interface.py
```
* **Draw** directly inside the dark square.
* Click **PREDICT** to see the model's confidence and guess.
* Respond **YES** or **NO** button.
* If **NO**, click the button representing the correct digit to save the correction.
* Press **TRAIN ON MY DATA** to automatically adjust the model using your saved corrections and reload the updated classifier weights.

### Running CLI Predictions

* **Verify Model & Run MNIST Test:**
  ```bash
  python src/predict.py
  ```
  This parses the `mnist_model.pth` file and runs a check against a sample test image from the MNIST dataset.

* **Predict an External Image File:**
  ```bash
  python src/predict.py path_to_your_image.png
  ```
  This will read the target image file, run the preprocessing pipeline, print prediction probabilities for all digits, and display a matplotlib window showing what the model saw.

---

## Future Improvements

* **Convolutional Neural Network (CNN):** Transition from a basic MLP to a CNN (like LeNet-5) to raise test accuracy above ~99%.
* **Dark Mode Custom UI:** Upgrade the Tkinter GUI to a modern UI using custom styling toolkits like `customtkinter`.
* **Deployment API:** Wrap the model inside a lightweight FastAPI backend.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
