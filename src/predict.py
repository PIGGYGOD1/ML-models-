import os
import sys
import argparse
import torch
from torch import nn
from PIL import Image

# Ensure the project root is in the python path so we can import src modules
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import NeuralNetwork
from src.preprocessing import preprocess_image

def test_mnist_prediction(model, model_path):
    """
    Tests prediction on a sample from the MNIST dataset (like original predict.py).
    """
    from torchvision import datasets
    from torchvision.transforms import ToTensor

    print(f"Loading MNIST test dataset...")
    data_dir = os.path.join(project_root, "data")
    test_data = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=ToTensor()
    )

    # Pick first image
    image, actual_label = test_data[0]

    # Run prediction
    with torch.no_grad():
        output = model(image.unsqueeze(0))
        prediction = torch.argmax(output, dim=1).item()

    print("\n=== MNIST Sample Prediction ===")
    print("Model prediction:", prediction)
    print("Actual answer:", actual_label)
    if prediction == actual_label:
        print("Success! Prediction match actual label.")
    else:
        print("Warning: Prediction does not match actual label.")

def predict_custom_image(model, image_path):
    """
    Preprocesses and predicts the digit in an external image file (like original process_image.py).
    """
    import matplotlib.pyplot as plt
    
    if not os.path.exists(image_path):
        print(f"Error: Image helper file '{image_path}' not found.")
        sys.exit(1)

    print(f"Opening custom image: {image_path}")
    image = Image.open(image_path)
    
    # Preprocess
    tensor, canvas_28 = preprocess_image(image)
    print("Original size:", image.size)
    print("Preprocessed tensor shape:", tensor.shape)

    # Run prediction
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()

    print("\n🤖 Model prediction:", prediction)
    print(f"📊 Confidence: {confidence * 100:.2f}%")
    
    print("\nAll predictions:")
    for digit in range(10):
        prob = probabilities[0][digit].item()
        print(f"  {digit}: {prob * 100:.2f}%")

    # Display image matplotlib plot (what the model sees)
    plt.figure(figsize=(6, 6))
    plt.imshow(canvas_28, cmap="gray", interpolation="nearest")
    plt.title(f"Model sees this → Prediction: {prediction} ({confidence * 100:.1f}%)")
    plt.xticks(range(28))
    plt.yticks(range(28))
    plt.grid(True)
    print("\nDisplaying window... (Close matplotlib plot window to exit)")
    plt.show()

def main():
    parser = argparse.ArgumentParser(
        description="Digit AI Prediction Utility. Can run default MNIST validation or predict a custom image."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Path to an image file (e.g. digit.png) to predict. If not provided, runs verify/MNIST prediction."
    )
    args = parser.parse_args()

    # Locate model weights
    model_path = os.path.join(project_root, "mnist_model.pth")
    if not os.path.exists(model_path):
        print(f"Error: Trained model weights file '{model_path}' not found.")
        print("Please run the training script first: python training/train.py")
        sys.exit(1)

    # Recreate the model and load weights (equivalent to test_saved_model.py)
    model = NeuralNetwork()
    try:
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        print("Trained model loaded successfully!")
    except Exception as e:
        print(f"Error loading model state dict: {e}")
        sys.exit(1)

    # Run corresponding task
    if args.image_path is None:
        test_mnist_prediction(model, model_path)
    else:
        predict_custom_image(model, args.image_path)

if __name__ == "__main__":
    main()
