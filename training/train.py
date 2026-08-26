import os
import sys
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

# Ensure project root is in the python path to load modular files
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import NeuralNetwork

def main():
    # Define directories relative to project root
    data_dir = os.path.join(project_root, "data")
    save_path = os.path.join(project_root, "mnist_model.pth")

    print(f"Loading/downloading MNIST dataset to '{data_dir}'...")
    train_data = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=ToTensor()
    )

    test_data = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=ToTensor()
    )

    print("Initializing model, data loaders, and optimizer...")
    model = NeuralNetwork()
    
    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=64,
        shuffle=False
    )

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 5
    print("Starting training loop...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            # Forward pass
            predictions = model(images)

            # Calculate error
            loss = loss_function(predictions, labels)

            # Clear old gradients
            optimizer.zero_grad()

            # Calculate new gradients
            loss.backward()

            # Update weights
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")

    # Testing the model
    print("Testing the trained model...")
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images)
            _, predicted = torch.max(predictions, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")

    # Plot sample prediction (replicates original train script visualization)
    print("Showing prediction on a test image sample...")
    image, actual_label = test_data[0]
    with torch.no_grad():
        output = model(image.unsqueeze(0))
        prediction = torch.argmax(output, dim=1).item()

    # Note: Plt.show() blocks execution, but we'll show it first and then find a mistake.
    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(f"Prediction: {prediction} | Actual: {actual_label}")
    plt.axis("off")
    print("Displaying sample prediction window... (Close plot to continue)")
    plt.show()

    # Find a mistake
    print("Scanning dataset for a classification mistake to visualize...")
    for i in range(len(test_data)):
        image, actual_label = test_data[i]

        with torch.no_grad():
            output = model(image.unsqueeze(0))
            prediction = torch.argmax(output, dim=1).item()

        if prediction != actual_label:
            print("Found a mistake!")
            print("  Prediction:", prediction)
            print("  Actual Label:", actual_label)

            plt.imshow(image.squeeze(), cmap="gray")
            plt.title(f"Mistake Prediction: {prediction} | Actual: {actual_label}")
            plt.axis("off")
            print("Displaying mistake prediction window... (Close plot to proceed)")
            plt.show()
            break

    # Save final model
    print(f"Saving trained model weights to '{save_path}'...")
    torch.save(model.state_dict(), save_path)
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
