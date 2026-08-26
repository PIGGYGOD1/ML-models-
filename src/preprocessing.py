import numpy as np
import torch
from PIL import Image, ImageFilter

def preprocess_image(image: Image.Image):
    """
    Preprocess a PIL image of a handwritten digit to match MNIST format:
    1. Crop to bounding box of the digit.
    2. Apply MaxFilter to thicken strokes.
    3. Resize to fit inside a 20x20 box, maintaining aspect ratio.
    4. Center inside a 28x28 black canvas.
    5. Normalize pixel values to [0, 1].
    6. Convert to a PyTorch tensor with shape (1, 1, 28, 28).
    
    Args:
        image (PIL.Image): The input image (grayscale or RGB).
        
    Returns:
        tuple: (tensor, canvas_28)
            - tensor: PyTorch FloatTensor of shape (1, 1, 28, 28)
            - canvas_28: The centered 28x28 PIL Image
    """
    # Convert image to grayscale ("L") if it isn't already
    if image.mode != "L":
        image = image.convert("L")

    # Find digit bounding box
    bbox = image.getbbox()
    if bbox is not None:
        image = image.crop(bbox)

    # Make strokes slightly thicker (like drawing on canvas/boldening)
    image = image.filter(ImageFilter.MaxFilter(3))

    # Preserve proportions and scale to fit inside 20x20
    width, height = image.size
    scale = 20.0 / max(width, height) if max(width, height) > 0 else 1.0
    
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Create 28x28 MNIST-style image (black background)
    canvas_28 = Image.new("L", (28, 28), 0)

    # Center digit
    x = (28 - new_width) // 2
    y = (28 - new_height) // 2

    canvas_28.paste(image, (x, y))

    # Convert to NumPy and normalize
    pixels = np.array(canvas_28) / 255.0

    # Convert to tensor
    tensor = torch.tensor(pixels, dtype=torch.float32)

    # Add batch and channel dimensions: shape (1, 1, 28, 28)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return tensor, canvas_28
