import os
import sys
import tkinter as tk

from PIL import Image, ImageDraw, ImageFilter

import numpy as np
import torch

from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor

# Ensure project root is in python path to load modular files
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import NeuralNetwork
from src.preprocessing import preprocess_image as process_img

# Define paths relative to the project root
model_path = os.path.join(project_root, "mnist_model.pth")
feedback_file = os.path.join(project_root, "feedback_data.pt")
mnist_root = os.path.join(project_root, "data")

# =========================================================
# 2. LOAD MODEL
# =========================================================

model = NeuralNetwork()

model.load_state_dict(
    torch.load(
        model_path,
        weights_only=True
    )
)

model.eval()


# =========================================================
# 3. LOAD MNIST
# =========================================================

mnist_data = datasets.MNIST(
    root=mnist_root,
    train=True,
    download=True,
    transform=ToTensor()
)


# =========================================================
# 4. LOAD EXISTING FEEDBACK DATA
# =========================================================

try:

    feedback_data = torch.load(
        feedback_file,
        weights_only=True
    )

except FileNotFoundError:

    feedback_data = []


# =========================================================
# 5. STATISTICS
# =========================================================

total_predictions = 0
correct_predictions = 0
wrong_predictions = 0


# =========================================================
# 6. CURRENT IMAGE INFORMATION
# =========================================================

current_tensor = None
current_prediction = None


# =========================================================
# 7. CREATE WINDOW
# =========================================================

window = tk.Tk()

window.title("My Digit AI")

window.geometry("600x850")

window.configure(
    bg="#222222"
)


# =========================================================
# 8. TITLE
# =========================================================

title = tk.Label(
    window,
    text="🧠 MY DIGIT AI",
    font=("Arial", 26, "bold"),
    bg="#222222",
    fg="white"
)

title.pack(
    pady=15
)


subtitle = tk.Label(
    window,
    text="Draw a digit and let the model guess",
    font=("Arial", 12),
    bg="#222222",
    fg="lightgray"
)

subtitle.pack(
    pady=2
)


# =========================================================
# 9. DRAWING CANVAS
# =========================================================

canvas_size = 400

canvas = tk.Canvas(
    window,
    width=canvas_size,
    height=canvas_size,
    bg="black",
    highlightthickness=2,
    highlightbackground="white"
)

canvas.pack(
    pady=15
)


# =========================================================
# 10. PIL DRAWING IMAGE
# =========================================================

drawing = Image.new(
    "L",
    (canvas_size, canvas_size),
    0
)

draw = ImageDraw.Draw(
    drawing
)


# =========================================================
# 11. MOUSE DRAWING
# =========================================================

last_x = None
last_y = None


def start_drawing(event):

    global last_x
    global last_y

    last_x = event.x
    last_y = event.y


def draw_digit(event):

    global last_x
    global last_y

    if last_x is not None and last_y is not None:

        # Draw on Tkinter canvas
        canvas.create_line(
            last_x,
            last_y,
            event.x,
            event.y,
            fill="white",
            width=20,
            capstyle=tk.ROUND,
            smooth=True
        )

        # Draw on PIL image
        draw.line(
            [
                (last_x, last_y),
                (event.x, event.y)
            ],
            fill=255,
            width=20
        )

        radius = 10

        draw.ellipse(
            [
                event.x - radius,
                event.y - radius,
                event.x + radius,
                event.y + radius
            ],
            fill=255
        )

    last_x = event.x
    last_y = event.y


def stop_drawing(event):

    global last_x
    global last_y

    last_x = None
    last_y = None


canvas.bind(
    "<Button-1>",
    start_drawing
)

canvas.bind(
    "<B1-Motion>",
    draw_digit
)

canvas.bind(
    "<ButtonRelease-1>",
    stop_drawing
)


# =========================================================
# 12. PREPROCESS IMAGE
# =========================================================

def preprocess_image():
    # Helper wrapper that extracts from global drawing and calls modular function
    bbox = drawing.getbbox()
    if bbox is None:
        return None
    tensor, _ = process_img(drawing)
    return tensor


# =========================================================
# 13. UPDATE STATISTICS DISPLAY
# =========================================================

def update_stats():

    stats_label.config(
        text=
        f"Predictions: {total_predictions}    "
        f"Correct: {correct_predictions}    "
        f"Wrong: {wrong_predictions}\n"
        f"Corrections saved: {len(feedback_data)}"
    )


# =========================================================
# 14. PREDICT
# =========================================================

def predict():

    global current_tensor
    global current_prediction
    global total_predictions

    tensor = preprocess_image()

    if tensor is None:

        result_label.config(
            text="Draw something first!",
            fg="orange"
        )

        return

    current_tensor = tensor

    with torch.no_grad():

        output = model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = (
            probabilities[0][prediction].item()
            * 100
        )

    current_prediction = prediction

    total_predictions += 1

    result_label.config(
        text=
        f"Prediction: {prediction}\n"
        f"Confidence: {confidence:.2f}%",
        fg="lightgreen"
    )

    feedback_label.config(
        text="Was I correct?",
        fg="white"
    )

    yes_button.pack(
        side="left",
        padx=8
    )

    no_button.pack(
        side="left",
        padx=8
    )

    update_stats()


# =========================================================
# 15. MODEL WAS CORRECT
# =========================================================

def correct_answer():

    global correct_predictions

    correct_predictions += 1

    feedback_label.config(
        text="✅ Nice! I got it right.",
        fg="lightgreen"
    )

    yes_button.pack_forget()
    no_button.pack_forget()

    update_stats()


# =========================================================
# 16. MODEL WAS WRONG
# =========================================================

def wrong_answer():

    global wrong_predictions

    wrong_predictions += 1

    feedback_label.config(
        text="❌ What was the correct digit?",
        fg="orange"
    )

    yes_button.pack_forget()
    no_button.pack_forget()

    digit_buttons_frame.pack(
        pady=10
    )

    update_stats()


# =========================================================
# 17. SAVE CORRECTION
# =========================================================

def save_correction(correct_digit):

    global feedback_data

    if current_tensor is None:

        return

    # Save the processed image and correct label
    feedback_data.append(
        (
            current_tensor.squeeze(0),
            correct_digit
        )
    )

    # Save to disk
    torch.save(
        feedback_data,
        feedback_file
    )

    # Hide digit buttons
    digit_buttons_frame.pack_forget()

    feedback_label.config(
        text=
        f"💾 Saved! This image is a {correct_digit}.\n"
        f"It will be used during the next training session.",
        fg="lightgreen"
    )

    update_stats()


# =========================================================
# 18. TRAIN ON USER DATA
# =========================================================

def train_on_my_data():

    global model
    global feedback_data

    if len(feedback_data) == 0:

        training_label.config(
            text="⚠️ No corrections collected yet.",
            fg="orange"
        )

        return

    training_label.config(
        text=
        f"🧠 Training on {len(feedback_data)} "
        f"custom examples...",
        fg="orange"
    )

    window.update()

    # Put model into training mode
    model.train()

    # Optimizer with small learning rate
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    loss_function = nn.CrossEntropyLoss()

    # =====================================================
    # TRAIN ON CUSTOM DATA
    # =====================================================

    for tensor, correct_digit in feedback_data:

        image = tensor.unsqueeze(0)

        label = torch.tensor(
            [correct_digit],
            dtype=torch.long
        )

        for _ in range(3):

            prediction = model(
                image
            )

            loss = loss_function(
                prediction,
                label
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

    # =====================================================
    # REPLAY SOME MNIST DATA
    # =====================================================
    # This helps the model remember the original dataset.

    for _ in range(200):

        random_index = np.random.randint(
            0,
            len(mnist_data)
        )

        image, label = mnist_data[
            random_index
        ]

        image = image.unsqueeze(0)

        label = label.unsqueeze(0)

        prediction = model(
            image
        )

        loss = loss_function(
            prediction,
            label
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    # Back to evaluation mode
    model.eval()

    # Save updated model
    torch.save(
        model.state_dict(),
        model_path
    )

    training_label.config(
        text=
        "✅ Training complete! "
        "Your model has learned from your corrections.",
        fg="lightgreen"
    )

    window.update()


# =========================================================
# 19. CLEAR CANVAS
# =========================================================

def clear_canvas():

    global drawing
    global draw
    global current_tensor
    global current_prediction

    canvas.delete(
        "all"
    )

    drawing = Image.new(
        "L",
        (canvas_size, canvas_size),
        0
    )

    draw = ImageDraw.Draw(
        drawing
    )

    current_tensor = None
    current_prediction = None

    result_label.config(
        text="Draw a digit!",
        fg="white"
    )

    feedback_label.config(
        text=""
    )

    yes_button.pack_forget()
    no_button.pack_forget()

    digit_buttons_frame.pack_forget()


# =========================================================
# 20. MAIN BUTTON FRAME
# =========================================================

button_frame = tk.Frame(
    window,
    bg="#222222"
)

button_frame.pack(
    pady=10
)


predict_button = tk.Button(
    button_frame,
    text="PREDICT",
    font=("Arial", 14, "bold"),
    command=predict,
    width=12
)

predict_button.grid(
    row=0,
    column=0,
    padx=8
)


clear_button = tk.Button(
    button_frame,
    text="CLEAR",
    font=("Arial", 14, "bold"),
    command=clear_canvas,
    width=12
)

clear_button.grid(
    row=0,
    column=1,
    padx=8
)


# =========================================================
# 21. RESULT
# =========================================================

result_label = tk.Label(
    window,
    text="Draw a digit!",
    font=("Arial", 20, "bold"),
    bg="#222222",
    fg="white"
)

result_label.pack(
    pady=8
)


# =========================================================
# 22. FEEDBACK LABEL
# =========================================================

feedback_label = tk.Label(
    window,
    text="",
    font=("Arial", 16, "bold"),
    bg="#222222",
    fg="white"
)

feedback_label.pack(
    pady=5
)


# =========================================================
# 23. YES / NO BUTTONS
# =========================================================

feedback_buttons_frame = tk.Frame(
    window,
    bg="#222222"
)

feedback_buttons_frame.pack()


yes_button = tk.Button(
    feedback_buttons_frame,
    text="YES ✅",
    font=("Arial", 12, "bold"),
    command=correct_answer,
    width=10
)

no_button = tk.Button(
    feedback_buttons_frame,
    text="NO ❌",
    font=("Arial", 12, "bold"),
    command=wrong_answer,
    width=10
)


# =========================================================
# 24. DIGIT BUTTONS
# =========================================================

digit_buttons_frame = tk.Frame(
    window,
    bg="#222222"
)

for digit in range(10):

    button = tk.Button(
        digit_buttons_frame,
        text=str(digit),
        font=("Arial", 12, "bold"),
        width=4,
        command=lambda d=digit:
        save_correction(d)
    )

    button.grid(
        row=digit // 5,
        column=digit % 5,
        padx=4,
        pady=4
    )


# =========================================================
# 25. STATISTICS
# =========================================================

stats_label = tk.Label(
    window,
    text="",
    font=("Arial", 11),
    bg="#222222",
    fg="lightgray"
)

stats_label.pack(
    pady=8
)

update_stats()


# =========================================================
# 26. TRAINING BUTTON
# =========================================================

train_button = tk.Button(
    window,
    text="🧠 TRAIN ON MY DATA",
    font=("Arial", 13, "bold"),
    command=train_on_my_data,
    width=22
)

train_button.pack(
    pady=8
)


# =========================================================
# 27. TRAINING STATUS
# =========================================================

training_label = tk.Label(
    window,
    text="",
    font=("Arial", 12, "bold"),
    bg="#222222",
    fg="white"
)

training_label.pack(
    pady=5
)


# =========================================================
# 28. START APPLICATION
# =========================================================

window.mainloop()