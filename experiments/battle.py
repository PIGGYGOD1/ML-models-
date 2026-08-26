# This code shows how I have trained a model to find if the character 
# with given stats will win or not 

import numpy as np
from sklearn.linear_model import LogisticRegression

# Each row is strength, speed, defence
X = np.array([
    [90, 40, 80],
    [30, 90, 40],
    [80, 70, 75],
    [20, 60, 30],
    [70, 80, 60],
    [40, 30, 50],
    [85, 60, 90],
    [25, 80, 35],
    [75, 65, 70],
    [35, 40, 45]
])
y = np.array([
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0,
    1,
    0
])

# Create model
model = LogisticRegression()

# Train
model.fit(X, y)

# New character
new_character = np.array([
    [7, 6, 99]
])

# Predict
prediction = model.predict(new_character)

if prediction[0] == 1:
    print("🔥 CHARACTER WINS!")
else:
    print("💀 CHARACTER LOSES!")
