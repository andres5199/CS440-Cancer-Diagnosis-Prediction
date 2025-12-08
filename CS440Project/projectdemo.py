import os as os
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import plot_model
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

file_path = "wdbc.data"
df = pd.read_csv(file_path, sep=',', header= None) # df (dataframe) is like a labeled table

df[1] = df[1].map({'M':1, 'B':0}) # df[1] is take the 1 index column and replace them with 1 and 0

X = df[[2,3,4]].values # NumPy arrays
Y = df[1].values

scaler = StandardScaler()

X = scaler.fit_transform(X) # Centers it around the origin with sd of 1 to help learning

model = Sequential( # This is the network, which takes 3 inputs -> 8 neuron -> 4 neurons -> 1 probability 
    [
    Dense(8, activation='relu', input_shape=(3,)),
    Dense(4, activation='relu'),
    Dense(1, activation='sigmoid')
    ]
)

plot_model(model, to_file='model.png', show_shapes=True, show_layer_names=True, rankdir = 'TB', dpi=120, show_dtype = True) # diagram of the NN

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']) # Shows how we should learn (adam is just better gradient descent algorithm)

history = model.fit(X,Y, epochs=100, batch_size=4, validation_split=.2) # Acutally trains the model and then stores the accuracy metric into the history variable

samp_in = np.array([[17,99,10.38]]) # sample input
samp_scaled = scaler.transform(samp_in) # center the input around the origin too

pred = model.predict(samp_scaled)

print("probability malignant" , pred[0][0])

print("Diagnosis: ", "Malignant" if pred > 0.5 else "Benign")


plt.plot(history.history['loss'], label='Training loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

