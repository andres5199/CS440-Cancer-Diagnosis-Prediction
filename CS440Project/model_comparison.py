import pandas as pd
import numpy as np

import os as os
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import plot_model
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)



models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
}


# Positive means malignant, negative means benign
def evaluate_model(name, trueLabel, labelPredicted, labelProbability=None):
    accuracy = accuracy_score(trueLabel, labelPredicted)
    precision = precision_score(trueLabel, labelPredicted, zero_division=0)
    recall = recall_score(trueLabel, labelPredicted, zero_division=0)
    f1 = f1_score(trueLabel, labelPredicted, zero_division=0)
    if labelProbability is not None:
        auc = roc_auc_score(trueLabel, labelProbability)
    else:
        auc = float("nan")
    cm = confusion_matrix(trueLabel, labelPredicted)

    print(f"\n{name}")
    print(f"Accuracy - {accuracy:.4f}") # Correct predictions / Total predictions
    print(f"Precision- {precision:.4f}") # Actually cancerous & Predicted cancerous / Predicted cancerous, False positives (How many non-cancers did we false classify?)
    print(f"Recall   - {recall:.4f}")  # Predicted cancerous & Actually cancerous / Actually cancerous, False negatives (How many cancers did we not classify?)

    print(f"F1-score - {f1:.4f}") # Score measuring both false positives and negatives, high when both are high 
    print(f"ROC-AUC  - {auc:.4f}") # If you choose one malignant and one benign at random, what is probability that the malignant is scored higher than the benign

    # TN FP
    # FN TP
    print("Confusion matrix:") # (rows: [0,1]; columns: predicted [0,1])
    print(cm)


path = "wdbc.data"  
df = pd.read_csv(path, sep=',', header= None) # dataframe is like a labeled table
df[1] = df[1].map({'M':1, 'B':0}) # df[1] is take the 1 index column and replace them with 1 and 0

featureArray = df.iloc[:, 2:].values
labelArray = df[1].values
featuresTrain, featuresTest, labelTrain, labelTest = train_test_split(
    featureArray, labelArray, test_size=0.2, random_state=42, stratify=labelArray
)

# standardize features to make learning faster
s = StandardScaler()
featuresTrain = s.fit_transform(featuresTrain)
featuresTest = s.transform(featuresTest)


for name, classifier in models.items(): # for each model
    classifier.fit(featuresTrain, labelTrain)
    labelPrediction = classifier.predict(featuresTest)
    labelProbability = classifier.predict_proba(featuresTest)[:, 1]
    evaluate_model(name, labelTest, labelPrediction, labelProbability)





# NEURAL NETWORK
# Instead of optimizing a formula, the NN is trained through a process ()

s_nn = StandardScaler()
featuresTrain_nn = s_nn.fit_transform(featuresTrain) 
featuresTest_nn = s_nn.transform(featuresTest)  

nn_model = Sequential(
    [
        Dense(16, activation='relu', input_shape=(30,)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ]
)

nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


earlyStop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = nn_model.fit(
    featuresTrain_nn, labelTrain,
    epochs=100,
    batch_size=8,
    validation_split=0.2,
    callbacks=[earlyStop],
    verbose=0
)

labelProbability_nn = nn_model.predict(featuresTest_nn).squeeze()
labelPredicted_nn = np.where(labelProbability_nn >= 0.5, 1, 0)

accuracy = accuracy_score(labelTest, labelPredicted_nn)
precision = precision_score(labelTest, labelPredicted_nn, zero_division=0)
recall = recall_score(labelTest, labelPredicted_nn, zero_division=0)
f1 = f1_score(labelTest, labelPredicted_nn, zero_division=0)
auc = roc_auc_score(labelTest, labelProbability_nn)
cm = confusion_matrix(labelTest, labelPredicted_nn)

print("\nNeural Network")
print(f"Accuracy - {accuracy:.4f}")
print(f"Precision- {precision:.4f}")
print(f"Recall   - {recall:.4f}")

print(f"F1-score - {f1:.4f}")
print(f"ROC-AUC  - {auc:.4f}")
print("Confusion matrix:") # (rows: [0,1] cols: predicted [0,1])
print(cm)

plt.figure()
# overfits when training loss goes down, validation goes up
plt.plot(history.history['loss'], label='Training loss') # How bad is the model on data learning from
plt.plot(history.history['val_loss'], label='Validation loss') # How bad is the model on unseen data
plt.xlabel('Epoch') 
plt.ylabel('Loss')
plt.legend()
plt.title("Neural Network Training Curve")
plt.show()