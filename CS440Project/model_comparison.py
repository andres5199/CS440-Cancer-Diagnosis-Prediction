import pandas as pd

import os as os
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import plot_model
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np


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







# Calculates all the scores using the predicted, true labels, and probability scores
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

    # Positive means malignant, negative means benign
    # print(f"\n{name}")
    # print(f"Accuracy - {accuracy:.4f}") # Correct predictions / Total predictions
    # print(f"Precision- {precision:.4f}") # Actually cancerous & Predicted cancerous / Predicted cancerous, False positives (How many non-cancers did we false classify?)
    # print(f"Recall   - {recall:.4f}")  # Predicted cancerous & Actually cancerous / Actually cancerous, False negatives (How many cancers did we not classify?)

    # print(f"F1-score - {f1:.4f}") # Score measuring both false positives and negatives, high when both are high 
    # print(f"ROC-AUC  - {auc:.4f}") # If you choose one malignant and one benign at random, what is probability that the malignant has a higher probability score than the benign

    # # TN FP
    # # FN TP
    # print("Confusion matrix:") # (rows: [0,1]; columns: predicted [0,1])
    # print(cm)
    return accuracy, precision, recall, f1, auc


# Dictionary of all the models!
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000), # , class_weight="balanced"
    "Decision Tree": DecisionTreeClassifier(random_state=42), # , max_depth=None, class_weight="balanced"
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42), # , class_weight="balanced"
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42), # , class_weight="balanced"
    "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),  
    "Naive Bayes": GaussianNB(), # var_smoothing=1e-08
}

path = "wdbc.data"  
df = pd.read_csv(path, sep=',', header= None) # dataframe is like a labeled table
df[1] = df[1].map({'M':1, 'B':0}) # df[1] is take the 1 index column and replace them with 1 and 0

featureArray = df.iloc[:, 2:].values # inputs
labelArray = df[1].values #outputs, zeros and ones





averageAccuracyLogistic = 0.0
averagePrecisionLogistic = 0.0
averageRecallLogistic = 0.0
averageF1Logistic = 0.0
averageAUCLogistic = 0.0

averageAccuracyDT = 0.0
averagePrecisionDT = 0.0
averageRecallDT = 0.0
averageF1DT = 0.0
averageAUCDT = 0.0

averageAccuracyRF = 0.0
averagePrecisionRF = 0.0
averageRecallRF = 0.0
averageF1RF = 0.0
averageAUCRF = 0.0

averageAccuracySVM = 0.0
averagePrecisionSVM = 0.0
averageRecallSVM = 0.0
averageF1SVM = 0.0
averageAUCSVM = 0.0

averageAccuracyKNN = 0.0
averagePrecisionKNN = 0.0
averageRecallKNN = 0.0
averageF1KNN = 0.0
averageAUCKNN = 0.0

averageAccuracyNB = 0.0
averagePrecisionNB = 0.0
averageRecallNB = 0.0
averageF1NB = 0.0
averageAUCNB = 0.0

averageAccuracyNN = 0.0
averagePrecisionNN = 0.0
averageRecallNN = 0.0
averageF1NN = 0.0
averageAUCNN = 0.0

it = 100
cutoff = 0.5 

for i in range(it):
    featuresTrain, featuresTest, labelTrain, labelTest = train_test_split(
        featureArray, labelArray, test_size=0.2, stratify=labelArray
    ) # Split into our training arrays and our testing arrays

    # standardize features to make learning faster
    s = StandardScaler()
    featuresTrain = s.fit_transform(featuresTrain) # Compute mean / sd ON THE TRAINING ONLY and transform around that
    featuresTest = s.transform(featuresTest) # Transforms around the computed mean / sd on the training




    for name, classifier in models.items(): # for each model
        classifier.fit(featuresTrain, labelTrain) # Trains model on the training data
        #labelPrediction = classifier.predict(featuresTest) # Returns array of predicted labels on the test
        labelProbability = classifier.predict_proba(featuresTest)[:, 1] # Predict_proba array shape [featuresTest.length, 2] with probability of B and M respectively for each test, then we only take 1 column to make it shape [featuresTest.length] and is the prob of it being M
        # Uses probabilities to classify anything above 0.3 as cancerous instead of just .predict function
        labelPrediction = (labelProbability >= cutoff).astype(int) 
        
        acc, prec, rec, f1, auc = evaluate_model(name, labelTest, labelPrediction, labelProbability)
        if(name == "Logistic Regression"):
            averageAccuracyLogistic += acc
            averagePrecisionLogistic += prec
            averageRecallLogistic += rec
            averageF1Logistic += f1
            averageAUCLogistic += auc
        elif name == "Decision Tree":
            averageAccuracyDT += acc
            averagePrecisionDT += prec
            averageRecallDT += rec
            averageF1DT += f1
            averageAUCDT += auc

        elif name == "Random Forest":
            averageAccuracyRF += acc
            averagePrecisionRF += prec
            averageRecallRF += rec
            averageF1RF += f1
            averageAUCRF += auc

        elif name == "SVM (RBF)":
            averageAccuracySVM += acc
            averagePrecisionSVM += prec
            averageRecallSVM += rec
            averageF1SVM += f1
            averageAUCSVM += auc

        elif name == "k-NN (k=5)":
            averageAccuracyKNN += acc
            averagePrecisionKNN += prec
            averageRecallKNN += rec
            averageF1KNN += f1
            averageAUCKNN += auc

        elif name == "Naive Bayes":
            averageAccuracyNB += acc
            averagePrecisionNB += prec
            averageRecallNB += rec
            averageF1NB += f1
            averageAUCNB += auc

        

    # NEURAL NETWORK
    # Instead of optimizing a formula, the NN is trained through a process ()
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
        patience=10, # If it doesn't decrease for 10 iterations, stop
        restore_best_weights=True
    )

    #Actually training it, history stores validation loss and training loss
    history = nn_model.fit(
        featuresTrain, labelTrain,
        epochs=100,
        batch_size=8,
        validation_split=0.2,
        callbacks=[earlyStop],
        verbose=0
    )

    labelProbability_nn = nn_model.predict(featuresTest).squeeze()
    labelPredicted_nn = np.where(labelProbability_nn >= cutoff, 1, 0)

    acc = accuracy_score(labelTest, labelPredicted_nn)
    prec = precision_score(labelTest, labelPredicted_nn, zero_division=0)
    rec = recall_score(labelTest, labelPredicted_nn, zero_division=0)
    f1 = f1_score(labelTest, labelPredicted_nn, zero_division=0)
    auc = roc_auc_score(labelTest, labelProbability_nn)
    cm = confusion_matrix(labelTest, labelPredicted_nn)

    averageAccuracyNN += acc
    averagePrecisionNN += prec
    averageRecallNN += rec
    averageF1NN += f1
    averageAUCNN += auc

    # print("\nNeural Network")
    # print(f"Accuracy - {acc:.4f}")
    # print(f"Precision- {prec:.4f}")
    # print(f"Recall   - {rec:.4f}")

    # print(f"F1-score - {f1:.4f}")
    # print(f"ROC-AUC  - {auc:.4f}")
    # print("Confusion matrix:") # (rows: [0,1] cols: predicted [0,1])
    # print(cm)


print("\n\n===== AVERAGE METRICS OVER", it, "RUNS =====\n")

print("Average Accuracy Logistic Regression:", averageAccuracyLogistic / it)
print("Average Precision Logistic Regression:", averagePrecisionLogistic / it)
print("Average Recall Logistic Regression:", averageRecallLogistic / it)
print("Average F1 Logistic Regression:", averageF1Logistic / it)
print("Average AUC Logistic Regression:", averageAUCLogistic / it)

print("\nAverage Accuracy Decision Tree:", averageAccuracyDT / it)
print("Average Precision Decision Tree:", averagePrecisionDT / it)
print("Average Recall Decision Tree:", averageRecallDT / it)
print("Average F1 Decision Tree:", averageF1DT / it)
print("Average AUC Decision Tree:", averageAUCDT / it)

print("\nAverage Accuracy Random Forest:", averageAccuracyRF / it)
print("Average Precision Random Forest:", averagePrecisionRF / it)
print("Average Recall Random Forest:", averageRecallRF / it)
print("Average F1 Random Forest:", averageF1RF / it)
print("Average AUC Random Forest:", averageAUCRF / it)

print("\nAverage Accuracy SVM (RBF):", averageAccuracySVM / it)
print("Average Precision SVM (RBF):", averagePrecisionSVM / it)
print("Average Recall SVM (RBF):", averageRecallSVM / it)
print("Average F1 SVM (RBF):", averageF1SVM / it)
print("Average AUC SVM (RBF):", averageAUCSVM / it)

print("\nAverage Accuracy k-NN (k=5):", averageAccuracyKNN / it)
print("Average Precision k-NN (k=5):", averagePrecisionKNN / it)
print("Average Recall k-NN (k=5):", averageRecallKNN / it)
print("Average F1 k-NN (k=5):", averageF1KNN / it)
print("Average AUC k-NN (k=5):", averageAUCKNN / it)

print("\nAverage Accuracy Naive Bayes:", averageAccuracyNB / it)
print("Average Precision Naive Bayes:", averagePrecisionNB / it)
print("Average Recall Naive Bayes:", averageRecallNB / it)
print("Average F1 Naive Bayes:", averageF1NB / it)
print("Average AUC Naive Bayes:", averageAUCNB / it)

print("\nAverage Accuracy Neural Network:", averageAccuracyNN / it)
print("Average Precision Neural Network:", averagePrecisionNN / it)
print("Average Recall Neural Network:", averageRecallNN / it)
print("Average F1 Neural Network:", averageF1NN / it)
print("Average AUC Neural Network:", averageAUCNN / it)


print("Average Recall Logistic Regression:", averageRecallLogistic / it)
print("Average Recall Decision Tree:", averageRecallDT / it)
print("Average Recall Random Forest:", averageRecallRF / it)
print("Average Recall SVM (RBF):", averageRecallSVM / it)
print("Average Recall k-NN (k=5):", averageRecallKNN / it)
print("Average Recall Naive Bayes:", averageRecallNB / it)
print("Average Recall Neural Network:", averageRecallNN / it)

# plt.figure()
# # overfits when training loss goes down, validation goes up
# plt.plot(history.history['loss'], label='Training loss') # How bad is the model on data learning from
# plt.plot(history.history['val_loss'], label='Validation loss') # How bad is the model on unseen data
# plt.xlabel('Epoch') 
# plt.ylabel('Loss')
# plt.legend()
# plt.title("Neural Network Training Curve")
# plt.show()