import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
from tensorflow.keras.layers import Dense,Normalization
import tensorflow as tf
from tensorflow.keras import Sequential,Input
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
df = pd.read_csv('mnist_binary.csv')
y = df['Label'].values.reshape(-1,1)
X = df.loc[:,'Pixel_1':'Pixel_784'].values
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size= 0.2, random_state=42)
# print(X_train.shape)
# print(y_train.shape)
# print(X_test.shape)
# print(y_test.shape)
norm_l = Normalization(axis  = -1) # Normalizing across features
norm_l.adapt(X_train)
# X_norm = norm_l(X_train)

model = Sequential([Input(shape = (X_train.shape[-1],)),
                    norm_l,
                    Dense(units = 20, activation='relu',name = 'Layer_1'),
                    Dense(units = 10, activation='relu',name = 'Layer_2'),
                    Dense(units = 1, activation='linear', name = 'Layer_3')])
model.compile(loss =  tf.keras.losses.BinaryCrossentropy(from_logits=True),optimizer = tf.keras.optimizers.Adam(learning_rate = 0.02))
model.fit(X_train, y_train, epochs = 20, batch_size = 60)
# X_test_norm = norm_l(X_test)
y_hat = model.predict(X_test)
y_hat = tf.nn.sigmoid(y_hat)
y_hat = y_hat.numpy()
y_hat = (y_hat >= 0.5).astype('int')
y_hat_train = model.predict(X_train)
y_hat_train = tf.nn.sigmoid(y_hat_train)
y_hat_train = y_hat_train.numpy()
y_hat_train = (y_hat_train >= 0.5).astype('int')


print('-' * 30)
print('Neural Network binary classification')
print('-' * 30)
print('Training Accuracy')
print('-' * 30)
print(f"Accuracy:\t{accuracy_score(y_hat_train, y_train)*100:.2f} %")
print(f"Recall:\t\t{recall_score(y_hat_train, y_train)*100:.2f} %")
print(f"percision:\t{precision_score(y_hat_train, y_train)*100:.2f} %")
print(f"F1 score:\t{f1_score(y_hat_train, y_train)*100:.2f} %")
confusion_mat = confusion_matrix(y_hat_train, y_train)
print("confusion matrix:")
print("----------------")
print("Actual Value\tNo\tYes")
print(f"No\t\t{confusion_mat[0][0]}\t{confusion_mat[0][1]}")
print(f"Yes\t\t{confusion_mat[1][0]}\t{confusion_mat[1][1]}")
print('-' * 30)


print('-' * 60)
print('Test Accuracy')
print('-' * 30)
print(f"Accuracy:\t{accuracy_score(y_hat, y_test)*100:.2f} %")
print(f"Recall:\t\t{recall_score(y_hat, y_test)*100:.2f} %")
print(f"percision:\t{precision_score(y_hat, y_test)*100:.2f} %")
print(f"F1 score:\t{f1_score(y_hat, y_test)*100:.2f} %")
confusion_mat = confusion_matrix(y_hat, y_test)
print("confusion matrix:")
print("----------------")
print("Actual Value\tNo\tYes")
print(f"No\t\t{confusion_mat[0][0]}\t{confusion_mat[0][1]}")
print(f"Yes\t\t{confusion_mat[1][0]}\t{confusion_mat[1][1]}")
print('-' * 30)


# Saving into file
# layer_1 = model.get_layer('Layer_1')
# layer_2 = model.get_layer('Layer_2')
# layer_3 = model.get_layer('Layer_3')
# W1,b1 = layer_1.get_weights() 
# W2,b2 = layer_2.get_weights() 
# W3,b3 = layer_3.get_weights() 
# np.savez("Weights.npz",W1 = W1, W2 = W2, W3 = W3, b1 = b1,b2 = b2, b3 = b3)
model.save('My_model.keras')