import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import math
import random

 # Calculating MSE, MAE and R^2 for each epoch (Validation Loss)
def errorAnalysis_test(x_test, y_test, slope, intercept):
    y_pred = [slope*x_test['Previous Scores'].iloc[i] + intercept for i in range(len(x_test))]
    mae=0
    mse=0
    for i in range(len(x_test)):
        mae += abs(y_test.iloc[i] - y_pred[i])
        mse += (y_test.iloc[i] - y_pred[i])**2
    mae /= len(x_test)
    mse /= len(y_test)
    ss_total = sum((y_test.iloc[i] - y_test.mean()) ** 2 for i in range(len(y_test)))
    ss_res = mse * len(y_test)
    r_square = 1 - (ss_res / ss_total)
    mae_test.append(mae)
    mse_test.append(mse)
    rSqErr.append(r_square)

  # Calculation MAE, MSE for each epoch (Training Loss)
def errorAnalysis_train(x_train, y_train, slope, intercept):
    y_pred = [slope*x_train['Previous Scores'].iloc[i] + intercept for i in range(len(x_train))]
    mae=0
    mse=0
    for i in range(len(x_train)):
        mae += abs(y_train.iloc[i] - y_pred[i])
        mse += (y_train.iloc[i] - y_pred[i])**2
    mae /= len(x_train)
    mse /= len(y_train)
    ss_total = sum((y_train.iloc[i] - y_train.mean()) ** 2 for i in range(len(y_train)))
    ss_res = mse * len(y_train)
    r_square = 1 - (ss_res / ss_total)
    mse_train.append(mse)
    mae_train.append(mae)

  # Functions to plot Error vs Iterations 
def LossPlot(epoch, test, train):
    plt.plot(range(1, epoch+1), test, color='blue', label='Validation Loss')
    plt.plot(range(1, epoch+1), train, color='green', label='Train Loss' )
    plt.title("Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()
 
df = pd.read_csv("Student_Performance.csv").sample(n=250, random_state=42)
n = len(df)

   # Standardizing the data
x = df['Previous Scores']
y = df['Performance Index']
mean_x = 0
mean_y = 0
for i in range(n):
    mean_x += x.iloc[i]
    mean_y += y.iloc[i]
mean_x/=n
mean_y/=n

ss_x=0
ss_y=0
for i in range(n):
    ss_x += (x.iloc[i] - mean_x)**2
    ss_y += (y.iloc[i] - mean_y)**2
stddev_x = math.sqrt(ss_x/n)
stddev_y = math.sqrt(ss_y/n)

z_scores = [(x.iloc[i] - mean_x)/stddev_x for i in range(n)]
z_index = [(y.iloc[i] - mean_y)/stddev_y for i in range(n)]

z_df = pd.DataFrame({
    'Previous Scores': z_scores,
    'Performance Index': z_index
})

xd = z_df[['Previous Scores']]
yd = z_df['Performance Index']

  #Initialize list of mse, mae, r for every epoch
mae_test = []
mse_test = []
rSqErr = []
mse_train = []
mae_train = []

  # Mini Batch Gradient Descent for Optimization
lr = 0.05
epoch = 100
slope = 1
intercept = 0
batch_size = 10
num_batches = math.ceil((0.8*n)/batch_size) #80% Training data is split into no of batches

for i in range(epoch):
    x_train, x_test, y_train, y_test = train_test_split(xd, yd, test_size = 0.2) #80% Training and 20% Testing
    size = len(x_train)
    indices = list(range(len(x_train)))
    random.shuffle(indices)
    
    for batch in range(num_batches):
        start = batch*batch_size
        end = min(size, start + batch_size)
        batch_indices = indices[start:end]

        x_batch = [x_train['Previous Scores'].iloc[k] for k in batch_indices]
        y_batch = [y_train.iloc[k] for k in batch_indices]
        m = len(x_batch)
        y_pred = [slope*x_batch[k] + intercept for k in range(m)]
        d_m=0
        d_c=0
        for j in range(m):
            d_m += (y_batch[j] - y_pred[j])*x_batch[j]
            d_c += (y_batch[j] - y_pred[j])
        d_m*= (-2/m)
        d_c*= (-2/m)
        slope -= lr * d_m
        intercept -= lr * d_c

    errorAnalysis_test(x_test, y_test, slope, intercept)    #Using Test data to find their MAE, MSE and R^2 error
    errorAnalysis_train(x_train, y_train, slope, intercept)   #Using Train data to find their MAE, MSE
    #print(f"\n->  Slope: {slope:.4f}", f"Intercept: {intercept:.4f}")


   # Using Testing Data set to find MAE, MSE and R^2 
y_test_pred = [slope*x_test['Previous Scores'].iloc[j] + intercept for j in range(len(x_test))]
mae=0
mse=0
mean_test=0
for i in range(len(x_test)):
    mae += abs(y_test.iloc[i] - y_test_pred[i])
    mse += (y_test.iloc[i] - y_test_pred[i])**2
    mean_test += y_test.iloc[i]
mae/=len(x_test)
mse/=len(x_test)
mean_test/=len(x_test)
ss_total = sum((y_test.iloc[i] - mean_test) ** 2 for i in range(len(x_test)))
ss_res = mse * len(x_test)
r_square = 1 - (ss_res / ss_total)
print(f"\nMean Absolute Error: {mae:.4f}")
print(f"Mean Squared Error: {mse:.4f}")
print(f"R² Score: {r_square:.4f}")

  # Plotting the graph
LossPlot(epoch, mae_test, mae_train)
"""
plt.scatter(x_train, y_train, label='Training Data')
plt.scatter(x_test, y_test, label='Testing Data', color='green')
x_vals = [min(xd['Previous Scores']), max(xd['Previous Scores'])]
y_vals = [slope*x + intercept for x in x_vals]
plt.plot(x_vals, y_vals, color='red', label='Regression Line')
plt.xlabel('Previous Scores')
plt.ylabel('Performance Index')
plt.legend()
plt.show()
"""

