import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import random
import math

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
def LossPlot(epoch, mse_test, mse_train):
    plt.plot(range(0, epoch+1), mse_test, marker='o', color='blue', label='Validation Loss')
    plt.plot(range(0, epoch+1), mse_train, marker='o', color='green', label='Train Loss' )
    plt.title("MSE vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.show()

df = pd.read_csv('Student_Performance.csv').sample(n=250, random_state=42)
length = len(df)

    # Standardizing the data
x = df['Previous Scores']
y = df['Performance Index']
mean_x=0
mean_y=0
for i in range(length):
    mean_x += x.iloc[i]
    mean_y += y.iloc[i]
mean_x /= length
mean_y /= length

SS_x = sum((x.iloc[i] - mean_x) ** 2 for i in range(length))
SS_y = sum((y.iloc[i] - mean_y) ** 2 for i in range(length))
stddev_x = math.sqrt(SS_x / length)
stddev_y = math.sqrt(SS_y / length)

z_Scores = [(x.iloc[i] - mean_x) / stddev_x for i in range(length)]
z_Index = [(y.iloc[i] - mean_y) / stddev_y for i in range(length)]

z_df = pd.DataFrame({
    'Previous Scores': z_Scores,
    'Performance Index': z_Index
})

xd = z_df[['Previous Scores']]
yd = z_df['Performance Index']

  #Initialize list of mse, mae, r for every epoch
mae_test = []
mse_test = []
rSqErr = []
mse_train = []
mae_train = []

  #Stochastic Gradient Descent for Optimization
learning_rate = 0.001
slope = 1
intercept = 0

for epoch in range(100):
    x_train, x_test, y_train, y_test = train_test_split(xd, yd, test_size=0.2) # Split 80% Training and 20% Testing
    n =len(x_train)
    indices = list(range(n))   #[0,1,2,....n]
    random.shuffle(indices)

    for i in indices:
        x = x_train['Previous Scores'].iloc[i]
        y = y_train.iloc[i]
        y_pred = slope*x + intercept
        d_m = -2 * (y - y_pred) *  x
        d_c = -2 * (y - y_pred) 

        slope -= learning_rate*d_m
        intercept -= learning_rate*d_c

    #print("\nepoch ",epoch+1,f"->  Slope: {slope:.4f}", f"Intercept: {intercept:.4f}")
    errorAnalysis_test(x_test, y_test, slope, intercept)    #Using Test data to find MAE, MSE and R^2 error
    errorAnalysis_train(x_train, y_train, slope, intercept)   #Using Train data to find MAE, MSE


  #Plotting the graph
LossPlot(epoch, mae_test, mae_train)    #Loss vs Epoch graph

  #Linear Regression graph
"""
x_vals = [min(xd['Previous Scores']), max(xd['Previous Scores'])]
y_vals = [slope * x + intercept for x in x_vals]
plt.plot(x_vals, y_vals, color='red', label="Regression Line")
plt.xlabel('Previous Scores')
plt.ylabel('Performance Index')
plt.title('Student Performance')
plt.scatter(x_train, y_train, label = "Training Data")
plt.scatter(x_test, y_test, label = "Testing Data", color='green')
plt.legend()
plt.show()
"""
