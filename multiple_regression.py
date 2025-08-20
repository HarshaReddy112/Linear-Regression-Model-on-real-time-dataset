import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# Load and clean data
df = pd.read_csv('Student_Performance.csv').sample(n=250, random_state=42)
df.columns = df.columns.str.strip()

# Extract relevant columns
X = df[['Previous Scores', 'Sample Question Papers Practiced']]
y = df['Performance Index']

# Fit Linear Regression model
model = LinearRegression()
model.fit(X, y)

# Create a meshgrid for surface
x_range = np.linspace(X['Previous Scores'].min(), X['Previous Scores'].max(), 20)
y_range = np.linspace(X['Sample Question Papers Practiced'].min(), X['Sample Question Papers Practiced'].max(), 20)
xx, yy = np.meshgrid(x_range, y_range)
zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Create 3D scatter plot
fig = px.scatter_3d(
    df,
    x='Previous Scores',
    y='Sample Question Papers Practiced',
    z='Performance Index',
    color='Performance Index',
    title="3D Scatter Plot with Regression Surface"
)

# Add regression surface
fig.add_trace(go.Surface(x=xx, y=yy, z=zz, colorscale='Viridis', opacity=0.5, showscale=False))

# Show the plot
fig.show()
fig.write_html("student_performance_3d_plot.html")
