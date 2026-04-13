import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import xgboost as xgb
import pickle, os

df = pd.read_csv('data/train.csv').dropna()
X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

models = {
    "Linear": LinearRegression(),
    "RandomForest": RandomForestRegressor(),
    "XGBoost": xgb.XGBRegressor(objective='reg:squarederror')
}

best_model, best_score = None, float("inf")

for name, model in models.items():
    model.fit(X_train,y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test,preds)
    print(name, mae)
    if mae < best_score:
        best_score = mae
        best_model = model

os.makedirs('models', exist_ok=True)
pickle.dump(best_model, open('models/model.pkl','wb'))
print("Best model saved")
