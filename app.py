
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

app = FastAPI(title="Used Car Price Prediction API")

# Load dataset
df = pd.read_csv("set1_used_car_price.csv")

X = df.drop("price_band", axis=1)
y = df["price_band"]

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X, y)

class CarDetails(BaseModel):
    vehicle_age_years: float
    kilometers_driven: float
    engine_cc: float
    owner_type: str
    fuel_type: str
    transmission: str
    service_history: str

@app.get("/")
def home():
    return {"message": "Used Car Price Prediction API is running"}

@app.post("/predict")
def predict_price_category(car: CarDetails):
    input_data = pd.DataFrame([car.model_dump()])
    prediction = model.predict(input_data)

    return {"predicted_price_band": prediction[0]}
