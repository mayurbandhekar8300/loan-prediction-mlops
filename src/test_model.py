import joblib

model = joblib.load("model/model.pkl")

prediction = model.predict([[30,60000,700,120000,24]])

print(prediction)