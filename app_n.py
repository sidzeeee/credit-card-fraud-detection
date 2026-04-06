import pickle
from fastapi import FastAPI,Request
# from mainX import Vals

with open('cfd.pkl', 'rb') as f:
    model = pickle.load(f)

app = FastAPI()

@app.get('/')
def index():
    return 'hello'

@app.post("/predict-fraud")
async def predict_fraud(data: Request):
    input=await data.json()
    n=list(input.values())
    prediction = model.predict([n])

    if prediction[0] == 0:
        prediction = "Not Fraudulent"
    else:
        prediction = "Fraud detected"
    
    return {'prediction': prediction}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
