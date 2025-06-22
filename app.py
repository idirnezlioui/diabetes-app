from flask import Flask,render_template,request
import numpy as np
import pickle

#initialisation flask
app=Flask(__name__)

#chargement du modele 
model=pickle.load(open("diabetes_model.pkl","rb"))

#route priincipale
@app.route('/')
def home():
    return render_template("index.html")

#la route qui vas traite les données 
@app.route('/predict', methods=['POST'])  # <-- ici
def predict():
    if request.method == 'POST':          # <-- ici
        data = [float(x) for x in request.form.values()]
        input_data = np.array(data).reshape(1, -1)
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0][1]

        result = "Diabétique" if prediction == 1 else "Non Diabétique"
        return render_template("index.html", prediction=result, prob=round(proba * 100, 2))    
