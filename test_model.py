import pickle 
import numpy as np

# Charger le modèle depuis le fichier .pkl
with open("diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)


#Exemple de valeur chaque valeur représente une donnée de la colone de notre datasete 

test_data=np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])  #il teste la toute premierligne 

#ensuite en dois redimensionne en 2D pa rapport ou matrice 

test_data_reshape=test_data.reshape(1,-1)

#faire la prediction 

prediction =model.predict(test_data_reshape)

#resultat 

if prediction[0]==1:
    print("Le patient est probablement diabétique.")
else:
     print("Le patient n’est pas diabétique.")

