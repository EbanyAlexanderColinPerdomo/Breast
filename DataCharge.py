import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score


#Carga de Datos
path = r'C:\Users\Fernando\Desktop\Breast\Breast_cancer_dataset.csv'
data_frame = pd.read_csv(path)

X = data_frame.drop(['diagnosis'],axis=1)
Y = data_frame['diagnosis']

Y = Y.map({'B':0,'M':1})
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.2,stratify=Y,random_state=42)
model = RandomForestClassifier(n_estimators = 100,random_state = 42)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

#Evaluacion del modelo

print(f"""Precicion: {accuracy_score(y_test,y_pred)}
      matrix: \n{confusion_matrix(y_test,y_pred)}
      reporte de clasificacion: \n{classification_report(y_test,y_pred)}
      """)

#imprimir 

importance = model.feature_importances_


feat = X.columns
print(feat)
fe_imp = pd.Series(importance,index= feat)
plt.figure(figsize=(10,6))
sns.barplot(x=fe_imp[:10],y=fe_imp.index[:10])
plt.title("Caracteristicas mas importantes")
plt.xlabel("Importancia")
plt.ylabel("Caracteristica")
plt.tight_layout()
plt.show()

#Pedir datos de un paciente

patient_list =[]
for caracteristica in feat:
    feature = float(input(f"Ingresa la caracteristica {caracteristica} de tu paciente"))
    patient_list.append(feature)
#Evaluacion
prediccion = model.predict(patient_list)
print(prediccion)

