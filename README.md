
# Pràctica APA-LAB-Q1_2025

Aquest projecte conté notebooks de Python per a la pràctica de l'assignatura APA.

# RESUM DEL CONTINGUT: 

### Resultats:
- FINAL_RESULTS: Carpeta amb els resultats finals del models. 
- Learning curves: Carpeta amb les grafiques de la corva d'aprenentatge.

### Evaluation
- model_evaluation.py: Funcions per la evaluació dels models. 
- interpretabilitat: Notebook per extreure el coeficcients dels models SVM i LDA.
- final_models_learning_curve.ipynb: Extraccio de la learning curve per tots el models finals 

### Fitxers principals del projecte: Extraccio, preprocessament, entrenament
- Dataset_extraction.ipynb: Notebook per extreuere les dades, CREA el csv: "idealista18_barcelona_con_barrios.csv"
- Dataset_visualitzation: Visualització i preprocessament de les dades. CREA el csv, X_train_without_outliers, X_test_without_outliers, y_train_without_outliers, y_test_without_outliers
- linear_models: Notebook per explorar i provar diversos models lineals
- no_linear_models: Notebook per explorar i provar diversos models no lineals
- models_random: Entrenament i exploració dels models finals amb RandomSearch
- models_grid: Entrenament i exploració dels models finals amb GridSearch
- FINAL_models: Entrenament dels models finals amb tot el dataset

### Altres fitxers:
- idealista18_barcelona_con_barrios.csv: CSV basic sense preprocessar, només amb barris + anuncis
- X_train_without_outliers, X_test_without_outliers, y_train_without_outliers, y_test_without_outliers: Particions per l'entrenament preprocessades.
- requirements.txt: Llista de requeriments.
- Imports: Carpeta amb tots el imports necessaris per l'execució
- Informe_Practica_Alejandro_Lorenzo_Eulalia_Peiret.pdf: El informe de la pràctica

# PROCES D'EXECUCIO

## 1. Crear un entorn virtual amb requirements.txt 

Si vols executar els notebooks en un entorn net: 

1. Crea un entorn virtual nou (per exemple venv): 
```
python3 -m venv venv 
```

2. Activa l'entorn virtual: 
```
source venv/bin/activate
```

3. Instal·la totes les dependències del projecte: 
```
pip install -r requirements.txt 
```


## 3. Executar l'entorn 

1. Activar el venv si no està actiu:
```
source venv/bin/activate
```

2. Obrir VS Code (o altre programa per executar notebooks)
```
code .
```

3. Seleccionar com a kernel l'entorn venv per a tots els notebooks.

4. Executar el notebooks

Es pot executar qualsevol notebook. Pero per seguir el proces normal de execució de tot el projecte l'ordre es:
dataset_extraction >> dataset_visualitzation >> models_random >> models_grid >> FINAL_models

ANTENCIO: Els notebooks d'entrenament tenen un temps d'execució molt elevat 