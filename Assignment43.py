import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# ------------------------------------------------------------------
# Step 1 : Get Data
# ------------------------------------------------------------------
def GetData(path):
    data = pd.read_csv(path)
    print("Size of Dataset :", len(data))
    print(data.head())
    return data


# ------------------------------------------------------------------
# Step 2 : Clean, Prepare and Manipulate data
# ------------------------------------------------------------------
def PrepareData(data):
    
    le_wether = LabelEncoder()
    le_temperature = LabelEncoder()
    le_play = LabelEncoder()

    data['Wether'] = le_wether.fit_transform(data['Wether'])
    data['Temperature'] = le_temperature.fit_transform(data['Temperature'])
    data['Play'] = le_play.fit_transform(data['Play'])   
    print("Encoded Dataset :")


    
    X = data[['Wether', 'Temperature']]
    y = data['Play']

    return X, y, le_wether, le_temperature, le_play


# ------------------------------------------------------------------
# Step 3 : Train Model
# ------------------------------------------------------------------
def TrainModel(X, y, K):
    model = KNeighborsClassifier(n_neighbors=K)
    model.fit(X, y)   


# ------------------------------------------------------------------
# Step 4 : Test Data
# ------------------------------------------------------------------
def TestData(model, wether, temperature, le_wether, le_temperature, le_play):
    wether_encoded = le_wether.transform([wether])[0]
    temperature_encoded = le_temperature.transform([temperature])[0]

    result = model.predict([[wether_encoded, temperature_encoded]])
    predicted_label = le_play.inverse_transform(result)[0]
    return predicted_label


# ------------------------------------------------------------------
# Step 5 : Calculate Accuracy (by changing value of K)
# ------------------------------------------------------------------
def CheckAccuracy(X, y):
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    print("\nAccuracy for different values of K :")
    border = "-" * 30
    print(border)
    for K in [1, 3, 5]:
        model = KNeighborsClassifier(n_neighbors=K)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        print(f"K = {K}  ->  Accuracy = {acc * 100:.2f} %")
    print(border)


# ------------------------------------------------------------------
# Main driver function
# ------------------------------------------------------------------
def MarvellousPlay(path):
    border = "-" * 50
    print(border)
    print("Marvellous Infosystems : Play Predictor using KNN")
    print(border)
    data = GetData(path)


    X, y, le_wether, le_temperature, le_play = PrepareData(data)
    model = TrainModel(X, y, K=3)
    wether = input("\nEnter Weather (Sunny / Overcast / Rainy) : ")
    temperature = input("Enter Temperature (Hot / Mild / Cool) : ")

    result = TestData(model, wether, temperature, le_wether, le_temperature, le_play)
    print("Predicted result of Play :", result)
    CheckAccuracy(X, y)


def main():
    MarvellousPlay("MarvellousInfosystems_PlayPredictor.csv")


if __name__ == "__main__":
    main()
