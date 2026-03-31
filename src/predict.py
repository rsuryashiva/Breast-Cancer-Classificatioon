import pandas as pd

def predict(model, input_features, columns):
    input_df = pd.DataFrame([input_features], columns=columns)
    pred = model.predict(input_df)

    return "Malignant" if pred[0] == 1 else "Benign"