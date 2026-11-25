import pandas as pd
import json
import pickle
from sklearn.metrics import mean_squared_error , mean_absolute_error , r2_score
import numpy as np

test_df = pd.read_csv("layer_data/second_layer/x_merged_train.csv")


test_input = test_df.iloc[: , 0:-1]
test_target = test_df.iloc[: , -1]

model = pickle.load(open("rossman_model.pkl" , 'rb'))

test_preds = model.predict(test_input)

def calc_metrics(test_target , test_preds):
    rmse = np.sqrt(mean_squared_error(test_target , test_preds))
    mae = mean_absolute_error(test_target , test_preds)
    r2 = r2_score(test_target , test_preds)

    return rmse , mae , r2

rmse , mae , r2 = calc_metrics(test_target , test_preds)

metrics = {
    'RMSE': rmse,
    'MAE': mae,
    'R2': r2
}

with open('rossman_metrics.json' , 'w') as f:
    json.dump(metrics , f)
