import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import pickle

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor , RandomForestRegressor , VotingRegressor


train_df = pd.read_csv('layer_data/second_layer/x_merged_train.csv')

train_input = train_df.iloc[: , 0:-1]
train_target = train_df.iloc[: , -1]
estimators = [
    ('DT', DecisionTreeRegressor(random_state = 42 , max_depth=10)),
    ('RF', RandomForestRegressor(random_state = 42 , max_depth=10 , max_samples = 0.8 , max_features = 0.8)),
    ('ET', ExtraTreesRegressor(random_state = 42 , max_depth=10 , n_estimators=200 , 
    min_samples_split=7 , min_samples_leaf=4 , max_samples = 0.7 , max_features = 0.8 , bootstrap=
    True))
]

model = VotingRegressor(estimators = estimators , n_jobs=4 , weights=[0.15 , 0.35 , 0.5])

model.fit(train_input , train_target)

pickle.dump(model , open('rossman_model.pkl' , 'wb'))
