import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import feature_eng
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

train = feature_eng.doit(train)
test = feature_eng.doit(test)
train, test = feature_eng.ticket_grouped(train, test)
train, test = feature_eng.cabin(train, test)
train, test = feature_eng.dummies(train, test, columns = ['Pclass', 'Sex', 'Embarked', 'Cabin_Letter', 'Fam_size', 'Ticket_Lett'])

#print(train.info())
rf = RandomForestClassifier(max_features='sqrt',
                                oob_score=True,
                                random_state=1,
                                n_jobs=-1)

param_grid = { "criterion"   : ["gini", "entropy"],
             "min_samples_leaf" : [1,5,10],
             "min_samples_split" : [2, 4, 10, 12, 16],
             "n_estimators": [50, 100, 400, 700, 1000]}

gs = GridSearchCV(estimator=rf,
                  param_grid=param_grid,
                  scoring='accuracy',
                  cv=3,
                  n_jobs=-1)

gs = gs.fit(train.iloc[:, 2:], train.iloc[:, 1])



rf = RandomForestClassifier(criterion='entropy', n_estimators=50, min_samples_split=16, min_samples_leaf=1, max_features='sqrt',
                             oob_score=True, random_state=1, n_jobs=-1)
rf.fit(train.iloc[:, 2:], train.iloc[:, 1])
print("%.4f" % rf.oob_score_)

predictions = rf.predict(test.iloc[:, 1:])
predictions = pd.DataFrame(predictions, columns=['Survived'])
predictions = pd.concat((test.iloc[:, 0], predictions), axis = 1)
predictions.to_csv('submission2.csv', index = False)