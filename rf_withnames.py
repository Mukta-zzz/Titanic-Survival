import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import feature_eng
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

train = feature_eng.doit(train)
test = feature_eng.doit(test)
train, test = feature_eng.ticket_grouped(train, test)
train, test = feature_eng.cabin(train, test)
train, test = feature_eng.names(train,test)

train, test = feature_eng.dummies(train, test, columns = ['Pclass', 'Sex', 'Embarked', 'Cabin_Letter', 'Fam_size', 'Ticket_Lett', 'Name_Title'])

#print(train.info())
rf = RandomForestClassifier(criterion='entropy', n_estimators=50, min_samples_split=16, min_samples_leaf=1, max_features='sqrt',
                             oob_score=True, random_state=1, n_jobs=-1)
rf.fit(train.iloc[:, 2:], train.iloc[:, 1])
print("%.4f" % rf.oob_score_)

predictions = rf.predict(test.iloc[:, 1:])
predictions = pd.DataFrame(predictions, columns=['Survived'])
predictions = pd.concat((test.iloc[:, 0], predictions), axis = 1)
predictions.to_csv('submission3.csv', index = False)
