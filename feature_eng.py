import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#train = pd.read_csv("train.csv")
#test = pd.read_csv("test.csv")

def doit(df):
    #df = df.drop(['Name'], axis=1)
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Fam_size'] = np.where((df['SibSp']+df['Parch']) == 0 , 'Solo',np.where((df['SibSp']+df['Parch']) <= 3,'Nuclear', 'Big'))
    df =df.drop(['SibSp', 'Parch'], axis=1)
    df['Embarked'] = df['Embarked'].fillna('S')
    df['Fare'] = df['Fare'].fillna(df['Fare'].mean())
    return df
#train = doit(train)
#test = doit(test)
def names(train, test):
    for i in [train, test]:
        i['Name_Len'] = i['Name'].apply(lambda x: len(x))
        i['Name_Title'] = i['Name'].apply(lambda x: x.split(',')[1]).apply(lambda x: x.split()[0])
        del i['Name']
    return train, test

def titles_grouped(train, test):
    for i in [train, test]:
        i['Name_Title'] = np.where((i['Name_Title']).isin(['Mr.', 'Mrs.', 'Miss.', 'Master.', 'Dr.']),
                                   i['Name_Title'], 'other')
    return train, test

def ticket_grouped(train, test):
    for i in [train, test]:
        i['Ticket_Lett'] = i['Ticket'].apply(lambda x: str(x)[0])
        i['Ticket_Lett'] = i['Ticket_Lett'].apply(lambda x: str(x))
        i['Ticket_Lett'] = np.where((i['Ticket_Lett']).isin(['1', '2', '3', 'S', 'P', 'C', 'A']), i['Ticket_Lett'],
                                   np.where((i['Ticket_Lett']).isin(['W', '4', '7', '6', 'L', '5', '8']),
                                            'Low_ticket', 'Other_ticket'))
        i['Ticket_Len'] = i['Ticket'].apply(lambda x: len(x))
        del i['Ticket']
    return train, test

def cabin(train, test):
    for i in [train, test]:
        i['Cabin_Letter'] = i['Cabin'].apply(lambda x: str(x)[0])
        del i['Cabin']
    return train, test

def dummies(train, test, columns = ['Pclass', 'Sex', 'Embarked', 'Cabin_Letter']):
    for column in columns:
        train[column] = train[column].apply(lambda x: str(x))
        test[column] = test[column].apply(lambda x: str(x))
        good_cols = [column+'_'+i for i in train[column].unique() if i in test[column].unique()]
        train = pd.concat((train, pd.get_dummies(train[column], prefix = column)[good_cols]), axis = 1)
        test = pd.concat((test, pd.get_dummies(test[column], prefix = column)[good_cols]), axis = 1)
        del train[column]
        del test[column]
    return train, test

#train, test = ticket_grouped(train, test)
#train, test = cabin(train, test)
#train, test = dummies(train, test)

#print(train.info())