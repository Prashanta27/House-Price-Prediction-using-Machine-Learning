#!/usr/bin/env python
# coding: utf-8
#jupyter nbconvert --to script your_notebook.ipynb
# In[1]:


from statistics import median

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from attr import attributes
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# In[2]:


dataset = pd.read_csv('House_price_prediction.csv')
dataset.head(3)


# In[3]:


dataset.info()


# In[4]:


##catagorical Value
dataset["CHAS"].value_counts()


# In[5]:


dataset.describe()


# In[6]:


#get_ipython().run_line_magic('matplotlib', 'inline')


# In[7]:


dataset.hist(bins=50,figsize=(20,15))


# In[8]:


x = dataset.iloc[:,:-1]
y = dataset["MEDV     "]


# In[9]:


x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)


# In[ ]:





# In[10]:


from sklearn.model_selection import StratifiedShuffleSplit
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(dataset,dataset['CHAS']):
    strat_train_set = dataset.loc[train_index]
    strat_test_set = dataset.loc[test_index]


# In[11]:


strat_test_set['CHAS'].value_counts()


# In[12]:


strat_train_set['CHAS'].value_counts()


# Looking For Corealation

# In[13]:


corr_matrics = dataset.corr()


# In[14]:


corr_matrics['MEDV     '].sort_values(ascending = False)


# In[15]:


from pandas.plotting import scatter_matrix
attributes = ['MEDV     ',"RM","ZN","LSTAT    "]
scatter_matrix(dataset[attributes], figsize= (12,8))


# In[ ]:





# Finding Outliar

# In[16]:


dataset.plot(kind='scatter', x='RM',y='MEDV     ',alpha = 0.5)


# In[ ]:





# Trying Out Attribute Combination

# In[17]:


#New Column creation
#dataset["TAXRM"] = dataset["TAX"]/dataset["RM"]
#dataset["TAXRM"]


# In[18]:


dataset.head()


# In[19]:


corr_matrics = dataset.corr()
corr_matrics['MEDV     '].sort_values(ascending = False)


# In[20]:


#dataset.plot(kind='scatter', x='TAXRM',y='MEDV     ',alpha = 0.5)


# In[21]:


dataset = strat_train_set.drop("MEDV     ",axis =1)
dataset_labels = strat_train_set["MEDV     "].copy()


# Missing Attribute
# To take care of missing attribute , you have three option :
# 1.Get rid of the missing data point
# 2.Get ride of whole attribute
# 3.Set the value to some value(0,mean or median)

# In[22]:


#1(Delete every row where null value found)
#a = dataset.dropna(subset=['RM'])


# In[23]:


#2(Delete every column where null value found)
#dataset.drop(column = "RM", axis = 1)


# In[24]:


#median = dataset["RM"].median()
#dataset['RM'].fillna(median)


# In[25]:


#To set any column missing value
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
imputer.fit(dataset)


# In[26]:


x = imputer.transform(dataset)


# In[27]:


dataset_missing_value_handle = pd.DataFrame(x, columns = dataset.columns)


# In[28]:


dataset_missing_value_handle


# In[29]:


#Scikit Learn Design
#Primarily three types of objects
#1.Estimators - It estimates some parameter based on a dataset . Eg. imputer.
#It has a fit method and transform method
#Fit method - Fits the dataset and calculates internal parameter
#2. Transformer - transform method takes input and returns output based on the learning from fit(). It also has a convenience function  called fit_transform() which fits and then transforms.
#3. Predictor - LinearRegression model is an example of predictor . fit() and predict() are two common function. It also gives score function which will evalute the predictions.


# In[ ]:





# Feature Scalling  1. StandardScaller 2. MinMaxScaller

# Creating a pipeline

# In[30]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
my_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')), #You can add more
    ('std_scaller', StandardScaler())
])


# In[31]:


dataset_num_tr = my_pipeline.fit_transform(dataset)
dataset_num_tr.shape


# In[ ]:





# In[ ]:





# Selecting a desire model for house price prediction
# 

# In[32]:


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
#model = LinearRegression()
#model = DecisionTreeRegressor()
model = RandomForestRegressor()
model.fit(dataset_num_tr, dataset_labels)


# In[33]:


some_data = dataset.iloc[:5]


# In[34]:


some_labels = dataset_labels.iloc[:5]


# In[35]:


prepared_data = my_pipeline.transform(some_data)


# In[36]:


prediction = model.predict(prepared_data)
prediction


# In[37]:


list(some_labels)


# In[ ]:





# Evaluating the model

# In[38]:


from sklearn.metrics import mean_squared_error
prediction = model.predict(dataset_num_tr)
mse = mean_squared_error(dataset_labels,prediction)
rmse = np.sqrt(mse)


# In[39]:


rmse


# In[ ]:





# Using better evaluation technique - cross validation

# In[40]:


from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, dataset_num_tr,dataset_labels, scoring="neg_mean_squared_error",cv = 10)
rmse_scores = np.sqrt(-scores)


# In[41]:


rmse_scores


# In[42]:


def print_scores(scores):
    print("Scores:",scores)
    print("Mean:",scores.mean())
    print("Standard Deviation",scores.std())


# In[43]:


print_scores(rmse_scores)


# Saving The Model

# In[44]:


import pickle


# In[45]:


pickle.dump(model, open("House_price_prediction.pkl",'wb'))


# In[ ]:





# Testing the model on test data

# In[46]:


X_test = strat_test_set.drop("MEDV     ",axis =1)
Y_test = strat_test_set["MEDV     "].copy()
X_test_prepared = my_pipeline.transform(X_test)
final_prediction = model.predict(X_test_prepared)
final_mse = mean_squared_error(Y_test,final_prediction)
final_rmse= np.sqrt(final_mse)


# In[47]:


final_prediction


# In[48]:


final_rmse


# In[49]:


prepared_data[0]


# In[ ]:




