from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import pandas as pd

BosData=pd.read_csv('BostonHousing.csv')
X=BosData.iloc[:,0:11]
y=BosData.iloc[:,13]
Xtrain,Xtest,ytrain,ytest=\
train_test_split(X,y,test_size=0.2,random_state=5)
reg=LinearRegression()
reg.fit(Xtrain,ytrain)

ytrainpredict=reg.predict(Xtrain)
mse=mean_squared_error(ytrain, ytrainpredict)
r2=r2_score(ytrain,ytrainpredict)

print('Train MSE=',mse)
print('Train R2 score=',r2)
print('/n')
ytestpredict=reg.predict(Xtest)
mse=mean_squared_error(ytest,ytestpredict)
r2=r2_score(ytest,ytestpredict)
print('Test MSE=',mse)
print('Test R2 score=',r2)