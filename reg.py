from matplotlib import pyplot
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score

#load diabetes dataset
diabetes_x, diabetes_y=datasets.load_diabetes(return_X_y=True)

#use only one feature
diabetes_x=diabetes_x[:, np.newaxis,2]

diabetes_x_train=diabetes_x[:-20]  #everything except last 20
diabetes_x_test=diabetes_x[-20:]   #last 20 values

diabetes_y_train=diabetes_y[:-20]  #everything except last 20
diabetes_y_test=diabetes_x[-20:]   #last 20 values

regr = linear_model.LinearRegression()
regr.fit(diabetes_x_train, diabetes_y_train)

diabetes_y_pred = regr.predict(diabetes_x_test)

print('Coefficients: \n', regr.coef_)
print('Mean squared error: ' , mean_squared_error(diabetes_x_test, diabetes_y_pred))

pyplot.scatter()
pyplot.plot(diabetes_x_test,diabetes_y_pred)

pyplot.show()