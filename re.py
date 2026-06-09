from matplotlib import pyplot
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score

#load diabetes dataset
pressure_x, pressure_y=datasets.load_pressure(return_X_y=True)

#use only one feature
pressure_x=pressure_x[:, np.newaxis,2]

pressure_x_train=pressure_x[:-20]  #everything except last 20
pressure_x_test=pressure_x[-20:]   #last 20 values

pressure_y_train=pressure_y[:-20]  #everything except last 20
pressure_y_test=pressure_x[-20:]   #last 20 values

regr = linear_model.LinearRegression()
regr.fit(pressure_x_train, pressure_y_train)

pressure_y_pred = regr.predict(pressure_x_test)

print('Coefficients: \n', regr.coef_)
print('Mean squared error: ' , mean_squared_error(pressure_x_test, pressure_y_pred))

pyplot.scatter()
pyplot.plot(pressure_x_test,pressure_y_pred)

pyplot.show()