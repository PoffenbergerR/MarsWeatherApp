import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
import json


#*
file = "data/MarsWeatherData.json"

mars_json = json.load(open(file))

mars = pd.DataFrame(mars_json["soles"])

print("Mars data loaded!")
print("\ncolumns:")
print((mars.columns))


print("\nFirst 5 rows:")
print(mars.head())

columns = [
    'sol',
    'ls',
    'pressure',
    'min_gts_temp',
    'max_gts_temp',
    'max_temp'
]
mars[columns] = mars[columns].apply(
    pd.to_numeric,
    errors='coerce'
)
mars = mars.dropna(subset=columns)

x = mars[[
    'sol',
    'ls',
    'pressure',
    'min_gts_temp',
    'max_gts_temp'
]]

y = mars["max_temp"]

print("\n Random Forest Inputs:")
print(x.head())

print("\nPredicting")
print(y.head())



x_train,x_test, y_train, y_test = train_test_split(x,y,test_size = 0.2, random_state=30)

model = RandomForestRegressor(n_estimators=90, random_state=30)

model.fit(x_train, y_train)

predictions = model.predict(x_test)
print('\npredicted temperatures:')
print(predictions[:10])

print('\nreal temperatures')
print(y_test.head(10).values)


mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test,predictions)

print('\nresults:')
print('Mean Absolute Error:', mae)
print("R2 score:", r2)

plt.plot(y_test.values, label='actual temperature')
plt.plot(predictions, label='predicted temperature', color='red')

plt.xlabel('actual temperature')
plt.ylabel('predicted temperature')
plt.title('mars temperature: actual vs prediction')
plt.legend()
plt.show()