# Mars Weather / Machine Learning

We use LSTM, a machine learning model, to predict daily weather on Mars with a comparison result of the actual daily weather. The data is pulled from NASA, https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json. That data is then used to train the model to output predictions for the next day.


## The UI features
Temperature and pressure can have their unit of measurements switched between Kelvin, Celusius, and Fahrenheit, and Pascal (Pa), Millibar (mbar), and standard atmosphere (atm).

Displays actual weather information pulled from Curiosity located at Gale Crater, Mars.

Displays weather predictions made by the LSTM model based on multivariate time series historical data.

The Mars Weather Data file is updated along with the LSTM predictions daily, or when ran again after a day has passed.

In the calendar box, you select the date you want the UI to display information for. The information right below it will fill with the coresponding actual and predicted weather data, so you have a comparison of our results to the real waether.

This will run on most computer software besides mobile devices.
Mobile devices have not been tested if this will operaate on them.

## How to run the streamlit app

1. install local dependencies
` pip install -r requirements.txt `
2. Make sure your terminal is in the MarsWeatherApp directory where app.py is located. 
3. Then in the terminal type 
` streamlit run app.py `

## Authors

Rachael Poffenberger, Andrew Whetzel

## License

No Licensing listed right now 