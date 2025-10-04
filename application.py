from flask import Flask, request, render_template, flash
import pickle
import numpy as np
import pandas as pd 
from sklearn.preprocessing import StandardScaler
app = Flask(__name__)
app.secret_key = "devkey"   

# Load the saved models and scaler
ridge_model = pickle.load(open('ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('scaler.pkl', 'rb'))

FEATURE_COLUMNS = ['Temperature', 'RH', 'Ws', 'Rain', 'FFMC', 'DMC', 'ISI', 'Classes', 'Region']

@app.route("/")
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'POST':
        try:
            
            Temperature = float(request.form.get('Temperature'))
            RH = float(request.form.get('RH'))
            Ws = float(request.form.get('Ws'))
            Rain = float(request.form.get('Rain'))
            FFMC = float(request.form.get('FFMC'))
            DMC = float(request.form.get('DMC'))
            ISI = float(request.form.get('ISI'))
            Classes = float(request.form.get('Classes'))
            Region = float(request.form.get('Region'))


            new_data = pd.DataFrame(
                [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]],
                columns=FEATURE_COLUMNS
            )
            
            
            new_data_scaled = standard_scaler.transform(new_data)
            result = ridge_model.predict(new_data_scaled)
            
            
            return render_template('index.html', results=round(float(result[0]), 4))

        except Exception as e:
        
            app.logger.exception("Prediction error")
            flash(f"Error during prediction: {str(e)}. Check your inputs and server logs.")
            return render_template('index.html', results=None), 400
    else:
        return render_template('index.html')


if __name__ == "__main__":
    app.run(host="0.0.0.0")