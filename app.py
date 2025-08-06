from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load Random Forest model and label encoders
rf_model = joblib.load('model/rf_model.pkl')
rf_label_encoders = joblib.load('model/label_encoders.pkl')

# Load SVM model, scaler, and encoder
svm_model = joblib.load('model/personality_model.pkl')
scaler = joblib.load('model/scaler.pkl')


@app.route('/')
def index():
    return render_template('index.html')  # Main index to choose model


@app.route('/home')
def home_rf():
    return render_template('home.html')  # For Random Forest


@app.route('/home-svm')
def home_svm():
    return render_template('home_svm.html')  # For SVM


# ------------------- RANDOM FOREST PREDICTION ------------------- #
@app.route('/predict', methods=['POST'])
def predict_rf():
    try:
        data = {
            'Time_spent_Alone': float(request.form['time_alone']),
            'Stage_fear': request.form['stage_fear'],
            'Social_event_attendance': float(request.form['social_events']),
            'Going_outside': float(request.form['going_outside']),
            'Drained_after_socializing': request.form['drained'],
            'Friends_circle_size': float(request.form['friends_circle']),
            'Post_frequency': float(request.form['post_frequency'])
        }

        df = pd.DataFrame([data])

        # Encode categorical features using RF encoders
        df['Stage_fear'] = rf_label_encoders['Stage_fear'].transform(df['Stage_fear'])
        df['Drained_after_socializing'] = rf_label_encoders['Drained_after_socializing'].transform(df['Drained_after_socializing'])

        # Predict
        prediction = rf_model.predict(df)
        probability = rf_model.predict_proba(df)

        personality = 'Extrovert' if prediction[0] == 1 else 'Introvert'
        confidence = round(max(probability[0]) * 100, 2)

        feature_importance = dict(zip(df.columns, rf_model.feature_importances_))

        return render_template('result.html',
                               personality=personality,
                               confidence=confidence,
                               feature_importance=feature_importance)

    except Exception as e:
        return render_template('home.html', error=str(e))


@app.route('/predict-svm', methods=['POST'])
def predict_svm():
    try:
        data = {
            'Time_spent_Alone': float(request.form['time_alone']),
            'Stage_fear': request.form['stage_fear'],
            'Social_event_attendance': float(request.form['social_events']),
            'Going_outside': float(request.form['going_outside']),
            'Drained_after_socializing': request.form['drained'],
            'Friends_circle_size': float(request.form['friends']),
            'Post_frequency': float(request.form['post_freq'])
        }

        df = pd.DataFrame([data])

        # Use RF label encoders as fallback
        df['Stage_fear'] = rf_label_encoders['Stage_fear'].transform(df['Stage_fear'])
        df['Drained_after_socializing'] = rf_label_encoders['Drained_after_socializing'].transform(df['Drained_after_socializing'])

        # Scale features
        scaled_data = scaler.transform(df)

        prediction = svm_model.predict(scaled_data)[0]
        probability = svm_model.predict_proba(scaled_data)[0]

        # Debug print to check raw probabilities
        print(f"Raw probabilities: {probability}")

        # Ensure probabilities are properly scaled
        extrovert_prob = probability[1] if svm_model.classes_[1] == 1 else probability[0]
        introvert_prob = probability[0] if svm_model.classes_[0] == 0 else probability[1]

        result = {
    'prediction': 'Extrovert' if prediction == 1 else 'Introvert',
    'confidence': round(max(extrovert_prob, introvert_prob) * 100, 1)  # Round to 1 decimal place once
}

        # Debug print to check final values
        print(f"Result: {result}")

        return render_template('results.html', result=result)

    except Exception as e:
        return render_template('home_svm.html', error=str(e))


if __name__ == '__main__':
    app.run(debug=True)
