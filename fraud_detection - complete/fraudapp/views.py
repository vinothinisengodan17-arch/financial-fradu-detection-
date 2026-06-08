from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login as auth_login
from django.contrib.auth.models import User
import joblib
import numpy as np

# 1. Load the models, scaler, and encoders globally (loads once on server start)
xgb_model = joblib.load('model/xgboost_fraud_model.pkl')
lgb_model = joblib.load('model/lightgbm_fraud_model.pkl')
scaler = joblib.load('model/scaler.pkl')
type_encoder = joblib.load('model/type_encoder.pkl')

feature_names = ['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']

# Home views
def home(request):
    return render(request, 'index.html')

def about(request):
    return render(request, 'about.html')

def result_page(request):
    return render(request, 'result.html')

# Predict fraud
def predict(request):
    if request.method == "POST":
        try:
            # 1. Get form data
            data = {
                'type': request.POST.get('type'),
                'amount': float(request.POST.get('amount')),
                'oldbalanceOrg': float(request.POST.get('oldbalanceOrg')),
                'newbalanceOrig': float(request.POST.get('newbalanceOrig')),
                'oldbalanceDest': float(request.POST.get('oldbalanceDest')),
                'newbalanceDest': float(request.POST.get('newbalanceDest'))
            }
            
            # 2. Allow user to select algorithm, default to xgboost if not provided
            algorithm = request.POST.get('algorithm', 'xgboost')

            # 3. Preprocess the categorical 'type' feature
            data['type'] = type_encoder.transform([data['type']])[0]
            
            # 4. Reshape and scale the data
            input_data = np.array([data[feature] for feature in feature_names]).reshape(1, -1)
            scaled_data = scaler.transform(input_data)
            
            # 5. Predict probabilities based on selected model
            if algorithm == 'lightgbm':
                # Use predict_proba to get probabilities for [Safe, Fraud]
                probabilities = lgb_model.predict_proba(scaled_data)[0]
                model_used = "LightGBM"
            else:
                probabilities = xgb_model.predict_proba(scaled_data)[0]
                model_used = "XGBoost"
                
            # 6. Process the probabilities
            # probabilities[0] is Safe, probabilities[1] is Fraud
            is_fraud = probabilities[1] > 0.5 
            result = "Fraudulent" if is_fraud else "Not Fraudulent"
            
            # Calculate percentages for the frontend graph
            safe_prob = round(probabilities[0] * 100, 1)
            fraud_prob = round(probabilities[1] * 100, 1)
            
            # The confidence is just the higher of the two percentages
            confidence = fraud_prob if is_fraud else safe_prob
            
            # 7. Return to result page with all necessary data
            return render(request, 'result.html', {
                'result': result, 
                'model_used': model_used,
                'confidence': confidence,
                'safe_prob': safe_prob,
                'fraud_prob': fraud_prob
            })
            
        except Exception as e:
            # Catch any errors (e.g., missing data, wrong data types)
            print(f"Error during prediction: {e}")
            return render(request, 'result.html', {
                'result': 'Error',
                'error_message': 'An error occurred during prediction. Please check your inputs.'
            })
            
    # If request is GET, just show the form
    return render(request, 'predict.html')

# Login view
def login(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user:
            auth_login(request, user)
            return redirect('/predict')
        return render(request, 'login.html', {'error': 'Invalid username or password'})
    return render(request, 'login.html')

# Register view
def register(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        confirm_password = request.POST.get('confirm-password')
        email = request.POST.get('email')

        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {'error': 'Username already exists'})

        if password != confirm_password:
            return render(request, 'register.html', {'error': 'Passwords do not match'})

        User.objects.create_user(username=username, email=email, password=password)
        return redirect('/login')
        
    return render(request, 'register.html')