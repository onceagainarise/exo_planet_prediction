from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import json
import os

app = Flask(__name__)
CORS(app)

# Global variables for model and preprocessors
model = None
scaler = None
imputer = None
label_encoder = None
feature_names = None
feature_importance = None

def load_model_and_preprocessors():
    """Load the trained model and preprocessing objects"""
    global model, scaler, imputer, label_encoder, feature_names, feature_importance
    
    model_dir = 'model'
    
    try:
        # Load XGBoost model
        model = xgb.Booster()
        model.load_model(os.path.join(model_dir, 'exoplanet_xgb_gpu.json'))
        print("✓ XGBoost model loaded successfully")
        
        # Load preprocessors using joblib (same as how they were saved)
        scaler = joblib.load(os.path.join(model_dir, 'exoplanet_xgb_gpu_scaler.pkl'))
        print("✓ Scaler loaded successfully")
        
        imputer = joblib.load(os.path.join(model_dir, 'exoplanet_xgb_gpu_imputer.pkl'))
        print("✓ Imputer loaded successfully")
        
        label_encoder = joblib.load(os.path.join(model_dir, 'exoplanet_xgb_gpu_label_encoder.pkl'))
        print("✓ Label encoder loaded successfully")
        
        feature_names = joblib.load(os.path.join(model_dir, 'exoplanet_xgb_gpu_features.pkl'))
        print("✓ Feature names loaded successfully")
        
        # Get feature importance from the model
        importance_dict = model.get_score(importance_type='weight')
        feature_importance = {k: float(v) for k, v in importance_dict.items()}
        print("✓ Feature importance extracted")
        
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def engineer_features(df):
    """Apply feature engineering as done during training"""
    X = df.copy()
    
    # Density proxy
    if 'koi_prad' in X.columns and 'koi_period' in X.columns:
        X['density_proxy'] = X['koi_prad'] / (X['koi_period'] ** (1/3))
    
    # Depth radius ratio
    if 'koi_depth' in X.columns and 'koi_prad' in X.columns:
        X['depth_radius_ratio'] = X['koi_depth'] / (X['koi_prad'] ** 2 + 1e-10)
    
    # Temperature ratio
    if 'koi_teq' in X.columns and 'koi_steff' in X.columns:
        X['temp_ratio'] = X['koi_teq'] / (X['koi_steff'] + 1e-10)
    
    # Total false positive flags
    if all(col in X.columns for col in ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']):
        X['total_fp_flags'] = (X['koi_fpflag_nt'] + X['koi_fpflag_ss'] + 
                                X['koi_fpflag_co'] + X['koi_fpflag_ec'])
    
    # SNR depth product
    if 'koi_model_snr' in X.columns and 'koi_depth' in X.columns:
        X['snr_depth_product'] = X['koi_model_snr'] * X['koi_depth']
    
    # Habitability index
    if 'koi_prad' in X.columns and 'koi_insol' in X.columns:
        X['habitability_index'] = X['koi_prad'] * np.sqrt(X['koi_insol'])
    
    return X

def preprocess_input(input_data):
    """Preprocess input data using the same pipeline as training"""
    # Create DataFrame from input
    df = pd.DataFrame([input_data])
    
    # Apply imputation
    df_imputed = imputer.transform(df)
    df = pd.DataFrame(df_imputed, columns=df.columns)
    
    # Engineer features
    df = engineer_features(df)
    
    # Ensure all expected features are present
    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0
    
    # Select only the features used in training
    df = df[feature_names]
    
    # Scale features
    df_scaled = scaler.transform(df)
    
    return df_scaled

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get input data from request
        data = request.json
        
        # Validate input
        base_features = [
            'koi_period', 'koi_impact', 'koi_duration', 'koi_depth',
            'koi_prad', 'koi_teq', 'koi_insol', 'koi_model_snr',
            'koi_steff', 'koi_slogg', 'koi_srad', 'koi_kepmag',
            'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec'
        ]
        
        input_data = {}
        for feature in base_features:
            if feature in data:
                try:
                    input_data[feature] = float(data[feature])
                except (ValueError, TypeError):
                    return jsonify({
                        'error': f'Invalid value for {feature}. Must be a number.'
                    }), 400
            else:
                # Use NaN for missing values (will be imputed)
                input_data[feature] = np.nan
        
        # Preprocess input
        X_processed = preprocess_input(input_data)
        
        # Convert to DMatrix for XGBoost
        dmatrix = xgb.DMatrix(X_processed, feature_names=feature_names)
        
        # Make prediction
        prediction_proba = model.predict(dmatrix)
        prediction = int(prediction_proba[0] > 0.5)
        
        # Get class label
        class_label = label_encoder.inverse_transform([prediction])[0]
        
        # Get probability
        probability = float(prediction_proba[0]) if prediction == 1 else float(1 - prediction_proba[0])
        
        return jsonify({
            'prediction': class_label,
            'probability': probability,
            'confidence': probability * 100
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}'
        }), 500

@app.route('/api/feature-importance', methods=['GET'])
def get_feature_importance():
    """Return feature importance data"""
    try:
        # Sort by importance
        sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        # Take top 10 features
        top_features = sorted_importance[:10]
        
        return jsonify({
            'features': [f[0] for f in top_features],
            'importance': [f[1] for f in top_features]
        })
    except Exception as e:
        return jsonify({
            'error': f'Error getting feature importance: {str(e)}'
        }), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Handle batch predictions from CSV data"""
    try:
        data = request.json
        rows = data.get('rows', [])
        
        if not rows:
            return jsonify({'error': 'No data provided'}), 400
        
        results = []
        for row in rows:
            try:
                # Preprocess input
                X_processed = preprocess_input(row)
                
                # Convert to DMatrix for XGBoost
                dmatrix = xgb.DMatrix(X_processed, feature_names=feature_names)
                
                # Make prediction
                prediction_proba = model.predict(dmatrix)
                prediction = int(prediction_proba[0] > 0.5)
                
                # Get class label
                class_label = label_encoder.inverse_transform([prediction])[0]
                probability = float(prediction_proba[0]) if prediction == 1 else float(1 - prediction_proba[0])
                
                results.append({
                    'input': row,
                    'prediction': class_label,
                    'probability': probability,
                    'confidence': probability * 100
                })
            except Exception as e:
                results.append({
                    'input': row,
                    'error': str(e)
                })
        
        return jsonify({'results': results})
        
    except Exception as e:
        return jsonify({
            'error': f'Batch prediction error: {str(e)}'
        }), 500

if __name__ == '__main__':
    print("Loading model and preprocessors...")
    if load_model_and_preprocessors():
        print("\n" + "="*50)
        print("🚀 Exoplanet Classification API Ready!")
        print("="*50)
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check the model files.")
