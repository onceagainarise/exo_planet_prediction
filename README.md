# 🌌 Exoplanet Classification Web Application

A responsive, interactive web application for predicting exoplanet classifications using a pre-trained XGBoost model. This tool classifies Kepler Objects of Interest (KOI) as either **CANDIDATE** exoplanets or **FALSE POSITIVE** detections.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-orange.svg)

## ✨ Features

### 🎯 Core Functionality
- **Real-time Predictions**: Input orbital and stellar parameters to get instant exoplanet classification
- **Batch Processing**: Upload CSV files for bulk predictions
- **Feature Importance Visualization**: Interactive bar chart showing top contributing features
- **Confidence Scoring**: Visual confidence meter with percentage display

### 🎨 User Interface
- **Modern Dark Theme**: Beautiful gradient-based design with smooth animations
- **Fully Responsive**: Optimized for desktop, tablet, and mobile devices
- **Interactive Tooltips**: Hover over feature labels for detailed descriptions
- **Loading Animations**: Smooth transitions and loading states
- **Color-coded Results**: Green for CANDIDATE, red for FALSE POSITIVE

### 📊 Input Features
The model uses 16 base features plus 6 engineered features:

#### Orbital Parameters
- `koi_period` - Orbital period (days)
- `koi_impact` - Impact parameter
- `koi_duration` - Transit duration (hours)
- `koi_depth` - Transit depth (ppm)

#### Planet Parameters
- `koi_prad` - Planet radius (Earth radii)
- `koi_teq` - Equilibrium temperature (K)
- `koi_insol` - Insolation flux (Earth flux)

#### Detection Parameters
- `koi_model_snr` - Transit signal-to-noise ratio

#### Stellar Parameters
- `koi_steff` - Stellar effective temperature (K)
- `koi_slogg` - Stellar surface gravity (log10(cm/s²))
- `koi_srad` - Stellar radius (Solar radii)
- `koi_kepmag` - Kepler magnitude

#### False Positive Flags
- `koi_fpflag_nt` - Not transit-like flag (0 or 1)
- `koi_fpflag_ss` - Stellar eclipse flag (0 or 1)
- `koi_fpflag_co` - Centroid offset flag (0 or 1)
- `koi_fpflag_ec` - Ephemeris match flag (0 or 1)

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**
```bash
cd c:\Projects\Nasa_space_app_challenge\main_model
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Verify model files exist**
Ensure the following files are in the `model/` directory:
- `exoplanet_xgb_gpu.json`
- `exoplanet_xgb_gpu_scaler.pkl`
- `exoplanet_xgb_gpu_imputer.pkl`
- `exoplanet_xgb_gpu_label_encoder.pkl`
- `exoplanet_xgb_gpu_features.pkl`

### Running the Application

1. **Start the Flask server**
```bash
python app.py
```

2. **Open your browser**
Navigate to: `http://localhost:5000`

3. **Start predicting!**
- Fill in the feature values manually
- Click "Fill Example Data" for a quick test
- Or upload a CSV file for batch predictions

## 📁 Project Structure

```
main_model/
├── app.py                          # Flask backend API
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── model/                          # Pre-trained model files
│   ├── exoplanet_xgb_gpu.json
│   ├── exoplanet_xgb_gpu_scaler.pkl
│   ├── exoplanet_xgb_gpu_imputer.pkl
│   ├── exoplanet_xgb_gpu_label_encoder.pkl
│   └── exoplanet_xgb_gpu_features.pkl
├── templates/
│   └── index.html                  # Main HTML page
└── static/
    ├── css/
    │   └── styles.css              # Stylesheet
    └── js/
        └── app.js                  # Frontend JavaScript
```

## 🔧 API Endpoints

### `POST /api/predict`
Make a single prediction.

**Request Body:**
```json
{
  "koi_period": 3.52474859,
  "koi_impact": 0.146,
  "koi_duration": 2.95750,
  "koi_depth": 615.8,
  "koi_prad": 2.26,
  "koi_teq": 1769,
  "koi_insol": 318.021,
  "koi_model_snr": 35.8,
  "koi_steff": 5455,
  "koi_slogg": 4.467,
  "koi_srad": 0.927,
  "koi_kepmag": 15.347,
  "koi_fpflag_nt": 0,
  "koi_fpflag_ss": 0,
  "koi_fpflag_co": 0,
  "koi_fpflag_ec": 0
}
```

**Response:**
```json
{
  "prediction": "CANDIDATE",
  "probability": 0.95,
  "confidence": 95.0
}
```

### `POST /api/batch-predict`
Make predictions for multiple entries.

**Request Body:**
```json
{
  "rows": [
    { /* feature values */ },
    { /* feature values */ }
  ]
}
```

**Response:**
```json
{
  "results": [
    {
      "input": { /* original input */ },
      "prediction": "CANDIDATE",
      "probability": 0.95,
      "confidence": 95.0
    }
  ]
}
```

### `GET /api/feature-importance`
Get feature importance data.

**Response:**
```json
{
  "features": ["feature1", "feature2", ...],
  "importance": [100, 85, ...]
}
```

## 📊 Batch Processing

### CSV Format
Create a CSV file with the following columns (header row required):
```csv
koi_period,koi_impact,koi_duration,koi_depth,koi_prad,koi_teq,koi_insol,koi_model_snr,koi_steff,koi_slogg,koi_srad,koi_kepmag,koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec
3.52,0.146,2.95,615.8,2.26,1769,318.021,35.8,5455,4.467,0.927,15.347,0,0,0,0
5.21,0.234,3.12,450.2,1.85,1500,250.5,28.3,5200,4.35,0.85,14.2,0,0,0,0
```

### Upload Process
1. Click "Upload CSV File" button
2. Select your CSV file
3. Wait for processing
4. Click "Download Results" to get predictions

## 🎨 Customization

### Changing Colors
Edit `static/css/styles.css` and modify the CSS variables:
```css
:root {
    --primary-color: #6366f1;
    --success-color: #10b981;
    --danger-color: #ef4444;
    /* ... */
}
```

### Adding New Features
1. Update the feature list in `app.py`
2. Add corresponding input fields in `templates/index.html`
3. Update the feature engineering function if needed

## 🧪 Testing

### Example Test Data
Use the "Fill Example Data" button to populate the form with valid test data:
- Period: 3.52 days
- Impact: 0.146
- Duration: 2.95 hours
- Depth: 615.8 ppm
- Planet Radius: 2.26 Earth radii
- Temperature: 1769 K
- And more...

## 🐛 Troubleshooting

### Model Files Not Found
**Error:** `FileNotFoundError: model files not found`
**Solution:** Ensure all `.pkl` and `.json` files are in the `model/` directory

### Port Already in Use
**Error:** `Address already in use`
**Solution:** Change the port in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Use different port
```

### Missing Dependencies
**Error:** `ModuleNotFoundError`
**Solution:** Reinstall requirements:
```bash
pip install -r requirements.txt --force-reinstall
```

## 📈 Model Information

- **Algorithm:** XGBoost (Extreme Gradient Boosting)
- **Training Data:** Kepler Exoplanet Dataset
- **Features:** 22 total (16 base + 6 engineered)
- **Classes:** CANDIDATE, FALSE POSITIVE
- **Preprocessing:** SimpleImputer (median) + RobustScaler

### Feature Engineering
The model automatically creates these derived features:
1. `density_proxy` = koi_prad / (koi_period^(1/3))
2. `depth_radius_ratio` = koi_depth / (koi_prad^2)
3. `temp_ratio` = koi_teq / koi_steff
4. `total_fp_flags` = sum of all false positive flags
5. `snr_depth_product` = koi_model_snr × koi_depth
6. `habitability_index` = koi_prad × sqrt(koi_insol)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is part of the NASA Space Apps Challenge.

## 🙏 Acknowledgments

- **NASA Kepler Mission** for the exoplanet data
- **XGBoost Team** for the machine learning framework
- **Flask Team** for the web framework

## 📧 Support

For issues or questions, please open an issue on the project repository.

---

**Made with ❤️ for the NASA Space Apps Challenge**
