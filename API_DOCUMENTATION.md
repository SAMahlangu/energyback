# Energy App Backend API Documentation

## Overview
Flask REST API for the National Energy Analytics & Forecasting System (NEAFS) with ML-powered predictions.

## Base URL
```
http://localhost:5000
```

## Endpoints

### 1. Health Check

#### GET `/hello`
Simple connectivity test
- **Response**: 200 OK
```json
{
  "message": "Hello from Flask! Your React app is connected to the backend."
}
```

---

### 2. System Status

#### GET `/api/status`
Get current system status and model information
- **Response**: 200 OK
```json
{
  "status": "Running",
  "app": "National Energy Analytics & Forecasting System",
  "models_loaded": true,
  "available_models": [
    "LinearRegression",
    "RandomForest",
    "XGBoost"
  ]
}
```

---

### 3. Models Information

#### GET `/api/models`
Get detailed information about loaded models
- **Response**: 200 OK
```json
{
  "available": true,
  "models": [
    {
      "name": "Linear Regression",
      "key": "linear",
      "type": "Regression",
      "status": "loaded"
    },
    {
      "name": "Random Forest",
      "key": "rf",
      "type": "Ensemble Regression",
      "status": "loaded"
    },
    {
      "name": "XGBoost",
      "key": "xgb",
      "type": "Gradient Boost Regression",
      "status": "loaded"
    }
  ]
}
```

---

### 4. Energy Prediction

#### POST `/api/predict`
Predict energy consumption using ML models

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**
```json
{
  "features": [values for each feature as array],
  "model": "linear" | "rf" | "xgb" | "all"
}
```

**Parameters:**
- `features` (required): Array of numerical feature values
- `model` (optional): Which model to use. Default: "all"
  - `"linear"`: Linear Regression only
  - `"rf"`: Random Forest only
  - `"xgb"`: XGBoost only
  - `"all"`: All three models + ensemble average

**Success Response:** 200 OK
```json
{
  "success": true,
  "predictions": {
    "linear_regression": {
      "prediction": 45230.5,
      "unit": "kWh",
      "model_name": "Linear Regression"
    },
    "random_forest": {
      "prediction": 48900.2,
      "unit": "kWh",
      "model_name": "Random Forest"
    },
    "xgboost": {
      "prediction": 47650.8,
      "unit": "kWh",
      "model_name": "XGBoost"
    },
    "ensemble_average": {
      "prediction": 47260.5,
      "unit": "kWh",
      "model_name": "Ensemble Average (All Models)",
      "confidence": "High"
    }
  },
  "status_code": 200
}
```

**Error Response - Bad Request:** 400
```json
{
  "error": "Missing required field: features"
}
```

**Error Response - Models Not Available:** 503
```json
{
  "error": "No models available for prediction"
}
```

**Error Response - Server Error:** 500
```json
{
  "error": "Internal server error",
  "details": "Error message details"
}
```

---

## Example Usage

### Using cURL

Get models info:
```bash
curl http://localhost:5000/api/models
```

Make prediction with all models:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [1500, 10, 2, 25, 180000],
    "model": "all"
  }'
```

Make prediction with specific model:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [1500, 10, 2, 25, 180000],
    "model": "xgb"
  }'
```

### Using Python Requests

```python
import requests

url = "http://localhost:5000/api/predict"
payload = {
    "features": [1500, 10, 2, 25, 180000],
    "model": "all"
}

response = requests.post(url, json=payload)
predictions = response.json()
print(predictions)
```

### Using JavaScript/Axios

```javascript
const axios = require('axios');

const predictEnergy = async (features, model = 'all') => {
  try {
    const response = await axios.post('http://localhost:5000/api/predict', {
      features: features,
      model: model
    });
    return response.data.predictions;
  } catch (error) {
    console.error('Prediction error:', error);
  }
};

// Usage
predictEnergy([1500, 10, 2, 25, 180000], 'all').then(predictions => {
  console.log(predictions);
});
```

---

## Features Required for Prediction

Based on the trained models, you'll need to provide features in the correct order. This should match the feature engineering done in the notebook:

1. Building size (m²)
2. Number of floors
3. Occupancy classification (encoded)
4. Entity type (encoded)
5. Size category / Energy intensity metric
6. (Additional engineered features from the notebook)

**Note**: Refer to the Jupyter notebook to understand the exact feature engineering pipeline.

---

## Error Codes

| Code | Meaning |
|------|---------|
| 200 | Success |
| 400 | Bad Request (missing/invalid fields) |
| 500 | Internal Server Error |
| 503 | Service Unavailable (models not loaded) |

---

## CORS Support

All endpoints support CORS for cross-origin requests from the React frontend.

---

## Dependencies

See `requirements.txt` for all Python dependencies:
- Flask
- flask-cors
- scikit-learn
- xgboost
- joblib
- pandas
- numpy

---

## Next Steps

1. Run the backend: `python app.py`
2. Test endpoints using the examples above
3. Integrate with React frontend using axios
4. Build prediction forms in the NEAFS page
5. Display results with visualizations
