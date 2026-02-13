# ML Models Configuration

This directory contains the pre-trained machine learning models for energy consumption prediction.

## Models Included

### 1. Linear Regression (`LinearRegression_energy_model.joblib`)
- **Type**: Simple linear regression model
- **Use Case**: Quick baseline predictions
- **Speed**: Very fast
- **Accuracy**: Good for linear relationships

### 2. Random Forest (`RandomForest_energy_model.joblib`)
- **Type**: Ensemble method (multiple decision trees)
- **Use Case**: Balanced accuracy and interpretability
- **Speed**: Medium
- **Accuracy**: Very good for complex patterns

### 3. XGBoost (`XGBoost_energy_model.joblib`)
- **Type**: Gradient boosting model
- **Use Case**: Best accuracy for predictions
- **Speed**: Medium to Slow
- **Accuracy**: Excellent, typically best performer

## API Endpoints

### Get Models Info
```
GET /api/models
```
Returns available models and their status.

**Response:**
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
    ...
  ]
}
```

### Make Predictions
```
POST /api/predict
```

**Request Body:**
```json
{
  "features": [array of numerical feature values],
  "model": "linear" | "rf" | "xgb" | "all"
}
```

**Examples:**

Single Model Prediction:
```json
{
  "features": [1500, 10, 2, 250000],
  "model": "rf"
}
```

All Models (Ensemble):
```json
{
  "features": [1500, 10, 2, 250000],
  "model": "all"
}
```

**Response:**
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
      "model_name": "Ensemble Average",
      "confidence": "High"
    }
  }
}
```

## Feature Requirements

The models expect features in a specific order. Based on the notebook, typical features include:
- Building size (m²)
- Number of floors
- Occupancy type (encoded)
- Building type (encoded)
- Location data (encoded)
- Historical energy usage
- Weather-related features

## Error Handling

- `400 Bad Request`: Missing required fields in request
- `503 Service Unavailable`: Models not loaded
- `500 Internal Server Error`: Prediction failed

## Usage in Frontend

Example React code to use the prediction API:

```javascript
async function predictEnergy(features, modelType = 'all') {
  const response = await axios.post('/api/predict', {
    features: features,
    model: modelType
  });
  return response.data.predictions;
}
```

## Next Steps

After you understand the models:
1. Analyze the Jupyter notebook to understand feature engineering
2. Create input forms in React for users to input data
3. Display predictions with visualizations
4. Build confidence intervals and feature importance charts
