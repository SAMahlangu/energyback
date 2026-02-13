from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from dotenv import load_dotenv
import joblib
import numpy as np
import pandas as pd
import logging

load_dotenv()

app = Flask(__name__)
CORS(app)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load ML models - National Energy Analytics & Forecasting System (NEAFS)
# NOTE:
# These regression models are optional. If the files are not present, the
# /api/predict endpoint will fall back to a rule-based heuristic calculation
# so the frontend continues to work.
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models', 'National Energy Analytics & Forecasting System')

try:
    lr_model = joblib.load(os.path.join(MODEL_DIR, 'LinearRegression_energy_model.joblib'))
    rf_model = joblib.load(os.path.join(MODEL_DIR, 'RandomForest_energy_model.joblib'))
    xgb_model = joblib.load(os.path.join(MODEL_DIR, 'XGBoost_energy_model.joblib'))
    logger.info("All NEAFS ML models loaded successfully")
except Exception as e:
    logger.warning(f"NEAFS regression model files not found or failed to load: {e}")
    lr_model = rf_model = xgb_model = None

# Load ML models - Building Classification
BC_MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models', 'building classification')

try:
    bc_model = joblib.load(os.path.join(BC_MODEL_DIR, 'building_xgb_model.pkl'))
    bc_encoder = joblib.load(os.path.join(BC_MODEL_DIR, 'building_label_encoder.pkl'))
    logger.info("Building Classification models loaded successfully")
except Exception as e:
    logger.error(f"Error loading Building Classification models: {e}")
    bc_model = bc_encoder = None

# Load ML models - EPC Impact Analysis
# NOTE:
# The EPC analysis endpoint below uses analytical formulas and does not currently
# require an ML model to run. The model file is therefore optional; if it is
# missing, the endpoint will still function.
EPC_MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models', 'EPC Impact Analysis')

try:
    epc_model = joblib.load(os.path.join(EPC_MODEL_DIR, 'baseline_rf_energy_model.pkl'))
    logger.info("EPC Impact Analysis model loaded successfully")
except Exception as e:
    logger.warning(f"EPC Impact Analysis model file not found or failed to load: {e}")
    epc_model = None

# Load ML models - Energy Efficiency Rating Prediction
# NOTE:
# The Energy Efficiency endpoint currently uses a rules-based calculation rather than
# these ML models. The files referenced below are optional; if they are not present,
# the endpoint will still function correctly.
EE_MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models', 'Energy Efficiency Rating')

try:
    ee_rf_model = joblib.load(os.path.join(EE_MODEL_DIR, 'random_forest_classifier_20260210_092623.pkl'))
    ee_xgb_model = joblib.load(os.path.join(EE_MODEL_DIR, 'xgboost_classifier_20260210_092853.pkl'))
    ee_lgb_model = joblib.load(os.path.join(EE_MODEL_DIR, 'lightgbm_classifier_20260210_093300.pkl'))
    logger.info("Energy Efficiency Rating models loaded successfully")
except Exception as e:
    logger.warning(f"Energy Efficiency Rating model files not found or failed to load: {e}")
    ee_rf_model = ee_xgb_model = ee_lgb_model = None

# Basic endpoints
@app.route('/hello', methods=['GET'])
def hello():
    return {
        'message': 'Hello from Flask! Your React app is connected to the backend.'
    }

@app.route('/api/status', methods=['GET'])
def status():
    models_loaded = all([lr_model, rf_model, xgb_model])
    return {
        'status': 'Running',
        'app': 'National Energy Analytics & Forecasting System',
        'models_loaded': models_loaded,
        'available_models': ['LinearRegression', 'RandomForest', 'XGBoost'] if models_loaded else []
    }

# ML Prediction endpoints
@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Endpoint for energy consumption prediction using all three models.
    
    Expected JSON input:
    {
        "features": [list of feature values],
        "model": "linear" | "rf" | "xgb" | "all"  (default: "all")
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': 'Missing required field: features'}), 400
        
        features = np.array(data['features']).reshape(1, -1)
        model_choice = data.get('model', 'all').lower()
        
        # Input validation
        if model_choice not in ['linear', 'rf', 'xgb', 'all']:
            return jsonify({'error': 'Invalid model choice. Use: linear, rf, xgb, or all'}), 400
        
        predictions = {}
        
        # Linear Regression prediction
        if model_choice in ['linear', 'all'] and lr_model:
            try:
                pred = lr_model.predict(features)[0]
                predictions['linear_regression'] = {
                    'prediction': float(pred),
                    'unit': 'kWh',
                    'model_name': 'Linear Regression'
                }
            except Exception as e:
                predictions['linear_regression'] = {'error': str(e)}
        
        # Random Forest prediction
        if model_choice in ['rf', 'all'] and rf_model:
            try:
                pred = rf_model.predict(features)[0]
                predictions['random_forest'] = {
                    'prediction': float(pred),
                    'unit': 'kWh',
                    'model_name': 'Random Forest'
                }
            except Exception as e:
                predictions['random_forest'] = {'error': str(e)}
        
        # XGBoost prediction
        if model_choice in ['xgb', 'all'] and xgb_model:
            try:
                pred = xgb_model.predict(features)[0]
                predictions['xgboost'] = {
                    'prediction': float(pred),
                    'unit': 'kWh',
                    'model_name': 'XGBoost'
                }
            except Exception as e:
                predictions['xgboost'] = {'error': str(e)}
        
        # If no ML models are available, fall back to a simple heuristic
        if not predictions:
            try:
                # Expecting the same feature order used by the frontend:
                # [size_m2, floors, grid_kwh, gas_kwh, renewable_kwh]
                size_m2, floors, grid_kwh, gas_kwh, renewable_kwh = features.flatten().tolist()
                total_energy = float(grid_kwh + gas_kwh + renewable_kwh)
                eui = total_energy / float(size_m2) if size_m2 else 0.0
                
                predictions['heuristic_estimate'] = {
                    'prediction': total_energy,
                    'unit': 'kWh',
                    'model_name': 'Heuristic (energy sum)',
                    'eui': eui
                }
            except Exception as e:
                logger.error(f"Heuristic prediction error: {e}")
                return jsonify({'error': 'No models available for prediction'}), 503
        
        # Calculate average if all models were used
        if model_choice == 'all':
            valid_preds = [v['prediction'] for v in predictions.values() if 'prediction' in v]
            if valid_preds:
                predictions['ensemble_average'] = {
                    'prediction': float(np.mean(valid_preds)),
                    'unit': 'kWh',
                    'model_name': 'Ensemble Average (All Models)',
                    'confidence': 'High' if len(valid_preds) == 3 else 'Medium'
                }
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'status_code': 200
        }), 200
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/classify', methods=['POST'])
def classify():
    """
    Endpoint for building occupancy classification.
    
    Expected JSON input:
    {
        "entity_type": "Private",
        "ownership_type": "owned",
        "billing_type": "monthly",
        "metering_type": "prepaid",
        "province": "Dublin",
        "size": 2 (1=Small, 2=Medium, 3=Large),
        "floors": 5,
        "grid": 1200,
        "gas": 200,
        "renewable": 50,
        "liquid": 0,
        "solid": 0,
        "other": 0
    }
    """
    try:
        data = request.get_json()

        # Validate required fields
        required_fields = ['entity_type', 'ownership_type', 'billing_type', 'metering_type', 
                          'province', 'size', 'floors', 'grid', 'gas', 'renewable', 
                          'liquid', 'solid', 'other']

        if not data or not all(field in data for field in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400

        # Calculate total energy
        total = float(data['grid']) + float(data['gas']) + float(data['renewable']) + \
                float(data['liquid']) + float(data['solid']) + float(data['other'])

        if total == 0:
            total = 1

        # Prepare input data for model (kept for compatibility if model exists)
        input_data = pd.DataFrame([{
            "Entity Type": str(data['entity_type']).lower(),
            "Ownership Type": str(data['ownership_type']).lower(),
            "Billing Type": str(data['billing_type']).lower(),
            "Metering Type": str(data['metering_type']).lower(),
            "Province": str(data['province']).lower(),
            "Size": int(data['size']),
            "No. of Floors": int(data['floors']),
            "energy_per_floor": total / int(data['floors']),
            "Grid Usage_ratio": float(data['grid']) / total,
            "Gas Usage_ratio": float(data['gas']) / total,
            "Renewable Usage_ratio": float(data['renewable']) / total,
            "Liquid Fuel Usage_ratio": float(data['liquid']) / total,
            "Solid Fuel Usage_ratio": float(data['solid']) / total,
            "Other Usage_ratio": float(data['other']) / total
        }])

        # If model is available, use it; otherwise compute a heuristic fallback
        if bc_model is not None and bc_encoder is not None:
            try:
                probabilities = bc_model.predict_proba(input_data)[0]
                prediction_idx = np.argmax(probabilities)
                classification = bc_encoder.inverse_transform([prediction_idx])[0]

                prob_dict = {
                    str(class_name): float(prob) 
                    for class_name, prob in zip(bc_encoder.classes_, probabilities)
                }

                confidence = float(probabilities[prediction_idx])
            except Exception as e:
                logger.warning(f"Building classification model failed at predict: {e}")
                bc_model_local = None
        else:
            # Heuristic fallback: simple rules based on total energy, size and ratios
            grid_ratio = float(data['grid']) / total if total else 0.0
            energy_per_floor = total / max(1, int(data['floors']))

            # Define candidate classes and initial scores
            classes = ['Residential', 'Commercial', 'Industrial', 'Other']
            scores = {c: 0.0 for c in classes}

            # Heuristic rules
            if total > 100000 or energy_per_floor > 5000:
                scores['Industrial'] += 2.0
            if int(data['size']) >= 3 or (grid_ratio > 0.6 and total > 20000):
                scores['Commercial'] += 1.5
            if total < 20000 and int(data['size']) == 1:
                scores['Residential'] += 1.5
            # Fallback bias towards residential for small/low-energy
            if scores == {c: 0.0 for c in classes}:
                scores['Residential'] = 1.0

            total_score = sum(scores.values())
            prob_dict = {k: float(v / total_score) for k, v in scores.items()}
            classification = max(prob_dict.items(), key=lambda x: x[1])[0]
            confidence = float(prob_dict[classification])

        return jsonify({
            'success': True,
            'classification': str(classification),
            'probabilities': prob_dict,
            'confidence': float(confidence),
            'status_code': 200
        }), 200
        
    except Exception as e:
        logger.error(f"Classification error: {e}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/epc-analysis', methods=['POST'])
def epc_analysis():
    """
    Endpoint for EPC Impact Analysis - Simulates efficiency improvements.
    
    Expected JSON input:
    {
        "baseline_energy": float (kWh),
        "efficiency_improvement": float (% 1-40),
        "tariff": float (R/kWh),
        "emission_factor": float (kg/kWh)
    }
    """
    try:
        # The endpoint can operate without the optional EPC ML model by using
        # rule-based calculations defined below, so we don't block the request
        # if the model file is missing.
        
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['baseline_energy', 'efficiency_improvement', 'tariff', 'emission_factor']
        if not data or not all(field in data for field in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400
        
        baseline_energy = float(data['baseline_energy'])
        efficiency_improvement = float(data['efficiency_improvement'])
        tariff = float(data['tariff'])
        emission_factor = float(data['emission_factor'])
        
        # Validate ranges
        if efficiency_improvement < 1 or efficiency_improvement > 40:
            return jsonify({'error': 'Efficiency improvement must be between 1 and 40%'}), 400
        
        if baseline_energy <= 0:
            return jsonify({'error': 'Baseline energy must be positive'}), 400
        
        # Calculate energy savings (kWh)
        energy_saved = baseline_energy * (efficiency_improvement / 100)
        
        # Calculate cost savings (currency units)
        cost_savings = energy_saved * tariff
        
        # Calculate CO2 avoided in metric tons, matching notebook logic:
        # tons = (kWh_saved * emission_factor_kg_per_kWh) / 1000
        co2_avoided = (energy_saved * emission_factor) / 1000
        
        # Generate interpretation
        interpretation = f"""EPC IMPACT ANALYSIS REPORT

SCENARIO OVERVIEW:
The analysis shows the impact of implementing a {efficiency_improvement:.1f}% energy efficiency improvement 
on your baseline consumption of {baseline_energy:,.0f} kWh.

KEY FINDINGS:
• Energy Reduction: {energy_saved:,.0f} kWh will be saved annually through efficiency improvements
• Cost Savings: R{cost_savings:,.2f} annual savings at current tariff rate of R{tariff}/kWh
• Environmental Impact: {co2_avoided:,.0f} kg ({co2_avoided/1000:.2f} metric tons) of CO₂ emissions avoided annually
• Carbon Equivalent: Equivalent to planting {int(co2_avoided / 21)} trees

IMPLEMENTATION INSIGHTS:
A {efficiency_improvement:.1f}% efficiency improvement represents a significant investment in building 
optimization. This could include:
- HVAC system upgrades and optimization
- LED lighting installation with smart controls
- Building envelope improvements (insulation, windows)
- Energy management systems implementation
- Renewable energy integration

FINANCIAL PROJECTION:
With annual savings of R{cost_savings:,.2f}, most efficiency improvements can be recovered through 
operational savings over a 3-5 year period, leaving decades of pure cost savings.

ENVIRONMENTAL BENEFITS:
Avoiding {co2_avoided/1000:.2f} metric tons of CO₂ annually is equivalent to taking {int(co2_avoided/4600)} 
cars off the road for a year, making this a significant environmental contribution."""
        
        return jsonify({
            'success': True,
            'baseline_energy': baseline_energy,
            'efficiency_improvement': efficiency_improvement,
            'energy_saved': float(energy_saved),
            'cost_savings': float(cost_savings),
            'co2_avoided': float(co2_avoided),
            'tariff': tariff,
            'emission_factor': emission_factor,
            'interpretation': interpretation,
            'status_code': 200
        }), 200
        
    except ValueError as e:
        logger.error(f"Validation error in EPC analysis: {e}")
        return jsonify({'error': 'Invalid input values'}), 400
    except Exception as e:
        logger.error(f"EPC analysis error: {e}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/energy-efficiency', methods=['POST'])
def energy_efficiency_prediction():
    """
    Endpoint for Energy Efficiency Rating Prediction.
    
    Expected JSON input:
    {
        "floor_area": float (m²),
        "year_built": int (1960-2023),
        "no_floors": int (1-15),
        "epc_rating": int (1-7, where 1=A and 7=G),
        "insulation_level": float (0-1),
        "hvac_efficiency": float (0-1)
    }
    """
    try:
        # The endpoint can operate even when ML models are unavailable,
        # using the EPC-based calculation defined below. We therefore
        # no longer block the request if the model files are missing.
        # If you later wire the ML models into this endpoint, you can
        # re-introduce a stricter availability check here.
        
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['floor_area', 'year_built', 'no_floors', 'epc_rating', 'insulation_level', 'hvac_efficiency']
        if not data or not all(field in data for field in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400
        
        floor_area = float(data['floor_area'])
        year_built = int(data['year_built'])
        no_floors = int(data['no_floors'])
        epc_rating = int(data['epc_rating'])
        insulation_level = float(data['insulation_level'])
        hvac_efficiency = float(data['hvac_efficiency'])
        
        # Constants from notebook
        TARIFF = 2.45
        EMISSION_FACTOR = 0.71
        
        # Create input dataframe
        input_df = pd.DataFrame([{
            "floor_area": floor_area,
            "year_built": year_built,
            "no_floors": no_floors,
            "epc_rating": epc_rating,
            "insulation_level": insulation_level,
            "hvac_efficiency": hvac_efficiency
        }])
        
        # Energy estimation function based on EPC rating and building characteristics
        def estimate_energy_from_epc(floor_area, year_built, epc_level, insulation_level, hvac_efficiency):
            """
            Estimate energy intensity based on EPC rating and building characteristics.
            EPC 1-7 corresponds to A-G ratings.
            """
            # Base energy by EPC level (kWh/m²/year)
            epc_base_energy = [150, 200, 250, 300, 350, 400, 500][epc_level - 1]
            
            # Age factor (buildings built more recently are typically more efficient)
            age = 2024 - year_built
            if age < 10:
                age_factor = 0.8
            elif age < 30:
                age_factor = 0.9
            elif age < 50:
                age_factor = 1.0
            else:
                age_factor = 1.1
            
            # Technology factors
            insulation_factor = 1.0 - (insulation_level * 0.2)
            hvac_factor = 1.0 - (hvac_efficiency * 0.15)
            
            # Calculate total energy intensity
            energy = epc_base_energy * age_factor * insulation_factor * hvac_factor
            
            # Total annual energy (kWh)
            total_energy = energy * floor_area
            
            return energy, total_energy
        
        # Predict baseline energy
        baseline_energy_intensity, baseline_total = estimate_energy_from_epc(
            floor_area, year_built, epc_rating, insulation_level, hvac_efficiency
        )
        
        # Counterfactual: EPC = 1 (best rating)
        improved_energy_intensity, improved_total = estimate_energy_from_epc(
            floor_area, year_built, 1, insulation_level, hvac_efficiency
        )
        
        # Calculate savings
        energy_saved = baseline_total - improved_total  # in kWh
        cost_saved = energy_saved * TARIFF
        carbon_saved = (energy_saved * EMISSION_FACTOR) / 1000  # in metric tons
        
        # Scenario simulation across EPC levels
        epc_levels = list(range(1, 8))
        predictions = []
        
        for epc in epc_levels:
            energy_intensity, _ = estimate_energy_from_epc(
                floor_area, year_built, epc, insulation_level, hvac_efficiency
            )
            predictions.append(energy_intensity)
        
        # Interpretation
        epc_letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        current_epc = epc_letters[epc_rating - 1]
        
        interpretation = f"""📊 ENERGY EFFICIENCY ANALYSIS REPORT

BUILDING PERFORMANCE:
• Floor Area: {floor_area:,.0f} m²
• Year Built: {year_built}
• Current EPC Rating: {current_epc}
• Predicted Energy Intensity: {baseline_energy_intensity:.2f} kWh/m²/year
• Total Annual Consumption: {baseline_total:,.0f} kWh/year

OPTIMIZATION POTENTIAL:
If upgraded to EPC A rating through efficiency improvements:
• Energy Intensity: {improved_energy_intensity:.2f} kWh/m²/year
• Total Consumption: {improved_total:,.0f} kWh/year
• Reduction: {((baseline_total - improved_total) / baseline_total * 100):.1f}%

💰 FINANCIAL IMPACT:
• Annual Energy Savings: {energy_saved/1000:.2f} MWh
• Cost Savings: R{cost_saved:,.2f}/year
• Payback Period: Typically 3-7 years with efficiency upgrades

🌱 ENVIRONMENTAL BENEFIT:
• CO₂ Emissions Reduced: {carbon_saved:.2f} metric tons/year
• Equivalent to: {int(carbon_saved * 47)} trees planted annually

🏛️ POLICY ALIGNMENT:
Improving your EPC rating supports:
✓ National energy efficiency targets
✓ Building decarbonization goals
✓ Government retrofit incentive schemes
✓ Reduced operational carbon footprint"""
        
        return jsonify({
            'success': True,
            'baseline_energy': float(baseline_energy_intensity),
            'improved_energy': float(improved_energy_intensity),
            'energy_saved': float(energy_saved),
            'cost_saved': float(cost_saved),
            'carbon_saved': float(carbon_saved),
            'epc_levels': epc_levels,
            'predictions': [float(p) for p in predictions],
            'interpretation': interpretation,
            'status_code': 200
        }), 200
        
    except ValueError as e:
        logger.error(f"Validation error in energy efficiency prediction: {e}")
        return jsonify({'error': 'Invalid input values'}), 400
    except Exception as e:
        logger.error(f"Energy efficiency prediction error: {e}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get information about available models"""
    models_info = {
        'available': all([lr_model, rf_model, xgb_model]),
        'models': []
    }

    if lr_model:
        models_info['models'].append({
            'name': 'Linear Regression',
            'key': 'linear',
            'type': 'Regression',
            'status': 'loaded'
        })

    if rf_model:
        models_info['models'].append({
            'name': 'Random Forest',
            'key': 'rf',
            'type': 'Ensemble Regression',
            'status': 'loaded'
        })

    if xgb_model:
        models_info['models'].append({
            'name': 'XGBoost',
            'key': 'xgb',
            'type': 'Gradient Boost Regression',
            'status': 'loaded'
        })

    return jsonify(models_info), 200


@app.route('/api/province-benchmark', methods=['GET'])
def province_benchmark():
    """Return benchmark Energy Use Intensity (EUI) values for provinces.

    This endpoint provides sample EUI data suitable for plotting the
    province benchmarking chart shown in the notebook/UI. In a production
    system this would be calculated from a dataset or computed dynamically.
    """
    # Sample data loosely matching the notebook/attachment visualization
    provinces = [
        'Western Cape', 'Gauteng', 'Free State', 'KwaZulu-Natal',
        'Mpumalanga', 'Limpopo', 'Northern Cape', 'Eastern Cape', 'North West'
    ]

    # EUI values in kWh/m² (sample/mock values for visualization)
    eui_values = [2400, 200, 180, 160, 140, 120, 80, 20, 60]

    return jsonify({
        'success': True,
        'provinces': provinces,
        'eui_kwh_m2': eui_values,
        'highlight_province': 'Eastern Cape'
    }), 200


@app.route('/api/prediction-ci', methods=['POST'])
def prediction_confidence_interval():
    """Return a prediction and a 95% confidence interval for given features.

    Expects JSON payload: {"features": [f1, f2, ...]}
    Uses available models (Linear, RF, XGB) to form an ensemble and computes
    a simple CI using the sample standard deviation across model predictions.
    If only one model is available, a small relative uncertainty is used.
    """
    try:
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({'error': 'Missing required field: features'}), 400

        features = np.array(data['features']).reshape(1, -1)

        preds = []
        # Collect predictions from available models
        if lr_model:
            try:
                preds.append(float(lr_model.predict(features)[0]))
            except Exception:
                pass
        if rf_model:
            try:
                preds.append(float(rf_model.predict(features)[0]))
            except Exception:
                pass
        if xgb_model:
            try:
                preds.append(float(xgb_model.predict(features)[0]))
            except Exception:
                pass

        # Fallback heuristic if no models are loaded
        if not preds:
            try:
                size_m2, floors, grid_kwh, gas_kwh, renewable_kwh = features.flatten().tolist()
                total_energy = float(grid_kwh + gas_kwh + renewable_kwh)
                preds = [total_energy]
            except Exception:
                return jsonify({'error': 'Unable to form prediction from input'}), 400

        mean_pred = float(np.mean(preds))
        # Use sample std; if only one value, assume 5% relative uncertainty
        if len(preds) > 1:
            std = float(np.std(preds, ddof=1))
        else:
            std = max(1.0, 0.05 * abs(mean_pred))

        z = 1.96  # 95% CI
        lower = max(0.0, mean_pred - z * std)
        upper = mean_pred + z * std

        return jsonify({
            'success': True,
            'prediction_kwh': mean_pred,
            'ci_lower_kwh': float(lower),
            'ci_upper_kwh': float(upper),
            'unit': 'kWh'
        }), 200

    except Exception as e:
        logger.error(f"Prediction CI error: {e}")
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500


if __name__ == '__main__':
    debug = os.getenv('FLASK_DEBUG', False)
    app.run(debug=debug, host='0.0.0.0', port=5000)
