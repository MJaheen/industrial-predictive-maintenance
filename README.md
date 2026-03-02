

This is a production-ready machine learning system that:

1. **Predicts equipment failures** before they happen using sensor data
2. **Analyzes industrial IoT data** from temperature, rotation, torque, and wear sensors
3. **Implements multiple ML algorithms** (Random Forest, XGBoost, Logistic Regression)
4. **Provides comprehensive evaluation** with ROC curves, confusion matrices, and metrics
5. **Offers easy-to-use prediction interface** for new sensor readings

**Business Value:**
- Reduce downtime by predicting failures 24-48 hours in advance
- Save costs on emergency repairs
- Optimize maintenance scheduling
- Extend equipment lifespan

---

## Project Structure

```
industrial-predictive-maintenance/
│
├── README.md                                                 
├── requirements.txt                                        
├── config.yaml                        
├── data/                                                  
│   ├── raw/                          
│   └── processed/                    
│
├── src/                               
│   ├── __init__.py                   
│   ├── download_data.py              
│   ├── data_preprocessing.py         
│   ├── feature_engineering.py        
│   ├── model_training.py             
│   ├── model_evaluation.py           
│   └── predict.py                    
│
├── notebooks/                         
│   └── 01_data_exploration.ipynb     
│
├── models/                            
│   └── README.md                    
│
├── reports/                           
│   ├── figures/                      
│   └── performance_report.md         
│
└── tests/                             # Unit tests
    ├── test_preprocessing.py
    └── test_models.py
```

---

## 📈 Dataset Information

**Name:** AI4I 2020 Predictive Maintenance Dataset  
**Source:** UCI Machine Learning Repository  
**Size:** 10,000 samples  
**Features:** 14 columns

### Key Features:
- **Air temperature [K]** - Ambient temperature
- **Process temperature [K]** - Operating temperature
- **Rotational speed [rpm]** - Machine rotation speed
- **Torque [Nm]** - Torque measurements
- **Tool wear [min]** - Cumulative tool wear time
- **Type** - Product quality variant (L/M/H)

### Target Variable:
- **Machine failure** - Binary (0 = No failure, 1 = Failure)


## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **XGBoost** | 0.9695 | 0.5333 | 0.8235 | 0.6474 | 0.9684 |
| **Random Forest** | 0.9630 | 0.4732 | 0.7794 | 0.5889 | 0.9729 |
| **Logistic Regression** | 0.8295 | 0.1455 | 0.8235 | 0.2472 | 0.9078 |

*Results may vary based on random seed and train/test split*

---

## 💡 Run the Project

```bash
# 1. Clone and setup
git clone https://github.com/MJaheen/industrial-predictive-maintenance
cd industrial-predictive-maintenance
python -m venv venv
source venv/bin/activate 
pip install -r requirements.txt

# 2. data Link
https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020

# 3. Run pipeline
python src/data_preprocessing.py
python src/model_training.py
python src/model_evaluation.py

# 4. Make predictions
python src/predict.py --example
```
