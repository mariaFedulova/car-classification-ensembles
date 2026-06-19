# Decision Trees & Ensemble Learning for Car Classification

Predicting "lemon" vehicles using custom-built classification models with time-based validation and Gini score evaluation.

## Overview

This project implements and compares various tree-based classification models to identify problematic used car purchases (known as "lemons" or "bad buys") from historical transaction data. The work includes custom implementations of Decision Trees, Random Forest, and Gradient Boosting Decision Trees (GBDT) from scratch, alongside modern implementations of XGBoost, LightGBM, and CatBoost.

### Key Features

- **Custom Tree Implementations**: Decision Tree Classifier and Regressor built from scratch using Gini impurity and standard deviation criteria
- **Ensemble Methods**: Custom Random Forest and ExtraTreesClassifier implementations
- **Gradient Boosting**: Custom GBDT with binary cross-entropy loss and incremental learning
- **Time-Based Splitting**: Train/validation/test split respecting temporal order (33%/33%/33%)
- **Comprehensive Preprocessing**: One-hot encoding for categorical variables with leakage prevention
- **Hyperparameter Tuning**: Optuna-based optimization for all major GBDT implementations
- **Evaluation Metrics**: Gini score (2*AUC-1), ROC-AUC, and other classification metrics

## Dataset

Data is sourced from the [Don't Get Kicked](https://www.kaggle.com/c/DontGetKicked) competition. The target variable `IsBadBuy` is binary, indicating whether a purchased vehicle was problematic.

**Features include:**
- Vehicle information (Make, Model, Year, Trim, etc.)
- Auction details (Auction type, purchase date, etc.)
- Pricing data (VehBCost, MMRCurrentRetailAveragePrice, etc.)
- Warranty and sale information

## Models Implemented

### From Scratch
| Model | Description |
|-------|-------------|
| **DecisionTreeClassifier** | CART with Gini impurity, configurable max_depth |
| **DecisionTreeRegressor** | CART with MSE loss (standard deviation) |
| **RandomForestClassifier** | Bagging of custom Decision Trees with feature subsampling |
| **ExtraTreesClassifier** | Random Forest with extra randomized splits |
| **GBDT Classifier** | Gradient Boosting with binary cross-entropy loss |

### Library Implementations
| Model | Key Features |
|-------|-------------|
| **XGBoost** | Depth-wise tree growth, DART mode support |
| **LightGBM** | Leaf-wise tree growth, efficient categorical splits |
| **CatBoost** | Oblivious trees, built-in categorical encoding |

## Results

### Gini Score Comparison on Validation Set

| Model | Gini Score |
|-------|------------|
| Custom Decision Tree | 0.2192 |
| sklearn Decision Tree | 0.2192 |
| Custom Random Forest | 0.2194 |
| Custom GBDT | 0.2198 |
| XGBoost (tuned) | 0.2987 |
| LightGBM (tuned) | 0.2977 |
| **CatBoost (tuned)** | **0.3931** |

### Best Model Performance (CatBoost)

| Dataset | Gini Score |
|---------|------------|
| Training | 0.5658 |
| Validation | 0.3931 |
| Test | 0.3867 |

**Note**: The gap between training and validation scores indicates some overfitting, which is typical for complex ensemble models. However, the minimal drop between validation and test scores suggests good generalization.


## Files Structure
├──data # not added to github
│└── training.csv # Dataset from Kaggle competition
├── decision_trees.ipynb # Main notebook with all experiments
├── README.md # This file