# 📊 Modelling_Loan_Defaults_With_Decision_Tree_Classifier
# 🧠 Project Overview
This project builds on our previously developed Logistic Regression model for predicting loan defaults. While the earlier work focused on data cleaning, exploration, and the model itself, this project specifically explores a Decision Tree Classifier approach to improve interpretability, capture nonlinear relationships, and evaluate whether more flexible models can improve predictive performance.
The goal is to predict whether a loan applicant will default or fully repay their loan using historical Lending Club loan data.

# 📁 Dataset Description
The dataset is derived from the Lending Club loan dataset.
- Initial size: ~39,717 rows
- Original features: 111 variables
- Target variable: Loan repayment status (Charged off vs fully paid)
The dataset contains borrower information such as:
- Loan amount
- Interest rate
- Annual income
- Employment length
- Credit history details
- Loan purpose and term
- Geographic and verification information
# 🧹 Data Preprocessing & Cleaning
Before modeling, extensive preprocessing was performed (Note that the data cleaning was done in our previous project where we predicted loan defaults using logistic regression):

✔ Data Cleaning Steps Taken
- Removed columns with 100% missing values
- Dropped rows with >50% missing values
- Corrected incorrect data types
- Converted percentage strings (e.g., “%”) into numeric values
- Parsed and standardized date columns
- Handled inconsistent categorical formatting
✔ Feature Selection Decisions
- Removed high-cardinality features that added noise
- Dropped low-variance features
- Eliminated leaky features that could introduce target leakage
- Ensured only meaningful predictive variables remained
# 🔍 Exploratory Insights (from previous phase)
Key observations from earlier analysis:
- Interest rate strongly correlates with default risk
- Loan term (36 vs 60 months) is highly predictive
- Borrower income and debt-to-income ratio influence repayment ability
- Many categorical features show weak standalone predictive power but may interact nonlinearly
# 🛠 Feature Engineering
A key enhancement in this project was the creation of a new feature:
- 📌 Credit Age Feature
- credit_age = issue_d - earliest_cr_line
- This feature captures the borrower’s credit history length at the time of loan issuance.
- Converted both date columns to datetime format.
- Computed difference in days
- Converted to years (days / 365.25)
- Dropped raw datetime columns after transformation
Insight: Although conceptually meaningful, this feature did not significantly contribute to model performance under the final Decision Tree setup.

# ⚙️ Modeling Pipeline
A fully automated scikit-learn pipeline was built to ensure reproducibility and prevent data leakage.
### 🔧 Pipeline Components
1. Feature Engineering
Custom transformer for credit_age
2. Preprocessing
Numerical features:
SimpleImputer (mean)
StandardScaler
Categorical features:
SimpleImputer (most frequent)
OrdinalEncoder
3. Model
DecisionTreeClassifier
# 🌳 Model Training & Hyperparameter Tuning
- Multiple configurations were tested, with final tuning focused on controlling overfitting.
Final Selected Model:
- max_depth = 3
![Depth Hyperparameters](images/depth_hyperparams.png)
#### Performance Results:
Dataset	Accuracy
- Training	85.44%
- Validation	84.82%
- Test	85.81%
Key Observation:
- Minimal gap between train, validation, and test sets
- Indicates good generalization
- Model is stable and not overfitting
# 📊 Feature Importance Analysis
The model heavily concentrated its predictive power on a small subset of features:
![Decision tree](images/decision_tree.png)
#### Feature	Importance
- term	52.6%
- int_rate	37.3%
- annual_inc	10.1%
- All others (including credit_age)	0%
![Feature Importance](images/feature_importance.png)
### 🔍 Interpretation
- Loan term is the strongest predictor of default risk
- Interest rate reflects lender risk assessment and strongly correlates with default probability
- Annual income provides additional financial capacity signal
- All other variables were not selected due to model constraints
# 🧠 Key Insights
1. Model simplicity dominates
- The Decision Tree primarily relies on a small number of strong predictors, resulting in a highly interpretable but simplified decision structure.
2. Feature engineering is not always impactful
- Despite being conceptually meaningful, credit_age did not improve model performance, showing that:
- Feature usefulness depends on both data signal and model capacity.
3. Decision Trees are greedy learners
- They prioritize immediate impurity reduction.
- Weak features may be ignored completely
- Depth constraints amplify this effect
⚠️ Limitations
- Highly constrained model (max depth = 3)
- Limited feature interaction capture
- Engineered feature not fully utilized
# 🚀 Suggestions for Future Improvements
 1. Improve tree complexity
- Increase max_depth (4–8)
- Tune min_samples_leaf and min_samples_split
- Allow deeper feature interactions.
2. Use ensemble methods. 
- Move beyond single trees:
- Random Forest: Gradient Boosting (XGBoost / LightGBM / CatBoost).
3. Enhance feature engineering
- Transform credit_age (binning, scaling, nonlinear transforms)
- Create interaction features (e.g., credit_age × interest_rate)
- Experiment with domain-driven feature groups
4. Improve evaluation metrics
Go beyond accuracy:
- ROC-AUC
- Precision / Recall
- F1-score
- Confusion matrix analysis
5. Improve interpretability methods
- Replace or complement feature importance with:
- Permutation importance
- SHAP values
6. Systematic hyperparameter tuning
- GridSearchCV
- RandomizedSearchCV
- Cross-validation for stability
# 🏁 Final Conclusion
- This project demonstrates the construction of a fully reproducible Decision Tree pipeline for credit risk prediction, starting from raw Lending Club data through preprocessing, feature engineering, and model tuning. The final model achieves stable and consistent performance across training, validation, and test sets, with key predictive power concentrated in loan term, interest rate, and annual income.
- While the model is highly interpretable and stable, it also reveals the limitations of shallow Decision Trees in leveraging richer feature sets and engineered variables. These findings motivate the use of more flexible ensemble methods and improved feature engineering strategies in future iterations to further enhance predictive performance.

# 📌 Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Category Encoders
- Matplotlib
- Seaborn
- Jupyter Notebook