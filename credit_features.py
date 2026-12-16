import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PAST_DUE_COLS = ['NumberOfTime30-59DaysPastDueNotWorse',
                 'NumberOfTime60-89DaysPastDueNotWorse',
                 'NumberOfTimes90DaysLate']


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans raw credit data and engineers features from financial history.

    fit()       -> learns medians / caps from TRAINING data only
    transform() -> applies them to any dataset (train, validation, test, new applicant)
    """

    def __init__(self, cap_quantile=0.99):
        self.cap_quantile = cap_quantile

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.income_median_ = X['MonthlyIncome'].median()
        self.dependents_median_ = X['NumberOfDependents'].median()
        self.age_median_ = X.loc[X['age'] >= 18, 'age'].median()
        self.util_cap_ = X['RevolvingUtilizationOfUnsecuredLines'].quantile(self.cap_quantile)
        self.debt_cap_ = X['DebtRatio'].quantile(self.cap_quantile)
        # realistic cap for past-due counts = max value that is NOT a 96/98 code
        self.past_due_caps_ = {c: X.loc[X[c] < 90, c].max() for c in PAST_DUE_COLS}
        self.feature_names_ = list(self.transform(X.head(5)).columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()

        # 1) Missing-value indicator flags (missingness is informative)
        X['Income_Missing'] = X['MonthlyIncome'].isna().astype(int)
        X['Dependents_Missing'] = X['NumberOfDependents'].isna().astype(int)

        # 2) Special 96/98 codes in past-due columns -> flag + replace with realistic cap
        X['Delinquency_Code'] = (X[PAST_DUE_COLS] >= 90).any(axis=1).astype(int)
        for c in PAST_DUE_COLS:
            X.loc[X[c] >= 90, c] = self.past_due_caps_[c]

        # 3) Impossible ages and missing values -> training medians
        X.loc[X['age'] < 18, 'age'] = self.age_median_
        X['MonthlyIncome'] = X['MonthlyIncome'].fillna(self.income_median_)
        X['NumberOfDependents'] = X['NumberOfDependents'].fillna(self.dependents_median_)

        # 4) Over-limit flag (before capping), then cap extreme outliers
        X['OverLimit'] = (X['RevolvingUtilizationOfUnsecuredLines'] > 1).astype(int)
        X['RevolvingUtilizationOfUnsecuredLines'] = X['RevolvingUtilizationOfUnsecuredLines'].clip(0, self.util_cap_)
        X['DebtRatio'] = X['DebtRatio'].clip(0, self.debt_cap_)

        # 5) Payment-history features
        X['TotalPastDue'] = X[PAST_DUE_COLS].sum(axis=1)
        X['WeightedDelinquency'] = (1 * X[PAST_DUE_COLS[0]] + 2 * X[PAST_DUE_COLS[1]] + 3 * X[PAST_DUE_COLS[2]])
        X['EverLate'] = (X['TotalPastDue'] > 0).astype(int)
        X['Ever90DaysLate'] = (X['NumberOfTimes90DaysLate'] > 0).astype(int)

        # 6) Income & debt features
        X['MonthlyDebtPayment'] = X['DebtRatio'] * X['MonthlyIncome']
        X['IncomePerPerson'] = X['MonthlyIncome'] / (X['NumberOfDependents'] + 1)
        X['NonRealEstateLines'] = (X['NumberOfOpenCreditLinesAndLoans'] - X['NumberRealEstateLoansOrLines']).clip(lower=0)

        # 7) Log-transform skewed money / ratio columns (replace originals)
        for c in ['MonthlyIncome', 'DebtRatio', 'MonthlyDebtPayment', 'IncomePerPerson']:
            X['log_' + c] = np.log1p(X[c])
            X = X.drop(columns=c)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)
