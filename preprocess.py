"""
HyperSense - Data Preprocessing Module
Handles cleaning, encoding, and normalization
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

class Preprocessor:
    """Data preprocessing pipeline for hypertension prediction."""

    NUMERIC_FEATURES = ['sbp', 'dbp', 'heart_rate', 'bmi', 'age', 'stress', 'sleep']
    CATEGORICAL_FEATURES = ['gender', 'cholesterol', 'glucose', 'smoking',
                            'activity', 'alcohol', 'salt', 'family_htn', 'family_cvd']

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.encoders = {col: LabelEncoder() for col in self.CATEGORICAL_FEATURES}
        self.fitted = False

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values and outliers."""
        # Fill numeric missing values with median
        for col in self.NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())

        # Fill categorical missing values with mode
        for col in self.CATEGORICAL_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])

        # Clip outliers (3-sigma rule)
        for col in self.NUMERIC_FEATURES:
            if col in df.columns:
                mean, std = df[col].mean(), df[col].std()
                df[col] = df[col].clip(mean - 3*std, mean + 3*std)

        return df

    def encode(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Encode categorical variables."""
        for col in self.CATEGORICAL_FEATURES:
            if col in df.columns:
                if fit:
                    df[col] = self.encoders[col].fit_transform(df[col])
                else:
                    df[col] = self.encoders[col].transform(df[col])
        return df

    def normalize(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Normalize numeric features to [0, 1]."""
        cols = [c for c in self.NUMERIC_FEATURES if c in df.columns]
        if fit:
            df[cols] = self.scaler.fit_transform(df[cols])
            self.fitted = True
        else:
            df[cols] = self.scaler.transform(df[cols])
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full preprocessing pipeline for training data."""
        df = self.clean(df.copy())
        df = self.encode(df, fit=True)
        df = self.normalize(df, fit=True)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessor."""
        if not self.fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        df = self.clean(df.copy())
        df = self.encode(df, fit=False)
        df = self.normalize(df, fit=False)
        return df
