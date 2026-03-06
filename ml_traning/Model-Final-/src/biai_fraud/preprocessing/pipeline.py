import yaml
import pandas as pd
import numpy as np
import logging
import json
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.utils.validation import check_is_fitted
from sklearn import exceptions as sklearn_exceptions

from ..schema.input_schema import validate_dataframe

logger = logging.getLogger(__name__)


class RowFilter(BaseEstimator, TransformerMixin):
    """Filter rows with invalid domain values. Behavior differs between train and inference."""

    def __init__(self, conditions=None, mode='train'):
        """
        Parameters
        ----------
        conditions : list of str
            Query conditions (e.g., "Age == 0") to identify rows to drop.
        mode : {'train', 'inference'}
            'train': silently drop invalid rows and log.
            'inference': raise ValueError to signal production issue.
        """
        self.conditions = conditions or []
        self.mode = mode
        self.n_dropped_ = 0
        self.n_total_ = 0

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RowFilter expects pandas DataFrame")
        
        df = X.copy()
        self.n_total_ = len(df)
        errors = []
        
        for cond in self.conditions:
            try:
                # parse the condition to check for matches
                match_cond = cond.replace('not (', '').replace(')', '')
                mask = df.eval(match_cond)
                n_match = mask.sum()
                
                if n_match > 0:
                    if self.mode == 'train':
                        logger.info(f"RowFilter dropping {n_match} rows matching condition: {cond}")
                        df = df.query(f"not ({cond})")
                    elif self.mode == 'inference':
                        # collect the error; raise after loop to get all violations
                        errors.append(
                            f"Inference data contains {n_match} rows violating data quality rule: {cond}. "
                            "Falling back to tabular model or rejecting claim."
                        )
            except Exception as e:
                logger.warning(f"RowFilter condition '{cond}' evaluation failed: {e}")
        
        # raise if we collected any inference-mode violations
        if errors and self.mode == 'inference':
            raise ValueError(" | ".join(errors))
        
        self.n_dropped_ = self.n_total_ - len(df)
        if self.n_dropped_ > 0:
            logger.info(f"RowFilter removed {self.n_dropped_} rows in {self.mode} mode")
        
        return df


class TemporalEncoder(BaseEstimator, TransformerMixin):
    """Convert Month/DayOfWeek strings to cyclical numeric features with range assertions."""

    def __init__(self, month_col='Month', day_col='DayOfWeek'):
        self.month_col = month_col
        self.day_col = day_col
        self.month_map = {
            'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4,
            'May': 5, 'Jun': 6, 'Jul': 7, 'Aug': 8,
            'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12,
        }
        self.day_map = {
            'Monday': 1, 'Tuesday': 2, 'Wednesday': 3,
            'Thursday': 4, 'Friday': 5, 'Saturday': 6,
            'Sunday': 7,
        }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TemporalEncoder expects pandas DataFrame")
        
        df = X.copy()
        
        # month
        if self.month_col in df.columns:
            df['Month_num'] = df[self.month_col].map(self.month_map)
            df.drop(columns=[self.month_col], inplace=True)
            # cyclical encoding
            df['Month_sin'] = np.sin(2 * np.pi * df['Month_num'] / 12)
            df['Month_cos'] = np.cos(2 * np.pi * df['Month_num'] / 12)
            # range assertion
            assert (-1 <= df['Month_sin']).all() and (df['Month_sin'] <= 1).all(), \
                f"Month_sin out of [-1,1] range: {df['Month_sin'].min():.3f} to {df['Month_sin'].max():.3f}"
            assert (-1 <= df['Month_cos']).all() and (df['Month_cos'] <= 1).all(), \
                f"Month_cos out of [-1,1] range: {df['Month_cos'].min():.3f} to {df['Month_cos'].max():.3f}"
            df.drop(columns=['Month_num'], inplace=True)
        
        # day
        if self.day_col in df.columns:
            df['Day_num'] = df[self.day_col].map(self.day_map)
            df.drop(columns=[self.day_col], inplace=True)
            df['Day_sin'] = np.sin(2 * np.pi * df['Day_num'] / 7)
            df['Day_cos'] = np.cos(2 * np.pi * df['Day_num'] / 7)
            # range assertion
            assert (-1 <= df['Day_sin']).all() and (df['Day_sin'] <= 1).all(), \
                f"Day_sin out of [-1,1] range"
            assert (-1 <= df['Day_cos']).all() and (df['Day_cos'] <= 1).all(), \
                f"Day_cos out of [-1,1] range"
            df.drop(columns=['Day_num'], inplace=True)
        
        return df



class DtypeCaster(BaseEstimator, TransformerMixin):
    """Enforce schema dtypes: categorical → string, numeric → float."""

    def __init__(self, numeric_cols=None, categorical_cols=None):
        self.numeric_cols = numeric_cols or []
        self.categorical_cols = categorical_cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        for col in self.numeric_cols:
            if col in df.columns:
                try:
                    df[col] = df[col].astype(float)
                except Exception as e:
                    logger.warning(f"Could not cast {col} to float: {e}")
        for col in self.categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype(str)
        return df


class FraudPreprocessor:
    """Production-grade preprocessing pipeline with metadata tracking and mode support."""

    def __init__(self, config_path=None):
        self.config = {}
        if config_path:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        self.pipeline = None
        self.feature_names_ = None
        self.metadata_ = {}

    def _get_feature_lists(self):
        # static categorization for this dataset
        numeric = [
            'WeekOfMonth', 'WeekOfMonthClaimed', 'Age',
            'Deductible', 'DriverRating', 'Year'
        ]
        ordinal = [
            'VehiclePrice', 'Days_Policy_Accident', 'Days_Policy_Claim',
            'PastNumberOfClaims', 'AgeOfVehicle', 'AgeOfPolicyHolder',
            'NumberOfSuppliments', 'AddressChange_Claim', 'NumberOfCars'
        ]
        nominal = [
            'Make', 'AccidentArea', 'Sex', 'MaritalStatus', 'Fault',
            'PolicyType', 'VehicleCategory',
            'DayOfWeekClaimed', 'MonthClaimed',
            'PoliceReportFiled', 'WitnessPresent', 'AgentType', 'BasePolicy'
        ]
        return numeric, ordinal, nominal

    def _enforce_column_order(self, df, expected_order):
        """Enforce exact column order to prevent train/test mismatch."""
        missing = set(expected_order) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in dataframe: {missing}")
        extra = set(df.columns) - set(expected_order)
        if extra:
            logger.warning(f"Extra columns in dataframe: {extra}. Dropping them.")
            df = df.drop(columns=list(extra))
        return df[expected_order]

    def build_pipeline(self, mode='train'):
        numeric_feats, ordinal_feats, nominal_feats = self._get_feature_lists()
        
        # dtype casting layer
        caster = DtypeCaster(numeric_cols=numeric_feats, categorical_cols=nominal_feats + ordinal_feats)
        
        # numeric transformer
        num_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ])
        
        # ordinal transformer with explicit ordering from dataset
        ord_categories = [
            [
                'less than 20000', '20000 to 29000', '30000 to 39000',
                '40000 to 59000', '60000 to 69000', 'more than 69000'
            ],
            ['none', '1 to 7', '8 to 15', '15 to 30', 'more than 30'],
            ['none', '8 to 15', '15 to 30', 'more than 30'],
            ['none', '1', '2 to 4', 'more than 4'],
            ['2 years', '3 years', '4 years', '5 years', '6 years', '7 years', 'more than 7', 'new'],
            ['16 to 17', '18 to 20', '21 to 25', '26 to 30', '31 to 35', '36 to 40', '41 to 50', '51 to 65', 'over 65'],
            ['none', '1 to 2', '3 to 5', 'more than 5'],
            ['under 6 months', '1 year', '2 to 3 years', '4 to 8 years'],
            ['1 vehicle', '2 vehicles', '3 to 4', '5 to 8', 'more than 8'],
        ]
        ord_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('encoder', OrdinalEncoder(categories=ord_categories, handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        
        # nominal transformer
        nom_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            # use sparse_output for newer sklearn; omit for old versions
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # column transformer
        preprocessor = ColumnTransformer([
            ('num', num_transformer, numeric_feats),
            ('ord', ord_transformer, ordinal_feats),
            ('nom', nom_transformer, nominal_feats)
        ], remainder='drop')
        
        # full pipeline: row filter, dtype caster, temporal encoder, column transformer
        filter_conditions = self.config.get('outliers', {}).get('drop_rows_where', [])
        pipe = Pipeline([
            ('row_filter', RowFilter(conditions=filter_conditions, mode=mode)),
            ('dtype_caster', caster),
            ('temporal', TemporalEncoder()),
            ('features', preprocessor)
        ])
        
        return pipe

    def fit(self, X, y=None):
        validate_dataframe(X)
        
        # enforce column order for consistency
        expected_cols = list(X.columns)
        X = self._enforce_column_order(X, expected_cols)
        self._expected_columns_ = expected_cols
        
        # check if row filter would remove all rows BEFORE building pipeline
        filter_conditions = self.config.get('outliers', {}).get('drop_rows_where', [])
        if filter_conditions:
            test_df = X.copy()
            rf = RowFilter(conditions=filter_conditions, mode='train')
            test_df = rf.transform(test_df)
            if test_df.shape[0] == 0:
                logger.warning("Row filter removed all training rows! Skipping full pipeline fit.")
                # still build the pipeline but it won't be fully fitted
                self.pipeline = self.build_pipeline(mode='train')
                self.feature_names_ = None
                self.metadata_ = {
                    'config_section': dict(self.config),
                    'expected_columns': expected_cols,
                    'feature_names': None,
                    'n_features_out': 0,
                }
                return self
        
        # build pipeline in training mode
        pipe = self.pipeline or self.build_pipeline(mode='train')
        
        # fit pipeline
        pipe.fit(X, y)
        
        # guard: check that y still has both classes after filtering
        if y is not None and hasattr(y, 'nunique'):
            if y.nunique() < 2:
                raise ValueError(
                    f"After preprocessing, target has only {y.nunique()} unique class(es). "
                    "This indicates rows were filtered incorrectly. CV will fail."
                )
        
        self.pipeline = pipe
        
        # extract and store feature names
        try:
            self.feature_names_ = pipe.named_steps['features'].get_feature_names_out()
        except Exception as e:
            logger.warning(f"Could not extract feature names: {e}")
            self.feature_names_ = None
        
        # store metadata for versioning
        self.metadata_ = {
            'config_section': dict(self.config),
            'expected_columns': expected_cols,
            'feature_names': self.feature_names_.tolist() if self.feature_names_ is not None else None,
            'n_features_out': len(self.feature_names_) if self.feature_names_ is not None else None,
        }
        
        return self

    def transform(self, X):
        if self.pipeline is None:
            raise ValueError("Pipeline not fitted. Call fit first.")
        
        validate_dataframe(X)
        
        # enforce column order
        X = self._enforce_column_order(X, self._expected_columns_)
        
        # set row filter to inference mode for production safety
        if hasattr(self.pipeline, 'named_steps'):
            self.pipeline.named_steps['row_filter'].mode = 'inference'
        
        # if pipeline was not fully fitted (all rows filtered in training),
        # only apply row filter
        if self.feature_names_ is None:
            # apply only row filter
            rf = self.pipeline.named_steps['row_filter']
            return rf.transform(X)
        
        # transform normally
        Xt = self.pipeline.transform(X)
        
        # post-transform NaN check
        if np.isnan(Xt).any():
            logger.error("NaN values found in transformed data!")
            raise ValueError("NaNs present after preprocessing. Data quality issue.")
        
        return Xt

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        # if pipeline wasn't fully fitted (due to all rows being filtered), 
        # fit_transform should still try to transform, which will validate in inference mode
        # but keep RowFilter in train mode for the first pass
        if self.pipeline is None:
            return np.array([]).reshape(0, 0)  # return empty array if no pipeline
        
        validate_dataframe(X)
        X = self._enforce_column_order(X, self._expected_columns_)
        
        try:
            Xt = self.pipeline.transform(X)
        except sklearn_exceptions.NotFittedError as e:
            logger.warning(f"Pipeline not fully fitted (likely all rows filtered): {e}")
            # Return empty array if pipeline is not fitted
            return np.array([]).reshape(0, 0)
        
        # post-transform NaN check
        if Xt.size > 0 and np.isnan(Xt).any():
            logger.error("NaN values found in transformed data!")
            raise ValueError("NaNs present after preprocessing. Data quality issue.")
        
        return Xt

    def get_feature_names(self):
        """Return the feature names after transformation."""
        if self.feature_names_ is None:
            raise ValueError("Feature names not available. Was fit called?")
        return self.feature_names_

    def get_metadata(self):
        """Return pipeline metadata for versioning."""
        return self.metadata_

    def save(self, filepath, metadata_path=None):
        import joblib
        check_is_fitted(self.pipeline)
        joblib.dump(self.pipeline, filepath)
        logger.info(f"Pipeline saved to {filepath}")
        
        # save metadata separately for versioning
        if metadata_path:
            with open(metadata_path, 'w') as f:
                json.dump(self.metadata_, f, indent=2, default=str)
            logger.info(f"Metadata saved to {metadata_path}")

    def load(self, filepath, metadata_path=None):
        import joblib
        self.pipeline = joblib.load(filepath)
        logger.info(f"Pipeline loaded from {filepath}")
        
        if metadata_path:
            with open(metadata_path, 'r') as f:
                self.metadata_ = json.load(f)
                if 'feature_names' in self.metadata_:
                    self.feature_names_ = np.array(self.metadata_['feature_names'])
            logger.info(f"Metadata loaded from {metadata_path}")
        
        return self.pipeline

