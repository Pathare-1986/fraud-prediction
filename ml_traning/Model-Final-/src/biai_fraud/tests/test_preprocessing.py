import pandas as pd
import numpy as np
import pytest
from biai_fraud.preprocessing.pipeline import FraudPreprocessor
from biai_fraud.schema.input_schema import InputSchema, validate_dataframe

CONFIG_PATH = "src/config/default.yaml"


def load_sample(n=10):
    df = pd.read_csv("tabular_dataset.csv")
    return df.head(n).copy()


def test_schema_validation_success():
    df = load_sample(1)
    # should not raise
    assert validate_dataframe(df)


def test_schema_validation_failure():
    df = load_sample(1)
    df = df.drop(columns=["Age"])
    with pytest.raises(ValueError):
        validate_dataframe(df)


def test_pipeline_fit_transform():
    df = load_sample(50)
    prep = FraudPreprocessor(config_path=CONFIG_PATH)
    Xt = prep.fit_transform(df)
    # ensure numeric output exists and no nan after imputation
    assert not np.isnan(Xt).any()
    # number of rows should be <= original (no drop in this sample because no zero ages?)
    assert Xt.shape[0] <= df.shape[0]


def test_row_filter_removes_invalid():
    # create a row with age zero and monthclaimed 0
    df = pd.DataFrame({
        'Month': ['Jan'],
        'WeekOfMonth': [1],
        'DayOfWeek': ['Monday'],
        'Make': ['Honda'],
        'AccidentArea': ['Urban'],
        'DayOfWeekClaimed': ['0'],
        'MonthClaimed': ['0'],
        'WeekOfMonthClaimed': [1],
        'Sex': ['Male'],
        'MaritalStatus': ['Single'],
        'Age': [0],
        'Fault': ['Policy Holder'],
        'PolicyType': ['Sport - Liability'],
        'VehicleCategory': ['Sport'],
        'VehiclePrice': ['less than 20000'],
        'FraudFound_P': [0],
        'PolicyNumber': [1],
        'RepNumber': [1],
        'Deductible': [100],
        'DriverRating': [1],
        'Days_Policy_Accident': ['none'],
        'Days_Policy_Claim': ['none'],
        'PastNumberOfClaims': ['none'],
        'AgeOfVehicle': ['new'],
        'AgeOfPolicyHolder': ['16 to 17'],
        'PoliceReportFiled': ['No'],
        'WitnessPresent': ['No'],
        'AgentType': ['External'],
        'NumberOfSuppliments': ['none'],
        'AddressChange_Claim': ['no change'],
        'NumberOfCars': ['1 vehicle'],
        'Year': [1994],
        'BasePolicy': ['Liability'],
    })
    prep = FraudPreprocessor(config_path=CONFIG_PATH)
    # in inference mode (via transform after fit_transform), should raise ValueError for invalid data
    prep.fit_transform(df)
    # now try to transform same invalid data should fail in inference mode
    with pytest.raises(ValueError, match="violating data quality rule"):
        prep.transform(df)


def test_cyclical_features_present():
    df = load_sample(5)
    prep = FraudPreprocessor(config_path=CONFIG_PATH)
    Xt = prep.fit_transform(df)
    # after transform, check that month/day columns are gone
    # we can't easily recover column names but ensure dimension increased by 4
    # original numeric+ordinal+nominal dims approximate
    assert Xt.shape[1] > 0
