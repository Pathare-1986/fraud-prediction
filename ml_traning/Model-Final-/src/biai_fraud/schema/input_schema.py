from pydantic import BaseModel
from typing import Optional

class InputSchema(BaseModel):
    Month: str
    WeekOfMonth: int
    DayOfWeek: str
    Make: str
    AccidentArea: str
    DayOfWeekClaimed: str
    MonthClaimed: str
    WeekOfMonthClaimed: int
    Sex: str
    MaritalStatus: str
    Age: int
    Fault: str
    PolicyType: str
    VehicleCategory: str
    VehiclePrice: str
    FraudFound_P: Optional[int] = None
    PolicyNumber: Optional[int] = None
    RepNumber: Optional[int] = None
    Deductible: int
    DriverRating: int
    Days_Policy_Accident: str
    Days_Policy_Claim: str
    PastNumberOfClaims: str
    AgeOfVehicle: str
    AgeOfPolicyHolder: str
    PoliceReportFiled: str
    WitnessPresent: str
    AgentType: str
    NumberOfSuppliments: str
    AddressChange_Claim: str
    NumberOfCars: str
    Year: int
    BasePolicy: str


def validate_dataframe(df):
    """Ensure dataframe has required columns. Raises ValueError if mismatch."""
    required = set(InputSchema.model_fields.keys())
    present = set(df.columns)
    missing = required - present
    extra = present - required
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")
    # extra columns are allowed (they can be dropped later)
    return True
