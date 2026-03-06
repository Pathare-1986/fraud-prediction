from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional

class ClaimCreate(BaseModel):
    Deductible: int
    VehiclePrice: str
    PolicyType: str
    Age: str
    DriverRating: int
    PastNumberOfClaims: int
    Make: str
    AgeOfVehicle: str
    Days_Policy_Accident: int
    AccidentArea: str
    Fault: str
    PoliceReportFiled: str
    WitnessPresent: str
    # Internal/Temporal fields
    Month: str
    WeekOfMonth: int
    DayOfWeek: str
    DayOfWeekClaimed: str
    MonthClaimed: str
    WeekOfMonthClaimed: int
    Sex: str
    MaritalStatus: str
    VehicleCategory: str
    PolicyNumber: str
    RepNumber: int
    Days_Policy_Claim: str
    AgeOfPolicyHolder: str
    AgentType: str
    NumberOfSuppliments: str
    AddressChange_Claim: str
    NumberOfCars: str
    Year: int
    BasePolicy: str

class ClaimInDB(ClaimCreate):
    id: str = Field(alias="_id")
    user_email: str
    status: str = "Pending"
    tabular_score: float
    image_score: float
    hybrid_score: float
    risk_level: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    image_url: Optional[str] = None
