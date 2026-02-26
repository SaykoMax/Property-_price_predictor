from pydantic import BaseModel
from typing import List


class PropertyRequest(BaseModel):
    Area: float
    Bedrooms: int
    Bathrooms: int
    Age: int
    Location: str
    Property_Type: str


class BatchPropertyRequest(BaseModel):
    properties: List[PropertyRequest]