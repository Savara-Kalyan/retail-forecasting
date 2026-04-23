from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
from datetime import date


class PredictRequest(BaseModel):
    store_id:      int   = Field(..., example=1)
    store_type:    str   = Field(..., example="S1")
    location_type: str   = Field(..., example="L3")
    region_code:   str   = Field(..., example="R1")
    date:          str   = Field(..., example="2019-06-15")
    holiday:       int   = Field(0, ge=0, le=1)
    discount:      int   = Field(0, ge=0, le=1)
    recent_sales:  Optional[float] = Field(42784.0)
    sales_std:     Optional[float] = Field(8000.0)

    @field_validator('store_type')
    @classmethod
    def validate_store_type(cls, v):
        if v not in {'S1', 'S2', 'S3', 'S4'}:
            raise ValueError('store_type must be S1, S2, S3, or S4')
        return v

    @field_validator('location_type')
    @classmethod
    def validate_location_type(cls, v):
        if v not in {'L1', 'L2', 'L3', 'L4', 'L5'}:
            raise ValueError('location_type must be L1–L5')
        return v

    @field_validator('region_code')
    @classmethod
    def validate_region_code(cls, v):
        if v not in {'R1', 'R2', 'R3', 'R4'}:
            raise ValueError('region_code must be R1–R4')
        return v

    @field_validator('date')
    @classmethod
    def validate_date(cls, v):
        try:
            date.fromisoformat(v)
        except ValueError:
            raise ValueError('date must be YYYY-MM-DD')
        return v


class PredictResponse(BaseModel):
    store_id:        int
    date:            str
    predicted_sales: float
    model_used:      str
    inputs:          dict


class BatchPredictRequest(BaseModel):
    records: List[PredictRequest] = Field(..., min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    count:       int
    model_used:  str
    predictions: List[dict]


class ModelInfoResponse(BaseModel):
    model_type:       str
    model_name:       str
    n_features:       int
    features:         List[str]
    train_date_range: str
    description:      str


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    model_name:   str
    version:      str
