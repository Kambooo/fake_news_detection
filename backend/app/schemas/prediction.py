from pydantic import BaseModel

class PredictionRequest(BaseModel):
    text: str
    model: str = "logistic"


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    model: str