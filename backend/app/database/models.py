from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text,
    DateTime
)

from sqlalchemy.orm import declarative_base
from datetime import datetime

Base = declarative_base()

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    article = Column(Text)

    prediction = Column(String)

    confidence = Column(Float)

    model = Column(String)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )
