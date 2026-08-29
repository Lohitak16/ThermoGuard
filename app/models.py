from sqlalchemy import Column, Integer, Float, String, Date
from app.database import Base


class ThermalAnomaly(Base):
    __tablename__ = "thermal_anomalies"

    id = Column(Integer, primary_key=True, index=True)

    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    bright_ti4 = Column(Float, nullable=True)
    bright_ti5 = Column(Float, nullable=True)
    thermal_difference = Column(Float, nullable=True)

    frp = Column(Float, nullable=True)
    brightness = Column(Float, nullable=True)

    confidence = Column(String, nullable=True)
    confidence_score = Column(Float, nullable=True)

    satellite = Column(String, nullable=True)
    instrument = Column(String, nullable=True)

    acq_date = Column(Date, nullable=True)
    acq_time = Column(String, nullable=True)

    hour = Column(Integer, nullable=True)
    is_night = Column(Integer, nullable=True)

    persistence_days = Column(Float, nullable=True)
    detection_count = Column(Integer, nullable=True)

    persistence_category = Column(String, nullable=True)
    osm_industrial_context = Column(Integer, nullable=True)

class IndustrialFacility(Base):
    __tablename__ = "industrial_facilities"

    id = Column(Integer, primary_key=True, index=True)

    name = Column(String, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    facility_type = Column(String, nullable=True)
    source = Column(String, nullable=True)