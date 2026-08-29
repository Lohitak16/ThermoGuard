from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.database import engine, Base, SessionLocal
from app import models
from math import radians, sin, cos, sqrt, atan2
from app.osm_service import fetch_osm_industrial_facilities

from ml.src.predict import predict_industrial_risk


app = FastAPI(
    title="ThermoGuard AI",
    description="AI-Based Detection and Classification of Industrial Fires and Persistent Thermal Sources",
    version="1.0.0"
)


Base.metadata.create_all(bind=engine)

class MLPredictionInput(BaseModel):
    bright_ti4: float
    bright_ti5: float
    thermal_difference: float
    frp: float
    confidence_score: float
    hour: float
    is_night: float
    persistence_days: float
    detection_count: float


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/")
def root():
    return {
        "message": "ThermoGuard Backend is running!"
    }


@app.get("/db-test")
def db_test():
    try:
        with engine.connect():
            return {
                "status": "success",
                "message": "Database connected successfully!"
            }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

@app.get("/thermal-anomalies/{anomaly_id}")
def get_thermal_anomaly(
    anomaly_id: int,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    return {
        "status": "success",
        "data": {
            "id": anomaly.id,
            "latitude": anomaly.latitude,
            "longitude": anomaly.longitude,
            "brightness": anomaly.brightness,
            "frp": anomaly.frp,
            "confidence": anomaly.confidence,
            "satellite": anomaly.satellite,
            "acq_date": anomaly.acq_date,
            "acq_time": anomaly.acq_time
        }
    }
class ThermalAnomalyUpdate(BaseModel):
    bright_ti4: float | None = None
    bright_ti5: float | None = None
    thermal_difference: float | None = None
    frp: float | None = None
    brightness: float | None = None
    confidence: str | None = None
    confidence_score: float | None = None
    satellite: str | None = None
    hour: int | None = None
    is_night: int | None = None
    persistence_days: float | None = None
    detection_count: int | None = None


@app.put("/thermal-anomalies/{anomaly_id}")
def update_thermal_anomaly(
    anomaly_id: int,
    data: ThermalAnomalyUpdate,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    if data.brightness is not None:
        anomaly.brightness = data.brightness

    if data.frp is not None:
        anomaly.frp = data.frp

    if data.confidence is not None:
        anomaly.confidence = data.confidence

    if data.satellite is not None:
        anomaly.satellite = data.satellite

    db.commit()
    db.refresh(anomaly)

    return {
        "status": "success",
        "message": "Thermal anomaly updated successfully",
        "id": anomaly.id
    }
@app.delete("/thermal-anomalies/{anomaly_id}")
def delete_thermal_anomaly(
    anomaly_id: int,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    db.delete(anomaly)
    db.commit()

    return {
        "status": "success",
        "message": "Thermal anomaly deleted successfully",
        "id": anomaly_id
    }
@app.get("/thermal-anomalies")
def get_thermal_anomalies(
    confidence: str | None = None,
    satellite: str | None = None,
    min_frp: float | None = None,
    db: Session = Depends(get_db)
):
    query = db.query(models.ThermalAnomaly)

    if confidence is not None:
        query = query.filter(
            models.ThermalAnomaly.confidence == confidence
        )

    if satellite is not None:
        query = query.filter(
            models.ThermalAnomaly.satellite == satellite
        )

    if min_frp is not None:
        query = query.filter(
            models.ThermalAnomaly.frp >= min_frp
        )

    anomalies = query.all()

    return {
        "status": "success",
        "count": len(anomalies),
        "data": [
            {
                "id": item.id,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "frp": item.frp,
                "confidence": item.confidence,
                "satellite": item.satellite,
                "acq_date": item.acq_date,
                "acq_time": item.acq_time
            }
            for item in anomalies
        ]
    }
class IndustrialFacilityCreate(BaseModel):
    name: str
    latitude: float
    longitude: float
    facility_type: str | None = None
    source: str | None = None


@app.post("/industrial-facilities")
def create_industrial_facility(
    data: IndustrialFacilityCreate,
    db: Session = Depends(get_db)
):
    facility = models.IndustrialFacility(
        name=data.name,
        latitude=data.latitude,
        longitude=data.longitude,
        facility_type=data.facility_type,
        source=data.source
    )

    db.add(facility)
    db.commit()
    db.refresh(facility)

    return {
        "status": "success",
        "message": "Industrial facility created successfully",
        "data": {
            "id": facility.id,
            "name": facility.name,
            "latitude": facility.latitude,
            "longitude": facility.longitude,
            "facility_type": facility.facility_type,
            "source": facility.source
        }
    }
@app.get("/industrial-facilities")
def get_industrial_facilities(
    db: Session = Depends(get_db)
):
    facilities = db.query(models.IndustrialFacility).all()

    return {
        "status": "success",
        "count": len(facilities),
        "data": [
            {
                "id": item.id,
                "name": item.name,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "facility_type": item.facility_type,
                "source": item.source
            }
            for item in facilities
        ]
    }
@app.delete("/industrial-facilities/{facility_id}")
def delete_industrial_facility(
    facility_id: int,
    db: Session = Depends(get_db)
):
    facility = db.query(models.IndustrialFacility).filter(
        models.IndustrialFacility.id == facility_id
    ).first()

    if facility is None:
        return {
            "status": "error",
            "message": "Industrial facility not found"
        }

    db.delete(facility)
    db.commit()

    return {
        "status": "success",
        "message": "Industrial facility deleted successfully",
        "id": facility_id
    }
from math import radians, sin, cos, sqrt, atan2


@app.get("/thermal-anomalies/{anomaly_id}/nearby-facilities")
def get_nearby_facilities(
    anomaly_id: int,
    radius_km: float = 10,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    facilities = db.query(models.IndustrialFacility).all()

    nearby_facilities = []

    for facility in facilities:
        lat1 = radians(anomaly.latitude)
        lon1 = radians(anomaly.longitude)
        lat2 = radians(facility.latitude)
        lon2 = radians(facility.longitude)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            sin(dlat / 2) ** 2
            + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        )

        c = 2 * atan2(sqrt(a), sqrt(1 - a))

        distance_km = 6371 * c

        if distance_km <= radius_km:
            nearby_facilities.append({
                "id": facility.id,
                "name": facility.name,
                "latitude": facility.latitude,
                "longitude": facility.longitude,
                "facility_type": facility.facility_type,
                "source": facility.source,
                "distance_km": round(distance_km, 2)
            })

    return {
        "status": "success",
        "anomaly_id": anomaly_id,
        "radius_km": radius_km,
        "count": len(nearby_facilities),
        "data": nearby_facilities
    }
class ThermalAnomalyCreate(BaseModel):
    latitude: float
    longitude: float
    brightness: float | None = None
    frp: float | None = None
    confidence: str | None = None
    satellite: str | None = None
    acq_date: str | None = None
    acq_time: str | None = None


@app.post("/thermal-anomalies")
def create_thermal_anomaly(
    data: ThermalAnomalyCreate,
    db: Session = Depends(get_db)
):
    anomaly = models.ThermalAnomaly(
        latitude=data.latitude,
        longitude=data.longitude,
        brightness=data.brightness,
        frp=data.frp,
        confidence=data.confidence,
        satellite=data.satellite,
        acq_date=data.acq_date,
        acq_time=data.acq_time
    )

    db.add(anomaly)
    db.commit()
    db.refresh(anomaly)

    return {
        "status": "success",
        "message": "Thermal anomaly created successfully",
        "data": {
            "id": anomaly.id,
            "latitude": anomaly.latitude,
            "longitude": anomaly.longitude,
            "brightness": anomaly.brightness,
            "frp": anomaly.frp,
            "confidence": anomaly.confidence,
            "satellite": anomaly.satellite,
            "acq_date": anomaly.acq_date,
            "acq_time": anomaly.acq_time
        }
    }
from math import radians, sin, cos, sqrt, atan2


@app.get("/thermal-anomalies/{anomaly_id}/nearby-facilities")
def get_nearby_facilities(
    anomaly_id: int,
    radius_km: float = 10,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    facilities = db.query(models.IndustrialFacility).all()

    nearby_facilities = []

    for facility in facilities:
        lat1 = radians(anomaly.latitude)
        lon1 = radians(anomaly.longitude)
        lat2 = radians(facility.latitude)
        lon2 = radians(facility.longitude)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            sin(dlat / 2) ** 2
            + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        )

        c = 2 * atan2(sqrt(a), sqrt(1 - a))

        distance_km = 6371 * c

        if distance_km <= radius_km:
            nearby_facilities.append({
                "id": facility.id,
                "name": facility.name,
                "latitude": facility.latitude,
                "longitude": facility.longitude,
                "facility_type": facility.facility_type,
                "source": facility.source,
                "distance_km": round(distance_km, 2)
            })

    return {
        "status": "success",
        "anomaly_id": anomaly_id,
        "radius_km": radius_km,
        "count": len(nearby_facilities),
        "data": nearby_facilities
    }
@app.get("/thermal-anomalies/{anomaly_id}/risk-assessment")
def assess_risk(
    anomaly_id: int,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    facilities = db.query(models.IndustrialFacility).all()

    nearby_facility = False
    nearest_distance = None

    for facility in facilities:
        lat1 = radians(anomaly.latitude)
        lon1 = radians(anomaly.longitude)
        lat2 = radians(facility.latitude)
        lon2 = radians(facility.longitude)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            sin(dlat / 2) ** 2
            + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        )

        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        distance_km = 6371 * c

        if nearest_distance is None or distance_km < nearest_distance:
            nearest_distance = distance_km

        if distance_km <= 10:
            nearby_facility = True

    frp_value = anomaly.frp if anomaly.frp is not None else 0
    confidence_value = str(anomaly.confidence).strip().lower() if anomaly.confidence else ""

    if frp_value >= 40 and nearby_facility:
        risk_level = "HIGH"
    elif frp_value >= 20 or nearby_facility:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "status": "success",
        "anomaly_id": anomaly_id,
        "risk_level": risk_level,
        "frp": frp_value,
        "confidence": confidence_value,
        "nearby_industrial_facility": nearby_facility,
        "nearest_facility_distance_km": (
            round(nearest_distance, 2)
            if nearest_distance is not None
            else None
        )
    }
from app.osm_service import fetch_osm_industrial_facilities


@app.get("/osm-test")
def osm_test():
    try:
        data = test_osm_connection()

        return {
            "status": "success",
            "count": len(data.get("elements", [])),
            "data": data.get("elements", [])
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
@app.get("/osm-facilities")
def get_osm_facilities():
    try:
        data = fetch_osm_industrial_facilities()
        facilities = []

        for item in data.get("elements", []):
            tags = item.get("tags", {})

            if item["type"] == "node":
                latitude = item.get("lat")
                longitude = item.get("lon")
            else:
                center = item.get("center", {})
                latitude = center.get("lat")
                longitude = center.get("lon")

            if latitude is None or longitude is None:
                continue

            facilities.append({
                "name": tags.get("name", "Unnamed Industrial Facility"),
                "latitude": latitude,
                "longitude": longitude,
                "facility_type": tags.get(
                    "industrial",
                    tags.get("landuse", "industrial")
                ),
                "source": "OpenStreetMap"
            })

        return {
            "status": "success",
            "count": len(facilities),
            "data": facilities
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
@app.post("/osm-facilities/import")
def import_osm_facilities(db: Session = Depends(get_db)):
    try:
        data = fetch_osm_industrial_facilities()

        imported = []

        for item in data.get("elements", []):
            tags = item.get("tags", {})

            if item["type"] == "node":
                latitude = item.get("lat")
                longitude = item.get("lon")
            else:
                center = item.get("center", {})
                latitude = center.get("lat")
                longitude = center.get("lon")

            if latitude is None or longitude is None:
                continue

            facility = models.IndustrialFacility(
                name=tags.get(
                    "name",
                    "Unnamed Industrial Facility"
                ),
                latitude=latitude,
                longitude=longitude,
                facility_type=tags.get(
                    "industrial",
                    tags.get("landuse", "industrial")
                ),
                source="OpenStreetMap"
            )

            db.add(facility)
            imported.append(facility)

        db.commit()

        return {
            "status": "success",
            "message": "OSM industrial facilities imported successfully",
            "count": len(imported)
        }

    except Exception as e:
        db.rollback()

        return {
            "status": "error",
            "message": str(e)
        }    
@app.get("/industrial-facilities")
def get_industrial_facilities(
    db: Session = Depends(get_db)
):
    facilities = db.query(models.IndustrialFacility).all()

    return {
        "status": "success",
        "count": len(facilities),
        "data": [
            {
                "id": item.id,
                "name": item.name,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "facility_type": item.facility_type,
                "source": item.source
            }
            for item in facilities
        ]
    }    
@app.get("/dashboard/summary")
def dashboard_summary(
    db: Session = Depends(get_db)
):
    anomalies = db.query(models.ThermalAnomaly).all()
    facilities = db.query(models.IndustrialFacility).all()

    high_count = 0
    medium_count = 0
    low_count = 0

    for anomaly in anomalies:
        frp = anomaly.frp or 0
        confidence = (anomaly.confidence or "").lower()

        if frp >= 30 and confidence == "high":
            high_count += 1
        elif frp >= 10:
            medium_count += 1
        else:
            low_count += 1

    return {
        "status": "success",
        "summary": {
            "total_anomalies": len(anomalies),
            "high_risk": high_count,
            "medium_risk": medium_count,
            "low_risk": low_count,
            "total_industrial_facilities": len(facilities)
        }
    }
@app.post("/ml/predict")
def ml_predict(data: MLPredictionInput):

    result = predict_industrial_risk(
        data.model_dump()
    )

    return {
        "status": "success",
        **result
    }
@app.get("/thermal-anomalies/{anomaly_id}/ml-assessment")
def ml_assessment(
    anomaly_id: int,
    db: Session = Depends(get_db)
):
    anomaly = db.query(models.ThermalAnomaly).filter(
        models.ThermalAnomaly.id == anomaly_id
    ).first()

    if anomaly is None:
        return {
            "status": "error",
            "message": "Thermal anomaly not found"
        }

    ml_input = {
        "bright_ti4": anomaly.bright_ti4,
        "bright_ti5": anomaly.bright_ti5,
        "thermal_difference": anomaly.thermal_difference,
        "frp": anomaly.frp,
        "confidence_score": anomaly.confidence_score,
        "hour": anomaly.hour,
        "is_night": anomaly.is_night,
        "persistence_days": anomaly.persistence_days,
        "detection_count": anomaly.detection_count
    }

    result = predict_industrial_risk(ml_input)

    return {
        "status": "success",
        "anomaly_id": anomaly_id,
        **result
    }