# Pydantic models for Call Triage system
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum
import datetime

class UrgencyLevel(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class CallCategory(str, Enum):
    # Servicios de emergencia
    EMERGENCY_BREAKDOWN = "emergency_breakdown"      # Vehículo varado/no arranca
    ACCIDENT_DAMAGE = "accident_damage"             # Daños por accidente
    ROADSIDE_ASSISTANCE = "roadside_assistance"     # Asistencia en carretera
    
    # Servicios de mantenimiento
    SCHEDULED_MAINTENANCE = "scheduled_maintenance"  # Mantenimiento programado
    PREVENTIVE_SERVICE = "preventive_service"       # Servicio preventivo
    OIL_CHANGE = "oil_change"                       # Cambio de aceite
    TIRE_SERVICE = "tire_service"                   # Servicio de llantas
    BRAKE_SERVICE = "brake_service"                 # Servicio de frenos
    
    # Reparaciones mecánicas
    ENGINE_REPAIR = "engine_repair"                 # Reparación de motor
    TRANSMISSION_REPAIR = "transmission_repair"     # Reparación de transmisión
    ELECTRICAL_REPAIR = "electrical_repair"         # Reparación eléctrica
    AC_HEATING = "ac_heating"                       # Aire acondicionado/calefacción
    SUSPENSION_REPAIR = "suspension_repair"         # Reparación de suspensión
    
    # Servicios administrativos
    APPOINTMENT_SCHEDULING = "appointment_scheduling" # Programar cita
    PRICE_ESTIMATE = "price_estimate"               # Cotización/presupuesto
    WARRANTY_INQUIRY = "warranty_inquiry"           # Consulta de garantía
    PARTS_AVAILABILITY = "parts_availability"       # Disponibilidad de refacciones
    PAYMENT_BILLING = "payment_billing"             # Facturación y pagos
    
    # Otros servicios
    VEHICLE_INSPECTION = "vehicle_inspection"       # Inspección vehicular
    GENERAL_INQUIRY = "general_inquiry"             # Consulta general
    COMPLAINTS = "complaints"                       # Quejas
    OTHER = "other"                                 # Otros

class Department(str, Enum):
    # Departamentos operativos
    EMERGENCY_DISPATCH = "emergency_dispatch"       # Despacho de emergencias
    MECHANIC_SHOP = "mechanic_shop"                # Taller mecánico
    ELECTRICAL_DEPT = "electrical_dept"            # Departamento eléctrico
    BODY_SHOP = "body_shop"                        # Hojalatería y pintura
    TIRE_CENTER = "tire_center"                    # Centro de llantas
    
    # Departamentos de servicio
    SERVICE_ADVISOR = "service_advisor"            # Asesor de servicio
    PARTS_DEPARTMENT = "parts_department"          # Departamento de refacciones
    APPOINTMENT_DESK = "appointment_desk"          # Mesa de citas
    CASHIER = "cashier"                           # Caja/facturación
    
    # Administración
    MANAGEMENT = "management"                      # Gerencia
    CUSTOMER_SERVICE = "customer_service"         # Atención al cliente
    ESCALATION = "escalation"                     # Escalamiento

class SentimentLevel(str, Enum):
    VERY_POSITIVE = "very_positive"
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    VERY_NEGATIVE = "very_negative"

class EmotionDetection(BaseModel):
    emotion: str = Field(description="Detected emotion")
    confidence: float = Field(ge=0.0, le=1.0, description="Emotion detection confidence")
    intensity: str = Field(description="Emotion intensity level")

class SentimentAnalysis(BaseModel):
    overall_sentiment: SentimentLevel = Field(description="Overall call sentiment")
    confidence: float = Field(ge=0.0, le=1.0, description="Sentiment confidence")
    emotions: List[EmotionDetection] = Field(default_factory=list)
    tone_analysis: Dict[str, float] = Field(description="Detailed tone analysis")
    escalation_risk: float = Field(ge=0.0, le=1.0, description="Risk of call escalation")

class VehicleInfo(BaseModel):
    make: Optional[str] = Field(default=None, description="Vehicle manufacturer/make")
    model: Optional[str] = Field(default=None, description="Vehicle model")
    year: Optional[int] = Field(default=None, description="Vehicle year")
    vin: Optional[str] = Field(default=None, description="Vehicle identification number")
    plate: Optional[str] = Field(default=None, description="License plate number")
    color: Optional[str] = Field(default=None, description="Vehicle color")
    mileage: Optional[int] = Field(default=None, description="Current mileage")
    immobilized: bool = Field(default=False, description="Vehicle is immobilized/cannot drive")

class CallMetadata(BaseModel):
    call_id: str = Field(description="Unique call identifier")
    duration: float = Field(description="Call duration in seconds")
    audio_quality: float = Field(ge=0.0, le=1.0, description="Audio quality score")
    language: str = Field(description="Detected language")
    caller_id: Optional[str] = Field(default=None, description="Caller identification")
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.now)
    file_format: str = Field(description="Audio file format")
    file_size: int = Field(description="File size in bytes")

class KeyPhrase(BaseModel):
    phrase: str = Field(description="Extracted key phrase")
    relevance_score: float = Field(ge=0.0, le=1.0, description="Phrase relevance")
    category: str = Field(description="Phrase category")

class Issue(BaseModel):
    description: str = Field(description="Issue description")
    severity: UrgencyLevel = Field(description="Issue severity level")
    category: CallCategory = Field(description="Issue category")
    resolution_suggestion: Optional[str] = Field(description="Suggested resolution")

class RouteRecommendation(BaseModel):
    primary_department: Department = Field(description="Primary routing destination")
    secondary_departments: List[Department] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, description="Routing confidence")
    reasoning: str = Field(description="Routing reasoning")
    estimated_handling_time: int = Field(description="Estimated handling time in minutes")
    required_skills: List[str] = Field(default_factory=list)

class CallPriority(BaseModel):
    urgency_score: float = Field(ge=0.0, le=1.0, description="Urgency score")
    importance_score: float = Field(ge=0.0, le=1.0, description="Importance score")
    priority_level: UrgencyLevel = Field(description="Overall priority level")
    sla_requirement: int = Field(description="SLA response time in minutes")
    escalation_threshold: float = Field(description="Auto-escalation threshold")

class CallSummary(BaseModel):
    executive_summary: str = Field(description="Brief executive summary")
    key_points: List[str] = Field(description="Main discussion points")
    action_items: List[str] = Field(default_factory=list)
    customer_request: str = Field(description="Primary customer request")
    resolution_status: str = Field(description="Current resolution status")

class CallAnalysis(BaseModel):
    # Basic information
    metadata: CallMetadata
    transcript: str = Field(description="Full call transcript")
    
    # Vehicle information (for automotive/repair shop scenarios)
    vehicle: Optional[VehicleInfo] = Field(default=None, description="Vehicle information if applicable")
    
    # AI Analysis results
    sentiment_analysis: SentimentAnalysis
    category: CallCategory = Field(description="Primary call category")
    secondary_categories: List[CallCategory] = Field(default_factory=list)
    
    # Content analysis
    key_phrases: List[KeyPhrase] = Field(default_factory=list)
    issues_identified: List[Issue] = Field(default_factory=list)
    
    # Routing and priority
    route_recommendation: RouteRecommendation
    priority: CallPriority
    
    # Summary
    call_summary: CallSummary
    
    # Processing info
    processing_time: float = Field(description="Analysis processing time")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Overall analysis confidence")
    analysis_timestamp: datetime.datetime = Field(default_factory=datetime.datetime.now)

class TriageRequest(BaseModel):
    include_sentiment: bool = Field(default=True, description="Include sentiment analysis")
    include_emotions: bool = Field(default=True, description="Include emotion detection")
    include_routing: bool = Field(default=True, description="Include routing recommendations")
    include_summary: bool = Field(default=True, description="Include call summary")
    priority_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Escalation threshold")
    language_hint: Optional[str] = Field(description="Language hint for transcription")

class BatchTriageRequest(BaseModel):
    calls: List[str] = Field(description="List of call IDs to analyze")
    include_analytics: bool = Field(default=True, description="Include batch analytics")
    filter_by_category: Optional[List[CallCategory]] = Field(description="Filter by categories")
    min_urgency: Optional[UrgencyLevel] = Field(description="Minimum urgency level")

class CallMetrics(BaseModel):
    total_calls: int = Field(description="Total number of calls")
    average_duration: float = Field(description="Average call duration")
    sentiment_distribution: Dict[str, int] = Field(description="Sentiment breakdown")
    category_distribution: Dict[str, int] = Field(description="Category breakdown")
    urgency_distribution: Dict[str, int] = Field(description="Urgency breakdown")
    department_routing: Dict[str, int] = Field(description="Department routing stats")
    escalation_rate: float = Field(description="Percentage of escalated calls")
    average_confidence: float = Field(description="Average analysis confidence")

class BatchTriageResponse(BaseModel):
    analyses: List[CallAnalysis] = Field(description="Individual call analyses")
    metrics: CallMetrics = Field(description="Batch metrics")
    recommendations: List[str] = Field(description="Operational recommendations")
    alerts: List[str] = Field(description="Critical alerts")
    processing_time: float = Field(description="Total batch processing time")

class RealtimeUpdate(BaseModel):
    call_id: str = Field(description="Call identifier")
    status: str = Field(description="Current processing status")
    partial_transcript: Optional[str] = Field(description="Partial transcript")
    preliminary_sentiment: Optional[str] = Field(description="Preliminary sentiment")
    estimated_category: Optional[CallCategory] = Field(description="Estimated category")
    progress_percentage: float = Field(ge=0.0, le=100.0, description="Processing progress")

class EscalationAlert(BaseModel):
    call_id: str = Field(description="Call requiring escalation")
    urgency_level: UrgencyLevel = Field(description="Urgency level")
    reason: str = Field(description="Escalation reason")
    suggested_actions: List[str] = Field(description="Suggested immediate actions")
    escalation_timestamp: datetime.datetime = Field(default_factory=datetime.datetime.now)
    assigned_agent: Optional[str] = Field(description="Assigned escalation agent")

class DashboardMetrics(BaseModel):
    current_queue_size: int = Field(description="Current calls in queue")
    average_wait_time: float = Field(description="Average wait time in minutes")
    calls_per_hour: float = Field(description="Calls per hour rate")
    agent_utilization: Dict[str, float] = Field(description="Agent utilization rates")
    sla_compliance: float = Field(description="SLA compliance percentage")
    customer_satisfaction: float = Field(description="Customer satisfaction score")
    active_escalations: int = Field(description="Number of active escalations")

# Response models for API endpoints
class TriageResponse(BaseModel):
    analysis: CallAnalysis
    alerts: List[EscalationAlert] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)

class HealthResponse(BaseModel):
    status: str
    services: Dict[str, bool]
    queue_status: Dict[str, Any]
    version: str = "1.0.0"

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    call_id: Optional[str] = None
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.now)