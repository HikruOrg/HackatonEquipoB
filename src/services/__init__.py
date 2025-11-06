# Services for Call Triage system
import os
import json
import asyncio
import logging
import time
from typing import Dict, Any, List, Optional, BinaryIO
from openai import AsyncAzureOpenAI
from azure.cognitiveservices.speech import (
    SpeechConfig, AudioConfig, SpeechRecognizer,
    ResultReason, CancellationReason
)

# Import pydub for audio conversion
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    logging.warning("pydub not available - audio conversion disabled")

from ..models import (
    CallAnalysis, SentimentAnalysis, SentimentLevel, CallCategory, Department,
    UrgencyLevel, CallMetadata, KeyPhrase, Issue, RouteRecommendation,
    CallPriority, CallSummary, EmotionDetection, VehicleInfo
)

logger = logging.getLogger(__name__)

class AudioTranscriptionService:
    """Service for transcribing audio using Azure Speech Services"""
    
    def __init__(self, speech_key: str, speech_region: str):
        self.speech_config = SpeechConfig(subscription=speech_key, region=speech_region)
        self.speech_config.speech_recognition_language = "es-ES"  # Default to Spanish
        
        # Configure audio processing settings
        self.speech_config.set_property_by_name("SpeechServiceConnection_InitialSilenceTimeoutMs", "30000")
        self.speech_config.set_property_by_name("SpeechServiceConnection_EndSilenceTimeoutMs", "30000")
    
    def _convert_audio_format(self, audio_path: str) -> Optional[str]:
        """Convert audio to WAV format if pydub is available"""
        if not PYDUB_AVAILABLE:
            logger.warning("pydub not available - cannot convert audio format")
            return None
        
        try:
            # Try to load the audio file
            audio = AudioSegment.from_file(audio_path)
            
            # Convert to WAV format with optimal settings for speech recognition
            converted_path = audio_path.rsplit('.', 1)[0] + '_converted.wav'
            
            # Export as 16-bit WAV, mono, 16kHz (optimal for speech recognition)
            audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            audio.export(converted_path, format="wav")
            
            logger.info(f"Audio converted to WAV: {converted_path}")
            return converted_path
            
        except Exception as e:
            logger.error(f"Audio conversion failed: {str(e)}")
            return None
    
    def _validate_audio_file(self, audio_path: str) -> bool:
        """Validate if audio file exists and has correct format"""
        try:
            if not os.path.exists(audio_path):
                logger.error(f"Audio file does not exist: {audio_path}")
                return False
            
            file_size = os.path.getsize(audio_path)
            if file_size == 0:
                logger.error(f"Audio file is empty: {audio_path}")
                return False
            
            # Check file extension
            allowed_extensions = ['.wav', '.mp3', '.m4a', '.ogg', '.flac']
            file_ext = os.path.splitext(audio_path)[1].lower()
            if file_ext not in allowed_extensions:
                logger.warning(f"Potentially unsupported audio format: {file_ext}")
            
            logger.info(f"Audio file validation passed: {audio_path} ({file_size} bytes)")
            return True
            
        except Exception as e:
            logger.error(f"Audio file validation failed: {str(e)}")
            return False
    
    async def transcribe_audio(self, audio_path: str, language_hint: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe audio file to text"""
        original_path = audio_path
        converted_path = None
        
        try:
            start_time = time.time()
            
            # Validate audio file first
            if not self._validate_audio_file(audio_path):
                return {
                    "success": False,
                    "error": "Audio file validation failed",
                    "processing_time": 0
                }
            
            # Set language if provided
            if language_hint:
                self.speech_config.speech_recognition_language = language_hint
                logger.info(f"Using language: {language_hint}")
            
            # Try original file first, then try conversion if it fails
            for attempt in range(2):
                try:
                    # Configure audio input with error handling
                    try:
                        audio_config = AudioConfig(filename=audio_path)
                    except Exception as audio_error:
                        logger.error(f"Failed to create audio config: {str(audio_error)}")
                        if attempt == 0 and PYDUB_AVAILABLE:
                            # Try converting the audio format
                            logger.info("Attempting audio format conversion...")
                            converted_path = self._convert_audio_format(original_path)
                            if converted_path:
                                audio_path = converted_path
                                continue
                        return {
                            "success": False,
                            "error": f"Audio configuration failed: {str(audio_error)}",
                            "processing_time": time.time() - start_time
                        }
                    
                    # Create recognizer with error handling
                    try:
                        recognizer = SpeechRecognizer(speech_config=self.speech_config, audio_config=audio_config)
                    except Exception as recognizer_error:
                        logger.error(f"Failed to create speech recognizer: {str(recognizer_error)}")
                        if attempt == 0 and PYDUB_AVAILABLE:
                            # Try converting the audio format
                            logger.info("Attempting audio format conversion...")
                            converted_path = self._convert_audio_format(original_path)
                            if converted_path:
                                audio_path = converted_path
                                continue
                        return {
                            "success": False,
                            "error": f"Speech recognizer creation failed: {str(recognizer_error)}",
                            "processing_time": time.time() - start_time
                        }
                    
                    # Transcribe with timeout
                    try:
                        logger.info(f"Starting transcription for: {audio_path}")
                        result = await asyncio.wait_for(
                            asyncio.to_thread(recognizer.recognize_once),
                            timeout=60.0  # 60 second timeout
                        )
                        break  # Success, exit retry loop
                        
                    except asyncio.TimeoutError:
                        logger.error("Transcription timed out")
                        return {
                            "success": False,
                            "error": "Transcription timed out",
                            "processing_time": time.time() - start_time
                        }
                    except Exception as transcription_error:
                        logger.error(f"Transcription error (attempt {attempt + 1}): {str(transcription_error)}")
                        if attempt == 0 and PYDUB_AVAILABLE and "SPXERR_INVALID_HEADER" in str(transcription_error):
                            # Try converting the audio format
                            logger.info("Audio header error detected, attempting format conversion...")
                            converted_path = self._convert_audio_format(original_path)
                            if converted_path:
                                audio_path = converted_path
                                continue
                        return {
                            "success": False,
                            "error": f"Transcription failed: {str(transcription_error)}",
                            "processing_time": time.time() - start_time
                        }
                        
                except Exception as e:
                    if attempt == 1:  # Last attempt
                        logger.error(f"All transcription attempts failed: {str(e)}")
                        return {
                            "success": False,
                            "error": f"Transcription failed after retry: {str(e)}",
                            "processing_time": time.time() - start_time
                        }
            
            processing_time = time.time() - start_time
            
            if result.reason == ResultReason.RecognizedSpeech:
                logger.info(f"Transcription successful: {len(result.text)} characters")
                
                # Handle duration - it might be a timedelta or integer
                duration = 0
                if hasattr(result, 'duration') and result.duration is not None:
                    if hasattr(result.duration, 'total_seconds'):
                        duration = result.duration.total_seconds()
                    else:
                        # Duration might be in milliseconds or seconds as integer
                        duration = float(result.duration)
                        if duration > 10000:  # Likely milliseconds
                            duration = duration / 1000.0
                
                return {
                    "success": True,
                    "transcript": result.text,
                    "language": self.speech_config.speech_recognition_language,
                    "duration": duration,
                    "processing_time": processing_time
                }
            elif result.reason == ResultReason.NoMatch:
                logger.warning(f"No speech recognized in audio: {audio_path}")
                return {
                    "success": False,
                    "error": "No speech recognized in audio file",
                    "processing_time": processing_time
                }
            elif result.reason == ResultReason.Canceled:
                cancellation = result.cancellation_details
                error_msg = f"Transcription canceled: {cancellation.reason}"
                if cancellation.error_details:
                    error_msg += f" - {cancellation.error_details}"
                logger.error(error_msg)
                return {
                    "success": False,
                    "error": error_msg,
                    "processing_time": processing_time
                }
            else:
                logger.error(f"Unexpected result reason: {result.reason}")
                return {
                    "success": False,
                    "error": f"Unexpected transcription result: {result.reason}",
                    "processing_time": processing_time
                }
            
        except Exception as e:
            logger.error(f"Transcription failed: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "processing_time": time.time() - start_time if 'start_time' in locals() else 0
            }
        finally:
            # Clean up converted file if it was created
            if converted_path and os.path.exists(converted_path):
                try:
                    # Add a small delay to let Azure Speech release the file
                    time.sleep(0.5)
                    os.remove(converted_path)
                    logger.info(f"Cleaned up converted file: {converted_path}")
                except Exception as cleanup_error:
                    logger.warning(f"Failed to cleanup converted file: {cleanup_error}")
                    # Schedule cleanup for later
                    try:
                        import threading
                        def delayed_cleanup():
                            time.sleep(2)
                            try:
                                if os.path.exists(converted_path):
                                    os.remove(converted_path)
                                    logger.info(f"Delayed cleanup successful: {converted_path}")
                            except:
                                pass
                        threading.Thread(target=delayed_cleanup, daemon=True).start()
                    except:
                        pass

class AIAnalysisService:
    """Service for AI-powered call analysis using Azure OpenAI"""
    
    def __init__(self, azure_openai_api_key: str, azure_openai_endpoint: str, azure_openai_deployment: str, api_version: str = "2024-08-01-preview"):
        self.client = AsyncAzureOpenAI(
            api_key=azure_openai_api_key,
            azure_endpoint=azure_openai_endpoint,
            api_version=api_version
        )
        self.deployment_name = azure_openai_deployment
        self.max_retries = 3
    
    async def analyze_sentiment(self, transcript: str) -> SentimentAnalysis:
        """Analyze call sentiment and emotions"""
        try:
            prompt = f"""
Analyze the sentiment and emotions in this customer service call transcript.

Transcript:
"{transcript}"

Provide comprehensive sentiment analysis with JSON:
{{
    "overall_sentiment": "very_positive|positive|neutral|negative|very_negative",
    "confidence": 0.0-1.0,
    "emotions": [
        {{"emotion": "emotion_name", "confidence": 0.0-1.0, "intensity": "low|medium|high"}}
    ],
    "tone_analysis": {{
        "professional": 0.0-1.0,
        "friendly": 0.0-1.0,
        "frustrated": 0.0-1.0,
        "angry": 0.0-1.0,
        "confused": 0.0-1.0,
        "satisfied": 0.0-1.0
    }},
    "escalation_risk": 0.0-1.0
}}

Consider:
- Customer tone and language
- Emotional intensity
- Satisfaction indicators
- Frustration or anger signals
- Risk of escalation
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=800
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # Parse emotions
            emotions = []
            for emotion_data in result.get("emotions", []):
                emotions.append(EmotionDetection(
                    emotion=emotion_data.get("emotion", "neutral"),
                    confidence=emotion_data.get("confidence", 0.5),
                    intensity=emotion_data.get("intensity", "medium")
                ))
            
            return SentimentAnalysis(
                overall_sentiment=result.get("overall_sentiment", "neutral"),
                confidence=result.get("confidence", 0.5),
                emotions=emotions,
                tone_analysis=result.get("tone_analysis", {}),
                escalation_risk=result.get("escalation_risk", 0.0)
            )
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {str(e)}")
            # Return neutral sentiment on error
            return SentimentAnalysis(
                overall_sentiment=SentimentLevel.NEUTRAL,
                confidence=0.0,
                emotions=[],
                tone_analysis={},
                escalation_risk=0.0
            )
    
    async def categorize_call(self, transcript: str) -> Dict[str, Any]:
        """Categorize call and identify secondary categories"""
        try:
            prompt = f"""
Categorize this automotive service call from a vehicle repair shop.

Transcript:
"{transcript}"

Available categories:

EMERGENCIES (Highest priority):
- emergency_breakdown: Vehicle stranded, won't start, roadside emergency
- accident_damage: Accident damage, collision
- roadside_assistance: Roadside assistance, towing

MAINTENANCE SERVICES:
- scheduled_maintenance: Scheduled maintenance per mileage
- preventive_service: General preventive service
- oil_change: Oil and filter change
- tire_service: Tire service, rotation, balancing
- brake_service: Brake service, pads, rotors

MECHANICAL REPAIRS:
- engine_repair: Engine repair, mechanical problems
- transmission_repair: Transmission problems, gearbox
- electrical_repair: Electrical problems, battery, alternator
- ac_heating: Air conditioning, heating
- suspension_repair: Suspension, shock absorbers

ADMINISTRATIVE SERVICES:
- appointment_scheduling: Schedule appointment, book service
- price_estimate: Quote, estimate, pricing
- warranty_inquiry: Warranty inquiries
- parts_availability: Parts availability
- payment_billing: Billing, payments, payment methods

OTHER:
- vehicle_inspection: Vehicle inspection, general review
- general_inquiry: General inquiries
- complaints: Complaints, dissatisfaction
- other: Other services

Respond in JSON:
{{
    "primary_category": "category_name",
    "secondary_categories": ["category1", "category2"],
    "confidence": 0.0-1.0,
    "reasoning": "Brief explanation of why this categorization",
    "urgency_indicators": ["indicator1", "indicator2"],
    "vehicle_status": "operational|immobilized|unknown"
}}
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=400
            )
            
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            logger.error(f"Call categorization failed: {str(e)}")
            return {
                "primary_category": "general_inquiry",
                "secondary_categories": [],
                "confidence": 0.0,
                "reasoning": "Error durante categorización",
                "urgency_indicators": [],
                "vehicle_status": "unknown"
            }
    
    async def extract_key_phrases(self, transcript: str) -> List[KeyPhrase]:
        """Extract key phrases and topics from transcript"""
        try:
            prompt = f"""
Extract the most important key phrases and topics from this call transcript.

Transcript:
"{transcript}"

Identify up to 10 key phrases that represent:
- Main topics discussed
- Customer requests or needs
- Important product/service mentions
- Action items or commitments

Provide JSON:
{{
    "key_phrases": [
        {{"phrase": "phrase text", "relevance_score": 0.0-1.0, "category": "topic|request|product|action"}}
    ]
}}
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=600
            )
            
            result = json.loads(response.choices[0].message.content)
            
            phrases = []
            for phrase_data in result.get("key_phrases", []):
                phrases.append(KeyPhrase(
                    phrase=phrase_data.get("phrase", ""),
                    relevance_score=phrase_data.get("relevance_score", 0.5),
                    category=phrase_data.get("category", "topic")
                ))
            
            return phrases
            
        except Exception as e:
            logger.error(f"Key phrase extraction failed: {str(e)}")
            return []
    
    async def extract_vehicle_info(self, transcript: str) -> Optional[VehicleInfo]:
        """Extract vehicle information from transcript (for automotive/repair scenarios)"""
        try:
            prompt = f"""
Extract vehicle information from this call transcript if mentioned.

Transcript:
"{transcript}"

Look for:
- Vehicle make/manufacturer (Ford, Toyota, Honda, Chevrolet, Nissan, Mazda, etc.)
- Vehicle model (F-150, Camry, Civic, Silverado, Altima, CX-5, etc.)
- Year of manufacture
- VIN (Vehicle Identification Number)
- License plate
- Color
- Mileage/odometer reading
- Whether vehicle is immobilized/broken down/stranded/won't start/cannot be driven

CRITICAL - IMMOBILIZED DETECTION:
Carefully analyze if the vehicle can be driven. Set immobilized to TRUE if ANY of these phrases appear:
- "won't start", "doesn't start", "can't start", "will not start"
- "broke down", "broken down", "stopped working"
- "stranded", "stuck", "dead"
- "can't drive", "cannot drive", "unable to drive"
- "not running", "not starting"
- Customer needs "towing", "tow truck", "roadside assistance"

Set immobilized to FALSE if:
- Customer says vehicle is "drivable", "operational", "running"
- Customer is asking about future maintenance/appointments
- No indication of current problems preventing driving

Set immobilized to null ONLY if there's absolutely no information about vehicle status.

IMPORTANT: Analyze the ENTIRE transcript carefully:
- Look for vehicle details mentioned anywhere in the conversation
- Pay close attention to context clues
- Extract mileage even if mentioned casually (e.g., "has 85,000 miles")

Provide JSON (use null for fields not mentioned):
{{
    "make": "manufacturer name or null",
    "model": "model name or null",
    "year": year_number or null,
    "vin": "VIN or null",
    "plate": "license plate or null",
    "color": "color or null",
    "mileage": mileage_number or null,
    "immobilized": true/false/null based on criteria above
}}

If NO vehicle information is mentioned at all, return: {{"no_vehicle": true}}
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=400
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # If no vehicle mentioned, return None
            if result.get("no_vehicle"):
                return None
            
            # Create VehicleInfo object
            vehicle_info = VehicleInfo(
                make=result.get("make"),
                model=result.get("model"),
                year=result.get("year"),
                vin=result.get("vin"),
                plate=result.get("plate"),
                color=result.get("color"),
                mileage=result.get("mileage"),
                immobilized=result.get("immobilized") if result.get("immobilized") is not None else False
            )
            
            # Return None if no fields are populated
            if not any([vehicle_info.make, vehicle_info.model, vehicle_info.year, 
                       vehicle_info.vin, vehicle_info.plate]):
                return None
            
            return vehicle_info
            
        except Exception as e:
            logger.error(f"Vehicle info extraction failed: {str(e)}")
            return None
    
    async def identify_issues(self, transcript: str, sentiment: SentimentAnalysis) -> List[Issue]:
        """Identify customer issues and problems"""
        try:
            prompt = f"""
Identify all customer problems, failures or needs in this automotive repair shop call.

Transcript:
"{transcript}"

For each identified problem, provide:
- Clear problem description
- Severity: critical|high|medium|low
- Problem category (MUST use one of the valid categories below)
- Resolution suggestion

VALID CATEGORIES (use EXACTLY these values):
- emergency_breakdown: Vehicle won't start, breakdown, immobilized
- accident_damage: Collision, accident damage
- roadside_assistance: Towing, roadside help
- engine_repair: Engine problems, won't start, power loss
- transmission_repair: Transmission issues
- electrical_repair: Battery, alternator, electrical problems
- brake_service: Brake problems, pads, rotors
- suspension_repair: Suspension, shocks
- ac_heating: AC or heating issues
- tire_service: Tire problems
- scheduled_maintenance: Scheduled maintenance
- oil_change: Oil change
- preventive_service: Preventive service
- appointment_scheduling: Scheduling appointment
- price_estimate: Price inquiry
- warranty_inquiry: Warranty questions
- parts_availability: Parts inquiries
- payment_billing: Payment questions
- vehicle_inspection: Inspection needed
- general_inquiry: General questions
- complaints: Complaints
- other: Other issues

Severity criteria for automotive repair shop (based on DAMAGE and CLIENT NEEDS, NOT emotion):
- CRITICAL: Vehicle stranded/immobilized/won't start, accident damage with inability to drive, no brakes, safety emergency requiring immediate assistance, customer explicitly states urgent need
- HIGH: Problems preventing normal vehicle use, major component failure (engine problems, transmission issues), strange noises indicating serious damage, power loss, customer needs urgent repair within 24 hours
- MEDIUM: Overdue maintenance affecting performance, minor problems that allow driving but need attention, scheduled service that's past due, customer requests service within a week
- LOW: Preventive maintenance on schedule, general inquiries about services, routine appointments, customer is just asking for information or pricing

Focus ONLY on:
1. Physical damage to the vehicle described
2. What the customer is specifically requesting or needing (timeline matters)
3. Vehicle operability status (can they drive it or not?)
4. Safety concerns mentioned
5. Urgency keywords: "urgent", "emergency", "stranded", "won't start", "can't drive", "broke down", "immediately"

DO NOT consider customer emotions, tone, or frustration level when determining severity.

Analyze the ENTIRE transcript carefully for all issues mentioned.

Respond in JSON:
{{
    "issues": [
        {{
            "description": "Problem description",
            "severity": "critical|high|medium|low",
            "category": "MUST be one of the valid categories listed above",
            "resolution_suggestion": "Recommended resolution approach",
            "estimated_time": "estimated_repair_time",
            "parts_needed": ["part1", "part2"],
            "safety_concern": true/false
        }}
    ]
}}
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=1000
            )
            
            result = json.loads(response.choices[0].message.content)
            
            issues = []
            for issue_data in result.get("issues", []):
                issues.append(Issue(
                    description=issue_data.get("description", ""),
                    severity=issue_data.get("severity", "medium"),
                    category=issue_data.get("category", "general_inquiry"),
                    resolution_suggestion=issue_data.get("resolution_suggestion")
                ))
            
            return issues
            
        except Exception as e:
            logger.error(f"Issue identification failed: {str(e)}")
            return []
    
    async def generate_routing_recommendation(self, transcript: str, category: CallCategory, sentiment: SentimentAnalysis, issues: List[Issue]) -> RouteRecommendation:
        """Generate call routing recommendation"""
        try:
            issues_summary = "\n".join([f"- {issue.description} ({issue.severity})" for issue in issues[:5]])
            
            prompt = f"""
Recommend the best department to route this automotive repair shop call.

Call summary:
- Category: {category}
- Sentiment: {sentiment.overall_sentiment}
- Escalation risk: {sentiment.escalation_risk}
- Issues identified:
{issues_summary}

Available departments in the shop:

OPERATIONAL:
- emergency_dispatch: Emergencies, stranded vehicles, immediate assistance
- mechanic_shop: General mechanical repairs, engine, transmission
- electrical_dept: Electrical problems, battery, alternator, electrical system
- body_shop: Body work, painting, accident damage
- tire_center: Tire service, balancing, alignment

CUSTOMER SERVICE:
- service_advisor: Technical advice, quotes, explanations
- parts_department: Parts, parts availability
- appointment_desk: Appointment scheduling, agenda
- cashier: Billing, payments, warranties

ADMINISTRATION:
- management: Complex problems, serious complaints
- customer_service: General attention, follow-up
- escalation: Escalated cases, critical situations

Respond in JSON:
{{
    "primary_department": "primary_department",
    "secondary_departments": ["dept1", "dept2"],
    "confidence": 0.0-1.0,
    "reasoning": "Why this routing",
    "estimated_handling_time": estimated_minutes,
    "required_skills": ["skill1", "skill2"],
    "priority_level": "critical|high|medium|low",
    "tools_needed": ["tool1", "tool2"]
}}
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=600
            )
            
            result = json.loads(response.choices[0].message.content)
            
            return RouteRecommendation(
                primary_department=result.get("primary_department", "customer_service"),
                secondary_departments=result.get("secondary_departments", []),
                confidence=result.get("confidence", 0.5),
                reasoning=result.get("reasoning", ""),
                estimated_handling_time=result.get("estimated_handling_time", 30),
                required_skills=result.get("required_skills", [])
            )
            
        except Exception as e:
            logger.error(f"Routing recommendation failed: {str(e)}")
            return RouteRecommendation(
                primary_department=Department.CUSTOMER_SERVICE,
                secondary_departments=[],
                confidence=0.0,
                reasoning="Error generando recomendación de enrutamiento",
                estimated_handling_time=30,
                required_skills=[]
            )
    
    async def calculate_priority(self, sentiment: SentimentAnalysis, issues: List[Issue], category: CallCategory, call_summary: CallSummary) -> CallPriority:
        """Calculate call priority level for automotive workshop based on damage and customer needs"""
        try:
            # Base urgency from issues severity (NOT from sentiment)
            urgency_score = 0.0
            
            # Set urgency based on issue severity
            if any(issue.severity == UrgencyLevel.CRITICAL for issue in issues):
                urgency_score = 0.95
            elif any(issue.severity == UrgencyLevel.HIGH for issue in issues):
                urgency_score = 0.75
            elif any(issue.severity == UrgencyLevel.MEDIUM for issue in issues):
                urgency_score = 0.50
            else:
                urgency_score = 0.25
            
            # Analyze call summary for additional urgency indicators
            summary_text = f"{call_summary.executive_summary} {' '.join(call_summary.key_points)} {call_summary.customer_request}".lower()
            
            # Check for LOWERING urgency keywords (non-urgent indicators)
            non_urgent_keywords = ['non-urgent', 'not urgent', 'no rush', 'no hurry', 
                                  'just asking', 'just wondering', 'information only',
                                  'planning ahead', 'future', 'next month', 'next week']
            
            # Check for critical urgency keywords in summary
            critical_keywords = ['stranded', 'emergency', "won't start", "can't start", "broken down", 
                               "accident", "immobilized", "can't drive", "stuck", "no brakes"]
            high_keywords = ['urgent', 'immediately', 'asap', 'right away', 'today', 
                           'major problem', 'serious', 'dangerous', 'unsafe']
            
            # If explicitly non-urgent, keep urgency low
            if any(keyword in summary_text for keyword in non_urgent_keywords):
                urgency_score = min(urgency_score, 0.25)
            elif any(keyword in summary_text for keyword in critical_keywords):
                urgency_score = max(urgency_score, 0.95)
            elif any(keyword in summary_text for keyword in high_keywords):
                urgency_score = max(urgency_score, 0.75)
            
            # Check vehicle condition from summary
            if 'immobilized' in summary_text or 'inoperable' in summary_text:
                urgency_score = max(urgency_score, 0.90)
            
            # Category-based urgency for automotive workshop
            category_urgency_map = {
                # Emergencias - máxima prioridad
                CallCategory.EMERGENCY_BREAKDOWN: 0.95,
                CallCategory.ACCIDENT_DAMAGE: 0.90,
                CallCategory.ROADSIDE_ASSISTANCE: 0.85,
                
                # Reparaciones críticas del motor
                CallCategory.ENGINE_REPAIR: 0.70,
                CallCategory.BRAKE_SERVICE: 0.75,  # Frenos son críticos para seguridad
                CallCategory.TRANSMISSION_REPAIR: 0.65,
                
                # Reparaciones importantes
                CallCategory.ELECTRICAL_REPAIR: 0.60,
                CallCategory.SUSPENSION_REPAIR: 0.55,
                CallCategory.AC_HEATING: 0.40,
                
                # Servicios de mantenimiento
                CallCategory.SCHEDULED_MAINTENANCE: 0.35,
                CallCategory.OIL_CHANGE: 0.30,
                CallCategory.TIRE_SERVICE: 0.45,
                CallCategory.PREVENTIVE_SERVICE: 0.35,
                
                # Servicios administrativos
                CallCategory.APPOINTMENT_SCHEDULING: 0.25,
                CallCategory.PRICE_ESTIMATE: 0.30,
                CallCategory.WARRANTY_INQUIRY: 0.35,
                CallCategory.PARTS_AVAILABILITY: 0.40,
                CallCategory.PAYMENT_BILLING: 0.30,
                
                # Otros
                CallCategory.VEHICLE_INSPECTION: 0.35,
                CallCategory.GENERAL_INQUIRY: 0.25,
                CallCategory.COMPLAINTS: 0.60,
                CallCategory.OTHER: 0.30
            }
            
            category_urgency = category_urgency_map.get(category, 0.30)
            
            # For administrative categories, only increase urgency if there are actual urgent indicators
            # Don't let category baseline override issue-based urgency for low-priority admin tasks
            administrative_categories = [
                CallCategory.APPOINTMENT_SCHEDULING,
                CallCategory.PRICE_ESTIMATE,
                CallCategory.WARRANTY_INQUIRY,
                CallCategory.PARTS_AVAILABILITY,
                CallCategory.PAYMENT_BILLING,
                CallCategory.GENERAL_INQUIRY
            ]
            
            # If it's an administrative category and issues are all LOW, keep urgency low
            if category in administrative_categories:
                has_urgent_indicators = any(keyword in summary_text for keyword in critical_keywords + high_keywords)
                if not has_urgent_indicators and all(issue.severity == UrgencyLevel.LOW for issue in issues):
                    # Keep the low urgency, don't override with category baseline
                    urgency_score = min(urgency_score, 0.30)
                else:
                    urgency_score = max(urgency_score, category_urgency)
            else:
                # For service/repair categories, use category baseline as minimum
                urgency_score = max(urgency_score, category_urgency)
            
            # Importance score (based on category and business impact)
            importance_map = {
                # Emergencias tienen alta importancia
                CallCategory.EMERGENCY_BREAKDOWN: 1.0,
                CallCategory.ACCIDENT_DAMAGE: 0.95,
                CallCategory.ROADSIDE_ASSISTANCE: 0.90,
                
                # Reparaciones mayores
                CallCategory.ENGINE_REPAIR: 0.80,
                CallCategory.TRANSMISSION_REPAIR: 0.75,
                CallCategory.BRAKE_SERVICE: 0.85,  # Seguridad
                
                # Servicios regulares
                CallCategory.ELECTRICAL_REPAIR: 0.70,
                CallCategory.SUSPENSION_REPAIR: 0.65,
                CallCategory.AC_HEATING: 0.50,
                
                # Mantenimiento
                CallCategory.SCHEDULED_MAINTENANCE: 0.60,
                CallCategory.OIL_CHANGE: 0.55,
                CallCategory.TIRE_SERVICE: 0.65,
                CallCategory.PREVENTIVE_SERVICE: 0.60,
                
                # Administrativos - importancia basada en si genera negocio, pero urgencia baja
                CallCategory.APPOINTMENT_SCHEDULING: 0.50,  # Importante pero no urgente
                CallCategory.PRICE_ESTIMATE: 0.55,  # Puede generar ventas pero no es urgente
                CallCategory.WARRANTY_INQUIRY: 0.50,
                CallCategory.PARTS_AVAILABILITY: 0.50,
                CallCategory.PAYMENT_BILLING: 0.65,  # Más importante para negocio
                
                # Otros
                CallCategory.VEHICLE_INSPECTION: 0.60,
                CallCategory.GENERAL_INQUIRY: 0.40,  # Reducido
                CallCategory.COMPLAINTS: 0.85,  # Alta importancia para retención
                CallCategory.OTHER: 0.45
            }
            
            importance_score = importance_map.get(category, 0.50)
            
            # For non-urgent administrative tasks, reduce importance further
            if category in administrative_categories:
                has_urgent_indicators = any(keyword in summary_text for keyword in critical_keywords + high_keywords)
                if not has_urgent_indicators and all(issue.severity == UrgencyLevel.LOW for issue in issues):
                    # Reduce importance for truly non-urgent admin tasks
                    importance_score = min(importance_score, 0.45)
            
            # Overall priority
            combined_score = (urgency_score * 0.7) + (importance_score * 0.3)
            
            # Priority levels and SLA for automotive workshop
            if combined_score >= 0.85:
                priority_level = UrgencyLevel.CRITICAL
                sla_minutes = 5  # Emergencias inmediatas
            elif combined_score >= 0.65:
                priority_level = UrgencyLevel.HIGH
                sla_minutes = 15  # Reparaciones urgentes
            elif combined_score >= 0.45:
                priority_level = UrgencyLevel.MEDIUM
                sla_minutes = 60  # Servicios normales
            else:
                priority_level = UrgencyLevel.LOW
                sla_minutes = 240  # Consultas generales
            
            return CallPriority(
                urgency_score=urgency_score,
                importance_score=importance_score,
                priority_level=priority_level,
                sla_requirement=sla_minutes,
                escalation_threshold=0.75  # Umbral más alto para taller
            )
            
        except Exception as e:
            logger.error(f"Priority calculation failed: {str(e)}")
            return CallPriority(
                urgency_score=0.5,
                importance_score=0.5,
                priority_level=UrgencyLevel.MEDIUM,
                sla_requirement=60,
                escalation_threshold=0.75
            )
    
    async def generate_call_summary(self, transcript: str, issues: List[Issue], category: CallCategory) -> CallSummary:
        """Generate executive call summary for automotive workshop"""
        try:
            issues_text = "\n".join([f"- {issue.description} ({issue.severity})" for issue in issues[:3]])
            
            prompt = f"""
Generate a concise executive summary of this automotive repair shop call.

Transcript:
"{transcript}"

Category: {category}
Main issues:
{issues_text}

IMPORTANT: Analyze the ENTIRE transcript carefully to extract:
- Vehicle condition (operational vs immobilized/stranded/won't start)
- Specific customer requests and timeline needs
- Urgency indicators (words like "urgent", "emergency", "stranded", "immediately")
- Whether customer explicitly needs immediate help

Respond in JSON:
{{
    "executive_summary": "Brief 1-2 sentence summary highlighting vehicle condition and main issue",
    "key_points": ["Vehicle condition/problem", "Customer specific need/request", "Timeline/urgency mentioned"],
    "action_items": ["Immediate action needed", "Secondary actions"],
    "customer_request": "Main customer request with timeline if mentioned",
    "resolution_status": "resolved|pending|escalated|information_provided|appointment_scheduled",
    "vehicle_condition": "operational|immobilized|unknown",
    "estimated_cost": "approximate_estimate if discussed",
    "parts_needed": ["part1", "part2"] if mentioned,
    "service_type": "emergency|repair|maintenance|administrative"
}}

Focus on:
- Vehicle operability (can they drive it or is it stranded/won't start?)
- Type of service required and why
- Repair urgency and customer timeline
- Parts or services needed
- Recommended next steps based on situation severity
"""
            
            response = await self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=700
            )
            
            result = json.loads(response.choices[0].message.content)
            
            return CallSummary(
                executive_summary=result.get("executive_summary", ""),
                key_points=result.get("key_points", []),
                action_items=result.get("action_items", []),
                customer_request=result.get("customer_request", ""),
                resolution_status=result.get("resolution_status", "pending")
            )
            
        except Exception as e:
            logger.error(f"Summary generation failed: {str(e)}")
            return CallSummary(
                executive_summary="Error generando resumen",
                key_points=[],
                action_items=[],
                customer_request="Desconocido",
                resolution_status="pending"
            )

class CallTriageOrchestrator:
    """Main orchestrator for complete call triage workflow"""
    
    def __init__(self, transcription_service: AudioTranscriptionService, analysis_service: AIAnalysisService):
        self.transcription_service = transcription_service
        self.analysis_service = analysis_service
    
    async def process_call(self, audio_path: str, call_id: str, metadata: Optional[CallMetadata] = None, language_hint: Optional[str] = None) -> CallAnalysis:
        """Complete call triage processing"""
        try:
            start_time = time.time()
            
            # Step 1: Transcribe audio
            logger.info(f"Transcribing call {call_id}...")
            transcription_result = await self.transcription_service.transcribe_audio(audio_path, language_hint)
            
            if not transcription_result.get("success"):
                error_msg = transcription_result.get('error', 'Unknown transcription error')
                logger.error(f"Call processing failed for call_{call_id}: Transcription failed: {error_msg}")
                raise Exception(f"Transcription failed: {error_msg}")
            
            transcript = transcription_result["transcript"]
            
            # Validate transcript is not empty
            if not transcript or transcript.strip() == "":
                logger.error(f"Call processing failed for call_{call_id}: Transcription returned empty text")
                raise Exception("Transcription failed: No speech content detected in audio")
            
            # Step 2: Run all AI analyses in parallel
            logger.info(f"Analyzing call {call_id}...")
            sentiment_task = self.analysis_service.analyze_sentiment(transcript)
            category_task = self.analysis_service.categorize_call(transcript)
            phrases_task = self.analysis_service.extract_key_phrases(transcript)
            vehicle_task = self.analysis_service.extract_vehicle_info(transcript)
            
            sentiment, category_result, key_phrases, vehicle_info = await asyncio.gather(
                sentiment_task, category_task, phrases_task, vehicle_task
            )
            
            # Step 3: Identify issues
            issues = await self.analysis_service.identify_issues(transcript, sentiment)
            
            # Step 4: Generate call summary first (needed for priority calculation)
            category_enum = CallCategory(category_result["primary_category"])
            secondary_categories = [CallCategory(cat) for cat in category_result.get("secondary_categories", [])]
            
            call_summary = await self.analysis_service.generate_call_summary(transcript, issues, category_enum)
            
            # Step 5: Generate routing and priority (using summary for better context)
            routing_task = self.analysis_service.generate_routing_recommendation(transcript, category_enum, sentiment, issues)
            priority_task = self.analysis_service.calculate_priority(sentiment, issues, category_enum, call_summary)
            
            route_recommendation, priority = await asyncio.gather(
                routing_task, priority_task
            )
            
            processing_time = time.time() - start_time
            
            # Build CallAnalysis
            analysis = CallAnalysis(
                metadata=metadata or CallMetadata(
                    call_id=call_id,
                    duration=transcription_result.get("duration", 0),
                    audio_quality=0.8,
                    language=transcription_result.get("language", "es-ES"),
                    file_format="audio",
                    file_size=0
                ),
                transcript=transcript,
                vehicle=vehicle_info,
                sentiment_analysis=sentiment,
                category=category_enum,
                secondary_categories=secondary_categories,
                key_phrases=key_phrases,
                issues_identified=issues,
                route_recommendation=route_recommendation,
                priority=priority,
                call_summary=call_summary,
                processing_time=processing_time,
                confidence_score=min(sentiment.confidence, category_result.get("confidence", 0.5))
            )
            
            logger.info(f"Call {call_id} processed successfully in {processing_time:.2f}s")
            return analysis
            
        except Exception as e:
            logger.error(f"Call processing failed for {call_id}: {str(e)}")
            raise
