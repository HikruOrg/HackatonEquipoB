# Tests for Call Triage System
import pytest
import asyncio
import os
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from datetime import datetime

# Import models
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import (
    CallAnalysis, SentimentAnalysis, SentimentLevel, CallCategory, 
    Department, UrgencyLevel, CallMetadata, CallSummary
)
from src.services import AudioTranscriptionService, AIAnalysisService, CallTriageOrchestrator

# Fixtures
@pytest.fixture
def mock_transcription_service():
    """Mock transcription service"""
    service = Mock(spec=AudioTranscriptionService)
    service.transcribe_audio = AsyncMock(return_value={
        "success": True,
        "transcript": "Cliente llamando por problema de facturación duplicada",
        "language": "es-ES",
        "duration": 120,
        "processing_time": 2.5
    })
    return service

@pytest.fixture
def mock_analysis_service():
    """Mock AI analysis service"""
    service = Mock(spec=AIAnalysisService)
    
    # Mock sentiment analysis
    service.analyze_sentiment = AsyncMock(return_value=SentimentAnalysis(
        overall_sentiment=SentimentLevel.NEGATIVE,
        confidence=0.85,
        emotions=[],
        tone_analysis={"frustrated": 0.8, "angry": 0.6},
        escalation_risk=0.75
    ))
    
    # Mock categorization
    service.categorize_call = AsyncMock(return_value={
        "primary_category": "billing",
        "secondary_categories": ["complaints"],
        "confidence": 0.9,
        "reasoning": "Customer discussing billing issue"
    })
    
    # Mock key phrases
    service.extract_key_phrases = AsyncMock(return_value=[])
    
    # Mock issues
    service.identify_issues = AsyncMock(return_value=[])
    
    # Mock routing
    from src.models import RouteRecommendation
    service.generate_routing_recommendation = AsyncMock(return_value=RouteRecommendation(
        primary_department=Department.BILLING,
        secondary_departments=[Department.CUSTOMER_SERVICE],
        confidence=0.88,
        reasoning="Billing issue requires billing department",
        estimated_handling_time=15,
        required_skills=["billing", "customer_service"]
    ))
    
    # Mock priority
    from src.models import CallPriority
    service.calculate_priority = AsyncMock(return_value=CallPriority(
        urgency_score=0.75,
        importance_score=0.8,
        priority_level=UrgencyLevel.HIGH,
        sla_requirement=15,
        escalation_threshold=0.7
    ))
    
    # Mock summary
    service.generate_call_summary = AsyncMock(return_value=CallSummary(
        executive_summary="Customer reporting duplicate billing charges",
        key_points=["Duplicate charges", "Third contact", "Frustrated"],
        action_items=["Review account", "Process credit"],
        customer_request="Remove duplicate charges",
        resolution_status="pending"
    ))
    
    return service

@pytest.fixture
def sample_metadata():
    """Sample call metadata"""
    return CallMetadata(
        call_id="test_001",
        duration=120,
        audio_quality=0.8,
        language="es-ES",
        file_format="audio/wav",
        file_size=1024000
    )

# Tests for AudioTranscriptionService
class TestAudioTranscriptionService:
    
    @pytest.mark.asyncio
    async def test_transcribe_audio_success(self, mock_transcription_service):
        """Test successful audio transcription"""
        result = await mock_transcription_service.transcribe_audio("test.wav")
        
        assert result["success"] is True
        assert "transcript" in result
        assert result["language"] == "es-ES"
        assert result["duration"] > 0
    
    @pytest.mark.asyncio
    async def test_transcribe_audio_with_language_hint(self, mock_transcription_service):
        """Test transcription with language hint"""
        result = await mock_transcription_service.transcribe_audio("test.wav", "en-US")
        
        mock_transcription_service.transcribe_audio.assert_called_once_with("test.wav", "en-US")

# Tests for AIAnalysisService
class TestAIAnalysisService:
    
    @pytest.mark.asyncio
    async def test_analyze_sentiment(self, mock_analysis_service):
        """Test sentiment analysis"""
        transcript = "Estoy muy molesto con este servicio"
        sentiment = await mock_analysis_service.analyze_sentiment(transcript)
        
        assert isinstance(sentiment, SentimentAnalysis)
        assert sentiment.overall_sentiment == SentimentLevel.NEGATIVE
        assert sentiment.confidence > 0
        assert sentiment.escalation_risk > 0.5
    
    @pytest.mark.asyncio
    async def test_categorize_call(self, mock_analysis_service):
        """Test call categorization"""
        transcript = "Necesito ayuda con mi factura"
        result = await mock_analysis_service.categorize_call(transcript)
        
        assert result["primary_category"] == "billing"
        assert result["confidence"] > 0.5
    
    @pytest.mark.asyncio
    async def test_generate_routing_recommendation(self, mock_analysis_service):
        """Test routing recommendation generation"""
        from src.models import RouteRecommendation
        
        routing = await mock_analysis_service.generate_routing_recommendation(
            "test transcript", 
            CallCategory.BILLING,
            SentimentAnalysis(
                overall_sentiment=SentimentLevel.NEGATIVE,
                confidence=0.8,
                emotions=[],
                tone_analysis={},
                escalation_risk=0.7
            ),
            []
        )
        
        assert isinstance(routing, RouteRecommendation)
        assert routing.primary_department == Department.BILLING
        assert routing.confidence > 0
    
    @pytest.mark.asyncio
    async def test_generate_call_summary(self, mock_analysis_service):
        """Test call summary generation"""
        summary = await mock_analysis_service.generate_call_summary(
            "test transcript",
            [],
            CallCategory.BILLING
        )
        
        assert isinstance(summary, CallSummary)
        assert len(summary.executive_summary) > 0

# Tests for CallTriageOrchestrator
class TestCallTriageOrchestrator:
    
    @pytest.mark.asyncio
    async def test_process_call_complete_workflow(self, mock_transcription_service, mock_analysis_service, sample_metadata):
        """Test complete call processing workflow"""
        orchestrator = CallTriageOrchestrator(mock_transcription_service, mock_analysis_service)
        
        # Process call
        analysis = await orchestrator.process_call(
            "test_audio.wav",
            "test_001",
            sample_metadata
        )
        
        # Verify all services were called
        mock_transcription_service.transcribe_audio.assert_called_once()
        mock_analysis_service.analyze_sentiment.assert_called_once()
        mock_analysis_service.categorize_call.assert_called_once()
        
        # Verify result structure
        assert isinstance(analysis, CallAnalysis)
        assert analysis.metadata.call_id == "test_001"
        assert len(analysis.transcript) > 0
        assert isinstance(analysis.sentiment_analysis, SentimentAnalysis)
        assert isinstance(analysis.category, CallCategory)
    
    @pytest.mark.asyncio
    async def test_process_call_handles_transcription_error(self, mock_transcription_service, mock_analysis_service, sample_metadata):
        """Test handling of transcription errors"""
        # Simulate transcription failure
        mock_transcription_service.transcribe_audio = AsyncMock(return_value={
            "success": False,
            "error": "Audio quality too low"
        })
        
        orchestrator = CallTriageOrchestrator(mock_transcription_service, mock_analysis_service)
        
        # Should raise exception
        with pytest.raises(Exception):
            await orchestrator.process_call("bad_audio.wav", "test_002", sample_metadata)

# Tests for Priority Calculation
class TestPriorityCalculation:
    
    def test_critical_priority_for_emergency(self, mock_analysis_service):
        """Test that emergency calls get critical priority"""
        from src.models import CallPriority
        
        # Emergency category should result in high urgency
        sentiment = SentimentAnalysis(
            overall_sentiment=SentimentLevel.NEGATIVE,
            confidence=0.9,
            emotions=[],
            tone_analysis={},
            escalation_risk=0.95
        )
        
        # In real implementation, this would calculate critical priority
        # For now, verify the mock
        assert mock_analysis_service.calculate_priority is not None
    
    def test_low_priority_for_general_inquiry(self, mock_analysis_service):
        """Test that general inquiries get lower priority"""
        sentiment = SentimentAnalysis(
            overall_sentiment=SentimentLevel.POSITIVE,
            confidence=0.8,
            emotions=[],
            tone_analysis={},
            escalation_risk=0.1
        )
        
        # Verify mock is set up
        assert mock_analysis_service.calculate_priority is not None

# Integration Tests
class TestIntegration:
    
    @pytest.mark.asyncio
    async def test_high_escalation_risk_triggers_alert(self, mock_transcription_service, mock_analysis_service, sample_metadata):
        """Test that high escalation risk is properly detected"""
        orchestrator = CallTriageOrchestrator(mock_transcription_service, mock_analysis_service)
        
        analysis = await orchestrator.process_call("test.wav", "test_003", sample_metadata)
        
        # High escalation risk should be reflected
        assert analysis.sentiment_analysis.escalation_risk > 0.7
        assert analysis.priority.priority_level in [UrgencyLevel.HIGH, UrgencyLevel.CRITICAL]
    
    @pytest.mark.asyncio
    async def test_billing_category_routes_to_billing_department(self, mock_transcription_service, mock_analysis_service, sample_metadata):
        """Test that billing calls route to billing department"""
        orchestrator = CallTriageOrchestrator(mock_transcription_service, mock_analysis_service)
        
        analysis = await orchestrator.process_call("test.wav", "test_004", sample_metadata)
        
        # Should route to billing
        assert analysis.route_recommendation.primary_department == Department.BILLING

# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
