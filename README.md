# 🚗 Automotive Call Triage System

Sistema inteligente de triaje de llamadas especializado para talleres automotrices. Transcribe, analiza y prioriza automáticamente las llamadas de clientes usando Azure Speech Services y Azure OpenAI GPT-4.

## 🎯 Características Principales

### ✨ Análisis Inteligente de Llamadas

-   **Transcripción Automática**: Azure Speech Services con soporte multiidioma (Español, Inglés)
-   **Extracción de Vehículos**: Detecta automáticamente marca, modelo, año e información del vehículo
-   **Detección de Inmovilización**: Identifica si el vehículo está varado o no puede moverse
-   **Análisis de Sentimientos**: Evaluación del estado emocional del cliente
-   **Clasificación de Categorías**: Emergency breakdown, routine maintenance, diagnosis request, etc.
-   **Resumen Ejecutivo**: Extracto automático de puntos clave y acciones recomendadas

### 🎯 Priorización Basada en Daño Real

-   **Cálculo de Urgencia Inteligente**: Basado en daños y solicitudes del cliente (NO en sentimiento)
-   **Detección de Palabras Clave**: Identifica situaciones de emergencia y no urgentes
-   **Niveles de Prioridad**: Critical, High, Medium, Low
-   **SLA Automático**: Asignación de tiempos de respuesta según urgencia
-   **Alertas de Escalación**: Notificaciones automáticas para casos críticos

### 🔄 Características Avanzadas

-   **Interfaz Web Moderna**: UI intuitiva con drag & drop para subir archivos
-   **Procesamiento Asíncrono**: Manejo de múltiples archivos simultáneamente
-   **Notificaciones en Tiempo Real**: Feedback inmediato del procesamiento
-   **Exportación CSV**: Descarga de análisis individuales o por lote
-   **Filtros Avanzados**: Por fecha, prioridad, agente asignado
-   **Asignación de Agentes**: Sistema de routing y asignación manual

## 🚀 Quick Start

### 1. Requisitos Previos

-   Python 3.9+
-   Cuenta de Azure con:
    -   Azure Speech Services
    -   Azure OpenAI (GPT-4)

### 2. Instalación

```bash
# Clonar repositorio
cd c:\GitRepos\hackaton\proyecto_3_call_triage

# Crear entorno virtual
python -m venv venv

# Activar entorno virtual (Windows)
venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

### 3. Configuración Azure

Crear archivo `.env` en la raíz del proyecto:

```bash
# Azure OpenAI (GPT-4)
AZURE_OPENAI_API_KEY=your_azure_openai_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=your-gpt4-deployment

# Azure Speech Services
AZURE_SPEECH_KEY=your_speech_key
AZURE_SPEECH_REGION=your_region
```

### 4. Ejecutar el Sistema

```bash
# Opción 1: Ejecutar directamente
python main.py

# Opción 2: Usar script de Windows
setup.bat
```

El servidor estará disponible en: **http://localhost:8000**

### 5. Usar la Aplicación

1. **Abrir navegador** en http://localhost:8000
2. **Subir archivos de audio** (MP3, WAV, M4A):
    - Hacer clic en "Upload audio files"
    - O arrastrar y soltar archivos en la zona de carga
3. **Ver procesamiento en tiempo real**:
    - Loader muestra progreso
    - Notificaciones informan éxito/errores
4. **Revisar análisis**:
    - Ver tarjetas con prioridad, vehículo, síntomas
    - Hacer clic en tarjeta para ver detalles completos
    - Transcripción completa y análisis JSON
5. **Exportar resultados**:
    - CSV individual por tarjeta
    - CSV completo con todos los análisis

## 🏗️ Arquitectura del Sistema

### Backend (Python)

-   **FastAPI**: Framework web asíncrono para alto rendimiento
-   **Azure Speech Services**: Transcripción de audio con reconocimiento continuo
-   **Azure OpenAI (GPT-4)**: Análisis inteligente con prompt engineering especializado
-   **Pydantic**: Validación de datos y modelos estructurados
-   **Async/Await**: Procesamiento concurrente de múltiples archivos

### Frontend (Embedded HTML/CSS/JS)

-   **Vanilla JavaScript**: Sin dependencias externas, carga rápida
-   **Lottie Animations**: Loader animado profesional
-   **Responsive Design**: Adaptable a desktop, tablet y móvil
-   **Drag & Drop**: Interfaz intuitiva para subir archivos
-   **Real-time Notifications**: Sistema de feedback inmediato

### Estructura de Archivos

```
proyecto_3_call_triage/
├── main.py                    # FastAPI app con frontend embebido
├── src/
│   ├── models/
│   │   └── __init__.py       # Pydantic models (CallAnalysis, VehicleInfo, etc.)
│   └── services/
│       └── __init__.py       # AI services (Transcription, Analysis, Orchestrator)
├── uploads/                   # Archivos de audio procesados
├── static/                    # Recursos estáticos (logo, avatar, loader.json)
├── tests/                     # Tests unitarios
├── requirements.txt           # Dependencias Python
├── .env                       # Variables de entorno (no versionado)
└── README.md                  # Este archivo
```

## 📊 Modelos de Datos

### CallAnalysis

-   `metadata`: Call ID, timestamp, duración, idioma
-   `transcript`: Transcripción completa del audio
-   `vehicle`: Marca, modelo, año, estado de inmovilización
-   `category`: emergency_breakdown, routine_maintenance, etc.
-   `priority`: Nivel (critical/high/medium/low), score, SLA
-   `sentiment_analysis`: Sentimiento general, emociones, riesgo de escalación
-   `issues_identified`: Lista de problemas detectados con severidad
-   `call_summary`: Resumen ejecutivo, solicitud del cliente, acciones recomendadas
-   `route_recommendation`: Departamento, técnico especializado, confianza

### Categorías Soportadas

-   🚨 **emergency_breakdown**: Vehículo varado, no arranca
-   🔧 **routine_maintenance**: Servicio preventivo, cambio de aceite
-   🔍 **diagnosis_request**: Check engine light, ruidos extraños
-   📅 **appointment_scheduling**: Agendar cita, consulta de disponibilidad
-   📋 **parts_inquiry**: Consulta de refacciones, cotizaciones
-   ℹ️ **general_inquiry**: Preguntas generales, información
-   📄 **administrative**: Facturación, seguros, documentación

## 🎯 Algoritmo de Priorización

El sistema utiliza un algoritmo inteligente que **NO** se basa en el sentimiento del cliente, sino en factores objetivos:

### Factores de Prioridad

1. **Severidad de Issues** (40%):

    - CRITICAL: Vehículo inmovilizado, problemas de seguridad
    - HIGH: Problemas mayores que afectan funcionamiento
    - MEDIUM: Problemas menores, mantenimiento preventivo
    - LOW: Consultas, información general

2. **Categoría de Llamada** (30%):

    - Emergency breakdown: 0.90-0.95
    - Diagnosis request: 0.70-0.80
    - Routine maintenance: 0.40-0.60
    - Administrative: 0.50-0.55

3. **Estado del Vehículo** (20%):

    - Inmovilizado: +0.25 boost
    - Puede moverse: Sin ajuste

4. **Contexto del Llamado** (10%):
    - Palabras clave no urgentes: -0.15 ("planning ahead", "next month")
    - Palabras clave urgentes: Incluidas en severidad

### Niveles Resultantes

-   🔴 **CRITICAL** (0.85+): Atención inmediata (15 min SLA)
-   🟠 **HIGH** (0.70-0.84): Prioridad alta (30 min SLA)
-   🟡 **MEDIUM** (0.50-0.69): Prioridad normal (2 hrs SLA)
-   🟢 **LOW** (<0.50): Puede esperar (4 hrs SLA)

## 🔍 Ejemplos de Clasificación

### Caso 1: Emergency Breakdown

```
Input: "My car won't start, I'm stranded on the highway"
Output:
- Category: emergency_breakdown
- Priority: CRITICAL (0.95)
- Vehicle Immobilized: YES
- SLA: 15 minutes
```

### Caso 2: Routine Maintenance

```
Input: "I'd like to schedule an oil change for next week"
Output:
- Category: routine_maintenance
- Priority: LOW (0.45)
- Vehicle Immobilized: NO
- SLA: 4 hours
```

### Caso 3: Diagnosis Request

```
Input: "My check engine light is on, can you check it?"
Output:
- Category: diagnosis_request
- Priority: MEDIUM (0.65)
- Vehicle Immobilized: NO
- SLA: 2 hours
```

## 🛠️ API Endpoints

### POST `/analyze-call`

Analiza un archivo de audio de llamada.

**Request:**

```bash
curl -X POST http://localhost:8000/analyze-call \
  -F "audio_file=@call_recording.mp3" \
  -F "language_hint=es-ES"
```

**Response:**

```json
{
	"analysis": {
		"metadata": {
			"call_id": "call_abc123",
			"timestamp": "2025-11-06T12:00:00Z",
			"duration": 45.3,
			"language": "es-ES"
		},
		"transcript": "Hola, mi carro no arranca...",
		"vehicle": {
			"make": "Honda",
			"model": "Civic",
			"year": 2018,
			"immobilized": true
		},
		"category": "emergency_breakdown",
		"priority": {
			"priority_level": "critical",
			"urgency_score": 0.95,
			"sla_requirement": 15
		},
		"issues_identified": [
			{
				"description": "Vehicle won't start",
				"severity": "CRITICAL"
			}
		],
		"call_summary": {
			"customer_request": "Customer needs immediate assistance...",
			"executive_summary": "Emergency: Honda Civic won't start...",
			"action_items": ["Dispatch roadside assistance", "Priority tow service"]
		}
	},
	"alerts": [],
	"recommendations": []
}
```

### GET `/export-batch-csv`

Descarga CSV con todos los análisis procesados.

### GET `/health`

Verifica el estado del sistema y servicios de Azure.

## 🧪 Testing

```bash
# Ejecutar tests
pytest tests/

# Test específico
pytest tests/test_triage.py -v

# Con coverage
pytest --cov=src tests/
```

## 📝 Registro de Cambios (v1.0)

### Mejoras en Priorización

-   ✅ Eliminado sentimiento de la ecuación de urgencia
-   ✅ Priorización basada en daño real y solicitud del cliente
-   ✅ Detección mejorada de vehículos inmovilizados
-   ✅ Palabras clave para contexto no urgente
-   ✅ Ajustes en categorías administrativas

### Mejoras en Frontend

-   ✅ Procesamiento real de archivos (eliminado simulación)
-   ✅ Sistema de notificaciones con feedback detallado
-   ✅ Soporte para nivel "Critical" en badges
-   ✅ Fix de doble modal en upload
-   ✅ Mensajes de error más descriptivos con detalles técnicos
-   ✅ Notificaciones de error con 10s de duración
-   ✅ Filtros avanzados (fecha, prioridad, agente)
-   ✅ Asignación de agentes desde tarjetas
-   ✅ Exportación CSV individual y por lote

### Mejoras en Backend

-   ✅ Manejo de errores estructurado con mensajes técnicos
-   ✅ Logging detallado de procesamiento
-   ✅ Validación de archivos de audio
-   ✅ Cleanup automático de archivos temporales

## 🎪 Demo para Hackathon

### Flujo de Demostración

1. **Mostrar Dashboard Vacío**

    - KPIs en cero
    - Interfaz limpia y profesional

2. **Subir Llamada de Emergencia**

    - Arrastrar archivo MP3 de vehículo varado
    - Ver loader animado
    - Notificación de éxito
    - Tarjeta aparece con badge ROJO "Critical"

3. **Ver Detalles Completos**

    - Click en tarjeta
    - Panel lateral con:
        - Vehículo detectado (Honda Civic 2018)
        - Inmovilizado: Sí
        - Transcripción completa
        - Acciones recomendadas
        - JSON estructurado

4. **Subir Llamada de Mantenimiento**

    - Archivo de cita de servicio
    - Badge VERDE "Low"
    - Diferentes acciones recomendadas

5. **Filtrar por Prioridad**

    - Click en "High priority only"
    - Solo emergencias visibles
    - Contador de urgentes actualizado

6. **Exportar Resultados**
    - Download CSV con todos los análisis
    - Abrir en Excel/Google Sheets
    - Mostrar datos estructurados

### Casos de Audio Preparados

-   🚨 **Emergency**: Vehículo no arranca en carretera
-   🔧 **Routine**: Solicitud de cambio de aceite
-   🔍 **Diagnosis**: Check engine light encendido
-   📅 **Appointment**: Agendar cita para siguiente mes

## 🤝 Contribución

Este proyecto fue desarrollado para el hackathon de Azure AI.

### Equipo

-   [Tu Nombre/Equipo]

### Tecnologías Usadas

-   Azure Speech Services
-   Azure OpenAI GPT-4
-   FastAPI
-   Python 3.9+
-   JavaScript (Vanilla)

## 📄 Licencia

[Especificar licencia si aplica]

---

**Desarrollado con ❤️ para mejorar la atención al cliente en talleres automotrices**
